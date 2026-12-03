import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse, hashlib, json, time, sys
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from rdkit import Chem
from torch import nn
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GCN, GIN, global_add_pool

ROOT = Path(__file__).resolve().parents[1] / 'rebuild'
INPUT = ROOT.parent / 'inputs'
WEIGHTS = ROOT.parent / 'checkpoints'
SYMBOLS = ['C','N','O','F','Cl','Br','P','S','B','I','Unk']
PROPS = {'B':'B','P':'P','X':'X','indole':'indole','PAINS':'pains','rings-count':'rings','rings-max':'largest_rings'}
METHODS = ['ig','gradinput','saliency','occlusion']
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEVICE = 'cuda'

class GraphClassifier(nn.Module):
    def __init__(self, kind, in_channels):
        super().__init__()
        encoder = GIN if kind == 'gin' else GCN
        self.encoder = encoder(in_channels,32,num_layers=3,out_channels=32,**({'norm':'batch_norm'} if kind=='gin' else {}))
        self.head = nn.Linear(32,2)
    def forward(self,x,edge_index,batch):
        return self.head(global_add_pool(self.encoder(x,edge_index),batch))

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def write_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')

def bxaic_data():
    frame = pd.read_csv(INPUT/'bxaic/data.csv')
    dev = {}
    for task in PROPS:
        rows=[]
        for label in sorted(frame[task].unique()):
            group=frame.index[(frame.split_0=='train') & (frame[task]==label)].tolist()
            group.sort(key=lambda i: hashlib.sha256(str(frame.at[i,'ChEMBL ID']).encode()).hexdigest())
            rows += group[:round(.125*len(group))]
        dev[task]=set(rows)
    parts={task:{s:[] for s in ['dev','calibration','test']} for task in PROPS}
    with (INPUT/'bxaic/explanations.sdf').open('rb') as f:
        for i,mol in enumerate(Chem.ForwardSDMolSupplier(f,removeHs=False,sanitize=False)):
            if i==997: continue
            split=frame.at[i,'split_0']
            wanted=list(PROPS) if split!='train' else [t for t in PROPS if i in dev[t]]
            if not wanted: continue
            assert mol is not None
            atom_ids=[SYMBOLS.index(a.GetSymbol()) if a.GetSymbol() in SYMBOLS else 10 for a in mol.GetAtoms()]
            x=torch.nn.functional.one_hot(torch.tensor(atom_ids),len(SYMBOLS)).float()
            edges=[e for b in mol.GetBonds() for e in [(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),(b.GetEndAtomIdx(),b.GetBeginAtomIdx())]]
            edge=torch.tensor(edges,dtype=torch.long).T.contiguous() if edges else torch.empty((2,0),dtype=torch.long)
            for task in wanted:
                raw=mol.GetProp(PROPS[task]).strip() if mol.HasProp(PROPS[task]) else ''
                mask=torch.zeros(len(atom_ids),dtype=torch.bool)
                if raw: mask[sorted({int(v) for v in raw.split(',')})]=True
                s='dev' if split=='train' else 'calibration' if split=='valid' else 'test'
                parts[task][s].append(Data(x=x,edge_index=edge,y=torch.tensor(int(frame.at[i,task])),rationale_mask=mask,source_index=torch.tensor(i)))
    return parts

def google_data(task):
    p=INPUT/'graph-attribution'/task
    frame=pd.read_csv(p/f'{task}_smiles.csv')
    z=np.load(p/f'{task}_traintest_indices.npz')
    labels=np.load(p/'y_true.npz')['y'].reshape(-1).astype(int)
    graphs=np.load(p/'x_true.npz',allow_pickle=True)['datadict_list'].reshape(-1)
    refs=np.load(p/'true_raw_attribution_datadicts.npz',allow_pickle=True)['datadict_list'].reshape(-1)
    assert len(labels)==len(graphs)==len(refs)==len(frame)
    cal,dev=[],[]
    for label in sorted(set(labels[z['train_index']])):
        group=[int(i) for i in z['train_index'] if labels[i]==label]
        group.sort(key=lambda i:hashlib.sha256(str(frame.at[i,'mol_id']).encode()).hexdigest())
        nc,nd=round(.2*len(group)),round(.1*len(group))
        cal+=group[:nc];dev+=group[nc:nc+nd]
    parts={}
    for s,ids in [('dev',sorted(dev)),('calibration',sorted(cal)),('test',z['test_index'])]:
        parts[s]=[]
        for i in ids:
            g=graphs[i];r=np.asarray(refs[i]['nodes']);r=r[:,None] if r.ndim==1 else r
            parts[s].append(Data(x=torch.tensor(g['nodes'],dtype=torch.float32),edge_index=torch.tensor(np.stack([g['senders'],g['receivers']]),dtype=torch.long),y=torch.tensor(labels[i]),rationale_mask=torch.tensor(r[:,-1],dtype=torch.bool),source_index=torch.tensor(int(i))))
    return parts

def bare(d):
    return Data(x=d.x,edge_index=d.edge_index)

def occlusion_batches(graphs,max_nodes=32000,max_copies=1024):
    group=[];nodes=0;copies=0
    for d in graphs:
        n=len(d.x)
        if group and (nodes+n*n>max_nodes or copies+n>max_copies):
            yield group
            group=[];nodes=0;copies=0
        group.append(d);nodes+=n*n;copies+=n
    if group: yield group

def score(model,graphs,batch_size=64):
    start=time.perf_counter();out={k:[] for k in METHODS};logits_all=[]
    for pos in range(0,len(graphs),batch_size):
        batch=Batch.from_data_list([bare(d) for d in graphs[pos:pos+batch_size]]).to(DEVICE)
        x=batch.x.detach().clone().requires_grad_(True)
        logits=model(x,batch.edge_index,batch.batch)
        logits_all.append(logits.detach().cpu().numpy())
        grad=torch.autograd.grad(logits[:,1].sum(),x)[0]
        out['gradinput'].append((grad*x).sum(-1).detach().cpu().numpy())
        out['saliency'].append(grad.abs().sum(-1).detach().cpu().numpy())
        total_grad=torch.zeros_like(batch.x)
        for step in range(1,21):
            x=(batch.x*step/20).detach().requires_grad_(True)
            target=model(x,batch.edge_index,batch.batch)[:,1].sum()
            total_grad+=torch.autograd.grad(target,x)[0]
        out['ig'].append((batch.x*total_grad/20).sum(-1).detach().cpu().numpy())
    logits_all=np.concatenate(logits_all)
    cursor=0
    with torch.no_grad():
        for group in occlusion_batches(graphs):
            xs=[];es=[];bs=[];zeros=[];base=[];node_offset=0;graph_offset=0
            for d in group:
                n=len(d.x);e=d.edge_index.shape[1]
                xs.append(d.x.repeat(n,1))
                es.append(d.edge_index.repeat(1,n)+torch.arange(n).repeat_interleave(e)[None,:]*n+node_offset)
                bs.append(torch.arange(graph_offset,graph_offset+n).repeat_interleave(n))
                zeros.append(node_offset+torch.arange(n)*(n+1))
                base.append(np.repeat(logits_all[cursor,1],n))
                cursor+=1;node_offset+=n*n;graph_offset+=n
            xx=torch.cat(xs).to(DEVICE);xx[torch.cat(zeros).to(DEVICE)]=0
            perturbed=model(xx,torch.cat(es,dim=1).to(DEVICE),torch.cat(bs).to(DEVICE))[:,1].cpu().numpy()
            out['occlusion'].append(np.concatenate(base)-perturbed)
    out={k:np.concatenate(v) for k,v in out.items()}
    assert all(len(v)==sum(len(d.x) for d in graphs) and np.isfinite(v).all() for v in out.values())
    return out,logits_all,time.perf_counter()-start

def load_model(path,graphs):
    payload=torch.load(path,map_location=DEVICE,weights_only=False)
    model=GraphClassifier(payload['model'],graphs[0].x.shape[1]).to(DEVICE)
    model.load_state_dict(payload['state_dict'],strict=True);model.eval()
    assert set(int(d.y) for d in graphs)<=set([0,1])
    assert path.stem == f"{payload['family']}__{payload['task']}__{payload['model']}__seed{payload['seed']}"
    return model

def representative(parts):
    chosen=[]
    for label,nonempty in [(0,False),(0,True),(1,False),(1,True)]:
        chosen += [d for d in parts['dev'] if int(d.y)==label and bool(d.rationale_mask.any())==nonempty][:4]
    return chosen

def preflight():
    rows=[]
    bx=bxaic_data()
    for family,task,parts in [('google','benzene',google_data('benzene')),('bxaic','rings-count',bx['rings-count'])]:
        graphs=representative(parts)
        for kind in ['gin','gcn']:
            cell=f'{family}__{task}__{kind}__seed42';path=WEIGHTS/f'{cell}.pt'
            model=load_model(path,graphs);torch.cuda.reset_peak_memory_stats()
            scores,logits,seconds=score(model,graphs)
            repeat,_,_=score(model,graphs)
            stripped,_,_=score(model,[bare(d) for d in graphs])
            changed=[]
            for d in graphs:
                g=d.clone();g.y=1-g.y;g.rationale_mask=~g.rationale_mask;changed.append(g)
            perturbed,_,_=score(model,changed)
            single,sl,_=score(model,graphs,batch_size=1)
            rec=dict(cell_id=cell,n=len(graphs),source_ids=[int(d.source_index) for d in graphs],seconds=seconds,peak_vram_mib=torch.cuda.max_memory_allocated()/2**20,label_counts={str(y):sum(int(d.y)==y for d in graphs) for y in [0,1]},empty=sum(not bool(d.rationale_mask.any()) for d in graphs),methods={})
            for m in METHODS:
                rec['methods'][m]=dict(repeat_exact=bool(np.array_equal(scores[m],repeat[m])),no_metadata_exact=bool(np.array_equal(scores[m],stripped[m])),changed_metadata_exact=bool(np.array_equal(scores[m],perturbed[m])),single_batch_max_abs=float(np.max(np.abs(scores[m]-single[m]))))
                assert all(rec['methods'][m][k] for k in ['repeat_exact','no_metadata_exact','changed_metadata_exact'])
                assert np.allclose(scores[m],single[m],atol=1e-4,rtol=1e-4)
            rec['logits_single_max_abs']=float(np.max(np.abs(logits-sl)))
            direct=[]
            with torch.no_grad():
                for d in graphs[:2]:
                    x=d.x.to(DEVICE);e=d.edge_index.to(DEVICE);b=torch.zeros(len(x),dtype=torch.long,device=DEVICE)
                    base=model(x,e,b)[0,1]
                    for atom in range(len(x)):
                        xx=x.clone();xx[atom]=0
                        direct.append(float(base-model(xx,e,b)[0,1]))
            direct=np.asarray(direct)
            rec['direct_occlusion_max_abs']=float(np.max(np.abs(scores['occlusion'][:len(direct)]-direct)))
            assert np.allclose(scores['occlusion'][:len(direct)],direct,atol=1e-4,rtol=1e-4)
            rows.append(rec);print(json.dumps(rec),flush=True)
    write_json(ROOT/'preflight/scoring_preflight.json',dict(status='PASS',code_sha256=sha(__file__),torch=torch.__version__,device=torch.cuda.get_device_name(),rows=rows))

def run(cells=None):
    bx=None
    paths=sorted(WEIGHTS.glob('*.pt'))
    if cells: paths=[p for p in paths if p.stem in cells]
    loaded={}
    for path in paths:
        cell=path.stem;outpath=ROOT/'scores'/f'{cell}.npz';metapath=outpath.with_suffix('.json')
        if metapath.exists():
            meta=json.loads(metapath.read_text())
            assert meta['code_sha256']==sha(__file__) and meta['checkpoint_sha256']==sha(path)
            print('skip_complete='+cell,flush=True);continue
        family,task,kind,seed=cell.split('__')
        if family=='bxaic':
            if bx is None: bx=bxaic_data()
            parts=bx[task]
        else:
            if task not in loaded: loaded[task]=google_data(task)
            parts=loaded[task]
        model=load_model(path,parts['calibration']);arrays={};timing={};torch.cuda.reset_peak_memory_stats()
        for split in ['calibration','test']:
            graphs=parts[split];scores,logits,seconds=score(model,graphs)
            arrays.update({f'{split}_{k}':v for k,v in scores.items()})
            arrays.update({f'{split}_source_ids':np.array([int(d.source_index) for d in graphs]),f'{split}_labels':np.array([int(d.y) for d in graphs]),f'{split}_offsets':np.r_[0,np.cumsum([len(d.x) for d in graphs])],f'{split}_rationale':torch.cat([d.rationale_mask for d in graphs]).numpy(),f'{split}_logits':logits})
            timing[split]=dict(seconds=seconds,n=len(graphs),n_nonempty=sum(bool(d.rationale_mask.any()) for d in graphs),atoms=sum(len(d.x) for d in graphs))
            print(f'{cell} {split} {seconds:.2f}s {len(graphs)} molecules',flush=True)
        with outpath.with_suffix('.tmp').open('wb') as f: np.savez_compressed(f,**arrays)
        outpath.with_suffix('.tmp').replace(outpath)
        write_json(metapath,dict(status='complete',cell_id=cell,target='class_1_logit',checkpoint_sha256=sha(path),code_sha256=sha(__file__),cache_sha256=sha(outpath),timing=timing,peak_vram_mib=torch.cuda.max_memory_allocated()/2**20,environment=dict(torch=torch.__version__,numpy=np.__version__,device=torch.cuda.get_device_name())))
        print('cell_complete='+cell,flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');parser.add_argument('--cells',nargs='*');args=parser.parse_args()
    preflight() if args.preflight else run(args.cells)


