import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import torch
import argparse, copy, hashlib, importlib.util, importlib.metadata, json, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch.utils.data import WeightedRandomSampler
R=Path(__file__).resolve().parent
I=R.parents[1]/'inputs/bxaic'
SPEC=importlib.util.spec_from_file_location('unified_scores',R/'source/score_fixed_positive.py')
S=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(S)
TASKS=list(S.PROPS)
SEEDS=[42,123,2026]
DEVICE=torch.device('cuda')

def write(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    temp.replace(path)

def prepare():
    frame=pd.read_csv(I/'data.csv')
    assert {f'split_{i}' for i in range(5)}<=set(frame.columns)
    graphs=[]
    with (I/'explanations.sdf').open('rb') as f:
        for index,mol in enumerate(Chem.ForwardSDMolSupplier(f,removeHs=False,sanitize=False)):
            if index==997:continue
            assert mol is not None
            atom_ids=[S.SYMBOLS.index(a.GetSymbol()) if a.GetSymbol() in S.SYMBOLS else 10 for a in mol.GetAtoms()]
            x=torch.nn.functional.one_hot(torch.tensor(atom_ids),len(S.SYMBOLS)).float()
            edges=[e for b in mol.GetBonds() for e in [(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),(b.GetEndAtomIdx(),b.GetBeginAtomIdx())]]
            edge=torch.tensor(edges,dtype=torch.long).T.contiguous() if edges else torch.empty((2,0),dtype=torch.long)
            refs={}
            for task,prop in S.PROPS.items():
                mask=torch.zeros(len(atom_ids),dtype=torch.bool)
                raw=mol.GetProp(prop).strip() if mol.HasProp(prop) else ''
                if raw:mask[sorted({int(v) for v in raw.split(',')})]=True
                refs[task]=mask
            graphs.append({'source_index':index,'x':x,'edge_index':edge,'references':refs})
    assert len(graphs)==len(frame)-1
    torch.save(graphs,R/'outputs/graphs.pt')
    meta={'status':'prepared','molecules':len(graphs),'csv_sha256':S.sha(I/'data.csv'),'sdf_sha256':S.sha(I/'explanations.sdf'),'graphs_sha256':S.sha(R/'outputs/graphs.pt'),'excluded_source_indices':[997],'splits':{f'split_{i}':frame.drop(index=997)[f'split_{i}'].value_counts().to_dict() for i in range(5)}}
    write(R/'outputs/input_preparation.json',meta)
    return frame,graphs

def partitions(frame,graphs,split,task):
    column=f'split_{split}'
    dev=[]
    for label in sorted(frame[task].unique()):
        group=frame.index[(frame[column]=='train')&(frame[task]==label)].tolist()
        group.sort(key=lambda i:hashlib.sha256(str(frame.at[i,'ChEMBL ID']).encode()).hexdigest())
        dev+=group[:round(.125*len(group))]
    dev=set(dev)
    parts={k:[] for k in ['fit','dev','calibration','test']}
    for g in graphs:
        i=g['source_index'];official=frame.at[i,column]
        assert official in ['train','valid','test']
        part='dev' if official=='train' and i in dev else 'fit' if official=='train' else 'calibration' if official=='valid' else 'test'
        data=Data(x=g['x'],edge_index=g['edge_index'],y=torch.tensor(int(frame.at[i,task])),source_index=torch.tensor(i))
        if part in ['calibration','test']:data.rationale_mask=g['references'][task]
        parts[part].append(data)
    ids={k:{int(g.source_index) for g in v} for k,v in parts.items()}
    assert sum(len(x) for x in ids.values())==len(set.union(*ids.values()))==len(graphs)
    return parts

@torch.no_grad()
def evaluate(model,graphs):
    model.eval();labels=[];probs=[];preds=[]
    for batch in DataLoader(graphs,batch_size=128,shuffle=False):
        batch=batch.to(DEVICE)
        logits=model(batch.x,batch.edge_index,batch.batch)
        labels.extend(batch.y.cpu().tolist());probs.extend(logits.softmax(-1)[:,1].cpu().tolist());preds.extend(logits.argmax(-1).cpu().tolist())
    return {'auroc':float(roc_auc_score(labels,probs)),'auprc':float(average_precision_score(labels,probs)),'weighted_f1':float(f1_score(labels,preds,average='weighted')),'n':len(labels),'positive':int(sum(labels))}

def train(model,parts,cell):
    labels=torch.tensor([int(g.y) for g in parts['fit']])
    class_weights=1/torch.bincount(labels).float()
    sampler=WeightedRandomSampler(class_weights[labels],len(labels),replacement=True)
    loader=DataLoader(parts['fit'],batch_size=128,sampler=sampler)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4)
    best_state=None;best=None;best_epoch=0;stale=0;history=[]
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    for epoch in range(1,101):
        model.train()
        for batch in loader:
            batch=batch.to(DEVICE);optimizer.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(model(batch.x,batch.edge_index,batch.batch),batch.y)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.0);optimizer.step()
        metrics=evaluate(model,parts['dev'])
        history.append({'epoch':epoch,**metrics})
        print(f'{cell} epoch={epoch} dev_auroc={metrics["auroc"]:.8f}',flush=True)
        if best is None or metrics['auroc']>best['auroc']+1e-5:
            best_state=copy.deepcopy(model.state_dict());best=metrics;best_epoch=epoch;stale=0
        else:stale+=1
        if epoch>=10 and stale>=5:break
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    model.load_state_dict(best_state);model.eval()
    return {'seconds':seconds,'epochs':epoch,'best_epoch':best_epoch,'dev_metrics':best,'history':history,'peak_vram_mib':torch.cuda.max_memory_allocated()/2**20}

def run_cell(split,task,kind,seed,parts):
    cell=f'split{split}__bxaic__{task}__{kind}__seed{seed}'
    record=R/'cells'/f'{cell}.json'
    code_hash=S.sha(__file__);score_hash=S.sha(R/'source/score_fixed_positive.py')
    if record.exists():
        old=json.loads(record.read_text(encoding='utf-8'))
        assert old['code_sha256']==code_hash and old['score_code_sha256']==score_hash
        assert old['checkpoint_sha256']==S.sha(R/old['checkpoint']) and old['cache_sha256']==S.sha(R/old['cache'])
        print('skip_complete='+cell,flush=True);return old
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    model=S.GraphClassifier(kind,11).to(DEVICE)
    start=time.perf_counter();training=train(model,parts,cell)
    cp=R/'checkpoints'/f'{cell}.pt'
    torch.save({'state_dict':model.state_dict(),'family':'bxaic','task':task,'model':kind,'seed':seed,'official_split':split,'training':training},cp)
    arrays={};timing={};predictor={}
    for part in ['calibration','test']:
        graphs=parts[part]
        predictor[part]=evaluate(model,graphs)
        scores,logits,seconds=S.score(model,graphs)
        arrays.update({f'{part}_{k}':v for k,v in scores.items()})
        arrays.update({f'{part}_source_ids':np.array([int(g.source_index) for g in graphs]),f'{part}_labels':np.array([int(g.y) for g in graphs]),f'{part}_offsets':np.r_[0,np.cumsum([len(g.x) for g in graphs])],f'{part}_rationale':torch.cat([g.rationale_mask for g in graphs]).numpy(),f'{part}_logits':logits})
        timing[part]={'seconds':seconds,'n':len(graphs),'nonempty':sum(bool(g.rationale_mask.any()) for g in graphs)}
    cache=R/'scores'/f'split_{split}'/f'bxaic__{task}__{kind}__seed{seed}.npz';cache.parent.mkdir(parents=True,exist_ok=True)
    with cache.with_suffix('.tmp').open('wb') as handle:np.savez_compressed(handle,**arrays)
    cache.with_suffix('.tmp').replace(cache)
    result={'status':'complete','cell_id':cell,'official_split':split,'family':'bxaic','task':task,'model':kind,'seed':seed,'training':training,'predictor':predictor,'scoring':timing,'total_seconds':time.perf_counter()-start,'partition_sizes':{p:len(g) for p,g in parts.items()},'checkpoint':str(cp.relative_to(R)),'cache':str(cache.relative_to(R)),'checkpoint_sha256':S.sha(cp),'cache_sha256':S.sha(cache),'code_sha256':code_hash,'score_code_sha256':score_hash,'torch':torch.__version__,'device':torch.cuda.get_device_name(),'newly_trained':True,'replaces_frozen_manuscript_checkpoint':False}
    write(record,result)
    finished=len(list((R/'cells').glob('*.json')))
    write(R/'outputs/progress.json',{'phase':'training_and_scoring','expected_cells':210,'completed_cells':finished,'remaining_cells':210-finished,'last_completed':cell,'interpretation':'only listed cells have new training and all four complete-population score caches; full stability aggregation is a separate step'})
    print('cell_complete='+cell,flush=True)
    return result

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--pilot',action='store_true');parser.add_argument('--run-all',action='store_true');args=parser.parse_args()
    assert sum([args.prepare,args.pilot,args.run_all])==1
    write(R/'outputs/environment.json',{'python':sys.version,'packages':{name:importlib.metadata.version(name) for name in ['torch','torch-geometric','numpy','pandas','rdkit','captum']},'torch_threads':torch.get_num_threads(),'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'cuda_matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,'CUBLAS_WORKSPACE_CONFIG':os.environ.get('CUBLAS_WORKSPACE_CONFIG')})
    if args.prepare:prepare();sys.exit(0)
    meta=json.loads((R/'outputs/input_preparation.json').read_text(encoding='utf-8'))
    assert meta['csv_sha256']==S.sha(I/'data.csv') and meta['sdf_sha256']==S.sha(I/'explanations.sdf') and meta['graphs_sha256']==S.sha(R/'outputs/graphs.pt')
    frame=pd.read_csv(I/'data.csv');graphs=torch.load(R/'outputs/graphs.pt',map_location='cpu',weights_only=False)
    if args.pilot:
        result=run_cell(1,'rings-count','gin',42,partitions(frame,graphs,1,'rings-count'))
        write(R/'outputs/pilot_estimate.json',{'actual_cell':result['cell_id'],'actual_train_seconds':result['training']['seconds'],'actual_total_seconds':result['total_seconds'],'epochs':result['training']['epochs'],'naive_210_cell_total_hours':result['total_seconds']*210/3600,'scope':'single representative cell estimate; task, architecture and stopping epochs can change runtime; not a completed full-grid result'})
        random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
        repeat_model=S.GraphClassifier('gin',11).to(DEVICE)
        pp=partitions(frame,graphs,1,'rings-count')
        repeated=train(repeat_model,pp,'pilot_same_seed_repeat')
        first=torch.load(R/result['checkpoint'],map_location='cpu',weights_only=False)['state_dict']
        tensor_exact={key:bool(torch.equal(value.detach().cpu(),first[key])) for key,value in repeat_model.state_dict().items()}
        logits=[]
        with torch.no_grad():
            for batch in DataLoader(pp['calibration'],batch_size=64,shuffle=False):
                batch=batch.to(DEVICE);logits.append(repeat_model(batch.x,batch.edge_index,batch.batch).cpu().numpy())
        logits=np.concatenate(logits);original=np.load(R/result['cache'])['calibration_logits']
        check={'status':'PASS' if all(tensor_exact.values()) and np.array_equal(logits,original) else 'FAIL','cell_id':result['cell_id'],'repeat_training':repeated,'all_checkpoint_tensors_exact':all(tensor_exact.values()),'tensor_checks':tensor_exact,'calibration_logits_exact':bool(np.array_equal(logits,original)),'maximum_calibration_logit_delta':float(np.max(np.abs(logits-original))),'scope':'same-seed repeated complete training of one specified representative cell in the same environment; not a multi-split or multi-seed result'}
        write(R/'outputs/pilot_training_determinism.json',check)
        assert check['status']=='PASS'
    else:
        for split in range(5):
            for task in TASKS:
                parts=partitions(frame,graphs,split,task)
                for kind in ['gin','gcn']:
                    for seed in SEEDS:run_cell(split,task,kind,seed,parts)
        write(R/'outputs/training_grid_completed.json',{'status':'complete','expected_cells':210,'completed_cell_records':len(list((R/'cells').glob('*.json'))),'scope':'five official B-XAIC splits, seven tasks, two architectures, three training seeds; original frozen manuscript models preserved'})



