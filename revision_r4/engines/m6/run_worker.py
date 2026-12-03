import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import torch
import argparse, importlib.util, json, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from torch_geometric.loader import DataLoader
R=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('training',R/'run_training_grid.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
parser=argparse.ArgumentParser();parser.add_argument('--worker',type=int,required=True);parser.add_argument('--benchmark',action='store_true');parser.add_argument('--queue');args=parser.parse_args()
assert args.benchmark != bool(args.queue)
write_original=M.write

def write_routed(path,value):
    if path==R/'outputs/progress.json':path=R/'outputs'/f'progress_worker{args.worker}.json'
    write_original(path,value)
M.write=write_routed
meta=json.loads((R/'outputs/input_preparation.json').read_text(encoding='utf-8'))
assert meta['csv_sha256']==M.S.sha(M.I/'data.csv') and meta['sdf_sha256']==M.S.sha(M.I/'explanations.sdf') and meta['graphs_sha256']==M.S.sha(R/'outputs/graphs.pt')
frame=pd.read_csv(M.I/'data.csv')
graphs=torch.load(R/'outputs/graphs.pt',map_location='cpu',weights_only=False)
if args.benchmark:
    parts=M.partitions(frame,graphs,1,'rings-count')
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    model=M.S.GraphClassifier('gin',11).to(M.DEVICE)
    started=time.perf_counter()
    training=M.train(model,parts,f'concurrent_replay_{args.worker}')
    old=json.loads((R/'cells/split1__bxaic__rings-count__gin__seed42.json').read_text(encoding='utf-8'))
    state=torch.load(R/old['checkpoint'],map_location='cpu',weights_only=False)['state_dict']
    weights_exact=all(torch.equal(v.detach().cpu(),state[k]) for k,v in model.state_dict().items())
    cache=np.load(R/old['cache']);checks=[]
    for part in ['calibration','test']:
        scores,logits,seconds=M.S.score(model,parts[part])
        for name,value in {**scores,'logits':logits}.items():
            original=cache[f'{part}_{name}']
            checks.append({'partition':part,'array':name,'exact':bool(np.array_equal(value,original)),'maximum_absolute_delta':float(np.max(np.abs(value-original)))})
    result={'status':'PASS' if weights_exact and all(x['exact'] for x in checks) else 'FAIL','worker':args.worker,'training':training,'weights_exact':weights_exact,'score_checks':checks,'total_seconds':time.perf_counter()-started,'scope':'concurrent same-seed replay of one representative complete cell against isolated run; every train parameter and four torch threads unchanged'}
    M.write(R/'outputs'/f'concurrent_replay_{args.worker}.json',result)
    assert result['status']=='PASS'
else:
    queue=json.loads(Path(args.queue).read_text(encoding='utf-8'))
    previous=None;parts=None
    for cell in queue:
        key=(cell['official_split'],cell['task'])
        if key!=previous:parts=M.partitions(frame,graphs,*key);previous=key
        M.run_cell(cell['official_split'],cell['task'],cell['model'],cell['seed'],parts)
    M.write(R/'outputs'/f'worker_{args.worker}_complete.json',{'status':'complete','queued_cells':len(queue),'worker':args.worker})

