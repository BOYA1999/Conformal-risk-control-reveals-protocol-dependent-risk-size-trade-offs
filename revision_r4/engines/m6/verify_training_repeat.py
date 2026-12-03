import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch
from pathlib import Path
import importlib.util,json,random,re,time
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('M',R/'run_training_grid.py');M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
meta=json.loads((R/'outputs/input_preparation.json').read_text());assert meta['csv_sha256']==M.S.sha(M.I/'data.csv') and meta['sdf_sha256']==M.S.sha(M.I/'explanations.sdf') and meta['graphs_sha256']==M.S.sha(R/'outputs/graphs.pt')
cell='split3__bxaic__rings-max__gin__seed123';record=json.loads((R/'cells'/f'{cell}.json').read_text());assert record['code_sha256']==M.S.sha(R/'run_training_grid.py') and record['score_code_sha256']==M.S.sha(R/'source/score_fixed_positive.py')
frame=pd.read_csv(M.I/'data.csv');graphs=torch.load(R/'outputs/graphs.pt',map_location='cpu',weights_only=False);parts=M.partitions(frame,graphs,3,'rings-max')
random.seed(123);np.random.seed(123);torch.manual_seed(123);torch.cuda.manual_seed_all(123);model=M.S.GraphClassifier('gin',11).to(M.DEVICE)
started=time.perf_counter();training=M.train(model,parts,'recovery_same_seed_repeat')
state=torch.load(R/record['checkpoint'],map_location='cpu',weights_only=False)['state_dict'];weights_exact=all(torch.equal(v.detach().cpu(),state[k]) for k,v in model.state_dict().items());cache=np.load(R/record['cache']);checks=[]
for part in ['calibration','test']:
    scores,logits,_=M.S.score(model,parts[part])
    for name,value in {**scores,'logits':logits}.items():
        expected=cache[f'{part}_{name}'];checks.append({'partition':part,'array':name,'exact':bool(np.array_equal(value,expected)),'maximum_absolute_delta':float(np.max(np.abs(value-expected)))})
result={'status':'PASS' if weights_exact and all(x['exact'] for x in checks) else 'FAIL','cell':cell,'fresh_rebuild_same_coordinate_repeat':True,'checkpoint_tensors_exact':weights_exact,'same_number_epochs':training['epochs']==record['training']['epochs'],'training':training,'score_checks':checks,'seconds':time.perf_counter()-started,'scope':'Same-seed full replay of the original runtime-stall coordinate on fresh rebuild outputs; no artificial historical stall log and no whole210 determinism claim'}
(R/'diagnostics/same_coordinate_training_repeat.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2),flush=True);assert result['status']=='PASS' and result['same_number_epochs']
