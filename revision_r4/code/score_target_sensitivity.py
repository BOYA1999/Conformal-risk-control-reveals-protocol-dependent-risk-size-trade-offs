import sys, json, copy, time
from pathlib import Path
import importlib.util
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('scorer',ROOT/'code/score_fixed_positive.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
import numpy as np
import pandas as pd
import torch
OUT=s.ROOT/'target_sensitivity'
parts=s.bxaic_data()['rings-count'];checks=[]
for path in sorted(s.WEIGHTS.glob('bxaic__rings-count__*.pt')):
    cell=path.stem;primary=np.load(s.ROOT/'scores'/f'{cell}.npz');arrays={k:primary[k] for k in primary.files}
    model=s.load_model(path,parts['calibration']);reversed_model=copy.deepcopy(model)
    with torch.no_grad():
        reversed_model.head.weight.copy_(model.head.weight[[1,0]])
        reversed_model.head.bias.copy_(model.head.bias[[1,0]])
    for split in ['calibration','test']:
        graphs=parts[split];ids=np.flatnonzero(arrays[f'{split}_labels']==0);negative=[graphs[i] for i in ids]
        positive,_,positive_seconds=s.score(model,graphs)
        observed,_,observed_seconds=s.score(reversed_model,graphs)
        off=arrays[f'{split}_offsets'];atomuse=np.repeat(arrays[f'{split}_labels']==0,np.diff(off));new_off=np.r_[0,np.cumsum([len(d.x) for d in negative])]
        for method in s.METHODS:
            old=arrays[f'{split}_{method}'].copy();drift=positive[method]-old
            assert np.array_equal(positive[method],old)
            arrays[f'{split}_{method}']=old;arrays[f'{split}_{method}'][atomuse]=observed[method][atomuse]
            checks.append(dict(cell=cell,split=split,method=method,n_negative=len(ids),batch_drift_max_abs=float(np.max(np.abs(drift))),target_change_mean_abs=float(np.mean(np.abs(observed[method][atomuse]-positive[method][atomuse]))),class1_seconds=positive_seconds,class0_seconds=observed_seconds))
        print(cell,split,'done; full-batch class1 exact',flush=True)
        pd.DataFrame(checks).to_csv(OUT/'target_and_batch_controls.csv',index=False)
    target=OUT/'scores'/f'{cell}.npz'
    with target.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,**arrays)
    target.with_suffix('.tmp').replace(target)
    s.write_json(target.with_suffix('.json'),dict(status='complete',cell_id=cell,target='observed_class_sensitivity',batch_control='matched_full_batches',note='Both class-0 and class-1 run on complete partitions with exactly matching batches. Class-1 full replay is required bitwise equal to primary. Only the diagnostic routes true-label-zero molecules to the class-0 logit, by reversing head outputs in a copy. Label and mask inputs remain absent from scoring. Primary caches are unchanged.',scorer_code_sha256=s.sha(s.__file__),diagnostic_code_sha256=s.sha(__file__),checkpoint_sha256=s.sha(path)))
pd.DataFrame(checks).to_csv(OUT/'target_and_batch_controls.csv',index=False)
s.write_json(OUT/'execution.json',dict(status='PASS',cells=6,checks=len(checks),primary_unchanged=True,scope='Full calibration/test observed-class sensitivity for rings-count; other ten tasks have positive labels on every nonempty reference.'))

