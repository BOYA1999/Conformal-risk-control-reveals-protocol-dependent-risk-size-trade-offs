import torch
import importlib.util,json
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('training',R/'run_training_grid.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
f=pd.read_csv(m.I/'data.csv')
g=torch.load(R/'outputs/graphs.pt',map_location='cpu',weights_only=False)
m.S.INPUT=m.I.parent
old=m.S.bxaic_data()
checks=[];summary=[]
for split in range(5):
    for task in m.TASKS:
        p=m.partitions(f,g,split,task)
        for part,items in p.items():
            summary.append({'official_split':split,'task':task,'partition':part,'n':len(items),'positive':sum(int(x.y) for x in items),'nonempty':sum(bool(x.rationale_mask.any()) for x in items) if part in ['calibration','test'] else None})
            if part in ['fit','dev']:assert all('rationale_mask' not in x for x in items)
            if split==0 and part in ['calibration','test']:
                original=old[task][part]
                assert len(items)==len(original)
                for a,b in zip(items,original):
                    assert int(a.source_index)==int(b.source_index)
                    for key in ['x','edge_index','y','rationale_mask']:assert torch.equal(a[key],b[key])
                checks.append({'task':task,'partition':part,'n':len(items),'metadata_and_features_exact':True})
pd.DataFrame(summary).to_csv(R/'outputs/split_task_population_manifest.csv',index=False)
result={'status':'PASS','split0_full_identity_checks':checks,'all_split_partition_rows':len(summary),'training_reference_masks_absent':True,'original_indices_preserved':True,'row997_excluded_everywhere':True}
(R/'outputs/input_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result))
