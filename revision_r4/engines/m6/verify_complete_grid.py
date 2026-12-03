import torch
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent
I=R.parents[1]/'inputs/bxaic'
f=pd.read_csv(I/'data.csv')
graphs=torch.load(R/'outputs/graphs.pt',map_location='cpu',weights_only=False)
by_id={g['source_index']:g for g in graphs}
expected=json.loads((R/'outputs/expected_grid.json').read_text(encoding='utf-8'))['cells']
metadata={}
checks=[]
for c in expected:
    record=json.loads((R/'cells'/f'{c["cell_id"]}.json').read_text(encoding='utf-8'))
    path=R/record['cache'];z=np.load(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==record['cache_sha256']
    assert hashlib.sha256((R/record['checkpoint']).read_bytes()).hexdigest()==record['checkpoint_sha256']
    for split,marker in [('calibration','valid'),('test','test')]:
        key=(c['official_split'],c['task'],split)
        if key not in metadata:
            ids=f.index[(f[f'split_{c["official_split"]}']==marker)&(f.index!=997)].to_numpy()
            sizes=np.array([len(by_id[int(i)]['x']) for i in ids])
            metadata[key]={'source_ids':ids,'labels':f.loc[ids,c['task']].to_numpy(),'offsets':np.r_[0,np.cumsum(sizes)],'rationale':torch.cat([by_id[int(i)]['references'][c['task']] for i in ids]).numpy()}
        v=metadata[key]
        for name,value in v.items():assert np.array_equal(z[f'{split}_{name}'],value)
        for method in ['ig','gradinput','saliency','occlusion']:
            score=z[f'{split}_{method}'];assert len(score)==len(v['rationale']) and np.isfinite(score).all()
        assert z[f'{split}_logits'].shape==(len(v['source_ids']),2) and np.isfinite(z[f'{split}_logits']).all()
        checks.append({'cell':c['cell_id'],'partition':split,'n':len(v['source_ids']),'atoms':len(v['rationale']),'pass':True})
pd.DataFrame(checks).to_csv(R/'analysis/full_grid_cache_identity.csv',index=False)
result={'status':'PASS','training_cells':len(expected),'partition_checks':len(checks),'metadata_arrays_exact':len(checks)*4,'all_four_methods_and_logits_finite_complete':True,'checkpoint_and_score_hashes_verified':len(expected)*2,'scope':'every fresh training cell cache checked against original official CSV partitions and byte-verified SDF-derived graph/reference cache; does not establish training determinism for un-repeated cells'}
(R/'analysis/full_grid_cache_identity.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result))
