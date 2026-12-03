import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
R=Path(__file__).resolve().parent
O=R/'outputs'
f=pd.read_parquet(O/'full_attributions.parquet')
f=f.loc[(f.split=='test')&f.selected_slice].set_index('ID')
s=pd.read_csv(O/'crc_test_molecules.csv')
s=s.loc[s.method=='source_signed']
rng=np.random.default_rng(20261202)
results=[]
for tie in ['index','inclusive']:
    rows=s.loc[s.tie==tie].merge(f.reset_index()[['ID','n_atoms','reference_atoms','logit','atom_auc','reference_fraction']],on='ID',validate='one_to_one')
    rows['random_expected_risk']=1-rows.selected_atoms/rows.n_atoms
    rows['risk_minus_exact_random']=rows.risk-rows.random_expected_risk
    hit=np.rint((1-rows.risk)*rows.reference_atoms).astype(int)
    rows['iou']=hit/(rows.reference_atoms+rows.selected_atoms-hit)
    iou_expected=[]
    for n,r,k in zip(rows.n_atoms,rows.reference_atoms,rows.selected_atoms):
        x=np.arange(max(0,k-(n-r)),min(k,r)+1)
        iou_expected.append(float(np.sum(hypergeom.pmf(x,n,r,k)*x/(r+k-x))))
    rows['random_expected_iou']=iou_expected
    rows['iou_minus_exact_random']=rows.iou-rows.random_expected_iou
    rows.to_csv(O/f'new_policy_equal_size_control_{tie}.csv',index=False)
    for population,part in [('all_512',rows),('correctly_predicted_positive',rows.loc[rows.logit>=0])]:
        idx=rng.integers(0,len(part),(5000,len(part)))
        for metric in ['atom_auc','risk','retained_fraction','risk_minus_exact_random','iou_minus_exact_random']:
            values=part[metric].to_numpy();means=values[idx].mean(axis=1)
            results.append({'tie':tie,'population':population,'n':len(part),'metric':metric,'mean':float(values.mean()),'bootstrap_low':float(np.quantile(means,.025)),'bootstrap_high':float(np.quantile(means,.975))})
pd.DataFrame(results).to_csv(O/'new_policy_descriptive_controls.csv',index=False)
(O/'new_policy_control_definition.json').write_text(json.dumps({'bootstrap_replicates':5000,'seed':20261202,'unit':'molecule within fixed one-task one-checkpoint slice','scope':'descriptive intervals; correctly predicted subset uses unchanged policy, no subgroup recalibration or conditional guarantee','exact_random_risk':'1-k/N','exact_random_iou':'sum_x Hypergeom(N,R,k).pmf(x) * x/(R+k-x)','policies':'index and exact-tie-inclusive reported separately; new primary is index'},indent=2),encoding='utf-8')
print(pd.DataFrame(results).loc[lambda x:(x.tie=='index')&(x.metric=='risk_minus_exact_random')].to_string(index=False))
