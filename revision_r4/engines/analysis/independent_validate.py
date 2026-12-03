import json
from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
checks=[]
for completed in sorted((root/'cells').glob('*/complete.json')):
    cell=completed.parent.name
    cache=np.load(root.parent/'scores'/f'{cell}.npz')
    rows=pd.read_csv(completed.parent/'operating_points.csv')
    all_test=cache['test_source_ids']
    saved=np.load(completed.parent/'test_sets.npz')
    assert np.array_equal(saved['source_ids'],all_test)
    assert np.allclose(rows.risk_all,rows.nonempty_prevalence*rows.risk_nonempty,equal_nan=True)
    select=rows[(rows['set_family']=='global_fraction')&(rows['population']=='A')&(rows['comparator']=='actual')&rows.method.isin(['ig','gradinput','saliency','occlusion'])]
    for method,group in select.groupby('method'):
        by_split={}
        for split in ['calibration','test']:
            offsets=cache[f'{split}_offsets']; truth=cache[f'{split}_rationale']; score=cache[f'{split}_{method}']
            records=[]
            for begin,end in zip(offsets[:-1],offsets[1:]):
                mask=truth[begin:end].astype(bool); size=end-begin
                order=np.argsort(-score[begin:end],kind='stable')
                records.append((size,int(mask.sum()),mask[order]))
            by_split[split]=records
        for row in group.itertuples():
            q=int(row.q)
            cal=[];prev=[];test=[];budget=[];all_loss=[];all_budget=[]
            for size,nref,ranked in by_split['calibration']:
                if nref:
                    k=-(-(q*size)//100)
                    cal.append(1-np.count_nonzero(ranked[:k])/nref)
                    prior=-(-((q-1)*size)//100) if q else 0
                    prev.append(1-np.count_nonzero(ranked[:prior])/nref)
            corrected=(sum(cal)+1)/(len(cal)+1)
            assert abs(corrected-row.corrected_risk)<1e-12
            if not row.fallback:
                assert corrected<=row.alpha+1e-12
                if q:assert (sum(prev)+1)/(len(prev)+1)>row.alpha-1e-12
            for size,nref,ranked in by_split['test']:
                k=-(-(q*size)//100)
                loss=1-np.count_nonzero(ranked[:k])/nref if nref else 0
                all_loss.append(loss);all_budget.append(k/size)
                if nref:test.append(loss);budget.append(k/size)
            assert abs(np.mean(test)-row.risk_nonempty)<1e-12
            assert abs(np.mean(budget)-row.retained_nonempty)<1e-12
            assert abs(np.mean(all_loss)-row.risk_all)<1e-12
            assert abs(np.mean(all_budget)-row.retained_all)<1e-12
            checks.append({'cell':cell,'method':method,'alpha':row.alpha,'selected_q':q,'pass':True})
    print(cell,flush=True)
pd.DataFrame(checks).to_csv(root/'independent_primary_checks.csv',index=False)
(root/'independent_validation.json').write_text(json.dumps({'status':'PASS','cells':len(set(r['cell'] for r in checks)),'primary_operating_points':len(checks),'scope':'Independent explicit set slicing validates all primary four-method global-fraction population-A alpha=.05/.10/.20 calibration minima and complete-test metrics. All policy population identity and saved test-ID coverage also checked. Adaptive sets checked separately by boundary tests and production monotonicity assertions.'},indent=2),encoding='utf-8')
