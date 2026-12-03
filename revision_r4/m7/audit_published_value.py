from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import hashlib,json
R=Path(__file__).resolve().parent
E=R/'paper_evidence'
E.mkdir(parents=True,exist_ok=True)
f=pd.read_parquet(R/'outputs/full_attributions.parquet')
def auc(y,s):
    y=np.asarray(y,bool); s=np.asarray(s,np.float64)
    z=s[y,None]-s[None,~y]
    return float(((z>0)+.5*(z==0)).mean())
rows=[]
for r in f.itertuples():
    s=np.asarray(r.source_score,np.float64); y=np.asarray(r.y_true); hi=s.max(); lo=s.min()
    source=auc(y,s)
    assert abs(source-r.atom_auc)<1e-12
    variants={'source_signed':s,'relu_sensitivity':np.maximum(s,0),'minmax_sensitivity':(s-lo)/(hi-lo) if hi>lo else np.zeros_like(s),'divide_by_max_literal':s/hi if hi!=0 else np.full_like(s,np.nan)}
    for method,v in variants.items():
        rows.append({'ID':r.ID,'split':r.split,'selected_slice':r.selected_slice,'correct_positive':bool(r.logit>=0),'method':method,'atom_auc':auc(y,v) if np.isfinite(v).all() else np.nan,'score_max':hi,'score_min':lo,'has_negative':bool(lo<0),'normalization_defined':bool(np.isfinite(v).all()),'auc_delta_from_signed':auc(y,v)-source if np.isfinite(v).all() else np.nan})
d=pd.DataFrame(rows)
d.to_csv(E/'normalization_per_molecule.csv',index=False)
raw=pq.read_table(R/'inputs/k4_2ar_split.parquet',columns=['ID','split']).to_pandas()
test_ids=raw.loc[raw.split=='test',['ID']]
summary=[]
for population,x in [('test_512',d[(d.split=='test')&d.selected_slice]),('test_eligible_unique',d[d.split=='test']),('test_official_eligible_rows',test_ids.merge(d[d.split=='test'],on='ID',how='inner')),('test_correct_positive_unique',d[(d.split=='test')&d.correct_positive]),('test_correct_positive_official_rows',test_ids.merge(d[(d.split=='test')&d.correct_positive],on='ID',how='inner'))]:
    for method,z in x.groupby('method',sort=False):
        v=z.atom_auc.dropna()
        summary.append({'population':population,'method':method,'n_rows':len(z),'n_defined':len(v),'pharmacoscore_mean':v.mean(),'pharmacoscore_sd_ddof0':v.std(ddof=0),'pharmacoscore_sd_ddof1':v.std(ddof=1),'max_positive':int((z.score_max>0).sum()),'max_zero':int((z.score_max==0).sum()),'max_negative':int((z.score_max<0).sum()),'has_negative_atom':int(z.has_negative.sum()),'auc_changed_molecules':int((z.auc_delta_from_signed.abs()>1e-12).sum()),'mean_minus_published_0467':v.mean()-.467,'sd0_minus_published_0193':v.std(ddof=0)-.193})
s=pd.DataFrame(summary); s.to_csv(E/'normalization_population_comparison.csv',index=False)
manifest=[{'file':str(p.relative_to(R)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in [R/'outputs/full_attributions.parquet']]
(E/'evidence_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(s.to_string(index=False))

