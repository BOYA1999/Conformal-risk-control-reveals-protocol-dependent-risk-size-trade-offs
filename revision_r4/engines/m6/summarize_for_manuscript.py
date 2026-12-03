import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
R=Path(__file__).resolve().parent
O=R/'analysis'
f=pd.read_csv(O/'stability_cell_points.csv')
metrics=['retained_nonempty','retained_all','risk_nonempty','risk_all','q']
arch=[]
for panel,tasks in [('seven_bxaic',f),('four_without_BPX',f.loc[~f.task.isin(['B','P','X'])])]:
    d=tasks.groupby(['official_split','model','seed','method'])[metrics].mean().reset_index()
    d['panel']=panel;arch.append(d)
arch=pd.concat(arch,ignore_index=True)
arch.to_csv(O/'stability_architecture_split_seed_points.csv',index=False)
for filename,keys,source in [('stability_architecture_panels.csv',['panel','model','method'],arch),('stability_seed_panels.csv',['panel','seed','method'],arch)]:
    g=source.groupby(keys)[metrics].agg(['count','mean','std','min','max']);g.columns=['_'.join(x) for x in g.columns];g.reset_index().to_csv(O/filename,index=False)
panel=pd.read_csv(O/'stability_split_seed_panels.csv')
g=panel.groupby(['panel','official_split','method'])[metrics].agg(['count','mean','std','min','max']);g.columns=['_'.join(x) for x in g.columns];g.reset_index().to_csv(O/'stability_panels_by_split.csv',index=False)
task_split=f.groupby(['official_split','task','method'])[metrics].agg(['count','mean','std','min','max'])
task_split.columns=['_'.join(x) for x in task_split.columns];task_split.reset_index().to_csv(O/'stability_task_by_split.csv',index=False)
within=arch.groupby(['panel','official_split','model','method'])[metrics].agg(['count','mean','std','min','max'])
within.columns=['_'.join(x) for x in within.columns];within.reset_index().to_csv(O/'stability_within_split_by_backbone.csv',index=False)
key=['panel','official_split','seed','method']
backbone=arch.loc[arch.model=='gin',key+metrics].merge(arch.loc[arch.model=='gcn',key+metrics],on=key,suffixes=('_gin','_gcn'),validate='one_to_one')
for metric in metrics:backbone[f'{metric}_gin_minus_gcn']=backbone[f'{metric}_gin']-backbone[f'{metric}_gcn']
backbone.to_csv(O/'stability_backbone_paired_differences.csv',index=False)
split_means=panel.groupby(['panel','official_split','method'])[metrics].mean().reset_index()
mask=split_means.method.isin(['ig','gradinput','saliency','occlusion'])
split_means.loc[mask,'budget_rank_four_methods']=split_means.loc[mask].groupby(['panel','official_split']).retained_nonempty.rank(method='min')
split_means.to_csv(O/'stability_five_split_points.csv',index=False)
five=split_means.groupby(['panel','method'])[metrics+['budget_rank_four_methods']].agg(['count','mean','std','min','max'])
five.columns=['_'.join(x) for x in five.columns];five.reset_index().to_csv(O/'stability_five_split_ranges.csv',index=False)
primary_path=R.parent/'analysis/operating_points_all.csv'
primary_source='recomputed primary analysis table'
if not primary_path.exists():
    primary_path=R/'reference/frozen_primary_bxaic_operating_points.csv'
    primary_source='bundled frozen aggregate snapshot; not a checkpoint replay'
primary=pd.read_csv(primary_path)
primary=primary.loc[(primary.family=='bxaic')&(primary.alpha==.1)&(primary.population=='A')&(primary.set_family=='global_fraction')&(primary.comparator=='actual')]
assert len(primary)==252 and len(primary[['task','model','seed']].drop_duplicates())==42
new=f.loc[f.official_split==0]
keys=['task','model','seed','method']
paired=new[keys+metrics].merge(primary[keys+metrics],on=keys,suffixes=('_fresh','_frozen'),validate='one_to_one')
for metric in metrics:paired[f'{metric}_delta_fresh_minus_frozen']=paired[f'{metric}_fresh']-paired[f'{metric}_frozen']
control=paired.loc[paired.method.isin(['random','reference_first'])]
assert np.all(np.abs(control[[x+'_delta_fresh_minus_frozen' for x in metrics]].to_numpy())<1e-12)
paired.to_csv(O/'frozen_vs_fresh_split0_cells.csv',index=False)
columns=[x for x in paired.columns if x not in keys]
g=paired.groupby(['task','method'])[columns].mean().reset_index();g.to_csv(O/'frozen_vs_fresh_split0_task.csv',index=False)
panels=[]
for name,x in [('seven_bxaic',g),('four_without_BPX',g.loc[~g.task.isin(['B','P','X'])])]:
    mean=x.groupby('method')[columns].mean().reset_index();mean['panel']=name;panels.append(mean)
pd.concat(panels).to_csv(O/'frozen_vs_fresh_split0_panels.csv',index=False)
pred=[];precision=[]
for record in (R/'cells').glob('*.json'):
    meta=json.loads(record.read_text(encoding='utf-8'));cache=np.load(R/meta['cache'])
    for split in ['calibration','test']:
        logits=cache[f'{split}_logits'];labels=cache[f'{split}_labels'];margin32=logits[:,1]-logits[:,0];logits64=logits.astype(np.float64);margin=logits64[:,1]-logits64[:,0]
        precision.append({'cell':meta['cell_id'],'partition':split,'n':len(labels),'auroc_float32_margin':float(roc_auc_score(labels,margin32)),'auroc_float64_margin':float(roc_auc_score(labels,margin)),'ap_float32_margin':float(average_precision_score(labels,margin32)),'ap_float64_margin':float(average_precision_score(labels,margin)),'max_absolute_margin_difference':float(np.max(np.abs(margin-margin32))),'n_margin_value_changes':int(np.count_nonzero(margin!=margin32))})
        pred.append({'cell':meta['cell_id'],'official_split':meta['official_split'],'task':meta['task'],'model':meta['model'],'seed':meta['seed'],'partition':split,'n':len(labels),'molecular_auroc':float(roc_auc_score(labels,margin)),'molecular_ap':float(average_precision_score(labels,margin)),'metric_score':'float64(class1_logit)-float64(class0_logit)','original_probability_auroc':meta['predictor'][split]['auroc'],'original_probability_ap':meta['predictor'][split]['auprc']})
pd.DataFrame(pred).to_csv(O/'predictor_metrics_margin.csv',index=False)
precision=pd.DataFrame(precision)
for metric in ['auroc','ap']:precision[f'{metric}_delta_float64_minus_float32']=precision[f'{metric}_float64_margin']-precision[f'{metric}_float32_margin']
precision.to_csv(O/'predictor_margin_precision_audit.csv',index=False)
status=json.loads((O/'stability_status.json').read_text(encoding='utf-8'))
if status['status']=='complete':
    assert (task_split['retained_nonempty_count']==6).all()
    assert (five['retained_nonempty_count']==5).all()
    assert len(paired[['task','model','seed']].drop_duplicates())==42
status.update({'primary_comparison_source':primary_source,'primary_comparison_table_sha256':hashlib.sha256(primary_path.read_bytes()).hexdigest(),'frozen_vs_fresh_split0_matched_cells':int(paired[['task','model','seed']].drop_duplicates().shape[0]),'random_and_reference_first_comparators_match_frozen_exactly':True,'predictor_reporting_score':'float64 continuous logit margin matching primary postprocess; training early stopping preserves original probability AUROC protocol'})
(O/'integration_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
print(json.dumps(status))


