import sys,time,json
from pathlib import Path
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P))
import run_analysis as a
base=P.parent/'target_sensitivity'
a.HERE=base/'analysis'
while True:
    for path in sorted((base/'scores').glob('*.npz')):
        metadata=path.with_suffix('.json')
        if metadata.exists() and json.loads(metadata.read_text()).get('batch_control')=='matched_full_batches':a.run_cell(path)
    if len(list((a.HERE/'cells').glob('*/complete.json')))==6 and (base/'execution.json').exists():break
    time.sleep(10)
rows=[];strata=[];identities=[]
for path in sorted((base/'scores').glob('*.npz')):
    cell=path.stem
    observed=pd.read_csv(a.HERE/'cells'/cell/'operating_points.csv')
    fixed=pd.read_csv(P/'cells'/cell/'operating_points.csv')
    use=lambda d:d[(d.population=='A')&(d.alpha==.1)&(d.set_family=='global_fraction')&(d.comparator=='actual')&d.method.isin(a.METHODS[:4])]
    joined=use(observed).merge(use(fixed),on=['cell','family','task','model','seed','method'],suffixes=('_observed','_fixed'))
    for metric in ['q','risk_nonempty','retained_nonempty','retained_empty','retained_all']:
        joined[f'delta_{metric}']=joined[f'{metric}_observed']-joined[f'{metric}_fixed']
    rows.append(joined)
    so=pd.read_csv(a.HERE/'cells'/cell/'strata.csv');sf=pd.read_csv(P/'cells'/cell/'strata.csv')
    eligible=lambda d:d[(d.population=='A')&(d.set_family=='global_fraction')&d.method.isin(a.METHODS[:4])&d.stratum.isin(['label_0','label_1'])]
    strata.append(eligible(so).merge(eligible(sf),on=['cell','family','task','model','seed','method','stratum'],suffixes=('_observed','_fixed')))
    x=np.load(path);y=np.load(P.parent/'scores'/path.name)
    for split in ['calibration','test']:
        for field in ['source_ids','labels','offsets','rationale','logits']:
            assert np.array_equal(x[f'{split}_{field}'],y[f'{split}_{field}'])
        atoms=np.repeat(y[f'{split}_labels']==1,np.diff(y[f'{split}_offsets']))
        for method in a.METHODS[:4]:
            assert np.array_equal(x[f'{split}_{method}'][atoms],y[f'{split}_{method}'][atoms])
        identities.append(dict(cell=cell,split=split,all_id_label_offset_mask_logits_equal=True,positive_atom_scores_exactly_equal=True))
rows=pd.concat(rows,ignore_index=True);strata=pd.concat(strata,ignore_index=True)
rows.to_csv(a.HERE/'observed_vs_fixed_primary.csv',index=False)
strata.to_csv(a.HERE/'observed_vs_fixed_label_strata.csv',index=False)
pd.DataFrame(identities).to_csv(a.HERE/'target_identity_checks.csv',index=False)
summary=rows.groupby('method')[[f'{m}_{t}' for m in ['q','risk_nonempty','retained_nonempty'] for t in ['observed','fixed']]+['delta_q','delta_risk_nonempty','delta_retained_nonempty']].mean()
summary.to_csv(a.HERE/'target_comparison_summary.csv')
sub=strata.groupby(['stratum','method'])[[f'{m}_{t}' for m in ['n_test','n_nonempty','risk_nonempty','retained_nonempty'] for t in ['observed','fixed']]].mean()
sub.to_csv(a.HERE/'target_label_summary.csv')
controls=pd.read_csv(base/'target_and_batch_controls.csv')
assert len(controls)==48 and (controls.batch_drift_max_abs==0).all()
control=controls.groupby('method')[['batch_drift_max_abs','target_change_mean_abs']].agg(['max','mean'])
control.to_csv(a.HERE/'batch_control_summary.csv')
lines=['# Rings-count observed-class target sensitivity','',
'All six frozen rings-count cells were evaluated with unchanged molecule identities, labels, masks, logits and integer global-fraction policies. Only negative-label molecules were re-attributed to the class-0 logit; positive-label atom scores were copied exactly from the fixed-positive primary cache. The observed-class route is a retrospective diagnostic using true labels, not a deployable label-free policy.','',
'Population A calibrates once on all nonempty-reference calibration molecules within each cell. Label-stratum results evaluate that same policy without subgroup recalibration. Differences below are observed-class minus fixed-positive.','',summary.to_markdown(floatfmt='.6f'),'',
'## Label-stratum results','',sub.to_markdown(floatfmt='.6f'),'',
'## Numerical control','',control.to_markdown(floatfmt='.8g'),'',
'Both targets were evaluated on the complete calibration/test partitions in exactly the same batches as the primary cache. The class-1 control was required to be bitwise equal to every primary atom score before any negative-label position was replaced by class-0 output; all 48 cell/split/method controls passed with maximum absolute difference zero. Thus the measured within-run differences are isolated to the target change and subsequent independent recalibration. Positive-label source scores are exactly unchanged, and differences in their selected outputs arise solely from the recalibrated global policy. An earlier attempt that rebatched negative molecules failed its numerical tolerance for GIN and is archived separately; none of those results enter this comparison.','',
'## Scope','',
'This isolates the only task whose supplied nonempty references contain negative-label molecules. On the other ten tasks, all nonempty-reference molecules have positive labels, so observed-class and fixed-positive targets agree on that reference population. The check does not establish chemical faithfulness, remove the semantic difference between an all-ring reference and a label for more than four rings, or provide class-conditional CRC guarantees. It does not reproduce every historical observed-class run or separate all historical numerical drift.']
(a.HERE/'target_sensitivity_report.md').write_text('\n'.join(lines),encoding='utf-8')
(a.HERE/'analysis_status.json').write_text(json.dumps({'complete':True,'cells':6,'paired_primary_rows':len(rows),'paired_strata_rows':len(strata),'identity_checks':len(identities),'max_class1_control_drift':float(controls.batch_drift_max_abs.max())},indent=2),encoding='utf-8')
print(summary.to_string(),flush=True)
