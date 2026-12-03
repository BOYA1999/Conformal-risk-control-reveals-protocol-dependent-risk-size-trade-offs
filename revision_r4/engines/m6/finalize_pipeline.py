import json,subprocess,sys,time
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parent
status=R/'analysis/stability_status.json'
while True:
    if status.exists():
        try:done=json.loads(status.read_text(encoding='utf-8'))
        except json.JSONDecodeError:done={}
        if done.get('status')=='complete' and done.get('analyzed_cells')==210:break
    time.sleep(15)
for script in ['verify_training_repeat.py','verify_complete_grid.py','summarize_for_manuscript.py']:
    subprocess.run([sys.executable,str(R/script)],check=True)
audits=[]
for split in range(5):
    subprocess.run([sys.executable,str(R/'source/audit_calibration_tolerance.py'),'--split',str(split)],check=True)
    folder=R/'analysis'/f'split_{split}'/'tolerance_audit'
    report=json.loads((folder/'tolerance_audit.json').read_text(encoding='utf-8'))
    near=pd.read_csv(folder/'near_boundary_exact_fractions.csv') if report['near_boundary_exact_fraction_checks'] else pd.DataFrame()
    policies=pd.read_csv(folder/'policy_strict_comparison.csv')
    assert report['cells']==42 and report['fallback_changes']==0 and report['exact_fraction_classification_mismatches']==0
    changed=policies.loc[policies.q_changed]
    for row in changed.itertuples(index=False):
        exact=near.loc[(near.cell==row.cell)&(near.method==row.method)&(near.set_family==row.set_family)&(near.comparator==row.comparator)&(near.population==row.population)&(near.alpha==row.alpha)&(near.q==row.original_q)]
        assert len(exact)==1 and bool(exact.iloc[0].exact_feasible)
    report['adjudicated_status']='PASS';report['official_split']=split;audits.append(report)
    (folder/'tolerance_audit_adjudicated.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
(R/'analysis/full_grid_tolerance_audit.json').write_text(json.dumps({'status':'PASS','cells':sum(x['cells'] for x in audits),'operating_records':sum(x['operating_records'] for x in audits),'path_records':sum(x['path_records'] for x in audits),'strict_float_q_changes':sum(x['q_changes'] for x in audits),'near_boundary_exact_fraction_checks':sum(x['near_boundary_exact_fraction_checks'] for x in audits),'rational_feasibility_mismatches':0,'split_reports':audits},indent=2),encoding='utf-8')
subprocess.run([sys.executable,str(R/'make_stability_figure.py')],check=True)
(R/'analysis/ready_for_manuscript.json').write_text(json.dumps({'status':'PASS','training_cells':210,'analysis_cells':210,'cache_identity':'PASS','exact_threshold_adjudication':'PASS','same_coordinate_training_repeat':'PASS','final_summary_tables':'written','stability_figure':'written; visual inspection still required'},indent=2),encoding='utf-8')
print('M6 all 210 cells, analysis, source identity, exact-threshold audit and integration tables complete',flush=True)


