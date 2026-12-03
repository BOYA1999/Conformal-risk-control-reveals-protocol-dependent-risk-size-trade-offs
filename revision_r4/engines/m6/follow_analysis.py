import argparse, hashlib, importlib.util, json, time
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('analysis_engine',R/'source/run_analysis.py')
A=importlib.util.module_from_spec(spec);spec.loader.exec_module(A)
O=R/'analysis';O.mkdir(exist_ok=True)

def summarize():
    frames=[]
    for split in range(5):
        for file in (O/f'split_{split}'/'cells').glob('*/operating_points.csv'):
            f=pd.read_csv(file)
            f=f.loc[(f.alpha==.1)&(f.population=='A')&(f.set_family=='global_fraction')&(f.comparator=='actual')]
            f['official_split']=split;frames.append(f)
    if not frames:return
    cells=pd.concat(frames,ignore_index=True)
    cells.to_csv(O/'stability_cell_points.csv',index=False)
    metrics=['retained_nonempty','retained_all','risk_nonempty','risk_all','q']
    for name,keys in [('task',['task','method']),('task_architecture',['task','model','method']),('split',['official_split','method']),('seed',['seed','method'])]:
        out=cells.groupby(keys)[metrics].agg(['count','mean','std','min','max'])
        out.columns=['_'.join(x) for x in out.columns]
        out.reset_index().to_csv(O/f'stability_{name}_summary.csv',index=False)
    panel=[]
    for label,include in [('seven_bxaic',cells),('four_without_BPX',cells.loc[~cells.task.isin(['B','P','X'])])]:
        balanced=include.groupby(['official_split','seed','task','method'])[metrics].mean().groupby(['official_split','seed','method'])[metrics].mean().reset_index()
        balanced['panel']=label;panel.append(balanced)
    panel=pd.concat(panel,ignore_index=True)
    panel['budget_rank_all_comparators']=panel.groupby(['panel','official_split','seed']).retained_nonempty.rank(method='min')
    use=panel.method.isin(['ig','gradinput','saliency','occlusion'])
    panel.loc[use,'budget_rank_four_methods']=panel.loc[use].groupby(['panel','official_split','seed']).retained_nonempty.rank(method='min')
    panel.to_csv(O/'stability_split_seed_panels.csv',index=False)
    panel.groupby(['panel','method'])[metrics+['budget_rank_all_comparators','budget_rank_four_methods']].agg(['count','mean','std','min','max']).to_csv(O/'stability_panel_summary.csv')
    complete=cells[['official_split','cell']].drop_duplicates()
    summary={'status':'complete' if len(complete)==210 else 'partial','expected_cells':210,'analyzed_cells':len(complete),'split_counts':complete.groupby('official_split').size().to_dict(),'seed_values':sorted(cells.seed.unique().tolist()),'analysis_code_sha256':hashlib.sha256((R/'source/run_analysis.py').read_bytes()).hexdigest(),'scope':'B-XAIC only; independently calibrated population A global-fraction alpha0.10 descriptive split/seed variation; cells and resplit molecules are not independent external replications'}
    (O/'stability_status.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')

def scan():
    changed=False
    for record in sorted((R/'cells').glob('*.json')):
        meta=json.loads(record.read_text(encoding='utf-8'))
        cache=R/meta['cache'];A.HERE=O/f'split_{meta["official_split"]}'
        done=A.HERE/'cells'/cache.stem/'complete.json'
        if done.exists():
            previous=json.loads(done.read_text(encoding='utf-8'))
            assert previous['input_sha256']==meta['cache_sha256']
            assert previous['code_sha256']==hashlib.sha256((R/'source/run_analysis.py').read_bytes()).hexdigest()
            continue
        A.run_cell(cache);changed=True
        n=len(list(O.glob('split_*/cells/*/complete.json')))
        (O/'analysis_progress.json').write_text(json.dumps({'expected_cells':210,'completed_cells':n,'remaining':210-n,'last_completed':meta['cell_id']},indent=2),encoding='utf-8')
    if changed:summarize()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--once',action='store_true');args=parser.parse_args()
    while True:
        scan()
        if args.once or ((R/'outputs/training_grid_completed.json').exists() and len(list(O.glob('split_*/cells/*/complete.json')))==210):
            summarize();break
        time.sleep(15)


