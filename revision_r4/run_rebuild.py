import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
P=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description='Run the fixed-positive revision pipeline in revision_r4/rebuild.')
parser.add_argument('stage',choices=['preflight','score','analyze','all','aggregate','figures','m7','m6-prepare','m6-pilot','m6-all','m6-analyze','m6-finalize','target','tolerance','m7-paper','m7-audit'])
parser.add_argument('--cells',nargs='+',help='Exact frozen checkpoint stems; omit to require all 66.')
parser.add_argument('--m7-python',help='Python executable for the separately recorded M7 CPU environment')
a=parser.parse_args()
def call(*args):subprocess.run([sys.executable,*map(str,args)],check=True)
def digest(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def primary_weights(cells=None):
 rows=json.loads((P/'provenance/frozen_checkpoints.json').read_text())
 known={Path(r['relative_path']).stem:r for r in rows}
 selected=list(known) if cells is None else cells
 assert selected and set(selected)<=set(known),'Unknown or empty frozen cell selection.'
 for cell in selected:
  r=known[cell];f=P/r['relative_path']
  assert f.exists(),f'Missing frozen checkpoint {r["relative_path"]}; obtain the original artifact, not a fresh substitute.'
  assert digest(f)==r['sha256'],f'Frozen checkpoint hash mismatch: {cell}'
 return selected
for d in ['scores','preflight','analysis','figures']:(P/'rebuild'/d).mkdir(parents=True,exist_ok=True)
if a.stage in ['preflight','score','all']:
 call(P/'fetch_inputs.py','--scope','primary','--verify-only')
 cells=primary_weights(a.cells if a.stage!='preflight' else ['google__benzene__gin__seed42','google__benzene__gcn__seed42','bxaic__rings-count__gin__seed42','bxaic__rings-count__gcn__seed42'])
 call(P/'code/score_fixed_positive.py',*(['--preflight'] if a.stage=='preflight' else ['--cells',*cells]))
if a.stage in ['analyze','all','aggregate']:
 E=P/'rebuild/analysis'
 for f in (P/'engines/analysis').glob('*.py'):shutil.copy2(f,E/f.name)
 if a.stage!='aggregate':
  call(E/'run_analysis.py','--selfcheck')
  paths=sorted((P/'rebuild/scores').glob('*.npz'))
  if a.cells:
   paths=[p for p in paths if p.stem in a.cells]
   assert {p.stem for p in paths}==set(a.cells),'Selected score files are missing.'
  assert paths,'No score caches: run score before analyze.'
  for f in paths:
   marker=E/'cells'/f.stem/'complete.json'
   if marker.exists():
    old=json.loads(marker.read_text());assert old['input_sha256']==digest(f) and old['code_sha256']==digest(E/'run_analysis.py'),f'Stale analysis in {marker.parent}; use a fresh rebuild directory.'
   call(E/'run_analysis.py','--cell',f)
  call(E/'independent_validate.py')
 if a.stage=='aggregate' or len(list((E/'cells').glob('*/complete.json')))==66:
  markers=list((E/'cells').glob('*/complete.json'))
  expected={Path(r['relative_path']).stem for r in json.loads((P/'provenance/frozen_checkpoints.json').read_text())}
  assert {f.parent.name for f in markers}==expected,'Final aggregation requires exactly the original 66 frozen cells.'
  for marker in markers:
   old=json.loads(marker.read_text());cache=P/'rebuild/scores'/f'{marker.parent.name}.npz'
   assert old['input_sha256']==digest(cache) and old['code_sha256']==digest(E/'run_analysis.py'),f'Stale analysis in {marker.parent}; use a fresh rebuild directory.'
  call(E/'run_analysis.py','--aggregate');call(E/'postprocess.py');call(E/'make_summary.py')
if a.stage=='figures':call(P/'code/make_workflow_figures.py')
if a.stage.startswith('m6-'):
 if a.stage in ['m6-prepare','m6-pilot','m6-all']:call(P/'fetch_inputs.py','--scope','bxaic','--verify-only')
 E=P/'rebuild/m6';E.mkdir(exist_ok=True);shutil.copytree(P/'engines/m6',E,dirs_exist_ok=True)
 for folder in ['outputs','cells','checkpoints','scores','diagnostics']:(E/folder).mkdir(exist_ok=True)
 if a.stage=='m6-prepare':
  shutil.copy2(E/'expected_grid.json',E/'outputs/expected_grid.json');call(E/'run_training_grid.py','--prepare');call(E/'verify_inputs.py')
 if a.stage=='m6-pilot':call(E/'run_training_grid.py','--pilot')
 if a.stage=='m6-all':call(E/'run_training_grid.py','--run-all');call(E/'follow_analysis.py','--once');call(E/'finalize_pipeline.py')
 if a.stage=='m6-analyze':call(E/'follow_analysis.py','--once')
 if a.stage=='m6-finalize':
  assert json.loads((E/'analysis/stability_status.json').read_text())['analyzed_cells']==210;call(E/'finalize_pipeline.py')
if a.stage=='target':
 E=P/'rebuild/target_sensitivity';(E/'scores').mkdir(parents=True,exist_ok=True);(E/'analysis').mkdir(exist_ok=True)
 cells=[r['relative_path'].split('/')[-1][:-3] for r in json.loads((P/'provenance/frozen_checkpoints.json').read_text()) if '__rings-count__' in r['relative_path']]
 primary_weights(cells)
 assert len(cells)==6 and all((P/'rebuild/scores'/f'{c}.npz').exists() and (P/'rebuild/analysis/cells'/c/'complete.json').exists() for c in cells),'Run the six rings-count primary score/analysis cells first.'
 for f in (P/'engines/analysis').glob('*.py'):shutil.copy2(f,P/'rebuild/analysis'/f.name)
 call(P/'code/score_target_sensitivity.py');call(P/'rebuild/analysis/target_sensitivity_driver.py')
 shutil.copy2(P/'engines/analysis/target_independent_validate.py',E/'analysis/independent_validate.py');call(E/'analysis/independent_validate.py')
if a.stage=='tolerance':
 assert len(list((P/'rebuild/scores').glob('*.npz')))==66 and json.loads((P/'rebuild/analysis/analysis_status.json').read_text())['complete'],'Tolerance audit requires the frozen 66-cell analysis.'
 call(P/'code/audit_calibration_tolerance.py');status=json.loads((P/'rebuild/analysis/tolerance_audit/tolerance_audit.json').read_text())
 assert all(status[k]==v for k,v in {'cells':66,'operating_records':22176,'path_records':13200,'q_changes':2,'fallback_changes':0,'near_boundary_exact_fraction_checks':81,'exact_fraction_classification_mismatches':0}.items()),'Frozen audit differs; do not apply fixed-case adjudication.'
 call(P/'code/adjudicate_calibration_tolerance.py')
if a.stage in ['m7','m7-paper','m7-audit']:
 if not a.m7_python:parser.error('M7 requires --m7-python for its separately recorded CPU environment.')
 E=P/'rebuild/m7';E.mkdir(exist_ok=True)
 for f in (P/'m7').glob('*.py'):shutil.copy2(f,E/f.name)
 for name in ['asset_sources.json','upstream_files_sha256.json']:shutil.copy2(P/'m7'/name,E/name)
 def m7call(name):subprocess.run([a.m7_python,str(E/name)],check=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'-1'})
 if a.stage=='m7':
  for folder in ['inputs','upstream']:shutil.copytree(P/'m7'/folder,E/folder,dirs_exist_ok=True)
  (E/'outputs').mkdir(exist_ok=True)
  for name in ['run_m7.py','verify_m7.py','new_policy_controls.py']:m7call(name)
  call(E/'make_figure.py')
 if a.stage in ['m7','m7-paper']:
  assert (E/'outputs/full_attributions.parquet').exists();(E/'paper_evidence').mkdir(exist_ok=True)
  for name in ['audit_published_value.py','audit_split_membership.py']:m7call(name)
 if a.stage=='m7-audit':
  assert (E/'outputs/execution_summary.json').exists();(E/'paper_evidence').mkdir(exist_ok=True)
  for name in ['predict_close_cohort.py','verify_close_prediction.py','audit_environment.py','audit_allclass_membership.py']:m7call(name)
