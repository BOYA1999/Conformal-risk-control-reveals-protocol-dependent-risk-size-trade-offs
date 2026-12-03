from pathlib import Path
from fractions import Fraction
import importlib.util,json,time,argparse
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--split',type=int,required=True);args=parser.parse_args()
A=ROOT/'analysis'/f'split_{args.split}';OUT=A/'tolerance_audit';OUT.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('frozen',ROOT/'source/run_analysis.py');e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
all_rows=[];exact_rows=[];started=time.perf_counter()
for path in sorted((ROOT/'scores'/f'split_{args.split}').glob('*.npz')):
 cell=path.stem;family,task,_,_=cell.split('__');data=np.load(path);part=e.partition(data,'calibration',family,task);refs=part['refs']
 old=pd.read_csv(A/'cells'/cell/'operating_points.csv',float_precision='round_trip');policy=pd.read_csv(A/'cells'/cell/'policy_path.csv',float_precision='round_trip')
 targets=old[['method','set_family','comparator','population','alpha','q','fallback']].copy();targets['record_type']='operating'
 p=policy[['method','alpha','q','fallback']].copy();p['set_family']='global_fraction';p['comparator']='actual';p['population']='A';p['record_type']='policy_path';targets=pd.concat([targets,p],ignore_index=True)
 cache={}
 for method in e.METHODS:
  built=e.build_method(data,'calibration',method,part);requests=targets[targets.method==method]
  for (fam,comp,pop),g in requests.groupby(['set_family','comparator','population']):
   fi=e.FAMILIES.index(fam);k=built[0][fi];hits=built[1][fi] if comp=='actual' else built[2][fi] if comp=='matched_random' else np.minimum(k,refs[:,None]);eligible=refs>0 if pop=='A' else np.ones(len(refs),bool);n=int(eligible.sum());loss=e.losses(hits,refs);corrected=(loss[eligible].sum(0)+1)/(n+1)
   for row in g.itertuples():
    strict=np.flatnonzero(corrected<=row.alpha) if n else [];relaxed=np.flatnonzero(corrected<=row.alpha+1e-14) if n else [];qs=int(strict[0]) if len(strict) else 100;qr=int(relaxed[0]) if len(relaxed) else 100
    assert qr==row.q and (not bool(len(relaxed)))==row.fallback
    all_rows.append(dict(cell=cell,record_type=row.record_type,method=method,set_family=fam,comparator=comp,population=pop,alpha=row.alpha,original_q=int(row.q),strict_q=qs,q_changed=qs!=row.q,fallback_changed=(not bool(len(strict)))!=row.fallback,selected_corrected=float(corrected[row.q]),previous_corrected=float(corrected[row.q-1]) if row.q else np.nan))
    for q in [int(row.q)]+([int(row.q)-1] if row.q else []):
     if abs(corrected[q]-row.alpha)>1e-12:continue
     key=(method,fam,comp,pop,q,str(row.alpha))
     if key in cache:continue
     cache[key]=True
     totals=np.bincount(refs[eligible],weights=(refs-hits[:,q])[eligible].astype(np.int64));summed=sum((Fraction(int(totals[r]),r) for r in np.flatnonzero(totals) if r>0),Fraction(0));bound=(summed+1)/(n+1);alpha=Fraction(str(row.alpha));passed=bound<=alpha
     exact_rows.append(dict(cell=cell,method=method,set_family=fam,comparator=comp,population=pop,alpha=row.alpha,q=q,n=n,floating_corrected=float(corrected[q]),exact_numerator=bound.numerator,exact_denominator=bound.denominator,exact_minus_alpha_numerator=(bound-alpha).numerator,exact_minus_alpha_denominator=(bound-alpha).denominator,exact_feasible=passed,expected_feasible=(q==row.q),classification_matches=passed==(q==row.q)))
  del built
 print(cell,'checked',len(targets),flush=True)
 pd.DataFrame(all_rows).to_csv(OUT/'policy_strict_comparison.csv',index=False);pd.DataFrame(exact_rows).to_csv(OUT/'near_boundary_exact_fractions.csv',index=False)
result={'status':'PASS' if not any(x['q_changed'] or x['fallback_changed'] for x in all_rows) and all(x['classification_matches'] for x in exact_rows) else 'REVIEW','cells':len(set(x['cell'] for x in all_rows)),'operating_records':sum(x['record_type']=='operating' for x in all_rows),'path_records':sum(x['record_type']=='policy_path' for x in all_rows),'q_changes':sum(x['q_changed'] for x in all_rows),'fallback_changes':sum(x['fallback_changed'] for x in all_rows),'near_boundary_exact_fraction_checks':len(exact_rows),'exact_fraction_classification_mismatches':sum(not x['classification_matches'] for x in exact_rows),'seconds':time.perf_counter()-started,'scope':'Reconstructed all calibration scores-to-counts and integer reference hits from primary cache; replayed frozen <=alpha+1e-14 and compared strict <=alpha. Fraction audit sums integer missed counts grouped by reference cardinality, using decimal alpha as exact rational, at selected or immediately preceding candidates within 1e-12 of alpha. Frozen analysis entry and results unchanged.'}
(OUT/'tolerance_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)

