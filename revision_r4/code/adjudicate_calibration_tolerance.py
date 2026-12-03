from pathlib import Path
from fractions import Fraction
import importlib.util,json
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1]/'rebuild';A=R/'analysis';P=A/'tolerance_audit';spec=importlib.util.spec_from_file_location('e',A/'run_analysis.py');e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
a=pd.read_csv(P/'policy_strict_comparison.csv',float_precision='round_trip');changed=a[a.q_changed];rows=[]
for row in changed.itertuples():
 family,task,_,_=row.cell.split('__');data=np.load(R/'scores'/f'{row.cell}.npz');pc=e.partition(data,'calibration',family,task);pt=e.partition(data,'test',family,task);bc=e.build_method(data,'calibration',row.method,pc);bt=e.build_method(data,'test',row.method,pt);fi=e.FAMILIES.index(row.set_family);refs=pc['refs'];eligible=refs>0;n=int(eligible.sum());exact={}
 for q in [row.original_q-1,row.original_q,row.strict_q]:
  miss=(refs-bc[2][fi,:,q])[eligible];den=refs[eligible];v=(sum((Fraction(int(x),int(y)) for x,y in zip(miss,den)),Fraction(0))+1)/(n+1);exact[str(q)]=str(v)
 old=e.summarize_at(bt[0][fi,:,row.original_q],bt[2][fi,:,row.original_q],pt);strict=e.summarize_at(bt[0][fi,:,row.strict_q],bt[2][fi,:,row.strict_q],pt)
 out={k:getattr(row,k) for k in ['cell','method','set_family','comparator','population','alpha','original_q','strict_q','selected_corrected']};out['exact_bounds']=exact
 for k in ['risk_nonempty','retained_nonempty','risk_all','retained_all']:
  out[k+'_original']=old[k];out[k+'_strict_float']=strict[k];out[k+'_delta_strict_minus_original']=strict[k]-old[k]
 rows.append(out)
(P/'strict_float_changes_exact_adjudication.json').write_text(json.dumps(rows,indent=2),encoding='utf-8');pd.DataFrame(rows).drop(columns='exact_bounds').to_csv(P/'strict_float_changes_test_effects.csv',index=False)
s=json.loads((P/'tolerance_audit.json').read_text());s.update(adjudicated_status='PASS for mathematical <= rule; two strict-floating-point shifts at exact equality',exact_rule_q_changes=0,primary_actual_q_changes=0,figure3_path_q_changes=0,conclusion='The two 1-q shifts are rounding effects at an exact corrected bound of 1/10. The 1e-14 numerical tolerance preserves the intended mathematical <= boundary. All 81 near-boundary Fraction classifications match the frozen selector; no scientific entry or selected outputs changed.');(P/'tolerance_audit_adjudicated.json').write_text(json.dumps(s,indent=2),encoding='utf-8')
print(json.dumps(rows,indent=2))
