from pathlib import Path
import pandas as pd,numpy as np,json,hashlib
from sklearn.metrics import roc_auc_score,average_precision_score
R=Path(__file__).resolve().parent;O=R/'paper_evidence/close_prediction'
s=json.loads((O/'execution_summary.json').read_text());p=pd.read_csv(O/'predictions_official_rows.csv',float_precision='round_trip');u=pd.read_csv(O/'predictions_unique.csv',float_precision='round_trip');f=pd.read_parquet(R/'inputs/k4_2ar_split.parquet',columns=['ID','y','split_close_set']);f=f[f.split_close_set=='test'];assert p.ID.tolist()==f.ID.tolist() and p.y.tolist()==f.y.tolist();assert u.ID.tolist()==f.drop_duplicates('ID').ID.tolist()
for x,m in zip([u,p],s['metrics']):
    assert roc_auc_score(x.y,x.logit)==m['continuous_logit_auroc'] and average_precision_score(x.y,x.logit)==m['continuous_logit_ap']
    hard=(x.source_sigmoid_probability_float32>.5).astype(int);tpr=hard[x.y==1].mean();tnr=(1-hard[x.y==0]).mean();assert abs((tpr+tnr)/2-m['source_thresholded_auc'])<1e-15
result={'status':'PASS','official_row_order_labels_exact_to_raw_cohort':True,'unique_ID_order_exact_to_raw_first_occurrence':True,'saved_logit_continuous_AUROC_AP_exact':True,'thresholded_AUROC_equals_balanced_accuracy':True,'new_prediction_not_explanation_validation':True,'files':[{'file':p.name,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in [O/'predictions_unique.csv',O/'predictions_official_rows.csv',O/'prediction_metrics.csv',R/'predict_close_cohort.py']]}
(O/'independent_saved_output_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
