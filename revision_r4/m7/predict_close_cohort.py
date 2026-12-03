import torch
from pathlib import Path
import ast,hashlib,importlib.util,json,sys,time
import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger
from sklearn.metrics import roc_auc_score,average_precision_score,accuracy_score,precision_score,recall_score,f1_score
from torch_geometric.data import Data,Batch
R=Path(__file__).resolve().parent;O=R/'paper_evidence/close_prediction';O.mkdir(parents=True,exist_ok=True)
U=R/'upstream/pharmaco-explainer-f40599677e52574b86d8e7ccc6dc842471519cbd'
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
torch.set_num_threads(1);torch.use_deterministic_algorithms(True);RDLogger.DisableLog('rdApp.warning')
for item in json.loads((R/'outputs/execution_summary.json').read_text())['manifest']:
    assert hashlib.sha256((R/'inputs'/item['file']).read_bytes()).hexdigest()==item['sha256']
f=pd.read_parquet(R/'inputs/k4_2ar_split.parquet',columns=['ID','smiles','y','split','split_close_set']);cohort=f[f.split_close_set=='test'].copy();assert cohort.split.eq('test').all();unique=cohort.drop_duplicates('ID');assert set(unique.y)=={0,1}
assert not (set(unique.ID)&set(f.loc[f.split_close_set.isin(['train','val']),'ID']))
m=module('gcn_model',U/'src/training/mat/gcn_model.py');g=module('g',U/'src/dataset_preparation/graph_generation.py');c=torch.load(R/'inputs/best_model_gcn_split_close_set.pth',map_location='cpu',weights_only=False);hp=c['hyperparams']
model=m.GCN(input_dim=42,use_hooks=False,**{k:hp[k] for k in ['model_dim','n_layers','dropout_rate','fc_hidden_dim','num_fc_layers','concat_conv_layers']});model.load_state_dict(c['state_dict'],strict=True);model.eval()
pilot='--pilot' in sys.argv;to_score=unique.head(128) if pilot else unique;rows=[];started=time.perf_counter()
for i in range(0,len(to_score),32):
    part=to_score.iloc[i:i+32];graphs=[]
    for r in part.itertuples():
        mol=Chem.MolFromSmiles(r.smiles);assert mol is not None;x,e,a=g.make_ligand_graphs(mol);graphs.append(Data(x=x,edge_index=e,edge_attr=a))
    with torch.no_grad():logits=model(Batch.from_data_list(graphs)).view(-1);probs=logits.sigmoid()
    for r,z,p in zip(part.itertuples(),logits.tolist(),probs.tolist()):rows.append({'ID':r.ID,'y':int(r.y),'logit':z,'source_sigmoid_probability_float32':p})
    if i%1024==0:print(json.dumps({'completed':min(i+32,len(to_score)),'total':len(to_score),'seconds':time.perf_counter()-started}),flush=True)
d=pd.DataFrame(rows);elapsed=time.perf_counter()-started
if pilot:
    result={'pilot_unique_molecules':len(d),'seconds':elapsed,'full_unique_molecules':len(unique),'estimated_full_prediction_seconds':elapsed*len(unique)/len(d),'cpu_torch_threads':1,'device':'cpu','no_attributions_or_reference_filter':True};(O/'pilot_timing.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2));sys.exit(0)
d.to_csv(O/'predictions_unique.csv',index=False);off=cohort[['ID','y']].merge(d.drop(columns='y'),on='ID',validate='many_to_one');off.to_csv(O/'predictions_official_rows.csv',index=False)
source=U/'src/training/mat/train_gcn.py';node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='calculate_metrics');env={'np':np,'accuracy_score':accuracy_score,'roc_auc_score':roc_auc_score,'precision_score':precision_score,'recall_score':recall_score};exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),env)
metrics=[]
for name,x in [('unique_IDs',d),('official_rows_duplicates_retained',off)]:
    y=x.y.to_numpy();p=x.source_sigmoid_probability_float32.to_numpy();hard=(p>.5).astype(int);src=env['calculate_metrics'](y,p,.5)
    metrics.append({'population':name,'n':len(x),'positive':int(y.sum()),'negative':int((y==0).sum()),'continuous_logit_auroc':roc_auc_score(y,x.logit),'continuous_logit_ap':average_precision_score(y,x.logit),'sigmoid_float32_auroc':roc_auc_score(y,p),'sigmoid_float32_ap':average_precision_score(y,p),'source_thresholded_auc':float(src[1]),'source_accuracy':float(src[0]),'source_precision':float(src[2]),'source_recall':float(src[3]),'thresholded_f1':f1_score(y,hard),'tp':int(src[4]),'fp':int(src[5]),'tn':int(src[6]),'fn':int(src[7]),'threshold_rule':'source float32 sigmoid probability >0.5'})
pd.DataFrame(metrics).to_csv(O/'prediction_metrics.csv',index=False)
labels=pd.read_parquet(R/'inputs/k4_2ar_labels.parquet',columns=['ID','y_true']);constant=set(labels.loc[labels.y_true.map(lambda x:len(set(x))<2),'ID']);included=constant&set(d.ID)
result={'status':'complete','seconds_prediction_only':elapsed,'python':sys.executable,'torch':torch.__version__,'source_checkpoint_sha256':hashlib.sha256((R/'inputs/best_model_gcn_split_close_set.pth').read_bytes()).hexdigest(),'source_thresholded_metric_function':'src/training/mat/train_gcn.py calculate_metrics (unchanged AST function body)','source_metric_file_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'score_input':'structure/features only; no molecular label or reference mask in inference Data','eligibility':'all split_close_set=test rows; no atom-reference filter','constant_reference_positive_ids_included':len(included),'metrics':metrics,'scope':'new source-checkpoint prediction evaluation on Close-selected test cohort; does not validate explanation attribution or resolve published PharmacoScore discrepancy'}
(O/'execution_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2),flush=True)
