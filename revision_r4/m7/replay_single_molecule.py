import torch
from pathlib import Path
import importlib.util,json,sys,time
import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger
RDLogger.DisableLog('rdApp.warning')
from torch_geometric.data import Data
R=Path(__file__).resolve().parent; O=R/'paper_evidence'; O.mkdir(parents=True,exist_ok=True)
U=R/'upstream/pharmaco-explainer-f40599677e52574b86d8e7ccc6dc842471519cbd'
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def auc(y,s):
    y=np.asarray(y,bool); s=np.asarray(s,np.float64); z=s[y,None]-s[None,~y]; return float(((z>0)+.5*(z==0)).mean())
torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
m=module('gcn_model',U/'src/training/mat/gcn_model.py'); sys.modules['gcn_model']=m
s=module('s',U/'src/explainability/check_explainability_gcn.py'); s.device=torch.device('cpu')
g=module('g',U/'src/dataset_preparation/graph_generation.py')
c=torch.load(R/'inputs/best_model_gcn_split_close_set.pth',map_location='cpu',weights_only=False); hp=c['hyperparams']
model=m.GCN(input_dim=42,use_hooks=True,**{k:hp[k] for k in ['model_dim','n_layers','dropout_rate','fc_hidden_dim','num_fc_layers','concat_conv_layers']}); model.load_state_dict(c['state_dict']); model.eval()
f=pd.read_parquet(R/'outputs/full_attributions.parquet'); f=f[f.split=='test']
l=pd.read_parquet(R/'inputs/k4_2ar_labels.parquet',columns=['ID','smiles']).set_index('ID')
rows=[]; started=time.perf_counter()
for i,r in enumerate(f.itertuples(),1):
    x,e,a=g.make_ligand_graphs(Chem.MolFromSmiles(l.loc[r.ID,'smiles'])); data=Data(x=x,edge_index=e,edge_attr=a)
    _,v=s.identify_influential_nodes_gcn_gradcam(model,data)
    old=np.asarray(r.source_score,dtype=np.float32); av=auc(r.y_true,v)
    rows.append({'ID':r.ID,'atom_auc_single':av,'atom_auc_batch':r.atom_auc,'auc_delta_single_minus_batch':av-r.atom_auc,'max_absolute_atom_score_difference':float(np.max(np.abs(v-old))),'allclose_original_score_tolerance':bool(np.allclose(v,old,atol=1e-6,rtol=1e-5)),'source_score_single':v.astype(float).tolist()})
    if i==100 or i%1000==0:
        print(json.dumps({'complete':i,'total':len(f),'seconds':time.perf_counter()-started,'estimated_remaining_seconds':(time.perf_counter()-started)*(len(f)-i)/i}),flush=True)
d=pd.DataFrame(rows); d.to_parquet(O/'full_single_molecule_source_replay.parquet',index=False); d.drop(columns='source_score_single').to_csv(O/'single_molecule_comparison.csv',index=False)
raw=pd.read_parquet(R/'inputs/k4_2ar_split.parquet',columns=['ID','split']); off=raw.loc[raw.split=='test',['ID']].merge(d,on='ID',how='inner')
report={'status':'completed','n_unique_test':len(d),'n_official_test_rows':len(off),'seconds':time.perf_counter()-started,'python':sys.executable,'torch':torch.__version__,'source_function_unchanged':True,'input_mode':'one Data graph at a time as source run(); no Batch','score_allclose_atol_1e_6_rtol_1e_5_count':int(d.allclose_original_score_tolerance.sum()),'max_score_absolute_delta':d.max_absolute_atom_score_difference.max(),'n_atom_auc_changed_above_1e_12':int((d.auc_delta_single_minus_batch.abs()>1e-12).sum()),'max_atom_auc_absolute_delta':d.auc_delta_single_minus_batch.abs().max(),'single_unique_pharmacoscore':d.atom_auc_single.mean(),'single_official_row_pharmacoscore':off.atom_auc_single.mean(),'single_official_row_sd_ddof0':off.atom_auc_single.std(ddof=0),'single_official_row_sd_ddof1':off.atom_auc_single.std(ddof=1),'published_mean':.467,'single_official_minus_published':off.atom_auc_single.mean()-.467}
(O/'single_molecule_replay_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2),flush=True)
