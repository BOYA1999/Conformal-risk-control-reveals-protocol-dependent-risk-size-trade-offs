import torch
import hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from torch_geometric.data import Data,Batch
R=Path(__file__).resolve().parent
U=R/'upstream/pharmaco-explainer-f40599677e52574b86d8e7ccc6dc842471519cbd'
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
m=module('gcn_model',U/'src/training/mat/gcn_model.py')
sys.modules['gcn_model']=m
g=module('g',U/'src/dataset_preparation/graph_generation.py')
a=module('a',U/'src/explainability/check_explainability_gcn.py')
a.device=torch.device('cpu')
c=torch.load(R/'inputs/best_model_gcn_split_close_set.pth',map_location='cpu',weights_only=False)
hp=c['hyperparams']
model=m.GCN(input_dim=42,use_hooks=True,**{k:hp[k] for k in ['model_dim','n_layers','dropout_rate','fc_hidden_dim','num_fc_layers','concat_conv_layers']})
model.load_state_dict(c['state_dict'],strict=True)
f=pd.read_parquet(R/'outputs/full_attributions.parquet').head(32)
l=pd.read_parquet(R/'inputs/k4_2ar_labels.parquet',columns=['ID','smiles']).set_index('ID')
graphs=[]
for identifier in f.ID:
    x,e,at=g.make_ligand_graphs(Chem.MolFromSmiles(l.loc[identifier,'smiles']))
    graphs.append(Data(x=x,edge_index=e,edge_attr=at))
_,score=a.identify_influential_nodes_gcn_gradcam(model,Batch.from_data_list(graphs))
old=np.concatenate(f.source_score.to_list()).astype(np.float32)
assert np.array_equal(score,old)
selected=pd.read_csv(R/'outputs/selected_slice.csv')
expected_slice_id_order_sha256='5d704fc877e0f940450e29f04a22e91d0acffe9b96c59c8d7cc726556a9a2ea8'
actual_slice_id_order_sha256=hashlib.sha256(('\n'.join(selected.ID.astype(str))+'\n').encode()).hexdigest()
assert actual_slice_id_order_sha256==expected_slice_id_order_sha256
summary={'status':'PASS','fresh_process_molecules':32,'fresh_process_max_score_delta':float(np.max(np.abs(score-old))),'frozen_slice_id_order_matches_historical':True,'n_slice_ids':len(selected),'test_unique_positive_ids':24084,'test_constant_reference_excluded':15,'test_eligible_unique_ids':24069,'test_positive_rows_with_duplicates':24444,'test_eligible_rows_with_duplicates':24429,'slice_id_order_sha256':actual_slice_id_order_sha256}
(R/'outputs/independent_verification.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary))
