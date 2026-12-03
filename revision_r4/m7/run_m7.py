import argparse
parser = argparse.ArgumentParser(description='Reconstruct source Grad-CAM, PharmacoScore populations and calibrated atom sets.')
parser.add_argument('--pilot', action='store_true', help='Run the 64-molecule execution smoke only.')
args = parser.parse_args()
import torch
import contextlib, hashlib, importlib.util, io, json, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem, rdBase
from sklearn.metrics import roc_auc_score, average_precision_score
from torch_geometric.data import Data, Batch

R = Path(__file__).resolve().parent
O = R / 'outputs'
O.mkdir(parents=True, exist_ok=True)
from fetch_assets import verify_assets
verify_assets()
U = R / 'upstream/pharmaco-explainer-f40599677e52574b86d8e7ccc6dc842471519cbd'
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def save(name, value):
    (O / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

adapter = module('historical_adapter', R / 'historical_adapter.py')
src_model = module('gcn_model', U / 'src/training/mat/gcn_model.py')
sys.modules['gcn_model'] = src_model
src_score = module('source_score', U / 'src/explainability/check_explainability_gcn.py')
src_score.device = torch.device('cpu')
src_graph = module('source_graph', U / 'src/dataset_preparation/graph_generation.py')
src_eval = module('source_eval', U / 'src/explainability/calculate_pharmacoscore.py')

started = time.perf_counter()
manifest = adapter.input_manifest()
checkpoint = torch.load(R / 'inputs/best_model_gcn_split_close_set.pth', map_location='cpu', weights_only=False)
hp = checkpoint['hyperparams']
source_model = src_model.GCN(input_dim=42, use_hooks=True, **{k: hp[k] for k in ['model_dim','n_layers','dropout_rate','fc_hidden_dim','num_fc_layers']}, concat_conv_layers=hp.get('concat_conv_layers',1))
source_model.load_state_dict(checkpoint['state_dict'], strict=True)
source_model.eval()
other_model, _ = adapter.load_model(use_hooks=True)
eligible, selected = adapter.freeze_slice()
selected.to_csv(O / 'selected_slice.csv', index=False)
chosen = eligible.loc[eligible.ID.isin(set(selected.ID))].merge(selected[['ID','selection_rank']],on='ID',validate='one_to_one').sort_values(['split','selection_rank'],kind='stable')
pilot = args.pilot
rows = chosen.head(64) if pilot else pd.concat([chosen.loc[chosen.split=='val'], eligible.loc[eligible.split=='test']]).drop_duplicates('ID')
selected_lookup = set(selected.ID)

raw_split = pq.read_table(R / 'inputs/k4_2ar_split.parquet', columns=['ID','split','split_close_set','y']).to_pandas()
raw_labels = pq.read_table(R / 'inputs/k4_2ar_labels.parquet', columns=['ID','y_true','y']).to_pandas()
counts = {'raw_split_rows':len(raw_split), 'official_test_rows':int((raw_split.split=='test').sum()), 'official_test_unique_ids':int(raw_split.loc[raw_split.split=='test','ID'].nunique()), 'label_rows':len(raw_labels), 'eligible_counts':eligible.groupby('split').size().to_dict(), 'hyperparameters':hp}
exact = {'graphs':0,'features_equal':True,'edges_equal':True,'activations_equal':True,'gradients_equal':True,'scores_equal':True,'max_score_absolute_delta':0.,'max_single_batch_absolute_delta':0.,'max_single_batch_auc_delta':0.,'n_paired':0,'n_single_batch':0}
outputs=[]
scoring_started=time.perf_counter()
for start in range(0,len(rows),32):
    chunk=rows.iloc[start:start+32]
    graphs=[]
    for row in chunk.itertuples(index=False):
        g,mol=adapter.graph_from_smiles(row.smiles)
        x,edge,attr=src_graph.make_ligand_graphs(mol)
        assert torch.equal(x,g.x) and torch.equal(edge,g.edge_index)
        assert len(row.y_true)==mol.GetNumAtoms() and set(row.y_true)=={0,1}
        graphs.append(Data(x=x,edge_index=edge,edge_attr=attr))
        exact['graphs']+=1
    batch=Batch.from_data_list(graphs)
    _,scores=src_score.identify_influential_nodes_gcn_gradcam(source_model,batch)
    activations=source_model.final_conv_acts.detach().clone()
    gradients=source_model.final_conv_grads.detach().clone()
    logits=source_model(batch).detach().reshape(-1).numpy()
    if pilot or any(identifier in selected_lookup for identifier in chunk.ID):
        other_model.zero_grad(set_to_none=True)
        other_logits=other_model(Batch.from_data_list(graphs))
        other_logits.sum().backward()
        alt=(other_model.final_conv_grads*other_model.final_conv_acts).sum(1).detach().numpy()
        assert torch.equal(activations,other_model.final_conv_acts.detach())
        assert torch.equal(gradients,other_model.final_conv_grads.detach())
        assert np.array_equal(scores,alt)
        exact['n_paired']+=len(graphs)
    ptr=batch.ptr.numpy()
    for i,row in enumerate(chunk.itertuples(index=False)):
        s=scores[ptr[i]:ptr[i+1]].copy()
        y=np.asarray(row.y_true,dtype=np.int8)
        if start==0 and i<16:
            _,single=src_score.identify_influential_nodes_gcn_gradcam(source_model,Batch.from_data_list([graphs[i]]))
            exact['max_single_batch_absolute_delta']=max(exact['max_single_batch_absolute_delta'],float(np.max(np.abs(s-single))))
            exact['max_single_batch_auc_delta']=max(exact['max_single_batch_auc_delta'],float(abs(roc_auc_score(y,s)-roc_auc_score(y,single))))
            assert np.allclose(s,single,atol=1e-6,rtol=1e-5)
            assert abs(roc_auc_score(y,s)-roc_auc_score(y,single))<=1e-3
            exact['n_single_batch']+=1
        outputs.append({'ID':str(row.ID),'split':row.split,'selected_slice':row.ID in selected_lookup,'n_atoms':len(y),'reference_atoms':int(y.sum()),'reference_fraction':float(y.mean()),'y_true':y.tolist(),'source_score':s.astype(float).tolist(),'logit':float(logits[i]),'atom_auc':float(roc_auc_score(y,s)),'atom_ap':float(average_precision_score(y,s))})
    if start%1024==0:
        print(json.dumps({'completed':min(start+32,len(rows)),'total':len(rows),'seconds':time.perf_counter()-started}),flush=True)
frame=pd.DataFrame(outputs)
name='pilot' if pilot else 'full'
frame.to_parquet(O / f'{name}_attributions.parquet',index=False)
frame.drop(columns=['y_true','source_score']).to_csv(O / f'{name}_per_molecule.csv',index=False)
summary={'mode':name,'manifest':manifest,'counts':counts,'paired_check':exact,'seconds':time.perf_counter()-started,'python':sys.version,'torch':torch.__version__,'rdkit':rdBase.rdkitVersion,'platform':platform.platform(),'strict_shape_check':True,'target':'pre-sigmoid scalar positive logit','hook':'concatenated post-ReLU outputs of all convolution layers when concat_conv_layers=true','score':'signed sum over channels of elementwise activation and logit-gradient; no postprocessing ReLU or normalization','tolerances_frozen_before_run':{'same_batch_adapter_score_absolute':0.0,'single_batch_score_atol':1e-6,'single_batch_score_rtol':1e-5,'single_batch_auc':1e-3}}
if pilot:
    summary['scoring_seconds']=time.perf_counter()-scoring_started
    summary['estimated_scoring_seconds_for_24581']=summary['scoring_seconds']*24581/len(frame)
    save('pilot_summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    sys.exit(0)

metrics=[]
source_test=raw_split.loc[raw_split.split=='test',['ID']].merge(frame.loc[frame.split=='test'],on='ID',how='inner',validate='many_to_one')
for population,f in [('validation_512',frame.loc[(frame.split=='val')&frame.selected_slice]),('test_512',frame.loc[(frame.split=='test')&frame.selected_slice]),('test_eligible_unique',frame.loc[frame.split=='test']),('test_source_rows_eligible',source_test)]:
    metrics.append({'population':population,'n':len(f),'mean_atom_auc':float(f.atom_auc.mean()),'mean_atom_ap':float(f.atom_ap.mean()),'mean_reference_fraction':float(f.reference_fraction.mean())})
    dest=O/'source_evaluator'/population
    ap=dest/'results/shap/k4_2ar'
    lp=dest/'data/k4_2ar'
    ap.mkdir(parents=True,exist_ok=True)
    lp.mkdir(parents=True,exist_ok=True)
    f[['ID','source_score']].rename(columns={'source_score':'atom_importances'}).to_parquet(ap/'gcn_close_aggregate_mean.parquet',index=False)
    raw_labels.to_parquet(lp/'k4_2ar_labels.parquet',index=False)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        src_eval.calculate_pharmacoscore(str(dest),'k4_2ar','gcn','close','mean')
    text=out.getvalue()
    (dest/'source_evaluator_stdout.txt').write_text(text,encoding='utf-8')
    assert f'Valid IDs:  {len(f)}' in text and f'Mean ROC:   {f.atom_auc.mean():.4f}' in text
pd.DataFrame(metrics).to_csv(O/'pharmacoscore_populations.csv',index=False)

cal=frame.loc[(frame.split=='val')&frame.selected_slice]
test=frame.loc[(frame.split=='test')&frame.selected_slice]
curves=[]
setrows=[]
crc=[]
def scores_for(row,method):
    if method=='source_signed':return np.asarray(row.source_score)
    if method=='source_relu_sensitivity':return np.maximum(np.asarray(row.source_score),0)
    if method=='random':return adapter.random_scores(row.ID,row.n_atoms)
    return np.asarray(row.y_true)
def values(f,method,q,tie):
    rr=[]
    for row in f.itertuples(index=False):
        y=np.asarray(row.y_true)
        s=scores_for(row,method)
        k=(q*len(y)+99)//100
        order=np.lexsort((np.arange(len(y)),-s))
        idx=order[:k]
        if method=='source_schedule_oracle':
            source=np.asarray(row.source_score)
            source_order=np.lexsort((np.arange(len(y)),-source))
            if tie=='inclusive' and 0<k<len(y):k=int(np.sum(source>=source[source_order[k-1]]))
            idx=order[:k]
        elif tie=='inclusive' and 0<k<len(y):idx=np.flatnonzero(s>=s[order[k-1]])
        risk=1-float(y[idx].sum())/float(y.sum())
        rr.append({'ID':row.ID,'risk':risk,'retained_fraction':len(idx)/len(y),'selected_atoms':len(idx)})
    return pd.DataFrame(rr)
for tie in ['index','inclusive']:
    for method in ['source_signed','source_relu_sensitivity','random','reference_first','source_schedule_oracle']:
        chosen_q=None
        for q in range(101):
            v=values(cal,method,q,tie)
            risk=float(v.risk.mean())
            bound=(len(v)*risk+1)/(len(v)+1)
            curves.append({'tie':tie,'method':method,'q':q,'cal_risk':risk,'crc_bound':bound,'cal_size':float(v.retained_fraction.mean())})
            if chosen_q is None and bound<=0.1:chosen_q=q
        assert chosen_q is not None
        v=values(test,method,chosen_q,tie)
        v['method']=method
        v['tie']=tie
        setrows.append(v)
        crc.append({'tie':tie,'method':method,'q':chosen_q,'n_cal':len(cal),'n_test':len(test),'cal_crc_bound':next(x['crc_bound'] for x in curves if x['tie']==tie and x['method']==method and x['q']==chosen_q),'test_risk':float(v.risk.mean()),'test_size':float(v.retained_fraction.mean()),'test_all_selected_count':int((v.retained_fraction==1).sum())})
pd.DataFrame(curves).to_csv(O/'crc_calibration_curves.csv',index=False)
pd.DataFrame(crc).to_csv(O/'crc_summary.csv',index=False)
pd.concat(setrows).to_csv(O/'crc_test_molecules.csv',index=False)
summary.update({'metrics':metrics,'crc':crc,'seconds':time.perf_counter()-started,'source_evaluator':'unmodified function executed for each population; per-atom scalar aggregate equals its single score; exact shape alignment enforced before evaluator','published_checkpoint_specific_pharmacoscore':'Source SI Table S5 reports GCN GradCAM Close K4_2ar 0.467 +/- 0.193; the reconstructed official-row mean differs. See README.md and the source-paper alignment audit; exact published-mean reproduction is not claimed','full_test_scope':'all unique IDs in available label table assigned official test with nonconstant binary aligned atom labels; excludes 354570-row all-class prediction denominator'})
save('execution_summary.json',summary)
print(json.dumps(summary,ensure_ascii=False),flush=True)



