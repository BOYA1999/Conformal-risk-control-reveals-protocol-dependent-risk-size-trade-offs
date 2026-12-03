from pathlib import Path
import pandas as pd,json
R=Path(__file__).resolve().parent; E=R/'paper_evidence'; E.mkdir(parents=True,exist_ok=True)
l=pd.read_parquet(R/'inputs/k4_2ar_labels.parquet',columns=['ID'])
f=pd.read_parquet(R/'inputs/k4_2ar_split.parquet',columns=['ID','split','split_close_set'])
p=f[f.ID.isin(set(l.ID))].copy(); p['same']=p.split.eq(p.split_close_set)
u=p.drop_duplicates('ID'); selected=pd.read_csv(R/'outputs/selected_slice.csv'); chosen=selected[['ID','split']].merge(u[['ID','split_close_set']],on='ID',validate='one_to_one'); assert len(chosen)==1024
p.groupby(['split','split_close_set'],dropna=False).size().rename('official_positive_rows').reset_index().to_csv(E/'positive_split_membership_crosstab_rows.csv',index=False)
u.groupby(['split','split_close_set'],dropna=False).size().rename('unique_positive_ids').reset_index().to_csv(E/'positive_split_membership_crosstab_ids.csv',index=False)
p.loc[~p.same].to_csv(E/'positive_split_membership_disagreements.csv',index=False)
result={'status':'PASS' if p.same.all() else 'FAIL','scope':'all raw rows whose ID is in released positive-reference table; base split versus checkpoint training split_close_set','positive_reference_ids':len(l),'matched_unique_ids':u.ID.nunique(),'matched_official_rows':len(p),'disagreeing_unique_ids':p.loc[~p.same,'ID'].nunique(),'disagreeing_rows':int((~p.same).sum()),'base_val_or_test_in_close_train':int(((p.split.isin(['val','test']))&(p.split_close_set=='train')).sum()),'fixed_slice_disagreements':int((~chosen.split.eq(chosen.split_close_set)).sum()),'fixed_slice_validation':int((chosen.split=='val').sum()),'fixed_slice_test':int((chosen.split=='test').sum())}
assert result['status']=='PASS' and result['matched_unique_ids']==result['positive_reference_ids']
(E/'positive_split_membership_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2))
