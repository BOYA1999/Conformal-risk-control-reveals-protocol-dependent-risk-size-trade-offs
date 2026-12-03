import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

P=Path(__file__).resolve().parent
op=pd.read_csv(P/'operating_points_all.csv')
curves=pd.read_csv(P/'curves_all.csv')
panel=pd.read_csv(P/'panel_summary.csv')
task=pd.read_csv(P/'task_summary.csv')
methods=['ig','gradinput','saliency','occlusion']
labels={'ig':'IG','gradinput':'GradInput','saliency':'Saliency','occlusion':'Occlusion','random':'Random','reference_first':'Reference-first'}
colors={'ig':'#4477AA','gradinput':'#EE6677','saliency':'#228833','occlusion':'#AA3377'}
tasks=['B','P','X','indole','PAINS','rings-count','rings-max','benzene','logic7','logic8','logic10']
naive=[]
for (cell,method,family),curve in curves.groupby(['cell','method','set_family']):
    curve=curve.set_index('q')
    rows=op[(op.cell==cell)&(op.method==method)&(op.set_family==family)&(op.comparator=='actual')]
    for r in rows.itertuples():
        risk=curve.calibration_risk_nonempty if r.population=='A' else curve.calibration_risk_all
        candidates=risk.index[risk<=r.alpha+1e-14]
        nq=int(candidates[0]) if len(candidates) else 100
        naive.append(dict(cell=cell,family=r.family,task=r.task,method=method,set_family=family,population=r.population,alpha=r.alpha,
            n_calibration=r.n_calibration,crc_q=r.q,naive_q=nq,same_q=r.q==nq,
            crc_retained_nonempty=r.retained_nonempty,naive_retained_nonempty=curve.loc[nq,'test_retained_nonempty'],
            delta_retained_nonempty=r.retained_nonempty-curve.loc[nq,'test_retained_nonempty'],
            crc_retained_all=r.retained_all,naive_retained_all=curve.loc[nq,'test_retained_all'],
            delta_retained_all=r.retained_all-curve.loc[nq,'test_retained_all'],
            crc_risk_nonempty=r.risk_nonempty,naive_risk_nonempty=curve.loc[nq,'test_risk_nonempty'],
            crc_risk_all=r.risk_all,naive_risk_all=curve.loc[nq,'test_risk_all']))
naive=pd.DataFrame(naive)
naive.to_csv(P/'corrected_vs_naive_all.csv',index=False)
ns=[]
for name,sub in {'all11':naive,'eight_without_BPX':naive[~naive.task.isin(['B','P','X'])]}.items():
    keys=['method','set_family','population','alpha']
    summary=sub.groupby(keys).agg(n_cells=('same_q','size'),same_q_fraction=('same_q','mean'),
        mean_delta_retained_nonempty=('delta_retained_nonempty','mean'),max_delta_retained_nonempty=('delta_retained_nonempty','max'),
        mean_delta_retained_all=('delta_retained_all','mean')).reset_index().assign(panel=name)
    ns.append(summary)
pd.concat(ns,ignore_index=True).to_csv(P/'corrected_vs_naive_summary.csv',index=False)
boot=pd.read_csv(P/'paired_task_bootstrap.csv')
boot['non_tied_tasks']=boot.negative_tasks+boot.positive_tasks
boot['exact_sign_p_two_sided']=[binomtest(int(a),int(n),.5).pvalue if n else 1. for a,n in zip(boot.negative_tasks,boot.non_tied_tasks)]
boot['interpretation']='Descriptive finite-panel task directions; shared molecules and two families preclude independent-task population inference; no multiplicity claim.'
boot.to_csv(P/'paired_task_bootstrap_and_sign.csv',index=False)
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.special import expit
predictor=[]
for cell in sorted(op.cell.unique()):
    d=np.load(P.parent/'scores'/f'{cell}.npz')
    for split in ['calibration','test']:
        y=d[f'{split}_labels'];z=d[f'{split}_logits'].astype(float);margin=z[:,1]-z[:,0];prob=expit(margin)
        predictor.append(dict(cell=cell,split=split,n=len(y),positives=int(y.sum()),
            auroc=roc_auc_score(y,margin),ap=average_precision_score(y,margin),
            auroc_sigmoid_float64=roc_auc_score(y,prob),ap_sigmoid_float64=average_precision_score(y,prob),
            accuracy=float((z.argmax(1)==y).mean()),max_abs_logit_margin=float(abs(margin).max()),
            saturated_probability_count=int(((prob==0)|(prob==1)).sum()),
            ranking_score='class1 logit minus class0 logit; numerically avoids sigmoid saturation'))
pd.DataFrame(predictor).to_csv(P/'predictor_metrics.csv',index=False)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})

def save(fig,name):
    fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(P/f'{name}.{ext}',dpi=600,bbox_inches='tight')
    plt.close(fig)

comparison_keys=['cell','family','task','method','set_family','population','alpha']
actual=op[op.comparator=='actual'][comparison_keys+['q','risk_nonempty','risk_all','retained_nonempty','retained_all']]
controls=op[op.comparator.isin(['matched_random','matched_oracle'])].pivot(index=comparison_keys,columns='comparator',values=['q','risk_nonempty','risk_all','retained_nonempty','retained_all'])
controls.columns=['_'.join(c) for c in controls.columns]
comparison=actual.merge(controls.reset_index(),on=comparison_keys)
comparison['oracle_excess']=comparison.retained_nonempty-comparison.retained_nonempty_matched_oracle
comparison['random_minus_actual_budget']=comparison.retained_nonempty_matched_random-comparison.retained_nonempty
comparison.to_csv(P/'schedule_matched_comparisons.csv',index=False)

primary=task[(task.population=='A')&(task.alpha==.1)&(task.comparator=='actual')&(task.set_family=='global_fraction')]
fig,(ax,bx)=plt.subplots(1,2,figsize=(9,4.8),gridspec_kw={'width_ratios':[1.4,1]})
all_methods=methods+['random','reference_first']
mat=primary.pivot(index='task',columns='method',values='retained_nonempty').reindex(index=tasks,columns=all_methods)
im=ax.imshow(mat,vmin=0,vmax=1,cmap='viridis_r',aspect='auto')
ax.set(xticks=np.arange(6),xticklabels=[labels[m] for m in all_methods],yticks=np.arange(11),yticklabels=tasks,title='(a) Budget by task')
ax.tick_params(axis='x',rotation=45,labelsize=8)
ax.axhline(6.5,color='white',lw=2)
for i in range(11):
    for j in range(6):ax.text(j,i,f'{mat.iloc[i,j]:.2f}',ha='center',va='center',fontsize=7.5,color='white' if mat.iloc[i,j]>.6 else 'black')
fig.colorbar(im,ax=ax,label='Mean retained atom fraction',fraction=.046,pad=.04)
for j,(name,sub) in enumerate([('Eight tasks',primary[~primary.task.isin(['B','P','X'])]),('Eleven tasks',primary)]):
    estimates=[];low=[];high=[]
    rng=np.random.default_rng(20261202)
    for m in all_methods:
        vals=sub[sub.method==m].retained_nonempty.to_numpy(); mu=vals.mean()
        b=vals[rng.integers(0,len(vals),(5000,len(vals)))].mean(1)
        estimates.append(mu);low.append(mu-np.quantile(b,.025));high.append(np.quantile(b,.975)-mu)
    bx.errorbar(estimates,np.arange(6)+(j-.5)*.18,xerr=[low,high],fmt='o' if j==0 else 's',ms=4,capsize=2,label=name,color='#4477AA' if j==0 else '#EE6677')
bx.set(yticks=np.arange(6),yticklabels=[labels[m] for m in all_methods],xlabel='Mean retained atom fraction',xlim=(0,1.05),title='(b) Task-macro comparison')
bx.invert_yaxis();bx.legend(frameon=False,fontsize=8);bx.grid(axis='x',alpha=.15)
save(fig,'Figure_primary_comparison')

metrics=pd.read_csv(P/'metric_ordering_task.csv')
fig,axes=plt.subplots(2,2,figsize=(8.2,7.4))
for ax,key,title,better in zip(axes.flat,['atom_auroc','atom_ap','risk_size_area','retained_nonempty'],
    ['(a) Atom AUROC','(b) Atom average precision','(c) Risk-size area','(d) Calibrated atom budget'],['higher','higher','lower','lower']):
    mat=metrics.pivot(index='task',columns='method',values=key).reindex(index=tasks,columns=methods)
    im=ax.imshow(mat,vmin=0,vmax=1,cmap='viridis' if better=='higher' else 'viridis_r',aspect='auto')
    ax.set(xticks=np.arange(4),xticklabels=[labels[m] for m in methods],yticks=np.arange(11),yticklabels=tasks,title=title)
    ax.tick_params(axis='x',labelsize=8)
    for i in range(11):
        for j in range(4):
            v=mat.iloc[i,j];dark=v<.4 if better=='higher' else v>.6
            ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=7,color='white' if dark else 'black')
    fig.colorbar(im,ax=ax,label=f'{better.title()} is better',fraction=.046,pad=.04)
save(fig,'Figure_metric_agreement')

fig,axes=plt.subplots(2,2,figsize=(8.7,6.3))
combinations=[('eight_without_BPX','A','Eight tasks: A','#4477AA'),('eight_without_BPX','B','Eight tasks: B','#66CCEE'),
              ('all11','A','Eleven tasks: A','#AA3377'),('all11','B','Eleven tasks: B','#EE6677')]
for ax,key,title in zip(axes.flat,['risk_nonempty','risk_all','retained_empty','retained_all'],
    ['(a) Nonempty-reference risk','(b) Complete-population risk','(c) Empty-reference atom budget','(d) Complete-population atom budget']):
    for j,(scope,pop,label,color) in enumerate(combinations):
        sub=panel[(panel.panel==scope)&(panel.population==pop)&(panel.alpha==.1)&(panel.comparator=='actual')&(panel.set_family=='global_fraction')].set_index('method')
        ax.bar(np.arange(4)+(j-1.5)*.2,[sub.loc[m,key] for m in methods],width=.19,color=color,label=label)
    ax.set(xticks=np.arange(4),xticklabels=[labels[m] for m in methods],ylim=(0,1.02),title=title)
    ax.tick_params(axis='x',labelsize=8);ax.grid(axis='y',alpha=.15)
axes[0,0].legend(frameon=False,fontsize=7)
save(fig,'Figure_population_comparison')

policy=pd.read_csv(P/'policy_path_panel.csv')
fig,axes=plt.subplots(1,2,figsize=(7.6,3.5))
for ax,scope,title in zip(axes,['eight_without_BPX','all11'],['(a) Eight tasks (B/P/X excluded)','(b) All eleven tasks']):
    for m in methods:
        p=policy[(policy.panel==scope)&(policy.method==m)].sort_values('alpha')
        ax.plot(p.test_retained,p.test_risk,color=colors[m],label=labels[m],lw=1.6)
        for alpha,marker in [(.05,'s'),(.1,'o'),(.2,'^')]:
            v=p[np.isclose(p.alpha,alpha)]
            ax.scatter(v.test_retained,v.test_risk,color=colors[m],marker=marker,s=24)
    ax.set(xlabel='Mean retained atom fraction',ylabel='Observed nonempty-reference risk',title=title,xlim=(0,1),ylim=(0,.55))
    ax.grid(alpha=.15)
axes[0].legend(frameon=False,fontsize=8)
axes[1].legend(handles=[Line2D([0],[0],marker=m,color='grey',ls='',label=f'alpha = {a:.2f}') for a,m in [(.05,'s'),(.1,'o'),(.2,'^')]],frameon=False,fontsize=8)
save(fig,'Figure3_calibration_policy_path')

(P/'figure_captions.md').write_text('''# Figure captions and data sources

Figure 3. Calibration-policy paths for the fixed positive-class attribution target. At each target alpha from .01 to .50 in increments of .01, the global-fraction policy is selected independently for each frozen predictor and explanation method using nonempty-reference calibration molecules (population A). The corresponding complete-test outputs are evaluated on nonempty references, averaged across the six backbone/seed cells within each task, and then averaged equally across (a) the eight tasks excluding B/P/X and (b) all eleven tasks. Squares, circles and triangles highlight alpha=.05,.10,.20 from the same path records. Coordinates are observed test risk and realized atom retention; observed risk is not constrained to equal alpha. The lowest-alpha full-set fallback cases remain in the underlying records. Source: policy_path_all.csv and policy_path_panel.csv.

Figure 4. Primary atom-budget comparison at alpha=.10. (a) Mean nonempty-reference atom retention for each task, after averaging the two backbones and three seeds. The white divider separates the seven B-XAIC tasks from the four Graph Attribution tasks. (b) Equal-task means for the eight-task and eleven-task panels; bars denote descriptive 95% percentile intervals from 5,000 task-cluster resamples with seed 20261202, conditional on the fitted predictors and calibration samples. All policies use the fixed positive-class target, integer global fractions and population-A calibration. Random rankings are deterministic and independent of labels and references; reference-first rankings access the reference and are diagnostic controls. Shared source molecules and two benchmark families limit population inference. Sources: task_summary.csv and operating_points_all.csv.

Figure S1. Unthresholded metrics and the calibrated operating point. Each cell averages two backbones and three seeds within a task. Panels show (a) atom AUROC, (b) atom average precision, (c) the trapezoidal area of the 101-point nonempty-reference risk-versus-realized-size curve, and (d) global-fraction atom retention at alpha=.10 under population-A calibration. Higher AUROC/AP and lower risk-size area/budget indicate better performance under their respective definitions. AUROC excludes empty and all-atom references; AP excludes empty references. Defined and undefined molecule counts are reported in the supplement. The metrics need not induce identical rankings. Sources: metric_ordering_task.csv, atom_metrics_all.csv and curves_all.csv.

Figure 5. Conditional and complete-population calibration have different estimands. Four methods are compared at alpha=.10 using the same positive-class score caches and global-fraction family. Population A calibrates on nonempty references; population B calibrates on all molecules with supplied empty-reference loss set to zero. Panels show (a) nonempty-reference risk, (b) complete-population risk, (c) atom retention among supplied empty references and (d) atom retention over the complete population. Eight-task and eleven-task results use equal-task macro averaging. Lower population-B overall risk or budget does not imply improved conditional reference recovery: rare nonempty references can dilute the complete-population loss. All test outputs are generated without label or reference-membership gating. Source: panel_summary.csv, with denominators in operating_points_all.csv.

Figure S2. Alternative set constructions with independent calibration. Each method is evaluated under integer global fractions, minmax thresholds and cumulative nonnegative attribution mass. Every family is independently calibrated at alpha=.10 on nonempty-reference calibration molecules. Bars show mean nonempty-reference atom retention, aggregated first within task and then equally over the eight-task or eleven-task panel. Matching risk, size distributions, empty-reference behavior and method-specific schedule-matched random/reference-first controls are reported in the underlying tables. Changing a set family or its oracle denominator does not alter the underlying score ranking. Source: panel_summary.csv and task_summary.csv.
''',encoding='utf-8')
(P/'postprocess_status.json').write_text(json.dumps({'naive_rows':len(naive),'bootstrap_rows':len(boot),'cells':op.cell.nunique(),'complete':op.cell.nunique()==66}),encoding='utf-8')
print('postprocess complete',flush=True)
