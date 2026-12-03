from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent/'analysis'
s=json.loads((R/'stability_status.json').read_text(encoding='utf-8'))
assert s['status']=='complete' and s['analyzed_cells']==210
f=pd.read_csv(R/'stability_architecture_split_seed_points.csv')
methods=['ig','gradinput','saliency','occlusion']
labels={'ig':'IG','gradinput':'GradInput','saliency':'Saliency','occlusion':'Occlusion'}
colors={'ig':'#4477AA','gradinput':'#EE6677','saliency':'#228833','occlusion':'#AA3377'}
f=f.loc[f.method.isin(methods)]
data=f.groupby(['panel','official_split','method']).agg(mean_budget=('retained_nonempty','mean'),min_run_budget=('retained_nonempty','min'),max_run_budget=('retained_nonempty','max'),n_model_seed_combinations=('retained_nonempty','size'),mean_nonempty_risk=('risk_nonempty','mean')).reset_index()
assert (data.n_model_seed_combinations==6).all() and len(data)==40
data.to_csv(R/'FigureS3_plot_data.csv',index=False)
plt.rcParams.update({'font.family':'Arial','font.size':9})
fig,axes=plt.subplots(1,2,figsize=(7.4,3.8),sharey=True)
fig.subplots_adjust(left=.085,right=.99,bottom=.27,top=.88,wspace=.12)
for ax,panel,title in zip(axes,['seven_bxaic','four_without_BPX'],['a  Seven B-XAIC tasks','b  Four tasks excluding B/P/X']):
    for j,method in enumerate(methods):
        p=data.loc[(data.panel==panel)&(data.method==method)].sort_values('official_split')
        assert len(p)==5
        x=p.official_split.to_numpy()+(j-1.5)*.065
        y=p.mean_budget.to_numpy()
        ax.errorbar(x,y,yerr=[y-p.min_run_budget.to_numpy(),p.max_run_budget.to_numpy()-y],fmt='o-',ms=3.5,lw=1.1,elinewidth=.8,capsize=2,color=colors[method],label=labels[method])
    ax.set(xticks=range(5),xticklabels=range(5),ylim=(0,1.04),xlabel='Official split')
    ax.set_title(title,loc='left',fontweight='bold',fontsize=10)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
axes[0].set_ylabel('Mean retained fraction (nonempty test)')
handles,names=axes[0].get_legend_handles_labels()
fig.legend(handles,names,loc='lower center',bbox_to_anchor=(.5,.015),ncol=4,frameon=False)
fig.text(.5,.14,'Bars: descriptive ranges across 3 seeds × 2 backbones',ha='center',fontsize=8)
fig.savefig(R/'FigureS3_training_stability.png',dpi=600)
fig.savefig(R/'FigureS3_training_stability.pdf')
fig.savefig(R/'FigureS3_training_stability.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
caption='Figure S3. Descriptive stability across all five official B-XAIC splits. For each split and method, a run first averages test retained fractions equally across the seven tasks (a) or the four tasks excluding B/P/X (b) for a fixed seed/backbone combination. Points average the six combinations of three training seeds and two backbones; bars span their minimum and maximum macro budgets. This equals averaging the six models within each task before the task-level macro average. All 210 newly trained model cells are included. Each method independently calibrates the population-A integer global-fraction policy at alpha=0.10; test risks need not be equal across methods or equal to alpha. Bars describe seed/backbone dispersion and are not independent-sample confidence intervals. Molecules and splits overlap; this is computational stability within B-XAIC, not independent external validation. Detailed within-backbone seed variation and paired backbone differences are tabulated separately.'
(R/'FigureS3_caption.txt').write_text(caption,encoding='utf-8')
