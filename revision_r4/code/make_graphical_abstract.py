from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'rebuild/graphical_abstract'
R.mkdir(parents=True,exist_ok=True)
D=pd.read_csv(ROOT/'published_aggregates/graphical_abstract.csv')
assert len(D)==4 and (D.n_tasks==8).all() and (D.alpha==.1).all()
colors=['#AA3377','#4477AA','#228833','#EE6677'];ink='#1D303B';gray='#5B6970'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none','pdf.fonttype':42})
f=plt.figure(figsize=(13.28,5.31),facecolor='white');canvas=f.add_axes([0,0,1,1]);canvas.axis('off')
f.text(.035,.94,'Comparing atom budgets at a common omission target',fontsize=19,weight='bold',color=ink)
f.text(.035,.883,'Retrospective evaluation of fixed-positive-logit explanations on frozen molecular predictors',fontsize=11.5,color=gray)
for x,w in [(.025,.245),(.295,.29),(.61,.365)]:
 canvas.add_patch(FancyBboxPatch((x,.22),w,.59,boxstyle='round,pad=0.007,rounding_size=0.012',facecolor='#F5F7F8',edgecolor='#D9E0E3',linewidth=1))
f.text(.045,.759,'One consistent score run',fontsize=13,weight='bold',color=ink)
f.text(.045,.694,'66 frozen GIN/GCN predictors\n11 tasks in two benchmark families',fontsize=11,color=ink,linespacing=1.6,va='top')
f.text(.045,.559,'Structure and features',fontsize=11.5,color=ink,weight='bold')
f.text(.045,.505,'Fixed positive-class logit',fontsize=11.5,color=ink)
f.text(.045,.409,'Occlusion     Integrated Gradients\nSaliency       GradInput',fontsize=10.8,color=ink,linespacing=1.8)
f.text(.045,.273,'Labels and references are kept\noutside score generation',fontsize=10.5,color=gray,linespacing=1.4)
f.text(.315,.759,'Calibrate each policy separately',fontsize=13,weight='bold',color=ink)
f.text(.315,.686,'Common missed-reference target',fontsize=11,color=ink)
f.text(.315,.621,r'$\alpha=0.10$',fontsize=20,weight='bold',color='#007F79')
f.text(.315,.529,r'$\frac{n\widehat R_{\mathrm{cal}}(q)+1}{n+1}\leq\alpha$',fontsize=18,color=ink)
f.text(.315,.420,'Choose the smallest eligible integer q\non nonempty calibration references',fontsize=10.5,color=ink,linespacing=1.55)
f.text(.315,.273,'Existing conformal risk control\nApply the selected rule to every test molecule',fontsize=10,color=gray,linespacing=1.5)
for x in [.28,.595]:canvas.add_patch(FancyArrowPatch((x-.007,.515),(x+.007,.515),arrowstyle='-|>',mutation_scale=16,color=gray,linewidth=1.4))
f.text(.63,.759,'How many atoms are retained?',fontsize=13,weight='bold',color=ink)
f.text(.63,.700,'Eight tasks excluding B/P/X (48 model cells)',fontsize=10.4,color=gray)
ax=f.add_axes([.699,.335,.202,.29]);y=np.arange(4);ax.barh(y,D.retained_nonempty,color=colors,height=.6)
ax.set_yticks(y,['Occlusion','IG','Saliency','GradInput']);ax.invert_yaxis();ax.set_xlim(0,1);ax.set_xticks([0,.5,1]);ax.set_xlabel('Mean retained fraction\n(nonempty test references)',fontsize=9.8,labelpad=5)
ax.set_facecolor('#F5F7F8');ax.tick_params(axis='y',length=0,labelsize=10);ax.tick_params(axis='x',labelsize=9.5,color='#9DA9AF');ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color('#9DA9AF')
for i,(value,risk) in enumerate(zip(D.retained_nonempty,D.risk_nonempty)):
 ax.text(value+.017,i,f'{value:.3f}',va='center',fontsize=10,color=ink)
 ax.text(1.205,i,f'{risk:.3f}',va='center',ha='center',fontsize=10,color=ink,clip_on=False)
ax.text(1.205,-.83,'Test risk\n(nonempty ref.)',va='center',ha='center',fontsize=9.0,color=gray,clip_on=False)
f.text(.035,.135,'Gradient rankings often retain most atoms; occlusion uses smaller budgets in this panel.',fontsize=12.3,weight='bold',color=ink)
f.text(.035,.072,'Expected omission control assumes exchangeability. Realized test risks may exceed the target; supplied references are computational labels.',fontsize=10.2,color=gray)
for ext in ['pdf','svg','png','tif']:
 kwargs={'dpi':600} if ext in ['png','tif'] else {}
 if ext=='tif':kwargs['pil_kwargs']={'compression':'tiff_lzw'}
 f.savefig(R/f'Graphical_Abstract_R3.{ext}',facecolor='white',**kwargs)
f.savefig(R/'Graphical_Abstract_R3_preview.png',dpi=150,facecolor='white')
plt.close(f)
caption='Graphical abstract. Fixed-positive-logit scores were recomputed on 66 original frozen GIN/GCN predictors across 11 tasks. Existing conformal risk control independently selects each integer global-fraction policy at an omission target of 0.10 using nonempty-reference calibration molecules; q=100 is the declared full-set fallback when the corrected criterion is infeasible. Displayed values are population-A means on nonempty-reference test molecules, averaged within cells, across six model/seed cells within task, then equally across the eight tasks excluding B, P and X. The plotted 48 cells retain mean fractions 0.640 (occlusion), 0.783 (IG), 0.786 (Saliency) and 0.868 (GradInput), with corresponding test risks 0.091, 0.091, 0.088 and 0.088. The common calibration target does not imply identical or bounded finite-test risk. The analysis is retrospective and does not modify the frozen predictors or explainers. Rendered with Matplotlib from the verified numerical source table; OpenAI Codex assisted plotting-code development. No generative image model was used.'
(R/'Graphical_Abstract_R3_caption.txt').write_text(caption+'\n',encoding='utf8')
(R/'graphical_abstract_QA.json').write_text(json.dumps({'source':'published_aggregates/graphical_abstract.csv; filtered from analysis/panel_summary.csv','primary_total_cells':66,'plotted_cells':48,'tasks':8,'values':D.to_dict('records'),'format':'vector PDF/SVG and 600 dpi PNG/TIFF','illustration_method':'deterministic scientific plotting; no generated-image model'},indent=2),encoding='utf8')
print('Graphical abstract exports created from four verified source rows.')
