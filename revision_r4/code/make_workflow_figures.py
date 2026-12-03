from pathlib import Path
import json, io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]/'rebuild'
OUT=ROOT/'figures'
plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
colors={'reference':(0.78,0.48,0.29),'selected':(0.35,0.60,0.59),'overlap':(0.53,0.43,0.62)}
examples=[]
for cell in ['bxaic__indole__gin__seed42','bxaic__rings-count__gcn__seed42']:
    z=np.load(ROOT/'scores'/f'{cell}.npz')
    op=pd.read_csv(ROOT/'analysis/cells'/cell/'operating_points.csv')
    q=int(op[(op.method=='ig')&(op.set_family=='global_fraction')&(op.population=='A')&(op.comparator=='actual')&(op.alpha==.1)].q.iloc[0])
    off=z['calibration_offsets'];mask=z['calibration_rationale']
    eligible=[i for i,(a,b) in enumerate(zip(off[:-1],off[1:])) if mask[a:b].any()]
    index=min(eligible,key=lambda i:int(z['calibration_source_ids'][i]))
    a,b=off[index:index+2];s=z['calibration_ig'][a:b];r=mask[a:b];order=np.lexsort((np.arange(b-a),-s));k=(q*len(s)+99)//100;sel=np.zeros(len(s),bool);sel[order[:k]]=True
    examples.append(dict(cell=cell,source_id=int(z['calibration_source_ids'][index]),q=q,m=len(s),k=k,reference=np.flatnonzero(r).tolist(),selected=np.flatnonzero(sel).tolist(),risk=float(1-r[sel].sum()/r.sum()),order=order.tolist()))
needed={e['source_id'] for e in examples};mols={}
with (ROOT.parent/'inputs/bxaic/explanations.sdf').open('rb') as f:
    for i,m in enumerate(Chem.ForwardSDMolSupplier(f,removeHs=False,sanitize=False)):
        if i in needed:mols[i]=m
        if len(mols)==len(needed):break
fig,axs=plt.subplots(2,2,figsize=(7.2,6.4),gridspec_kw={'height_ratios':[1.4,1]})
for ax,e,letter in zip(axs[0],examples,['a','b']):
    mol=Chem.Mol(mols[e['source_id']]);Chem.SanitizeMol(mol);rdDepictor.Compute2DCoords(mol)
    r=set(e['reference']);s=set(e['selected']);highlight={i:colors['overlap' if i in r&s else 'reference' if i in r else 'selected'] for i in r|s}
    drawer=rdMolDraw2D.MolDraw2DCairo(780,550);drawer.drawOptions().bondLineWidth=2;drawer.DrawMolecule(mol,highlightAtoms=sorted(highlight),highlightAtomColors=highlight);drawer.FinishDrawing()
    ax.imshow(Image.open(io.BytesIO(drawer.GetDrawingText())));ax.axis('off')
    task=e['cell'].split('__')[1]
    ax.set_title(f'{letter}  {task}; source row {e["source_id"]}',loc='left',fontweight='bold')
    ax.text(.5,-.015,f'IG, q={e["q"]}; retained {e["k"]}/{e["m"]} atoms\nSingle-molecule missed fraction {e["risk"]:.3f}',transform=ax.transAxes,ha='center',va='top',fontsize=8)
ax=axs[1,0]
for j in range(10):
    ax.add_patch(Rectangle((j,1),.88,.7,facecolor=colors['selected'] if j<4 else '#dedede',edgecolor='white'))
    ax.add_patch(Rectangle((j,0),.88,.7,facecolor=colors['selected'] if j<7 else '#dedede',edgecolor='white'))
ax.text(-.25,1.35,'q=40',ha='right',va='center');ax.text(-.25,.35,'q=70',ha='right',va='center')
ax.set_xlim(-1.8,10);ax.set_ylim(-.6,2.5);ax.axis('off')
ax.set_title('c  Nested sets from a frozen ranking',loc='left',fontweight='bold')
ax.text(4.5,-.45,'Illustrative ranking: highest score → lowest score',ha='center',fontsize=8)
ax=axs[1,1];cell=examples[1]['cell'];cur=pd.read_csv(ROOT/'analysis/cells'/cell/'curves.csv');cur=cur[(cur.method=='ig')&(cur.set_family=='global_fraction')]
n=int(pd.read_csv(ROOT/'analysis/cells'/cell/'operating_points.csv').query("method=='ig' and population=='A'").n_calibration.iloc[0])
x=cur.q.to_numpy();y=(cur.calibration_risk_nonempty.to_numpy()*n+1)/(n+1);q=examples[1]['q']
ax.plot(x,y,color='#487e7b',lw=1.7);ax.axhline(.1,color='#8d8d8d',ls='--',lw=1);ax.scatter([q],[y[q]],color='#9c673e',s=30,zorder=3)
ax.annotate(f'q={q}',(q,y[q]),xytext=(q-25,.35),arrowprops={'arrowstyle':'->','color':'#777'},fontsize=8)
ax.set(xlabel='Candidate q (%)',ylabel='Corrected calibration risk',ylim=(-.02,1.05),xlim=(0,100));ax.set_title('d  Calibration chooses q',loc='left',fontweight='bold')
fig.legend([Rectangle((0,0),1,1,color=colors[k]) for k in colors],['Reference only','Selected only','Overlap'],loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.0),fontsize=8)
fig.subplots_adjust(left=.08,right=.98,top=.95,bottom=.12,wspace=.35,hspace=.54)
for ext in ['png','pdf','svg']:fig.savefig(OUT/f'Figure1_workflow.{ext}',dpi=450)
plt.close(fig)
(OUT/'Figure1_examples.json').write_text(json.dumps(examples,indent=2),encoding='utf-8')
frame=pd.read_csv(ROOT.parent/'provenance/task_partition_summary.csv')
tasks=['B','P','X','indole','PAINS','rings-count','rings-max','benzene','logic7','logic8','logic10']
fig,axs=plt.subplots(1,2,figsize=(7.2,4.2),sharey=True)
for ax,split,letter in zip(axs,['calibration','test'],['a','b']):
    df=frame[frame.split==split].set_index('task').loc[tasks];y=np.arange(11)
    ax.barh(y,df.n_eligible,color='#679592',label='Nonempty reference');ax.barh(y,df.n_empty_reference,left=df.n_eligible,color='#dedede',label='Empty reference')
    for i,row in enumerate(df.itertuples()):ax.text(row.n_all+50,i,str(row.n_all),va='center',fontsize=7)
    ax.set_xlim(0,5800);ax.set_yticks(y,tasks);ax.set_xlabel('Molecules (linear scale)');ax.set_title(f'{letter}  {split.capitalize()}',loc='left',fontweight='bold')
axs[0].invert_yaxis()
axs[0].legend(loc='upper center',bbox_to_anchor=(1.1,-.16),ncol=2,frameon=False,fontsize=8)
fig.tight_layout(rect=(0,.05,1,1))
for ext in ['png','pdf','svg']:fig.savefig(OUT/f'Figure2_population_counts.{ext}',dpi=450)
plt.close(fig)

