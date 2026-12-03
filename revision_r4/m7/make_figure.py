import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parent
O=R/'outputs'
s=json.loads((O/'execution_summary.json').read_text(encoding='utf-8'))
p=pd.read_csv(O/'pharmacoscore_populations.csv').set_index('population')
c=pd.read_csv(O/'crc_summary.csv')
fig,axes=plt.subplots(1,2,figsize=(7.4,3.6),layout='constrained')
plt.rcParams.update({'font.family':'Arial','font.size':9})
ax=axes[0]
keys=['test_512','test_eligible_unique','test_source_rows_eligible']
labels=['Fixed slice\n(n=512)','Eligible unique\n(n=24,069)','Official rows\n(n=24,429)']
y=[p.loc[k,'mean_atom_auc'] for k in keys]
ax.bar(np.arange(3),y,color=['#256488','#5a8da8','#8eafbf'],width=.64)
for i,v in enumerate(y):ax.text(i,v+.012,f'{v:.4f}',ha='center',fontsize=9)
ax.axhline(.5,ls='--',lw=1,color='#555555')
ax.text(2.43,.51,'Random expectation',ha='right',fontsize=8,color='#555555')
ax.set(ylim=(0,.62),xticks=np.arange(3),xticklabels=labels,ylabel='Mean within-molecule atom AUROC')
ax.set_title('a  Source PharmacoScore calculation',loc='left',fontweight='bold',fontsize=10)
ax=axes[1]
cc=c.loc[(c.tie=='index')&c.method.isin(['source_signed','random','source_schedule_oracle'])].set_index('method')
methods=['source_signed','random','source_schedule_oracle']
labels=['Source signed\nGrad-CAM','Hash-random','Capacity\noracle']
y=[cc.loc[k,'test_size'] for k in methods]
ax.bar(np.arange(3),y,color=['#256488','#969da5','#c99d50'],width=.64)
for i,v in enumerate(y):ax.text(i,v+.018,f'{v:.3f}',ha='center',fontsize=9)
ax.set(ylim=(0,1.1),xticks=np.arange(3),xticklabels=labels,ylabel='Mean retained atom fraction')
ax.set_title('b  Independently calibrated budgets',loc='left',fontweight='bold',fontsize=10)
for a in axes:
    a.spines[['top','right']].set_visible(False)
    a.grid(axis='y',alpha=.15)
    a.set_axisbelow(True)
fig.savefig(O/'Figure_M7_source_verified.png',dpi=600)
fig.savefig(O/'Figure_M7_source_verified.pdf')
fig.savefig(O/'Figure_M7_source_verified.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
caption='Figure 6. Released-code pharmacophore-reference localization for the released K4_2ar Close GCN. (a) The unmodified source PharmacoScore evaluator averages within-molecule atom AUROC; the three test populations are reported separately. Constant atom references are excluded because AUROC is undefined. Formal Supplementary Table S5 reports GCN Grad-CAM on K4_2ar Close as 0.467 +/- 0.193; our official-row mean is 0.460340 (difference -0.006660), with an across-molecule AUROC SD of 0.192044. A full single-molecule source replay gives 0.460341, leaving the discrepancy unresolved. The source implementation and metric reconstruction therefore do not establish reproduction of the published scalar; the plotted values are the present reconstruction. The dashed line gives the exact expected AUROC of a continuous random ranking. (b) CRC is restricted to reference-positive molecules with nonconstant references (0 < reference atoms < total atoms); this is narrower than main population A and excludes all-reference molecules. Each policy is calibrated independently on the fixed 512-molecule validation slice at alpha=0.10 and evaluated on the disjoint 512-molecule test slice using integer atom counts with atom-index tie resolution. The capacity oracle ranks reference atoms first within the source policy atom-count schedule; it is an evaluation comparator that uses reference labels. Test risks are '+', '.join(f'{m}: {cc.loc[m,"test_risk"]:.4f}' for m in methods)+'. Bars are descriptive means for one checkpoint and computed reference; no biological or causal validation is implied.'
(O/'Figure_M7_caption.txt').write_text(caption,encoding='utf-8')
print(caption)

