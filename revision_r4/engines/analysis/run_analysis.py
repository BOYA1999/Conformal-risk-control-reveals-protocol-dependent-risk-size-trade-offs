import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau

HERE = Path(__file__).resolve().parent
METHODS = ['ig', 'gradinput', 'saliency', 'occlusion', 'random', 'reference_first']
FAMILIES = ['global_fraction', 'minmax', 'cumulative_mass', 'global_exact_ties']
ALPHAS = [.05, .10, .20]
Q = np.arange(101)


def counts_for(score):
    score = np.asarray(score, dtype=np.float64)
    m = len(score)
    order = np.lexsort((np.arange(m), -score))
    ss = score[order]
    global_k = (Q * m + 99) // 100
    tied = global_k.copy()
    tied[1:] = np.searchsorted(-ss, -ss[global_k[1:] - 1], side='right')
    if ss[0] == ss[-1]:
        mm = np.zeros(101, dtype=int)
        mass = np.zeros(101, dtype=int)
    else:
        normalized = (ss - ss[-1]) / (ss[0] - ss[-1])
        mm = np.searchsorted(-normalized, -(1-Q/100), side='right')
        cumulative = np.cumsum(ss - ss[-1])
        mass = np.searchsorted(cumulative, Q/100*cumulative[-1], side='left') + 1
    mm[0] = mass[0] = 0
    mm[-1] = mass[-1] = m
    counts = np.stack([global_k, mm, mass, tied])
    assert np.all(np.diff(counts, axis=1) >= 0) and np.all(counts[:,0] == 0) and np.all(counts[:,-1] == m)
    return order, counts


def atom_metrics(sorted_score, sorted_truth):
    m, r = len(sorted_truth), int(sorted_truth.sum())
    if r == 0:
        return np.nan, np.nan
    end = np.flatnonzero(np.r_[sorted_score[:-1] != sorted_score[1:], True]) + 1
    start = np.r_[0, end[:-1]]
    positive = np.diff(np.r_[0, np.cumsum(sorted_truth)[end-1]])
    ap = np.sum(positive * np.cumsum(positive) / end) / r
    auc = np.sum(positive * (m-(start+end-1)/2)) - r*(r+1)/2
    auc = auc/(r*(m-r)) if r < m else np.nan
    return float(auc), float(ap)


def random_scores(family, task, ids, offsets):
    result = []
    for i, sid in enumerate(ids):
        seed = int.from_bytes(hashlib.sha256(f'R3-random-v1|{family}|{task}|{sid}'.encode()).digest()[:8], 'little')
        result.append(np.random.default_rng(seed).random(int(offsets[i+1]-offsets[i])))
    return result


def partition(data, split, family, task):
    offsets = data[f'{split}_offsets']
    ids = data[f'{split}_source_ids']
    labels = data[f'{split}_labels']
    truth = data[f'{split}_rationale'].astype(bool)
    assert len(offsets) == len(ids)+1 == len(labels)+1 and offsets[0] == 0 and offsets[-1] == len(truth)
    assert len(np.unique(ids)) == len(ids) and np.all(np.diff(offsets)>0)
    masks = [truth[a:b] for a,b in zip(offsets[:-1], offsets[1:])]
    sizes = np.diff(offsets)
    refs = np.array([t.sum() for t in masks])
    random = random_scores(family, task, ids, offsets)
    return dict(ids=ids, offsets=offsets, labels=labels, masks=masks, sizes=sizes, refs=refs, random=random)


def build_method(data, split, method, part):
    n = len(part['ids'])
    count = np.zeros((4,n,101), dtype=np.int16)
    hits = np.zeros_like(count)
    random_hits = np.zeros_like(count)
    metrics = np.full((n,2), np.nan)
    rankings = []
    if method in METHODS[:4]:
        scores = data[f'{split}_{method}']
        assert len(scores)==part['offsets'][-1] and np.isfinite(scores).all()
    for i, (a,b) in enumerate(zip(part['offsets'][:-1], part['offsets'][1:])):
        truth = part['masks'][i]
        score = part['random'][i] if method=='random' else truth.astype(float) if method=='reference_first' else scores[a:b]
        order, k = counts_for(score)
        count[:,i,:] = k
        cumulative = np.r_[0, np.cumsum(truth[order])]
        hits[:,i,:] = cumulative[k]
        random_order = np.argsort(-part['random'][i], kind='stable')
        random_hits[:,i,:] = np.r_[0,np.cumsum(truth[random_order])][k]
        metrics[i] = atom_metrics(np.asarray(score)[order], truth[order])
        rankings.append(order.astype(np.int16))
    return count, hits, random_hits, metrics, np.concatenate(rankings)


def losses(hits, refs):
    return np.where(refs[:,None]>0, 1-hits/np.maximum(refs[:,None],1), 0.)


def calibrate(loss, eligible, alpha):
    n = int(eligible.sum())
    corrected = (loss[eligible].sum(axis=0)+1)/(n+1)
    feasible = np.flatnonzero(corrected <= alpha+1e-14) if n else np.array([], dtype=int)
    q = int(feasible[0]) if len(feasible) else 100
    return q, {'n_calibration':n, 'calibration_risk':float(loss[eligible,q].mean()) if n else np.nan,
               'corrected_risk':float(corrected[q]) if n else np.nan, 'fallback':not bool(len(feasible))}


def mean_or_nan(x):
    return float(np.mean(x)) if len(x) else np.nan


def summarize_at(k, hit, part):
    r,m = part['refs'],part['sizes']
    nonempty = r>0
    loss = np.where(nonempty, 1-hit/np.maximum(r,1), 0.)
    frac = k/m
    result = {'n_test':len(r), 'n_nonempty':int(nonempty.sum()),'n_empty':int((~nonempty).sum()),
              'nonempty_prevalence':float(nonempty.mean()), 'risk_all':float(loss.mean()),
              'risk_nonempty':mean_or_nan(loss[nonempty])}
    for population, use in [('all',np.ones(len(r),bool)),('nonempty',nonempty),('empty',~nonempty)]:
        f=frac[use]
        result.update({f'retained_{population}':mean_or_nan(f), f'full_set_{population}':mean_or_nan((k==m)[use]),
                       f'nonempty_output_{population}':mean_or_nan((k>0)[use]),
                       f'p10_retained_{population}':float(np.quantile(f,.1)) if len(f) else np.nan,
                       f'p50_retained_{population}':float(np.quantile(f,.5)) if len(f) else np.nan,
                       f'p90_retained_{population}':float(np.quantile(f,.9)) if len(f) else np.nan})
    result['precision_nonempty'] = mean_or_nan(np.divide(hit,np.maximum(k,1))[nonempty])
    result['iou_nonempty'] = mean_or_nan(np.divide(hit,np.maximum(k+r-hit,1))[nonempty])
    result['risk_minus_equal_size_random_nonempty'] = mean_or_nan((loss-(1-frac))[nonempty])
    return result


def area(x,y):
    ux,ix = np.unique(x,return_index=True)
    for j in ix:
        assert np.max(np.abs(y[x==x[j]]-y[j]))<1e-10
    return float(np.trapz(y[ix],ux))


def run_cell(path, force=False):
    start = time.perf_counter()
    out=HERE/'cells'/path.stem
    if (out/'complete.json').exists() and not force:
        return
    out.mkdir(parents=True,exist_ok=True)
    family,task,model,seed=path.stem.split('__')
    meta=dict(cell=path.stem,family=family,task=task,model=model,seed=int(seed.removeprefix('seed')))
    data=np.load(path)
    parts={s:partition(data,s,family,task) for s in ['calibration','test']}
    assert not set(parts['calibration']['ids']) & set(parts['test']['ids'])
    rows, metric_rows, curve_rows, policy_rows, strata_rows=[],[],[],[],[]
    saved={'source_ids':parts['test']['ids'],'offsets':parts['test']['offsets']}
    for method in METHODS:
        built={s:build_method(data,s,method,p) for s,p in parts.items()}
        saved[f'{method}_rankings']=built['test'][4]
        saved[f'{method}_atom_auroc']=built['test'][3][:,0]
        saved[f'{method}_atom_ap']=built['test'][3][:,1]
        for s in parts:
            vals=built[s][3]
            p=parts[s]
            metric_rows.append({**meta,'method':method,'split':s,'n':len(vals),
                'auroc_defined':int(np.isfinite(vals[:,0]).sum()),'auroc_undefined':int(np.isnan(vals[:,0]).sum()),
                'ap_defined':int(np.isfinite(vals[:,1]).sum()),'ap_undefined':int(np.isnan(vals[:,1]).sum()),
                'atom_auroc':float(np.nanmean(vals[:,0])),'atom_ap':float(np.nanmean(vals[:,1])),
                'n_all_positive_atoms':int((p['refs']==p['sizes']).sum()),'n_all_negative_atoms':int((p['refs']==0).sum())})
        for fi,set_family in enumerate(FAMILIES):
            kc,kt=built['calibration'][0][fi],built['test'][0][fi]
            rc,rt=parts['calibration']['refs'],parts['test']['refs']
            variants=[('actual',built['calibration'][1][fi],built['test'][1][fi])]
            if method in METHODS[:4]:
                variants.extend([('matched_random',built['calibration'][2][fi],built['test'][2][fi]),
                                 ('matched_oracle',np.minimum(kc,rc[:,None]),np.minimum(kt,rt[:,None]))])
            for comparator,hc,ht in variants:
                lc,lt=losses(hc,rc),losses(ht,rt)
                assert np.all(np.diff(lc,axis=1)<=1e-12) and np.all(np.diff(lt,axis=1)<=1e-12)
                for population in ['A','B']:
                    eligible=rc>0 if population=='A' else np.ones(len(rc),bool)
                    for alpha in ALPHAS:
                        q,cal=calibrate(lc,eligible,alpha)
                        row={**meta,'method':method,'set_family':set_family,'comparator':comparator,'population':population,'alpha':alpha,'q':q,**cal,
                             **summarize_at(kt[:,q],ht[:,q],parts['test'])}
                        rows.append(row)
                        saved[f'{method}_{set_family}_{comparator}_{population}_{int(alpha*100)}_counts']=kt[:,q]
                        if comparator=='actual' and alpha==.1:
                            p=parts['test']; density=p['refs']/p['sizes']
                            groups={'label_0':p['labels']==0,'label_1':p['labels']==1,
                                    'atoms_le20':p['sizes']<=20,'atoms_21_40':(p['sizes']>20)&(p['sizes']<=40),'atoms_gt40':p['sizes']>40,
                                    'density_0':density==0,'density_0_025':(density>0)&(density<=.25),
                                    'density_025_05':(density>.25)&(density<=.5),'density_gt05':density>.5}
                            for group,use in groups.items():
                                sub={k:v[use] for k,v in p.items() if k in ['refs','sizes']}
                                if use.any():
                                    strata_rows.append({**meta,'method':method,'set_family':set_family,'population':population,'alpha':alpha,'q':q,'stratum':group,**summarize_at(kt[use,q],ht[use,q],sub)})
                if comparator=='actual':
                    nt=rt>0
                    frac=kt/parts['test']['sizes'][:,None]
                    test_risk=lt[nt].mean(axis=0)
                    test_size=frac[nt].mean(axis=0)
                    for q in Q:
                        curve_rows.append({**meta,'method':method,'set_family':set_family,'q':q,
                            'calibration_risk_nonempty':float(lc[rc>0,q].mean()),'calibration_risk_all':float(lc[:,q].mean()),
                            'test_risk_nonempty':float(test_risk[q]),'test_risk_all':float(lt[:,q].mean()),
                            'test_retained_nonempty':float(test_size[q]),'test_retained_all':float(frac[:,q].mean())})
                    metric_rows.append({**meta,'method':method,'split':'test','set_family':set_family,
                                        'risk_size_area':area(test_size,test_risk)})
                    if set_family=='global_fraction' and method in METHODS[:4]:
                        for alpha in np.arange(1,51)/100:
                            q,cal=calibrate(lc,rc>0,float(alpha))
                            policy_rows.append({**meta,'method':method,'alpha':float(alpha),'q':q,**cal,
                                                'test_risk':float(test_risk[q]),'test_retained':float(test_size[q])})
    for name,result in [('operating_points',rows),('atom_metrics',metric_rows),('curves',curve_rows),('policy_path',policy_rows),('strata',strata_rows)]:
        pd.DataFrame(result).to_csv(out/f'{name}.csv',index=False)
    np.savez_compressed(out/'test_sets.npz',**saved)
    elapsed=time.perf_counter()-start
    status={**meta,'status':'complete','input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'elapsed_seconds':elapsed,
            'operating_rows':len(rows),'curves':len(curve_rows),'policy_rows':len(policy_rows)}
    (out/'complete.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    print(f'{path.stem} complete {elapsed:.1f}s',flush=True)


def aggregate():
    paths=sorted((HERE/'cells').glob('*/complete.json'))
    if not paths:
        return
    tables={name:pd.concat([pd.read_csv(p.parent/f'{name}.csv') for p in paths],ignore_index=True) for name in ['operating_points','atom_metrics','curves','policy_path','strata']}
    for name,df in tables.items():
        df.to_csv(HERE/f'{name}_all.csv',index=False)
    op=tables['operating_points']
    keys=['method','set_family','comparator','population','alpha']
    numeric=[c for c in op.select_dtypes(include='number').columns if c not in keys+['seed']]
    task=op.groupby(['family','task']+keys,dropna=False)[numeric].mean().reset_index()
    task.to_csv(HERE/'task_summary.csv',index=False)
    panels={'all11':task,'eight_without_BPX':task[~task.task.isin(['B','P','X'])],
            'bxaic':task[task.family=='bxaic'],'google':task[task.family=='google']}
    panel=pd.concat([t.groupby(keys,dropna=False)[numeric].mean().reset_index().assign(panel=k,n_tasks=t.task.nunique()) for k,t in panels.items()],ignore_index=True)
    panel.to_csv(HERE/'panel_summary.csv',index=False)
    pol=tables['policy_path'].groupby(['task','method','alpha'])[['test_risk','test_retained']].mean().reset_index()
    policy=pd.concat([p.groupby(['method','alpha'])[['test_risk','test_retained']].mean().reset_index().assign(panel=k)
        for k,p in {'all11':pol,'eight_without_BPX':pol[~pol.task.isin(['B','P','X'])]}.items()],ignore_index=True)
    policy.to_csv(HERE/'policy_path_panel.csv',index=False)
    atom=tables['atom_metrics']
    atom_task=atom.groupby(['family','task','method','split','set_family'],dropna=False).mean(numeric_only=True).reset_index()
    atom_task.to_csv(HERE/'atom_metrics_task.csv',index=False)
    main=task[(task.population=='A')&(task.alpha==.1)&(task.set_family=='global_fraction')&(task.comparator=='actual')]
    pairs=[]
    for panel_name,sub in {'all11':main,'eight_without_BPX':main[~main.task.isin(['B','P','X'])]}.items():
        for method in ['occlusion','saliency','gradinput']:
            pair=sub[sub.method==method].merge(sub[sub.method=='ig'],on='task',suffixes=('_m','_ig'))
            rng=np.random.default_rng(20261202)
            indices=rng.integers(0,len(pair),(5000,len(pair)))
            for metric in ['retained_nonempty','risk_nonempty','iou_nonempty']:
                diff=(pair[f'{metric}_m']-pair[f'{metric}_ig']).to_numpy()
                boot=diff[indices].mean(axis=1)
                pairs.append(dict(panel=panel_name,method=method,reference='ig',metric=metric,n_tasks=len(diff),difference=diff.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),negative_tasks=int((diff<0).sum()),tied_tasks=int((diff==0).sum()),positive_tasks=int((diff>0).sum()),resamples=5000,seed=20261202))
    pd.DataFrame(pairs).to_csv(HERE/'paired_task_bootstrap.csv',index=False)
    concordance=[]
    au=atom[(atom.split=='test') & atom.set_family.isna()][['cell','method','atom_auroc','atom_ap']]
    ar=atom[(atom.split=='test') & (atom.set_family=='global_fraction')][['cell','method','risk_size_area']]
    joined=op[(op.population=='A')&(op.alpha==.1)&(op.set_family=='global_fraction')&(op.comparator=='actual')].merge(au,on=['cell','method']).merge(ar,on=['cell','method'])
    aligned=joined.groupby(['task','method'])[['retained_nonempty','atom_auroc','atom_ap','risk_size_area']].mean().reset_index()
    aligned.to_csv(HERE/'metric_ordering_task.csv',index=False)
    for task_name,sub in aligned[aligned.method.isin(METHODS[:4])].groupby('task'):
        for metric,sign in [('atom_auroc',-1),('atom_ap',-1),('risk_size_area',1)]:
            x=sub.retained_nonempty.to_numpy(); y=sign*sub[metric].to_numpy()
            consistent=discordant=tied=0
            for i in range(len(x)):
                for j in range(i):
                    d=(x[i]-x[j])*(y[i]-y[j])
                    consistent+=d>0;discordant+=d<0;tied+=d==0
            concordance.append(dict(task=task_name,metric=metric,n_methods=len(x),spearman=spearmanr(x,y).statistic,kendall=kendalltau(x,y).statistic,concordant_pairs=consistent,discordant_pairs=discordant,tied_pairs=tied))
    pd.DataFrame(concordance).to_csv(HERE/'metric_ordering_concordance.csv',index=False)
    predictor=[]
    for p in paths:
        d=np.load(HERE.parent/'scores'/f'{p.parent.name}.npz')
        for split in ['calibration','test']:
            y=d[f'{split}_labels']; logits=d[f'{split}_logits']; pos=1/(1+np.exp(logits[:,0].astype(float)-logits[:,1].astype(float)))
            order=np.argsort(-pos,kind='stable'); auc,ap=atom_metrics(pos[order],y[order].astype(bool))
            predictor.append(dict(cell=p.parent.name,split=split,n=len(y),positives=int(y.sum()),auroc=auc,ap=ap,accuracy=float((logits.argmax(1)==y).mean())))
    pd.DataFrame(predictor).to_csv(HERE/'predictor_metrics.csv',index=False)
    (HERE/'analysis_status.json').write_text(json.dumps({'cells_complete':len(paths),'expected_cells':66,'complete':len(paths)==66,'methods':METHODS,'set_families':FAMILIES,'operating_rows':len(op)},indent=2),encoding='utf-8')
    plot_figures(policy,panel,main)


def plot_figures(policy,panel,main):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    colors=dict(ig='#4477AA',gradinput='#EE6677',saliency='#228833',occlusion='#AA3377')
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.3))
    for ax,panel_name,title in zip(axes,['eight_without_BPX','all11'],['Eight structural tasks','All eleven tasks']):
        for method in METHODS[:4]:
            p=policy[(policy.panel==panel_name)&(policy.method==method)].sort_values('alpha')
            ax.plot(p.test_retained,p.test_risk,color=colors[method],label=method.title(),lw=1.6)
            mark=p[np.isclose(p.alpha,.05)|np.isclose(p.alpha,.1)|np.isclose(p.alpha,.2)]
            ax.scatter(mark.test_retained,mark.test_risk,s=20,color=colors[method])
        ax.set(xlabel='Mean retained atom fraction',ylabel='Observed nonempty-reference risk',title=title,xlim=(0,1),ylim=(0,.55))
        ax.grid(alpha=.15)
    axes[0].legend(frameon=False,fontsize=8)
    fig.tight_layout()
    for suffix in ['png','pdf','svg']: fig.savefig(HERE/f'Figure3_calibration_policy_path.{suffix}',dpi=600,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.4))
    for ax,panel_name,title in zip(axes,['eight_without_BPX','all11'],['Eight structural tasks','All eleven tasks']):
        sub=panel[(panel.panel==panel_name)&(panel.population=='A')&(panel.alpha==.1)&(panel.comparator=='actual')]
        for j,family in enumerate(FAMILIES[:3]):
            y=[sub[(sub.method==m)&(sub.set_family==family)].retained_nonempty.iloc[0] for m in METHODS[:4]]
            ax.bar(np.arange(4)+(j-1)*.25,y,.24,label=family.replace('_',' '))
        ax.set(xticks=np.arange(4),xticklabels=['IG','GradInput','Saliency','Occlusion'],ylim=(0,1.05),ylabel='Mean retained atom fraction',title=title)
        ax.tick_params(axis='x',labelsize=8)
    axes[0].legend(frameon=False,fontsize=7)
    fig.tight_layout()
    for suffix in ['png','pdf','svg']: fig.savefig(HERE/f'Figure_set_families.{suffix}',dpi=600,bbox_inches='tight')
    plt.close(fig)


def selfcheck():
    from sklearn.metrics import roc_auc_score,average_precision_score
    rng=np.random.default_rng(381)
    for m in [1,2,3,9,10,29,100,101]:
        for _ in range(30):
            s=rng.integers(-2,3,m).astype(float); t=rng.random(m)<.4
            order,k=counts_for(s)
            auc,ap=atom_metrics(s[order],t[order])
            if t.any(): assert abs(ap-average_precision_score(t,s))<1e-12
            if t.any() and not t.all(): assert abs(auc-roc_auc_score(t,s))<1e-12
            for fi in range(4):
                previous=set()
                for q in Q:
                    current=set(order[:k[fi,q]])
                    assert previous.issubset(current)
                    previous=current
                    if fi==0: assert k[fi,q]==(q*m+99)//100
    q,c=calibrate(np.zeros((8,101)),np.ones(8,bool),.1); assert q==100 and c['fallback']
    q,c=calibrate(np.zeros((9,101)),np.ones(9,bool),.1); assert q==0 and not c['fallback']
    q,c=calibrate(np.zeros((0,101)),np.ones(0,bool),.1); assert q==100 and c['fallback']
    (HERE/'boundary_checks.json').write_text(json.dumps({'status':'PASS','random_arrays':240,'metric_reference':'sklearn roc_auc_score and average_precision_score','checks':['integer counts','nested sets','endpoints','constant scores','ties','AUROC/AP','small-n fallback','empty-calibration fallback']}),encoding='utf-8')
    print('boundary checks PASS',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cell');parser.add_argument('--force',action='store_true');parser.add_argument('--aggregate',action='store_true');parser.add_argument('--selfcheck',action='store_true')
    args=parser.parse_args()
    if args.selfcheck:selfcheck()
    if args.cell:run_cell(Path(args.cell),args.force)
    if not args.cell and not args.selfcheck and not args.aggregate:
        for path in sorted((HERE.parent/'scores').glob('*.npz')):run_cell(path,args.force)
    if args.aggregate:aggregate()
