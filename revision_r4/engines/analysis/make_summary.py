import json
from pathlib import Path
import numpy as np
import pandas as pd

p=Path(__file__).resolve().parent
status=json.loads((p/'analysis_status.json').read_text())
assert status['complete']
op=pd.read_csv(p/'operating_points_all.csv')
panel=pd.read_csv(p/'panel_summary.csv')
naive=pd.read_csv(p/'corrected_vs_naive_summary.csv')
paired=pd.read_csv(p/'paired_task_bootstrap_and_sign.csv')
metrics=pd.read_csv(p/'metric_ordering_task.csv')
methods=['ig','gradinput','saliency','occlusion']
lines=['# R3 统一校准分析实际结果','', '2026-12-02。全部结果来自本轮固定阳性 class-1、完整校准/测试人口的新缓存，不沿用旧 observed-class 数值。',
       '', f"已完成 {op.cell.nunique()} 个冻结模型cell；{len(op):,} 行校准政策结果；每个cell均含四方法、稳定随机和reference-first、三种主集族与exact-tie敏感性、A/B两个人口和三种alpha。",'']
main=op[(op.method=='ig')&(op.set_family=='global_fraction')&(op.comparator=='actual')&(op.alpha==.1)]
ca=main[main.population=='A'];cb=main[main.population=='B']
lines += [f"完整校准分子出现次数：{int(cb.n_calibration.sum()):,}；完整测试分子出现次数：{int(cb.n_test.sum()):,}。这是跨任务、backbone和seed重复计入的graph occurrences，不能视为独立分子。",'',
          '## 主比较（A，global fraction，alpha=.10）','']
for name in ['eight_without_BPX','all11','bxaic','google']:
    s=panel[(panel.panel==name)&(panel.population=='A')&(panel.alpha==.1)&(panel.set_family=='global_fraction')&(panel.comparator=='actual')]
    lines += [f'### {name}',s[['method','risk_nonempty','retained_nonempty','retained_empty','retained_all','full_set_nonempty']].to_markdown(index=False,floatfmt='.6f'),'']
lines += ['## 共同风险目标并非测试风险相等','']
for method in methods:
    s=op[(op.method==method)&(op.population=='A')&(op.alpha==.1)&(op.set_family=='global_fraction')&(op.comparator=='actual')]
    lines += [f"- {method}: {int((s.risk_nonempty>.1).sum())}/{len(s)} 个有限测试cell的非空风险高于.10；全部保留。CRC不是每cell有限测试风险保证。"]
lines += ['', '## A/B不同风险人口（八任务，global fraction，alpha=.10）','']
s=panel[(panel.panel=='eight_without_BPX')&(panel.alpha==.1)&(panel.set_family=='global_fraction')&(panel.comparator=='actual')&panel.method.isin(methods)]
lines += [s[['population','method','risk_nonempty','risk_all','nonempty_prevalence','retained_empty','retained_all']].to_markdown(index=False,floatfmt='.6f'),'',
          'B的总体损失为提供的空参考赋零；较低总体风险和预算不能解释成条件参考恢复改进。比例×条件风险恒等式在单cell成立，不等同于两个独立宏平均的乘积。','',
          '## 自适应集合（八任务，A，alpha=.10）','']
s=panel[(panel.panel=='eight_without_BPX')&(panel.population=='A')&(panel.alpha==.1)&(panel.comparator=='actual')&panel.method.isin(methods)]
lines += [s[['method','set_family','risk_nonempty','retained_nonempty','full_set_nonempty','retained_empty']].to_markdown(index=False,floatfmt='.6f'),'',
          '同计数日程的随机与reference-first结果完整保存于schedule_matched_comparisons.csv；oracle差额变动不是排序改进。','',
          '## 有校正与无校正选择（主global fraction）','']
s=naive[(naive.population=='A')&(naive.alpha==.1)&(naive.set_family=='global_fraction')&naive.method.isin(methods)]
lines += [s[['panel','method','n_cells','same_q_fraction','mean_delta_retained_nonempty','max_delta_retained_nonempty']].to_markdown(index=False,floatfmt='.6f'),'',
          '## 无阈值指标与面积（任务宏平均）','']
for name,m in [('eight_without_BPX',metrics[~metrics.task.isin(['B','P','X'])]),('all11',metrics)]:
    lines += [f'### {name}',m[m.method.isin(methods)].groupby('method')[['atom_auroc','atom_ap','risk_size_area','retained_nonempty']].mean().to_markdown(floatfmt='.6f'),'']
lines += ['## 逐任务差值与不确定性','',paired[paired.metric=='retained_nonempty'][['panel','method','difference','lo','hi','negative_tasks','tied_tasks','positive_tasks','exact_sign_p_two_sided']].to_markdown(index=False,floatfmt='.6f'),'',
          '重采样单位为task，5000次，seed20261202；固定当前模型/校准。exact sign p为有限面板描述，任务共享分子且仅两家族，不能作独立任务总体推断；没有多重检验主张。','',
          '## 已核验及边界','',
          '- boundary_checks.json：240组含并列/常数的合成边界与sklearn AUROC/AP交叉核对；整数、嵌套端点、fallback通过。',
          '- independent_validation.json：全部主比较点独立按显式集合截取核对cal最小q与完整test指标，另核对全政策人口恒等式和ID。',
          '- 每cell complete.json记录输入与执行代码hash；test_sets.npz含全测试输出集合的可逆排名/计数表示及逐分子AUROC/AP。',
          '- 本分析不声称完成新模型训练、多官方split、外部独立验证或公开发布；这些由其他执行工作单独报告。',
          '- 四方法比较、八任务重点和所有新人口/集合扩展均为本次回顾性修订；未因结果方向选择或丢弃cell。',
          '- Graph Attribution官方cal/test的交换性仍为适用CRC的抽样假设，经验风险本身不能证明该假设。','']
(p/'R3_分析结果与核验.md').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines[:8]))
