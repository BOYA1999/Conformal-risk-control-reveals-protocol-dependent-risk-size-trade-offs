# Numerical checks for the revised manuscript

The CSV files contain task, model-pair or population summaries, with no molecular records. Run `python -B revision_r4/verify_public.py` from the repository root to check the source snapshot and the following calculations.

| File | Rows and aggregation |
| --- | --- |
| `primary_tasks.csv` | One row for each of 11 tasks and six methods/controls. The selected global-fraction policy uses population A and omission target 0.10. Each task averages two architectures and three seeds. The reported eight-task macro averages exclude B, P and X and give each remaining task equal weight. `retained_nonempty` and `risk_nonempty` refer to test molecules with at least one reference atom. |
| `graphical_abstract.csv` | Four primary rows from the recorded panel summary. The verifier cross-checks both the test budgets and the risks against the task-level means. |
| `split0_ig.csv` | All 42 matched IG model pairs for the first official B-XAIC split. Each pair shares the task, architecture and nominal seed. Compare the calibrated integer percentages and the mean fractions of atoms retained on nonempty-reference test molecules. |
| `pharmacoscore.csv` | The signed source Grad-CAM summary for each of five evaluation populations. Only `test_official_eligible_rows` matches the official eligible test-row denominator of 24,429. Comparing its mean with the published 0.467 gives −0.006660. Raw attribution and averaging from individual molecular graphs use the separate pharmacophore workflow. |

The task, graphical abstract, stability and pharmacophore columns come from the recorded revision tables `task_summary.csv`, `panel_summary.csv`, `frozen_vs_fresh_split0_cells.csv` and `normalization_population_comparison.csv`, respectively. The public check uses the stored precision before rounding.

The primary results use B-XAIC (Proszewska, Danel, Antoszek and Rymarczyk) and Graph Attribution (Sanchez-Lengeling et al.). The five-split stability analysis uses B-XAIC. The pharmacophore summaries derive from the released K4_2ar checkpoint, source data and software accompanying Sułek et al. (2026). Data-derived results retain applicable source terms. See the [source notices](../../THIRD_PARTY_NOTICES.md), [B-XAIC dataset card](https://huggingface.co/datasets/mproszewska/B-XAIC/tree/c963b9ee34862b4115dccf7941ba55c9bee16ad0), [Graph Attribution data notice](https://github.com/google-research/graph-attribution/tree/03e7495379df26a21395b25c6a14d92dc27fc3b0/data), and [pharmacophore study](https://doi.org/10.1016/j.jocs.2026.102946).
