# Revised analysis and recorded scientific assets

The [complete reproduction guide](COMPLETE_REPRODUCTION.md) provides the tagged model checkpoints, score caches, data inputs, figure-source tables and execution commands for the December 2026 revision.

## Get the recorded artifacts

~~~sh
python revision_r4/fetch_artifacts.py
python revision_r4/fetch_inputs.py --scope primary
python revision_r4/fetch_artifacts.py --verify-only
~~~

Install the [recorded primary or M7 environment](environments/README.md) before scientific execution. Use Python 3.12 and the stated CUDA configuration for primary model scoring and B-XAIC training.

## Recompute the results

~~~sh
python revision_r4/replay_primary_recorded.py analyze
python revision_r4/replay_m6_recorded.py tables
python revision_r4/replay_m6_recorded.py analyze
python revision_r4/replay_m7_recorded.py
~~~

The commands use the original recorded scores to independently reconstruct calibrated policies, atom and molecular metrics, population denominators, task/panel summaries and figures. The primary replay restores source annotations from the fetched original graphs, verifies the exact arrays, and reports all 72 original NPZ hash comparisons. All 66 original primary and 210 stability-model weight files are supplied in the tagged release.

For inference from weights, run replay_primary_recorded.py rescore, use the [M6 rescore entry](engines/m6/README.md), or follow the complete [M7 CPU workflow](m7/README.md). Fresh five-split training remains available through run_rebuild.py m6-all.

## Lightweight check

~~~sh
python -B revision_r4/verify_public.py
~~~

This checks the source manifest and the [small aggregate tables](published_aggregates/README.md). The eight-task retained fractions are 0.639927 for occlusion, 0.782718 for IG, 0.785534 for saliency and 0.867647 for GradInput. The complete checkpoint-paired analysis records 17 of 42 split-0 IG pairs with a changed q and a largest absolute retention difference of 0.169731.

The source-aligned pharmacophore reconstruction gives 0.460340 on 24,429 eligible official test rows. The source article's displayed mean is 0.467; the cause of that difference remains unresolved. Complete-population prediction uses 41,684 official test rows representing 40,774 unique molecules.

[Validation records](validation/) state the executed scope. Source data, source software, pretrained weights and data-derived records retain their source-specific terms. The repository MIT license covers repository-authored code and documentation.
