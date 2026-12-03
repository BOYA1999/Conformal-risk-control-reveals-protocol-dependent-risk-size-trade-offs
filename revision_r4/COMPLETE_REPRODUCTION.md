# Complete reproducibility artifacts for the revised manuscript

This tagged release accompanies *Comparing atom-level explanations of molecular graph neural networks at a common missed-reference risk target*. It contains the original 66 predictor checkpoints, the recorded primary and target-sensitivity scores, all 210 B-XAIC training checkpoints and scores, the source-aligned pharmacophore records, and the numerical sources of the manuscript and supplementary figures.

[Download the tagged release](https://github.com/BOYA1999/Conformal-risk-control-reveals-protocol-dependent-risk-size-trade-offs/releases/tag/rechem-r4-reproducibility-20261203). Each asset and each extracted file has a SHA-256 entry in [release_assets.json](release_assets.json).

| Asset | Contents |
| --- | --- |
| primary_artifacts.zip | 66 original checkpoints, 66 fixed-positive score caches and six observed-target sensitivity caches, source identities and restoration manifests |
| analysis_artifacts.zip | Complete per-cell, task, family and panel tables, calibration/risk curves, figure sources and recorded figure exports |
| m6_artifacts.zip | 210 newly trained checkpoint files, 210 complete score caches, calibration results, predictions, split/seed/backbone summaries and Figure S3 sources |
| m7_artifacts.zip | Complete molecular and atom scores, official test-row identities, predictions, calibration results, single-graph sensitivity scores and Figure 6 sources |
| bxaic_inputs.zip | The two unmodified pinned B-XAIC input files, with CC BY-SA 4.0 attribution |
| m7_inputs.zip | Three official pharmacophore data/checkpoint assets and the fixed source tree, with their CC BY 4.0 and MIT notices |

## Install and retrieve the files

Use Python 3.12. The numerical re-execution was tested with the recorded Windows environments. The primary scoring and B-XAIC training use an NVIDIA CUDA GPU. The M7 source model uses its separately recorded CPU environment. [Environment records and dependency locks](environments/README.md) give the exact versions.

From the repository root, run these commands in the primary environment:

~~~sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r revision_r4/environments/requirements_primary_lock.txt
python revision_r4/fetch_artifacts.py
python revision_r4/fetch_inputs.py --scope primary
python revision_r4/fetch_artifacts.py --verify-only
~~~

The artifact downloader installs the checkpoint files, recorded outputs and permitted input mirrors under revision_r4. The input downloader verifies all 22 primary files and retrieves the 20 Graph Attribution files directly from their fixed upstream commit. The separate Graph Attribution data notice applies to those files. Source tensor order, labels, split indices and atom references are preserved by the original loaders.

The released primary score archives retain source IDs, offsets, logits and the four methods' atom scores. Labels and reference arrays are reconstructed from the official inputs using restore_recorded_scores.py. The restoration checks exact arrays and records original-file hash comparisons for all 72 NPZ files. Compression-library differences can change NPZ bytes without changing the arrays; the recorded Windows restoration matched all 72 original file hashes.

## Recompute the recorded results

~~~sh
python revision_r4/replay_primary_recorded.py analyze
python revision_r4/replay_m6_recorded.py tables
python revision_r4/replay_m6_recorded.py analyze
python revision_r4/replay_m7_recorded.py
~~~

The primary command restores the complete caches, recalibrates all 66 cells, recomputes the target comparison and exact-boundary audit, draws the figures, and compares the numerical tables. M6 analyze recalibrates and evaluates every recorded cell. M6 tables rebuilds the stability and paired-comparison tables and Figure S3 from the recorded per-cell outputs. M7 independently evaluates the complete saved atom-score vectors, official repeated test rows, molecular prediction scores and calibration policies.

Freshly generated results go under rebuild/, while the released reference files stay under recorded/. Each replay writes a machine-readable comparison report. The [primary](PRIMARY.md), [training stability](engines/m6/README.md) and [pharmacophore](m7/README.md) pages describe the detailed inputs and commands.

## Evaluate the model weights again

~~~sh
python revision_r4/replay_primary_recorded.py rescore
python revision_r4/replay_m6_recorded.py rescore
~~~

The primary command recomputes all 66 score files from the original checkpoints and molecular inputs under rebuild_rescore/. M6's rescore command documents its cell-selection options and compares the new arrays with the released scores.

For M7, activate the CPU environment specified in environments/requirements_m7_lock.txt and run the complete commands in [the module instructions](m7/README.md). The released asset mirrors provide all model, table and source inputs. For fresh five-split B-XAIC training, use run_rebuild.py m6-prepare followed by m6-all; its 210 fits form a new run whose differences from the recorded fitted weights can be measured.

## Scientific scope and attribution

The four primary explainers share a fixed positive-class logit and a common calibration risk target. Their test risks can differ. Labels and atom references are used for evaluation and calibration. Population-A and population-B results retain their separate denominators. The originally specified methods were IG and GradInput; occlusion and Saliency were retrospective additions.

The official-row pharmacophore reconstruction gives 0.460340, while the source article reports 0.467 ± 0.193. The difference remains unresolved. Its source-aligned prediction cohort contains 41,684 official test rows representing 40,774 unique molecules.

The MIT license covers repository-authored code and documentation. Source-specific notices cover datasets, source software, released third-party weights and data-derived records. The input archives retain the original licenses and attribution. Figures and tables are identified with the source study and fixed analysis version.

Package supply, replay from saved scores, model inference, fresh training and fresh environment installation have separate validation scopes. The records in validation/ state the work actually performed.

## Validation of this release

The original 66 models were evaluated again in the recorded environment: all 66 score archives matched byte for byte. Restoring all 72 primary and target-sensitivity caches recovered their original complete-file hashes. Replaying the primary analysis reproduced 358 scientific CSV tables exactly; saved synthetic validation fixtures are retained as examples and excluded from that count.

All 210 M6 recorded cells were recalibrated and evaluated again, reproducing 1,050 per-cell CSVs and 24 summary/identity CSVs byte for byte. One full M6 model was independently rescored. The complete M7 source-model evaluation and prediction cohort were rerun; the full saved single-molecule sensitivity vectors were re-evaluated separately. Detailed scopes are in validation/.

Both exact dependency locks passed binary-package resolution (48 primary and 42 M7 packages), with download URLs and SHA-256 hashes recorded. Fresh installation and another complete 210-model training campaign were not performed for this publication check.
