# Primary fixed-positive analysis

Run commands from the repository root. Python 3.12 and the exact package versions in `revision_r4/requirements.txt` reproduce the recorded primary environment. The scorer requires an NVIDIA CUDA device; the executed reference environment used PyTorch 2.11.0+cu128 on an RTX 5070. There is no silent CPU substitution. The pharmacophore module has a separate CPU environment.

```sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r revision_r4/requirements.txt
python revision_r4/fetch_inputs.py --scope primary
```

The first command records the intended installation, not a claim that a new environment installation was tested during this synchronization. `fetch_inputs.py` obtains 22 version-pinned primary files and validates their SHA256 values. `--verify-only` validates existing files without downloading. B-XAIC-only training can use `--scope bxaic`; M7 assets use `--scope m7` or its module-specific acquisition command. All upstream reuse terms still apply. The tagged release includes the permitted B-XAIC raw-input mirror; Graph Attribution raw files are fetched directly from the fixed official source.

## Original 66-checkpoint comparison

Download the original checkpoints and recorded scores with `python revision_r4/fetch_artifacts.py --assets primary_artifacts analysis_artifacts bxaic_inputs`. The downloader installs all 66 original checkpoint files in `revision_r4/checkpoints/`. Their exact filenames, sizes and hashes are in `provenance/frozen_checkpoints.json`. Input and checkpoint hashes are checked before primary scoring. [Complete release instructions](COMPLETE_REPRODUCTION.md) explain reconstruction from saved scores and re-evaluation from the original weights.

```sh
python revision_r4/run_rebuild.py preflight
python revision_r4/run_rebuild.py all
python revision_r4/run_rebuild.py figures
python revision_r4/run_rebuild.py target
python revision_r4/run_rebuild.py tolerance
```

`preflight` requires the GIN/GCN seed-42 models for rings-count and benzene. It verifies repeated scoring, label/reference removal and mutation, singleton-batch differences, and direct single-atom occlusion. `all` requires the original 66 weights and generates complete calibration/test scores, cell results, independent set checks and final summaries. `target` requires the six complete rings-count primary cells and compares observed-class targets in matching full batches. `tolerance` checks the complete frozen 66-cell policy/path grid and only then applies the verified exact-equality adjudicator.

A smaller complete-cell execution is supported:

```sh
python revision_r4/run_rebuild.py all --cells bxaic__indole__gin__seed42 bxaic__rings-count__gcn__seed42 google__benzene__gin__seed42
```

Partial results are not silently labeled as a complete panel. Final aggregation requires exactly the original 66 cell names, matching input hashes and the unchanged analysis engine. Existing analysis with a stale input/engine hash is rejected; use a fresh local rebuild directory instead of mixing results. `score`, `analyze` and `aggregate` are separate stages when needed. Final order is aggregate, then postprocess, then summary; postprocessing writes continuous float64 logit-margin prediction metrics and does not change the class-1 atom-attribution target.

## Generated outputs

All generated outputs are under the ignored `revision_r4/rebuild/` directory.

| Output | Entry point and prerequisites |
|---|---|
| Complete four-method score caches, including empty references | `score` or `all`; pinned inputs and selected frozen weights |
| A/B calibration, exact ties, adaptive families, random/oracle controls, AUROC/AP/area and explicit set validation | `analyze` or `all`; complete selected score files |
| Final panel/task tables, corrected-vs-naive, paired sign tests and Figures 3–5 / S1–S2 | Automatic after all 66 cell analyses, or `aggregate` |
| Figure 1 workflow and Figure 2 population counts | `figures`; indole–GIN–42 and rings-count–GCN–42 scores/analyses plus B-XAIC SDF and the fixed task-count metadata |
| Six-model target isolation and label-stratum summaries | `target`; original six rings-count weights and their primary score/analysis results |
| Strict-float/exact-fraction boundary audit | `tolerance`; the full original 66-cell analysis |

The actual output filenames retain descriptive names such as `Figure3_calibration_policy_path`, `Figure_primary_comparison`, `Figure_metric_agreement`, `Figure_population_comparison` and `Figure_set_families`; generated captions give their final numbering. See `engines/analysis/README.md` and `provenance/analysis_definition.md` for definitions and data lineage.

## Fresh B-XAIC training

The independent five-split experiment can be run using only public B-XAIC inputs:

```sh
python revision_r4/fetch_inputs.py --scope bxaic
python revision_r4/run_rebuild.py m6-prepare
python revision_r4/run_rebuild.py m6-pilot
python revision_r4/run_rebuild.py m6-all
```

This trains 210 fresh models; it does not reconstruct the original 66 checkpoints. The fresh/frozen comparison uses a completed local primary table when available, otherwise the supplied cell-level aggregate reference snapshot. The recorded comparison source distinguishes snapshot lookup from checkpoint replay. See `engines/m6/README.md` for full requirements, finalization and computational limits. M7 commands and CPU requirements are documented separately in `m7/README.md`.

## Validation performed for this code synchronization

Four representative preflight cells passed repeat and metadata-independence checks. Three complete cells covering both dataset families were rescored and analyzed: all 54 score/identity arrays and their NPZ hashes matched the frozen reference; 15 per-cell CSVs were byte-identical and 1,068 derived arrays matched exactly. Independent explicit reconstruction checked 36 primary operating points. Figure 1 and Figure 2 were regenerated. A 96,488-byte pinned input was actually downloaded and verified, and a deliberate stale-analysis hash was rejected and restored. See `validation/primary_representative_run.json` and `validation/primary_entrypoint_checks.json`.

This synchronization did not rerun all 66 primary cells, the complete target/tolerance analysis or 210-model training. Those full executions were performed in the underlying revision; the present validation is limited to the stated representative operations. Raw inputs, molecular scores, weights, manuscript files and review correspondence are excluded from version control.

## Full tagged-release validation

The subsequent artifact release was tested with all 66 original model checkpoints: all score archives matched their original NPZ hashes. Complete cached-score replay reproduced 358 scientific CSV tables exactly. All 72 primary and target-sensitivity score archives were restored exactly. See validation/primary_full_inference.json, validation/primary_recorded_replay.json and validation/primary_artifact_restoration.json. The representative checks above describe the earlier code-only release.
