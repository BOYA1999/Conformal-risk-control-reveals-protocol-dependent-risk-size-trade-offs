# M7: released pharmacophore checkpoint reconstruction

This directory supplies the code used for the pharmacophore case in the R4 manuscript (Methods 2.8, Figure 6 and SI S10–S12). R4 retains the R3 scientific results. It is separate from the 66-model primary experiment and the 210-model B-XAIC training analysis. The Git directory contains executable source and configuration. The accompanying m7_inputs.zip provides the fixed official data, released checkpoint and upstream source; m7_artifacts.zip provides complete recorded atom scores, identities, references, predictions and derived numerical tables.

## Fixed official assets

Run from the repository root:

```console
python revision_r4/m7/fetch_assets.py --print-plan
python revision_r4/m7/fetch_assets.py
python revision_r4/m7/fetch_assets.py --verify-only
```

The first command only prints the acquisition plan. Full acquisition is 553,564,391 bytes (about 528 MiB), before source extraction and generated outputs. Files are downloaded directly from the official upstream repositories and checked against the sizes and SHA256 values in `asset_sources.json`. Every one of the 52 extracted source files is also verified before scoring. `--only source` fetches just the 842,623-byte source archive. `--only data` fetches the two raw tables and released checkpoint. Existing files are verified rather than silently overwritten. A failed `.download` file is not accepted as an asset.

- Source: [pharmaco-explainer](https://github.com/AdamSulek/pharmaco-explainer), commit `f40599677e52574b86d8e7ccc6dc842471519cbd`, MIT license. The downloaded source retains its LICENSE and copyright notice.
- Tables and checkpoint: [official Hugging Face dataset](https://huggingface.co/datasets/klimczakjakubdev/pharmaco-explainer), revision `fb38e88acd4b486a4ba9df74dccfa701e05d01b1`, CC BY 4.0. Source-specific reuse and attribution obligations remain applicable.
- The checkpoint is loaded only after verifying its official pinned SHA256. PyTorch pickle checkpoints are executable serialization formats; use this verified official asset, not an arbitrary replacement file.

The ignored `inputs/`, `upstream/`, `outputs/` and `paper_evidence/` directories hold local assets/results. Do not add them to a source-only publication.

## Environment

The executed scientific reconstruction used Windows, Python 3.12.0, torch 2.11.0+cpu, PyG 2.5.0, NumPy 1.26.4, pandas 2.3.3, PyArrow 17.0.0, SciPy 1.17.1, scikit-learn 1.8.0 and RDKit 2026.3.3. Exact direct dependencies are recorded in `../requirements_m7_cpu.txt`; install into a separate CPU environment, not over the primary CUDA environment:

```console
python -m pip install -r revision_r4/requirements_m7_cpu.txt
```

Use that environment's Python for every M7 numerical command below. Acquisition itself only uses the Python standard library. A fresh installation of this requirements file has not been claimed as validated; the manuscript's exact execution/rebuild checks used the disclosed existing Windows environment. Record the actual runtime with `audit_environment.py` after fetching assets.

Figure rendering was performed separately using Matplotlib 3.10.8 in the primary plotting environment. `requirements_plot.txt` records this extra dependency; it is not required for scoring or numerical verification. The original CPU scientific environment did not contain Matplotlib.

The pinned source archive contains the authors' exact `envs/x86.yaml` and `envs/aarch64.yaml` exports. Its x86 export differs from the reconstruction (Python 3.10.18, torch 2.3.1+cpu, PyG 2.7.0, RDKit 2025.3.3); no checkpoint-to-export mapping was established. An isolated attempt at the original x86 pins resolved Conda dependencies and verified all 150 package archives, but installation rolled back on a Windows-mounted filesystem symbolic-link/case-sensitivity limitation. Native pip resolution and Linux scientific scoring were not executed. This is a local host limitation, not demonstrated upstream dependency incompatibility, and is not an established cause of the published-score difference. No environment installer or system modification is run by these scripts.

## Execute

After acquisition, the scripts resolve inputs relative to their own directory and may be called from any working directory:

```console
python revision_r4/m7/run_m7.py --pilot
python revision_r4/m7/run_m7.py
python revision_r4/m7/verify_m7.py
python revision_r4/m7/new_policy_controls.py
python revision_r4/m7/audit_published_value.py
python revision_r4/m7/audit_split_membership.py
python revision_r4/m7/audit_allclass_membership.py
python revision_r4/m7/audit_environment.py
```

The pilot evaluates 64 selected molecules from the fixed slice (the first rows under the stored split/rank ordering) in the same 32-graph source batches, including source/adapter alignment and representative single-graph comparisons. It is an execution smoke check, not the full test analysis. The full run generates 512 selected calibration molecules and all 24,069 eligible unique test IDs. It writes complete atom scores, a separately identified 512-ID test slice, population metrics, integer-grid CRC curves and selected test results. `verify_m7.py` independently replays 32 graphs in a fresh process and checks the ordered 1,024-ID calibration/test slice against its recorded SHA256, without requiring a private data file.

The optional complete single-graph replay and the checkpoint-specific molecular-prediction audit are separate computations:

```console
python revision_r4/m7/replay_single_molecule.py
python revision_r4/m7/predict_close_cohort.py --pilot
python revision_r4/m7/predict_close_cohort.py
python revision_r4/m7/verify_close_prediction.py
```

The single-graph attribution replay requires the full main M7 run. The prediction audit verifies the fixed assets directly and can run independently. Prediction uses every Close-test molecule, including constant atom references. Run the figure command in the plotting environment after `new_policy_controls.py`:

```console
python revision_r4/m7/make_figure.py
```

For a separate clean output tree, the repository's `run_rebuild.py` M7 routes copy these code/configuration files plus acquired assets into `rebuild/m7`. The M7 numerical routes require `--m7-python` for the separate CPU interpreter. Do not select a scientific environment by substituting labels or changing source scores.

## Scientific definitions and limitations

The pinned source model concatenates post-ReLU outputs from all three convolution layers before pooling. The explained scalar is the pre-sigmoid positive logit. Atom scores are signed sums of activation-gradient products; no extra ReLU or normalization is applied. Graph features and edge order are checked against the source graph builder. The released loader/checkpoint uses 42 features, whereas the paper describes 43; this discrepancy is recorded without a causal explanation. Reference labels do not enter score generation.

The source metric consumes molecule-level vectors; the source scorer emits scalar atom values. The adapter assembles exactly one scalar per source atom in verified order. Strict length alignment replaces the source evaluator's truncation fallback. The underlying PharmacoScore function is executed unchanged; an unchanged end-to-end source shell pipeline is not claimed.

PharmacoScore is the mean within-molecule atom AUROC. Constant atom references are undefined: 15 of 24,084 positive unique test IDs are excluded, leaving 24,069 eligible unique IDs or 24,429 official rows with duplicates. The fixed 512-test slice, complete eligible unique population and official repeated rows are distinct denominators. Molecular ROC-AUC is undefined on the positive-only explanation population.

CRC here uses only reference-positive molecules with `0 < reference atoms < total atoms`, a narrower population than the main study's nonempty-reference population A. The original hash salt and deterministic 512-calibration/512-test ID selection are retained. Integer counts are `k=(q*m+99)//100`, with `q=0` empty and `q=100` full; atom-index ties are primary and inclusive ties are separate. Each method/calibration family chooses its own q from calibration data. Random and schedule-matched reference-first controls are diagnostic. Test risk is not forced to equal 0.10, and the claim is not a per-cell high-probability guarantee.

The [source article](https://doi.org/10.1016/j.jocs.2026.102946), Supplementary Table S5, p. 7, reports GCN Grad-CAM / K4_2ar Close `0.467 +/- 0.193`. The disclosed Windows official-eligible-row reconstruction is `0.4603401285`, across-molecule AUROC SD `0.1920440396` (ddof=0), mean difference `-0.0066598715`. Neither displayed mean nor SD is reproduced to three decimals. The full single-graph replay gives `0.4603406484`; normalization, ReLU, duplicate and correct-positive diagnostics do not resolve the discrepancy. These diagnostics never replace the primary population or scores. The publication's exact checkpoint hash, score table and ± estimator were not established. Its main Table 2 GCN `0.841` result is GNNExplainer, a different method.

The continuous-logit molecular AUROC for all 41,684 official Close-test rows is `0.961272`; the source's threshold-before-AUC function gives `0.897187`, equal to balanced accuracy. This prediction cohort differs from the earlier base-test population and is not a substitute for PharmacoScore reproduction. Scientific reproduction is limited to the executed Windows environment, not an established match to the publication environment.

## Code lineage

`PROVENANCE.json` records baseline/public code hashes and the narrow changes required for source-only execution. Scientific class/function bodies retained in `historical_adapter.py` are AST-identical to the executed adapter. Its unused legacy analysis CLI was omitted to avoid exposing a different historical population/set protocol as the R4 analysis. Paper PDFs, screenshots and author/private paths are not prerequisites or distributed payloads. Source reconstruction success and the unresolved published scalar are reported separately.

## Packaging validation (3 December 2026)

The fixed source ZIP was actually downloaded and all 52 extracted member hashes passed. A 64-molecule run completed in 16.2 seconds in the disclosed CPU environment, with source/adapter features, edges, activations, gradients and scores exactly equal. The independent 32-graph verifier and 1,024-ID order hash passed. The publication-value audit executed without any local paper PDF or screenshot, using the preserved full cache solely to test that adapted audit entry. Raw assets were supplied from previously verified local files for this smoke. This task did not repeat the complete 24,581-molecule computation or install a fresh environment.


## Complete archive and recorded-output replay

Run python revision_r4/fetch_artifacts.py --assets m7_inputs m7_artifacts from the repository root. The fixed release tag is rechem-r4-reproducibility-20261203. The downloader restores fixed inputs under m7/ and recorded outputs under recorded/m7/.

Use the primary analysis/plotting environment to run python revision_r4/replay_m7_recorded.py.

The replay verifies every recorded file hash and recomputes atom AUROC/AP for all 24,581 stored molecules. Official row identities preserve duplicates when computing the 24,429-row PharmacoScore. The original signed-score, ReLU, random, reference-first and schedule-matched CRC logic is executed from the published run_m7.py AST. It reconstructs 1,010 calibration records, 10 selected policies and 5,120 per-molecule policy outcomes, verifies full prediction AUROC/AP from recorded logits and redraws Figure 6. It also recomputes the 0.4603406484 official-row mean from all 24,069 recorded single-graph atom-score vectors and matched reference masks. Outputs go to rebuild/m7_recorded/. The source-model commands above regenerate the scores from the checkpoint and structures.

## Complete source execution validation

The December 2026 full reproduction check regenerated all 24,581 batched attribution graphs and CRC calculations in 150.3 seconds in the disclosed CPU environment. It predicted all 40,774 unique Close-test molecules in 39.4 seconds and expanded them to the 41,684 original test rows. Fifteen numerical CSV/Parquet outputs matched the frozen recorded files byte for byte. Figure 6 pixels matched the frozen figure. The independent 32-graph, 1,024-ID-order and complete prediction-cohort checks passed. Details are in ../validation/m7_full_reproduction.json.

This check used the fixed, hash-verified official assets in the mirrored input bundle and the existing CPU environment. A new environment installation and the full single-graph 24,069-molecule sensitivity were not repeated in this check. Public transfer checks are recorded separately. The published PharmacoScore discrepancy is unchanged.
