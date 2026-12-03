# Reproducing the December 2026 revision

*Comparing atom-level explanations of molecular graph neural networks at a common missed-reference risk target* uses a common target for the expected proportion of reference atoms omitted. Each method selects its own parameter on calibration molecules. The resulting test risks and atom budgets can differ across models and methods.

## Check the reported numbers

From the repository root, use Python 3 to run:

```bash
python -B revision_r4/verify_public.py
```

This checks the SHA-256 digests of the revision files, averages task-level results and compares matched models using [the supplied aggregate tables](published_aggregates/README.md). On the eight tasks excluding B, P and X, the mean retained fractions are 0.639927 for occlusion, 0.782718 for integrated gradients (IG), 0.785534 for saliency and 0.867647 for gradient × input. All four use population A and an omission target of 0.10.

On the first official B-XAIC split, 17 of 42 matched IG models changed their calibrated percentage after fresh training. The largest absolute change in mean nonempty-reference test retention was 0.169731. For the K4_2ar Close GCN, 24,429 eligible official test rows yielded a PharmacoScore of 0.460340. The source paper reports 0.467 ± 0.193. The cause of the difference is unresolved.

## Run the molecular analyses

Use a separate checkout or working copy for computations. The primary and B-XAIC training workflows use the environment in [requirements.txt](requirements.txt); the pharmacophore computation uses a [separate CPU environment](requirements_m7_cpu.txt). Checkpoint-specific results depend on which weights were evaluated.

| Analysis | Inputs and coverage |
| --- | --- |
| [Original 66 predictors](PRIMARY.md) | The pinned B-XAIC and Graph Attribution inputs plus the original 66 GIN/GCN checkpoints. The code scores every calibration and test molecule for the positive logit using four methods. Labels and reference masks enter the subsequent evaluation. The original checkpoint binaries are an external dependency. |
| [Fresh B-XAIC training](engines/m6/README.md) | The seven B-XAIC tasks, five official splits, two backbones and three seeds give 210 new fits. The released code includes the aggregate frozen-model operating points for the paired comparison; fresh training uses the pinned B-XAIC data. An independent rerun of the frozen side requires the original weights. |
| [Pharmacophore case](m7/README.md) | The pinned public Pharmaco-Explainer source, released K4_2ar checkpoint and two original tables. Separate instructions cover data retrieval, source scoring, official-row evaluation and the fixed 512/512 calibration comparison. |

The primary analysis uses Python 3.12 and CUDA. From the repository root, the main commands are:

```bash
python revision_r4/fetch_inputs.py --scope primary
# Once the 66 original checkpoints are in revision_r4/checkpoints:
python revision_r4/run_rebuild.py preflight
python revision_r4/run_rebuild.py all
python revision_r4/run_rebuild.py target
python revision_r4/run_rebuild.py tolerance
python revision_r4/run_rebuild.py figures
```

The freshly fitted 210-model workflow starts with `python revision_r4/fetch_inputs.py --scope bxaic` and `python revision_r4/run_rebuild.py m6-prepare`. Use `m6-pilot` for a representative fit or `m6-all` for the grid. For the pharmacophore case use the [dedicated asset, CPU and plotting instructions](m7/README.md). With the primary plotting dependencies installed, `python revision_r4/code/make_graphical_abstract.py` redraws the graphical abstract from its four published panel rows under `revision_r4/rebuild/graphical_abstract/`.

## Validation scope

On the recorded Windows CUDA setup, a representative rerun through the exported primary pipeline reproduced all three selected score files byte for byte (B-XAIC indole/GIN/42, rings-count/GCN/42 and Graph Attribution benzene/GIN/42). Independent reconstruction of sets checked 36 calibration operating points. [Primary execution checks](validation/primary_representative_run.json) record the comparison. The public aggregate check runs without these model files. [B-XAIC source validation](validation/m6_source_validation.json) checked 49,999 prepared molecules, all 140 split/task/partition groups, and the paired summaries. The code export was tested with a 64-graph pharmacophore pilot and a separate 32-graph source check. The full 210-model training and full pharmacophore scoring were not repeated for this code synchronization.

The manuscript and supporting information share these calculations. The September P01–P24 paths at the repository root describe earlier protocols. Package access and third-party terms are documented in [the source notices](../THIRD_PARTY_NOTICES.md).
