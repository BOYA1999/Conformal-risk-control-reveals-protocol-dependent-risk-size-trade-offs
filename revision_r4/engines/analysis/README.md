# Analysis engine

The runner copies these modules to `rebuild/analysis/`. Inputs are complete class-1 score caches in `rebuild/scores/`; raw data and checkpoint paths are handled by the scorer.

- `run_analysis.py --selfcheck`: endpoint, integer cardinality, ties, constant scores, nestedness, AUROC/AP and fallback checks against independent calculations.
- `run_analysis.py --cell PATH`: analyze one complete score cache.
- `run_analysis.py --aggregate`: combine existing complete cells and draw the calibration-policy/set-family figures. `analysis_status.json.complete` is true only for all 66 cells.
- `independent_validate.py`: reconstruct primary global-fraction sets and calibration minima explicitly from cached scores.
- `postprocess.py`: final corrected-versus-naive summaries, paired sign tests, diagnostic figures and predictor metrics.
- `make_summary.py`: human-readable full-panel result summary, after postprocessing.

Final ordering is **cell analysis -> aggregate -> postprocess -> make_summary**. Postprocessing must run last for `predictor_metrics.csv`: its final continuous prediction score is float64(logit1)-float64(logit0), with finite-precision sigmoid sensitivity columns retained. The atom-attribution target remains the class-1 logit.

Per-cell outputs include `operating_points.csv`, `curves.csv`, `policy_path.csv`, `strata.csv`, `atom_metrics.csv`, `test_sets.npz` and `complete.json`. Saved rankings and counts reconstruct all test sets, including empty-reference molecules. The primary actual ranking, matched random ranking and reference-first ranking use their explicitly recorded schedules. Only calibration data choose policies.

`policy_path.csv` uses alpha=.01,...,.50. The highlighted .05/.10/.20 points are entries from the same path. Test risk is not forced to equal alpha. Task-bootstrap intervals use 5,000 resamples with seed 20261202 and are descriptive of this finite panel, conditional on the fitted models/calibration samples; tasks share molecules and belong to two families.

`target_sensitivity_driver.py` compares the six complete rings-count observed-class caches with their primary fixed-positive caches after the matched-batch scorer finishes. It is a label-dependent diagnostic, not a deployment policy.

The root `tolerance` stage runs exact-fraction checks and the frozen-case adjudicator. The latter is specific to the two verified matched-random/minmax equality cases in the original 66-cell analysis, not a general adjudicator for arbitrary new datasets. If the expected frozen audit counts differ, the runner stops before applying it.

See `../../provenance/analysis_definition.md` for populations, scores, tie rules and aggregation definitions. Generated tables, molecular caches and plots stay in the ignored rebuild directory.
