# Fixed-positive analysis specification

This specification was frozen on 2026-12-02 for a retrospective re-evaluation of 66 predictors: 11 tasks, GIN/GCN, and seeds 42/123/2026. Reusing these models and molecules is not an independent prospective confirmation.

## Inputs and attribution

B-XAIC uses official split_0, source SDF atom order and the fixed exclusion of source row 997. Graph Attribution uses the archived train/test indices, original node and sender/receiver arrays, labels from y_true.npz, and the final reference-attribution channel. The CSV label columns must not replace y_true.npz. No SMILES reconstruction is used to attach Graph Attribution masks.

Every primary score targets head column 1 of the two-logit cross-entropy classifier. The scoring function receives node features, graph connectivity and batch membership, without labels or reference masks. All calibration/test molecules are scored, including empty references. Labels and references are stored separately for offline evaluation.

The four methods are IG with a zero-feature baseline and 20 right-endpoint integration steps (signed feature sum); GradInput (signed gradient-times-feature sum); Saliency (absolute feature-gradient sum); and occlusion (original class-1 logit minus the logit after zeroing one atom's features, with edges retained).

## Calibration and populations

The primary global-fraction family uses integer q=0,...,100 and k=(q*m+99)//100, with q=0 empty and q=100 full. Score ties use atom index. Exact-tie-inclusive sets are separately calibrated and reported. The main alpha is .10, with .05 and .20 sensitivity points; only calibration data select q.

Population A calibrates missed-reference loss on nonempty-reference calibration molecules, then applies the resulting policy to every test molecule. Population B calibrates on all molecules with empty-reference loss defined as zero. Both report nonempty, empty and complete-population budgets and denominators. Population B's lower unconditional loss can reflect reference-prevalence dilution, not better conditional recovery.

CRC selects the first candidate satisfying (sum(loss)+1)/(n+1) <= alpha, using a 1e-14 numerical comparison tolerance. An empty calibration set or infeasible grid returns the full set with an explicit fallback flag. This is not described as satisfying the empirical corrected criterion. The guarantee is marginal expected loss under the stated exchangeability assumptions, not a high-probability guarantee for a realized calibration set or a bound on every finite test cell.

## Comparators and summaries

Deterministic random rankings hash family, task and molecule ID independently of labels/references. Reference-first rankings use reference information and are diagnostic. Minmax thresholds and cumulative mass using w=max(s-min(s),0) are calibrated independently. Their matched-random and matched-oracle controls preserve each method/family's per-molecule count schedule before recalibration; changed oracle budgets across families are not ranking improvements.

Atom AUROC is undefined for empty/all-atom references. AP is undefined for empty references and equals one for all-atom references. Risk-size area integrates the 101-point test curve against realized mean retention; smaller is better. Summaries average molecules within cells, six cells within tasks, then tasks equally, including 11-task, eight-task excluding B/P/X, family and task views. Calibration-policy curves select q from calibration data at every alpha and plot the resulting test outcomes.

GPU execution uses deterministic algorithms, disabled TF32, gradient batches of 64 and the recorded occlusion batching rule. Fixed-batch replay is distinct from training stability. Fresh five-split B-XAIC models are handled by engines/m6 and do not replace the 66 original checkpoints.
