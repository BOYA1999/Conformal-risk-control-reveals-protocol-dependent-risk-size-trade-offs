"""Recompute pharmacophore metrics, calibrated sets and Figure 6 from recorded scores."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "m7"
RECORDED = ROOT / "recorded/m7"
RUN = ROOT / "rebuild/m7_recorded"
OUTPUT = RUN / "outputs"
EVIDENCE = RUN / "paper_evidence"
OUTPUT.mkdir(parents=True, exist_ok=True)
EVIDENCE.mkdir(parents=True, exist_ok=True)

manifest = json.loads((RECORDED / "artifact_manifest.json").read_text(encoding="utf-8"))
for item in manifest["records"]:
    path = ROOT / item["path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(f"Recorded artifact mismatch: {item['path']}")

frame = pd.read_parquet(RECORDED / "outputs/full_attributions.parquet")
if len(frame) != 24581 or frame.ID.nunique() != 24581:
    raise ValueError("Unexpected attribution population")
recomputed = []
for row in frame.itertuples(index=False):
    y = np.asarray(row.y_true)
    scores = np.asarray(row.source_score)
    if len(y) != row.n_atoms or len(scores) != len(y) or set(y) != {0, 1}:
        raise ValueError(f"Invalid atom alignment: {row.ID}")
    recomputed.append((roc_auc_score(y, scores), average_precision_score(y, scores)))
recomputed = np.asarray(recomputed)
if not np.allclose(frame[["atom_auc", "atom_ap"]], recomputed, rtol=0, atol=1e-12):
    raise ValueError("Recorded atom metrics differ from the scores")
frame[["atom_auc", "atom_ap"]] = recomputed
frame.to_parquet(OUTPUT / "full_attributions.parquet", index=False)
cal = frame.loc[(frame.split == "val") & frame.selected_slice]
test = frame.loc[(frame.split == "test") & frame.selected_slice]
official_ids = pd.read_csv(RECORDED / "outputs/official_eligible_test_rows.csv")
official = official_ids.merge(frame.loc[frame.split == "test"], on="ID", validate="many_to_one")
if (len(cal), len(test), len(official)) != (512, 512, 24429):
    raise ValueError("Calibration or official-row denominators differ")
metrics = []
for population, data in [
    ("validation_512", cal), ("test_512", test),
    ("test_eligible_unique", frame.loc[frame.split == "test"]),
    ("test_source_rows_eligible", official),
]:
    metrics.append({
        "population": population, "n": len(data),
        "mean_atom_auc": float(data.atom_auc.mean()),
        "mean_atom_ap": float(data.atom_ap.mean()),
        "mean_reference_fraction": float(data.reference_fraction.mean()),
    })
pd.DataFrame(metrics).to_csv(OUTPUT / "pharmacoscore_populations.csv", index=False)

adapter_tree = ast.parse((SOURCE / "historical_adapter.py").read_text(encoding="utf-8-sig"))
random_node = next(node for node in adapter_tree.body
                   if isinstance(node, ast.FunctionDef) and node.name == "random_scores")
salt_node = next(node for node in adapter_tree.body if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == "SALT" for target in node.targets))
random_env = {"hashlib": hashlib, "np": np}
exec(compile(ast.Module(body=[salt_node, random_node], type_ignores=[]), "source_random", "exec"), random_env)
tree = ast.parse((SOURCE / "run_m7.py").read_text(encoding="utf-8-sig"))
start = next(i for i, node in enumerate(tree.body) if isinstance(node, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "cal" for t in node.targets))
end = next(i for i, node in enumerate(tree.body) if i > start and isinstance(node, ast.Expr)
           and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
           and isinstance(node.value.func.value, ast.Name)
           and node.value.func.value.id == "summary" and node.value.func.attr == "update")
namespace = {"np": np, "pd": pd, "frame": frame, "O": OUTPUT,
             "adapter": SimpleNamespace(random_scores=random_env["random_scores"])}
exec(compile(ast.Module(body=tree.body[start:end], type_ignores=[]), "source_crc", "exec"), namespace)
comparisons = {}
for name in ["pharmacoscore_populations.csv", "crc_calibration_curves.csv", "crc_summary.csv", "crc_test_molecules.csv"]:
    expected = pd.read_csv(RECORDED / "outputs" / name)
    actual = pd.read_csv(OUTPUT / name)
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, atol=1e-12, rtol=0)
    comparisons[name] = {"rows": len(actual), "maximum_numeric_tolerance": 1e-12}

prediction_rows = []
prediction_dir = RECORDED / "paper_evidence/close_prediction"
for population, name in [("unique_IDs", "predictions_unique.csv"),
                         ("official_rows_duplicates_retained", "predictions_official_rows.csv")]:
    data = pd.read_csv(prediction_dir / name)
    y = data.y.to_numpy()
    probability = data.source_sigmoid_probability_float32.to_numpy()
    hard = (probability > .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, hard).ravel()
    prediction_rows.append({
        "population": population, "n": len(data), "positive": int(y.sum()),
        "negative": int((y == 0).sum()),
        "continuous_logit_auroc": roc_auc_score(y, data.logit),
        "continuous_logit_ap": average_precision_score(y, data.logit),
        "sigmoid_float32_auroc": roc_auc_score(y, probability),
        "sigmoid_float32_ap": average_precision_score(y, probability),
        "source_thresholded_auc": roc_auc_score(y, hard),
        "source_accuracy": accuracy_score(y, hard),
        "source_precision": precision_score(y, hard),
        "source_recall": recall_score(y, hard), "thresholded_f1": f1_score(y, hard),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "threshold_rule": "source float32 sigmoid probability >0.5",
    })
prediction = pd.DataFrame(prediction_rows)
prediction.to_csv(EVIDENCE / "prediction_metrics.csv", index=False)
pd.testing.assert_frame_equal(prediction, pd.read_csv(prediction_dir / "prediction_metrics.csv"),
                              check_exact=False, atol=1e-12, rtol=0)

shutil.copy2(RECORDED / "outputs/execution_summary.json", OUTPUT / "execution_summary.json")
for name in ["new_policy_controls.py", "make_figure.py"]:
    shutil.copy2(SOURCE / name, RUN / name)
    subprocess.run([sys.executable, "-B", str(RUN / name)], check=True)
for name in ["new_policy_descriptive_controls.csv", "new_policy_equal_size_control_index.csv",
             "new_policy_equal_size_control_inclusive.csv"]:
    actual = pd.read_csv(OUTPUT / name)
    pd.testing.assert_frame_equal(actual, pd.read_csv(RECORDED / "outputs" / name),
                                  check_exact=False, atol=1e-12, rtol=0)
    comparisons[name] = {"rows": len(actual), "maximum_numeric_tolerance": 1e-12}
single = pd.read_parquet(RECORDED / "paper_evidence/full_single_molecule_source_replay.parquet")
single = single.merge(frame[["ID", "split", "y_true"]], on="ID", validate="one_to_one")
if len(single) != 24069 or not single.split.eq("test").all():
    raise ValueError("Unexpected single-graph replay population")
single_auc = np.asarray([
    roc_auc_score(row.y_true, row.source_score_single)
    for row in single.itertuples(index=False)
])
if not np.allclose(single_auc, single.atom_auc_single, atol=1e-12, rtol=0):
    raise ValueError("Single-graph score AUROCs differ from their recorded metrics")
single["atom_auc_recomputed"] = single_auc
single_rows = official_ids.merge(single[["ID", "atom_auc_recomputed"]], on="ID", validate="many_to_one")
single_summary = {
    "unique_graphs": len(single), "official_eligible_rows": len(single_rows),
    "unique_pharmacoscore": float(single_auc.mean()),
    "official_pharmacoscore": float(single_rows.atom_auc_recomputed.mean()),
    "scope": "Recomputed from all recorded single-graph atom score vectors and reference masks",
}
if abs(single_summary["official_pharmacoscore"] - 0.46034064841846606) > 1e-12:
    raise ValueError("Single-graph official-row mean differs")
(EVIDENCE / "single_graph_recomputed_summary.json").write_text(
    json.dumps(single_summary, indent=2), encoding="utf-8"
)

result = {
    "status": "PASS", "attribution_molecules": len(frame), "official_eligible_rows": len(official),
    "official_pharmacoscore": float(official.atom_auc.mean()),
    "official_pharmacoscore_sd_ddof0": float(official.atom_auc.std(ddof=0)),
    "published_mean": .467, "difference_from_published": float(official.atom_auc.mean() - .467),
    "single_graph_replay": single_summary,
    "prediction_unique": 40774, "prediction_official_rows": 41684,
    "prediction_metrics": prediction_rows, "table_comparisons": comparisons,
    "source_crc": "Executed unchanged calibration and set-selection AST from m7/run_m7.py",
    "scope": "Replay of recorded scores and predictions; model inference is the separate m7 source workflow",
}
(RUN / "replay_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))

