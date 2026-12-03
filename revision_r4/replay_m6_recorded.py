"""Replay the recorded five-split experiment from released models and caches."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RECORDED = ROOT / "recorded/m6"
OUTPUT = ROOT / "rebuild/m6_recorded"
ENGINE = ROOT / "engines/m6"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def records():
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RECORDED / "cells").glob("*.json"))]
    if len(rows) != 210 or len({r["cell_id"] for r in rows}) != 210:
        raise ValueError("The recorded archive must contain all 210 distinct model cells.")
    return rows


def verify():
    manifest = json.loads((RECORDED / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["entries"]:
        path = RECORDED / entry["path"]
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Recorded archive checksum mismatch: {entry['path']}")
    rows = records()
    for row in rows:
        for field in ("checkpoint", "cache"):
            if digest(RECORDED / row[field]) != row[field + "_sha256"]:
                raise ValueError(f"Recorded {field} differs for {row['cell_id']}")
    write(OUTPUT / "archive_verification.json", {
        "status": "PASS", "files": len(manifest["entries"]),
        "checkpoints": len(rows), "score_caches": len(rows),
        "manifest_sha256": digest(RECORDED / "manifest.json"),
    })
    print(f"Verified {len(manifest['entries'])} archive files and 210 model/cache pairs.", flush=True)
    return rows


def stage(rows):
    shutil.copytree(ENGINE, OUTPUT, dirs_exist_ok=True)
    (OUTPUT / "analysis").mkdir(exist_ok=True)
    (OUTPUT / "outputs").mkdir(exist_ok=True)
    shutil.copy2(ENGINE / "expected_grid.json", OUTPUT / "outputs/expected_grid.json")
    for row in rows:
        local = dict(row)
        for field in ("checkpoint", "cache"):
            local[field] = Path(os.path.relpath(RECORDED / row[field], OUTPUT)).as_posix()
        write(OUTPUT / "cells" / (row["cell_id"] + ".json"), local)


def compare_tables(directory, reference):
    import pandas as pd
    checks = []
    for file in sorted(directory.glob("*.csv")):
        expected = reference / file.name
        if not expected.exists():
            continue
        left, right = pd.read_csv(file), pd.read_csv(expected)
        if list(left.columns) != list(right.columns):
            raise ValueError(f"Column mismatch: {file}")
        sort = list(left.columns)
        left = left.sort_values(sort, na_position="first").reset_index(drop=True)
        right = right.sort_values(sort, na_position="first").reset_index(drop=True)
        pd.testing.assert_frame_equal(left, right, check_exact=False, atol=1e-12, rtol=1e-12)
        checks.append({"file": file.name, "rows": len(left), "numerical_match": True,
                       "bytes_equal": digest(file) == digest(expected)})
    return checks


def summaries(rows, use_recorded_tables):
    stage(rows)
    if use_recorded_tables:
        for row in rows:
            rel = Path("analysis") / f"split_{row['official_split']}" / "cells" / Path(row["cache"]).stem / "operating_points.csv"
            dest = OUTPUT / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(RECORDED / rel, dest)
    follower = module("m6_recorded_summary", OUTPUT / "follow_analysis.py")
    follower.summarize()
    for name in ("summarize_for_manuscript.py", "make_stability_figure.py"):
        subprocess.run([sys.executable, "-B", str(OUTPUT / name)], check=True)
    import pandas as pd
    cells = pd.read_csv(OUTPUT / "analysis/stability_cell_points.csv")
    cells = cells.loc[cells.method.isin(["ig", "gradinput", "saliency", "occlusion"])]
    exceedance = cells.groupby("method").agg(
        n_cells=("risk_nonempty", "size"),
        cells_test_risk_above_alpha=("risk_nonempty", lambda v: int((v > 0.1).sum())),
        minimum_test_risk=("risk_nonempty", "min"),
        maximum_test_risk=("risk_nonempty", "max"),
        mean_test_risk=("risk_nonempty", "mean"),
    ).reset_index()
    exceedance.to_csv(OUTPUT / "analysis/stability_test_risk_exceedance.csv", index=False)
    checks = compare_tables(OUTPUT / "analysis", RECORDED / "analysis")
    if len(checks) < 23:
        raise ValueError("Incomplete regenerated summary table set.")
    write(OUTPUT / "table_comparison.json", {
        "status": "PASS", "mode": "recorded_operating_points" if use_recorded_tables else "recomputed_operating_points",
        "cells": len(rows), "table_checks": checks, "new_training": False,
    })
    print(f"Compared {len(checks)} regenerated summary tables.", flush=True)


def analyze_cell(row):
    import numpy as np
    engine = module("m6_recorded_analysis", OUTPUT / "source/run_analysis.py")
    engine.HERE = OUTPUT / "analysis" / f"split_{row['official_split']}"
    path = engine.HERE / "cells" / Path(row["cache"]).stem
    completion = path / "complete.json"
    if completion.exists():
        previous = json.loads(completion.read_text(encoding="utf-8"))
        if (previous["input_sha256"] != row["cache_sha256"]
                or previous["code_sha256"] != digest(OUTPUT / "source/run_analysis.py")):
            raise ValueError(f"Stale analysis exists for {row['cell_id']}; use a clean replay output directory.")
    engine.run_cell(RECORDED / row["cache"])
    reference = RECORDED / path.relative_to(OUTPUT)
    tables = compare_tables(path, reference)
    with np.load(path / "test_sets.npz") as actual, np.load(reference / "test_sets.npz") as expected:
        if set(actual.files) != set(expected.files):
            raise ValueError(f"Array keys differ for {row['cell_id']}")
        for key in actual.files:
            if not np.array_equal(actual[key], expected[key], equal_nan=True):
                raise ValueError(f"Set or metric array differs: {row['cell_id']} {key}")
        arrays = len(actual.files)
    return {"cell": row["cell_id"], "tables": tables, "arrays_exact": arrays}


def analyze(rows, selected):
    from concurrent.futures import ProcessPoolExecutor
    stage(rows)
    checks = []
    with ProcessPoolExecutor(max_workers=min(4, len(selected))) as pool:
        for result in pool.map(analyze_cell, selected):
            checks.append(result)
            write(OUTPUT / "analysis_comparison.json", {
                "status": "PASS", "cells": len(checks), "expected_cells": len(selected), "checks": checks,
            })
    if len(selected) == 210:
        summaries(rows, False)




def rescore(selected):
    import numpy as np
    import torch
    stage(records())
    trainer = module("m6_recorded_predictors", OUTPUT / "run_training_grid.py")
    subprocess.run([sys.executable, "-B", str(ROOT / "fetch_inputs.py"), "--scope", "bxaic", "--verify-only"], check=True)
    (OUTPUT / "outputs").mkdir(exist_ok=True)
    frame, graphs = trainer.prepare()
    subprocess.run([sys.executable, "-B", str(OUTPUT / "verify_complete_grid.py")], check=True)
    checks = []
    for row in selected:
        parts = trainer.partitions(frame, graphs, row["official_split"], row["task"])
        model = trainer.S.GraphClassifier(row["model"], 11).to(trainer.DEVICE)
        checkpoint = torch.load(RECORDED / row["checkpoint"], map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        arrays = {}
        for part in ("calibration", "test"):
            batch = parts[part]
            scores, logits, _ = trainer.S.score(model, batch)
            arrays.update({f"{part}_{k}": v for k, v in scores.items()})
            arrays.update({
                f"{part}_source_ids": np.array([int(g.source_index) for g in batch]),
                f"{part}_labels": np.array([int(g.y) for g in batch]),
                f"{part}_offsets": np.r_[0, np.cumsum([len(g.x) for g in batch])],
                f"{part}_rationale": torch.cat([g.rationale_mask for g in batch]).numpy(),
                f"{part}_logits": logits,
            })
        with np.load(RECORDED / row["cache"]) as expected:
            if set(arrays) != set(expected.files):
                raise ValueError(f"Score keys differ: {row['cell_id']}")
            exact = {key: bool(np.array_equal(value, expected[key])) for key, value in arrays.items()}
        file = OUTPUT / "rescored" / row["cache"]
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(file, **arrays)
        checks.append({"cell": row["cell_id"], "arrays_exact": exact,
                       "cache_bytes_equal": digest(file) == row["cache_sha256"]})
        write(OUTPUT / "rescore_comparison.json", {
            "status": "PASS" if all(all(c["arrays_exact"].values()) for c in checks) else "DIFFERENT",
            "cells": len(checks), "checks": checks, "torch": torch.__version__,
            "cuda_device": torch.cuda.get_device_name(), "new_training": False,
        })
        if not all(exact.values()):
            raise ValueError(f"Scores differ from the recorded environment for {row['cell_id']}")
        print(f"Rescored {row['cell_id']}: {len(exact)} arrays exact.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify", "tables", "analyze", "rescore"))
    parser.add_argument("--cells", nargs="+", help="Recorded cell identifiers; omission selects all 210.")
    args = parser.parse_args()
    if args.cells and args.stage in {"verify", "tables"}:
        parser.error("--cells applies to analyze or rescore.")
    rows = verify()
    requested = set(args.cells or [r["cell_id"] for r in rows])
    selected = [r for r in rows if r["cell_id"] in requested]
    if len(selected) != len(requested):
        parser.error("Unknown cell identifier.")
    if args.stage == "tables":
        summaries(rows, True)
    if args.stage == "analyze":
        analyze(rows, selected)
    if args.stage == "rescore":
        rescore(selected)


if __name__ == "__main__":
    main()

