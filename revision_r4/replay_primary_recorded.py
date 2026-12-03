"""Reconstruct the primary analysis from released scores or frozen weights."""
import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def call(*args):
    subprocess.run([sys.executable, "-B", *map(str, args)], check=True)


def stage_recorded():
    call(ROOT / "restore_recorded_scores.py")
    for folder in ("scores", "target_sensitivity"):
        source = ROOT / "recorded/restored" / folder
        for item in source.rglob("*"):
            if item.is_file():
                target = ROOT / "rebuild" / folder / item.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and item.suffix == ".npz" and digest(target) != digest(item):
                    raise ValueError(f"Existing score file differs from the released file: {target.name}")
                if not target.exists():
                    shutil.copyfile(item, target)


def compare_tables():
    pairs = [(ROOT / "recorded/analysis", ROOT / "rebuild/analysis"),
             (ROOT / "recorded/target_sensitivity/reference_tables", ROOT / "rebuild/target_sensitivity/analysis")]
    rows = []
    for left, right in pairs:
        for reference in sorted(left.rglob("*.csv")):
            if reference.relative_to(left).parts[0] == "validation":
                continue
            output = right / reference.relative_to(left)
            if not output.exists():
                raise FileNotFoundError(output)
            expected = pd.read_csv(reference)
            actual = pd.read_csv(output)
            pd.testing.assert_frame_equal(expected, actual, check_exact=True)
            rows.append({"table": reference.relative_to(ROOT / "recorded").as_posix(),
                         "rows": len(expected), "exact": True})
    cells = list((ROOT / "rebuild/analysis/cells").glob("*/complete.json"))
    if len(cells) != 66:
        raise ValueError("Expected 66 completed primary cells")
    result = {"status": "PASS", "cells": 66, "tables": rows,
              "scope": "All primary and target-isolation scientific CSVs recomputed from the complete score caches; archived synthetic validation fixtures excluded."}
    (ROOT / "rebuild/recorded_primary_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"PASS: 66 primary cells and {len(rows)} exact numerical tables.", flush=True)


def rescore():
    call(ROOT / "fetch_inputs.py", "--scope", "primary", "--verify-only")
    specs = json.loads((ROOT / "provenance/frozen_checkpoints.json").read_text(encoding="utf-8"))
    for item in specs:
        if digest(ROOT / item["relative_path"]) != item["sha256"]:
            raise ValueError("Original checkpoint mismatch")
    entry = ROOT / "code/score_fixed_positive.py"
    spec = importlib.util.spec_from_file_location("primary_scorer", entry)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT / "rebuild_rescore"
    (module.ROOT / "scores").mkdir(parents=True, exist_ok=True)
    cells = [Path(item["relative_path"]).stem for item in specs]
    module.run(cells)
    reference = ROOT / "recorded/restored/scores"
    if not reference.exists():
        call(ROOT / "restore_recorded_scores.py")
    rows = []
    for cell in cells:
        actual = module.ROOT / "scores" / f"{cell}.npz"
        expected = reference / actual.name
        if digest(actual) != digest(expected):
            raise ValueError(f"Recomputed score archive differs: {cell}")
        rows.append({"cell": cell, "sha256": digest(actual), "exact": True})
    result = {"status": "PASS", "cells": len(rows), "records": rows,
              "scope": "Original frozen weights evaluated on the pinned molecular inputs; exact NPZ score bytes."}
    (module.ROOT / "score_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"PASS: {len(rows)} model-score files exactly match the released reference.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["analyze", "compare", "rescore"])
    stage = parser.parse_args().stage
    if stage == "rescore":
        rescore()
        return
    if stage == "analyze":
        stage_recorded()
        call(ROOT / "run_rebuild.py", "analyze")
        call(ROOT / "run_rebuild.py", "tolerance")
        target = ROOT / "rebuild/target_sensitivity/analysis"
        target.mkdir(parents=True, exist_ok=True)
        call(ROOT / "rebuild/analysis/target_sensitivity_driver.py")
        shutil.copyfile(ROOT / "engines/analysis/target_independent_validate.py", target / "independent_validate.py")
        call(target / "independent_validate.py")
        call(ROOT / "run_rebuild.py", "figures")
        call(ROOT / "code/make_graphical_abstract.py")
    compare_tables()


if __name__ == "__main__":
    main()
