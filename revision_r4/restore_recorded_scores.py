"""Restore source labels and reference masks onto the recorded numerical scores."""
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
RECORDED = ROOT / "recorded"
OUTPUT = RECORDED / "restored"


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def partition_arrays(parts):
    arrays = {}
    for split in ("calibration", "test"):
        graphs = parts[split]
        arrays[split] = {
            "source_ids": np.array([int(graph.source_index) for graph in graphs]),
            "offsets": np.r_[0, np.cumsum([len(graph.x) for graph in graphs])],
            "labels": np.array([int(graph.y) for graph in graphs]),
            "rationale": np.concatenate([graph.rationale_mask.numpy() for graph in graphs]),
        }
    return arrays


def main():
    subprocess.run(
        [sys.executable, "-B", str(ROOT / "fetch_inputs.py"), "--scope", "primary", "--verify-only"],
        check=True,
    )
    manifest = json.loads((RECORDED / "primary_manifest.json").read_text(encoding="utf-8"))
    if manifest["primary_cells"] != 66 or manifest["target_cells"] != 6:
        raise ValueError("Unexpected recorded primary/target panel")
    spec = importlib.util.spec_from_file_location("primary_loader", ROOT / "code/score_fixed_positive.py")
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    bxaic_graphs = loader.bxaic_data()
    labels = {("bxaic", task): partition_arrays(parts) for task, parts in bxaic_graphs.items()}
    del bxaic_graphs
    rows = []
    for record in manifest["score_caches"]:
        source = ROOT / record["path"]
        if file_sha(source) != record["stored_cache_sha256"]:
            raise ValueError(f"Recorded score cache checksum mismatch: {source.name}")
        metadata = source.with_suffix(".json")
        if file_sha(metadata) != record["original_metadata_sha256"]:
            raise ValueError(f"Recorded metadata checksum mismatch: {source.name}")
        family, task, _, _ = source.stem.split("__")
        key = (family, task)
        if key not in labels:
            if family != "google":
                raise ValueError(f"Unexpected model family: {family}")
            labels[key] = partition_arrays(loader.google_data(task))
        with np.load(source, allow_pickle=False) as saved:
            restored = {}
            for name, expected in record["arrays"].items():
                split, field = name.split("_", 1)
                if name in record["omitted_arrays"]:
                    value = labels[key][split][field].astype(np.dtype(expected["dtype"]), copy=False)
                else:
                    value = saved[name]
                if value.dtype.str != expected["dtype"] or list(value.shape) != expected["shape"]:
                    raise ValueError(f"Recorded array type/shape differs: {source.name} / {name}")
                if array_sha(value) != expected["sha256"]:
                    raise ValueError(f"Recorded array values differ: {source.name} / {name}")
                restored[name] = value
            for split in ("calibration", "test"):
                for field in ("source_ids", "offsets"):
                    if not np.array_equal(restored[f"{split}_{field}"], labels[key][split][field]):
                        raise ValueError(f"Source graph/atom order differs: {source.name} / {split}")
        destination = OUTPUT / source.relative_to(RECORDED)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **restored)
        temporary.replace(destination)
        original_bytes = file_sha(destination) == record["original_cache_sha256"]
        meta = json.loads(metadata.read_text(encoding="utf-8"))
        if not original_bytes:
            meta["original_cache_sha256"] = record["original_cache_sha256"]
            meta["cache_sha256"] = file_sha(destination)
            meta["restoration"] = "All arrays are exact; ZIP compression bytes differ."
        destination.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        rows.append({
            "cache": source.relative_to(RECORDED).as_posix(),
            "arrays_verified": len(restored),
            "array_values_exact": True,
            "original_npz_bytes_exact": original_bytes,
        })
        print(f"Restored {source.relative_to(RECORDED)}", flush=True)
    for name in ("execution.json", "target_and_batch_controls.csv"):
        target = OUTPUT / "target_sensitivity" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(RECORDED / "target_sensitivity" / name, target)
    summary = {
        "status": "PASS",
        "scope": "Restore labels and reference masks from the pinned input graphs and verify all recorded arrays.",
        "caches": len(rows),
        "arrays": sum(row["arrays_verified"] for row in rows),
        "all_array_values_exact": True,
        "original_npz_bytes_exact": sum(row["original_npz_bytes_exact"] for row in rows),
        "rows": rows,
    }
    (OUTPUT / "restoration_verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"PASS: {len(rows)} caches and {summary['arrays']} arrays restored.")


if __name__ == "__main__":
    main()

