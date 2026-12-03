"""Verify the source snapshot and reproduce selected manuscript summaries."""
import csv
import hashlib
import math
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "published_aggregates"


def read_table(name):
    with (TABLES / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    manifest = (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for entry in manifest:
        expected, name = entry.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}")

    tasks = read_table("primary_tasks.csv")
    methods = {"occlusion": 0.639927, "ig": 0.782718, "saliency": 0.785534, "gradinput": 0.867647}
    graphical = {r["method"]: r for r in read_table("graphical_abstract.csv")}
    for method, expected in methods.items():
        panel = [r for r in tasks if r["method"] == method and r["task"] not in {"B", "P", "X"}]
        if len(panel) != 8 or len({r["task"] for r in panel}) != 8:
            raise ValueError(f"Incomplete eight-task panel for {method}")
        budget = mean(float(r["retained_nonempty"]) for r in panel)
        if not math.isclose(budget, expected, abs_tol=0.0000005):
            raise ValueError(f"Unexpected eight-task budget for {method}: {budget}")
        risk = mean(float(r["risk_nonempty"]) for r in panel)
        if any(abs(value - float(graphical[method][col])) > 1e-12
               for value, col in [(budget, "retained_nonempty"), (risk, "risk_nonempty")]):
            raise ValueError(f"Graphical abstract and task rows disagree for {method}")
        print(f"{method:10s}  retained fraction on nonempty references: {budget:.6f}")

    pairs = read_table("split0_ig.csv")
    changed = sum(int(r["q_fresh"]) != int(r["q_frozen"]) for r in pairs)
    changes = [abs(float(r["retained_nonempty_fresh"]) - float(r["retained_nonempty_frozen"])) for r in pairs]
    if (len(pairs), len({(r["task"], r["model"], r["seed"]) for r in pairs}), changed) != (42, 42, 17):
        raise ValueError("Unexpected split-0 IG model pair count or calibration changes")
    if not math.isclose(max(changes), 0.1697308, abs_tol=0.0000001):
        raise ValueError("Unexpected largest split-0 IG budget change")
    print(f"Split-0 IG: {changed}/{len(pairs)} changed q; maximum absolute budget change {max(changes):.6f}")

    score, = (r for r in read_table("pharmacoscore.csv") if r["population"] == "test_official_eligible_rows")
    value = float(score["pharmacoscore_mean"])
    if int(score["n_defined"]) != 24429 or not math.isclose(value, 0.460340, abs_tol=0.0000005):
        raise ValueError("Unexpected official-row PharmacoScore summary")
    print(f"PharmacoScore: {value:.6f} on {score['n_defined']} eligible test rows; "
          f"difference from the published 0.467: {value - 0.467:+.6f}")
    print(f"Verified {len(manifest)} revision files.")


if __name__ == "__main__":
    main()

