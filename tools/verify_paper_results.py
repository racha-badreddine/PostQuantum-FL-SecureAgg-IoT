"""Recompute the paper's headline numbers from the raw run logs and check them.

Needs only the committed files under results/paper_final/ (no dataset, no native
library). Exits with status 1 if any recomputed value differs from the frozen
summary files.

    python tools/verify_paper_results.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.device_profiles import PROFILES  # noqa: E402

FINAL = ROOT / "results" / "paper_final"
METHODS = ["fedavg", "fedprox", "scaffold", "fedmedian", "flower_secagg", "pqsecagg"]
SEEDS = [42, 52, 62, 72, 82]
DROPOUT_SEEDS = range(1001, 1011)
METRICS = ["accuracy", "balanced_accuracy", "f1_macro"]

failures: list[str] = []


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def check(label: str, got: float, expected: float, tol: float = 1e-9) -> None:
    if not math.isclose(got, expected, rel_tol=tol, abs_tol=tol):
        failures.append(f"{label}: recomputed {got!r}, frozen {expected!r}")


def classification() -> None:
    print("Classification at round 50 (mean +/- SD over 5 seeds)")
    print(f"{'method':<15}{'accuracy':<20}{'balanced_acc':<20}{'macro_f1':<20}")
    for method in METHODS:
        runs = [
            load_json(FINAL / "main_runs" / method / f"{method}_seed_{s}_log.json")["comparison_summary"]
            for s in SEEDS
        ]
        cells = []
        for metric in METRICS:
            values = [r[f"final_{metric}"] for r in runs]
            cells.append(f"{mean(values):.4f} +/- {stdev(values):.4f}")
            column = "macro_f1" if metric == "f1_macro" else metric
            frozen = [
                float(row[column])
                for row in load_csv(FINAL / "statistics" / "main_per_seed_results.csv")
                if row["method"] == method
            ]
            check(f"{method} mean {metric}", mean(values), mean(frozen))
        print(f"{method:<15}" + "".join(f"{c:<20}" for c in cells))


def abort_probability(probs: list[float], threshold: int) -> float:
    """P(fewer than `threshold` survivors), clients dropping independently."""
    dist = [1.0]
    for p_drop in probs:
        nxt = [0.0] * (len(dist) + 1)
        for k, mass in enumerate(dist):
            nxt[k] += mass * p_drop
            nxt[k + 1] += mass * (1.0 - p_drop)
        dist = nxt
    return sum(dist[:threshold])


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def dropout() -> None:
    active: list[int] = []
    for s in DROPOUT_SEEDS:
        path = FINAL / "dropout" / f"pqsecagg_dropout_trainseed_42_dropoutseed_{s}_log_dropout_realization.json"
        active += load_json(path)["observed"]["active_clients_per_round"]

    config = load_json(FINAL / "dropout" / "configs" / "pqsecagg_dropout_trainseed_42_dropoutseed_1001.json")
    probs = [PROFILES[name].dropout_prob for name in config["profile_assignment"]]
    stats = load_json(FINAL / "dropout" / "pqsecagg_dropout_statistics.json")

    aborts = sum(a < 7 for a in active)
    low, high = wilson(aborts, len(active))
    check("dropout rounds", len(active), stats["total_rounds"])
    check("mean active clients", mean(active), stats["mean_active_clients"])
    check("SD active clients", stdev(active), stats["sd_active_clients"])
    check("threshold aborts", aborts, stats["threshold_abort_count"])
    check("Wilson CI low", low, stats["wilson_95_ci_low"])
    check("Wilson CI high", high, stats["wilson_95_ci_high"])
    check("analytical abort probability", abort_probability(probs, 7), stats["analytical_abort_probability"])

    print(f"\nDropout: {len(active)} rounds, mean active {mean(active):.3f} +/- {stdev(active):.3f}, "
          f"{aborts} aborts at t=7, Wilson 95% CI [{low:.4f}, {high:.4f}]")

    print("\nThreshold sensitivity (replayed over the same dropout patterns)")
    for row in load_csv(FINAL / "threshold" / "threshold_sensitivity_table.csv"):
        t = int(row["threshold"])
        count = sum(a < t for a in active)
        analytical = abort_probability(probs, t)
        check(f"t={t} empirical abort count", count, int(row["empirical_abort_count"]))
        check(f"t={t} analytical abort rate", analytical, float(row["analytical_abort_rate"]))
        print(f"  t={t}: analytical {analytical:.4f}, empirical {count}/{len(active)} = {count / len(active):.3f}")


def main() -> int:
    classification()
    dropout()
    if failures:
        print("\nMISMATCHES:\n  " + "\n  ".join(failures))
        return 1
    print("\nAll recomputed values match results/paper_final/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
