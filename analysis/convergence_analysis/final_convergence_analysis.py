from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results/resource_reanalysis_v2/convergence_analysis"
FROZEN_COMMIT = "0b972db93d3739d2eb8e7168e6306dcbc27762a2"
FROZEN_TAG = "final-pqsecagg-paper-experiment-freeze"
METHODS = ["fedavg", "fedprox", "scaffold", "fedmedian", "flower_secagg", "pqsecagg"]
METHOD_LABELS = {
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "scaffold": "SCAFFOLD",
    "fedmedian": "FedMedian",
    "flower_secagg": "Flower SecAgg",
    "pqsecagg": "PQSecAgg",
}
SEEDS = [42, 52, 62, 72, 82]
ROUNDS_OF_INTEREST = [5, 10, 50]
T_CRIT_95_DF4 = 2.7764451051977987


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt_mean_sd(m: float, sd: float) -> str:
    return f"{m:.6f} +/- {sd:.6f}"


def stats(values: list[float]) -> dict[str, float]:
    m = mean(values)
    sd = stdev(values) if len(values) > 1 else 0.0
    se = sd / math.sqrt(len(values)) if values else 0.0
    ci = T_CRIT_95_DF4 * se if len(values) > 1 else 0.0
    return {
        "mean": m,
        "sd": sd,
        "se": se,
        "ci95_low": m - ci,
        "ci95_high": m + ci,
    }


def log_path(method: str, seed: int) -> Path:
    return ROOT / f"results/paper_final/main_runs/{method}/{method}_seed_{seed}_log.json"


def load_histories() -> dict[str, dict[int, dict[int, dict[str, float]]]]:
    histories: dict[str, dict[int, dict[int, dict[str, float]]]] = {}
    for method in METHODS:
        histories[method] = {}
        for seed in SEEDS:
            path = log_path(method, seed)
            data = json.loads(path.read_text(encoding="utf-8"))
            rounds: dict[int, dict[str, float]] = {}
            for row in data["centralized_history"]:
                r = int(row["round"])
                if r == 0:
                    continue
                rounds[r] = {
                    "accuracy": float(row["accuracy"]),
                    "balanced_accuracy": float(row["balanced_accuracy"]),
                    "macro_f1": float(row["f1_macro"]),
                    "test_loss": float(row["test_loss"]),
                }
            if sorted(rounds) != list(range(1, 51)):
                raise RuntimeError(f"{method} seed {seed} does not have rounds 1..50")
            histories[method][seed] = rounds
    return histories


def endpoint_check(histories: dict[str, dict[int, dict[int, dict[str, float]]]]) -> dict[str, Any]:
    endpoint = list(csv.DictReader((ROOT / "results/paper_final/statistics/main_per_seed_results.csv").open(encoding="utf-8")))
    checks: dict[str, Any] = {}
    by_method_seed = {(row["method"], int(row["seed"])): row for row in endpoint}
    for method in METHODS:
        method_checks = []
        for seed in SEEDS:
            row = by_method_seed[(method, seed)]
            final = histories[method][seed][50]
            deltas = {
                "seed": seed,
                "accuracy_abs_delta": abs(final["accuracy"] - float(row["accuracy"])),
                "balanced_accuracy_abs_delta": abs(final["balanced_accuracy"] - float(row["balanced_accuracy"])),
                "macro_f1_abs_delta": abs(final["macro_f1"] - float(row["macro_f1"])),
                "test_loss_abs_delta": abs(final["test_loss"] - float(row["loss"])),
            }
            if any(v > 1e-12 for k, v in deltas.items() if k.endswith("_delta")):
                raise RuntimeError(f"Endpoint mismatch: {method} seed {seed}: {deltas}")
            method_checks.append(deltas)
        checks[method] = method_checks
    return checks


def mean_series(histories: dict[str, dict[int, dict[int, dict[str, float]]]], method: str, metric: str) -> dict[int, float]:
    return {
        r: mean(histories[method][seed][r][metric] for seed in SEEDS)
        for r in range(1, 51)
    }


def stabilization_round(series: dict[int, float]) -> tuple[int, float, float]:
    final = series[50]
    threshold = 0.99 * final
    for r in range(1, 51):
        if all(series[k] >= threshold for k in range(r, 51)):
            return r, final, threshold
    raise RuntimeError("No stabilization round found")


def build_outputs(timestamp: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    histories = load_histories()
    checks = endpoint_check(histories)

    convergence_rows: list[dict[str, Any]] = []
    compact_rows: list[dict[str, Any]] = []
    full_rows: list[dict[str, Any]] = []

    for method in METHODS:
        acc_series = mean_series(histories, method, "accuracy")
        f1_series = mean_series(histories, method, "macro_f1")
        acc_round, acc50, acc_threshold = stabilization_round(acc_series)
        f1_round, f150, f1_threshold = stabilization_round(f1_series)
        convergence_rows.append(
            {
                "method": method,
                "method_label": METHOD_LABELS[method],
                "accuracy_round50_mean": round(acc50, 12),
                "accuracy_99pct_threshold": round(acc_threshold, 12),
                "accuracy_convergence_round": acc_round,
                "macro_f1_round50_mean": round(f150, 12),
                "macro_f1_99pct_threshold": round(f1_threshold, 12),
                "macro_f1_stabilization_round": f1_round,
            }
        )

        compact: dict[str, Any] = {
            "method": method,
            "method_label": METHOD_LABELS[method],
            "accuracy_convergence_round": acc_round,
        }
        for r in ROUNDS_OF_INTEREST:
            for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
                vals = [histories[method][seed][r][metric] for seed in SEEDS]
                s = stats(vals)
                full_rows.append(
                    {
                        "method": method,
                        "method_label": METHOD_LABELS[method],
                        "round": r,
                        "metric": metric,
                        "mean": round(s["mean"], 12),
                        "sd": round(s["sd"], 12),
                        "se": round(s["se"], 12),
                        "ci95_low": round(s["ci95_low"], 12),
                        "ci95_high": round(s["ci95_high"], 12),
                        "n": len(SEEDS),
                    }
                )
                if metric in {"accuracy", "macro_f1"}:
                    compact[f"{metric}_r{r}_mean_sd"] = fmt_mean_sd(s["mean"], s["sd"])
        compact_rows.append(compact)

    write_csv(
        OUT_DIR / "convergence_rounds.csv",
        convergence_rows,
        [
            "method",
            "method_label",
            "accuracy_round50_mean",
            "accuracy_99pct_threshold",
            "accuracy_convergence_round",
            "macro_f1_round50_mean",
            "macro_f1_99pct_threshold",
            "macro_f1_stabilization_round",
        ],
    )
    write_csv(
        OUT_DIR / "round_5_10_50_full_statistics.csv",
        full_rows,
        ["method", "method_label", "round", "metric", "mean", "sd", "se", "ci95_low", "ci95_high", "n"],
    )
    compact_fields = [
        "method",
        "method_label",
        "accuracy_r5_mean_sd",
        "accuracy_r10_mean_sd",
        "accuracy_r50_mean_sd",
        "macro_f1_r5_mean_sd",
        "macro_f1_r10_mean_sd",
        "macro_f1_r50_mean_sd",
        "accuracy_convergence_round",
    ]
    write_csv(OUT_DIR / "round_5_10_50_summary.csv", compact_rows, compact_fields)

    interpretations = {
        "all_methods_stabilize_substantially_before_round_50": all(int(r["accuracy_convergence_round"]) <= 10 for r in convergence_rows),
        "pqsecagg_converges_later_than_fedavg": next(r for r in convergence_rows if r["method"] == "pqsecagg")["accuracy_convergence_round"]
        > next(r for r in convergence_rows if r["method"] == "fedavg")["accuracy_convergence_round"],
        "pqsecagg_converges_later_than_flower_secagg": next(r for r in convergence_rows if r["method"] == "pqsecagg")["accuracy_convergence_round"]
        > next(r for r in convergence_rows if r["method"] == "flower_secagg")["accuracy_convergence_round"],
        "fixed_horizon_interpretation": "50 rounds should be described as a fixed common evaluation horizon, not as required for convergence.",
    }

    input_paths = [
        f"results/paper_final/main_runs/{method}/{method}_seed_{seed}_log.json"
        for method in METHODS
        for seed in SEEDS
    ] + ["results/paper_final/statistics/main_per_seed_results.csv"]
    methodology = {
        "generation_timestamp_utc": timestamp,
        "frozen_commit": FROZEN_COMMIT,
        "frozen_tag": FROZEN_TAG,
        "input_hashes": {path: sha256_file(ROOT / path) for path in input_paths},
        "methods": METHOD_LABELS,
        "seeds": SEEDS,
        "rounds": "1..50",
        "authoritative_per_round_source": "centralized_history in frozen main-run logs",
        "authoritative_metrics": {
            "test_accuracy": "centralized_history[].accuracy",
            "balanced_accuracy": "centralized_history[].balanced_accuracy",
            "macro_f1": "centralized_history[].f1_macro",
            "test_loss": "centralized_history[].test_loss",
        },
        "convergence_definition": "Earliest round r such that five-seed mean metric(k) >= 0.99 * five-seed mean metric(50) for every k in r..50.",
        "statistics_formula": "mean +/- t_(0.975, df=4) * sample_sd / sqrt(5); sample SD uses n-1 denominator.",
        "endpoint_cross_checks": checks,
        "interpretation_checks": interpretations,
        "script": "analysis/convergence_analysis/final_convergence_analysis.py",
        "script_sha256": sha256_file(Path(__file__).resolve()),
    }
    (OUT_DIR / "convergence_methodology.json").write_text(json.dumps(methodology, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    output_paths = [
        OUT_DIR / "convergence_rounds.csv",
        OUT_DIR / "round_5_10_50_summary.csv",
        OUT_DIR / "round_5_10_50_full_statistics.csv",
        OUT_DIR / "convergence_methodology.json",
    ]
    hashes = {
        "generation_timestamp_utc": timestamp,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "output_hashes": {str(path.relative_to(ROOT)): sha256_file(path) for path in output_paths},
    }
    (OUT_DIR / "convergence_output_hashes.json").write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timestamp", default=None)
    args = parser.parse_args()
    timestamp = args.timestamp or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    build_outputs(timestamp)


if __name__ == "__main__":
    main()
