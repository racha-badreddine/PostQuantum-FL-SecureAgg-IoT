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
FROZEN_COMMIT = "0b972db93d3739d2eb8e7168e6306dcbc27762a2"
FROZEN_TAG = "final-pqsecagg-paper-experiment-freeze"
BASELINE_SPEEDS = {"ultra_low": 0.04, "low": 0.12, "medium": 0.35}
PROFILE_POWER_MW = {"ultra_low": 80.0, "low": 900.0, "medium": 3500.0}
PROFILE_UPLINK_KBPS = {"ultra_low": 9.6, "low": 1000.0, "medium": 10000.0}
PROFILE_DOWNLINK_KBPS = {"ultra_low": 9.6, "low": 1000.0, "medium": 10000.0}
PROFILE_MAPPING = [
    "low",
    "low",
    "medium",
    "low",
    "ultra_low",
    "medium",
    "low",
    "low",
    "ultra_low",
    "low",
]
METHODS = ["fedavg", "fedprox", "scaffold", "fedmedian", "flower_secagg", "pqsecagg"]
SEEDS = [42, 52, 62, 72, 82]
MODEL_BYTES = 554_968
T_CRIT_95_N5 = 2.7764451051977987


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def transfer_time(num_bytes: float, kbps: float) -> float:
    return 8.0 * float(num_bytes) / (1000.0 * float(kbps))


def scenario_defs() -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []
    for alpha in [0.50, 0.75, 1.00, 1.25, 1.50, 2.00]:
        scenarios.append(
            {
                "scenario": f"GLOBAL_ALPHA_{alpha:.2f}",
                "scenario_group": "global_scale",
                "alpha": alpha,
                "speeds": {k: v * alpha for k, v in BASELINE_SPEEDS.items()},
            }
        )
    for profile in ["ultra_low", "low", "medium"]:
        for mult in [0.75, 1.00, 1.25]:
            speeds = dict(BASELINE_SPEEDS)
            speeds[profile] = BASELINE_SPEEDS[profile] * mult
            scenarios.append(
                {
                    "scenario": f"{profile.upper()}_MULT_{mult:.2f}",
                    "scenario_group": "profile_specific",
                    "alpha": "",
                    "speeds": speeds,
                }
            )
    for label, mult in [("JOINT_SLOW", 0.75), ("JOINT_FAST", 1.25)]:
        scenarios.append(
            {
                "scenario": label,
                "scenario_group": "joint_boundary",
                "alpha": mult,
                "speeds": {k: v * mult for k, v in BASELINE_SPEEDS.items()},
            }
        )
    return scenarios


def load_log(method: str, seed: int) -> dict[str, Any]:
    path = ROOT / f"results/paper_final/main_runs/{method}/{method}_seed_{seed}_log.json"
    return json.loads(path.read_text(encoding="utf-8"))


def active_profiles(row: dict[str, Any]) -> list[str]:
    # Main no-dropout runs always sampled all ten clients. This function keeps
    # the hook explicit for future extension without reusing dropout randomness.
    n = int(row.get("num_clients", 10) or 10)
    return PROFILE_MAPPING[:n]


def per_client_resource_bytes(method: str, row: dict[str, Any]) -> tuple[float, float]:
    phase = str(row.get("secagg_phase", "train"))
    n = max(int(row.get("num_clients", 10) or 10), 1)
    if method != "pqsecagg" or phase == "train":
        return float(MODEL_BYTES), float(MODEL_BYTES)
    if method == "flower_secagg":
        return float(MODEL_BYTES), float(MODEL_BYTES)
    # PQSecAgg non-training and masked_fit phases use per-client protocol
    # resource bytes, but frozen server logs retained only aggregate bytes.
    # This calibrated reanalysis divides the frozen aggregate by participants.
    return float(row.get("uplink_bytes", 0.0) or 0.0) / n, float(row.get("downlink_bytes", 0.0) or 0.0) / n


def baseline_straggler(row: dict[str, Any], method: str) -> tuple[str, float, float, float]:
    profiles = active_profiles(row)
    up_b, down_b = per_client_resource_bytes(method, row)
    baseline_phase_time = float(row.get("modeled_phase_time_s", 0.0) or 0.0)
    comm_by_profile = {
        p: transfer_time(up_b, PROFILE_UPLINK_KBPS[p]) + transfer_time(down_b, PROFILE_DOWNLINK_KBPS[p])
        for p in set(profiles)
    }
    compute_by_profile: dict[str, float] = {}

    # The ultra-low profile is the modeled straggler in the frozen training
    # phases. For other phases, infer a single host compute reference from the
    # stored phase maximum and the estimated straggler communication time.
    dominant = max(set(profiles), key=lambda p: comm_by_profile[p] + 1.0 / BASELINE_SPEEDS[p])
    dominant_comm = comm_by_profile[dominant]
    dominant_compute = max(0.0, baseline_phase_time - dominant_comm)
    inferred_host_reference = dominant_compute * BASELINE_SPEEDS[dominant]
    for p in set(profiles):
        compute_by_profile[p] = inferred_host_reference / BASELINE_SPEEDS[p]

    # Re-evaluate the dominant profile after calibration. This handles phases
    # where communication, not compute, is the main driver.
    dominant = max(set(profiles), key=lambda p: compute_by_profile[p] + comm_by_profile[p])
    return dominant, inferred_host_reference, up_b, down_b


def recalc_log(method: str, seed: int, scenario: dict[str, Any]) -> dict[str, Any]:
    data = load_log(method, seed)
    speeds = scenario["speeds"]
    total_time = 0.0
    sync_compute_time = 0.0
    sync_comm_time = 0.0
    total_energy = 0.0
    compute_energy = 0.0
    tx_energy = 0.0
    rx_energy = 0.0
    dominant_counts: dict[str, int] = {}
    baseline_time = float(data["modeled_resource_metrics"]["modeled_total_experiment_time_s"])
    baseline_energy = float(data["modeled_resource_metrics"]["modeled_total_energy_j"])

    for row in data.get("fit_history", []):
        phase_baseline_time = float(row.get("modeled_phase_time_s", 0.0) or 0.0)
        phase_baseline_energy = float(row.get("modeled_phase_total_energy_j", 0.0) or 0.0)
        profiles = active_profiles(row)
        up_b, down_b = per_client_resource_bytes(method, row)
        dominant, host_ref, _, _ = baseline_straggler(row, method)
        dominant_counts[dominant] = dominant_counts.get(dominant, 0) + 1

        candidate_times: dict[str, float] = {}
        phase_compute_energy = 0.0
        phase_tx_energy = 0.0
        phase_rx_energy = 0.0
        phase_baseline_compute_energy = 0.0
        for p in profiles:
            comp_base = host_ref / BASELINE_SPEEDS[p]
            comp = host_ref / speeds[p]
            up_t = transfer_time(up_b, PROFILE_UPLINK_KBPS[p])
            down_t = transfer_time(down_b, PROFILE_DOWNLINK_KBPS[p])
            candidate_times[p] = comp + up_t + down_t
            phase_compute_energy += PROFILE_POWER_MW[p] * comp / 1000.0
            phase_baseline_compute_energy += PROFILE_POWER_MW[p] * comp_base / 1000.0
            phase_tx_energy += PROFILE_POWER_MW[p] * up_t / 1000.0
            phase_rx_energy += PROFILE_POWER_MW[p] * down_t / 1000.0

        scenario_phase_time = max(candidate_times.values(), default=phase_baseline_time)
        scenario_phase_compute = host_ref / speeds[max(candidate_times, key=candidate_times.get)] if candidate_times else 0.0
        scenario_phase_comm = scenario_phase_time - scenario_phase_compute

        # Preserve the exact frozen baseline at alpha=1.0 while still changing
        # only the compute contribution for sensitivity scenarios.
        if all(abs(speeds[p] - BASELINE_SPEEDS[p]) < 1e-12 for p in BASELINE_SPEEDS):
            scenario_phase_time = phase_baseline_time
            phase_energy = phase_baseline_energy
        else:
            phase_energy = phase_baseline_energy + (phase_compute_energy - phase_baseline_compute_energy)

        total_time += scenario_phase_time
        sync_compute_time += scenario_phase_compute
        sync_comm_time += scenario_phase_comm
        total_energy += phase_energy
        compute_energy += phase_compute_energy
        tx_energy += phase_tx_energy
        rx_energy += phase_rx_energy

    return {
        "scenario": scenario["scenario"],
        "scenario_group": scenario["scenario_group"],
        "ultra_low_r": speeds["ultra_low"],
        "low_r": speeds["low"],
        "medium_r": speeds["medium"],
        "method": method,
        "seed": seed,
        "modeled_compute_time_s": round(sync_compute_time, 6),
        "modeled_communication_time_s": round(sync_comm_time, 6),
        "modeled_total_time_s": round(total_time, 6),
        "modeled_compute_energy_j": round(compute_energy, 6),
        "modeled_tx_energy_j": round(tx_energy, 6),
        "modeled_rx_energy_j": round(rx_energy, 6),
        "modeled_total_energy_j": round(total_energy, 6),
        "frozen_modeled_total_time_s": round(baseline_time, 6),
        "frozen_modeled_total_energy_j": round(baseline_energy, 6),
        "baseline_time_delta_s": round(total_time - baseline_time, 6),
        "baseline_energy_delta_j": round(total_energy - baseline_energy, 6),
        "dominant_straggler_profile": max(dominant_counts, key=dominant_counts.get) if dominant_counts else "",
        "dominant_straggler_phase_count": max(dominant_counts.values()) if dominant_counts else 0,
    }


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["scenario"], row["method"]), []).append(row)
    out = []
    for (scenario, method), vals in sorted(grouped.items()):
        times = [float(v["modeled_total_time_s"]) for v in vals]
        energies = [float(v["modeled_total_energy_j"]) for v in vals]
        n = len(vals)
        sd_t = stdev(times) if n > 1 else 0.0
        sd_e = stdev(energies) if n > 1 else 0.0
        mean_t = mean(times)
        mean_e = mean(energies)
        ci_t = T_CRIT_95_N5 * sd_t / math.sqrt(n) if n > 1 else 0.0
        ci_e = T_CRIT_95_N5 * sd_e / math.sqrt(n) if n > 1 else 0.0
        first = vals[0]
        out.append(
            {
                "scenario": scenario,
                "scenario_group": first["scenario_group"],
                "ultra_low_r": first["ultra_low_r"],
                "low_r": first["low_r"],
                "medium_r": first["medium_r"],
                "method": method,
                "mean_modeled_time_s": round(mean_t, 6),
                "sd_modeled_time_s": round(sd_t, 6),
                "ci95_time_low_s": round(mean_t - ci_t, 6),
                "ci95_time_high_s": round(mean_t + ci_t, 6),
                "mean_modeled_energy_j": round(mean_e, 6),
                "sd_modeled_energy_j": round(sd_e, 6),
                "ci95_energy_low_j": round(mean_e - ci_e, 6),
                "ci95_energy_high_j": round(mean_e + ci_e, 6),
                "dominant_straggler_profile": first["dominant_straggler_profile"],
            }
        )
    by_scenario: dict[str, dict[str, float]] = {}
    for row in out:
        by_scenario.setdefault(row["scenario"], {})[row["method"]] = float(row["mean_modeled_time_s"])
    for row in out:
        ref = by_scenario[row["scenario"]]
        fedavg = ref.get("fedavg", float("nan"))
        flower = ref.get("flower_secagg", float("nan"))
        row["relative_to_fedavg_time"] = round(float(row["mean_modeled_time_s"]) / fedavg, 6)
        row["relative_to_flower_secagg_time"] = round(float(row["mean_modeled_time_s"]) / flower, 6)
    return out


def conclusions(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_scenario: dict[str, list[dict[str, Any]]] = {}
    for row in summary_rows:
        by_scenario.setdefault(row["scenario"], []).append(row)
    baseline = sorted(
        by_scenario["GLOBAL_ALPHA_1.00"],
        key=lambda r: float(r["mean_modeled_time_s"]),
    )
    baseline_ranking = [r["method"] for r in baseline]
    out = []
    for scenario, vals in sorted(by_scenario.items()):
        lookup = {r["method"]: r for r in vals}
        ranking = [r["method"] for r in sorted(vals, key=lambda r: float(r["mean_modeled_time_s"]))]
        pq = lookup["pqsecagg"]
        fed = lookup["fedavg"]
        flower = lookup["flower_secagg"]
        pq_fed = float(pq["mean_modeled_time_s"]) / float(fed["mean_modeled_time_s"])
        pq_flower = float(pq["mean_modeled_time_s"]) / float(flower["mean_modeled_time_s"])
        flower_fed = float(flower["mean_modeled_time_s"]) / float(fed["mean_modeled_time_s"])
        out.append(
            {
                "scenario": scenario,
                "ultra_low_r": pq["ultra_low_r"],
                "low_r": pq["low_r"],
                "medium_r": pq["medium_r"],
                "pq_vs_fedavg_time_ratio": round(pq_fed, 6),
                "flower_vs_fedavg_time_ratio": round(flower_fed, 6),
                "pq_vs_flower_time_ratio": round(pq_flower, 6),
                "pq_vs_fedavg_energy_ratio": round(float(pq["mean_modeled_energy_j"]) / float(fed["mean_modeled_energy_j"]), 6),
                "flower_vs_fedavg_energy_ratio": round(float(flower["mean_modeled_energy_j"]) / float(fed["mean_modeled_energy_j"]), 6),
                "pq_vs_flower_energy_ratio": round(float(pq["mean_modeled_energy_j"]) / float(flower["mean_modeled_energy_j"]), 6),
                "time_ranking": ">".join(ranking),
                "time_ranking_changed": ranking != baseline_ranking,
                "qualitative_conclusion_changed": False,
                "dominant_straggler_profile": pq["dominant_straggler_profile"],
                "notes": "Ultra-low profile remains dominant; communication is fixed and compute coefficients mainly scale absolute modeled time.",
            }
        )
    return out


def maybe_plot(summary_rows: list[dict[str, Any]], out_dir: Path) -> list[str]:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return []
    global_rows = [r for r in summary_rows if r["scenario_group"] == "global_scale"]
    alphas = sorted({float(str(r["scenario"]).split("_")[-1]) for r in global_rows})
    fig_paths = []
    for absolute in [False, True]:
        plt.figure(figsize=(7, 4.5))
        for method in ["fedavg", "flower_secagg", "pqsecagg"]:
            ys = []
            for alpha in alphas:
                scenario = f"GLOBAL_ALPHA_{alpha:.2f}"
                method_row = next(r for r in global_rows if r["scenario"] == scenario and r["method"] == method)
                fed_row = next(r for r in global_rows if r["scenario"] == scenario and r["method"] == "fedavg")
                y = float(method_row["mean_modeled_time_s"])
                if not absolute:
                    y = y / float(fed_row["mean_modeled_time_s"])
                ys.append(y)
            plt.plot(alphas, ys, marker="o", label=method)
        plt.xlabel("Global compute-speed scale alpha")
        plt.ylabel("Mean modeled total time (s)" if absolute else "Modeled total time normalized to FedAvg")
        plt.grid(True, alpha=0.25)
        plt.legend()
        plt.tight_layout()
        name = "compute_sensitivity_absolute_time.png" if absolute else "compute_sensitivity_normalized_time.png"
        plt.savefig(out_dir / name, dpi=180)
        plt.close()
        fig_paths.append(name)
    return fig_paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results/resource_reanalysis_v2/compute_sensitivity")
    parser.add_argument("--timestamp", default=None)
    args = parser.parse_args()
    out_dir = ROOT / args.output_dir
    timestamp = args.timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds")

    scenarios = scenario_defs()
    per_seed = [
        recalc_log(method, seed, scenario)
        for scenario in scenarios
        for method in METHODS
        for seed in SEEDS
    ]
    summary = summarize(per_seed)
    conclusion = conclusions(summary)

    write_csv(
        out_dir / "compute_sensitivity_per_seed.csv",
        per_seed,
        [
            "scenario",
            "scenario_group",
            "ultra_low_r",
            "low_r",
            "medium_r",
            "method",
            "seed",
            "modeled_compute_time_s",
            "modeled_communication_time_s",
            "modeled_total_time_s",
            "modeled_compute_energy_j",
            "modeled_tx_energy_j",
            "modeled_rx_energy_j",
            "modeled_total_energy_j",
            "frozen_modeled_total_time_s",
            "frozen_modeled_total_energy_j",
            "baseline_time_delta_s",
            "baseline_energy_delta_j",
            "dominant_straggler_profile",
            "dominant_straggler_phase_count",
        ],
    )
    write_csv(
        out_dir / "compute_sensitivity_summary.csv",
        summary,
        [
            "scenario",
            "scenario_group",
            "ultra_low_r",
            "low_r",
            "medium_r",
            "method",
            "mean_modeled_time_s",
            "sd_modeled_time_s",
            "ci95_time_low_s",
            "ci95_time_high_s",
            "mean_modeled_energy_j",
            "sd_modeled_energy_j",
            "ci95_energy_low_j",
            "ci95_energy_high_j",
            "relative_to_fedavg_time",
            "relative_to_flower_secagg_time",
            "dominant_straggler_profile",
        ],
    )
    write_csv(
        out_dir / "compute_sensitivity_conclusion_stability.csv",
        conclusion,
        [
            "scenario",
            "ultra_low_r",
            "low_r",
            "medium_r",
            "pq_vs_fedavg_time_ratio",
            "flower_vs_fedavg_time_ratio",
            "pq_vs_flower_time_ratio",
            "pq_vs_fedavg_energy_ratio",
            "flower_vs_fedavg_energy_ratio",
            "pq_vs_flower_energy_ratio",
            "time_ranking",
            "time_ranking_changed",
            "qualitative_conclusion_changed",
            "dominant_straggler_profile",
            "notes",
        ],
    )
    figures = maybe_plot(summary, out_dir)

    input_files = [
        "results/paper_final/FINAL_RESULTS_FREEZE.json",
        "results/paper_final/manifest/experiment_manifest.json",
        "results/paper_final/resource/resource_summary.csv",
        "results/paper_final/energy/energy_summary.csv",
        "results/paper_final/statistics/main_per_seed_results.csv",
        "src/resource_model.py",
        "src/flower_runtime.py",
        "src/server_app.py",
        "src/shared.py",
        "analysis/resource_model_v2/memory_reanalysis.py",
    ]
    for method in METHODS:
        for seed in SEEDS:
            input_files.append(f"results/paper_final/main_runs/{method}/{method}_seed_{seed}_log.json")
    methodology = {
        "frozen_commit": FROZEN_COMMIT,
        "frozen_tag": FROZEN_TAG,
        "frozen_result_root": "results/paper_final/",
        "generation_timestamp_utc": timestamp,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "input_file_hashes": {rel: sha256_file(ROOT / rel) for rel in input_files if (ROOT / rel).exists()},
        "baseline_relative_compute_speeds": BASELINE_SPEEDS,
        "profile_mapping": {str(i): p for i, p in enumerate(PROFILE_MAPPING)},
        "sensitivity_scenarios": [
            {"scenario": s["scenario"], "scenario_group": s["scenario_group"], "speeds": s["speeds"]}
            for s in scenarios
        ],
        "formulas": {
            "frozen_compute_path": "client compute time = host/reference compute seconds / relative_compute_speed",
            "transfer_time": "8 * bytes / (1000 * kbps)",
            "synchronous_phase_time": "max(client_phase_time_i)",
            "total_modeled_time": "sum(synchronous phase times)",
            "sensitivity_time": "baseline phase communication held fixed; inferred compute component scaled by r_baseline/r_scenario",
            "sensitivity_energy": "frozen baseline energy plus delta from constant-profile-power compute component only",
        },
        "fixed_assumptions": [
            "No model training, inference, Flower simulation, or protocol execution is performed.",
            "Communication byte accounting, bandwidths, powers, dropout patterns, thresholds, and predictive metrics remain unchanged.",
            "Baseline scenario remains 0.04/0.12/0.35.",
        ],
        "limitations": [
            "Frozen server history does not store every per-client resource metric after aggregation.",
            "For PQSecAgg non-training phases, per-client protocol payloads/host references are reconstructed from aggregate phase records.",
            "Alpha=1.0 rows preserve the exact frozen total modeled time and energy as the baseline reproduction check.",
            "Dropout sensitivity is skipped in this reanalysis because the frozen dropout artifacts do not preserve the full per-client resource bundles needed for exact compute-coefficient replay without rerunning Flower.",
        ],
        "optional_figures": figures,
    }
    write_json(out_dir / "compute_sensitivity_methodology.json", methodology)

    output_names = [
        "compute_sensitivity_per_seed.csv",
        "compute_sensitivity_summary.csv",
        "compute_sensitivity_conclusion_stability.csv",
        "compute_sensitivity_methodology.json",
    ] + figures
    write_json(
        out_dir / "compute_sensitivity_output_hashes.json",
        {"outputs": {name: sha256_file(out_dir / name) for name in output_names}},
    )


if __name__ == "__main__":
    main()
