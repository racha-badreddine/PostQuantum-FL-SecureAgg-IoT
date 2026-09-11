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
OUT_DIR = ROOT / "results/resource_reanalysis_v2/flower_secagg_resource_fix"
FROZEN_COMMIT = "0b972db93d3739d2eb8e7168e6306dcbc27762a2"
FROZEN_TAG = "final-pqsecagg-paper-experiment-freeze"
SEEDS = [42, 52, 62, 72, 82]
T_CRIT_95_DF4 = 2.7764451051977987
TRAINING_REFERENCE_S = 13.588777625
MODEL_PARAMETERS = 138_742
FLOAT32_VECTOR_BYTES = 554_968
FLOAT64_VECTOR_BYTES = 1_109_936
FLOWER_Q_RATIO_SCALARS = 16
MASKED_INT64_UPLINK_BYTES = (MODEL_PARAMETERS + FLOWER_Q_RATIO_SCALARS) * 8


PROFILES: dict[str, dict[str, float]] = {
    "ultra_low": {"relative_compute_speed": 0.04, "uplink_kbps": 9.6, "downlink_kbps": 9.6, "power_mw": 80.0},
    "low": {"relative_compute_speed": 0.12, "uplink_kbps": 1000.0, "downlink_kbps": 1000.0, "power_mw": 900.0},
    "medium": {"relative_compute_speed": 0.35, "uplink_kbps": 10000.0, "downlink_kbps": 10000.0, "power_mw": 3500.0},
}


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


def transfer_time_s(num_bytes: int | float, kbps: float) -> float:
    return 8.0 * float(num_bytes) / (1000.0 * float(kbps))


def compute_time_s(host_compute_s: float, profile: dict[str, float]) -> float:
    return float(host_compute_s) / max(float(profile["relative_compute_speed"]), 1e-12)


def energy_j(power_mw: float, time_s: float) -> float:
    return float(power_mw) * float(time_s) / 1000.0


def load_profile_mapping() -> list[str]:
    path = ROOT / "results/paper_final/main_runs/flower_secagg/flower_secagg_seed_42_log_profile_mapping.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return [str(v) for v in data["resolved_profile_assignment"]]


def phase_specs(round_id: int) -> list[dict[str, Any]]:
    downlink_model = FLOAT32_VECTOR_BYTES if round_id == 1 else FLOAT64_VECTOR_BYTES
    return [
        {
            "phase": "setup_control",
            "uplink_bytes_per_client": 0,
            "downlink_bytes_per_client": 48,
            "host_compute_reference_s": 0.0,
            "description": "Six 8-byte SecAgg configuration values downlink per client.",
        },
        {
            "phase": "share_keys",
            "uplink_bytes_per_client": 6084,
            "downlink_bytes_per_client": 4300,
            "host_compute_reference_s": 0.0,
            "description": "Encrypted key-share upload plus public-key directory downlink.",
        },
        {
            "phase": "collect_masked_vectors",
            "uplink_bytes_per_client": MASKED_INT64_UPLINK_BYTES,
            "downlink_bytes_per_client": downlink_model + 6084,
            "host_compute_reference_s": TRAINING_REFERENCE_S,
            "description": "Local training plus Flower masked int64 uplink and model/share-relay downlink.",
        },
        {
            "phase": "unmask",
            "uplink_bytes_per_client": 540,
            "downlink_bytes_per_client": 80,
            "host_compute_reference_s": 0.0,
            "description": "Private-mask share reveal uplink plus unmask control downlink.",
        },
    ]


def phase_rows_for_round(round_id: int, mapping: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in phase_specs(round_id):
        client_times: list[float] = []
        phase_energy = 0.0
        phase_compute_sum = 0.0
        phase_upload_sum = 0.0
        phase_download_sum = 0.0
        straggler_profile = ""
        straggler_client = -1
        for client_id, profile_name in enumerate(mapping):
            profile = PROFILES[profile_name]
            comp = compute_time_s(float(spec["host_compute_reference_s"]), profile)
            up = transfer_time_s(int(spec["uplink_bytes_per_client"]), profile["uplink_kbps"])
            down = transfer_time_s(int(spec["downlink_bytes_per_client"]), profile["downlink_kbps"])
            total = comp + up + down
            client_times.append(total)
            phase_compute_sum += comp
            phase_upload_sum += up
            phase_download_sum += down
            phase_energy += energy_j(profile["power_mw"], total)
            if total == max(client_times):
                straggler_client = client_id
                straggler_profile = profile_name
        rows.append(
            {
                "round_type": "round_1" if round_id == 1 else "rounds_2_to_50",
                "phase": spec["phase"],
                "description": spec["description"],
                "uplink_bytes_per_client": int(spec["uplink_bytes_per_client"]),
                "downlink_bytes_per_client": int(spec["downlink_bytes_per_client"]),
                "host_compute_reference_s": float(spec["host_compute_reference_s"]),
                "synchronous_phase_time_s": max(client_times),
                "sum_client_compute_time_s": phase_compute_sum,
                "sum_client_upload_time_s": phase_upload_sum,
                "sum_client_download_time_s": phase_download_sum,
                "sum_client_total_energy_j": phase_energy,
                "dominant_straggler_client": straggler_client,
                "dominant_straggler_profile": straggler_profile,
            }
        )
    return rows


def summarize(values: list[float]) -> dict[str, float]:
    m = mean(values)
    sd = stdev(values) if len(values) > 1 else 0.0
    ci = T_CRIT_95_DF4 * sd / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return {"mean": m, "sd": sd, "ci95_low": m - ci, "ci95_high": m + ci}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timestamp", default=None)
    args = parser.parse_args()
    timestamp = args.timestamp or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mapping = load_profile_mapping()
    round1 = phase_rows_for_round(1, mapping)
    later = phase_rows_for_round(2, mapping)
    round1_time = sum(float(r["synchronous_phase_time_s"]) for r in round1)
    later_time = sum(float(r["synchronous_phase_time_s"]) for r in later)
    round1_energy = sum(float(r["sum_client_total_energy_j"]) for r in round1)
    later_energy = sum(float(r["sum_client_total_energy_j"]) for r in later)
    corrected_total_time = round1_time + 49.0 * later_time
    corrected_total_energy = round1_energy + 49.0 * later_energy

    frozen_resource = list(csv.DictReader((ROOT / "results/paper_final/resource/resource_summary.csv").open(encoding="utf-8")))
    frozen_energy = list(csv.DictReader((ROOT / "results/paper_final/energy/energy_summary.csv").open(encoding="utf-8")))
    frozen_flower = {int(r["seed"]): r for r in frozen_resource if r["method"] == "flower_secagg"}
    frozen_flower_energy = {int(r["seed"]): r for r in frozen_energy if r["method"] == "flower_secagg"}
    per_seed = []
    for seed in SEEDS:
        frozen = frozen_flower[seed]
        frozen_e = frozen_flower_energy[seed]
        per_seed.append(
            {
                "method": "flower_secagg",
                "seed": seed,
                "frozen_modeled_total_experiment_time_s": frozen["modeled_total_experiment_time_s"],
                "corrected_modeled_total_experiment_time_s": round(corrected_total_time, 6),
                "time_delta_s": round(corrected_total_time - float(frozen["modeled_total_experiment_time_s"]), 6),
                "frozen_modeled_total_energy_j": frozen_e["modeled_total_energy_j"],
                "corrected_modeled_total_energy_j": round(corrected_total_energy, 6),
                "energy_delta_j": round(corrected_total_energy - float(frozen_e["modeled_total_energy_j"]), 6),
                "correction_basis": "post_hoc_flower_payload_reanalysis_no_flower_rerun",
            }
        )

    phase_breakdown = []
    for row in round1 + later:
        count = 1 if row["round_type"] == "round_1" else 49
        out = dict(row)
        out["count_rounds"] = count
        out["total_synchronous_time_s"] = round(float(row["synchronous_phase_time_s"]) * count, 6)
        out["total_energy_j"] = round(float(row["sum_client_total_energy_j"]) * count, 6)
        phase_breakdown.append(out)

    time_summary = summarize([float(r["corrected_modeled_total_experiment_time_s"]) for r in per_seed])
    energy_summary = summarize([float(r["corrected_modeled_total_energy_j"]) for r in per_seed])
    summary_rows = [
        {
            "method": "flower_secagg",
            "n": len(SEEDS),
            "mean_corrected_modeled_total_experiment_time_s": round(time_summary["mean"], 6),
            "sd_corrected_modeled_total_experiment_time_s": round(time_summary["sd"], 6),
            "ci95_time_low_s": round(time_summary["ci95_low"], 6),
            "ci95_time_high_s": round(time_summary["ci95_high"], 6),
            "mean_corrected_modeled_total_energy_j": round(energy_summary["mean"], 6),
            "sd_corrected_modeled_total_energy_j": round(energy_summary["sd"], 6),
            "ci95_energy_low_j": round(energy_summary["ci95_low"], 6),
            "ci95_energy_high_j": round(energy_summary["ci95_high"], 6),
            "frozen_time_was_invalid": True,
            "frozen_energy_was_invalid": True,
        }
    ]

    comparison = []
    for method in ("fedavg", "pqsecagg"):
        rows = [r for r in frozen_resource if r["method"] == method]
        energy_rows = [r for r in frozen_energy if r["method"] == method]
        ts = [float(r["modeled_total_experiment_time_s"]) for r in rows]
        es = [float(r["modeled_total_energy_j"]) for r in energy_rows]
        comparison.append(
            {
                "method": method,
                "source": "frozen_results_paper_final",
                "mean_modeled_total_experiment_time_s": round(mean(ts), 6),
                "sd_modeled_total_experiment_time_s": round(stdev(ts), 6) if len(ts) > 1 else 0.0,
                "mean_modeled_total_energy_j": round(mean(es), 6),
                "sd_modeled_total_energy_j": round(stdev(es), 6) if len(es) > 1 else 0.0,
            }
        )
    comparison.insert(
        1,
        {
            "method": "flower_secagg",
            "source": "corrected_post_hoc_reanalysis",
            "mean_modeled_total_experiment_time_s": round(time_summary["mean"], 6),
            "sd_modeled_total_experiment_time_s": round(time_summary["sd"], 6),
            "mean_modeled_total_energy_j": round(energy_summary["mean"], 6),
            "sd_modeled_total_energy_j": round(energy_summary["sd"], 6),
        },
    )

    write_csv(
        OUT_DIR / "flower_secagg_resource_per_seed.csv",
        per_seed,
        [
            "method",
            "seed",
            "frozen_modeled_total_experiment_time_s",
            "corrected_modeled_total_experiment_time_s",
            "time_delta_s",
            "frozen_modeled_total_energy_j",
            "corrected_modeled_total_energy_j",
            "energy_delta_j",
            "correction_basis",
        ],
    )
    write_csv(OUT_DIR / "flower_secagg_resource_summary.csv", summary_rows, list(summary_rows[0].keys()))
    write_csv(OUT_DIR / "flower_secagg_resource_phase_breakdown.csv", phase_breakdown, list(phase_breakdown[0].keys()))
    write_csv(OUT_DIR / "resource_comparison_corrected.csv", comparison, list(comparison[0].keys()))

    input_paths = [
        "results/paper_final/resource/resource_summary.csv",
        "results/paper_final/energy/energy_summary.csv",
        "results/paper_final/communication/communication_comparison.csv",
        "results/paper_final/main_runs/flower_secagg/flower_secagg_seed_42_log_profile_mapping.json",
        "results/resource_reanalysis_v2/communication_accounting_audit/communication_component_audit.csv",
        "results/resource_reanalysis_v2/communication_accounting_audit/communication_accounting_explanation.json",
        "src/resource_model.py",
        "src/flower_runtime.py",
        "src/server_app.py",
        "src/shared.py",
        "src/flower_secagg_baseline.py",
        "src/device_profiles.py",
    ]
    methodology = {
        "generation_timestamp_utc": timestamp,
        "frozen_commit": FROZEN_COMMIT,
        "frozen_tag": FROZEN_TAG,
        "input_hashes": {path: sha256_file(ROOT / path) for path in input_paths},
        "formulas": {
            "compute_time_s": "host_compute_time_s / relative_compute_speed",
            "transfer_time_s": "8 * bytes / (1000 * kbps)",
            "client_phase_time_s": "compute + upload + download",
            "synchronous_phase_time_s": "max_i(client_phase_time_i)",
            "experiment_time_s": "round_1_time + 49 * rounds_2_to_50_time",
            "energy_j": "profile_power_mw * client_phase_time_s / 1000 summed over clients and phases",
        },
        "profile_mapping": mapping,
        "profiles": PROFILES,
        "training_reference_s": TRAINING_REFERENCE_S,
        "flower_payload_model": {
            "round_1_downlink_bytes_per_client": FLOAT32_VECTOR_BYTES,
            "rounds_2_to_50_downlink_bytes_per_client": FLOAT64_VECTOR_BYTES,
            "masked_int64_uplink_bytes_per_client": MASKED_INT64_UPLINK_BYTES,
            "protocol_phase_bytes_per_client": {
                "setup_control_downlink": 48,
                "share_keys_uplink": 6084,
                "share_keys_downlink": 4300,
                "collect_masked_vectors_encrypted_share_relay_downlink": 6084,
                "unmask_uplink": 540,
                "unmask_downlink": 80,
            },
        },
        "compute_timing_limitations": {
            "local_training": "uses frozen isolated_host_local_training_compute_s",
            "flower_secure_aggregation_mod_compute": "not available in frozen per-client/per-phase logs; no fabricated compute time was added",
        },
        "sanity_checks": {
            "fedavg_frozen_time_reconstruction_s": round(50.0 * (TRAINING_REFERENCE_S / 0.04 + transfer_time_s(554_968 + 554_968, 9.6)), 6),
            "flower_corrected_time_s": round(corrected_total_time, 6),
            "flower_corrected_energy_j": round(corrected_total_energy, 6),
        },
    }
    (OUT_DIR / "flower_secagg_resource_methodology.json").write_text(
        json.dumps(methodology, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    output_paths = [
        OUT_DIR / "flower_secagg_resource_per_seed.csv",
        OUT_DIR / "flower_secagg_resource_summary.csv",
        OUT_DIR / "flower_secagg_resource_phase_breakdown.csv",
        OUT_DIR / "flower_secagg_resource_methodology.json",
        OUT_DIR / "resource_comparison_corrected.csv",
    ]
    hashes = {
        "generation_timestamp_utc": timestamp,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "output_hashes": {str(path.relative_to(ROOT)): sha256_file(path) for path in output_paths},
    }
    hashes_path = OUT_DIR / "flower_secagg_resource_output_hashes.json"
    hashes_path.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
