"""Analytical resource-model helpers.

This module keeps host measurements, modeled IoT behavior, and nominal profile
assumptions separate. None of these helpers physically throttle CPU, memory, or
network resources.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from src.device_profiles import DeviceProfile


RESOURCE_MODEL_MODE = "analytical"


@dataclass(frozen=True)
class MemorySnapshot:
    rss_mb: float | None
    source: str


def modeled_compute_time_s(host_compute_time_s: float, relative_compute_speed: float) -> float:
    return float(host_compute_time_s) / max(float(relative_compute_speed), 1e-12)


def modeled_transfer_time_s(num_bytes: int, kbps: float) -> float:
    return (8.0 * float(num_bytes)) / (1000.0 * float(kbps))


def modeled_energy_j(power_mw: float, time_s: float) -> float:
    return (float(power_mw) * float(time_s)) / 1000.0


def legacy_mj_to_j(millijoules: float) -> float:
    return float(millijoules) / 1000.0


def legacy_mj_conversions(millijoules: float) -> dict[str, float]:
    joules = legacy_mj_to_j(millijoules)
    return {
        "millijoules": float(millijoules),
        "joules": joules,
        "kilojoules": joules / 1000.0,
        "megajoules": joules / 1_000_000.0,
    }


def synchronous_phase_time_s(client_phase_times: Iterable[float]) -> float:
    values = [float(v) for v in client_phase_times]
    return max(values) if values else 0.0


def client_modeled_metrics(
    *,
    profile: DeviceProfile,
    host_compute_time_s: float,
    uplink_bytes: int,
    downlink_bytes: int,
) -> dict[str, float | bool]:
    compute_s = modeled_compute_time_s(host_compute_time_s, profile.relative_compute_speed)
    upload_s = modeled_transfer_time_s(uplink_bytes, profile.uplink_kbps)
    download_s = modeled_transfer_time_s(downlink_bytes, profile.effective_downlink_kbps)
    total_s = compute_s + upload_s + download_s
    compute_energy_j = modeled_energy_j(profile.power_mw, compute_s)
    tx_energy_j = modeled_energy_j(profile.power_mw, upload_s)
    rx_energy_j = modeled_energy_j(profile.power_mw, download_s)
    return {
        "modeled_compute_time_s": compute_s,
        "modeled_upload_time_s": upload_s,
        "modeled_download_time_s": download_s,
        "modeled_phase_time_s": total_s,
        "modeled_round_time_s": total_s,
        "modeled_compute_energy_j": compute_energy_j,
        "modeled_tx_energy_j": tx_energy_j,
        "modeled_rx_energy_j": rx_energy_j,
        "modeled_total_energy_j": compute_energy_j + tx_energy_j + rx_energy_j,
        "energy_model": "analytical_assumed_power",
        "legacy_single_power_model": True,
        "downlink_assumed_symmetric": profile.downlink_assumed_symmetric,
    }


def profile_assumptions(profile: DeviceProfile, modeled_batch_cap: int | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "profile_name": profile.name,
        "relative_compute_speed": profile.relative_compute_speed,
        "nominal_ram_mb": profile.nominal_ram_mb,
        "nominal_uplink_kbps": profile.uplink_kbps,
        "nominal_downlink_kbps": profile.effective_downlink_kbps,
        "downlink_assumed_symmetric": profile.downlink_assumed_symmetric,
        "dropout_probability": profile.dropout_prob,
        "legacy_single_power_model": True,
        "energy_model": "analytical_assumed_power",
        "power_mw": profile.power_mw,
    }
    if modeled_batch_cap is not None:
        out["modeled_batch_cap"] = int(modeled_batch_cap)
    return out


def process_memory_snapshot() -> MemorySnapshot:
    try:
        import psutil  # type: ignore

        proc = psutil.Process(os.getpid())
        return MemorySnapshot(rss_mb=float(proc.memory_info().rss) / (1024.0 * 1024.0), source="psutil_rss")
    except Exception:
        return MemorySnapshot(rss_mb=None, source="unavailable")


def parameter_storage_bytes(parameters: list[np.ndarray]) -> int:
    return int(sum(np.asarray(arr).nbytes for arr in parameters))


def memory_feasibility(
    *,
    nominal_ram_mb: float,
    host_rss_mb: float | None,
    model_parameter_bytes: int = 0,
    optimizer_state_bytes: int = 0,
    gradient_bytes: int = 0,
) -> dict[str, Any]:
    estimated_mb = (
        float(model_parameter_bytes + optimizer_state_bytes + gradient_bytes) / (1024.0 * 1024.0)
    )
    basis = "tensor_storage_estimate"
    comparable_mb = estimated_mb
    if host_rss_mb is not None:
        basis = "host_rss_after_mb"
        comparable_mb = float(host_rss_mb)
    return {
        "memory_feasible": comparable_mb <= float(nominal_ram_mb),
        "memory_feasibility_basis": basis,
        "memory_feasibility_compared_mb": round(comparable_mb, 6),
        "model_parameter_bytes": int(model_parameter_bytes),
        "gradient_bytes": int(gradient_bytes),
        "optimizer_state_bytes": int(optimizer_state_bytes),
        "tensor_storage_estimate_mb": round(estimated_mb, 6),
    }


def dropout_expectations(dropout_probs: Iterable[float], threshold: int) -> dict[str, float]:
    probs = [float(p) for p in dropout_probs]
    expected_active = sum(1.0 - p for p in probs)

    # Poisson-binomial distribution over active client count.
    dist = [1.0]
    for p_drop in probs:
        p_active = 1.0 - p_drop
        nxt = [0.0] * (len(dist) + 1)
        for k, prob in enumerate(dist):
            nxt[k] += prob * p_drop
            nxt[k + 1] += prob * p_active
        dist = nxt
    abort_probability = sum(dist[: max(int(threshold), 0)])
    return {
        "expected_active_clients": expected_active,
        "abort_probability": abort_probability,
    }


def dropout_realization_summary(active_counts: list[int], threshold: int, num_clients: int) -> dict[str, Any]:
    if not active_counts:
        return {
            "active_clients_per_round": [],
            "dropout_count_per_round": [],
            "abort_rounds": [],
            "mean_active_clients": None,
            "std_active_clients": None,
            "min_active_clients": None,
            "max_active_clients": None,
            "mean_dropout_count": None,
        }
    dropouts = [int(num_clients - a) for a in active_counts]
    return {
        "active_clients_per_round": [int(v) for v in active_counts],
        "dropout_count_per_round": dropouts,
        "abort_rounds": [idx + 1 for idx, active in enumerate(active_counts) if active < int(threshold)],
        "mean_active_clients": float(np.mean(active_counts)),
        "std_active_clients": float(np.std(active_counts, ddof=0)),
        "min_active_clients": int(min(active_counts)),
        "max_active_clients": int(max(active_counts)),
        "mean_dropout_count": float(np.mean(dropouts)),
    }
