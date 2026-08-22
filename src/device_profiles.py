"""Nominal IoT device profiles for analytical resource modeling.

These profiles describe modeled device assumptions. They do not physically
constrain the Python/PyTorch process, Flower/Ray transport, CPU scheduling, or
operating-system memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np


@dataclass(frozen=True)
class DeviceProfile:
    name: str
    relative_compute_speed: float
    nominal_ram_mb: float
    uplink_kbps: float
    power_mw: float
    dropout_prob: float
    downlink_kbps: float | None = None

    # Deprecated compatibility constant for historical analytical outputs.
    _BASE_EPOCH_S: ClassVar[float] = 0.5

    @property
    def compute_factor(self) -> float:
        """Deprecated alias for ``relative_compute_speed``."""
        return self.relative_compute_speed

    @property
    def memory_mb(self) -> float:
        """Deprecated alias for ``nominal_ram_mb``."""
        return self.nominal_ram_mb

    @property
    def bandwidth_kbps(self) -> float:
        """Deprecated alias for ``uplink_kbps``."""
        return self.uplink_kbps

    @property
    def effective_downlink_kbps(self) -> float:
        return self.uplink_kbps if self.downlink_kbps is None else self.downlink_kbps

    @property
    def downlink_assumed_symmetric(self) -> bool:
        return self.downlink_kbps is None

    def legacy_simulated_compute_time(self, num_epochs: int, num_samples: int) -> float:
        """Deprecated historical formula retained for compatibility only."""
        sample_scale = max(1.0, np.log1p(num_samples) / np.log1p(1_000))
        return self._BASE_EPOCH_S * num_epochs * sample_scale / self.relative_compute_speed

    def modeled_compute_time(self, host_compute_time_s: float) -> float:
        """Analytical device compute seconds from measured host compute seconds."""
        return float(host_compute_time_s) / max(float(self.relative_compute_speed), 1e-12)

    def modeled_upload_time(self, uplink_bytes: int) -> float:
        """Analytical upload seconds. This does not throttle Flower/Ray."""
        return (8.0 * float(uplink_bytes)) / (1000.0 * float(self.uplink_kbps))

    def modeled_download_time(self, downlink_bytes: int) -> float:
        """Analytical download seconds. This does not throttle Flower/Ray."""
        return (8.0 * float(downlink_bytes)) / (1000.0 * float(self.effective_downlink_kbps))

    def modeled_batch_cap(self, input_dim: int, configured_batch_size: int) -> int:
        """Return the legacy nominal-RAM batch cap.

        This preserves historical training behavior but does not mean the
        Python/PyTorch process is physically limited to ``nominal_ram_mb``.
        """
        bytes_per_sample = max(input_dim * 4 * 6, 1)
        max_samples = int((self.nominal_ram_mb * 1024 * 1024) / bytes_per_sample)
        return max(1, min(configured_batch_size, max_samples))

    def modeled_energy_j(self, total_modeled_time_s: float) -> float:
        """Joules using the legacy single-power model: mW * s / 1000."""
        return (float(self.power_mw) * float(total_modeled_time_s)) / 1000.0

    def is_available(self, rng: np.random.Generator) -> bool:
        return float(rng.random()) >= self.dropout_prob

    # Deprecated aliases retained so older code/tests do not silently change.
    def max_batch_size(self, input_dim: int, configured_batch_size: int) -> int:
        return self.modeled_batch_cap(input_dim, configured_batch_size)

    def simulated_compute_time(self, num_epochs: int, num_samples: int) -> float:
        return self.legacy_simulated_compute_time(num_epochs, num_samples)

    def simulated_upload_time(self, param_bytes: int) -> float:
        return self.modeled_upload_time(param_bytes)

    def energy_consumed_mj(self, compute_time_s: float, upload_time_s: float) -> float:
        return self.power_mw * (compute_time_s + upload_time_s)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "relative_compute_speed": self.relative_compute_speed,
            "nominal_ram_mb": self.nominal_ram_mb,
            "uplink_kbps": self.uplink_kbps,
            "downlink_kbps": self.effective_downlink_kbps,
            "downlink_assumed_symmetric": self.downlink_assumed_symmetric,
            "power_mw": self.power_mw,
            "dropout_prob": self.dropout_prob,
            "legacy_single_power_model": True,
            "compute_factor": self.compute_factor,
            "memory_mb": self.memory_mb,
            "bandwidth_kbps": self.bandwidth_kbps,
        }


PROFILES: dict[str, DeviceProfile] = {
    "ultra_low": DeviceProfile(
        name="ultra_low",
        relative_compute_speed=0.04,
        nominal_ram_mb=2.0,
        uplink_kbps=9.6,
        power_mw=80,
        dropout_prob=0.35,
    ),
    "low": DeviceProfile(
        name="low",
        relative_compute_speed=0.12,
        nominal_ram_mb=512.0,
        uplink_kbps=1_000,
        power_mw=900,
        dropout_prob=0.20,
    ),
    "medium": DeviceProfile(
        name="medium",
        relative_compute_speed=0.35,
        nominal_ram_mb=2_048.0,
        uplink_kbps=10_000,
        power_mw=3_500,
        dropout_prob=0.10,
    ),
    "high": DeviceProfile(
        name="high",
        relative_compute_speed=0.70,
        nominal_ram_mb=4_096.0,
        uplink_kbps=100_000,
        power_mw=10_000,
        dropout_prob=0.05,
    ),
    "edge_server": DeviceProfile(
        name="edge_server",
        relative_compute_speed=1.0,
        nominal_ram_mb=16_384.0,
        uplink_kbps=1_000_000,
        power_mw=65_000,
        dropout_prob=0.01,
    ),
}


DEFAULT_DISTRIBUTION: list[tuple[str, float]] = [
    ("ultra_low", 0.15),
    ("low", 0.35),
    ("medium", 0.30),
    ("high", 0.15),
    ("edge_server", 0.05),
]


def assign_profiles(
    num_clients: int,
    distribution: list[tuple[str, float]] | None = None,
    random_state: int = 42,
) -> list[DeviceProfile]:
    """Sample profiles deterministically from probability weights."""
    dist = distribution or DEFAULT_DISTRIBUTION
    unknown = {n for n, _ in dist} - PROFILES.keys()
    if unknown:
        raise ValueError(f"Unknown profile names in distribution: {unknown}")

    names = [n for n, _ in dist]
    weights = np.array([w for _, w in dist], dtype=float)
    weights /= weights.sum()

    rng = np.random.default_rng(random_state)
    chosen: list[str] = rng.choice(names, size=num_clients, p=weights).tolist()
    return [PROFILES[n] for n in chosen]


def profiles_from_assignment(
    assignment: list[str],
    num_clients: int | None = None,
) -> list[DeviceProfile]:
    """Resolve an explicit client-indexed profile assignment."""
    if num_clients is not None and len(assignment) != int(num_clients):
        raise ValueError(
            f"profile_assignment length {len(assignment)} does not match num_clients={num_clients}"
        )
    unknown = set(assignment) - PROFILES.keys()
    if unknown:
        raise ValueError(f"Unknown profile names in assignment: {unknown}")
    return [PROFILES[str(name)] for name in assignment]


def profile_summary(profiles: list[DeviceProfile]) -> dict:
    counts: dict[str, int] = {}
    for p in profiles:
        counts[p.name] = counts.get(p.name, 0) + 1
    return counts
