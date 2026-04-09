"""IoT device profile simulation for resource-constrained federated learning.

Each profile models a real class of IoT hardware with:
  - compute_factor   : CPU/MCU throughput relative to a baseline x86 server (1.0)
  - memory_mb        : usable RAM for the ML workload (caps effective batch size)
  - bandwidth_kbps   : uplink speed (determines how long a model upload takes)
  - power_mw         : power draw during training in milliwatts (for energy tracking)
  - dropout_prob     : probability the device is unavailable at the start of any round

Simulation hooks
----------------
  simulated_compute_time()  → wall-clock seconds a device would spend training
  simulated_upload_time()   → wall-clock seconds to upload parameters
  max_batch_size()          → effective batch size given memory limit
  energy_consumed_mj()      → millijoules for one training round
  is_available()            → False if the device drops out this round
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np


# ── Profile definition ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class DeviceProfile:
    name: str
    compute_factor: float   # 1.0 = baseline x86 server
    memory_mb: float        # usable RAM for ML (MB)
    bandwidth_kbps: float   # uplink bandwidth
    power_mw: float         # power during active training (mW)
    dropout_prob: float     # per-round unavailability probability

    # Calibrated: on reference hardware, 1 epoch over 1 000 samples ≈ 0.5 s
    _BASE_EPOCH_S: ClassVar[float] = 0.5

    # ── simulation helpers ────────────────────────────────────────────────

    def simulated_compute_time(self, num_epochs: int, num_samples: int) -> float:
        """Seconds this device would spend on local training."""
        sample_scale = max(1.0, np.log1p(num_samples) / np.log1p(1_000))
        return self._BASE_EPOCH_S * num_epochs * sample_scale / self.compute_factor

    def simulated_upload_time(self, param_bytes: int) -> float:
        """Seconds to upload model parameters over this device's uplink."""
        bps = self.bandwidth_kbps * 1_000 / 8  # bytes/s
        return param_bytes / bps

    def max_batch_size(self, input_dim: int, configured_batch_size: int) -> int:
        """Cap the batch size to what fits in device RAM.

        Memory estimate per sample: 4 bytes × input_dim × 6 (activations,
        gradients, optimizer moments — conservative 6× overhead).
        """
        bytes_per_sample = max(input_dim * 4 * 6, 1)
        max_samples = int((self.memory_mb * 1024 * 1024) / bytes_per_sample)
        return max(1, min(configured_batch_size, max_samples))

    def energy_consumed_mj(self, compute_time_s: float, upload_time_s: float) -> float:
        """Millijoules consumed (P × t, power in mW, time in s → mJ)."""
        return self.power_mw * (compute_time_s + upload_time_s)

    def is_available(self, rng: np.random.Generator) -> bool:
        """Return False if this device drops out for the current round."""
        return float(rng.random()) >= self.dropout_prob

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "compute_factor": self.compute_factor,
            "memory_mb": self.memory_mb,
            "bandwidth_kbps": self.bandwidth_kbps,
            "power_mw": self.power_mw,
            "dropout_prob": self.dropout_prob,
        }


# ── Built-in profiles ─────────────────────────────────────────────────────────
#
# Tier       | Example hardware           | Key constraint
# -----------|----------------------------|-------------------------------
# ultra_low  | STM32 + external SRAM      | 2 MB RAM, LoRa uplink
# low        | Raspberry Pi Zero 2 W      | 512 MB RAM, slow WiFi
# medium     | Raspberry Pi 4 / 3B+       | 2 GB RAM, standard WiFi
# high       | NVIDIA Jetson Nano         | 4 GB RAM, Ethernet
# edge_server| x86 mini PC / cloud VM     | 16 GB RAM, fast uplink

PROFILES: dict[str, DeviceProfile] = {
    "ultra_low": DeviceProfile(
        name="ultra_low",
        compute_factor=0.04,     # ~25× slower than server
        memory_mb=2.0,           # 2 MB — MCU with PSRAM
        bandwidth_kbps=9.6,      # LoRa / LPWAN uplink
        power_mw=80,             # MCU active power
        dropout_prob=0.35,       # high volatility (battery, signal loss)
    ),
    "low": DeviceProfile(
        name="low",
        compute_factor=0.12,     # ~8× slower
        memory_mb=512.0,         # RPi Zero 2 W
        bandwidth_kbps=1_000,    # ~1 Mbps congested WiFi
        power_mw=900,
        dropout_prob=0.20,
    ),
    "medium": DeviceProfile(
        name="medium",
        compute_factor=0.35,     # ~3× slower
        memory_mb=2_048.0,       # RPi 4 2 GB
        bandwidth_kbps=10_000,   # 10 Mbps WiFi
        power_mw=3_500,
        dropout_prob=0.10,
    ),
    "high": DeviceProfile(
        name="high",
        compute_factor=0.70,     # ~1.4× slower (GPU-assisted)
        memory_mb=4_096.0,       # Jetson Nano 4 GB
        bandwidth_kbps=100_000,  # 100 Mbps Ethernet
        power_mw=10_000,
        dropout_prob=0.05,
    ),
    "edge_server": DeviceProfile(
        name="edge_server",
        compute_factor=1.0,      # baseline
        memory_mb=16_384.0,
        bandwidth_kbps=1_000_000,  # 1 Gbps
        power_mw=65_000,
        dropout_prob=0.01,
    ),
}

# Realistic IoT fleet distribution (heavily constrained)
DEFAULT_DISTRIBUTION: list[tuple[str, float]] = [
    ("ultra_low",    0.15),
    ("low",          0.35),
    ("medium",       0.30),
    ("high",         0.15),
    ("edge_server",  0.05),
]


# ── Assignment ────────────────────────────────────────────────────────────────

def assign_profiles(
    num_clients: int,
    distribution: list[tuple[str, float]] | None = None,
    random_state: int = 42,
) -> list[DeviceProfile]:
    """Deterministically assign a DeviceProfile to each of the ``num_clients`` clients.

    Args:
        num_clients:   total number of FL clients
        distribution:  list of (profile_name, weight) pairs; defaults to
                       ``DEFAULT_DISTRIBUTION``
        random_state:  seed for reproducibility

    Returns:
        List of length ``num_clients`` with one profile per client.
    """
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


def profile_summary(profiles: list[DeviceProfile]) -> dict:
    """Return a count breakdown of assigned profiles for logging."""
    counts: dict[str, int] = {}
    for p in profiles:
        counts[p.name] = counts.get(p.name, 0) + 1
    return counts
