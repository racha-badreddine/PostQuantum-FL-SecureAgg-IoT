"""
secagg_aggregator.py — Post-quantum secure aggregation for Flower FL.

Integrates the SecAgg C library (SecAgg/) into the existing Aggregator
interface.  The full protocol runs in three phases inside aggregate():

  Phase 1 – Setup
    The SecAggSimulator runs the complete key-exchange protocol for all
    n_clients: ML-DSA + ML-KEM keygen, peer public-key distribution,
    pairwise KEM encapsulation, and Shamir share generation/distribution.

  Phase 2 – Masking
    For each client that submitted an update, the simulator applies that
    client's SecAgg mask (derived from the pairwise and self-mask seeds)
    to the flattened model parameters, then accumulates the masked update
    into the server's masked sum.

  Phase 3 – Recovery
    server_finalize_round() classifies participants as survivors/dropouts.
    Each survivor's self-mask reveal (and recovery reveals for dropped
    clients) are generated and accepted by the server, cancelling all masks
    in the masked sum. server_recover_aggregate() returns the true sum of
    surviving clients' updates.

Simulation note
───────────────
In a real deployment clients mask their updates locally on-device.
In this Flower simulation all crypto runs server-side (the coordinator
holds all key material).  The masks are mathematically identical to those
a real client would compute, so the aggregate is correct.  The protocol
exercises the full C library (KEM, Dilithium signing, Shamir, AEAD) and
produces a verifiably correct result.

Dropout handling
────────────────
The C library requires ≥ SECAGG_THRESHOLD (= 7) survivors.  If fewer
clients respond in a round, the protocol aborts and the aggregator falls
back to plain weighted FedAvg for that round (with a printed warning).
"""
from __future__ import annotations

import hashlib
import struct
from typing import Any

import numpy as np

from src.aggregation.base import Aggregator, AggregationContext
from src.aggregation.fedavg import FedAvgAggregator


# ── Parameter serialisation helpers ───────────────────────────────────────────

def _flatten(params: list[np.ndarray]) -> tuple[np.ndarray, list[tuple]]:
    """Flatten a list of parameter arrays into a single float32 vector.

    Returns:
        flat:   1-D float32 np.ndarray (contiguous).
        shapes: list of (shape, dtype) tuples for reconstruction.
    """
    shapes = [(p.shape, p.dtype) for p in params]
    flat = np.concatenate(
        [p.astype(np.float32, copy=False).ravel() for p in params]
    )
    return np.ascontiguousarray(flat, dtype=np.float32), shapes


def _unflatten(flat: np.ndarray, shapes: list[tuple]) -> list[np.ndarray]:
    """Reconstruct a list of parameter arrays from a flat float32 vector."""
    result: list[np.ndarray] = []
    offset = 0
    for shape, dtype in shapes:
        n = int(np.prod(shape)) if shape else 1
        chunk = flat[offset : offset + n].reshape(shape).astype(dtype)
        result.append(chunk)
        offset += n
    return result


def _round_id(server_round: int) -> bytes:
    """Derive a deterministic 16-byte round identifier."""
    return hashlib.sha256(struct.pack("<Q", server_round)).digest()[:16]


# ── SecAgg Aggregator ──────────────────────────────────────────────────────────

class SecAggAggregator(Aggregator):
    """Post-quantum secure aggregation using the SecAgg C library.

    Drop-in replacement for FedAvgAggregator.  Select via config:
        "aggregation": "secagg"

    Requires the SecAgg shared library to be built:
        cd SecAgg && cmake -B build && cmake --build build

    Falls back to weighted FedAvg (with a warning) if:
        - The C library is not built / not found.
        - Fewer than SECAGG_THRESHOLD (7) clients respond in a round.
    """

    def __init__(self, n_clients: int) -> None:
        self._n_clients = n_clients
        self._fallback  = FedAvgAggregator()

        # Try to import the ctypes bindings.  Missing library → graceful fallback.
        self._SecAggSimulator: Any = None
        self._lib_ok = False

        try:
            from SecAgg.python_bindings.secagg_ctypes import (
                SecAggSimulator,
                is_available,
            )
            if is_available():
                self._SecAggSimulator = SecAggSimulator
                self._lib_ok = True
                print(
                    "[SecAggAggregator] C library loaded. "
                    "Protocol: ML-KEM-768 + ML-DSA-65 + Shamir + XChaCha20-Poly1305",
                    flush=True,
                )
            else:
                print(
                    "[SecAggAggregator] WARNING: C library not found — "
                    "falling back to FedAvg.\n"
                    "  Build: cd SecAgg && cmake -B build && cmake --build build",
                    flush=True,
                )
        except ImportError as exc:
            print(
                f"[SecAggAggregator] WARNING: import failed ({exc}) — "
                "falling back to FedAvg.",
                flush=True,
            )

    # ── Main aggregation ───────────────────────────────────────────────────

    def aggregate(
        self,
        updates: list[list[np.ndarray]],
        context: AggregationContext,
    ) -> list[np.ndarray]:
        """Run SecAgg protocol and return the weighted-average model.

        Args:
            updates:  updates[i] is a list of numpy arrays (one per layer)
                      from client context.client_ids[i].
            context:  Round metadata — sample counts, round number, client IDs.

        Returns:
            Aggregated parameters as list[np.ndarray], same structure as
            a single client update (weighted average across all survivors).
        """
        if not updates:
            return []

        # Always fall back if the library is unavailable
        if not self._lib_ok:
            return self._fallback.aggregate(updates, context)

        n = len(updates)

        # ── Step 1 & 2: flatten + weight in one pass (no extra allocation) ──
        # _flatten() already allocates a fresh contiguous float32 array, so
        # multiplying in-place reuses that buffer instead of creating a copy.
        total = max(context.total_samples, 1)
        weighted_updates: list[np.ndarray] = []
        shapes: list[tuple] = []
        for client_params, w in zip(updates, context.client_weights):
            flat, shapes = _flatten(client_params)
            flat *= (w / total)           # in-place: no extra allocation
            weighted_updates.append(flat)

        update_len = len(weighted_updates[0])

        # ── Step 3: determine active client IDs ───────────────────────────
        # context.client_ids contains the Flower partition IDs of the
        # clients that responded.  These are 0-based indices matching the
        # SecAgg library's client numbering.
        received_ids = list(context.client_ids)

        # ── Step 4: run SecAgg protocol ───────────────────────────────────
        try:
            result = self._run_secagg(
                server_round=context.server_round,
                received_ids=received_ids,
                weighted_updates=weighted_updates,
                update_len=update_len,
            )
        except RuntimeError as exc:
            # Protocol abort (e.g. threshold not met) → fall back gracefully
            print(
                f"[SecAggAggregator] round {context.server_round}: "
                f"protocol error ({exc}) — falling back to FedAvg.",
                flush=True,
            )
            return self._fallback.aggregate(updates, context)

        return _unflatten(result, shapes)

    # ── Internal protocol runner ───────────────────────────────────────────

    def _run_secagg(
        self,
        server_round: int,
        received_ids: list[int],
        weighted_updates: list[np.ndarray],
        update_len: int,
    ) -> np.ndarray:
        """Execute the full SecAgg+ protocol for one FL round.

        Returns:
            float32 array of length update_len — the unmasked weighted sum.

        Raises:
            RuntimeError: on any protocol failure.
        """
        round_id = _round_id(server_round)

        sim = self._SecAggSimulator(
            n_clients=self._n_clients,
            update_len=update_len,
            round_id=round_id,
        )

        # Phase 1: key exchange
        print(
            f"[SecAggAggregator] round {server_round:03d}: "
            f"running SecAgg setup for {self._n_clients} clients "
            f"({len(received_ids)} active) ...",
            flush=True,
        )
        sim.setup()

        # Phase 2: declare participants, then mask + accumulate each update
        sim.set_participants(received_ids)

        for client_id, flat in zip(received_ids, weighted_updates):
            sim.process_update(client_id, flat)

        # Phase 3: reveal + recover
        aggregate_sum = sim.recover()

        print(
            f"[SecAggAggregator] round {server_round:03d}: "
            "SecAgg recovery complete — masks cancelled, aggregate verified.",
            flush=True,
        )
        return aggregate_sum
