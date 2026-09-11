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

import base64
import hashlib
import os
import struct
from typing import Any

import numpy as np

from src.aggregation._serialization import (
    decode_indexed_blobs,
    decode_int_list,
    encode_control_bool,
    encode_control_float,
    encode_control_int,
    encode_server_control_signable,
    encode_control_signable,
    encode_indexed_blobs,
    encode_int_list,
    SECAGG_EMPTY_HASH,
)
from src.aggregation.base import Aggregator, AggregationContext
from src.aggregation.fedavg import FedAvgAggregator
from src.parameter_layout import flatten_with_layout, unflatten_with_layout


# ── Parameter serialisation helpers ───────────────────────────────────────────

def _flatten(params: list[np.ndarray]) -> tuple[np.ndarray, list[tuple]]:
    """Flatten a list of parameter arrays into a single float32 vector.

    Returns:
        flat:   1-D float32 np.ndarray (contiguous).
        shapes: list of (shape, dtype) tuples for reconstruction.
    """
    flat, layout = flatten_with_layout(params)
    shapes = [(shape, np.dtype(dtype_str)) for shape, dtype_str, _ in layout]
    return flat, shapes


def _unflatten(flat: np.ndarray, shapes: list[tuple]) -> list[np.ndarray]:
    """Reconstruct a list of parameter arrays from a flat float32 vector."""
    layout = tuple(
        (
            tuple(int(dim) for dim in shape),
            np.dtype(dtype).str,
            int(np.prod(shape, dtype=np.int64)) if shape else 1,
        )
        for shape, dtype in shapes
    )
    return unflatten_with_layout(flat, layout)


def _round_id(server_round: int) -> bytes:
    """Derive a deterministic 16-byte round identifier."""
    return hashlib.sha256(struct.pack("<Q", server_round)).digest()[:16]


def _encode_client_blob_map(items: dict[int, bytes]) -> bytes:
    return encode_indexed_blobs(
        [(int(client_id), blob) for client_id, blob in sorted(items.items()) if isinstance(blob, bytes)]
    )


def _encode_client_int_list_map(items: dict[int, list[int]]) -> bytes:
    return encode_indexed_blobs(
        [
            (int(client_id), encode_int_list([int(value) for value in values]))
            for client_id, values in sorted(items.items())
        ]
    )


def _hash_participant_directory(entries: list[tuple[int, bytes, bytes]], session_id: bytes = b"") -> bytes:
    parts = [struct.pack("<I", len(entries))]
    for client_id, sign_pk, box_pk in sorted(entries):
        parts.append(struct.pack("<III", int(client_id), len(sign_pk), len(box_pk)))
        parts.append(sign_pk)
        parts.append(box_pk)
    return hashlib.sha256(session_id + b"".join(parts)).digest()


def _hash_active_set(round_id: bytes, active_clients: list[int], session_id: bytes = b"") -> bytes:
    active = sorted(int(cid) for cid in active_clients)
    return hashlib.sha256(session_id + round_id + encode_int_list(active)).digest()


# ── SecAgg Aggregator ──────────────────────────────────────────────────────────

class SecAggAggregator(Aggregator):
    """Post-quantum secure aggregation using the SecAgg C library.

    Drop-in replacement for FedAvgAggregator.  Select via config:
        "aggregation": "pqsecagg"

    Requires the SecAgg shared library to be built:
        cd SecAgg && cmake -B build && cmake --build build

    Falls back to weighted FedAvg (with a warning) if:
        - The C library is not built / not found.
        - Fewer than SECAGG_THRESHOLD (7) clients respond in a round.
    """

    def __init__(
        self,
        n_clients: int,
        client_example_counts: list[int] | None = None,
        workflow_mode: bool = False,
        refresh_interval: int = 10,
        collect_keys_once: bool = False,
        num_logical_rounds: int | None = None,
        collect_keys_each_round: bool = False,
        collect_kems_each_round: bool = False,
    ) -> None:
        self._n_clients = n_clients
        self._fallback  = FedAvgAggregator()
        self._workflow_mode = workflow_mode
        self._refresh_interval = max(1, int(refresh_interval))
        self._collect_keys_once = bool(collect_keys_once)
        self._collect_keys_each_round = bool(collect_keys_each_round)
        self._collect_kems_each_round = bool(collect_kems_each_round)
        self._num_logical_rounds = int(num_logical_rounds) if num_logical_rounds is not None else None
        self._client_example_counts = client_example_counts or [1] * n_clients
        self._threshold = 7
        self._phase_public_keys: dict[int, tuple[bytes, bytes]] = {}
        self._phase_peer_kems: dict[int, list[tuple[int, bytes]]] = {}
        self._phase_self_shares: dict[int, list[tuple[int, bytes]]] = {}
        self._phase_recovery_shares: dict[int, list[tuple[int, bytes]]] = {}
        self._proxy_client_map: dict[int, int] = {}
        self._phase_self_reveals: dict[int, list[tuple[int, bytes]]] = {}
        self._phase_recovery_reveals: dict[int, list[tuple[int, bytes]]] = {}
        self._phase_peer_ids: dict[int, list[int]] = {}
        self._round_active_clients: dict[int, list[int]] = {}
        self._active_server: Any = None
        self._active_shapes: list[tuple] | None = None
        self._active_survivors: list[int] = []
        self._active_dropouts: list[int] = []
        self._active_round_aborted = False
        self._aborted_logical_rounds: set[int] = set()
        self._phase_key_reuse_count = 0
        self._last_phase_stats: dict[str, Any] = {}
        self._last_committed_refresh_round = 0
        self._last_discarded_refresh_round = 0
        self._kem_base_state_established = False
        self._bootstrap_retry_rounds: set[int] = set()
        self._server_auth_pk: bytes | None = None
        self._server_auth_sk: bytes | None = None
        self._session_id = os.urandom(32)

        # Try to import the ctypes bindings.  Missing library → graceful fallback.
        self._SecAggSimulator: Any = None
        self._SecAggServerState: Any = None
        self._sign_message: Any = None
        self._lib_ok = False

        try:
            from SecAgg.python_bindings.secagg_ctypes import (
                SecAggServerState,
                SecAggSimulator,
                is_available,
                sign_message,
            )
            if is_available():
                self._SecAggSimulator = SecAggSimulator
                self._SecAggServerState = SecAggServerState
                self._sign_message = sign_message
                self._lib_ok = True
                self._load_server_auth_material()
                print(
                    "[PQSecAgg] C library loaded. "
                    "Protocol: ML-KEM-768 + ML-DSA-65 + Shamir + XChaCha20-Poly1305",
                    flush=True,
                )
            else:
                print(
                    "[PQSecAgg] WARNING: C library not found — "
                    "falling back to FedAvg.\n"
                    "  Build: cd SecAgg && cmake -B build && cmake --build build",
                    flush=True,
                )
        except ImportError as exc:
            print(
                f"[PQSecAgg] WARNING: import failed ({exc}) — "
                "falling back to FedAvg.",
                flush=True,
            )

    # ── Main aggregation ───────────────────────────────────────────────────

    def _load_server_auth_material(self) -> None:
        pk_b64 = os.environ.get("SECAGG_SERVER_AUTH_PK_B64", "").strip()
        sk_b64 = os.environ.get("SECAGG_SERVER_AUTH_SK_B64", "").strip()
        if not pk_b64 or not sk_b64:
            raise RuntimeError("PQSecAgg requires SECAGG_SERVER_AUTH_PK_B64 and SECAGG_SERVER_AUTH_SK_B64")
        try:
            self._server_auth_pk = base64.b64decode(pk_b64, validate=True)
            self._server_auth_sk = base64.b64decode(sk_b64, validate=True)
        except Exception:
            self._server_auth_pk = None
            self._server_auth_sk = None
            raise RuntimeError("invalid PQSecAgg server authentication key material")

    def _server_control_fields(self, cfg: dict[str, Any]) -> list[tuple[str, bytes]]:
        fields: list[tuple[str, bytes]] = [
            ("secagg_refresh_round", encode_control_bool(bool(cfg.get("secagg_refresh_round", False)))),
            ("secagg_refresh_interval", encode_control_int(int(cfg.get("secagg_refresh_interval", 0)))),
            ("secagg_skip", encode_control_bool(bool(cfg.get("secagg_skip", False)))),
            ("secagg_commit_refresh_round", encode_control_int(int(cfg.get("secagg_commit_refresh_round", 0)))),
            ("secagg_discard_refresh_round", encode_control_int(int(cfg.get("secagg_discard_refresh_round", 0)))),
        ]
        if isinstance(cfg.get("secagg_peer_public_keys"), bytes):
            fields.append(("secagg_peer_public_keys", cfg["secagg_peer_public_keys"]))
        if isinstance(cfg.get("secagg_inbound_peer_kems"), bytes):
            fields.append(("secagg_inbound_peer_kems", cfg["secagg_inbound_peer_kems"]))
        if isinstance(cfg.get("secagg_inbound_self_shares"), bytes):
            fields.append(("secagg_inbound_self_shares", cfg["secagg_inbound_self_shares"]))
        if isinstance(cfg.get("secagg_inbound_recovery_shares"), bytes):
            fields.append(("secagg_inbound_recovery_shares", cfg["secagg_inbound_recovery_shares"]))
        if "secagg_active_bits" in cfg:
            fields.append(("secagg_active_bits", encode_control_int(int(cfg["secagg_active_bits"]))))
        if "secagg_weight_scale" in cfg:
            fields.append(("secagg_weight_scale", encode_control_float(float(cfg["secagg_weight_scale"]))))
        if isinstance(cfg.get("secagg_self_reveal_targets"), bytes):
            fields.append(("secagg_self_reveal_targets", cfg["secagg_self_reveal_targets"]))
        if isinstance(cfg.get("secagg_recovery_reveal_targets"), bytes):
            fields.append(("secagg_recovery_reveal_targets", cfg["secagg_recovery_reveal_targets"]))
        if isinstance(cfg.get("secagg_server_box_pk"), bytes):
            fields.append(("secagg_server_box_pk", cfg["secagg_server_box_pk"]))
        return fields

    def _attach_server_control_signature(self, client_id: int, cfg: dict[str, Any]) -> None:
        if not self._server_auth_pk or not self._server_auth_sk or self._sign_message is None:
            raise RuntimeError("PQSecAgg server authentication is not initialized")
        participant_hash = cfg.get("secagg_participant_set_hash", SECAGG_EMPTY_HASH)
        active_hash = cfg.get("secagg_active_set_hash", SECAGG_EMPTY_HASH)
        if not isinstance(participant_hash, bytes) or len(participant_hash) != 32:
            raise RuntimeError("invalid participant-set hash in server control")
        if not isinstance(active_hash, bytes) or len(active_hash) != 32:
            raise RuntimeError("invalid active-set hash in server control")
        signable = encode_server_control_signable(
            session_id=self._session_id,
            logical_round=int(cfg["secagg_logical_round"]),
            phase=str(cfg["secagg_phase"]),
            recipient_client_id=int(client_id),
            participant_set_hash=participant_hash,
            active_set_hash=active_hash,
            fields=self._server_control_fields(cfg),
        )
        cfg["secagg_server_auth_sig"] = self._sign_message(signable, self._server_auth_sk)

    def _attach_bootstrap_server_control_signatures(self, cfg: dict[str, Any]) -> None:
        if not self._server_auth_pk or not self._server_auth_sk or self._sign_message is None:
            raise RuntimeError("PQSecAgg server authentication is not initialized")
        participant_hash = cfg.get("secagg_participant_set_hash", SECAGG_EMPTY_HASH)
        active_hash = cfg.get("secagg_active_set_hash", SECAGG_EMPTY_HASH)
        if not isinstance(participant_hash, bytes) or len(participant_hash) != 32:
            raise RuntimeError("invalid participant-set hash in server control")
        if not isinstance(active_hash, bytes) or len(active_hash) != 32:
            raise RuntimeError("invalid active-set hash in server control")
        cfg["secagg_server_auth_sigs"] = encode_indexed_blobs(
            [
                (
                    cid,
                    self._sign_message(
                        encode_server_control_signable(
                            session_id=self._session_id,
                            logical_round=int(cfg["secagg_logical_round"]),
                            phase=str(cfg["secagg_phase"]),
                            recipient_client_id=cid,
                            participant_set_hash=participant_hash,
                            active_set_hash=active_hash,
                            fields=self._server_control_fields(cfg),
                        ),
                        self._server_auth_sk,
                    ),
                )
                for cid in range(self._n_clients)
            ]
        )

    def _is_key_round(self, logical_round: int) -> bool:
        if self._collect_keys_each_round:
            return True
        if self._collect_keys_once:
            return int(logical_round) == 1
        return ((int(logical_round) - 1) % self._refresh_interval) == 0

    def _is_kem_refresh_round(self, logical_round: int) -> bool:
        if self._collect_keys_each_round:
            return True
        if self._collect_kems_each_round:
            return True
        if int(logical_round) in self._bootstrap_retry_rounds:
            return True
        return ((int(logical_round) - 1) % self._refresh_interval) == 0

    def _is_scheduled_kem_refresh_round(self, logical_round: int) -> bool:
        if self._collect_keys_each_round:
            return True
        if self._collect_kems_each_round:
            return True
        return ((int(logical_round) - 1) % self._refresh_interval) == 0

    def _is_refresh_round(self, logical_round: int) -> bool:
        return self._is_kem_refresh_round(logical_round)

    def _phases_for_logical_round(self, logical_round: int) -> list[str]:
        if self._is_key_round(logical_round):
            return ["collect_keys", "collect_kems", "collect_shares", "masked_fit", "collect_reveals"]
        if self._is_kem_refresh_round(logical_round):
            return ["collect_kems", "collect_shares", "masked_fit", "collect_reveals"]
        return ["collect_shares", "masked_fit", "collect_reveals"]

    def total_server_rounds(self, logical_rounds: int | None = None) -> int:
        rounds = int(logical_rounds if logical_rounds is not None else (self._num_logical_rounds or 0))
        if not self._workflow_mode:
            return rounds
        total = 0
        for logical_round in range(1, rounds + 1):
            total += len(self._phases_for_logical_round(logical_round))
        return total

    def _locate_round(self, server_round: int) -> tuple[int, str]:
        if not self._workflow_mode:
            return int(server_round), "compat"
        if server_round <= 0:
            raise ValueError("server_round must be > 0")
        remaining = int(server_round)
        logical_round = 1
        while True:
            phases = self._phases_for_logical_round(logical_round)
            if remaining <= len(phases):
                return logical_round, phases[remaining - 1]
            remaining -= len(phases)
            logical_round += 1

    def _phase_name(self, server_round: int) -> str:
        return self._locate_round(server_round)[1]

    def phase_name(self, server_round: int) -> str:
        return self._phase_name(server_round)

    def _norm_client_id(self, client_id: int) -> int:
        cid = int(client_id)
        if 0 <= cid < self._n_clients:
            return cid
        return cid % self._n_clients

    def logical_round(self, server_round: int) -> int:
        return self._locate_round(server_round)[0]

    def is_refresh_round(self, logical_round: int) -> bool:
        return self._is_refresh_round(logical_round)

    def set_round_active_clients(self, logical_round: int, client_ids: list[int]) -> None:
        self._round_active_clients[int(logical_round)] = sorted(self._norm_client_id(cid) for cid in client_ids)

    def mark_phase_aborted(self, server_round: int, survivors: list[int] | None = None) -> None:
        if not self._workflow_mode:
            return
        logical_round = self.logical_round(server_round)
        survivor_ids = sorted(self._norm_client_id(cid) for cid in (survivors or []))
        self._mark_logical_round_aborted(logical_round, survivor_ids)

    def is_training_round(self, server_round: int) -> bool:
        if server_round <= 0:
            return False
        return self._phase_name(server_round) == "masked_fit"

    def is_model_update_round(self, server_round: int) -> bool:
        if server_round <= 0:
            return True
        return self._phase_name(server_round) == "collect_reveals" if self._workflow_mode else True

    def _logical_client_id(self, proxy_client_id: int) -> int:
        proxy_client_id = int(proxy_client_id)
        mapped = self._proxy_client_map.get(proxy_client_id)
        if mapped is not None:
            return mapped
        return self._norm_client_id(proxy_client_id)

    def _active_bits_for_logical_round(self, logical_round: int) -> int:
        active_clients = self._round_active_clients.get(int(logical_round), [])
        if not active_clients:
            return int((1 << self._n_clients) - 1)

        bits = 0
        for client_id in active_clients:
            bits |= 1 << self._norm_client_id(client_id)
        return bits

    def get_fit_config(self, client_id: int, server_round: int) -> dict:
        if not self._workflow_mode:
            return {}
        raw_client_id = int(client_id)
        client_id = self._logical_client_id(client_id)
        phase = self._phase_name(server_round)
        logical_round = self.logical_round(server_round)
        cfg: dict[str, Any] = {
            "secagg_phase": phase,
            "secagg_logical_round": logical_round,
            "secagg_session_id": self._session_id,
            "secagg_round_id": _round_id(logical_round),
            "secagg_refresh_round": self._is_refresh_round(logical_round),
            "secagg_scheduled_refresh_round": self._is_scheduled_kem_refresh_round(logical_round),
            "secagg_bootstrap_refresh_round": self._is_refresh_round(logical_round)
            and not self._is_scheduled_kem_refresh_round(logical_round),
            "secagg_refresh_interval": self._refresh_interval,
            "secagg_commit_refresh_round": self._last_committed_refresh_round,
            "secagg_discard_refresh_round": self._last_discarded_refresh_round,
        }
        active_clients = set(self._round_active_clients.get(logical_round, []))
        active_list = sorted(active_clients) if active_clients else list(range(self._n_clients))
        cfg["secagg_active_set_hash"] = _hash_active_set(bytes(cfg["secagg_round_id"]), active_list, self._session_id)
        cfg["secagg_participant_set_hash"] = SECAGG_EMPTY_HASH
        if self._phase_public_keys:
            participant_ids = sorted(self._phase_public_keys)
            participant_entries = [
                (peer_id, sign_pk, box_pk)
                for peer_id, (sign_pk, box_pk) in sorted(self._phase_public_keys.items())
                if peer_id in set(participant_ids)
            ]
            if participant_entries:
                cfg["secagg_participant_set_hash"] = _hash_participant_directory(participant_entries, self._session_id)
        if phase == "collect_reveals" and client_id not in self._active_survivors:
            cfg["secagg_skip"] = True
            self._attach_server_control_signature(client_id, cfg)
            return cfg
        if (
            logical_round in self._aborted_logical_rounds
            and phase in {"masked_fit", "collect_reveals"}
        ):
            cfg["secagg_skip"] = True
            self._attach_server_control_signature(client_id, cfg)
            return cfg
        if phase == "collect_reveals" and self._active_round_aborted:
            cfg["secagg_skip"] = True
            self._attach_server_control_signature(client_id, cfg)
            return cfg
        if phase == "collect_kems":
            cfg["secagg_peer_public_keys"] = encode_indexed_blobs(
                [
                    (peer_id, sign_pk + box_pk)
                    for peer_id, (sign_pk, box_pk) in sorted(self._phase_public_keys.items())
                    if peer_id != client_id and (not active_clients or peer_id in active_clients)
                ]
            )
        elif phase == "collect_shares":
            cfg["secagg_inbound_peer_kems"] = encode_indexed_blobs(
                [
                    (sender_id, blob)
                    for sender_id, entries in self._phase_peer_kems.items()
                    for recipient_id, blob in entries
                    if recipient_id == client_id
                ]
            )
            cfg["secagg_peer_ids"] = encode_int_list(self._phase_peer_ids.get(client_id, []))
            cfg["secagg_all_inbound_peer_kems"] = _encode_client_blob_map(
                {
                    recipient_id: encode_indexed_blobs(
                        [
                            (sender_id, blob)
                            for sender_id, entries in self._phase_peer_kems.items()
                            for target_id, blob in entries
                            if target_id == recipient_id
                        ]
                    )
                    for recipient_id in range(self._n_clients)
                }
            )
            cfg["secagg_all_peer_ids"] = _encode_client_int_list_map(self._phase_peer_ids)
        elif phase == "masked_fit":
            cfg["secagg_inbound_self_shares"] = encode_indexed_blobs(
                [
                    (owner_id, blob)
                    for owner_id, entries in self._phase_self_shares.items()
                    for recipient_id, blob in entries
                    if recipient_id == client_id
                ]
            )
            cfg["secagg_inbound_recovery_shares"] = encode_indexed_blobs(
                [
                    (owner_id, blob)
                    for owner_id, entries in self._phase_recovery_shares.items()
                    for recipient_id, blob in entries
                    if recipient_id == client_id
                ]
            )
            cfg["secagg_peer_ids"] = encode_int_list(self._phase_peer_ids.get(client_id, []))
            cfg["secagg_all_inbound_self_shares"] = _encode_client_blob_map(
                {
                    recipient_id: encode_indexed_blobs(
                        [
                            (owner_id, blob)
                            for owner_id, entries in self._phase_self_shares.items()
                            for target_id, blob in entries
                            if target_id == recipient_id
                        ]
                    )
                    for recipient_id in range(self._n_clients)
                }
            )
            cfg["secagg_all_inbound_recovery_shares"] = _encode_client_blob_map(
                {
                    recipient_id: encode_indexed_blobs(
                        [
                            (owner_id, blob)
                            for owner_id, entries in self._phase_recovery_shares.items()
                            for target_id, blob in entries
                            if target_id == recipient_id
                        ]
                    )
                    for recipient_id in range(self._n_clients)
                }
            )
            cfg["secagg_all_peer_ids"] = _encode_client_int_list_map(self._phase_peer_ids)
            cfg["secagg_active_bits"] = self._active_bits_for_logical_round(logical_round)
            cfg["secagg_total_examples"] = int(max(sum(self._client_example_counts), 1))
            total = max(sum(self._client_example_counts), 1)
            cfg["secagg_weight_scale"] = float(self._client_example_counts[client_id] / total)
        elif phase == "collect_reveals":
            cfg["secagg_self_reveal_targets"] = encode_int_list(self._active_survivors)
            cfg["secagg_recovery_reveal_targets"] = encode_int_list(self._active_dropouts)
            cfg["secagg_peer_ids"] = encode_int_list(self._phase_peer_ids.get(client_id, []))
            cfg["secagg_all_peer_ids"] = _encode_client_int_list_map(self._phase_peer_ids)
            if self._active_server is not None:
                cfg["secagg_server_box_pk"] = self._active_server.get_public_key()
        if phase == "collect_keys" and raw_client_id not in self._proxy_client_map and raw_client_id not in range(self._n_clients):
            self._attach_bootstrap_server_control_signatures(cfg)
        else:
            self._attach_server_control_signature(client_id, cfg)
        return cfg

    def process_fit_result(self, client_id: int, metrics: dict) -> None:
        if not self._workflow_mode:
            return
        proxy_client_id = int(client_id)
        client_id = self._norm_client_id(int(metrics.get("client_id", client_id)))
        self._proxy_client_map[proxy_client_id] = client_id
        if isinstance(metrics.get("secagg_sign_pk"), bytes) and isinstance(metrics.get("secagg_box_pk"), bytes):
            self._phase_public_keys[client_id] = (metrics["secagg_sign_pk"], metrics["secagg_box_pk"])
        if bool(metrics.get("secagg_key_reused", False)):
            self._phase_key_reuse_count += 1
        if isinstance(metrics.get("secagg_peer_kems"), bytes):
            self._phase_peer_kems[client_id] = decode_indexed_blobs(metrics["secagg_peer_kems"])
        if isinstance(metrics.get("secagg_peer_ids"), bytes):
            self._phase_peer_ids[client_id] = decode_int_list(metrics["secagg_peer_ids"])
        if isinstance(metrics.get("secagg_self_shares"), bytes):
            self._phase_self_shares[client_id] = decode_indexed_blobs(metrics["secagg_self_shares"])
        if isinstance(metrics.get("secagg_recovery_shares"), bytes):
            self._phase_recovery_shares[client_id] = decode_indexed_blobs(metrics["secagg_recovery_shares"])
        if isinstance(metrics.get("secagg_self_reveals"), bytes):
            self._phase_self_reveals[client_id] = decode_indexed_blobs(metrics["secagg_self_reveals"])
        if isinstance(metrics.get("secagg_recovery_reveals"), bytes):
            self._phase_recovery_reveals[client_id] = decode_indexed_blobs(metrics["secagg_recovery_reveals"])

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
        if self._workflow_mode:
            phase = self._phase_name(context.server_round)
            logical_round = self.logical_round(context.server_round)
            if phase in {"collect_keys", "collect_kems", "collect_shares"}:
                self._last_phase_stats = {
                    "secagg_active_clients": len(context.client_ids),
                    "secagg_survivor_count": None,
                    "secagg_dropout_count": None,
                    "secagg_reused_keys": self._phase_key_reuse_count if phase == "collect_keys" else None,
                }
                return None
            if phase == "masked_fit":
                return self._aggregate_masked_fit(updates, context)
            if phase == "collect_reveals":
                return self._aggregate_reveals(updates, context)
            return self._fallback.aggregate(updates, context)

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
                f"[PQSecAgg] round {context.server_round}: "
                f"protocol error ({exc}) — falling back to FedAvg.",
                flush=True,
            )
            return self._fallback.aggregate(updates, context)

        return _unflatten(result, shapes)

    def _aggregate_masked_fit(
        self,
        updates: list[list[np.ndarray]],
        context: AggregationContext,
    ) -> list[np.ndarray] | None:
        logical_round = self.logical_round(context.server_round)
        if (
            logical_round in self._aborted_logical_rounds
            or not updates
            or not updates[0]
        ):
            self._mark_logical_round_aborted(
                logical_round,
                [self._logical_client_id(cid) for cid in context.client_ids],
            )
            return None
        if not self._lib_ok or self._SecAggServerState is None:
            return self._fallback.aggregate(updates, context)

        flat0, shapes = _flatten(updates[0])
        server = self._SecAggServerState(
            n_clients=self._n_clients,
            update_len=len(flat0),
            round_id=_round_id(self.logical_round(context.server_round)),
            session_id=self._session_id,
        )

        for client_id, (sign_pk, box_pk) in self._phase_public_keys.items():
            server.register_client_keys(client_id, sign_pk, box_pk)

        for client_update in updates:
            flat, _ = _flatten(client_update)
            server.accumulate_masked_update(flat)

        survivors = [self._logical_client_id(cid) for cid in context.client_ids]
        try:
            server.finalize_round(survivors)
        except RuntimeError as exc:
            self._active_server = None
            self._active_shapes = None
            self._active_survivors = survivors
            self._active_dropouts = [cid for cid in range(self._n_clients) if cid not in survivors]
            self._active_round_aborted = True
            self._last_phase_stats = {
                "secagg_active_clients": len(context.client_ids),
                "secagg_survivor_count": len(self._active_survivors),
                "secagg_dropout_count": len(self._active_dropouts),
                "secagg_reused_keys": self._phase_key_reuse_count,
                "secagg_protocol_aborted": True,
            }
            print(
                f"[PQSecAgg] logical_round {logical_round}: "
                f"finalize_round failed ({exc}) - keeping previous global model for this round.",
                flush=True,
            )
            return None

        self._active_server = server
        self._active_shapes = shapes
        self._active_survivors = survivors
        self._active_dropouts = [cid for cid in range(self._n_clients) if cid not in survivors]
        self._active_round_aborted = False
        self._last_phase_stats = {
            "secagg_active_clients": len(context.client_ids),
            "secagg_survivor_count": len(self._active_survivors),
            "secagg_dropout_count": len(self._active_dropouts),
            "secagg_reused_keys": self._phase_key_reuse_count,
            "secagg_protocol_aborted": False,
        }
        return None

    def _aggregate_reveals(
        self,
        updates: list[list[np.ndarray]],
        context: AggregationContext,
    ) -> list[np.ndarray]:
        logical_round = self.logical_round(context.server_round)
        if self._active_round_aborted or logical_round in self._aborted_logical_rounds:
            self._last_phase_stats = {
                "secagg_active_clients": len(self._active_survivors),
                "secagg_survivor_count": len(self._active_survivors),
                "secagg_dropout_count": len(self._active_dropouts),
                "secagg_reused_keys": self._phase_key_reuse_count,
                "secagg_protocol_aborted": True,
            }
            if (
                self._is_refresh_round(logical_round)
                and self._last_committed_refresh_round < logical_round
            ):
                self._last_discarded_refresh_round = max(self._last_discarded_refresh_round, logical_round)
                if not self._kem_base_state_established:
                    self._bootstrap_retry_rounds.add(int(logical_round) + 1)
            self._clear_workflow_state(
                is_refresh=self._is_refresh_round(logical_round),
                preserve_last_phase_stats=True,
            )
            return None
        if self._active_server is None or self._active_shapes is None:
            raise RuntimeError("PQSecAgg reveal phase missing active server state")

        for target_id in self._active_survivors:
            for entries in self._phase_self_reveals.values():
                for revealed_target_id, blob in entries:
                    if revealed_target_id == target_id:
                        self._active_server.accept_self_reveal_envelope(blob)

        for target_id in self._active_dropouts:
            for entries in self._phase_recovery_reveals.values():
                for revealed_target_id, blob in entries:
                    if revealed_target_id == target_id:
                        self._active_server.accept_recovery_reveal_envelope(blob)

        update_len = sum(int(np.prod(shape, dtype=np.int64)) if shape else 1 for shape, _dtype in self._active_shapes)
        try:
            recovered = self._active_server.recover_aggregate(update_len)
        except RuntimeError as exc:
            self._last_phase_stats = {
                "secagg_active_clients": len(self._active_survivors),
                "secagg_survivor_count": len(self._active_survivors),
                "secagg_dropout_count": len(self._active_dropouts),
                "secagg_reused_keys": self._phase_key_reuse_count,
                "secagg_protocol_aborted": True,
            }
            logical_round = self.logical_round(context.server_round)
            if self._is_refresh_round(logical_round):
                self._last_discarded_refresh_round = max(self._last_discarded_refresh_round, logical_round)
                if not self._kem_base_state_established:
                    self._bootstrap_retry_rounds.add(int(logical_round) + 1)
            print(
                f"[PQSecAgg] logical_round {logical_round}: "
                f"recovery failed ({exc}) - keeping previous global model for this round.",
                flush=True,
            )
            self._clear_workflow_state(
                is_refresh=self._is_refresh_round(logical_round),
                preserve_last_phase_stats=True,
            )
            return None
        shapes = self._active_shapes
        self._last_phase_stats = {
            "secagg_active_clients": len(self._active_survivors),
            "secagg_survivor_count": len(self._active_survivors),
            "secagg_dropout_count": len(self._active_dropouts),
            "secagg_reused_keys": self._phase_key_reuse_count,
            "secagg_protocol_aborted": False,
        }
        logical_round = self.logical_round(context.server_round)
        if self._is_refresh_round(logical_round):
            self._last_committed_refresh_round = max(self._last_committed_refresh_round, logical_round)
            self._kem_base_state_established = True
        self._clear_workflow_state(
            is_refresh=self._is_refresh_round(logical_round),
            preserve_last_phase_stats=True,
        )
        return _unflatten(recovered, shapes)

    def _clear_workflow_state(
        self,
        is_refresh: bool = True,
        preserve_last_phase_stats: bool = False,
    ) -> None:
        self._phase_peer_kems = {}
        self._phase_self_shares = {}
        self._phase_recovery_shares = {}
        self._phase_self_reveals = {}
        self._phase_recovery_reveals = {}
        # Reuse rounds need public keys and prior peer topology, but private
        # identity/state now remains in each Flower node's Context.state.
        self._active_server = None
        self._active_shapes = None
        self._active_survivors = []
        self._active_dropouts = []
        self._active_round_aborted = False
        self._phase_key_reuse_count = 0
        if not preserve_last_phase_stats:
            self._last_phase_stats = {}

    def _mark_logical_round_aborted(self, logical_round: int, survivors: list[int]) -> None:
        survivor_ids = sorted(self._norm_client_id(cid) for cid in survivors)
        self._active_server = None
        self._active_shapes = None
        self._active_survivors = survivor_ids
        self._active_dropouts = [cid for cid in range(self._n_clients) if cid not in survivor_ids]
        self._active_round_aborted = True
        self._aborted_logical_rounds.add(int(logical_round))
        if self._is_refresh_round(logical_round) and not self._kem_base_state_established:
            self._bootstrap_retry_rounds.add(int(logical_round) + 1)
        self._last_phase_stats = {
            "secagg_active_clients": len(survivor_ids),
            "secagg_survivor_count": len(survivor_ids),
            "secagg_dropout_count": len(self._active_dropouts),
            "secagg_reused_keys": self._phase_key_reuse_count,
            "secagg_protocol_aborted": True,
        }

    def phase_stats(self, phase: str, num_results: int) -> dict[str, Any]:
        if not self._workflow_mode:
            return {}
        if self._last_phase_stats:
            return dict(self._last_phase_stats)
        return {
            "secagg_active_clients": int(num_results),
            "secagg_survivor_count": None,
            "secagg_dropout_count": None,
            "secagg_reused_keys": int(self._phase_key_reuse_count) if phase == "collect_keys" else None,
            "secagg_protocol_aborted": None,
        }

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
            f"[PQSecAgg] round {server_round:03d}: "
            f"running PQSecAgg setup for {self._n_clients} clients "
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
            f"[PQSecAgg] round {server_round:03d}: "
            "PQSecAgg recovery complete — masks cancelled, aggregate verified.",
            flush=True,
        )
        return aggregate_sum
