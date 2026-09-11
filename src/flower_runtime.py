from __future__ import annotations

import base64
import hashlib
import os
import struct
import time
from typing import Any

import flwr as fl
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight

from src.parameter_layout import (
    infer_parameter_layout,
    flatten_with_layout,
    unflatten_with_layout,
)
from utils.model import TorchCNNClassifier, TorchLSTMClassifier, TorchMLPClassifier
from src.aggregation._serialization import (
    decode_arrays,
    decode_indexed_blobs,
    decode_int_list,
    encode_control_bool,
    encode_control_float,
    encode_control_int,
    encode_server_control_signable,
    SECAGG_EMPTY_HASH,
    encode_arrays,
    encode_int_list,
    encode_indexed_blobs,
)
from src.device_profiles import DeviceProfile
from src.resource_model import (
    client_modeled_metrics,
    memory_feasibility,
    parameter_storage_bytes,
    process_memory_snapshot,
    profile_assumptions,
)

try:
    from SecAgg.python_bindings.secagg_ctypes import (
        SECAGG_BOX_PK_LEN,
        SECAGG_SIGN_PK_LEN,
        SecAggClientState,
        verify_message,
    )
except Exception:  # pragma: no cover - optional native dependency
    SecAggClientState = None
    SECAGG_SIGN_PK_LEN = 0
    SECAGG_BOX_PK_LEN = 0
    verify_message = None


def build_model(model_type: str, model_cfg: dict[str, Any], input_dim: int, num_classes: int):
    device = str(model_cfg.get("device", "cpu"))
    if (
        model_type == "lstm"
        and device.lower().startswith("cuda")
        and bool(model_cfg.get("disable_cudnn_for_lstm", True))
    ):
        torch.backends.cudnn.enabled = False

    common = {
        "input_dim": input_dim,
        "num_classes": num_classes,
        "random_state": int(model_cfg["random_state"]),
        "dropout": float(model_cfg["dropout"]),
        "epochs": int(model_cfg["local_epochs"]),
        "batch_size": int(model_cfg["batch_size"]),
        "learning_rate": float(model_cfg["learning_rate"]),
        "weight_decay": float(model_cfg["weight_decay"]),
        "optimizer_name": str(model_cfg["optimizer"]),
        "scheduler_name": str(model_cfg["scheduler"]),
        "scheduler_t_max": model_cfg["scheduler_t_max"],
        "scheduler_patience": int(model_cfg["scheduler_patience"]),
        "scheduler_factor": float(model_cfg["scheduler_factor"]),
        "min_learning_rate": float(model_cfg["min_learning_rate"]),
        "label_smoothing": float(model_cfg["label_smoothing"]),
        "grad_clip_norm": float(model_cfg["grad_clip_norm"]),
        "patience": int(model_cfg.get("patience", 5)),
        "validation_split": float(model_cfg.get("validation_split", 0.1)),
        "device": device,
        "verbose": False,
        "log_every": max(1, int(model_cfg["log_every"])),
    }

    if model_type == "cnn":
        return TorchCNNClassifier(
            conv_channels=tuple(int(v) for v in model_cfg["cnn_channels"]),
            head_hidden_dims=tuple(int(v) for v in model_cfg["hidden_layer_sizes"]),
            kernel_size=int(model_cfg["cnn_kernel_size"]),
            stride=int(model_cfg["cnn_stride"]),
            use_batch_norm=bool(model_cfg["use_batch_norm"]),
            **common,
        )
    if model_type == "lstm":
        return TorchLSTMClassifier(**common)
    if model_type == "mlp":
        return TorchMLPClassifier(
            hidden_dims=tuple(int(v) for v in model_cfg["hidden_layer_sizes"]),
            use_batch_norm=bool(model_cfg["use_batch_norm"]),
            **common,
        )
    raise ValueError("model_type must be one of: mlp, cnn, lstm")


def get_model_parameters(model) -> list[np.ndarray]:
    return [v.detach().cpu().numpy() for v in model.model.state_dict().values()]


def set_model_parameters(model, parameters: list[np.ndarray]) -> None:
    state_dict = model.model.state_dict()
    if len(parameters) != len(state_dict):
        raise ValueError("Parameter count mismatch while loading Flower parameters")

    new_state = {}
    for (key, value), array in zip(state_dict.items(), parameters):
        new_state[key] = torch.tensor(array, dtype=value.dtype)

    model.model.load_state_dict(new_state, strict=True)
    model.model.to(model.device)
    model.is_fitted = True


def flatten_parameters(parameters: list[np.ndarray]) -> tuple[np.ndarray, list[tuple[Any, Any]]]:
    flat, layout = flatten_with_layout(parameters)
    shapes = [(shape, np.dtype(dtype_str)) for shape, dtype_str, _ in layout]
    return flat, shapes


def unflatten_parameters(flat: np.ndarray, shapes: list[tuple[Any, Any]]) -> list[np.ndarray]:
    layout = tuple(
        (
            tuple(int(dim) for dim in shape),
            np.dtype(dtype).str,
            int(np.prod(shape, dtype=np.int64)) if shape else 1,
        )
        for shape, dtype in shapes
    )
    return unflatten_with_layout(flat, layout)


def scale_class_weights(raw_weights: np.ndarray, power: float, clip_max: float | None) -> np.ndarray:
    if power <= 0:
        raise ValueError("class_weight_power must be > 0")
    weights = np.asarray(raw_weights, dtype=float) ** power
    if clip_max is not None:
        weights = np.minimum(weights, clip_max)
    return weights


def compute_client_class_weights(
    y_client: np.ndarray,
    num_classes: int,
    power: float,
    clip_max: float | None,
) -> np.ndarray | None:
    classes_present = np.unique(y_client)
    if len(classes_present) < 2:
        return None
    raw = compute_class_weight(class_weight="balanced", classes=classes_present, y=y_client)
    scaled = scale_class_weights(raw, power=power, clip_max=clip_max)
    full = np.ones(shape=(num_classes,), dtype=float)
    for class_idx, class_weight in zip(classes_present, scaled):
        full[int(class_idx)] = float(class_weight)
    return full


def ensure_min_samples_per_present_class(
    x_client: np.ndarray,
    y_client: np.ndarray,
    min_count: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    if min_count <= 1:
        return x_client, y_client

    rng = np.random.default_rng(random_state)
    extra_indices: list[np.ndarray] = []
    classes, counts = np.unique(y_client, return_counts=True)
    for class_value, class_count in zip(classes, counts):
        if int(class_count) >= min_count:
            continue
        present_idx = np.where(y_client == class_value)[0]
        if len(present_idx) == 0:
            continue
        needed = min_count - int(class_count)
        extra_idx = rng.choice(present_idx, size=needed, replace=True)
        extra_indices.append(extra_idx)

    if not extra_indices:
        return x_client, y_client

    all_extra = np.concatenate(extra_indices)
    x_aug = np.concatenate([x_client, x_client[all_extra]], axis=0)
    y_aug = np.concatenate([y_client, y_client[all_extra]], axis=0)
    return x_aug, y_aug


def resolve_client_index(client_ref: Any, num_clients: int) -> int:
    if isinstance(client_ref, str):
        idx = int(client_ref)
        if idx < 0 or idx >= num_clients:
            raise ValueError(f"client id out of range: {idx}")
        return idx

    node_config = getattr(client_ref, "node_config", {}) or {}
    for key in ("partition-id", "partition_id", "cid"):
        if key in node_config:
            idx = int(node_config[key])
            if 0 <= idx < num_clients:
                return idx

    node_id = int(getattr(client_ref, "node_id", 0))
    if num_clients <= 0:
        raise ValueError("num_clients must be > 0")
    return node_id % num_clients


def _round_availability(
    *,
    client_id: int,
    logical_round: int,
    random_state: int,
    dropout_prob: float,
) -> bool:
    """Deterministically decide client availability for one logical round.

    This avoids actor-local RNG resets under Ray and keeps SecAgg subphases
    consistent within the same logical round.
    """
    if dropout_prob <= 0.0:
        return True
    if dropout_prob >= 1.0:
        return False
    seed = (
        int(random_state) * 1_000_003
        + int(client_id) * 10_007
        + int(logical_round) * 101
    ) & 0xFFFFFFFFFFFFFFFF
    rng = np.random.default_rng(seed)
    return float(rng.random()) >= float(dropout_prob)


def _dropout_applies_in_phase(config: dict[str, Any], phase: str) -> bool:
    if not bool(config.get("simulate_dropout", False)):
        return False
    mode = str(config.get("secagg_dropout_phase", "full_round")).strip().lower()
    phase = str(phase).strip().lower()
    if mode == "post_setup":
        return phase in {"masked_fit", "collect_reveals"}
    return True


def _server_control_fields_from_config(config: dict[str, Any]) -> list[tuple[str, bytes]]:
    fields: list[tuple[str, bytes]] = [
        ("secagg_refresh_round", encode_control_bool(bool(config.get("secagg_refresh_round", False)))),
        ("secagg_refresh_interval", encode_control_int(int(config.get("secagg_refresh_interval", 0)))),
        ("secagg_skip", encode_control_bool(bool(config.get("secagg_skip", False)))),
        ("secagg_commit_refresh_round", encode_control_int(int(config.get("secagg_commit_refresh_round", 0)))),
        ("secagg_discard_refresh_round", encode_control_int(int(config.get("secagg_discard_refresh_round", 0)))),
    ]
    if isinstance(config.get("secagg_peer_public_keys"), bytes):
        fields.append(("secagg_peer_public_keys", config["secagg_peer_public_keys"]))
    if isinstance(config.get("secagg_inbound_peer_kems"), bytes):
        fields.append(("secagg_inbound_peer_kems", config["secagg_inbound_peer_kems"]))
    if isinstance(config.get("secagg_inbound_self_shares"), bytes):
        fields.append(("secagg_inbound_self_shares", config["secagg_inbound_self_shares"]))
    if isinstance(config.get("secagg_inbound_recovery_shares"), bytes):
        fields.append(("secagg_inbound_recovery_shares", config["secagg_inbound_recovery_shares"]))
    if "secagg_active_bits" in config:
        fields.append(("secagg_active_bits", encode_control_int(int(config["secagg_active_bits"]))))
    if "secagg_weight_scale" in config:
        fields.append(("secagg_weight_scale", encode_control_float(float(config["secagg_weight_scale"]))))
    if isinstance(config.get("secagg_self_reveal_targets"), bytes):
        fields.append(("secagg_self_reveal_targets", config["secagg_self_reveal_targets"]))
    if isinstance(config.get("secagg_recovery_reveal_targets"), bytes):
        fields.append(("secagg_recovery_reveal_targets", config["secagg_recovery_reveal_targets"]))
    if isinstance(config.get("secagg_server_box_pk"), bytes):
        fields.append(("secagg_server_box_pk", config["secagg_server_box_pk"]))
    return fields


def _hash_participant_directory(entries: list[tuple[int, bytes, bytes]], session_id: bytes = b"") -> bytes:
    parts = [struct.pack("<I", len(entries))]
    for client_id, sign_pk, box_pk in sorted(entries):
        parts.append(struct.pack("<III", int(client_id), len(sign_pk), len(box_pk)))
        parts.append(sign_pk)
        parts.append(box_pk)
    return hashlib.sha256(session_id + b"".join(parts)).digest()


def _hash_active_set(round_id: bytes, active_clients: list[int], session_id: bytes = b"") -> bytes:
    return hashlib.sha256(session_id + round_id + encode_int_list(sorted(int(cid) for cid in active_clients))).digest()


def _active_clients_from_bits(active_bits: int, n_clients: int) -> list[int]:
    return [cid for cid in range(int(n_clients)) if int(active_bits) & (1 << cid)]


class TorchFlowerClient(fl.client.NumPyClient):
    def __init__(
        self,
        cid: int,
        x_client: np.ndarray,
        y_client: np.ndarray,
        input_dim: int,
        num_classes: int,
        config: dict[str, Any],
        device_profile: DeviceProfile | None = None,
        local_state: Any | None = None,
    ):
        self.cid = cid
        self.x_client = x_client
        self.y_client = y_client
        self.num_classes = num_classes
        self.config = config
        self.profile = device_profile
        self._local_state = local_state if local_state is not None else {}
        self._input_dim = input_dim
        self._rng = np.random.default_rng(int(config.get("training_seed", config.get("random_state", 42))) + cid)

        # Cap batch size to what fits in device RAM (if profile present)
        effective_cfg = dict(config)
        if device_profile is not None and bool(config.get("device_heterogeneity", True)):
            effective_cfg["batch_size"] = device_profile.modeled_batch_cap(
                input_dim=input_dim,
                configured_batch_size=int(config["batch_size"]),
            )

        self.model = build_model(
            model_type=str(effective_cfg["model_type"]),
            model_cfg=effective_cfg,
            input_dim=input_dim,
            num_classes=num_classes,
        )
        # SCAFFOLD: per-client control variate c_i (same shape as model params)
        self._scaffold_c_i: list[np.ndarray] | None = None
        self._secagg_round_states: dict[int, Any] = {}
        self._secagg_persistent_state: Any | None = None

    def _private_record(self) -> dict[str, Any]:
        if self._local_state is None:
            return {}
        try:
            record = self._local_state.get("secagg-private")
        except AttributeError:
            record = None
        if record is None:
            return {}
        keys = (
            "identity",
            "committed_state",
            "pending_state",
            "pending_round",
            "committed_refresh_round",
            "discarded_refresh_round",
            "control_round",
            "session_id",
            "participant_set_hash",
            "active_set_hash",
        )
        out: dict[str, Any] = {}
        for key in keys:
            try:
                if key in record:
                    out[key] = record[key]
            except Exception:
                try:
                    out[key] = getattr(record, key)
                except Exception:
                    pass
        return out

    def _save_private_record(self, record: dict[str, Any]) -> None:
        if self._local_state is None:
            return
        clean = {k: v for k, v in record.items() if v is not None}
        try:
            from flwr.common import ConfigRecord  # type: ignore

            self._local_state["secagg-private"] = ConfigRecord(clean)
        except Exception:
            self._local_state["secagg-private"] = dict(clean)

    def _private_get(self, key: str, default: Any = None) -> Any:
        return self._private_record().get(key, default)

    def _private_set_many(self, **items: Any) -> None:
        record = self._private_record()
        for key, value in items.items():
            if value is None:
                record.pop(key, None)
            else:
                record[key] = value
        self._save_private_record(record)

    def _sync_secagg_refresh_decisions(self, config: dict[str, Any]) -> None:
        record = self._private_record()
        pending_round = int(record.get("pending_round", 0) or 0)
        if pending_round <= 0:
            return

        commit_round = int(config.get("secagg_commit_refresh_round", 0) or 0)
        discard_round = int(config.get("secagg_discard_refresh_round", 0) or 0)
        if commit_round >= pending_round and isinstance(record.get("pending_state"), bytes):
            record["committed_state"] = record["pending_state"]
            record["committed_refresh_round"] = pending_round
            record.pop("pending_state", None)
            record.pop("pending_round", None)
            self._save_private_record(record)
            return
        if discard_round >= pending_round:
            record.pop("pending_state", None)
            record.pop("pending_round", None)
            record["discarded_refresh_round"] = pending_round
            self._save_private_record(record)

    def _load_committed_secagg_state(self):
        state_blob = self._private_get("committed_state")
        if isinstance(state_blob, bytes) and state_blob:
            return SecAggClientState.import_state(state_blob)
        return None

    def _load_pending_secagg_state(self, logical_round: int):
        record = self._private_record()
        if int(record.get("pending_round", 0) or 0) != int(logical_round):
            return None
        state_blob = record.get("pending_state")
        if isinstance(state_blob, bytes) and state_blob:
            return SecAggClientState.import_state(state_blob)
        return None

    def _store_committed_secagg_state(self, state: Any) -> bytes:
        state_out = state.export_state()
        self._private_set_many(committed_state=state_out)
        return state_out

    def _store_pending_secagg_state(self, state: Any, logical_round: int) -> bytes:
        state_out = state.export_state()
        self._private_set_many(pending_state=state_out, pending_round=int(logical_round))
        return state_out

    def _log_client_event(
        self,
        *,
        logical_round: int,
        server_round: int,
        phase: str,
        message: str,
    ) -> None:
        if not bool(self.config.get("log_client_phase_details", True)):
            return
        print(
            f"[client {self.cid:02d}] logical_round={logical_round:03d} "
            f"server_round={server_round:03d} phase={phase} {message}",
            flush=True,
        )

    def _verify_server_control(self, config: dict[str, Any], *, phase: str, logical_round: int, round_id: bytes) -> None:
        if verify_message is None:
            raise RuntimeError("PQSecAgg server authentication verification is unavailable")
        server_auth_sig = config.get("secagg_server_auth_sig", b"")
        if not isinstance(server_auth_sig, bytes) or not server_auth_sig:
            sigs_by_client = config.get("secagg_server_auth_sigs", b"")
            if isinstance(sigs_by_client, bytes) and sigs_by_client:
                for recipient_id, candidate_sig in decode_indexed_blobs(sigs_by_client):
                    if int(recipient_id) == int(self.cid):
                        server_auth_sig = candidate_sig
                        break
        if not isinstance(server_auth_sig, bytes) or not server_auth_sig:
            raise RuntimeError("missing PQSecAgg server control signature")
        server_auth_pk_b64 = os.environ.get("SECAGG_SERVER_AUTH_PK_B64", "").strip()
        if not server_auth_pk_b64:
            raise RuntimeError("missing pinned server auth public key")
        try:
            server_auth_pk = base64.b64decode(server_auth_pk_b64, validate=True)
        except Exception as exc:
            raise RuntimeError(f"invalid pinned server auth public key: {exc}") from exc

        participant_hash = config.get("secagg_participant_set_hash", SECAGG_EMPTY_HASH)
        active_hash = config.get("secagg_active_set_hash", SECAGG_EMPTY_HASH)
        session_id = config.get("secagg_session_id", b"")
        if not isinstance(session_id, bytes) or len(session_id) != 32:
            raise RuntimeError("invalid or missing SecAgg session_id")
        if not isinstance(participant_hash, bytes) or len(participant_hash) != 32:
            raise RuntimeError("invalid participant-set commitment")
        if not isinstance(active_hash, bytes) or len(active_hash) != 32:
            raise RuntimeError("invalid active-set commitment")

        if "secagg_active_bits" in config:
            expected_active = _hash_active_set(
                round_id,
                _active_clients_from_bits(int(config["secagg_active_bits"]), int(self.config["num_clients"])),
                session_id,
            )
            if expected_active != active_hash:
                raise RuntimeError("active-set commitment mismatch")

        if isinstance(config.get("secagg_peer_public_keys"), bytes):
            own_state = self._load_committed_secagg_state()
            if own_state is None:
                identity_blob = self._private_get("identity")
                if isinstance(identity_blob, bytes) and identity_blob:
                    update_len = sum(int(np.prod(p.shape)) for p in self.get_parameters({}))
                    own_state = SecAggClientState.from_identity(
                        client_id=int(self.cid),
                        n_clients=int(self.config["num_clients"]),
                        update_len=update_len,
                        round_id=round_id,
                        session_id=session_id,
                        identity_data=identity_blob,
                    )
            if own_state is None:
                raise RuntimeError("cannot verify participant directory without local identity")
            own_sign_pk, own_box_pk = own_state.get_public_keys()
            entries: list[tuple[int, bytes, bytes]] = [
                (int(self.cid), own_sign_pk, own_box_pk)
            ]
            for peer_id, payload in decode_indexed_blobs(config["secagg_peer_public_keys"]):
                sign_pk = payload[:SECAGG_SIGN_PK_LEN]
                box_pk = payload[SECAGG_SIGN_PK_LEN: SECAGG_SIGN_PK_LEN + SECAGG_BOX_PK_LEN]
                entries.append((int(peer_id), sign_pk, box_pk))
            expected_participant = _hash_participant_directory(entries, session_id)
            if expected_participant != participant_hash:
                raise RuntimeError("participant-directory commitment mismatch")

        record = self._private_record()
        prior_session = record.get("session_id")
        previous_round = int(record.get("control_round", 0) or 0)
        if isinstance(prior_session, bytes) and prior_session != session_id:
            raise RuntimeError("server control session changed within active SecAgg session")
        binds_active_set = phase in {"masked_fit", "collect_reveals"} or "secagg_active_bits" in config
        binds_participants = participant_hash != SECAGG_EMPTY_HASH
        if previous_round and int(logical_round) < previous_round:
            raise RuntimeError("stale server control replay rejected")
        if previous_round == int(logical_round):
            prior_active = record.get("active_set_hash") if binds_active_set else None
            prior_participants = record.get("participant_set_hash") if binds_participants else None
            if isinstance(prior_active, bytes) and prior_active != active_hash:
                raise RuntimeError("active-set commitment changed within logical round")
            if (
                isinstance(prior_participants, bytes)
                and prior_participants != SECAGG_EMPTY_HASH
                and participant_hash != SECAGG_EMPTY_HASH
                and prior_participants != participant_hash
            ):
                raise RuntimeError("participant-directory commitment changed within logical round")

        signable = encode_server_control_signable(
            session_id=session_id,
            logical_round=logical_round,
            phase=phase,
            recipient_client_id=int(self.cid),
            participant_set_hash=participant_hash,
            active_set_hash=active_hash,
            fields=_server_control_fields_from_config(config),
        )
        if not verify_message(signable, server_auth_sig, server_auth_pk):
            raise RuntimeError(
                f"server auth verification failed for client={self.cid} logical_round={logical_round} phase={phase}"
            )

        self._private_set_many(
            session_id=session_id,
            control_round=int(logical_round),
            participant_set_hash=(
                participant_hash
                if binds_participants
                else record.get("participant_set_hash") if previous_round == int(logical_round) else None
            ),
            active_set_hash=(
                active_hash
                if binds_active_set
                else record.get("active_set_hash") if previous_round == int(logical_round) else None
            ),
        )

    def get_parameters(self, config: dict[str, Any]) -> list[np.ndarray]:
        return get_model_parameters(self.model)

    def _param_bytes(self, parameters: list[np.ndarray]) -> int:
        return sum(a.nbytes for a in parameters)

    def _resource_metric_bundle(
        self,
        *,
        phase: str,
        parameters: list[np.ndarray],
        host_local_training_compute_s: float = 0.0,
        host_secagg_compute_s: float = 0.0,
        host_mask_compute_s: float = 0.0,
        host_serialization_s: float = 0.0,
        host_rss_before_mb: float | None = None,
        host_rss_after_mb: float | None = None,
        uplink_bytes: int | None = None,
        downlink_bytes: int | None = None,
    ) -> dict[str, Any]:
        if self.profile is None:
            return {}
        param_bytes = self._param_bytes(parameters)
        up_bytes = param_bytes if uplink_bytes is None else int(uplink_bytes)
        down_bytes = param_bytes if downlink_bytes is None else int(downlink_bytes)
        local_training_reference_s = self.config.get("isolated_host_local_training_compute_s")
        local_training_for_model_s = (
            float(local_training_reference_s)
            if local_training_reference_s is not None and float(host_local_training_compute_s) > 0.0
            else float(host_local_training_compute_s)
        )
        compute_reference_source = (
            "isolated_host_local_training_compute_s"
            if local_training_reference_s is not None and float(host_local_training_compute_s) > 0.0
            else "client_host_measurement"
        )
        host_phase_compute_s = (
            float(host_local_training_compute_s)
            + float(host_secagg_compute_s)
            + float(host_mask_compute_s)
            + float(host_serialization_s)
        )
        modeled_phase_compute_reference_s = (
            local_training_for_model_s
            + float(host_secagg_compute_s)
            + float(host_mask_compute_s)
            + float(host_serialization_s)
        )
        modeled = client_modeled_metrics(
            profile=self.profile,
            host_compute_time_s=modeled_phase_compute_reference_s,
            uplink_bytes=up_bytes,
            downlink_bytes=down_bytes,
        )
        assumptions = profile_assumptions(
            self.profile,
            modeled_batch_cap=int(self.model.batch_size),
        )
        rss_after = host_rss_after_mb
        peak_rss = max(
            [v for v in (host_rss_before_mb, host_rss_after_mb) if v is not None],
            default=None,
        )
        memory = memory_feasibility(
            nominal_ram_mb=self.profile.nominal_ram_mb,
            host_rss_mb=rss_after,
            model_parameter_bytes=parameter_storage_bytes(parameters),
        )
        legacy_energy_mj = float(modeled["modeled_total_energy_j"]) * 1000.0
        out: dict[str, Any] = {
            "resource_model_mode": str(self.config.get("resource_model_mode", "analytical")),
            "resource_phase": phase,
            "host_local_training_compute_s": round(float(host_local_training_compute_s), 6),
            "host_secagg_compute_s": round(float(host_secagg_compute_s), 6),
            "host_mask_compute_s": round(float(host_mask_compute_s), 6),
            "host_serialization_s": round(float(host_serialization_s), 6),
            "host_phase_compute_s": round(host_phase_compute_s, 6),
            "modeled_compute_reference_source": compute_reference_source,
            "modeled_phase_compute_reference_s": round(modeled_phase_compute_reference_s, 6),
            "host_rss_before_mb": round(float(host_rss_before_mb), 6) if host_rss_before_mb is not None else None,
            "host_rss_after_mb": round(float(host_rss_after_mb), 6) if host_rss_after_mb is not None else None,
            "host_peak_rss_mb": round(float(peak_rss), 6) if peak_rss is not None else None,
            "uplink_bytes": float(up_bytes),
            "downlink_bytes": float(down_bytes),
            "modeled_compute_time_s": round(float(modeled["modeled_compute_time_s"]), 6),
            "modeled_upload_time_s": round(float(modeled["modeled_upload_time_s"]), 6),
            "modeled_download_time_s": round(float(modeled["modeled_download_time_s"]), 6),
            "modeled_phase_time_s": round(float(modeled["modeled_phase_time_s"]), 6),
            "modeled_round_time_s": round(float(modeled["modeled_round_time_s"]), 6),
            "modeled_compute_energy_j": round(float(modeled["modeled_compute_energy_j"]), 6),
            "modeled_tx_energy_j": round(float(modeled["modeled_tx_energy_j"]), 6),
            "modeled_rx_energy_j": round(float(modeled["modeled_rx_energy_j"]), 6),
            "modeled_total_energy_j": round(float(modeled["modeled_total_energy_j"]), 6),
            "legacy_single_power_model": bool(modeled["legacy_single_power_model"]),
            "device_profile_name": self.profile.name,
            "relative_compute_speed": float(assumptions["relative_compute_speed"]),
            "nominal_ram_mb": float(assumptions["nominal_ram_mb"]),
            "nominal_uplink_kbps": float(assumptions["nominal_uplink_kbps"]),
            "nominal_downlink_kbps": float(assumptions["nominal_downlink_kbps"]),
            "downlink_assumed_symmetric": bool(assumptions["downlink_assumed_symmetric"]),
            "modeled_batch_cap": float(assumptions["modeled_batch_cap"]),
            "effective_batch_size": float(self.model.batch_size),
            **memory,
            # Deprecated compatibility aliases.
            "device_profile": float(list(["ultra_low", "low", "medium", "high", "edge_server"]).index(self.profile.name)),
            "simulated_compute_s": round(float(modeled["modeled_compute_time_s"]), 4),
            "simulated_upload_s": round(float(modeled["modeled_upload_time_s"]), 4),
            "simulated_total_delay_s": round(float(modeled["modeled_phase_time_s"]), 4),
            "energy_mj": round(legacy_energy_mj, 4),
        }
        return {k: v for k, v in out.items() if v is not None}

    def _dropout_result(self, parameters: list[np.ndarray], logical_round: int):
        return (
            parameters,
            0,
            {
                "client_id": float(self.cid),
                "dropped_out": 1.0,
                "logical_round": float(logical_round),
                "device_profile_name": self.profile.name if self.profile is not None else "unknown",
            },
        )

    def fit(self, parameters: list[np.ndarray], config: dict[str, Any]):
        heterogeneity_on = bool(self.config.get("device_heterogeneity", True))
        logical_round = int(config.get("logical_round", config.get("server_round", 0)))
        server_round = int(config.get("server_round", logical_round))
        secagg_phase = str(config.get("secagg_phase", "")).strip().lower()

        # ── Device dropout simulation ─────────────────────────────────────
        if (
            heterogeneity_on
            and _dropout_applies_in_phase(self.config, secagg_phase or "train")
            and self.profile is not None
            and logical_round > 0
            and not _round_availability(
				client_id=int(self.cid),
				logical_round=logical_round,
				random_state=int(self.config.get("dropout_seed", self.config.get("random_state", 42))),
				dropout_prob=float(self.profile.dropout_prob),
			)
        ):
            self._log_client_event(
                logical_round=logical_round,
                server_round=server_round,
                phase="dropout",
                message="unavailable_this_round=1",
            )
            return self._dropout_result([] if secagg_phase else parameters, logical_round)

        if secagg_phase:
            return self._fit_secagg(parameters, config, heterogeneity_on)

        self._log_client_event(
            logical_round=logical_round,
            server_round=server_round,
            phase="train",
            message=f"start samples={len(self.y_client)}",
        )

        set_model_parameters(self.model, parameters)

        x_fit, y_fit = ensure_min_samples_per_present_class(
			x_client=self.x_client,
			y_client=self.y_client,
			min_count=2,
			random_state=int(self.config.get("training_seed", self.config.get("random_state", 42))) + int(self.cid),
		)

        class_weights = None
        if not bool(self.config["no_class_weights"]):
            class_weights = compute_client_class_weights(
                y_client=y_fit,
                num_classes=self.num_classes,
                power=float(self.config["class_weight_power"]),
                clip_max=self.config["class_weight_clip_max"],
            )

        # ── FedProx: proximal coefficient ────────────────────────────────
        fedprox_mu = float(config.get("fedprox_mu", 0.0))

        # ── SCAFFOLD: build gradient correction (c_global − c_i) ─────────
        scaffold_correction: list[np.ndarray] | None = None
        scaffold_c_global: list[np.ndarray] | None = None
        if "scaffold_c" in config and isinstance(config["scaffold_c"], bytes):
            scaffold_c_global = decode_arrays(config["scaffold_c"])
            # Lazy-init c_i to zero on first contact
            if self._scaffold_c_i is None:
                self._scaffold_c_i = [np.zeros_like(c) for c in scaffold_c_global]
            scaffold_correction = [
                c_g - c_i for c_g, c_i in zip(scaffold_c_global, self._scaffold_c_i)
            ]

        rss_before = process_memory_snapshot()
        train_t0 = time.perf_counter()
        fit_summary = self.model.fit(
            x_fit,
            y_fit,
            class_weights=class_weights,
            fedprox_mu=fedprox_mu,
            scaffold_correction=scaffold_correction,
        )
        host_training_s = time.perf_counter() - train_t0
        rss_after = process_memory_snapshot()

        extra_metrics: dict[str, Any] = {}

        # ── SCAFFOLD Option-II: compute and return delta_c_i ─────────────
        if scaffold_c_global is not None and self._scaffold_c_i is not None:
            w_delta = fit_summary.get("scaffold_w_delta")  # w_0 − w_K
            if w_delta is not None:
                K = int(self.config["local_epochs"])
                lr = float(self.config["learning_rate"])
                K_lr = max(K * lr, 1e-12)
                delta_c_i = [
                    wd / K_lr - c_g + c_i
                    for wd, c_g, c_i in zip(w_delta, scaffold_c_global, self._scaffold_c_i)
                ]
                # Update local control variate
                self._scaffold_c_i = [c_i + d for c_i, d in zip(self._scaffold_c_i, delta_c_i)]
                extra_metrics["scaffold_delta_c"] = encode_arrays(delta_c_i)

        # ── Resource simulation metrics ───────────────────────────────────
        updated_params = get_model_parameters(self.model)
        if str(self.config.get("aggregation", "")).lower() == "flower_secagg":
            max_weight = float(config.get("flower_secagg_max_weight", self.config.get("flower_secagg_max_weight", 1000.0)))
            clipping_range = float(config.get("flower_secagg_clipping_range", self.config.get("flower_secagg_clipping_range", 8.0)))
            num_examples = int(len(y_fit))
            ratio = float(num_examples / max(max_weight, 1e-12))
            total_elems = int(sum(arr.size for arr in updated_params))
            if total_elems > 0:
                mins = [float(np.min(arr)) for arr in updated_params if arr.size]
                maxs = [float(np.max(arr)) for arr in updated_params if arr.size]
                max_abs = max(float(np.max(np.abs(arr))) for arr in updated_params if arr.size)
                weighted_outside = sum(
                    int(np.count_nonzero(np.abs(arr * ratio) > clipping_range))
                    for arr in updated_params
                )
                raw_outside = sum(
                    int(np.count_nonzero(np.abs(arr) > clipping_range))
                    for arr in updated_params
                )
                extra_metrics.update(
                    {
                        "flower_secagg_num_examples": float(num_examples),
                        "flower_secagg_max_weight": float(max_weight),
                        "flower_secagg_weight_ratio": float(ratio),
                        "flower_secagg_param_min": float(min(mins)),
                        "flower_secagg_param_max": float(max(maxs)),
                        "flower_secagg_param_max_abs": float(max_abs),
                        "flower_secagg_weighted_outside_clip_fraction": float(weighted_outside / total_elems),
                        "flower_secagg_raw_outside_clip_fraction": float(raw_outside / total_elems),
                        "flower_secagg_clipped_element_fraction": float(weighted_outside / total_elems),
                    }
                )
        resource_metrics: dict[str, Any] = {}
        if heterogeneity_on and self.profile is not None:
            resource_metrics = self._resource_metric_bundle(
                phase="train",
                parameters=updated_params,
                host_local_training_compute_s=host_training_s,
                host_rss_before_mb=rss_before.rss_mb,
                host_rss_after_mb=rss_after.rss_mb,
            )
            if bool(self.config.get("inject_wallclock_delay", False)):
                time.sleep(min(float(resource_metrics.get("modeled_phase_time_s", 0.0)) / 1000.0, 0.5))

        self._log_client_event(
            logical_round=logical_round,
            server_round=server_round,
            phase="train",
            message=(
                f"done trained_examples={len(y_fit)} param_bytes={self._param_bytes(updated_params)} "
                f"best_val_loss={float(fit_summary['best_val_loss']):.6f}"
            ),
        )

        return (
            updated_params,
            len(y_fit),
            {
                "client_id": float(self.cid),
                "best_val_loss": float(fit_summary["best_val_loss"]),
                "best_epoch": float(fit_summary["best_epoch"]),
                **resource_metrics,
                **extra_metrics,
            },
        )

    def _fit_secagg(self, parameters: list[np.ndarray], config: dict[str, Any], heterogeneity_on: bool):
        if SecAggClientState is None:
            raise RuntimeError("PQSecAgg client bindings are unavailable")

        phase = str(config.get("secagg_phase", "")).lower()
        logical_round = int(config["secagg_logical_round"])
        server_round = int(config.get("server_round", logical_round))
        round_id = bytes(config["secagg_round_id"])
        self._verify_server_control(config, phase=phase, logical_round=logical_round, round_id=round_id)
        session_id = bytes(config["secagg_session_id"])
        if bool(config.get("secagg_skip", False)):
            self._log_client_event(
                logical_round=logical_round,
                server_round=server_round,
                phase=phase,
                message="skipped_by_server=1",
            )
            return [], len(self.y_client), {"client_id": float(self.cid)}
        self._sync_secagg_refresh_decisions(config)

        def _select_self_blob(single_key: str, all_key: str) -> bytes:
            all_blob = config.get(all_key, b"")
            if isinstance(all_blob, bytes) and all_blob:
                for target_id, payload in decode_indexed_blobs(all_blob):
                    if int(target_id) == int(self.cid):
                        return bytes(payload)
            blob = config.get(single_key, b"")
            return bytes(blob) if isinstance(blob, bytes) else b""

        def _metric_bundle(
            *,
            control_up: int = 0,
            control_down: int = 0,
            key_reused: bool = False,
            phase_ms: float = 0.0,
        ) -> dict[str, Any]:
            metrics: dict[str, Any] = {
                "client_id": float(self.cid),
                "secagg_phase": phase,
                "secagg_control_uplink_bytes": float(control_up),
                "secagg_control_downlink_bytes": float(control_down),
                "secagg_state_uplink_bytes": 0.0,
                "secagg_state_downlink_bytes": 0.0,
                "secagg_key_reused": bool(key_reused),
                "secagg_phase_client_ms": float(phase_ms),
            }
            if heterogeneity_on and self.profile is not None:
                metric_parameters = parameters if phase == "masked_fit" else []
                param_bytes = self._param_bytes(metric_parameters)
                metrics.update(
                    self._resource_metric_bundle(
                        phase=phase,
                        parameters=metric_parameters,
                        host_secagg_compute_s=float(phase_ms) / 1000.0,
                        uplink_bytes=param_bytes + int(control_up),
                        downlink_bytes=param_bytes + int(control_down),
                    )
                )
            return metrics

        if phase == "collect_keys":
            phase_t0 = time.perf_counter()
            update_len = sum(int(np.prod(p.shape)) for p in self.get_parameters({}))
            identity_blob = self._private_get("identity")
            reused_identity = isinstance(identity_blob, bytes) and bool(identity_blob)
            self._log_client_event(
                logical_round=logical_round,
                server_round=server_round,
                phase=phase,
                message=f"start reused_identity={int(reused_identity)} update_len={update_len}",
            )
            state = (
                SecAggClientState.from_identity(
                    client_id=int(self.cid),
                    n_clients=int(self.config["num_clients"]),
                    update_len=update_len,
                    round_id=round_id,
                    session_id=session_id,
                    identity_data=identity_blob,
                )
                if reused_identity
                else SecAggClientState(
                    client_id=int(self.cid),
                    n_clients=int(self.config["num_clients"]),
                    update_len=update_len,
                    round_id=round_id,
                    session_id=session_id,
                )
            )
            self._secagg_round_states[logical_round] = state
            self._secagg_persistent_state = state
            sign_pk, box_pk = state.get_public_keys()
            if not reused_identity:
                identity_blob = state.export_identity()
                self._private_set_many(identity=identity_blob)
            self._store_committed_secagg_state(state)
            phase_ms = (time.perf_counter() - phase_t0) * 1000.0
            self._log_client_event(
                logical_round=logical_round,
                server_round=server_round,
                phase=phase,
                message=(
                    f"done sign_pk={len(sign_pk)} box_pk={len(box_pk)} "
                    f"identity_local_bytes={len(identity_blob) if isinstance(identity_blob, bytes) else 0} "
                    f"phase_ms={phase_ms:.1f}"
                ),
            )
            return [], len(self.y_client), {
                "secagg_sign_pk": sign_pk,
                "secagg_box_pk": box_pk,
                **_metric_bundle(
                    control_up=len(sign_pk) + len(box_pk),
                    key_reused=reused_identity,
                    phase_ms=phase_ms,
                ),
            }

        if phase == "collect_kems":
            phase_t0 = time.perf_counter()
            state = self._load_committed_secagg_state()
            if state is None:
                identity_blob = self._private_get("identity")
                if not isinstance(identity_blob, bytes) or not identity_blob:
                    if _dropout_applies_in_phase(self.config, phase):
                        return self._dropout_result([], logical_round)
                    raise RuntimeError(f"missing PQSecAgg identity for client={self.cid} logical_round={logical_round}")
                update_len = sum(int(np.prod(p.shape)) for p in self.get_parameters({}))
                state = SecAggClientState.from_identity(
                    client_id=int(self.cid),
                    n_clients=int(self.config["num_clients"]),
                    update_len=update_len,
                    round_id=round_id,
                    session_id=session_id,
                    identity_data=identity_blob,
                )
            peer_keys_blob = config.get("secagg_peer_public_keys", b"")
            peer_ids: list[int] = []
            if bool(config.get("secagg_refresh_round", False)):
                state.prepare_next_round(round_id)
            self._log_client_event(
                logical_round=logical_round,
                server_round=server_round,
                phase=phase,
                message=f"start peer_key_bytes={len(peer_keys_blob) if isinstance(peer_keys_blob, bytes) else 0}",
            )
            for peer_id, payload in decode_indexed_blobs(peer_keys_blob):
                sign_pk = payload[:SECAGG_SIGN_PK_LEN]
                box_pk = payload[SECAGG_SIGN_PK_LEN: SECAGG_SIGN_PK_LEN + SECAGG_BOX_PK_LEN]
                state.register_peer_keys(peer_id, sign_pk, box_pk)
                peer_ids.append(int(peer_id))

            peer_kems: list[tuple[int, bytes]] = []
            for peer_id in sorted(peer_ids):
                if peer_id <= int(self.cid):
                    continue
                try:
                    peer_kems.append((peer_id, state.make_peer_kem_envelope(peer_id)))
                except RuntimeError:
                    if _dropout_applies_in_phase(self.config, phase):
                        continue
                    raise

            peer_kems_blob = encode_indexed_blobs(peer_kems)
            peer_ids_blob = encode_int_list(sorted(peer_ids))
            self._secagg_round_states[logical_round] = state
            self._secagg_persistent_state = state
            self._store_pending_secagg_state(state, logical_round)
            phase_ms = (time.perf_counter() - phase_t0) * 1000.0
            self._log_client_event(
                logical_round=logical_round,
                server_round=server_round,
                phase=phase,
                message=(
                    f"done peers={len(peer_ids)} outbound_kems={len(peer_kems)} "
                    f"pending_state=1 phase_ms={phase_ms:.1f}"
                ),
            )
            return [], len(self.y_client), {
                "secagg_peer_kems": peer_kems_blob,
                "secagg_peer_ids": peer_ids_blob,
                **_metric_bundle(
                    control_up=len(peer_kems_blob) + len(peer_ids_blob),
                    control_down=len(peer_keys_blob),
                    phase_ms=phase_ms,
                ),
            }

        if phase == "collect_shares":
            phase_t0 = time.perf_counter()
            state = (
                self._load_pending_secagg_state(logical_round)
                if bool(config.get("secagg_refresh_round", False))
                else self._load_committed_secagg_state()
            )
            if state is None:
                if _dropout_applies_in_phase(self.config, phase):
                    return self._dropout_result([], logical_round)
                raise RuntimeError(f"missing PQSecAgg state for client={self.cid} logical_round={logical_round}")
            state.prepare_next_round(round_id)
            inbound_peer_kems = _select_self_blob("secagg_inbound_peer_kems", "secagg_all_inbound_peer_kems")
            peer_ids = decode_int_list(_select_self_blob("secagg_peer_ids", "secagg_all_peer_ids"))
            self._log_client_event(
                logical_round=logical_round,
                server_round=server_round,
                phase=phase,
                message=(
                    f"start peer_ids={len(peer_ids)} "
                    f"inbound_kem_msgs={len(decode_indexed_blobs(inbound_peer_kems)) if isinstance(inbound_peer_kems, bytes) else 0}"
                ),
            )
            for peer_id, kem_ct in decode_indexed_blobs(inbound_peer_kems):
                state.accept_peer_kem_envelope(peer_id, kem_ct)
            state.build_shares()
            share_targets = sorted(int(pid) for pid in peer_ids if int(pid) != int(self.cid))
            self_shares = [
                (peer_id, state.export_encrypted_self_share(peer_id))
                for peer_id in share_targets
            ]
            recovery_shares = [
                (peer_id, state.export_encrypted_recovery_share(peer_id))
                for peer_id in share_targets
            ]
            self_shares_blob = encode_indexed_blobs(self_shares)
            recovery_shares_blob = encode_indexed_blobs(recovery_shares)
            self._secagg_round_states[logical_round] = state
            self._secagg_persistent_state = state
            if bool(config.get("secagg_refresh_round", False)):
                self._store_pending_secagg_state(state, logical_round)
            else:
                self._store_committed_secagg_state(state)
            phase_ms = (time.perf_counter() - phase_t0) * 1000.0
            self._log_client_event(
                logical_round=logical_round,
                server_round=server_round,
                phase=phase,
                message=(
                    f"done share_targets={len(share_targets)} "
                    f"self_share_bytes={len(self_shares_blob)} recovery_share_bytes={len(recovery_shares_blob)} "
                    f"state_local=1 phase_ms={phase_ms:.1f}"
                ),
            )
            return [], len(self.y_client), {
                "secagg_self_shares": self_shares_blob,
                "secagg_recovery_shares": recovery_shares_blob,
                **_metric_bundle(
                    control_up=len(self_shares_blob) + len(recovery_shares_blob),
                    control_down=len(inbound_peer_kems) if isinstance(inbound_peer_kems, bytes) else 0,
                    phase_ms=phase_ms,
                ),
            }

        if phase == "collect_reveals":
            phase_t0 = time.perf_counter()
            state = (
                self._load_pending_secagg_state(logical_round)
                if bool(config.get("secagg_refresh_round", False))
                else self._load_committed_secagg_state()
            )
            if state is None:
                if _dropout_applies_in_phase(self.config, phase):
                    return self._dropout_result([], logical_round)
                raise RuntimeError(f"missing PQSecAgg state for client={self.cid} logical_round={logical_round}")
            self_targets_blob = config.get("secagg_self_reveal_targets", b"")
            recovery_targets_blob = config.get("secagg_recovery_reveal_targets", b"")
            server_box_pk = config.get("secagg_server_box_pk", b"")
            if not isinstance(server_box_pk, bytes) or len(server_box_pk) != SECAGG_BOX_PK_LEN:
                raise RuntimeError("missing authenticated server reveal ML-KEM public key")
            peer_ids = {int(pid) for pid in decode_int_list(_select_self_blob("secagg_peer_ids", "secagg_all_peer_ids"))}
            self._log_client_event(
                logical_round=logical_round,
                server_round=server_round,
                phase=phase,
                message=(
                    f"start self_targets={len(decode_int_list(self_targets_blob)) if isinstance(self_targets_blob, bytes) else 0} "
                    f"recovery_targets={len(decode_int_list(recovery_targets_blob)) if isinstance(recovery_targets_blob, bytes) else 0}"
                ),
            )
            self_reveals = [
                (target_id, state.make_self_reveal_envelope(target_id, server_box_pk))
                for target_id in decode_int_list(self_targets_blob)
                if int(target_id) == int(self.cid) or int(target_id) in peer_ids
            ]
            recovery_reveals = [
                (target_id, state.make_recovery_reveal_envelope(target_id, server_box_pk))
                for target_id in decode_int_list(recovery_targets_blob)
                if int(target_id) == int(self.cid) or int(target_id) in peer_ids
            ]
            self_reveals_blob = encode_indexed_blobs(self_reveals)
            recovery_reveals_blob = encode_indexed_blobs(recovery_reveals)
            self._secagg_round_states[logical_round] = state
            self._secagg_persistent_state = state
            if bool(config.get("secagg_refresh_round", False)):
                self._store_pending_secagg_state(state, logical_round)
            else:
                self._store_committed_secagg_state(state)
            phase_ms = (time.perf_counter() - phase_t0) * 1000.0
            self._log_client_event(
                logical_round=logical_round,
                server_round=server_round,
                phase=phase,
                message=(
                    f"done self_reveals={len(self_reveals)} recovery_reveals={len(recovery_reveals)} "
                    f"state_local=1 phase_ms={phase_ms:.1f}"
                ),
            )
            return [], len(self.y_client), {
                "secagg_self_reveals": self_reveals_blob,
                "secagg_recovery_reveals": recovery_reveals_blob,
                **_metric_bundle(
                    control_up=len(self_reveals_blob) + len(recovery_reveals_blob),
                    control_down=(
                        (len(self_targets_blob) if isinstance(self_targets_blob, bytes) else 0)
                        + (len(recovery_targets_blob) if isinstance(recovery_targets_blob, bytes) else 0)
                    ),
                    phase_ms=phase_ms,
                ),
            }

        if phase != "masked_fit":
            raise RuntimeError(f"unknown PQSecAgg phase: {phase}")
        phase_t0 = time.perf_counter()
        state = (
            self._load_pending_secagg_state(logical_round)
            if bool(config.get("secagg_refresh_round", False))
            else self._load_committed_secagg_state()
        )
        if state is None:
            if _dropout_applies_in_phase(self.config, phase):
                return self._dropout_result([], logical_round)
            raise RuntimeError(f"missing PQSecAgg state for client={self.cid} logical_round={logical_round}")
        inbound_self_shares = _select_self_blob("secagg_inbound_self_shares", "secagg_all_inbound_self_shares")
        inbound_recovery_shares = _select_self_blob(
            "secagg_inbound_recovery_shares", "secagg_all_inbound_recovery_shares"
        )
        self._log_client_event(
            logical_round=logical_round,
            server_round=server_round,
            phase=phase,
            message=(
                f"start inbound_self_shares={len(decode_indexed_blobs(inbound_self_shares)) if isinstance(inbound_self_shares, bytes) else 0} "
                f"inbound_recovery_shares={len(decode_indexed_blobs(inbound_recovery_shares)) if isinstance(inbound_recovery_shares, bytes) else 0}"
            ),
        )
        rss_before = process_memory_snapshot()
        secagg_t0 = time.perf_counter()
        for owner_id, share_data in decode_indexed_blobs(inbound_self_shares):
            state.install_encrypted_self_share(owner_id, share_data)
        for owner_id, share_data in decode_indexed_blobs(inbound_recovery_shares):
            state.install_encrypted_recovery_share(owner_id, share_data)
        host_secagg_s = time.perf_counter() - secagg_t0

        set_model_parameters(self.model, parameters)
        x_fit, y_fit = ensure_min_samples_per_present_class(
            x_client=self.x_client,
            y_client=self.y_client,
            min_count=2,
            random_state=int(self.config.get("training_seed", self.config.get("random_state", 42))) + int(self.cid),
        )

        class_weights = None
        if not bool(self.config["no_class_weights"]):
            class_weights = compute_client_class_weights(
                y_client=y_fit,
                num_classes=self.num_classes,
                power=float(self.config["class_weight_power"]),
                clip_max=self.config["class_weight_clip_max"],
            )

        train_t0 = time.perf_counter()
        fit_summary = self.model.fit(x_fit, y_fit, class_weights=class_weights)
        host_training_s = time.perf_counter() - train_t0
        updated_params = get_model_parameters(self.model)

        total_examples = int(config.get("secagg_total_examples", max(len(self.y_client), 1)))
        scale = float(len(self.y_client) / max(total_examples, 1))
        serialization_t0 = time.perf_counter()
        scaled_params = [np.asarray(p, dtype=np.float32) * scale for p in updated_params]
        flat, shapes = flatten_parameters(scaled_params)
        host_serialization_s = time.perf_counter() - serialization_t0
        mask_t0 = time.perf_counter()
        masked_flat = state.mask_update(flat, int(config.get("secagg_active_bits", 0)))
        host_mask_s = time.perf_counter() - mask_t0
        serialization_t1 = time.perf_counter()
        masked_params = unflatten_parameters(masked_flat, shapes)
        host_serialization_s += time.perf_counter() - serialization_t1
        rss_after = process_memory_snapshot()

        resource_metrics: dict[str, Any] = {}
        if heterogeneity_on and self.profile is not None:
            resource_metrics = self._resource_metric_bundle(
                phase=phase,
                parameters=masked_params,
                host_local_training_compute_s=host_training_s,
                host_secagg_compute_s=host_secagg_s,
                host_mask_compute_s=host_mask_s,
                host_serialization_s=host_serialization_s,
                host_rss_before_mb=rss_before.rss_mb,
                host_rss_after_mb=rss_after.rss_mb,
                downlink_bytes=(
                    self._param_bytes(parameters)
                    + (len(inbound_self_shares) if isinstance(inbound_self_shares, bytes) else 0)
                    + (len(inbound_recovery_shares) if isinstance(inbound_recovery_shares, bytes) else 0)
                ),
            )
            if bool(self.config.get("inject_wallclock_delay", False)):
                time.sleep(min(float(resource_metrics.get("modeled_phase_time_s", 0.0)) / 1000.0, 0.5))

        self._secagg_round_states[logical_round] = state
        self._secagg_persistent_state = state
        if bool(config.get("secagg_refresh_round", False)):
            self._store_pending_secagg_state(state, logical_round)
        else:
            self._store_committed_secagg_state(state)
        phase_ms = (time.perf_counter() - phase_t0) * 1000.0
        self._log_client_event(
            logical_round=logical_round,
            server_round=server_round,
            phase=phase,
            message=(
                f"done trained_examples={len(y_fit)} masked_param_bytes={self._param_bytes(masked_params)} "
                f"weight_scale={scale:.6f} phase_ms={phase_ms:.1f}"
            ),
        )
        return masked_params, len(y_fit), {
            "best_val_loss": float(fit_summary["best_val_loss"]),
            "best_epoch": float(fit_summary["best_epoch"]),
            **_metric_bundle(
                control_down=(
                    (len(inbound_self_shares) if isinstance(inbound_self_shares, bytes) else 0)
                    + (len(inbound_recovery_shares) if isinstance(inbound_recovery_shares, bytes) else 0)
                ),
                phase_ms=phase_ms,
            ),
            **resource_metrics,
        }

    def evaluate(self, parameters: list[np.ndarray], _config: dict[str, Any]):
        set_model_parameters(self.model, parameters)
        eval_result = self.model.evaluate(self.x_client, self.y_client)
        pred = self.model.predict(self.x_client)
        return (
            float(eval_result["loss"]),
            len(self.y_client),
            {
                "accuracy": float(accuracy_score(self.y_client, pred)),
                "f1_macro": float(f1_score(self.y_client, pred, average="macro", zero_division=0)),
                "precision_macro": float(precision_score(self.y_client, pred, average="macro", zero_division=0)),
                "recall_macro": float(recall_score(self.y_client, pred, average="macro", zero_division=0)),
            },
        )
