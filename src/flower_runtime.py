from __future__ import annotations

import base64
import os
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
    encode_control_signable,
    encode_arrays,
    encode_int_list,
    encode_indexed_blobs,
)
from src.device_profiles import DeviceProfile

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
    return fields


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
    ):
        self.cid = cid
        self.x_client = x_client
        self.y_client = y_client
        self.num_classes = num_classes
        self.config = config
        self.profile = device_profile
        self._input_dim = input_dim
        self._rng = np.random.default_rng(int(config.get("random_state", 42)) + cid)

        # Cap batch size to what fits in device RAM (if profile present)
        effective_cfg = dict(config)
        if device_profile is not None and bool(config.get("device_heterogeneity", True)):
            effective_cfg["batch_size"] = device_profile.max_batch_size(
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

    def get_parameters(self, config: dict[str, Any]) -> list[np.ndarray]:
        return get_model_parameters(self.model)

    def _param_bytes(self, parameters: list[np.ndarray]) -> int:
        return sum(a.nbytes for a in parameters)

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
                random_state=int(self.config.get("random_state", 42)),
                dropout_prob=float(self.profile.dropout_prob),
            )
        ):
            self._log_client_event(
                logical_round=logical_round,
                server_round=server_round,
                phase="dropout",
                message="unavailable_this_round=1",
            )
            return self._dropout_result(parameters, logical_round)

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
            random_state=int(self.config.get("random_state", 42)) + int(self.cid),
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

        fit_summary = self.model.fit(
            x_fit,
            y_fit,
            class_weights=class_weights,
            fedprox_mu=fedprox_mu,
            scaffold_correction=scaffold_correction,
        )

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
        resource_metrics: dict[str, Any] = {}
        if heterogeneity_on and self.profile is not None:
            param_bytes = self._param_bytes(updated_params)
            compute_s = self.profile.simulated_compute_time(
                num_epochs=int(self.config.get("local_epochs", 1)),
                num_samples=len(y_fit),
            )
            upload_s = self.profile.simulated_upload_time(param_bytes)
            energy_mj = self.profile.energy_consumed_mj(compute_s, upload_s)
            # Sleep to make wall-clock timing realistic in benchmarks.
            # Scale down by 1000× so it doesn't block the simulation loop.
            time.sleep(min((compute_s + upload_s) / 1000.0, 0.5))
            resource_metrics = {
                "device_profile": float(list(["ultra_low", "low", "medium", "high", "edge_server"]).index(self.profile.name)),
                "simulated_compute_s": round(compute_s, 4),
                "simulated_upload_s": round(upload_s, 4),
                "simulated_total_delay_s": round(compute_s + upload_s, 4),
                "energy_mj": round(energy_mj, 4),
                "effective_batch_size": float(self.model.batch_size),
            }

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
        server_auth_sig = config.get("secagg_server_auth_sig", b"")
        if verify_message is not None and isinstance(server_auth_sig, bytes) and server_auth_sig:
            server_auth_pk_b64 = os.environ.get("SECAGG_SERVER_AUTH_PK_B64", "").strip()
            if not server_auth_pk_b64:
                raise RuntimeError("missing pinned server auth public key")
            try:
                server_auth_pk = base64.b64decode(server_auth_pk_b64, validate=True)
            except Exception as exc:
                raise RuntimeError(f"invalid pinned server auth public key: {exc}") from exc
            signable = encode_control_signable(
                phase=phase,
                logical_round=logical_round,
                client_id=0,
                fields=_server_control_fields_from_config(config),
            )
            if not verify_message(signable, server_auth_sig, server_auth_pk):
                raise RuntimeError(
                    f"server auth verification failed for client={self.cid} logical_round={logical_round} phase={phase}"
                )
        if bool(config.get("secagg_skip", False)):
            self._log_client_event(
                logical_round=logical_round,
                server_round=server_round,
                phase=phase,
                message="skipped_by_server=1",
            )
            return parameters, len(self.y_client), {"client_id": float(self.cid)}

        def _select_self_blob(single_key: str, all_key: str) -> bytes:
            all_blob = config.get(all_key, b"")
            if isinstance(all_blob, bytes) and all_blob:
                for target_id, payload in decode_indexed_blobs(all_blob):
                    if int(target_id) == int(self.cid):
                        return bytes(payload)
            blob = config.get(single_key, b"")
            return bytes(blob) if isinstance(blob, bytes) else b""

        state_blob = _select_self_blob("secagg_client_state", "secagg_all_client_states")
        identity_blob = config.get("secagg_identity", b"")
        imported_state_from_blob = False
        state = None
        if isinstance(state_blob, bytes) and state_blob:
            state = SecAggClientState.import_state(state_blob)
            imported_state_from_blob = True
            self._secagg_round_states[logical_round] = state
            self._secagg_persistent_state = state
        if state is None:
            state = self._secagg_round_states.get(logical_round)
        if state is None:
            state = self._secagg_persistent_state

        def _metric_bundle(
            *,
            control_up: int = 0,
            control_down: int = 0,
            state_up: int = 0,
            state_down: int = 0,
            key_reused: bool = False,
            phase_ms: float = 0.0,
        ) -> dict[str, Any]:
            return {
                "client_id": float(self.cid),
                "secagg_phase": phase,
                "secagg_control_uplink_bytes": float(control_up),
                "secagg_control_downlink_bytes": float(control_down),
                "secagg_state_uplink_bytes": float(state_up),
                "secagg_state_downlink_bytes": float(state_down),
                "secagg_key_reused": bool(key_reused),
                "secagg_phase_client_ms": float(phase_ms),
            }

        if phase == "collect_keys":
            phase_t0 = time.perf_counter()
            update_len = sum(int(np.prod(p.shape)) for p in parameters)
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
                    identity_data=identity_blob,
                )
                if reused_identity
                else SecAggClientState(
                    client_id=int(self.cid),
                    n_clients=int(self.config["num_clients"]),
                    update_len=update_len,
                    round_id=round_id,
                )
            )
            self._secagg_round_states[logical_round] = state
            self._secagg_persistent_state = state
            sign_pk, box_pk = state.get_public_keys()
            identity_out = identity_blob if reused_identity else state.export_identity()
            state_out = state.export_state()
            phase_ms = (time.perf_counter() - phase_t0) * 1000.0
            self._log_client_event(
                logical_round=logical_round,
                server_round=server_round,
                phase=phase,
                message=(
                    f"done sign_pk={len(sign_pk)} box_pk={len(box_pk)} "
                    f"identity_bytes={len(identity_out)} phase_ms={phase_ms:.1f}"
                ),
            )
            return parameters, len(self.y_client), {
                "secagg_sign_pk": sign_pk,
                "secagg_box_pk": box_pk,
                "secagg_identity": identity_out,
                "secagg_client_state": state_out,
                **_metric_bundle(
                    control_up=len(sign_pk) + len(box_pk),
                    control_down=len(identity_blob) if isinstance(identity_blob, bytes) else 0,
                    state_up=len(state_out),
                    key_reused=reused_identity,
                    phase_ms=phase_ms,
                ),
            }

        if state is None:
            if phase == "collect_kems" and isinstance(identity_blob, bytes) and bool(identity_blob):
                update_len = sum(int(np.prod(p.shape)) for p in parameters)
                state = SecAggClientState.from_identity(
                    client_id=int(self.cid),
                    n_clients=int(self.config["num_clients"]),
                    update_len=update_len,
                    round_id=round_id,
                    identity_data=identity_blob,
                )
                self._secagg_round_states[logical_round] = state
                self._secagg_persistent_state = state
            elif _dropout_applies_in_phase(self.config, phase):
                return self._dropout_result(parameters, logical_round)
            else:
                raise RuntimeError(f"missing PQSecAgg state for client={self.cid} logical_round={logical_round}")

        if phase == "collect_kems":
            phase_t0 = time.perf_counter()
            peer_keys_blob = config.get("secagg_peer_public_keys", b"")
            peer_ids: list[int] = []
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
                    peer_kems.append((peer_id, state.make_peer_kem_ciphertext(peer_id)))
                except RuntimeError:
                    if _dropout_applies_in_phase(self.config, phase):
                        continue
                    raise

            peer_kems_blob = encode_indexed_blobs(peer_kems)
            peer_ids_blob = encode_int_list(sorted(peer_ids))
            self._secagg_round_states[logical_round] = state
            self._secagg_persistent_state = state
            state_out = state.export_state()
            phase_ms = (time.perf_counter() - phase_t0) * 1000.0
            self._log_client_event(
                logical_round=logical_round,
                server_round=server_round,
                phase=phase,
                message=(
                    f"done peers={len(peer_ids)} outbound_kems={len(peer_kems)} "
                    f"state_bytes={len(state_out)} phase_ms={phase_ms:.1f}"
                ),
            )
            return parameters, len(self.y_client), {
                "secagg_peer_kems": peer_kems_blob,
                "secagg_peer_ids": peer_ids_blob,
                "secagg_client_state": state_out,
                **_metric_bundle(
                    control_up=len(peer_kems_blob) + len(peer_ids_blob),
                    control_down=len(peer_keys_blob),
                    state_up=len(state_out),
                    state_down=len(state_blob) if imported_state_from_blob and isinstance(state_blob, bytes) else 0,
                    phase_ms=phase_ms,
                ),
            }

        if phase == "collect_shares":
            phase_t0 = time.perf_counter()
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
                state.accept_peer_kem_ciphertext(peer_id, kem_ct)
            state.build_shares()
            share_targets = sorted({int(self.cid), *[int(pid) for pid in peer_ids]})
            self_shares = [
                (peer_id, state.export_self_share(peer_id))
                for peer_id in share_targets
            ]
            recovery_shares = [
                (peer_id, state.export_recovery_share(peer_id))
                for peer_id in share_targets
            ]
            self_shares_blob = encode_indexed_blobs(self_shares)
            recovery_shares_blob = encode_indexed_blobs(recovery_shares)
            self._secagg_round_states[logical_round] = state
            self._secagg_persistent_state = state
            state_out = state.export_state()
            phase_ms = (time.perf_counter() - phase_t0) * 1000.0
            self._log_client_event(
                logical_round=logical_round,
                server_round=server_round,
                phase=phase,
                message=(
                    f"done share_targets={len(share_targets)} "
                    f"self_share_bytes={len(self_shares_blob)} recovery_share_bytes={len(recovery_shares_blob)} "
                    f"state_bytes={len(state_out)} phase_ms={phase_ms:.1f}"
                ),
            )
            return parameters, len(self.y_client), {
                "secagg_self_shares": self_shares_blob,
                "secagg_recovery_shares": recovery_shares_blob,
                "secagg_client_state": state_out,
                **_metric_bundle(
                    control_up=len(self_shares_blob) + len(recovery_shares_blob),
                    control_down=len(inbound_peer_kems) if isinstance(inbound_peer_kems, bytes) else 0,
                    state_up=len(state_out),
                    state_down=len(state_blob) if imported_state_from_blob and isinstance(state_blob, bytes) else 0,
                    phase_ms=phase_ms,
                ),
            }

        if phase == "collect_reveals":
            phase_t0 = time.perf_counter()
            self_targets_blob = config.get("secagg_self_reveal_targets", b"")
            recovery_targets_blob = config.get("secagg_recovery_reveal_targets", b"")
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
                (target_id, state.export_self_share(target_id))
                for target_id in decode_int_list(self_targets_blob)
                if int(target_id) == int(self.cid) or int(target_id) in peer_ids
            ]
            recovery_reveals = [
                (target_id, state.export_recovery_share(target_id))
                for target_id in decode_int_list(recovery_targets_blob)
                if int(target_id) == int(self.cid) or int(target_id) in peer_ids
            ]
            self_reveals_blob = encode_indexed_blobs(self_reveals)
            recovery_reveals_blob = encode_indexed_blobs(recovery_reveals)
            self._secagg_round_states[logical_round] = state
            self._secagg_persistent_state = state
            state_out = state.export_state()
            phase_ms = (time.perf_counter() - phase_t0) * 1000.0
            self._log_client_event(
                logical_round=logical_round,
                server_round=server_round,
                phase=phase,
                message=(
                    f"done self_reveals={len(self_reveals)} recovery_reveals={len(recovery_reveals)} "
                    f"state_bytes={len(state_out)} phase_ms={phase_ms:.1f}"
                ),
            )
            return parameters, len(self.y_client), {
                "secagg_self_reveals": self_reveals_blob,
                "secagg_recovery_reveals": recovery_reveals_blob,
                "secagg_client_state": state_out,
                **_metric_bundle(
                    control_up=len(self_reveals_blob) + len(recovery_reveals_blob),
                    control_down=(
                        (len(self_targets_blob) if isinstance(self_targets_blob, bytes) else 0)
                        + (len(recovery_targets_blob) if isinstance(recovery_targets_blob, bytes) else 0)
                    ),
                    state_up=len(state_out),
                    state_down=len(state_blob) if isinstance(state_blob, bytes) else 0,
                    phase_ms=phase_ms,
                ),
            }

        if phase != "masked_fit":
            raise RuntimeError(f"unknown PQSecAgg phase: {phase}")
        phase_t0 = time.perf_counter()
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
        for owner_id, share_data in decode_indexed_blobs(inbound_self_shares):
            state.install_self_share(owner_id, share_data)
        for owner_id, share_data in decode_indexed_blobs(inbound_recovery_shares):
            state.install_recovery_share(owner_id, share_data)

        set_model_parameters(self.model, parameters)
        x_fit, y_fit = ensure_min_samples_per_present_class(
            x_client=self.x_client,
            y_client=self.y_client,
            min_count=2,
            random_state=int(self.config.get("random_state", 42)) + int(self.cid),
        )

        class_weights = None
        if not bool(self.config["no_class_weights"]):
            class_weights = compute_client_class_weights(
                y_client=y_fit,
                num_classes=self.num_classes,
                power=float(self.config["class_weight_power"]),
                clip_max=self.config["class_weight_clip_max"],
            )

        fit_summary = self.model.fit(x_fit, y_fit, class_weights=class_weights)
        updated_params = get_model_parameters(self.model)

        total_examples = int(config.get("secagg_total_examples", max(len(self.y_client), 1)))
        scale = float(len(self.y_client) / max(total_examples, 1))
        scaled_params = [np.asarray(p, dtype=np.float32) * scale for p in updated_params]
        flat, shapes = flatten_parameters(scaled_params)
        masked_flat = state.mask_update(flat, int(config.get("secagg_active_bits", 0)))
        masked_params = unflatten_parameters(masked_flat, shapes)

        resource_metrics: dict[str, Any] = {}
        if heterogeneity_on and self.profile is not None:
            param_bytes = self._param_bytes(masked_params)
            compute_s = self.profile.simulated_compute_time(
                num_epochs=int(self.config.get("local_epochs", 1)),
                num_samples=len(y_fit),
            )
            upload_s = self.profile.simulated_upload_time(param_bytes)
            energy_mj = self.profile.energy_consumed_mj(compute_s, upload_s)
            time.sleep(min((compute_s + upload_s) / 1000.0, 0.5))
            resource_metrics = {
                "device_profile": float(list(["ultra_low", "low", "medium", "high", "edge_server"]).index(self.profile.name)),
                "simulated_compute_s": round(compute_s, 4),
                "simulated_upload_s": round(upload_s, 4),
                "simulated_total_delay_s": round(compute_s + upload_s, 4),
                "energy_mj": round(energy_mj, 4),
                "effective_batch_size": float(self.model.batch_size),
            }

        self._secagg_round_states[logical_round] = state
        self._secagg_persistent_state = state
        state_out = state.export_state()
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
            "secagg_client_state": state_out,
            **_metric_bundle(
                control_down=(
                    (len(inbound_self_shares) if isinstance(inbound_self_shares, bytes) else 0)
                    + (len(inbound_recovery_shares) if isinstance(inbound_recovery_shares, bytes) else 0)
                ),
                state_up=len(state_out),
                state_down=len(state_blob) if imported_state_from_blob and isinstance(state_blob, bytes) else 0,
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
