from __future__ import annotations

import time
from typing import Any

import flwr as fl
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight

from utils.model import TorchCNNClassifier, TorchLSTMClassifier, TorchMLPClassifier
from src.aggregation._serialization import decode_arrays, encode_arrays
from src.device_profiles import DeviceProfile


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

    def get_parameters(self, _config: dict[str, Any]) -> list[np.ndarray]:
        return get_model_parameters(self.model)

    def _param_bytes(self, parameters: list[np.ndarray]) -> int:
        return sum(a.nbytes for a in parameters)

    def fit(self, parameters: list[np.ndarray], config: dict[str, Any]):
        heterogeneity_on = bool(self.config.get("device_heterogeneity", True))

        # ── Device dropout simulation ─────────────────────────────────────
        if (
            heterogeneity_on
            and bool(self.config.get("simulate_dropout", False))
            and self.profile is not None
            and not self.profile.is_available(self._rng)
        ):
            raise RuntimeError(
                f"[client {self.cid} | {self.profile.name}] simulated dropout: device unavailable this round"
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
