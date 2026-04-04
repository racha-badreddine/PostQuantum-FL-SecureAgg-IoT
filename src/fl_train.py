from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from ..FL.utils.dataset import list_csv_files, sample_rows_from_files
from ..FL.utils.model import build_cnn_model, build_lstm_model, build_mlp_model, save_artifact
from ..FL.utils.preprocess import encode_labels, fit_transform_features, preprocess_sampled_dataframe


@dataclass
class ClientDataset:
	client_id: int
	x: np.ndarray
	y: np.ndarray


class FedAvgError(Exception):
	pass


def load_fl_config(config_path: str) -> dict[str, Any]:
	path = Path(config_path)
	if not path.exists():
		raise FileNotFoundError(f"FL config file not found: {path}")
	with path.open("r", encoding="utf-8") as handle:
		loaded = json.load(handle)
	if not isinstance(loaded, dict):
		raise ValueError("FL config must be a JSON object")
	return loaded


def build_model(model_type: str, model_cfg: dict[str, Any], input_dim: int, num_classes: int):
	common = {
		"input_dim": input_dim,
		"num_classes": num_classes,
		"random_state": int(model_cfg["random_state"]),
		"dropout": float(model_cfg["dropout"]),
		"max_iter": int(model_cfg["local_epochs"]),
		"batch_size": int(model_cfg["batch_size"]),
		"learning_rate_init": float(model_cfg["learning_rate"]),
		"weight_decay": float(model_cfg["weight_decay"]),
		"optimizer_name": str(model_cfg["optimizer"]),
		"scheduler_name": str(model_cfg["scheduler"]),
		"scheduler_t_max": model_cfg["scheduler_t_max"],
		"scheduler_patience": int(model_cfg["scheduler_patience"]),
		"scheduler_factor": float(model_cfg["scheduler_factor"]),
		"min_learning_rate": float(model_cfg["min_learning_rate"]),
		"label_smoothing": float(model_cfg["label_smoothing"]),
		"grad_clip_norm": float(model_cfg["grad_clip_norm"]),
		"verbose": False,
		"log_every": max(1, int(model_cfg["log_every"])),
	}
	if model_type == "cnn":
		return build_cnn_model(
			conv_channels=tuple(int(v) for v in model_cfg["cnn_channels"]),
			head_hidden_dims=tuple(int(v) for v in model_cfg["hidden_layer_sizes"]),
			kernel_size=int(model_cfg["cnn_kernel_size"]),
			stride=int(model_cfg["cnn_stride"]),
			use_batch_norm=bool(model_cfg["use_batch_norm"]),
			**common,
		)
	if model_type == "lstm":
		return build_lstm_model(**common)
	if model_type == "mlp":
		return build_mlp_model(
			hidden_layer_sizes=tuple(int(v) for v in model_cfg["hidden_layer_sizes"]),
			use_batch_norm=bool(model_cfg["use_batch_norm"]),
			**common,
		)
	raise ValueError("model_type must be one of: mlp, cnn, lstm")


def state_dict_to_cpu(model) -> dict[str, torch.Tensor]:
	return {k: v.detach().cpu().clone() for k, v in model.model.state_dict().items()}


def load_state_dict(model, state: dict[str, torch.Tensor]) -> None:
	model.model.load_state_dict(state, strict=True)
	model.model.to(model.device)
	model.is_fitted = True


def fedavg_aggregate(weighted_states: list[tuple[dict[str, torch.Tensor], int]]) -> dict[str, torch.Tensor]:
	if not weighted_states:
		raise FedAvgError("No client states provided for aggregation")
	total_samples = sum(samples for _, samples in weighted_states)
	if total_samples <= 0:
		raise FedAvgError("Total client sample size must be > 0")

	agg_state: dict[str, torch.Tensor] = {}
	for key in weighted_states[0][0].keys():
		accum = None
		for state, sample_count in weighted_states:
			weight = sample_count / total_samples
			contrib = state[key].float() * weight
			accum = contrib if accum is None else accum + contrib
		agg_state[key] = accum
	return agg_state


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


def partition_clients(
	x_train: np.ndarray,
	y_train: np.ndarray,
	num_clients: int,
	random_state: int,
	partition: str,
) -> list[ClientDataset]:
	if num_clients <= 1:
		raise ValueError("num_clients must be > 1")
	if partition != "device_group":
		raise ValueError("Only partition='device_group' is currently implemented")

	rng = np.random.default_rng(random_state)
	indices = np.arange(len(y_train))
	rng.shuffle(indices)
	splits = np.array_split(indices, num_clients)

	clients: list[ClientDataset] = []
	for client_id, idx in enumerate(splits):
		if len(idx) == 0:
			continue
		clients.append(ClientDataset(client_id=client_id, x=x_train[idx], y=y_train[idx]))

	if len(clients) < 2:
		raise FedAvgError("Not enough client data after partitioning")
	return clients


def default_run_log_path(artifact_path: str) -> Path:
	stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
	artifact_stem = Path(artifact_path).stem
	return Path("./artifacts/logs") / f"{artifact_stem}_{stamp}.json"


def train_fedavg(config: dict[str, Any]) -> dict[str, Any]:
	files = list_csv_files(config["dataset_dir"])
	sampled_df = sample_rows_from_files(files, sample_size=int(config["sample_size"]), random_state=int(config["random_state"]))

	x, y, feature_columns, prep_stats = preprocess_sampled_dataframe(
		sampled_df,
		label_column=str(config["label_column"]),
		label_mode=int(config["label_mode"]),
		drop_columns=list(config["drop_columns"]),
	)

	x_train_df, x_test_df, y_train_raw, y_test_raw = train_test_split(
		x,
		y,
		test_size=float(config["test_size"]),
		random_state=int(config["random_state"]),
		stratify=y,
	)
	x_train, x_test, scaler = fit_transform_features(x_train_df, x_test_df)
	y_train, y_test, label_encoder = encode_labels(y_train_raw, y_test_raw)
	num_classes = int(len(label_encoder.classes_))

	clients = partition_clients(
		x_train=x_train,
		y_train=y_train,
		num_clients=int(config["num_clients"]),
		random_state=int(config["random_state"]),
		partition=str(config["partition"]),
	)

	model = build_model(
		model_type=str(config["model_type"]),
		model_cfg=config,
		input_dim=x_train.shape[1],
		num_classes=num_classes,
	)
	global_state = state_dict_to_cpu(model)

	round_history: list[dict[str, Any]] = []
	for round_idx in range(1, int(config["num_rounds"]) + 1):
		weighted_states: list[tuple[dict[str, torch.Tensor], int]] = []
		client_stats: list[dict[str, Any]] = []

		for client in clients:
			client_model = build_model(
				model_type=str(config["model_type"]),
				model_cfg=config,
				input_dim=x_train.shape[1],
				num_classes=num_classes,
			)
			load_state_dict(client_model, global_state)

			class_weights = None
			if not bool(config["no_class_weights"]):
				class_weights = compute_client_class_weights(
					y_client=client.y,
					num_classes=num_classes,
					power=float(config["class_weight_power"]),
					clip_max=config["class_weight_clip_max"],
				)

			fit_summary = client_model.fit(client.x, client.y, class_weights=class_weights)
			client_state = state_dict_to_cpu(client_model)
			weighted_states.append((client_state, len(client.y)))
			client_stats.append(
				{
					"client_id": client.client_id,
					"samples": int(len(client.y)),
					"best_val_loss": float(fit_summary["best_val_loss"]),
					"best_epoch": int(fit_summary["best_epoch"]),
				}
			)

		global_state = fedavg_aggregate(weighted_states)
		load_state_dict(model, global_state)
		test_eval = model.evaluate(x_test, y_test)
		y_pred = model.predict(x_test)

		round_metrics = {
			"round": round_idx,
			"test_loss": float(test_eval["loss"]),
			"test_accuracy_torch": float(test_eval["accuracy"]),
			"accuracy": float(accuracy_score(y_test, y_pred)),
			"balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
			"f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
			"clients": client_stats,
		}
		round_history.append(round_metrics)
		print(
			f"[round {round_idx:03d}/{int(config['num_rounds']):03d}] "
			f"acc={round_metrics['accuracy']:.4f} "
			f"bal_acc={round_metrics['balanced_accuracy']:.4f} "
			f"f1_macro={round_metrics['f1_macro']:.4f} "
			f"loss={round_metrics['test_loss']:.6f}",
			flush=True,
		)

	final_metrics = round_history[-1]
	run_log_path = Path(config["run_log_path"])
	run_log_path.parent.mkdir(parents=True, exist_ok=True)

	log_payload = {
		"timestamp": datetime.now().isoformat(timespec="seconds"),
		"config": config,
		"prep_stats": prep_stats,
		"num_classes": num_classes,
		"label_order": [str(c) for c in label_encoder.classes_],
		"round_history": round_history,
		"final_metrics": final_metrics,
	}
	run_log_path.write_text(json.dumps(log_payload, indent=2), encoding="utf-8")

	save_artifact(
		config["artifact_path"],
		{
			"model": model,
			"model_type": config["model_type"],
			"model_backend": "torch",
			"fl_strategy": "fedavg",
			"scaler": scaler,
			"label_encoder": label_encoder,
			"feature_columns": feature_columns,
			"label_column": config["label_column"],
			"label_mode": config["label_mode"],
			"torch_training": model.to_artifact(),
			"fl_config": config,
			"fl_round_history": round_history,
			"metrics": final_metrics,
			"run_log_path": str(run_log_path.resolve()),
		},
	)
	return final_metrics


def normalize_config(loaded: dict[str, Any], config_path: str) -> dict[str, Any]:
	defaults: dict[str, Any] = {
		"config": config_path,
		"model_type": "lstm",
		"dataset_dir": "./data/MERGED_CSV",
		"label_column": "Label",
		"label_mode": 8,
		"sample_size": 300000,
		"test_size": 0.2,
		"random_state": 42,
		"drop_columns": [],
		"num_rounds": 50,
		"num_clients": 10,
		"local_epochs": 5,
		"batch_size": 128,
		"learning_rate": 1e-3,
		"weight_decay": 1e-4,
		"optimizer": "adam",
		"scheduler": "none",
		"scheduler_t_max": None,
		"scheduler_patience": 3,
		"scheduler_factor": 0.5,
		"min_learning_rate": 1e-6,
		"label_smoothing": 0.0,
		"aggregation": "fedavg",
		"partition": "device_group",
		"no_class_weights": False,
		"class_weight_power": 0.5,
		"class_weight_clip_max": 50.0,
		"hidden_layer_sizes": [128, 64],
		"cnn_channels": [64, 128, 256],
		"cnn_kernel_size": 5,
		"cnn_stride": 1,
		"dropout": 0.2,
		"use_batch_norm": True,
		"grad_clip_norm": 1.0,
		"log_every": 1,
		"artifact_path": "./artifacts/fl_lstm_fedavg_initial.joblib",
		"run_log_path": None,
	}

	cfg = {**defaults, **loaded}
	if cfg["aggregation"] != "fedavg":
		raise ValueError("Only aggregation='fedavg' is currently implemented")
	if int(cfg["num_rounds"]) <= 0:
		raise ValueError("num_rounds must be > 0")
	if int(cfg["num_clients"]) <= 1:
		raise ValueError("num_clients must be > 1")
	if int(cfg["local_epochs"]) <= 0:
		raise ValueError("local_epochs must be > 0")
	if float(cfg["test_size"]) <= 0 or float(cfg["test_size"]) >= 1:
		raise ValueError("test_size must be between 0 and 1")
	if cfg["run_log_path"] is None:
		cfg["run_log_path"] = str(default_run_log_path(str(cfg["artifact_path"])))
	if isinstance(cfg["drop_columns"], str):
		cfg["drop_columns"] = [c.strip() for c in cfg["drop_columns"].split(",") if c.strip()]
	return cfg


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Federated training simulator (FedAvg) for CICIoT")
	parser.add_argument("--config", default="./configs/fl_config_lstm_initial.json", help="Path to FL config JSON")
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	loaded = load_fl_config(args.config)
	config = normalize_config(loaded, config_path=args.config)
	print(
		f"Starting federated run | model={config['model_type']} | rounds={config['num_rounds']} | "
		f"clients={config['num_clients']} | local_epochs={config['local_epochs']}",
		flush=True,
	)
	final_metrics = train_fedavg(config)
	print(
		f"Final metrics | acc={final_metrics['accuracy']:.4f} | "
		f"bal_acc={final_metrics['balanced_accuracy']:.4f} | f1_macro={final_metrics['f1_macro']:.4f}",
		flush=True,
	)


if __name__ == "__main__":
	main()
