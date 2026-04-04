from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import flwr as fl
import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from FL.utils.dataset import list_csv_files, sample_rows_from_files
from FL.utils.model import save_artifact
from FL.utils.preprocess import encode_labels, fit_transform_features, preprocess_sampled_dataframe
from FL import flower_runtime as rt


def load_config(config_path: str) -> dict[str, Any]:
	path = Path(config_path)
	if not path.exists():
		raise FileNotFoundError(f"Flower config file not found: {path}")
	with path.open("r", encoding="utf-8") as handle:
		loaded = json.load(handle)
	if not isinstance(loaded, dict):
		raise ValueError("Flower config must be a JSON object")
	return loaded


def default_run_log_path(artifact_path: str) -> str:
	stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
	artifact_stem = Path(artifact_path).stem
	return str(Path("./artifacts/logs") / f"{artifact_stem}_{stamp}.json")


def normalize_config(loaded: dict[str, Any], config_path: str) -> dict[str, Any]:
	defaults: dict[str, Any] = {
		"config": config_path,
		"model_type": "lstm",
		"dataset_dir": "./data/MERGED_CSV",
		"label_column": "Label",
		"label_mode": 8,
		"sample_size": 500000,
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
		"artifact_path": "./artifacts/fl_flower_lstm_fedavg_initial.joblib",
		"run_log_path": None,
		"fraction_fit": 1.0,
		"fraction_evaluate": 1.0,
		"device": "auto",
		"use_gpu": True,
		"gpu_id": 0,
		"num_cpus_per_client": 1,
		"num_gpus_per_client": 0.25,
		"disable_cudnn_for_lstm": True,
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
		cfg["run_log_path"] = default_run_log_path(str(cfg["artifact_path"]))
	if isinstance(cfg["drop_columns"], str):
		cfg["drop_columns"] = [c.strip() for c in cfg["drop_columns"].split(",") if c.strip()]

	if str(cfg["device"]).lower() == "auto":
		if bool(cfg.get("use_gpu", True)) and torch.cuda.is_available():
			gpu_id = int(cfg.get("gpu_id", 0))
			cfg["device"] = f"cuda:{gpu_id}"
		else:
			cfg["device"] = "cpu"

	if str(cfg["device"]).lower().startswith("cuda") and not torch.cuda.is_available():
		print("[warn] CUDA device requested but not available. Falling back to CPU.", flush=True)
		cfg["device"] = "cpu"

	return cfg



def partition_device_group(
	x_train: np.ndarray,
	y_train: np.ndarray,
	num_clients: int,
	random_state: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
	rng = np.random.default_rng(random_state)
	client_indices: list[list[int]] = [[] for _ in range(num_clients)]

	for cls in np.unique(y_train):
		cls_idx = np.where(y_train == cls)[0]
		rng.shuffle(cls_idx)
		for client_id, split in enumerate(np.array_split(cls_idx, num_clients)):
			client_indices[client_id].extend(int(v) for v in split)

	partitions: list[tuple[np.ndarray, np.ndarray]] = []
	for client_id in range(num_clients):
		idx = np.asarray(client_indices[client_id], dtype=int)
		if len(idx) == 0:
			continue
		rng.shuffle(idx)
		partitions.append((x_train[idx], y_train[idx]))

	if len(partitions) < 2:
		raise ValueError("Not enough client partitions generated")
	return partitions


class TrackingFedAvg(fl.server.strategy.FedAvg):
	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)
		self.latest_parameters: fl.common.Parameters | None = None

	def aggregate_fit(self, server_round, results, failures):
		agg_parameters, agg_metrics = super().aggregate_fit(server_round, results, failures)
		if agg_parameters is not None:
			self.latest_parameters = agg_parameters
		return agg_parameters, agg_metrics


def run_flower_fedavg(config: dict[str, Any]) -> dict[str, Any]:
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

	if str(config["partition"]) != "device_group":
		raise ValueError("Only partition='device_group' is currently implemented")
	partitions = partition_device_group(
		x_train=x_train,
		y_train=y_train,
		num_clients=int(config["num_clients"]),
		random_state=int(config["random_state"]),
	)

	if len(partitions) != int(config["num_clients"]):
		raise ValueError("At least one client received no samples; reduce num_clients or increase sample_size")

	input_dim = int(x_train.shape[1])

	def client_fn(context: Any) -> fl.client.Client:
		idx = rt.resolve_client_index(context, int(config["num_clients"]))
		x_client, y_client = partitions[idx]
		return rt.TorchFlowerClient(
			cid=idx,
			x_client=x_client,
			y_client=y_client,
			input_dim=input_dim,
			num_classes=num_classes,
			config=config,
		).to_client()

	final_eval: dict[str, Any] = {}
	latest_global_ndarrays: list[np.ndarray] | None = None

	def evaluate_global(server_round: int, parameters: list[np.ndarray], cfg: dict[str, fl.common.Scalar]):
		nonlocal final_eval, latest_global_ndarrays
		latest_global_ndarrays = parameters
		global_model = rt.build_model(
			model_type=str(config["model_type"]),
			model_cfg=config,
			input_dim=input_dim,
			num_classes=num_classes,
		)
		rt.set_model_parameters(global_model, latest_global_ndarrays)
		eval_result = global_model.evaluate(x_test, y_test)
		pred = global_model.predict(x_test)
		metrics = {
			"accuracy": float(accuracy_score(y_test, pred)),
			"balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
			"f1_macro": float(f1_score(y_test, pred, average="macro", zero_division=0)),
		}
		final_eval = {
			"round": int(server_round),
			"test_loss": float(eval_result["loss"]),
			"test_accuracy_torch": float(eval_result["accuracy"]),
			**metrics,
		}
		print(
			f"[round {server_round:03d}/{int(config['num_rounds']):03d}] "
			f"acc={metrics['accuracy']:.4f} bal_acc={metrics['balanced_accuracy']:.4f} "
			f"f1_macro={metrics['f1_macro']:.4f} loss={eval_result['loss']:.6f}",
			flush=True,
		)
		return float(eval_result["loss"]), metrics

	strategy = TrackingFedAvg(
		fraction_fit=float(config["fraction_fit"]),
		fraction_evaluate=float(config["fraction_evaluate"]),
		min_fit_clients=int(config["num_clients"]),
		min_evaluate_clients=int(config["num_clients"]),
		min_available_clients=int(config["num_clients"]),
		evaluate_fn=evaluate_global,
	)

	print(
		f"Starting Flower simulation | model={config['model_type']} | rounds={config['num_rounds']} | "
		f"clients={config['num_clients']} | local_epochs={config['local_epochs']}",
		flush=True,
	)

	history = fl.simulation.start_simulation(
		client_fn=client_fn,
		num_clients=int(config["num_clients"]),
		config=fl.server.ServerConfig(num_rounds=int(config["num_rounds"])),
		strategy=strategy,
		client_resources={
			"num_cpus": float(config.get("num_cpus_per_client", 1)),
			"num_gpus": float(config.get("num_gpus_per_client", 0))
			if str(config.get("device", "cpu")).lower().startswith("cuda")
			else 0.0,
		},
	)

	if latest_global_ndarrays is None:
		raise RuntimeError("Flower simulation completed without global parameter updates")

	final_model = rt.build_model(
		model_type=str(config["model_type"]),
		model_cfg=config,
		input_dim=input_dim,
		num_classes=num_classes,
	)
	rt.set_model_parameters(final_model, latest_global_ndarrays)

	run_log_path = Path(str(config["run_log_path"]))
	run_log_path.parent.mkdir(parents=True, exist_ok=True)
	log_payload = {
		"timestamp": datetime.now().isoformat(timespec="seconds"),
		"config": config,
		"prep_stats": prep_stats,
		"num_classes": num_classes,
		"label_order": [str(c) for c in label_encoder.classes_],
		"distributed_loss": history.losses_distributed,
		"centralized_loss": history.losses_centralized,
		"distributed_metrics": history.metrics_distributed,
		"centralized_metrics": history.metrics_centralized,
		"final_metrics": final_eval,
	}
	run_log_path.write_text(json.dumps(log_payload, indent=2), encoding="utf-8")

	save_artifact(
		config["artifact_path"],
		{
			"model": final_model,
			"model_type": config["model_type"],
			"model_backend": "torch",
			"fl_framework": "flower",
			"fl_strategy": "fedavg",
			"scaler": scaler,
			"label_encoder": label_encoder,
			"feature_columns": feature_columns,
			"label_column": config["label_column"],
			"label_mode": config["label_mode"],
			"torch_training": final_model.to_artifact(),
			"fl_config": config,
			"metrics": final_eval,
			"run_log_path": str(run_log_path.resolve()),
		},
	)

	return final_eval


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Flower FedAvg workflow for CICIoT")
	parser.add_argument("--config", default="./FL/fl_config_flower_initial.json", help="Path to Flower FL config JSON")
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	loaded = load_config(args.config)
	config = normalize_config(loaded, config_path=args.config)
	final_metrics = run_flower_fedavg(config)
	print(
		f"Final metrics | acc={final_metrics['accuracy']:.4f} | "
		f"bal_acc={final_metrics['balanced_accuracy']:.4f} | f1_macro={final_metrics['f1_macro']:.4f}",
		flush=True,
	)


if __name__ == "__main__":
	main()
