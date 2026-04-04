from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
	accuracy_score,
	balanced_accuracy_score,
	cohen_kappa_score,
	confusion_matrix,
	f1_score,
	log_loss,
	matthews_corrcoef,
	precision_recall_fscore_support,
	precision_score,
	recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from ..FL.utils.dataset import list_csv_files, sample_rows_from_files
from ..FL.utils.model import build_cnn_model, build_lstm_model, build_mlp_model, save_artifact
from ..FL.utils.preprocess import encode_labels, fit_transform_features, preprocess_sampled_dataframe


def resolve_live_log_path(run_log_path: str) -> Path:
	run_path = Path(run_log_path)
	if run_path.suffix:
		return run_path.with_name(f"{run_path.stem}_live{run_path.suffix}")
	return run_path.with_name(f"{run_path.name}_live.log")


def train_and_evaluate(
	model_type: str,
	dataset_dir: str,
	label_column: str,
	label_mode: int,
	sample_size: int,
	test_size: float,
	random_state: int,
	drop_columns: list[str],
	use_class_weights: bool,
	hidden_layer_sizes: tuple[int, ...],
	dropout: float,
	max_iter: int,
	batch_size: int,
	learning_rate_init: float,
	weight_decay: float,
	optimizer_name: str,
	scheduler_name: str,
	scheduler_t_max: int | None,
	scheduler_patience: int,
	scheduler_factor: float,
	min_learning_rate: float,
	label_smoothing: float,
	grad_clip_norm: float,
	use_batch_norm: bool,
	verbose: bool,
	log_every: int,
	cnn_channels: tuple[int, ...],
	cnn_kernel_size: int,
	cnn_stride: int,
	class_weight_power: float,
	class_weight_clip_min: float | None,
	class_weight_clip_max: float | None,
	artifact_path: str,
	run_log_path: str,
	live_log_path: str,
	run_config: dict[str, Any],
) -> dict[str, Any]:
	if not 0 < test_size < 1:
		raise ValueError("test_size must be between 0 and 1")
	if sample_size <= 0:
		raise ValueError("sample_size must be > 0")

	files = list_csv_files(dataset_dir)
	sampled_df = sample_rows_from_files(files, sample_size=sample_size, random_state=random_state)

	x, y, feature_columns, prep_stats = preprocess_sampled_dataframe(
		sampled_df,
		label_column=label_column,
		label_mode=label_mode,
		drop_columns=drop_columns,
	)

	x_train, x_test, y_train, y_test = train_test_split(
		x,
		y,
		test_size=test_size,
		random_state=random_state,
		stratify=y,
	)

	x_train_scaled, x_test_scaled, scaler = fit_transform_features(x_train, x_test)
	y_train_enc, y_test_enc, label_encoder = encode_labels(y_train, y_test)
	class_values = np.unique(y_train_enc)
	class_weights = None
	if use_class_weights:
		raw_class_weights = compute_class_weight(
			class_weight="balanced",
			classes=class_values,
			y=y_train_enc,
		)
		class_weights = scale_class_weights(
			raw_class_weights,
			power=class_weight_power,
			clip_min=class_weight_clip_min,
			clip_max=class_weight_clip_max,
		)

	if model_type == "cnn":
		model = build_cnn_model(
			input_dim=x_train_scaled.shape[1],
			num_classes=len(label_encoder.classes_),
			random_state=random_state,
			conv_channels=cnn_channels,
			head_hidden_dims=hidden_layer_sizes,
			dropout=dropout,
			kernel_size=cnn_kernel_size,
			stride=cnn_stride,
			max_iter=max_iter,
			batch_size=batch_size,
			learning_rate_init=learning_rate_init,
			weight_decay=weight_decay,
			optimizer_name=optimizer_name,
			scheduler_name=scheduler_name,
			scheduler_t_max=scheduler_t_max,
			scheduler_patience=scheduler_patience,
			scheduler_factor=scheduler_factor,
			min_learning_rate=min_learning_rate,
			label_smoothing=label_smoothing,
			grad_clip_norm=grad_clip_norm,
			use_batch_norm=use_batch_norm,
			verbose=verbose,
			log_every=log_every,
		)
	elif model_type == "lstm":
		model = build_lstm_model(
			input_dim=x_train_scaled.shape[1],
			num_classes=len(label_encoder.classes_),
			random_state=random_state,
			dropout=dropout,
			max_iter=max_iter,
			batch_size=batch_size,
			learning_rate_init=learning_rate_init,
			weight_decay=weight_decay,
			optimizer_name=optimizer_name,
			scheduler_name=scheduler_name,
			scheduler_t_max=scheduler_t_max,
			scheduler_patience=scheduler_patience,
			scheduler_factor=scheduler_factor,
			min_learning_rate=min_learning_rate,
			label_smoothing=label_smoothing,
			grad_clip_norm=grad_clip_norm,
			verbose=verbose,
			log_every=log_every,
		)
	else:
		model = build_mlp_model(
			input_dim=x_train_scaled.shape[1],
			num_classes=len(label_encoder.classes_),
			random_state=random_state,
			hidden_layer_sizes=hidden_layer_sizes,
			dropout=dropout,
			max_iter=max_iter,
			batch_size=batch_size,
			learning_rate_init=learning_rate_init,
			weight_decay=weight_decay,
			optimizer_name=optimizer_name,
			scheduler_name=scheduler_name,
			scheduler_t_max=scheduler_t_max,
			scheduler_patience=scheduler_patience,
			scheduler_factor=scheduler_factor,
			min_learning_rate=min_learning_rate,
			label_smoothing=label_smoothing,
			grad_clip_norm=grad_clip_norm,
			use_batch_norm=use_batch_norm,
			verbose=verbose,
			log_every=log_every,
		)

	live_path_obj = Path(live_log_path)
	live_path_obj.parent.mkdir(parents=True, exist_ok=True)
	live_path_obj.write_text(
		"\n".join(
			[
				"=" * 88,
				f"Live training log started: {datetime.now().isoformat(timespec='seconds')}",
				f"Model type: {model_type}",
				f"Device: {model.device}",
				f"Dataset dir: {dataset_dir}",
				f"Run log path: {Path(run_log_path).resolve()}",
				"=" * 88,
			]
		)
		+ "\n",
		encoding="utf-8",
	)

	def append_live_log(line: str) -> None:
		with live_path_obj.open("a", encoding="utf-8") as handle:
			handle.write(line + "\n")

	fit_summary = model.fit(x_train_scaled, y_train_enc, class_weights=class_weights, live_log_fn=append_live_log)
	history = fit_summary.get("history", {})
	train_acc_hist = history.get("train_accuracy", [])
	val_acc_hist = history.get("val_accuracy", [])
	overfit_gap_last_epoch = None
	overfitting_warning = None
	if train_acc_hist and val_acc_hist:
		overfit_gap_last_epoch = float(train_acc_hist[-1] - val_acc_hist[-1])
		if overfit_gap_last_epoch > 0.10:
			overfitting_warning = (
				f"Potential overfitting detected: train/val accuracy gap={overfit_gap_last_epoch:.4f}"
			)
			append_live_log(f"[warn] {overfitting_warning}")
	test_eval = model.evaluate(x_test_scaled, y_test_enc, class_weights=class_weights)
	y_pred_enc = model.predict(x_test_scaled)
	y_proba = model.predict_proba(x_test_scaled)

	labels = np.arange(len(label_encoder.classes_))
	per_class_precision, per_class_recall, per_class_f1, per_class_support = precision_recall_fscore_support(
		y_test_enc,
		y_pred_enc,
		labels=labels,
		average=None,
		zero_division=0,
	)
	conf_matrix = confusion_matrix(y_test_enc, y_pred_enc, labels=labels)
	train_history = fit_summary.get("history", {})
	top2_accuracy = float(np.mean(np.any(np.argsort(y_proba, axis=1)[:, -2:] == y_test_enc[:, None], axis=1)))
	class_name_to_metrics = {
		str(label_encoder.classes_[idx]): {
			"precision": float(per_class_precision[idx]),
			"recall": float(per_class_recall[idx]),
			"f1": float(per_class_f1[idx]),
			"support": int(per_class_support[idx]),
		}
		for idx in labels
	}

	metrics = {
		"accuracy": float(accuracy_score(y_test_enc, y_pred_enc)),
		"balanced_accuracy": float(balanced_accuracy_score(y_test_enc, y_pred_enc)),
		"precision_macro": float(precision_score(y_test_enc, y_pred_enc, average="macro", zero_division=0)),
		"precision_micro": float(precision_score(y_test_enc, y_pred_enc, average="micro", zero_division=0)),
		"precision_weighted": float(precision_score(y_test_enc, y_pred_enc, average="weighted", zero_division=0)),
		"recall_macro": float(recall_score(y_test_enc, y_pred_enc, average="macro", zero_division=0)),
		"recall_micro": float(recall_score(y_test_enc, y_pred_enc, average="micro", zero_division=0)),
		"recall_weighted": float(recall_score(y_test_enc, y_pred_enc, average="weighted", zero_division=0)),
		"f1_macro": float(f1_score(y_test_enc, y_pred_enc, average="macro", zero_division=0)),
		"f1_micro": float(f1_score(y_test_enc, y_pred_enc, average="micro", zero_division=0)),
		"f1_weighted": float(f1_score(y_test_enc, y_pred_enc, average="weighted", zero_division=0)),
		"cohen_kappa": float(cohen_kappa_score(y_test_enc, y_pred_enc)),
		"matthews_corrcoef": float(matthews_corrcoef(y_test_enc, y_pred_enc)),
		"log_loss": float(log_loss(y_test_enc, y_proba, labels=labels)),
		"top2_accuracy": top2_accuracy,
		"test_loss": test_eval["loss"],
		"test_accuracy_torch": test_eval["accuracy"],
		"sample_rows_requested": float(sample_size),
		"sample_rows_after_preprocess": float(prep_stats["rows_kept"]),
		"rows_dropped_by_label_mapping": float(prep_stats["rows_dropped"]),
		"num_features": float(prep_stats["num_features"]),
		"num_classes": float(len(label_encoder.classes_)),
		"model_backend": "torch",
		"model_type": model_type,
		"lstm_input_shape": [int(len(x_train_scaled)), 1, int(x_train_scaled.shape[1])] if model_type == "lstm" else None,
		"overfit_gap_last_epoch": overfit_gap_last_epoch,
		"overfitting_warning": overfitting_warning,
		"use_class_weights": use_class_weights,
		"class_weight_power": class_weight_power,
		"class_weight_clip_min": class_weight_clip_min,
		"class_weight_clip_max": class_weight_clip_max,
		"class_weight_min": float(np.min(class_weights)) if class_weights is not None else None,
		"class_weight_max": float(np.max(class_weights)) if class_weights is not None else None,
		"optimizer_name": optimizer_name,
		"scheduler_name": scheduler_name,
		"label_smoothing": label_smoothing,
		"grad_clip_norm": grad_clip_norm,
		"best_epoch": fit_summary["best_epoch"],
		"best_val_loss": fit_summary["best_val_loss"],
		"per_class": class_name_to_metrics,
		"confusion_matrix": conf_matrix.tolist(),
		"label_order": [str(c) for c in label_encoder.classes_],
		"train_history": train_history,
	}

	eval_class_counts = Counter(y_test.tolist())
	print(f"CSV files used for sampling: {len(files)}")
	print(f"Sample rows kept after preprocessing: {prep_stats['rows_kept']} / {prep_stats['rows_total']}")
	print(f"Dropped rows due to label mapping: {prep_stats['rows_dropped']}")
	print(f"Features used: {len(feature_columns)}")
	print(f"Classes used: {len(label_encoder.classes_)}")
	print(f"Train rows: {len(y_train)} | Test rows: {len(y_test)}")
	print(f"Eval class distribution: {dict(eval_class_counts)}")
	print(f"Model type: {model_type}")
	print(f"Hidden layers: {hidden_layer_sizes}")
	if model_type == "cnn":
		print(f"CNN channels: {cnn_channels} | kernel_size: {cnn_kernel_size} | stride: {cnn_stride}")
	if model_type == "lstm":
		print(f"LSTM input shape example: (batch_size, 1, {x_train_scaled.shape[1]})")
	print(f"Optimizer: {optimizer_name} | Scheduler: {scheduler_name}")
	if class_weights is not None:
		print(
			"Class weights enabled "
			f"(power={class_weight_power}, clip_min={class_weight_clip_min}, clip_max={class_weight_clip_max}) "
			f"-> min={float(np.min(class_weights)):.4f}, max={float(np.max(class_weights)):.4f}"
		)
	print(f"Best validation epoch: {int(fit_summary['best_epoch'])}")
	print(f"Best validation loss: {float(fit_summary['best_val_loss']):.6f}")
	if overfitting_warning is not None:
		print(overfitting_warning)
	print(f"Accuracy: {metrics['accuracy']:.6f} | Macro F1: {metrics['f1_macro']:.6f} | Top-2 Acc: {metrics['top2_accuracy']:.6f}")

	write_run_log(
		run_log_path=run_log_path,
		run_config=run_config,
		metrics=metrics,
		fit_summary=fit_summary,
		test_eval=test_eval,
		eval_class_counts=dict(eval_class_counts),
	)

	save_artifact(
		artifact_path,
		{
			"model": model,
			"model_type": model_type,
			"model_backend": "torch",
			"scaler": scaler,
			"label_encoder": label_encoder,
			"feature_columns": feature_columns,
			"label_column": label_column,
			"label_mode": label_mode,
			"random_state": random_state,
			"sample_size": sample_size,
			"test_size": test_size,
			"drop_columns": drop_columns,
			"max_iter": max_iter,
			"batch_size": batch_size,
			"learning_rate_init": learning_rate_init,
			"weight_decay": weight_decay,
			"hidden_layer_sizes": list(hidden_layer_sizes),
			"cnn_channels": list(cnn_channels),
			"cnn_kernel_size": cnn_kernel_size,
			"cnn_stride": cnn_stride,
			"dropout": dropout,
			"optimizer_name": optimizer_name,
			"scheduler_name": scheduler_name,
			"scheduler_t_max": scheduler_t_max,
			"scheduler_patience": scheduler_patience,
			"scheduler_factor": scheduler_factor,
			"min_learning_rate": min_learning_rate,
			"label_smoothing": label_smoothing,
			"grad_clip_norm": grad_clip_norm,
			"use_batch_norm": use_batch_norm,
			"class_weights": class_weights.tolist() if class_weights is not None else None,
			"torch_training": model.to_artifact(),
			"metrics": metrics,
			"run_log_path": str(Path(run_log_path).resolve()),
			"live_log_path": str(live_path_obj.resolve()),
			"run_config": run_config,
		},
	)

	return metrics


def scale_class_weights(
	raw_weights: np.ndarray,
	power: float,
	clip_min: float | None,
	clip_max: float | None,
) -> np.ndarray:
	if power <= 0:
		raise ValueError("class-weight-power must be > 0")
	weights = np.asarray(raw_weights, dtype=float) ** power
	if clip_min is not None and clip_max is not None and clip_min > clip_max:
		raise ValueError("class-weight-clip-min cannot be greater than class-weight-clip-max")
	if clip_min is not None:
		weights = np.maximum(weights, clip_min)
	if clip_max is not None:
		weights = np.minimum(weights, clip_max)
	return weights


def load_training_config(config_path: str | None) -> dict[str, Any]:
	if not config_path:
		return {}
	path = Path(config_path)
	if not path.exists():
		if config_path == "./configs/train_config.json":
			return {}
		raise FileNotFoundError(f"Config file not found: {path}")
	with path.open("r", encoding="utf-8") as f:
		loaded = json.load(f)
	if not isinstance(loaded, dict):
		raise ValueError("Training config must be a JSON object")
	return loaded


def normalize_drop_columns(value: str | list[str] | tuple[str, ...]) -> list[str]:
	if isinstance(value, str):
		return [c.strip() for c in value.split(",") if c.strip()]
	return [str(c).strip() for c in value if str(c).strip()]


def parse_args() -> argparse.Namespace:
	pre_parser = argparse.ArgumentParser(add_help=False)
	pre_parser.add_argument("--config", default="./configs/train_config.json", help="Path to JSON config file")
	pre_args, _ = pre_parser.parse_known_args()
	config_values = load_training_config(pre_args.config)

	parser = argparse.ArgumentParser(
		description="Train centralized CICIoT baseline with MLP, CNN, or LSTM",
		parents=[pre_parser],
	)
	parser.add_argument("--model-type", choices=["mlp", "cnn", "lstm"], default="mlp")
	parser.add_argument("--dataset-dir", default="./data/MERGED_CSV", help="Path to directory of CSV files")
	parser.add_argument("--label-column", default="Label", help="Target column name")
	parser.add_argument("--label-mode", type=int, choices=[34, 8, 2], default=8)
	parser.add_argument("--sample-size", type=int, default=300000, help="Rows to sample across all files")
	parser.add_argument("--test-size", type=float, default=0.2)
	parser.add_argument(
		"--no-class-weights",
		action="store_true",
		help="Disable balanced class weights (usually improves accuracy but may hurt macro recall)",
	)
	parser.add_argument(
		"--drop-columns",
		default="",
		help="Comma separated columns to drop before training (for non-useful fields)",
	)
	parser.add_argument("--random-state", type=int, default=42)
	parser.add_argument(
		"--hidden-layer-sizes",
		default="512,256,128",
		help="Comma separated hidden layer sizes, e.g. 512,256,128 (MLP layers or CNN head layers)",
	)
	parser.add_argument(
		"--cnn-channels",
		default="64,128,256",
		help="Comma separated Conv1D channels for CNN backbone, e.g. 64,128,256",
	)
	parser.add_argument("--cnn-kernel-size", type=int, default=5)
	parser.add_argument("--cnn-stride", type=int, default=1)
	parser.add_argument("--dropout", type=float, default=0.3)
	parser.add_argument("--max-iter", type=int, default=60)
	parser.add_argument("--batch-size", type=int, default=1024)
	parser.add_argument("--learning-rate-init", type=float, default=1e-3)
	parser.add_argument("--weight-decay", type=float, default=1e-5)
	parser.add_argument("--optimizer", choices=["adamw", "adam", "sgd"], default="adamw")
	parser.add_argument("--scheduler", choices=["none", "cosine", "plateau"], default="none")
	parser.add_argument("--scheduler-t-max", type=int, default=None)
	parser.add_argument("--scheduler-patience", type=int, default=2)
	parser.add_argument("--scheduler-factor", type=float, default=0.5)
	parser.add_argument("--min-learning-rate", type=float, default=1e-6)
	parser.add_argument("--label-smoothing", type=float, default=0.0)
	parser.add_argument("--grad-clip-norm", type=float, default=0.0)
	parser.add_argument("--quiet", action="store_true", help="Disable epoch-level real-time console logs")
	parser.add_argument("--log-every", type=int, default=1, help="Print one progress line every N epochs")
	parser.add_argument(
		"--class-weight-power",
		type=float,
		default=1.0,
		help="Power to scale balanced class weights; <1 softens minority emphasis, >1 strengthens it",
	)
	parser.add_argument(
		"--class-weight-clip-min",
		type=float,
		default=None,
		help="Optional minimum clip value for class weights",
	)
	parser.add_argument(
		"--class-weight-clip-max",
		type=float,
		default=None,
		help="Optional maximum clip value for class weights",
	)
	parser.add_argument("--no-batch-norm", action="store_true", help="Disable batch normalization in hidden layers")
	parser.add_argument("--artifact-path", default="./artifacts/mlp_baseline.joblib")
	parser.add_argument("--run-log-path", default=None, help="Path to txt training log (default: timestamped file)")
	valid_keys = {action.dest for action in parser._actions}
	unknown_keys = sorted(k for k in config_values if k not in valid_keys)
	if unknown_keys:
		raise ValueError(f"Unknown config keys: {', '.join(unknown_keys)}")
	if config_values:
		parser.set_defaults(**config_values)
	return parser.parse_args()


def parse_hidden_layer_sizes(value: str | list[int] | tuple[int, ...]) -> tuple[int, ...]:
	if isinstance(value, str):
		parts = [p.strip() for p in value.split(",") if p.strip()]
		hidden_sizes = tuple(int(p) for p in parts)
	else:
		hidden_sizes = tuple(int(v) for v in value)
	if not hidden_sizes:
		raise ValueError("hidden-layer-sizes must contain at least one integer")
	if any(v <= 0 for v in hidden_sizes):
		raise ValueError("hidden-layer-sizes values must be > 0")
	return hidden_sizes


def parse_positive_int_tuple(value: str | list[int] | tuple[int, ...], arg_name: str) -> tuple[int, ...]:
	if isinstance(value, str):
		parts = [p.strip() for p in value.split(",") if p.strip()]
		parsed = tuple(int(p) for p in parts)
	else:
		parsed = tuple(int(v) for v in value)
	if not parsed:
		raise ValueError(f"{arg_name} must contain at least one integer")
	if any(v <= 0 for v in parsed):
		raise ValueError(f"{arg_name} values must be > 0")
	return parsed


def resolve_run_log_path(run_log_path: str | None, artifact_path: str) -> Path:
	if run_log_path:
		return Path(run_log_path)
	stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
	artifact_stem = Path(artifact_path).stem
	return Path("./artifacts/logs") / f"{artifact_stem}_{stamp}.txt"


def write_run_log(
	run_log_path: str,
	run_config: dict[str, Any],
	metrics: dict[str, Any],
	fit_summary: dict[str, Any],
	test_eval: dict[str, float],
	eval_class_counts: dict[int, int],
) -> None:
	log_path = Path(run_log_path)
	log_path.parent.mkdir(parents=True, exist_ok=True)
	history = fit_summary.get("history", {})
	train_loss_hist = history.get("train_loss", [])
	train_acc_hist = history.get("train_accuracy", [])
	val_loss_hist = history.get("val_loss", [])
	val_acc_hist = history.get("val_accuracy", [])
	lr_hist = history.get("learning_rate", [])

	lines: list[str] = []
	lines.append("=" * 88)
	lines.append(f"Training run timestamp: {datetime.now().isoformat(timespec='seconds')}")
	lines.append(f"Run log path: {log_path.resolve()}")
	lines.append(f"Best epoch: {int(fit_summary.get('best_epoch', -1))}")
	lines.append(f"Best validation loss: {float(fit_summary.get('best_val_loss', float('inf'))):.6f}")
	lines.append(f"Test loss: {float(test_eval.get('loss', 0.0)):.6f}")
	lines.append(f"Test accuracy: {float(test_eval.get('accuracy', 0.0)):.6f}")
	lines.append("")

	lines.append("CONFIG")
	lines.append("-" * 88)
	for key in sorted(run_config.keys()):
		lines.append(f"{key}: {run_config[key]}")
	lines.append("")

	lines.append("EPOCH HISTORY")
	lines.append("-" * 88)
	lines.append("epoch\tlearning_rate\ttrain_loss\ttrain_acc\tval_loss\tval_acc")
	for idx in range(len(train_loss_hist)):
		lines.append(
			f"{idx + 1}\t"
			f"{float(lr_hist[idx]):.8f}\t"
			f"{float(train_loss_hist[idx]):.6f}\t"
			f"{float(train_acc_hist[idx]):.6f}\t"
			f"{float(val_loss_hist[idx]):.6f}\t"
			f"{float(val_acc_hist[idx]):.6f}"
		)
	lines.append("")

	lines.append("GLOBAL METRICS")
	lines.append("-" * 88)
	scalar_metric_keys = [
		"accuracy",
		"balanced_accuracy",
		"precision_macro",
		"precision_micro",
		"precision_weighted",
		"recall_macro",
		"recall_micro",
		"recall_weighted",
		"f1_macro",
		"f1_micro",
		"f1_weighted",
		"cohen_kappa",
		"matthews_corrcoef",
		"log_loss",
		"top2_accuracy",
	]
	for key in scalar_metric_keys:
		if key in metrics:
			lines.append(f"{key}: {float(metrics[key]):.6f}")
	lines.append("")

	lines.append("PER-CLASS METRICS")
	lines.append("-" * 88)
	lines.append("class\tprecision\trecall\tf1\tsupport")
	for class_name, vals in metrics.get("per_class", {}).items():
		lines.append(
			f"{class_name}\t"
			f"{float(vals['precision']):.6f}\t"
			f"{float(vals['recall']):.6f}\t"
			f"{float(vals['f1']):.6f}\t"
			f"{int(vals['support'])}"
		)
	lines.append("")

	lines.append("CONFUSION MATRIX")
	lines.append("-" * 88)
	lines.append(f"label_order: {metrics.get('label_order', [])}")
	for row in metrics.get("confusion_matrix", []):
		lines.append("\t".join(str(int(v)) for v in row))
	lines.append("")

	lines.append("EVAL DISTRIBUTION")
	lines.append("-" * 88)
	lines.append(str(eval_class_counts))
	lines.append("=" * 88)

	log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
	args = parse_args()
	drop_columns = normalize_drop_columns(args.drop_columns)
	hidden_layer_sizes = parse_hidden_layer_sizes(args.hidden_layer_sizes)
	cnn_channels = parse_positive_int_tuple(args.cnn_channels, "cnn-channels")
	if args.cnn_kernel_size <= 0:
		raise ValueError("cnn-kernel-size must be > 0")
	if args.cnn_stride <= 0:
		raise ValueError("cnn-stride must be > 0")
	if args.log_every <= 0:
		raise ValueError("log-every must be > 0")

	run_log_path = resolve_run_log_path(args.run_log_path, args.artifact_path)
	live_log_path = resolve_live_log_path(str(run_log_path))

	run_config = {
		"config": args.config,
		"model_type": args.model_type,
		"dataset_dir": args.dataset_dir,
		"label_column": args.label_column,
		"label_mode": args.label_mode,
		"sample_size": args.sample_size,
		"test_size": args.test_size,
		"random_state": args.random_state,
		"drop_columns": drop_columns,
		"use_class_weights": not args.no_class_weights,
		"hidden_layer_sizes": list(hidden_layer_sizes),
		"cnn_channels": list(cnn_channels),
		"cnn_kernel_size": args.cnn_kernel_size,
		"cnn_stride": args.cnn_stride,
		"dropout": args.dropout,
		"max_iter": args.max_iter,
		"batch_size": args.batch_size,
		"learning_rate_init": args.learning_rate_init,
		"weight_decay": args.weight_decay,
		"optimizer": args.optimizer,
		"scheduler": args.scheduler,
		"scheduler_t_max": args.scheduler_t_max,
		"scheduler_patience": args.scheduler_patience,
		"scheduler_factor": args.scheduler_factor,
		"min_learning_rate": args.min_learning_rate,
		"label_smoothing": args.label_smoothing,
		"grad_clip_norm": args.grad_clip_norm,
		"quiet": args.quiet,
		"log_every": args.log_every,
		"class_weight_power": args.class_weight_power,
		"class_weight_clip_min": args.class_weight_clip_min,
		"class_weight_clip_max": args.class_weight_clip_max,
		"use_batch_norm": not args.no_batch_norm,
		"artifact_path": args.artifact_path,
		"run_log_path": str(run_log_path),
		"live_log_path": str(live_log_path),
	}

	metrics = train_and_evaluate(
		model_type=args.model_type,
		dataset_dir=args.dataset_dir,
		label_column=args.label_column,
		label_mode=args.label_mode,
		sample_size=args.sample_size,
		test_size=args.test_size,
		random_state=args.random_state,
		drop_columns=drop_columns,
		use_class_weights=not args.no_class_weights,
		hidden_layer_sizes=hidden_layer_sizes,
		dropout=args.dropout,
		max_iter=args.max_iter,
		batch_size=args.batch_size,
		learning_rate_init=args.learning_rate_init,
		weight_decay=args.weight_decay,
		optimizer_name=args.optimizer,
		scheduler_name=args.scheduler,
		scheduler_t_max=args.scheduler_t_max,
		scheduler_patience=args.scheduler_patience,
		scheduler_factor=args.scheduler_factor,
		min_learning_rate=args.min_learning_rate,
		label_smoothing=args.label_smoothing,
		grad_clip_norm=args.grad_clip_norm,
		use_batch_norm=not args.no_batch_norm,
		verbose=not args.quiet,
		log_every=args.log_every,
		cnn_channels=cnn_channels,
		cnn_kernel_size=args.cnn_kernel_size,
		cnn_stride=args.cnn_stride,
		class_weight_power=args.class_weight_power,
		class_weight_clip_min=args.class_weight_clip_min,
		class_weight_clip_max=args.class_weight_clip_max,
		artifact_path=args.artifact_path,
		run_log_path=str(run_log_path),
		live_log_path=str(live_log_path),
		run_config=run_config,
	)

	print("Training completed.")
	for key, value in metrics.items():
		if isinstance(value, (int, float, np.floating, np.integer)):
			print(f"{key}: {float(value):.6f}")
		else:
			print(f"{key}: {value}")
	print(f"Artifact saved to: {Path(args.artifact_path).resolve()}")
	print(f"Live log saved to: {live_log_path.resolve()}")
	print(f"Run log saved to: {run_log_path.resolve()}")


if __name__ == "__main__":
	main()
