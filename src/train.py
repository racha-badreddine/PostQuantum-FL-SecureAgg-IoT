from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from .dataset import list_csv_files, sample_rows_from_files
from .model import build_mlp_model, save_artifact
from .preprocess import encode_labels, fit_transform_features, preprocess_sampled_dataframe


def train_and_evaluate(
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
	artifact_path: str,
) -> dict[str, float]:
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
		class_weights = compute_class_weight(
			class_weight="balanced",
			classes=class_values,
			y=y_train_enc,
		)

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
	)
	fit_summary = model.fit(x_train_scaled, y_train_enc, class_weights=class_weights)
	test_eval = model.evaluate(x_test_scaled, y_test_enc, class_weights=class_weights)
	y_pred_enc = model.predict(x_test_scaled)

	metrics = {
		"accuracy": accuracy_score(y_test_enc, y_pred_enc),
		"precision_macro": precision_score(y_test_enc, y_pred_enc, average="macro", zero_division=0),
		"recall_macro": recall_score(y_test_enc, y_pred_enc, average="macro", zero_division=0),
		"f1_macro": f1_score(y_test_enc, y_pred_enc, average="macro", zero_division=0),
		"test_loss": test_eval["loss"],
		"test_accuracy_torch": test_eval["accuracy"],
		"sample_rows_requested": float(sample_size),
		"sample_rows_after_preprocess": float(prep_stats["rows_kept"]),
		"rows_dropped_by_label_mapping": float(prep_stats["rows_dropped"]),
		"num_features": float(prep_stats["num_features"]),
		"num_classes": float(len(label_encoder.classes_)),
		"model_backend": "torch",
		"use_class_weights": use_class_weights,
		"optimizer_name": optimizer_name,
		"scheduler_name": scheduler_name,
		"label_smoothing": label_smoothing,
		"grad_clip_norm": grad_clip_norm,
		"best_epoch": fit_summary["best_epoch"],
		"best_val_loss": fit_summary["best_val_loss"],
	}

	eval_class_counts = Counter(y_test.tolist())
	print(f"CSV files used for sampling: {len(files)}")
	print(f"Sample rows kept after preprocessing: {prep_stats['rows_kept']} / {prep_stats['rows_total']}")
	print(f"Dropped rows due to label mapping: {prep_stats['rows_dropped']}")
	print(f"Features used: {len(feature_columns)}")
	print(f"Classes used: {len(label_encoder.classes_)}")
	print(f"Train rows: {len(y_train)} | Test rows: {len(y_test)}")
	print(f"Eval class distribution: {dict(eval_class_counts)}")
	print(f"Hidden layers: {hidden_layer_sizes}")
	print(f"Optimizer: {optimizer_name} | Scheduler: {scheduler_name}")
	print(f"Best validation epoch: {int(fit_summary['best_epoch'])}")
	print(f"Best validation loss: {float(fit_summary['best_val_loss']):.6f}")

	save_artifact(
		artifact_path,
		{
			"model": model,
			"model_type": "mlp",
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
		},
	)

	return metrics


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Train centralized CICIoT baseline with MLP")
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
		help="Comma separated hidden layer sizes, e.g. 512,256,128",
	)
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
	parser.add_argument("--no-batch-norm", action="store_true", help="Disable batch normalization in hidden layers")
	parser.add_argument("--artifact-path", default="./artifacts/mlp_baseline.joblib")
	return parser.parse_args()


def parse_hidden_layer_sizes(value: str) -> tuple[int, ...]:
	parts = [p.strip() for p in value.split(",") if p.strip()]
	if not parts:
		raise ValueError("hidden-layer-sizes must contain at least one integer")
	hidden_sizes = tuple(int(p) for p in parts)
	if any(v <= 0 for v in hidden_sizes):
		raise ValueError("hidden-layer-sizes values must be > 0")
	return hidden_sizes


def main() -> None:
	args = parse_args()
	drop_columns = [c.strip() for c in args.drop_columns.split(",") if c.strip()]
	hidden_layer_sizes = parse_hidden_layer_sizes(args.hidden_layer_sizes)

	metrics = train_and_evaluate(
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
		artifact_path=args.artifact_path,
	)

	print("Training completed.")
	for key, value in metrics.items():
		if isinstance(value, (int, float, np.floating, np.integer)):
			print(f"{key}: {float(value):.6f}")
		else:
			print(f"{key}: {value}")
	print(f"Artifact saved to: {Path(args.artifact_path).resolve()}")


if __name__ == "__main__":
	main()
