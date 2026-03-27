from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tqdm import tqdm

from .dataset import list_csv_files, split_train_test
from .model import make_incremental_model, save_artifact
from .preprocess import (
	FEATURE_COLUMNS,
	collect_classes,
	expected_classes,
	filter_mapped_batch,
	fit_scaler,
	map_labels,
	prepare_features,
)


def train_and_evaluate(
	dataset_dir: str,
	label_column: str,
	label_mode: int,
	train_ratio: float,
	model_type: str,
	random_state: int,
	artifact_path: str,
) -> dict[str, float]:
	files = list_csv_files(dataset_dir)
	split = split_train_test(files, train_ratio=train_ratio, shuffle=True, random_state=random_state)
	if set(split.train_files) & set(split.test_files):
		raise ValueError("Invalid split: train and test file sets overlap")

	scaler = fit_scaler(split.train_files, FEATURE_COLUMNS)
	classes = expected_classes(label_mode)
	if classes is None:
		classes = collect_classes(
			files,
			label_column=label_column,
			label_mode=label_mode,
			strict_min_two=True,
		)

	model = make_incremental_model(model_type=model_type, random_state=random_state)
	initialized = False
	train_rows_seen = 0
	train_rows_used = 0
	train_rows_skipped = 0

	for train_file in tqdm(split.train_files, desc="Training"):
		df = pd.read_csv(train_file)
		x = prepare_features(df, FEATURE_COLUMNS)
		x_scaled = scaler.transform(x)
		y_raw = df[label_column]
		train_rows_seen += len(y_raw)
		y_mapped = map_labels(y_raw, label_mode=label_mode)
		x_valid, y_valid = filter_mapped_batch(x_scaled, y_mapped)
		train_rows_used += len(y_valid)
		train_rows_skipped += len(y_raw) - len(y_valid)

		if y_valid.empty:
			continue

		if not initialized:
			model.partial_fit(x_valid, y_valid, classes=classes)
			initialized = True
		else:
			model.partial_fit(x_valid, y_valid)

	if not initialized:
		raise ValueError("Training failed: no usable mapped labels found in training split")

	y_true_all: list[str] = []
	y_pred_all: list[str] = []
	test_rows_seen = 0
	test_rows_used = 0
	test_rows_skipped = 0

	for test_file in tqdm(split.test_files, desc="Evaluating"):
		df_test = pd.read_csv(test_file)
		x_test = prepare_features(df_test, FEATURE_COLUMNS)
		x_test_scaled = scaler.transform(x_test)

		y_test_raw = df_test[label_column]
		test_rows_seen += len(y_test_raw)
		y_test_mapped = map_labels(y_test_raw, label_mode=label_mode)
		x_test_valid, y_test_valid = filter_mapped_batch(x_test_scaled, y_test_mapped)
		test_rows_used += len(y_test_valid)
		test_rows_skipped += len(y_test_raw) - len(y_test_valid)

		if y_test_valid.empty:
			continue

		y_pred = model.predict(x_test_valid)
		y_true_all.extend(y_test_valid.tolist())
		y_pred_all.extend(y_pred.tolist())

	if not y_true_all:
		raise ValueError("Evaluation failed: no usable mapped labels found in test split")

	metrics = {
		"accuracy": accuracy_score(y_true_all, y_pred_all),
		"precision_macro": precision_score(y_true_all, y_pred_all, average="macro", zero_division=0),
		"recall_macro": recall_score(y_true_all, y_pred_all, average="macro", zero_division=0),
		"f1_macro": f1_score(y_true_all, y_pred_all, average="macro", zero_division=0),
		"train_rows_seen": float(train_rows_seen),
		"train_rows_used": float(train_rows_used),
		"train_rows_skipped": float(train_rows_skipped),
		"test_rows_seen": float(test_rows_seen),
		"test_rows_used": float(test_rows_used),
		"test_rows_skipped": float(test_rows_skipped),
		"eval_unique_classes": float(len(set(y_true_all))),
	}

	eval_class_counts = Counter(y_true_all)
	if len(eval_class_counts) <= 1:
		print("WARNING: Evaluation contains only one class. Metrics can be misleading.")
	if (
		metrics["accuracy"] == 1.0
		and metrics["precision_macro"] == 1.0
		and metrics["recall_macro"] == 1.0
		and metrics["f1_macro"] == 1.0
	):
		print("WARNING: Perfect metrics detected. Check class distribution and data leakage assumptions.")
	print(f"Train files: {len(split.train_files)} | Test files: {len(split.test_files)}")
	print(f"Train rows used: {train_rows_used}/{train_rows_seen} (skipped: {train_rows_skipped})")
	print(f"Test rows used: {test_rows_used}/{test_rows_seen} (skipped: {test_rows_skipped})")
	print(f"Eval class distribution: {dict(eval_class_counts)}")

	save_artifact(
		artifact_path,
		{
			"model": model,
			"model_type": model_type,
			"scaler": scaler,
			"feature_columns": FEATURE_COLUMNS,
			"label_column": label_column,
			"label_mode": label_mode,
			"random_state": random_state,
			"train_ratio": train_ratio,
			"n_train_files": len(split.train_files),
			"n_test_files": len(split.test_files),
			"classes": classes.tolist(),
			"metrics": metrics,
		},
	)

	return metrics


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Train CICIoT model")
	parser.add_argument("--dataset-dir", default="./data/MERGED_CSV", help="Path to directory of CSV files")
	parser.add_argument("--label-column", default="Label", help="Target column name")
	parser.add_argument("--label-mode", type=int, choices=[34, 8, 2], default=8)
	parser.add_argument("--train-ratio", type=float, default=0.8)
	parser.add_argument(
		"--model-type",
		choices=["sgd_logistic", "sgd_hinge", "passive_aggressive"],
		default="sgd_logistic",
	)
	parser.add_argument("--random-state", type=int, default=42)
	parser.add_argument("--artifact-path", default="./artifacts/model.joblib")
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	metrics = train_and_evaluate(
		dataset_dir=args.dataset_dir,
		label_column=args.label_column,
		label_mode=args.label_mode,
		train_ratio=args.train_ratio,
		model_type=args.model_type,
		random_state=args.random_state,
		artifact_path=args.artifact_path,
	)
	print("Training completed.")
	for key, value in metrics.items():
		print(f"{key}: {value:.6f}")
	print(f"Artifact saved to: {Path(args.artifact_path).resolve()}")


if __name__ == "__main__":
	main()

