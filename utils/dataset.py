from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetSplit:
	train_files: list[Path]
	test_files: list[Path]


def list_csv_files(dataset_dir: str | Path) -> list[Path]:
	path = Path(dataset_dir)
	if not path.exists():
		raise FileNotFoundError(f"Dataset directory does not exist: {path}")
	files = sorted(path.glob("*.csv"))
	if not files:
		raise FileNotFoundError(f"No CSV files found in: {path}")
	return files


def split_train_test(
	files: Sequence[Path],
	train_ratio: float = 0.8,
	shuffle: bool = True,
	random_state: int = 42,
) -> DatasetSplit:
	if not 0 < train_ratio < 1:
		raise ValueError("train_ratio must be between 0 and 1")
	working_files = list(files)
	if shuffle:
		rng = random.Random(random_state)
		rng.shuffle(working_files)
	split_idx = max(1, int(len(working_files) * train_ratio))
	split_idx = min(split_idx, len(files) - 1)
	return DatasetSplit(train_files=working_files[:split_idx], test_files=working_files[split_idx:])


def load_csv(path: str | Path, usecols: Sequence[str] | None = None) -> pd.DataFrame:
	return pd.read_csv(path, usecols=usecols)


def count_rows(path: str | Path) -> int:
	with open(path, "r", encoding="utf-8") as handle:
		return max(0, sum(1 for _ in handle) - 1)


def _allocate_samples_per_file(row_counts: list[int], sample_size: int) -> list[int]:
	total_rows = sum(row_counts)
	if total_rows == 0:
		raise ValueError("No rows found in dataset files")

	raw = [(count / total_rows) * sample_size for count in row_counts]
	alloc = [int(x) for x in raw]
	remainder = sample_size - sum(alloc)
	if remainder > 0:
		order = np.argsort([x - int(x) for x in raw])[::-1]
		for idx in order[:remainder]:
			alloc[int(idx)] += 1

	for i, count in enumerate(row_counts):
		alloc[i] = min(alloc[i], count)

	return alloc


def sample_rows_from_files(
	files: Sequence[Path],
	sample_size: int,
	random_state: int,
	usecols: Sequence[str] | None = None,
) -> pd.DataFrame:
	if sample_size <= 0:
		raise ValueError("sample_size must be > 0")

	row_counts = [count_rows(file) for file in files]
	available_rows = sum(row_counts)
	effective_sample_size = min(sample_size, available_rows)
	alloc = _allocate_samples_per_file(row_counts, effective_sample_size)

	rng = np.random.default_rng(random_state)
	parts: list[pd.DataFrame] = []
	for idx, file in enumerate(files):
		n_rows = alloc[idx]
		if n_rows <= 0:
			continue
		df = pd.read_csv(file, usecols=usecols)
		if n_rows >= len(df):
			parts.append(df)
		else:
			parts.append(df.sample(n=n_rows, random_state=int(rng.integers(0, 1_000_000_000))))

	if not parts:
		raise ValueError("Sampling produced no rows")

	sampled = pd.concat(parts, axis=0, ignore_index=True)
	return sampled.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

