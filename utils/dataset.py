from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Sequence

import numpy as np
import pandas as pd


_ROW_COUNT_CACHE: dict[tuple[str, int, int], int] = {}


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
	resolved = Path(path).resolve()
	stat = resolved.stat()
	cache_key = (str(resolved), stat.st_mtime_ns, stat.st_size)
	cached = _ROW_COUNT_CACHE.get(cache_key)
	if cached is not None:
		return cached

	with resolved.open("r", encoding="utf-8") as handle:
		count = max(0, sum(1 for _ in handle) - 1)
	_ROW_COUNT_CACHE.clear()
	_ROW_COUNT_CACHE[cache_key] = count
	return count


def _sample_rows_from_file(
	path: str | Path,
	n_rows: int,
	total_rows: int,
	random_state: int,
	usecols: Sequence[str] | None = None,
) -> pd.DataFrame:
	if n_rows <= 0:
		return pd.DataFrame()
	if n_rows >= total_rows:
		return pd.read_csv(path, usecols=usecols)

	rng = np.random.default_rng(random_state)
	selected = set(int(idx) for idx in rng.choice(total_rows, size=n_rows, replace=False))

	def _skiprows(line_idx: int) -> bool:
		if line_idx == 0:
			return False
		return (line_idx - 1) not in selected

	return pd.read_csv(path, usecols=usecols, skiprows=_skiprows)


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
		parts.append(
			_sample_rows_from_file(
				path=file,
				n_rows=n_rows,
				total_rows=row_counts[idx],
				random_state=int(rng.integers(0, 1_000_000_000)),
				usecols=usecols,
			)
		)

	if not parts:
		raise ValueError("Sampling produced no rows")

	sampled = pd.concat(parts, axis=0, ignore_index=True)
	return sampled.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

