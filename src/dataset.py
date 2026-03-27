from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Iterable, Iterator, Sequence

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


def iter_csv_rows(paths: Iterable[Path], usecols: Sequence[str] | None = None) -> Iterator[pd.DataFrame]:
	for path in paths:
		yield load_csv(path, usecols=usecols)

