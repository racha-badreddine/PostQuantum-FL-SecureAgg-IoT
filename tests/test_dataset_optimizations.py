from __future__ import annotations

from pathlib import Path
import uuid

import pandas as pd

from utils.dataset import count_rows, sample_rows_from_files


def _make_local_tmp_dir(test_name: str) -> Path:
    parent = Path(__file__).resolve().parents[1] / ".tmp_pytest_scratch"
    parent.mkdir(parents=True, exist_ok=True)
    root = parent / f"{test_name}_{uuid.uuid4().hex}"
    root.mkdir()
    return root


def test_count_rows_cache_refreshes_when_file_changes() -> None:
    tmp_path = _make_local_tmp_dir("dataset_count_rows_cache")
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")

    assert count_rows(csv_path) == 2

    csv_path.write_text("a,b\n1,2\n3,4\n5,6\n", encoding="utf-8")

    assert count_rows(csv_path) == 3


def test_sample_rows_from_files_returns_requested_sample_size() -> None:
    tmp_path = _make_local_tmp_dir("dataset_sampling")
    file_a = tmp_path / "a.csv"
    file_b = tmp_path / "b.csv"
    pd.DataFrame({"value": list(range(10)), "kind": ["a"] * 10}).to_csv(file_a, index=False)
    pd.DataFrame({"value": list(range(20)), "kind": ["b"] * 20}).to_csv(file_b, index=False)

    sampled = sample_rows_from_files([file_a, file_b], sample_size=12, random_state=7)

    assert len(sampled) == 12
    assert set(sampled.columns) == {"value", "kind"}
