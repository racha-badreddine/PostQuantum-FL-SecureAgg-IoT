from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
from sklearn.linear_model import SGDClassifier


def make_incremental_logistic(random_state: int = 42) -> SGDClassifier:
	return SGDClassifier(loss="log_loss", random_state=random_state, n_jobs=-1)


def save_artifact(path: str | Path, payload: dict[str, Any]) -> None:
	path_obj = Path(path)
	path_obj.parent.mkdir(parents=True, exist_ok=True)
	joblib.dump(payload, path_obj)


def load_artifact(path: str | Path) -> dict[str, Any]:
	return joblib.load(path)

