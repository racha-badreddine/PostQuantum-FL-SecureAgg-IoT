from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
from sklearn.linear_model import SGDClassifier


def make_incremental_model(model_type: str = "sgd_logistic", random_state: int = 42):
	if model_type == "sgd_logistic":
		return SGDClassifier(loss="log_loss", random_state=random_state, n_jobs=-1)
	if model_type == "sgd_hinge":
		return SGDClassifier(loss="hinge", random_state=random_state, n_jobs=-1)
	if model_type == "passive_aggressive":
		return SGDClassifier(
			loss="hinge",
			penalty=None,
			learning_rate="pa1",
			eta0=1.0,
			random_state=random_state,
			n_jobs=-1,
		)
	raise ValueError("Unsupported model_type. Use one of: sgd_logistic, sgd_hinge, passive_aggressive")


def save_artifact(path: str | Path, payload: dict[str, Any]) -> None:
	path_obj = Path(path)
	path_obj.parent.mkdir(parents=True, exist_ok=True)
	joblib.dump(payload, path_obj)


def load_artifact(path: str | Path) -> dict[str, Any]:
	return joblib.load(path)

