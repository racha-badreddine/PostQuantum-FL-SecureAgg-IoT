from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class MLPNet(nn.Module):
	def __init__(
		self,
		input_dim: int,
		hidden_dims: tuple[int, ...],
		num_classes: int,
		dropout: float,
		use_batch_norm: bool,
	):
		super().__init__()
		if len(hidden_dims) == 0:
			raise ValueError("hidden_dims must contain at least one hidden layer size")

		layers: list[nn.Module] = []
		prev_dim = input_dim
		for hidden_dim in hidden_dims:
			layers.append(nn.Linear(prev_dim, hidden_dim))
			if use_batch_norm:
				layers.append(nn.BatchNorm1d(hidden_dim))
			layers.append(nn.ReLU())
			layers.append(nn.Dropout(dropout))
			prev_dim = hidden_dim

		layers.append(nn.Linear(prev_dim, num_classes))
		self.layers = nn.Sequential(*layers)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.layers(x)


class TorchMLPClassifier:
	def __init__(
		self,
		input_dim: int,
		num_classes: int,
		hidden_dims: tuple[int, ...] = (512, 256, 128),
		dropout: float = 0.2,
		learning_rate: float = 1e-3,
		batch_size: int = 2048,
		epochs: int = 25,
		weight_decay: float = 1e-5,
		optimizer_name: str = "adamw",
		scheduler_name: str = "none",
		scheduler_t_max: int | None = None,
		scheduler_patience: int = 3,
		scheduler_factor: float = 0.5,
		min_learning_rate: float = 1e-6,
		label_smoothing: float = 0.0,
		grad_clip_norm: float = 0.0,
		use_batch_norm: bool = True,
		patience: int = 5,
		validation_split: float = 0.1,
		random_state: int = 42,
		device: str | None = None,
	):
		self.input_dim = input_dim
		self.num_classes = num_classes
		self.hidden_dims = hidden_dims
		self.dropout = dropout
		self.learning_rate = learning_rate
		self.batch_size = batch_size
		self.epochs = epochs
		self.weight_decay = weight_decay
		self.optimizer_name = optimizer_name.lower()
		self.scheduler_name = scheduler_name.lower()
		self.scheduler_t_max = scheduler_t_max
		self.scheduler_patience = scheduler_patience
		self.scheduler_factor = scheduler_factor
		self.min_learning_rate = min_learning_rate
		self.label_smoothing = label_smoothing
		self.grad_clip_norm = grad_clip_norm
		self.use_batch_norm = use_batch_norm
		self.patience = patience
		self.validation_split = validation_split
		self.random_state = random_state
		self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
		self.is_fitted = False
		self.best_epoch = -1
		self.best_val_loss = float("inf")
		self.history: dict[str, list[float]] = {
			"train_loss": [],
			"train_accuracy": [],
			"val_loss": [],
			"val_accuracy": [],
			"learning_rate": [],
		}
		self.model = self._build_model().to(self.device)

	def _build_model(self) -> nn.Module:
		return MLPNet(
			input_dim=self.input_dim,
			hidden_dims=self.hidden_dims,
			num_classes=self.num_classes,
			dropout=self.dropout,
			use_batch_norm=self.use_batch_norm,
		)

	def _build_optimizer(self) -> torch.optim.Optimizer:
		if self.optimizer_name == "adamw":
			return torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
		if self.optimizer_name == "adam":
			return torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
		if self.optimizer_name == "sgd":
			return torch.optim.SGD(
				self.model.parameters(),
				lr=self.learning_rate,
				momentum=0.9,
				nesterov=True,
				weight_decay=self.weight_decay,
			)
		raise ValueError("optimizer_name must be one of: adamw, adam, sgd")

	def _build_scheduler(self, optimizer: torch.optim.Optimizer) -> torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None:
		if self.scheduler_name == "none":
			return None
		if self.scheduler_name == "cosine":
			t_max = self.scheduler_t_max if self.scheduler_t_max is not None else self.epochs
			return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, t_max), eta_min=self.min_learning_rate)
		if self.scheduler_name == "plateau":
			return torch.optim.lr_scheduler.ReduceLROnPlateau(
				optimizer,
				mode="min",
				factor=self.scheduler_factor,
				patience=self.scheduler_patience,
				min_lr=self.min_learning_rate,
			)
		raise ValueError("scheduler_name must be one of: none, cosine, plateau")

	def _build_loader(self, x: np.ndarray, y: np.ndarray, shuffle: bool) -> DataLoader:
		x_t = torch.tensor(x, dtype=torch.float32)
		y_t = torch.tensor(y, dtype=torch.long)
		dataset = TensorDataset(x_t, y_t)
		return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle)

	def _run_epoch(
		self,
		loader: DataLoader,
		criterion: nn.Module,
		optimizer: torch.optim.Optimizer | None = None,
	) -> tuple[float, float]:
		training = optimizer is not None
		if training:
			self.model.train()
		else:
			self.model.eval()

		loss_sum = 0.0
		total = 0
		correct = 0

		for xb, yb in loader:
			xb = xb.to(self.device)
			yb = yb.to(self.device)

			if training:
				optimizer.zero_grad(set_to_none=True)

			with torch.set_grad_enabled(training):
				logits = self.model(xb)
				loss = criterion(logits, yb)
				if training:
					loss.backward()
					if self.grad_clip_norm > 0:
						torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip_norm)
					optimizer.step()

			batch_items = int(yb.shape[0])
			loss_sum += float(loss.item()) * batch_items
			total += batch_items
			preds = torch.argmax(logits, dim=1)
			correct += int((preds == yb).sum().item())

		avg_loss = loss_sum / max(1, total)
		accuracy = correct / max(1, total)
		return avg_loss, accuracy

	def fit(self, x: np.ndarray, y: np.ndarray, class_weights: np.ndarray | None = None) -> dict[str, Any]:
		torch.manual_seed(self.random_state)
		np.random.seed(self.random_state)
		self.best_epoch = -1
		self.best_val_loss = float("inf")

		x_train, x_val, y_train, y_val = train_test_split(
			x,
			y,
			test_size=self.validation_split,
			random_state=self.random_state,
			stratify=y,
		)

		train_loader = self._build_loader(x_train, y_train, shuffle=True)
		val_loader = self._build_loader(x_val, y_val, shuffle=False)

		weight_tensor = None
		if class_weights is not None:
			weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=self.device)

		criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=self.label_smoothing)
		optimizer = self._build_optimizer()
		scheduler = self._build_scheduler(optimizer)

		best_state = None
		patience_left = self.patience
		self.history = {
			"train_loss": [],
			"train_accuracy": [],
			"val_loss": [],
			"val_accuracy": [],
			"learning_rate": [],
		}

		for epoch in range(self.epochs):
			train_loss, train_acc = self._run_epoch(train_loader, criterion, optimizer=optimizer)
			val_loss, val_acc = self._run_epoch(val_loader, criterion, optimizer=None)

			self.history["train_loss"].append(train_loss)
			self.history["train_accuracy"].append(train_acc)
			self.history["val_loss"].append(val_loss)
			self.history["val_accuracy"].append(val_acc)
			self.history["learning_rate"].append(float(optimizer.param_groups[0]["lr"]))

			if scheduler is not None:
				if self.scheduler_name == "plateau":
					scheduler.step(val_loss)
				else:
					scheduler.step()

			if val_loss < self.best_val_loss:
				self.best_val_loss = val_loss
				self.best_epoch = epoch
				best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
				patience_left = self.patience
			else:
				patience_left -= 1
				if patience_left <= 0:
					break

		if best_state is not None:
			self.model.load_state_dict(best_state)

		self.is_fitted = True
		return {
			"best_epoch": float(self.best_epoch),
			"best_val_loss": float(self.best_val_loss),
			"history": self.history,
		}

	def evaluate(self, x: np.ndarray, y: np.ndarray, class_weights: np.ndarray | None = None) -> dict[str, float]:
		if not self.is_fitted:
			raise RuntimeError("Model must be fitted before evaluate")

		loader = self._build_loader(x, y, shuffle=False)
		weight_tensor = None
		if class_weights is not None:
			weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=self.device)
		criterion = nn.CrossEntropyLoss(weight=weight_tensor)
		loss, accuracy = self._run_epoch(loader, criterion, optimizer=None)
		return {"loss": float(loss), "accuracy": float(accuracy)}

	def predict(self, x: np.ndarray) -> np.ndarray:
		if not self.is_fitted:
			raise RuntimeError("Model must be fitted before predict")

		self.model.eval()
		x_t = torch.tensor(x, dtype=torch.float32)
		loader = DataLoader(TensorDataset(x_t), batch_size=self.batch_size, shuffle=False)
		preds: list[np.ndarray] = []
		with torch.no_grad():
			for (xb,) in loader:
				xb = xb.to(self.device)
				logits = self.model(xb)
				pred = torch.argmax(logits, dim=1).cpu().numpy()
				preds.append(pred)
		return np.concatenate(preds, axis=0)

	def predict_proba(self, x: np.ndarray) -> np.ndarray:
		if not self.is_fitted:
			raise RuntimeError("Model must be fitted before predict_proba")

		self.model.eval()
		x_t = torch.tensor(x, dtype=torch.float32)
		loader = DataLoader(TensorDataset(x_t), batch_size=self.batch_size, shuffle=False)
		probs: list[np.ndarray] = []
		with torch.no_grad():
			for (xb,) in loader:
				xb = xb.to(self.device)
				logits = self.model(xb)
				batch_probs = torch.softmax(logits, dim=1).cpu().numpy()
				probs.append(batch_probs)
		return np.concatenate(probs, axis=0)

	def to_artifact(self) -> dict[str, Any]:
		return {
			"model_state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
			"model_config": {
				"input_dim": self.input_dim,
				"num_classes": self.num_classes,
				"hidden_dims": self.hidden_dims,
				"dropout": self.dropout,
				"learning_rate": self.learning_rate,
				"batch_size": self.batch_size,
				"epochs": self.epochs,
				"weight_decay": self.weight_decay,
				"optimizer_name": self.optimizer_name,
				"scheduler_name": self.scheduler_name,
				"scheduler_t_max": self.scheduler_t_max,
				"scheduler_patience": self.scheduler_patience,
				"scheduler_factor": self.scheduler_factor,
				"min_learning_rate": self.min_learning_rate,
				"label_smoothing": self.label_smoothing,
				"grad_clip_norm": self.grad_clip_norm,
				"use_batch_norm": self.use_batch_norm,
				"patience": self.patience,
				"validation_split": self.validation_split,
				"random_state": self.random_state,
			},
			"training_history": self.history,
			"best_epoch": self.best_epoch,
			"best_val_loss": self.best_val_loss,
		}

	@classmethod
	def from_artifact(cls, payload: dict[str, Any], device: str | None = None) -> TorchMLPClassifier:
		config = payload["model_config"]
		model = cls(
			input_dim=int(config["input_dim"]),
			num_classes=int(config["num_classes"]),
			hidden_dims=tuple(config["hidden_dims"]),
			dropout=float(config["dropout"]),
			learning_rate=float(config["learning_rate"]),
			batch_size=int(config["batch_size"]),
			epochs=int(config["epochs"]),
			weight_decay=float(config["weight_decay"]),
			optimizer_name=str(config.get("optimizer_name", "adamw")),
			scheduler_name=str(config.get("scheduler_name", "none")),
			scheduler_t_max=config.get("scheduler_t_max"),
			scheduler_patience=int(config.get("scheduler_patience", 2)),
			scheduler_factor=float(config.get("scheduler_factor", 0.5)),
			min_learning_rate=float(config.get("min_learning_rate", 1e-6)),
			label_smoothing=float(config.get("label_smoothing", 0.0)),
			grad_clip_norm=float(config.get("grad_clip_norm", 0.0)),
			use_batch_norm=bool(config.get("use_batch_norm", True)),
			patience=int(config["patience"]),
			validation_split=float(config["validation_split"]),
			random_state=int(config["random_state"]),
			device=device,
		)
		state_dict = payload["model_state_dict"]
		model.model.load_state_dict(state_dict)
		model.model.to(model.device)
		model.history = payload.get("training_history", model.history)
		model.best_epoch = int(payload.get("best_epoch", -1))
		model.best_val_loss = float(payload.get("best_val_loss", float("inf")))
		model.is_fitted = True
		return model


def build_mlp_model(
	input_dim: int,
	num_classes: int,
	random_state: int = 42,
	hidden_layer_sizes: tuple[int, ...] = (512, 256, 128),
	dropout: float = 0.3,
	max_iter: int = 60,
	batch_size: int = 1024,
	learning_rate_init: float = 1e-3,
	weight_decay: float = 1e-5,
	optimizer_name: str = "adamw",
	scheduler_name: str = "none",
	scheduler_t_max: int | None = None,
	scheduler_patience: int = 2,
	scheduler_factor: float = 0.5,
	min_learning_rate: float = 1e-6,
	label_smoothing: float = 0.0,
	grad_clip_norm: float = 0.0,
	use_batch_norm: bool = True,
) -> TorchMLPClassifier:
	hidden_dims = tuple(hidden_layer_sizes)
	return TorchMLPClassifier(
		input_dim=input_dim,
		num_classes=num_classes,
		hidden_dims=hidden_dims,
		dropout=dropout,
		learning_rate=learning_rate_init,
		batch_size=batch_size,
		epochs=max_iter,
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
		random_state=random_state,
	)


def save_artifact(path: str | Path, payload: dict[str, Any]) -> None:
	path_obj = Path(path)
	path_obj.parent.mkdir(parents=True, exist_ok=True)
	joblib.dump(payload, path_obj)


def load_artifact(path: str | Path) -> dict[str, Any]:
	return joblib.load(path)
