from __future__ import annotations

import torch
from torch import nn


class LSTMTabularNet(nn.Module):
	"""LSTM classifier for tabular network-traffic flows (sequence length = 1).

	Architecture rationale for the CICIoT dataset (37 features, 8 classes):

	  input_norm  — LayerNorm per sample over the feature dimension.  Works
	                naturally on (batch, seq, features) tensors and handles
	                per-client distribution shift in federated settings without
	                depending on batch statistics (unlike BatchNorm).

	  lstm1/2     — Hidden sizes 128 / 64 (was 64 / 32).  37 features need
	                enough width to learn the class-discriminative combinations
	                of flag counts, protocol indicators, and traffic statistics.

	  output_norm — LayerNorm(64) after the second LSTM prevents hidden-state
	                drift and stabilises gradients through the head.

	  head        — Monotonically contracting: 64 → 32 → num_classes.
	                The previous head expanded (32 → 64) before contracting,
	                wasting capacity and hurting regularisation.

	  dropout     — Default 0.3 (was 0.2): network traffic data is noisy and
	                federated partitions can be highly skewed.
	"""

	# Expose sizes so TorchLSTMClassifier.to_artifact() can read them.
	HIDDEN_1: int = 128
	HIDDEN_2: int = 64
	HEAD_DIM: int = 32

	def __init__(self, input_dim: int, num_classes: int, dropout: float = 0.3):
		super().__init__()

		# ── Input normalisation ────────────────────────────────────────────
		self.input_norm = nn.LayerNorm(input_dim)

		# ── Recurrent feature extractor ────────────────────────────────────
		self.lstm1 = nn.LSTM(
			input_size=input_dim,
			hidden_size=self.HIDDEN_1,
			num_layers=1,
			batch_first=True,
		)
		self.dropout1 = nn.Dropout(dropout)
		self.lstm2 = nn.LSTM(
			input_size=self.HIDDEN_1,
			hidden_size=self.HIDDEN_2,
			num_layers=1,
			batch_first=True,
		)
		self.output_norm = nn.LayerNorm(self.HIDDEN_2)
		self.dropout2 = nn.Dropout(dropout)

		# ── Classifier head (monotonically contracting) ────────────────────
		self.fc1 = nn.Linear(self.HIDDEN_2, self.HEAD_DIM)
		self.relu = nn.ReLU()
		self.fc_out = nn.Linear(self.HEAD_DIM, num_classes)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		# x: (batch_size, 1, input_dim)
		x = self.input_norm(x)       # (batch, 1, input_dim)
		x, _ = self.lstm1(x)         # (batch, 1, HIDDEN_1)
		x = self.dropout1(x)
		x, _ = self.lstm2(x)         # (batch, 1, HIDDEN_2)
		x = self.output_norm(x)      # stabilise before head
		x = self.dropout2(x)
		x = x[:, -1, :]             # (batch, HIDDEN_2) — last time-step
		x = self.relu(self.fc1(x))  # (batch, HEAD_DIM)
		return self.fc_out(x)        # (batch, num_classes)
