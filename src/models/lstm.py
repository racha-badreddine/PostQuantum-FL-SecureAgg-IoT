from __future__ import annotations

import torch
from torch import nn


class LSTMTabularNet(nn.Module):
	"""LSTM classifier for tabular flows, treating each sample as sequence length 1."""

	def __init__(self, input_dim: int, num_classes: int, dropout: float = 0.2):
		super().__init__()
		self.lstm1 = nn.LSTM(
			input_size=input_dim,
			hidden_size=64,
			num_layers=1,
			batch_first=True,
		)
		self.dropout1 = nn.Dropout(dropout)
		self.lstm2 = nn.LSTM(
			input_size=64,
			hidden_size=32,
			num_layers=1,
			batch_first=True,
		)
		self.dropout2 = nn.Dropout(dropout)
		self.fc1 = nn.Linear(32, 64)
		self.relu = nn.ReLU()
		self.fc_out = nn.Linear(64, num_classes)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		# Expected shape: (batch_size, 1, num_features)
		x, _ = self.lstm1(x)
		x = self.dropout1(x)
		x, _ = self.lstm2(x)
		x = self.dropout2(x)
		x = x[:, -1, :]
		x = self.relu(self.fc1(x))
		return self.fc_out(x)
