from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AggregationHookContext:
	server_round: int


class AggregationHook:
	"""Hook interface for secure/masked aggregation extensions.

	Override methods in a subclass and wire it in server_app.py.
	"""

	def before_aggregate(self, updates: list[list[np.ndarray]], context: AggregationHookContext) -> list[list[np.ndarray]]:
		return updates

	def after_aggregate(self, aggregated: list[np.ndarray], context: AggregationHookContext) -> list[np.ndarray]:
		return aggregated


class NoOpAggregationHook(AggregationHook):
	pass
