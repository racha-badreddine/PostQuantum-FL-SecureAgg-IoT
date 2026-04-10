from __future__ import annotations

import numpy as np

from src.aggregation.base import Aggregator, AggregationContext


class FedAvgAggregator(Aggregator):
    """Federated Averaging — weighted mean of client updates.

    Implements the aggregation step from McMahan et al. (2017):

        w_global = Σ_i  (n_i / N) · w_i

    where ``n_i`` is client i's sample count and ``N = Σ n_i``.

    This is the classical baseline.  It makes no privacy guarantees —
    a curious server can inspect individual updates before they are
    combined.  Replace with PQCSecureAggregator when the C-based
    masking layer is ready.
    """

    def aggregate(
        self,
        updates: list[list[np.ndarray]],
        context: AggregationContext,
    ) -> list[np.ndarray]:
        total = context.total_samples
        if total == 0:
            raise ValueError(
                "FedAvgAggregator: total sample count is 0; cannot aggregate."
            )

        num_layers = len(updates[0])
        result: list[np.ndarray] = [
            np.zeros_like(updates[0][layer_idx], dtype=np.float64)
            for layer_idx in range(num_layers)
        ]

        for client_update, weight in zip(updates, context.client_weights):
            scale = weight / total
            for layer_idx in range(num_layers):
                result[layer_idx] += client_update[layer_idx].astype(np.float64) * scale

        # Cast each layer back to the original client dtype (e.g. float32)
        return [
            result[i].astype(updates[0][i].dtype) for i in range(num_layers)
        ]
