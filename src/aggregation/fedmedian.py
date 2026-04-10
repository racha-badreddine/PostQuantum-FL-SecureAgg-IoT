from __future__ import annotations

import numpy as np

from src.aggregation.base import Aggregator, AggregationContext


class FedMedianAggregator(Aggregator):
    """Coordinate-wise median aggregation (Yin et al., 2018).

    Instead of a weighted mean, each parameter is set to the median across
    all client values.  This makes aggregation robust to Byzantine clients:
    up to ⌊(n−1)/2⌋ corrupted clients cannot shift the result beyond the
    range of the honest majority.

    Note: sample counts are intentionally *not* used — median is
    count-agnostic by design.  A client with more samples gets no more
    influence than one with fewer, which is both the strength (robustness)
    and the limitation (ignores data quantity) of this method.

    Complexity: O(n · p) time, O(n · p) space, where n = clients, p = params.
    For large models consider chunked computation if memory is tight.
    """

    def aggregate(
        self,
        updates: list[list[np.ndarray]],
        context: AggregationContext,
    ) -> list[np.ndarray]:
        if not updates:
            raise ValueError("FedMedianAggregator: received empty updates list.")

        num_layers = len(updates[0])
        result: list[np.ndarray] = []

        for layer_idx in range(num_layers):
            # Stack layer tensors: shape (num_clients, *layer_shape)
            stacked = np.stack(
                [updates[c][layer_idx].astype(np.float64) for c in range(len(updates))],
                axis=0,
            )
            median = np.median(stacked, axis=0)
            result.append(median.astype(updates[0][layer_idx].dtype))

        return result
