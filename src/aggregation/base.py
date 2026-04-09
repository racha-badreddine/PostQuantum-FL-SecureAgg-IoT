from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class AggregationContext:
    """Metadata passed to the aggregator for each FL round.

    Attributes:
        server_round:   Current federation round number (1-indexed).
        client_weights: Number of training samples each client used.
                        Index i corresponds to updates[i] in aggregate().
        client_ids:     Optional client identifiers (e.g. node IDs),
                        useful for audit logging or selective aggregation.
    """

    server_round: int
    client_weights: list[int]
    client_ids: list[str] | None = None

    @property
    def total_samples(self) -> int:
        return sum(self.client_weights)

    @property
    def num_clients(self) -> int:
        return len(self.client_weights)


class Aggregator(ABC):
    """Abstract interface for FL model-update aggregation.

    This is the **single integration point** for swapping the aggregation
    backend.  The current default is FedAvgAggregator (plain weighted mean).
    The planned replacement is PQCSecureAggregator (C-based post-quantum
    masking protocol — see pqc/ and src/aggregation/pqc_stub.py).

    Minimal subclass contract
    ─────────────────────────
    Implement ``aggregate()``.  Everything else in the FL pipeline
    (client selection, training, evaluation, artifact saving) is unchanged.

    Example swap (server_app.py)::

        # Before
        AGGREGATOR: Aggregator = FedAvgAggregator()

        # After — one line to switch to post-quantum aggregation
        AGGREGATOR: Aggregator = PQCSecureAggregator()
    """

    @abstractmethod
    def aggregate(
        self,
        updates: list[list[np.ndarray]],
        context: AggregationContext,
    ) -> list[np.ndarray]:
        """Aggregate per-client model updates into a single global update.

        Args:
            updates: Per-client parameter lists.  ``updates[i]`` is a list
                     of numpy arrays (one array per model layer / tensor),
                     matching ``context.client_weights[i]``.
            context: Round metadata — sample counts, round number, etc.

        Returns:
            Aggregated model parameters as a list of numpy arrays with the
            same shape/dtype structure as a single client's update.
        """
