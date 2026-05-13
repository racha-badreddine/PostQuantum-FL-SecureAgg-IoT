from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class AggregationContext:
    """Metadata passed to the aggregator for each FL round.

    Attributes:
        server_round:   Current federation round (1-indexed).
        client_weights: Training sample counts; index i matches updates[i].
        client_ids:     Resolved partition IDs for each client.
    """

    server_round: int
    client_weights: list[int]
    client_ids: list[int] = field(default_factory=list)

    @property
    def total_samples(self) -> int:
        return sum(self.client_weights)

    @property
    def num_clients(self) -> int:
        return len(self.client_weights)


class Aggregator(ABC):
    """Abstract interface for FL model-update aggregation.

    Subclass contract
    ─────────────────
    Required:  ``aggregate()``
    Optional:  ``get_fit_config()``, ``process_fit_result()``

    The two optional hooks allow an algorithm to exchange per-round,
    per-client data with clients without touching any other FL plumbing:

    * ``get_fit_config(client_id, server_round)``  — server → client config
      injected into each ``FitIns`` before clients train.

    * ``process_fit_result(client_id, metrics)``   — client → server data
      extracted from each ``FitRes`` before ``aggregate()`` is called.

    Swap guide (server_app.py)::

        AGGREGATOR: Aggregator = FedAvgAggregator()      # baseline
        AGGREGATOR: Aggregator = FedMedianAggregator()   # robust
        AGGREGATOR: Aggregator = FedProxAggregator(mu=0.01)
        AGGREGATOR: Aggregator = ScaffoldAggregator(...)
        AGGREGATOR: Aggregator = SecAggAggregator(n)     # PQ secure aggregation
    """

    @abstractmethod
    def aggregate(
        self,
        updates: list[list[np.ndarray]],
        context: AggregationContext,
    ) -> list[np.ndarray]:
        """Aggregate per-client model updates into one global update.

        Args:
            updates: ``updates[i]`` is a list of numpy arrays (one per layer)
                     matching ``context.client_weights[i]``.
            context: Round metadata — sample counts, round number, client IDs.

        Returns:
            Aggregated parameters as a list of numpy arrays with the same
            shape/dtype structure as a single client's update.
        """

    # ── Optional per-round client-communication hooks ─────────────────────

    def get_fit_config(self, _client_id: int, _server_round: int) -> dict:
        """Return extra key-value pairs to include in this client's FitIns.

        Flower ``Config`` values must be ``bool | bytes | float | int | str``.
        Use ``bytes`` (e.g. via ``_serialization.encode_arrays``) for numpy
        arrays (SCAFFOLD control variates, etc.).
        """
        return {}

    def process_fit_result(self, _client_id: int, _metrics: dict) -> None:
        """Process per-client data returned in FitRes metrics.

        Called once per client, for each round, *before* ``aggregate()``.
        Implementations should extract and store whatever they need (e.g.
        SCAFFOLD delta_c) from the ``metrics`` dict.
        """
