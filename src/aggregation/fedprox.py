from __future__ import annotations

import numpy as np

from src.aggregation.base import Aggregator, AggregationContext


class FedProxAggregator(Aggregator):
    """FedProx server-side aggregation (Li et al., 2020).

    The server aggregation step is *identical* to FedAvg (weighted mean).
    FedProx's key contribution is the **proximal term** added to the client
    loss during local training, which constrains updates to stay near the
    global model:

        L_i^prox(w) = L_i(w) + (μ/2) · ‖w − w_global‖²

    This class handles the server side.  The proximal term is applied in
    ``TorchFlowerClient.fit()`` (see ``flower_runtime.py``) when the config
    key ``"fedprox_mu"`` is present and > 0.

    ``get_fit_config`` injects μ into every client's FitIns so that
    ``TorchFlowerClient`` can add the proximal penalty without any extra
    wiring in ``server_app.py``.
    """

    def __init__(self, mu: float = 0.01):
        if mu < 0:
            raise ValueError("FedProx mu must be >= 0")
        self.mu = mu

    def get_fit_config(self, _client_id: int, _server_round: int) -> dict:
        return {"fedprox_mu": float(self.mu)}

    def aggregate(
        self,
        updates: list[list[np.ndarray]],
        context: AggregationContext,
    ) -> list[np.ndarray]:
        total = context.total_samples
        if total == 0:
            raise ValueError("FedProxAggregator: total sample count is 0.")

        num_layers = len(updates[0])
        result: list[np.ndarray] = [
            np.zeros_like(updates[0][layer_idx], dtype=np.float64)
            for layer_idx in range(num_layers)
        ]

        for client_update, weight in zip(updates, context.client_weights):
            scale = weight / total
            for layer_idx in range(num_layers):
                result[layer_idx] += client_update[layer_idx].astype(np.float64) * scale

        return [result[i].astype(updates[0][i].dtype) for i in range(num_layers)]
