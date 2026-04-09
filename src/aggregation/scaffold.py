from __future__ import annotations

import numpy as np

from src.aggregation.base import Aggregator, AggregationContext
from src.aggregation._serialization import decode_arrays, encode_arrays


class ScaffoldAggregator(Aggregator):
    """SCAFFOLD — Stochastic Controlled Averaging (Karimireddy et al., 2020).

    Corrects for client drift caused by heterogeneous data (non-IID) by
    maintaining a global control variate ``c`` (server) and per-client
    control variates ``c_i`` (clients).

    ── Protocol summary ────────────────────────────────────────────────────

    Initialisation
        c  = 0  (server control variate, same shape as global model)
        c_i = 0 for all i  (stored implicitly; clients send delta_c_i)

    Each round r:
        Server → Client (via get_fit_config):
            • global model parameters  w_r        (handled by Flower)
            • server control variate   c_r        (encoded as bytes)

        Client local update (flower_runtime.py, TorchFlowerClient.fit):
            For K local steps:
                g_t = ∇L_i(w_t) − c_i + c_r
                w_{t+1} = w_t − η · g_t

            After K steps:
                delta_w_i   = w_r − w_{K}
                delta_c_i   = delta_w_i / (K · η) − c_r + c_i
                (= Option II update from the paper)

            Return in metrics:  delta_c_i encoded as bytes

        Server aggregation (this class, aggregate + process_fit_result):
            Δc   = (1/n) Σ_i delta_c_i
            c_{r+1}  = c_r + (n_sampled / n_total) · Δc
            w_{r+1}  = w_r − server_lr · (1/n) Σ_i delta_w_i

    ── Flower integration notes ────────────────────────────────────────────
    Flower's ``FedAvg.aggregate_fit`` computes the weighted-mean of
    client parameters before calling our ``aggregate()``.  We need the
    *delta_w* sum, not the raw parameter sum, so we override the full
    aggregation step in ``AggregatingFedAvg`` (server_app.py) using this
    class.

    Control variates are exchanged through ``FitIns.config`` (bytes) and
    ``FitRes.metrics`` (bytes), both supported by Flower's native protocol.
    """

    def __init__(self, num_clients: int, server_lr: float = 1.0):
        """
        Args:
            num_clients:  Total number of clients (needed to size c and c_i).
            server_lr:    Server-side learning rate applied to the average
                          gradient correction.  1.0 matches the original paper.
        """
        if num_clients <= 0:
            raise ValueError("num_clients must be > 0")
        self.num_clients = num_clients
        self.server_lr = server_lr

        # Initialised lazily on first round when we know parameter shapes.
        self._c: list[np.ndarray] | None = None          # server control variate
        # delta_c_i received from clients this round
        self._round_delta_c: dict[int, list[np.ndarray]] = {}

    # ── Lazy initialisation ───────────────────────────────────────────────

    def _init_control_variate(self, reference: list[np.ndarray]) -> None:
        self._c = [np.zeros_like(arr, dtype=np.float64) for arr in reference]

    # ── Flower hooks ──────────────────────────────────────────────────────

    def get_fit_config(self, _client_id: int, _server_round: int) -> dict:
        if self._c is None:
            return {}
        return {"scaffold_c": encode_arrays(self._c)}

    def process_fit_result(self, client_id: int, metrics: dict) -> None:
        raw = metrics.get("scaffold_delta_c")
        if raw is None or not isinstance(raw, bytes):
            return
        self._round_delta_c[client_id] = decode_arrays(raw)

    # ── Aggregation ───────────────────────────────────────────────────────

    def aggregate(
        self,
        updates: list[list[np.ndarray]],
        context: AggregationContext,
    ) -> list[np.ndarray]:
        if not updates:
            raise ValueError("ScaffoldAggregator: received empty updates list.")

        if self._c is None:
            self._init_control_variate(updates[0])

        num_layers = len(updates[0])
        total = context.total_samples
        if total == 0:
            raise ValueError("ScaffoldAggregator: total sample count is 0.")

        # Weighted-mean of client model parameters (same as FedAvg)
        avg_params: list[np.ndarray] = [
            np.zeros_like(updates[0][l], dtype=np.float64) for l in range(num_layers)
        ]
        for client_update, weight in zip(updates, context.client_weights):
            scale = weight / total
            for l in range(num_layers):
                avg_params[l] += client_update[l].astype(np.float64) * scale

        # Update server control variate with received delta_c
        if self._round_delta_c:
            num_received = len(self._round_delta_c)
            avg_delta_c: list[np.ndarray] = [
                np.zeros_like(self._c[l], dtype=np.float64) for l in range(num_layers)
            ]
            for delta_c in self._round_delta_c.values():
                for l in range(num_layers):
                    avg_delta_c[l] += delta_c[l].astype(np.float64) / num_received

            participation_ratio = context.num_clients / self.num_clients
            for l in range(num_layers):
                self._c[l] += participation_ratio * avg_delta_c[l]

        # Clear per-round buffer
        self._round_delta_c = {}

        return [avg_params[l].astype(updates[0][l].dtype) for l in range(num_layers)]
