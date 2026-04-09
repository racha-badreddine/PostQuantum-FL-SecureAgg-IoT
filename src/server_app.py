from __future__ import annotations

import time
from typing import Any

from flwr.common import Context, FitIns, FitRes, Parameters, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from src import shared
from src.aggregation import Aggregator, AggregationContext, FedAvgAggregator
from src.aggregation.fedmedian import FedMedianAggregator
from src.aggregation.fedprox import FedProxAggregator
from src.aggregation.scaffold import ScaffoldAggregator


def build_aggregator(cfg: dict[str, Any]) -> Aggregator:
    """Construct the aggregator from the JSON config ``aggregation`` key.

    Supported values:
        fedavg     — weighted mean (McMahan et al., 2017)
        fedmedian  — coordinate-wise median (Yin et al., 2018)
        fedprox    — FedAvg + proximal term on clients (Li et al., 2020)
        scaffold   — variance-reduced with control variates (Karimireddy et al., 2020)
    """
    method = str(cfg.get("aggregation", "fedavg")).lower()
    if method == "fedavg":
        return FedAvgAggregator()
    if method == "fedmedian":
        return FedMedianAggregator()
    if method == "fedprox":
        return FedProxAggregator(mu=float(cfg.get("fedprox_mu", 0.01)))
    if method == "scaffold":
        return ScaffoldAggregator(
            num_clients=int(cfg["num_clients"]),
            server_lr=float(cfg.get("scaffold_server_lr", 1.0)),
        )
    raise ValueError(f"Unknown aggregation method: '{method}'")


class AggregatingFedAvg(FedAvg):
    """FedAvg strategy with a pluggable ``Aggregator`` backend.

    Replaces Flower's internal weighted-mean with ``aggregator.aggregate()``.
    Additionally:
    • Calls ``aggregator.get_fit_config()`` per client to inject per-round
      config (e.g. FedProx μ, SCAFFOLD control variates).
    • Calls ``aggregator.process_fit_result()`` per client before aggregating
      (e.g. SCAFFOLD delta_c from client metrics).
    """

    def __init__(self, aggregator: Aggregator, state: shared.PreparedState, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.aggregator = aggregator
        self._state = state

    # ── Inject per-client fit config ──────────────────────────────────────

    def configure_fit(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager,
    ) -> list[tuple[ClientProxy, FitIns]]:
        fit_pairs = super().configure_fit(server_round, parameters, client_manager)
        result = []
        for proxy, fit_ins in fit_pairs:
            client_id = _resolve_proxy_id(proxy)
            extra = self.aggregator.get_fit_config(client_id, server_round)
            if extra:
                merged = {**fit_ins.config, **extra}
                fit_ins = FitIns(fit_ins.parameters, merged)
            result.append((proxy, fit_ins))
        return result

    # ── Aggregate fit results ─────────────────────────────────────────────

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        _failures: list[BaseException] | list[tuple[ClientProxy, FitRes]],
    ):
        if not results:
            return None, {}

        # Let each aggregator inspect per-client metrics before aggregating
        for proxy, fit_res in results:
            client_id = _resolve_proxy_id(proxy)
            self.aggregator.process_fit_result(client_id, fit_res.metrics)

        updates = [parameters_to_ndarrays(fit_res.parameters) for _, fit_res in results]
        weights = [int(fit_res.num_examples) for _, fit_res in results]
        client_ids = [_resolve_proxy_id(proxy) for proxy, _ in results]

        # Communication cost: bytes of model parameters exchanged this round
        # (uplink from clients + downlink to clients, both directions same size)
        param_bytes = sum(arr.nbytes for arr in updates[0]) if updates else 0
        comm_cost_bytes = param_bytes * len(updates) * 2

        context = AggregationContext(
            server_round=server_round,
            client_weights=weights,
            client_ids=client_ids,
        )
        t0 = time.perf_counter()
        aggregated = self.aggregator.aggregate(updates, context)
        aggregation_latency_s = time.perf_counter() - t0

        metrics_aggregated: dict[str, Any] = {}
        if self.fit_metrics_aggregation_fn:
            fit_metrics = [(fit_res.num_examples, fit_res.metrics) for _, fit_res in results]
            metrics_aggregated = self.fit_metrics_aggregation_fn(fit_metrics)

        self._state.fit_history.append(
            {
                "round": server_round,
                "num_clients": len(results),
                "total_examples": sum(weights),
                "aggregation_latency_s": round(aggregation_latency_s, 6),
                "communication_cost_bytes": comm_cost_bytes,
                "train_loss": metrics_aggregated.get("best_val_loss"),
                **{k: v for k, v in metrics_aggregated.items() if k != "best_val_loss"},
            }
        )
        print(
            f"[round {server_round:03d}] agg_latency={aggregation_latency_s*1000:.1f}ms "
            f"comm_cost={comm_cost_bytes/1024:.1f}KB",
            flush=True,
        )

        return ndarrays_to_parameters(aggregated), metrics_aggregated


def _resolve_proxy_id(proxy: ClientProxy) -> int:
    """Extract a stable integer ID from a ClientProxy."""
    node_config = getattr(proxy, "node_config", {}) or {}
    for key in ("partition-id", "partition_id", "cid"):
        if key in node_config:
            return int(node_config[key])
    return int(getattr(proxy, "node_id", 0))


def weighted_average_metrics(metrics: list[tuple[int, dict[str, Any]]]) -> dict[str, float]:
    if not metrics:
        return {}
    total_examples = sum(int(num_examples) for num_examples, _ in metrics)
    if total_examples <= 0:
        return {}

    agg: dict[str, float] = {}
    for key in metrics[0][1].keys():
        # Skip bytes payloads (e.g. scaffold_delta_c) — not meaningful to average
        if isinstance(metrics[0][1][key], bytes):
            continue
        try:
            numerator = sum(
                float(metric_dict[key]) * float(num_examples)
                for num_examples, metric_dict in metrics
                if key in metric_dict
            )
            agg[key] = numerator / float(total_examples)
        except (TypeError, ValueError):
            pass
    return agg


def server_fn(context: Context) -> ServerAppComponents:
    state = shared.get_or_prepare_state(shared.resolve_config_path_from_context(context))
    cfg = state.config

    aggregator = build_aggregator(cfg)

    def evaluate_fn(server_round: int, parameters: list[Any], _config: dict[str, Any]):
        return shared.evaluate_global_model(server_round=server_round, parameters=parameters, state=state)

    strategy = AggregatingFedAvg(
        aggregator=aggregator,
        state=state,
        fraction_fit=float(cfg["fraction_fit"]),
        fraction_evaluate=float(cfg["fraction_evaluate"]),
        min_fit_clients=int(cfg["num_clients"]),
        min_evaluate_clients=int(cfg["num_clients"]),
        min_available_clients=int(cfg["num_clients"]),
        evaluate_fn=evaluate_fn,
        fit_metrics_aggregation_fn=weighted_average_metrics,
        evaluate_metrics_aggregation_fn=weighted_average_metrics,
    )
    server_config = ServerConfig(num_rounds=int(cfg["num_rounds"]))
    return ServerAppComponents(strategy=strategy, config=server_config)


app = ServerApp(server_fn=server_fn)
