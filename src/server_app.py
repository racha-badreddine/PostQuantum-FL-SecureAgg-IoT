from __future__ import annotations

from typing import Any

from flwr.common import Context, FitRes, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from src import shared
from src.aggregation import Aggregator, AggregationContext, FedAvgAggregator


class AggregatingFedAvg(FedAvg):
    """FedAvg strategy with a pluggable aggregation backend.

    The only difference from stock FedAvg is that the weighted-average step
    is delegated to an ``Aggregator`` instance instead of Flower's internal
    ``aggregate()`` helper.  All other FedAvg behaviour (client selection,
    fraction_fit, evaluate_fn, metrics aggregation) is unchanged.

    To change the aggregation algorithm, swap the ``aggregator`` argument —
    nothing else in the FL pipeline needs to change.
    """

    def __init__(self, aggregator: Aggregator, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.aggregator = aggregator

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        _failures: list[BaseException] | list[tuple[ClientProxy, FitRes]],
    ):
        if not results:
            return None, {}

        updates = [parameters_to_ndarrays(fit_res.parameters) for _, fit_res in results]
        weights = [int(fit_res.num_examples) for _, fit_res in results]

        context = AggregationContext(
            server_round=server_round,
            client_weights=weights,
        )
        aggregated = self.aggregator.aggregate(updates, context)

        metrics_aggregated: dict[str, Any] = {}
        if self.fit_metrics_aggregation_fn:
            fit_metrics = [(fit_res.num_examples, fit_res.metrics) for _, fit_res in results]
            metrics_aggregated = self.fit_metrics_aggregation_fn(fit_metrics)

        return ndarrays_to_parameters(aggregated), metrics_aggregated


# ── Swap this one line to change the aggregation backend ──────────────────────
#
#   Classical FedAvg (default):
AGGREGATOR: Aggregator = FedAvgAggregator()
#
#   Post-quantum secure aggregation (future — build pqc/ first):
#   from src.aggregation import PQCSecureAggregator
#   AGGREGATOR: Aggregator = PQCSecureAggregator()
#
# ──────────────────────────────────────────────────────────────────────────────


def weighted_average_metrics(metrics: list[tuple[int, dict[str, Any]]]) -> dict[str, float]:
    if not metrics:
        return {}
    total_examples = sum(int(num_examples) for num_examples, _ in metrics)
    if total_examples <= 0:
        return {}

    agg: dict[str, float] = {}
    for key in metrics[0][1].keys():
        numerator = 0.0
        for num_examples, metric_dict in metrics:
            if key in metric_dict:
                numerator += float(metric_dict[key]) * float(num_examples)
        agg[key] = numerator / float(total_examples)
    return agg


def server_fn(context: Context) -> ServerAppComponents:
    state = shared.get_or_prepare_state(shared.resolve_config_path_from_context(context))
    cfg = state.config

    def evaluate_fn(server_round: int, parameters: list[Any], _config: dict[str, Any]):
        return shared.evaluate_global_model(server_round=server_round, parameters=parameters, state=state)

    strategy = AggregatingFedAvg(
        aggregator=AGGREGATOR,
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
