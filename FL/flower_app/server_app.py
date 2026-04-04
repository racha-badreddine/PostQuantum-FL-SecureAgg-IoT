from __future__ import annotations

from typing import Any

import flwr as fl
from flwr.common import Context, FitRes, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

try:
	from FL.flower_app import shared
	from FL.flower_app.strategy_hooks import AggregationHook, AggregationHookContext, NoOpAggregationHook
except ImportError:
	import shared
	from strategy_hooks import AggregationHook, AggregationHookContext, NoOpAggregationHook


class HookedFedAvg(FedAvg):
	def __init__(self, hook: AggregationHook | None = None, *args, **kwargs):
		super().__init__(*args, **kwargs)
		self.hook = hook or NoOpAggregationHook()

	def aggregate_fit(
		self,
		server_round: int,
		results: list[tuple[ClientProxy, FitRes]],
		failures: list[BaseException] | list[tuple[ClientProxy, FitRes]],
	):
		if results:
			updates = [parameters_to_ndarrays(fit_res.parameters) for _, fit_res in results]
			updates = self.hook.before_aggregate(updates, AggregationHookContext(server_round=server_round))
			if len(updates) == len(results):
				for idx, (_, fit_res) in enumerate(results):
					fit_res.parameters = ndarrays_to_parameters(updates[idx])

		agg_parameters, agg_metrics = super().aggregate_fit(server_round, results, failures)
		if agg_parameters is None:
			return agg_parameters, agg_metrics

		agg_ndarrays = parameters_to_ndarrays(agg_parameters)
		agg_ndarrays = self.hook.after_aggregate(agg_ndarrays, AggregationHookContext(server_round=server_round))
		return ndarrays_to_parameters(agg_ndarrays), agg_metrics


# Replace with your future secure aggregation implementation.
AGGREGATION_HOOK: AggregationHook = NoOpAggregationHook()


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

	strategy = HookedFedAvg(
		hook=AGGREGATION_HOOK,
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
