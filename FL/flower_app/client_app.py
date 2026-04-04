from __future__ import annotations

from flwr.client import Client, ClientApp
from flwr.common import Context

try:
	from FL import flower_runtime as rt
except ImportError:
	import flower_runtime as rt

try:
	from FL.flower_app import shared
except ImportError:
	import shared

# Factory function to create clients, which can be used to load data and model state based on the client context (e.g. client id).
def client_fn(context: Context) -> Client:
	state = shared.get_or_prepare_state(shared.resolve_config_path_from_context(context))
	idx = rt.resolve_client_index(context, int(state.config["num_clients"]))
	x_client, y_client = state.partitions[idx]
	return rt.TorchFlowerClient(
		cid=idx,
		x_client=x_client,
		y_client=y_client,
		input_dim=state.input_dim,
		num_classes=state.num_classes,
		config=state.config,
	).to_client()


app = ClientApp(client_fn=client_fn)
