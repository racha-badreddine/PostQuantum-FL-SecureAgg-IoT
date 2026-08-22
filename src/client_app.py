from __future__ import annotations

from flwr.client import Client, ClientApp
from flwr.common import Context

from src import flower_runtime as rt
from src import shared

def client_fn(context: Context) -> Client:
	state = shared.get_or_prepare_state(shared.resolve_config_path_from_context(context))
	idx = rt.resolve_client_index(context, int(state.config["num_clients"]))
	x_client, y_client = state.partitions[idx]
	profile = state.device_profiles[idx] if state.device_profiles else None
	return rt.TorchFlowerClient(
		cid=idx,
		x_client=x_client,
		y_client=y_client,
		input_dim=state.input_dim,
		num_classes=state.num_classes,
		config=state.config,
		device_profile=profile,
		local_state=getattr(context, "state", None),
	).to_client()


app = ClientApp(client_fn=client_fn)
