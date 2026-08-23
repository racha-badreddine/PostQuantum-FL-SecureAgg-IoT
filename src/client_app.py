from __future__ import annotations

from flwr.client import Client, ClientApp
from flwr.client.mod.secure_aggregation import secagg_mod
from flwr.common import Context, Message
from flwr.common.secure_aggregation.secaggplus_constants import RECORD_KEY_CONFIGS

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


def flower_secagg_optional_mod(msg: Message, context: Context, call_next):
	state = shared.get_or_prepare_state(shared.resolve_config_path_from_context(context))
	if (
		str(state.config.get("aggregation", "")).lower() == "flower_secagg"
		and RECORD_KEY_CONFIGS in msg.content.config_records
	):
		return secagg_mod(msg, context, call_next)
	return call_next(msg, context)


app = ClientApp(client_fn=client_fn, mods=[flower_secagg_optional_mod])
