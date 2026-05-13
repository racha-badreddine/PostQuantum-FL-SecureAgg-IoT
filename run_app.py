from __future__ import annotations

import argparse
import base64
import os
import subprocess
import sys

import flwr as fl

from src.client_app import app as client_app
from src.server_app import app as server_app
from src import shared


def ensure_secagg_server_auth_material() -> None:
	if os.environ.get("SECAGG_SERVER_AUTH_PK_B64") and os.environ.get("SECAGG_SERVER_AUTH_SK_B64"):
		return
	try:
		from SecAgg.python_bindings.secagg_ctypes import is_available, sign_keygen
	except Exception:
		return
	if not is_available():
		return
	sign_pk, sign_sk = sign_keygen()
	os.environ["SECAGG_SERVER_AUTH_PK_B64"] = base64.b64encode(sign_pk).decode("ascii")
	os.environ["SECAGG_SERVER_AUTH_SK_B64"] = base64.b64encode(sign_sk).decode("ascii")


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Run Flower ServerApp/ClientApp simulation")
	parser.add_argument("--config", default="./configs/app_config_initial.json", help="Path to app JSON config")
	parser.add_argument(
		"--mode",
		choices=["python", "cli"],
		default="python",
		help="python: in-process run_simulation, cli: run 'flwr run'",
	)
	return parser.parse_args()


def run_python_simulation(cfg: dict) -> None:
	backend_config = {
		"init_args": {
			"include_dashboard": False,
		},
		"client_resources": {
			"num_cpus": float(cfg.get("num_cpus_per_client", 1)),
			"num_gpus": float(cfg.get("num_gpus_per_client", 0))
			if str(cfg.get("device", "cpu")).lower().startswith("cuda")
			else 0.0,
		}
	}

	fl.simulation.run_simulation(
		server_app=server_app,
		client_app=client_app,
		num_supernodes=int(cfg["num_clients"]),
		backend_name="ray",
		backend_config=backend_config,

	)


def main() -> None:
	args = parse_args()
	os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")
	# Suppress Ray metrics/events exporter agent errors on Windows
	os.environ.setdefault("RAY_DISABLE_CUSTOM_METRICS", "1")
	os.environ.setdefault("RAY_event_stats", "0")
	shared.set_default_config_path(args.config)
	os.environ["FLOWER_APP_CONFIG_PATH"] = str(shared.resolve_config_path(args.config))
	state = shared.get_or_prepare_state(args.config)
	cfg = state.config
	if str(cfg.get("aggregation", "")).lower() in {"secagg", "pqsecagg"}:
		ensure_secagg_server_auth_material()
	print(
		f"Starting Flower App simulation | model={cfg['model_type']} | rounds={cfg['num_rounds']} | "
		f"clients={cfg['num_clients']} | local_epochs={cfg['local_epochs']} | device={cfg['device']}",
		flush=True,
	)

	if args.mode == "cli":
		run_cfg = f"config_path='{args.config}'"
		cmd = [
			"flwr",
			"run",
			".",
			"--run-config",
			run_cfg,
			"--stream",
		]
		try:
			subprocess.run(cmd, check=True)
			return
		except subprocess.CalledProcessError as exc:
			if sys.platform.startswith("win"):
				print(
					"[warn] flwr CLI mode failed on this Windows setup. "
					"Falling back to in-process simulation mode.",
					flush=True,
				)
			else:
				raise exc

	simulation_interrupted = False
	try:
		run_python_simulation(cfg)
	except KeyboardInterrupt:
		simulation_interrupted = True
		print(
			"[warn] Flower simulation interrupted during shutdown. "
			"Attempting to persist the latest available model and metrics.",
			flush=True,
		)

	if shared.LatestModelStore.latest_global_ndarrays is not None and state.centralized_history:
		shared.persist_final_artifacts(state)
		final = state.centralized_history[-1]
		status = "Latest available metrics" if simulation_interrupted else "Final metrics"
		print(
			f"{status} | acc={final['accuracy']:.4f} | "
			f"bal_acc={final['balanced_accuracy']:.4f} | f1_macro={final['f1_macro']:.4f}",
			flush=True,
		)
	elif simulation_interrupted:
		print(
			"[warn] Simulation stopped before any global model checkpoint was available.",
			flush=True,
		)
		raise SystemExit(130)


if __name__ == "__main__":
	main()
