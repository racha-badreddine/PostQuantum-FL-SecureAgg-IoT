from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

# Ensure project root is importable when running via `flwr run`.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(_REPO_ROOT))

from src import flower_runtime as rt
from src.device_profiles import DeviceProfile, assign_profiles, profile_summary, profiles_from_assignment
from src.resource_model import (
	RESOURCE_MODEL_MODE,
	dropout_expectations,
	dropout_realization_summary,
	legacy_mj_conversions,
)

try:
	from src.flower_secagg_baseline import metadata as flower_secagg_metadata
except Exception:  # pragma: no cover - optional during partial imports
	flower_secagg_metadata = None

from utils.dataset import list_csv_files, sample_rows_from_files
from utils.model import save_artifact
from utils.preprocess import encode_labels, fit_transform_features, preprocess_sampled_dataframe


_DEFAULT_CONFIG_PATH = str((_REPO_ROOT / "configs" / "app_config_initial.json").resolve())
_STATE_CACHE: dict[str, "PreparedState"] = {}


def get_available_ram_bytes() -> int | None:
	"""Return available system RAM in bytes, or None if unavailable."""
	# Prefer psutil if installed in the user's environment.
	try:
		import psutil  # type: ignore

		return int(psutil.virtual_memory().available)
	except Exception:
		pass

	# Windows fallback via GlobalMemoryStatusEx
	if sys.platform.startswith("win"):
		try:
			import ctypes

			class _MEMORYSTATUSEX(ctypes.Structure):
				_fields_ = [
					("dwLength", ctypes.c_ulong),
					("dwMemoryLoad", ctypes.c_ulong),
					("ullTotalPhys", ctypes.c_ulonglong),
					("ullAvailPhys", ctypes.c_ulonglong),
					("ullTotalPageFile", ctypes.c_ulonglong),
					("ullAvailPageFile", ctypes.c_ulonglong),
					("ullTotalVirtual", ctypes.c_ulonglong),
					("ullAvailVirtual", ctypes.c_ulonglong),
					("ullAvailExtendedVirtual", ctypes.c_ulonglong),
				]

			status = _MEMORYSTATUSEX()
			status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
			ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
			if ok:
				return int(status.ullAvailPhys)
		except Exception:
			return None

	# POSIX fallback
	try:
		if hasattr(os, "sysconf"):
			pages = int(os.sysconf("SC_AVPHYS_PAGES"))
			page_size = int(os.sysconf("SC_PAGE_SIZE"))
			if pages > 0 and page_size > 0:
				return pages * page_size
	except Exception:
		return None

	return None


def _resolve_sample_size_auto(
	config: dict[str, Any],
	available_ram_bytes: int,
) -> int:
	"""Compute RAM-safe sample size using the configured auto-sizing policy."""
	ram_fraction = float(config["sample_size_auto_ram_fraction"])
	reserve_mb = int(config["sample_size_auto_reserve_mb"])
	overhead = float(config["sample_size_auto_overhead_factor"])
	feature_hint = int(config["sample_size_auto_feature_hint"])
	auto_min = int(config["sample_size_auto_min"])
	auto_max = config.get("sample_size_auto_max")
	auto_max_int = int(auto_max) if auto_max is not None else None

	bytes_per_sample = max(1, int(feature_hint * 8 * overhead))
	budget_bytes = int(available_ram_bytes * ram_fraction) - (reserve_mb * 1024 * 1024)
	if budget_bytes <= 0:
		return max(1, auto_min)

	estimated = max(1, budget_bytes // bytes_per_sample)
	if auto_max_int is not None:
		estimated = min(estimated, auto_max_int)
	return max(1, max(auto_min, estimated))


def resolve_sample_size(config: dict[str, Any]) -> int:
	"""Resolve effective sample_size from fixed or auto mode."""
	mode = str(config.get("sample_size_mode", "fixed")).lower()
	fixed = max(1, int(config.get("sample_size", 1)))
	if mode != "auto":
		return fixed

	available = get_available_ram_bytes()
	if available is None:
		print(
			"[sample_size:auto] available RAM not detectable; using fixed sample_size.",
			flush=True,
		)
		return fixed

	resolved = _resolve_sample_size_auto(config=config, available_ram_bytes=available)
	if resolved < fixed:
		print(
			f"[sample_size:auto] resolved={resolved:,} (lower than fixed={fixed:,}) "
			"to stay within RAM budget.",
			flush=True,
		)
	else:
		print(
			f"[sample_size:auto] resolved={resolved:,} from available RAM "
			f"(~{available / (1024**3):.2f} GiB available).",
			flush=True,
		)
	return resolved


@dataclass
class PreparedState:
	config: dict[str, Any]
	partitions: list[tuple[np.ndarray, np.ndarray]]
	x_test: np.ndarray
	y_test: np.ndarray
	input_dim: int
	num_classes: int
	scaler: Any
	label_encoder: Any
	feature_columns: list[str]
	prep_stats: dict[str, Any]
	centralized_history: list[dict[str, Any]]
	device_profiles: list[DeviceProfile] = field(default_factory=list)
	fit_history: list[dict[str, Any]] = field(default_factory=list)
	training_start_time: float = field(default_factory=time.time)


class LatestModelStore:
	latest_global_ndarrays: list[np.ndarray] | None = None


def set_default_config_path(path: str) -> None:
	global _DEFAULT_CONFIG_PATH
	_DEFAULT_CONFIG_PATH = str(resolve_config_path(path))


def get_default_config_path() -> str:
	return _DEFAULT_CONFIG_PATH


def resolve_config_path(config_path: str) -> Path:
	raw = Path(config_path)
	if raw.is_absolute():
		return raw

	module_dir = Path(__file__).resolve().parent
	candidates = [
		raw,
		Path.cwd() / raw,
		_REPO_ROOT / raw,
		module_dir / raw,
		_REPO_ROOT / "configs" / raw,
	]
	for candidate in candidates:
		if candidate.exists():
			return candidate.resolve()

	# Keep a stable absolute fallback for clearer errors.
	return (_REPO_ROOT / raw).resolve()


def resolve_config_path_from_context(context: Any) -> str | None:
	run_cfg = getattr(context, "run_config", {}) or {}
	config_path = run_cfg.get("config_path") or run_cfg.get("config-path")
	if isinstance(config_path, str) and config_path.strip():
		return config_path.strip()
	env_config_path = os.environ.get("FLOWER_APP_CONFIG_PATH", "").strip()
	if env_config_path:
		return env_config_path
	return None


def load_config(config_path: str) -> dict[str, Any]:
	path = resolve_config_path(config_path)
	if not path.exists():
		raise FileNotFoundError(f"Flower app config not found: {path}")
	with path.open("r", encoding="utf-8") as handle:
		loaded = json.load(handle)
	if not isinstance(loaded, dict):
		raise ValueError("Flower app config must be a JSON object")
	return loaded


def default_run_log_path(artifact_path: str) -> str:
	stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
	artifact_stem = Path(artifact_path).stem
	return str(Path("./artifacts/logs") / f"{artifact_stem}_{stamp}.json")


def normalize_config(loaded: dict[str, Any], config_path: str) -> dict[str, Any]:
	defaults: dict[str, Any] = {
		"config": config_path,
		"model_type": "lstm",
		"dataset_dir": "./data/MERGED_CSV",
		"label_column": "Label",
		"label_mode": 8,
		"sample_size": 300000,
		"sample_size_mode": "fixed",          # fixed | auto
		"sample_size_auto_ram_fraction": 0.60, # % of available RAM usable for sampled arrays
		"sample_size_auto_reserve_mb": 1024,   # reserve RAM for OS/other processes
		"sample_size_auto_overhead_factor": 6.0,
		"sample_size_auto_feature_hint": 40,   # CICIoT numeric-feature estimate
		"sample_size_auto_min": 10000,
		"sample_size_auto_max": None,
		"test_size": 0.2,
		"random_state": 42,
		"profile_seed": None,
		"dropout_seed": None,
		"training_seed": None,
		"data_partition_seed": None,
		"drop_columns": [],
		"num_rounds": 50,
		"num_clients": 10,
		"local_epochs": 5,
		"batch_size": 128,
		"learning_rate": 1e-3,
		"weight_decay": 1e-4,
		"optimizer": "adam",
		"scheduler": "none",
		"scheduler_t_max": None,
		"scheduler_patience": 3,
		"scheduler_factor": 0.5,
		"min_learning_rate": 1e-6,
		"label_smoothing": 0.0,
		"aggregation": "fedavg",      # fedavg | fedmedian | fedprox | scaffold | pqsecagg | flower_secagg
		"fedprox_mu": 0.01,           # FedProx: proximal term coefficient
		"scaffold_server_lr": 1.0,    # SCAFFOLD: server-side learning rate for control update
		"flower_secagg_threshold": 7,
		"flower_secagg_max_weight": 40004.0,
		"flower_secagg_clipping_range": 8.0,
		"flower_secagg_quantization_range": 4194304,
		"flower_secagg_modulus_range": 2147483648,
		"flower_secagg_protocol_origin": "Bonawitz et al. CCS 2017",
		"flower_secagg_implementation": "Flower 1.28 SecAgg",
		"partition": "device_group",
		"no_class_weights": False,
		"class_weight_power": 0.5,
		"class_weight_clip_max": 50.0,
		"hidden_layer_sizes": [128, 64],
		"cnn_channels": [64, 128, 256],
		"cnn_kernel_size": 5,
		"cnn_stride": 1,
		"dropout": 0.2,
		"use_batch_norm": True,
		"grad_clip_norm": 1.0,
		"log_every": 1,
		"artifact_path": "./artifacts/fl_flower_app_lstm_fedavg_initial.joblib",
		"run_log_path": None,
		"fraction_fit": 1.0,
		"fraction_evaluate": 1.0,
		"secagg_refresh_interval": 10,
		"secagg_collect_keys_once": False,
		"device": "auto",
		"use_gpu": True,
		"gpu_id": 0,
		"num_cpus_per_client": 1,
		"num_gpus_per_client": 0.25,
		"disable_cudnn_for_lstm": True,
		# ── Resource-constrained device simulation ───────────────────────────
		"device_heterogeneity": True,      # enable profile-based simulation
		"simulate_dropout": False,          # True → unavailable clients raise & are counted as failures
		"secagg_dropout_phase": "full_round",  # full_round or post_setup (drop only after collect_shares)
		"device_distribution": None,        # null = DEFAULT_DISTRIBUTION; or list of [name, weight] pairs
		"profile_assignment": None,         # explicit per-client profile names; overrides sampling weights
		"resource_model_mode": RESOURCE_MODEL_MODE,
		"inject_wallclock_delay": False,
		"isolated_host_local_training_compute_s": None,
		"verbose_system_logging": True,
		"log_active_client_ids": True,
		"log_client_phase_details": True,
	}

	cfg = {**defaults, **loaded}
	for seed_key in ("profile_seed", "dropout_seed", "training_seed", "data_partition_seed"):
		if cfg[seed_key] is None:
			cfg[seed_key] = int(cfg["random_state"])
	cfg["aggregation"] = str(cfg["aggregation"]).lower()
	if cfg["aggregation"] == "secagg":
		cfg["aggregation"] = "pqsecagg"
	_valid_aggregations = {"fedavg", "fedmedian", "fedprox", "scaffold", "pqsecagg", "flower_secagg"}
	if cfg["aggregation"] not in _valid_aggregations:
		raise ValueError(f"aggregation must be one of: {', '.join(sorted(_valid_aggregations))}")
	if int(cfg["num_rounds"]) <= 0:
		raise ValueError("num_rounds must be > 0")
	if int(cfg["num_clients"]) <= 1:
		raise ValueError("num_clients must be > 1")
	if cfg["aggregation"] == "pqsecagg" and int(cfg["num_clients"]) > 10:
		raise ValueError("pqsecagg currently supports at most 10 clients")
	if int(cfg["local_epochs"]) <= 0:
		raise ValueError("local_epochs must be > 0")
	if str(cfg["sample_size_mode"]).lower() not in {"fixed", "auto"}:
		raise ValueError("sample_size_mode must be one of: fixed, auto")
	if float(cfg["sample_size_auto_ram_fraction"]) <= 0 or float(cfg["sample_size_auto_ram_fraction"]) > 1:
		raise ValueError("sample_size_auto_ram_fraction must be in (0, 1]")
	if int(cfg["sample_size_auto_reserve_mb"]) < 0:
		raise ValueError("sample_size_auto_reserve_mb must be >= 0")
	if float(cfg["sample_size_auto_overhead_factor"]) < 1.0:
		raise ValueError("sample_size_auto_overhead_factor must be >= 1.0")
	if int(cfg["sample_size_auto_feature_hint"]) <= 0:
		raise ValueError("sample_size_auto_feature_hint must be > 0")
	if int(cfg["sample_size_auto_min"]) <= 0:
		raise ValueError("sample_size_auto_min must be > 0")
	if cfg["sample_size_auto_max"] is not None and int(cfg["sample_size_auto_max"]) <= 0:
		raise ValueError("sample_size_auto_max must be > 0 when provided")
	if cfg.get("profile_assignment") is not None and len(list(cfg["profile_assignment"])) != int(cfg["num_clients"]):
		raise ValueError("profile_assignment length must equal num_clients")
	if float(cfg["test_size"]) <= 0 or float(cfg["test_size"]) >= 1:
		raise ValueError("test_size must be between 0 and 1")
	if int(cfg.get("secagg_refresh_interval", 10)) <= 0:
		raise ValueError("secagg_refresh_interval must be > 0")
	if int(cfg.get("flower_secagg_threshold", 7)) <= 0:
		raise ValueError("flower_secagg_threshold must be > 0")
	if int(cfg.get("flower_secagg_threshold", 7)) > int(cfg["num_clients"]):
		raise ValueError("flower_secagg_threshold must be <= num_clients")
	if cfg["aggregation"] == "flower_secagg":
		cfg["protocol_origin"] = str(cfg.get("flower_secagg_protocol_origin", "Bonawitz et al. CCS 2017"))
		cfg["implementation"] = str(cfg.get("flower_secagg_implementation", "Flower 1.28 SecAgg"))
		cfg["flower_secagg_note"] = (
			"Uses Flower's built-in SecAgg workflow/mod. Flower 1.28 uses SecP384R1 ECDH, "
			"HKDF-SHA256/Fernet share encryption, Shamir sharing, and Flower integer quantization."
		)
	if cfg["run_log_path"] is None:
		cfg["run_log_path"] = default_run_log_path(str(cfg["artifact_path"]))
	if isinstance(cfg["drop_columns"], str):
		cfg["drop_columns"] = [c.strip() for c in cfg["drop_columns"].split(",") if c.strip()]

	if str(cfg["device"]).lower() == "auto":
		if bool(cfg.get("use_gpu", True)) and torch.cuda.is_available():
			cfg["device"] = f"cuda:{int(cfg.get('gpu_id', 0))}"
		else:
			cfg["device"] = "cpu"

	if str(cfg["device"]).lower().startswith("cuda") and not torch.cuda.is_available():
		print("[warn] CUDA requested but unavailable, falling back to CPU.", flush=True)
		cfg["device"] = "cpu"
	elif bool(cfg.get("device_heterogeneity", True)) and str(cfg["device"]).lower().startswith("cuda"):
		print(
			"[warn] device_heterogeneity is enabled while clients execute on GPU. "
			"This is a hybrid simulation, not strict resource-constrained execution.",
			flush=True,
		)
	return cfg


def partition_device_group(
	x_train: np.ndarray,
	y_train: np.ndarray,
	num_clients: int,
	random_state: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
	rng = np.random.default_rng(random_state)
	client_indices: list[list[int]] = [[] for _ in range(num_clients)]
	for cls in np.unique(y_train):
		cls_idx = np.where(y_train == cls)[0]
		rng.shuffle(cls_idx)
		for client_id, split in enumerate(np.array_split(cls_idx, num_clients)):
			client_indices[client_id].extend(int(v) for v in split)

	partitions: list[tuple[np.ndarray, np.ndarray]] = []
	for client_id in range(num_clients):
		idx = np.asarray(client_indices[client_id], dtype=int)
		if len(idx) == 0:
			continue
		rng.shuffle(idx)
		partitions.append((x_train[idx], y_train[idx]))

	if len(partitions) != num_clients:
		raise ValueError("At least one client got no samples; reduce num_clients or increase sample_size")
	return partitions


def get_or_prepare_state(config_path: str | None = None) -> PreparedState:
	cfg_path = str(resolve_config_path(config_path or _DEFAULT_CONFIG_PATH))
	if cfg_path in _STATE_CACHE:
		return _STATE_CACHE[cfg_path]

	loaded = load_config(cfg_path)
	config = normalize_config(loaded, config_path=cfg_path)

	files = list_csv_files(config["dataset_dir"])
	resolved_sample_size = resolve_sample_size(config)
	config["sample_size_resolved"] = int(resolved_sample_size)
	sampled_df = sample_rows_from_files(
		files,
		sample_size=resolved_sample_size,
		random_state=int(config["data_partition_seed"]),
	)
	x, y, feature_columns, prep_stats = preprocess_sampled_dataframe(
		sampled_df,
		label_column=str(config["label_column"]),
		label_mode=int(config["label_mode"]),
		drop_columns=list(config["drop_columns"]),
	)
	x_train_df, x_test_df, y_train_raw, y_test_raw = train_test_split(
		x,
		y,
		test_size=float(config["test_size"]),
		random_state=int(config["data_partition_seed"]),
		stratify=y,
	)
	x_train, x_test, scaler = fit_transform_features(x_train_df, x_test_df)
	y_train, y_test, label_encoder = encode_labels(y_train_raw, y_test_raw)
	num_clients = int(config["num_clients"])
	partitions = partition_device_group(
		x_train=x_train,
		y_train=y_train,
		num_clients=num_clients,
		random_state=int(config["data_partition_seed"]),
	)

	# Resolve device profiles once per experiment. Explicit assignments are
	# authoritative; sampling weights remain metadata, not fleet shares.
	raw_dist = config.get("device_distribution")
	dist = (
		[(str(name), float(w)) for name, w in raw_dist]
		if isinstance(raw_dist, list)
		else None
	)
	raw_assignment = config.get("profile_assignment")
	if isinstance(raw_assignment, list) and raw_assignment:
		profiles = profiles_from_assignment([str(v) for v in raw_assignment], num_clients=num_clients)
		config["profile_assignment_source"] = "explicit"
	else:
		profiles = assign_profiles(
			num_clients=num_clients,
			distribution=dist,
			random_state=int(config["profile_seed"]),
		)
		config["profile_assignment_source"] = "sampled"
	config["resolved_profile_assignment"] = [p.name for p in profiles]
	config["profile_sampling_weights"] = dist
	print(
		f"[device profiles] {profile_summary(profiles)}",
		flush=True,
	)

	state = PreparedState(
		config=config,
		partitions=partitions,
		x_test=x_test,
		y_test=y_test,
		input_dim=int(x_train.shape[1]),
		num_classes=int(len(label_encoder.classes_)),
		scaler=scaler,
		label_encoder=label_encoder,
		feature_columns=feature_columns,
		prep_stats=prep_stats,
		centralized_history=[],
		device_profiles=profiles,
	)
	_STATE_CACHE[cfg_path] = state
	return state


def evaluate_global_model(
	server_round: int,
	parameters: list[np.ndarray],
	state: PreparedState,
) -> tuple[float, dict[str, float]]:
	LatestModelStore.latest_global_ndarrays = parameters
	model = rt.build_model(
		model_type=str(state.config["model_type"]),
		model_cfg=state.config,
		input_dim=state.input_dim,
		num_classes=state.num_classes,
	)
	rt.set_model_parameters(model, parameters)
	eval_result = model.evaluate(state.x_test, state.y_test)
	pred = model.predict(state.x_test)
	labels = list(range(state.num_classes))
	cm = confusion_matrix(state.y_test, pred, labels=labels).tolist()
	metrics = {
		"accuracy": float(accuracy_score(state.y_test, pred)),
		"balanced_accuracy": float(balanced_accuracy_score(state.y_test, pred)),
		"f1_macro": float(f1_score(state.y_test, pred, average="macro", zero_division=0)),
		"precision_macro": float(precision_score(state.y_test, pred, average="macro", zero_division=0)),
		"recall_macro": float(recall_score(state.y_test, pred, average="macro", zero_division=0)),
	}

	# Convergence: first round within 1% of best accuracy seen so far
	best_so_far = max((h["accuracy"] for h in state.centralized_history), default=0.0)
	convergence_round: int | None = None
	if state.centralized_history:
		final_acc = metrics["accuracy"]
		threshold = 0.01 * max(final_acc, 1e-9)
		for h in state.centralized_history:
			if abs(h["accuracy"] - final_acc) <= threshold:
				convergence_round = int(h["round"])
				break

	state.centralized_history.append(
		{
			"round": int(server_round),
			"test_loss": float(eval_result["loss"]),
			"test_accuracy_torch": float(eval_result["accuracy"]),
			"confusion_matrix": cm,
			"convergence_round": convergence_round,
			**metrics,
		}
	)

	improved = metrics["accuracy"] > best_so_far
	display_round = int(server_round)
	display_total = int(state.config["num_rounds"])
	print(
		f"[round {display_round:03d}/{display_total:03d}] "
		f"acc={metrics['accuracy']:.4f} bal_acc={metrics['balanced_accuracy']:.4f} "
		f"f1={metrics['f1_macro']:.4f} prec={metrics['precision_macro']:.4f} "
		f"rec={metrics['recall_macro']:.4f} loss={eval_result['loss']:.6f}"
		+ (" *" if improved else ""),
		flush=True,
	)
	return float(eval_result["loss"]), metrics


def summarize_fit_history(fit_history: list[dict[str, Any]]) -> dict[str, Any]:
	if not fit_history:
		return {
			"rounds_completed": 0,
			"communication": {
				"total_bytes": 0,
				"model_bytes": 0,
				"secagg_control_bytes": 0,
				"secagg_state_sync_bytes": 0,
			},
			"latency": {
				"avg_aggregation_ms": 0.0,
				"max_aggregation_ms": 0.0,
				"avg_client_phase_ms": 0.0,
				"max_client_phase_ms": 0.0,
			},
			"resources": {
				"max_straggler_delay_s": None,
				"total_energy_mj": None,
			},
			"host_metrics": {
				"wall_clock_s": None,
				"client_compute_s": 0.0,
				"peak_rss_mb": None,
			},
			"modeled_resource_metrics": {
				"modeled_total_experiment_time_s": 0.0,
				"modeled_total_energy_j": 0.0,
			},
			"dropout_metrics": {},
			"phase_summary": {},
		}

	def _sum_int(key: str) -> int:
		return int(sum(int(round(h.get(key, 0) or 0)) for h in fit_history))

	agg_latencies = [float(h.get("aggregation_latency_s", 0.0) or 0.0) for h in fit_history]
	client_phase_latencies = [float(h.get("secagg_client_phase_ms", 0.0) or 0.0) for h in fit_history]
	straggler_values = [float(h["straggler_delay_s"]) for h in fit_history if h.get("straggler_delay_s") is not None]
	energy_values = [float(h["total_energy_mj"]) for h in fit_history if h.get("total_energy_mj") is not None]
	modeled_energy_values = [
		float(h["modeled_phase_total_energy_j"])
		for h in fit_history
		if h.get("modeled_phase_total_energy_j") is not None
	]
	modeled_phase_times = [
		float(h["modeled_phase_time_s"])
		for h in fit_history
		if h.get("modeled_phase_time_s") is not None
	]
	host_compute_values = [
		float(h.get("host_phase_compute_s", 0.0) or 0.0)
		for h in fit_history
	]
	host_rss_values = [
		float(h[k])
		for h in fit_history
		for k in ("host_peak_rss_mb", "host_rss_after_mb")
		if h.get(k) is not None
	]

	phase_summary: dict[str, dict[str, Any]] = {}
	for row in fit_history:
		phase = str(row.get("secagg_phase", "train"))
		entry = phase_summary.setdefault(
			phase,
			{
				"rounds": 0,
				"communication_bytes": 0,
				"model_bytes": 0,
				"secagg_control_bytes": 0,
				"secagg_state_sync_bytes": 0,
				"avg_aggregation_ms": 0.0,
				"avg_client_phase_ms": 0.0,
				"reused_keys": 0,
				"survivor_count": None,
				"dropout_count": None,
				"survivor_count_per_round": [],
				"dropout_count_per_round": [],
				"abort_rounds": [],
				"modeled_phase_time_s": [],
			},
		)
		entry["rounds"] += 1
		entry["communication_bytes"] += int(row.get("communication_cost_bytes", 0) or 0)
		entry["model_bytes"] += int(row.get("model_communication_bytes", row.get("communication_cost_bytes", 0)) or 0)
		entry["secagg_control_bytes"] += int(row.get("secagg_control_uplink_bytes", 0) or 0) + int(row.get("secagg_control_downlink_bytes", 0) or 0)
		entry["secagg_state_sync_bytes"] += int(row.get("secagg_state_uplink_bytes", 0) or 0) + int(row.get("secagg_state_downlink_bytes", 0) or 0)
		entry["avg_aggregation_ms"] += float(row.get("aggregation_latency_s", 0.0) or 0.0) * 1000.0
		entry["avg_client_phase_ms"] += float(row.get("secagg_client_phase_ms", 0.0) or 0.0)
		entry["reused_keys"] += int(row.get("secagg_reused_keys", 0) or 0)
		if row.get("secagg_survivor_count") is not None:
			survivors = int(row["secagg_survivor_count"])
			entry["survivor_count"] = survivors
			entry["survivor_count_per_round"].append(survivors)
		if row.get("secagg_dropout_count") is not None:
			dropouts = int(row["secagg_dropout_count"])
			entry["dropout_count"] = dropouts
			entry["dropout_count_per_round"].append(dropouts)
		if bool(row.get("secagg_protocol_aborted", False)):
			entry["abort_rounds"].append(int(row.get("logical_round", row.get("round", 0)) or 0))
		if row.get("modeled_phase_time_s") is not None:
			entry["modeled_phase_time_s"].append(float(row["modeled_phase_time_s"]))

	for entry in phase_summary.values():
		entry["avg_aggregation_ms"] = round(entry["avg_aggregation_ms"] / max(entry["rounds"], 1), 3)
		entry["avg_client_phase_ms"] = round(entry["avg_client_phase_ms"] / max(entry["rounds"], 1), 3)
		if entry["survivor_count_per_round"]:
			active = entry["survivor_count_per_round"]
			entry["mean_active_clients"] = round(float(np.mean(active)), 6)
			entry["std_active_clients"] = round(float(np.std(active, ddof=0)), 6)
			entry["min_active_clients"] = int(min(active))
			entry["max_active_clients"] = int(max(active))
		if entry["dropout_count_per_round"]:
			entry["mean_dropout_count"] = round(float(np.mean(entry["dropout_count_per_round"])), 6)
		if entry["modeled_phase_time_s"]:
			entry["modeled_phase_time_total_s"] = round(float(sum(entry["modeled_phase_time_s"])), 6)
			entry["modeled_phase_time_max_s"] = round(float(max(entry["modeled_phase_time_s"])), 6)

	logical_rounds_completed = sum(1 for row in fit_history if str(row.get("secagg_phase", "train")) == "collect_reveals")
	if logical_rounds_completed == 0:
		logical_rounds_completed = len(fit_history)

	dropout_phase = phase_summary.get("masked_fit") or phase_summary.get("train") or {}
	active_counts = [int(v) for v in dropout_phase.get("survivor_count_per_round", [])]
	num_clients = max(
		[int(v) + int(d) for v, d in zip(
			dropout_phase.get("survivor_count_per_round", []),
			dropout_phase.get("dropout_count_per_round", []),
		)] or [0]
	)
	dropout_metrics = (
		dropout_realization_summary(active_counts, threshold=7, num_clients=num_clients)
		if active_counts
		else {}
	)
	return {
		"rounds_completed": len(fit_history),
		"logical_rounds_completed": logical_rounds_completed,
		"communication": {
			"total_bytes": _sum_int("communication_cost_bytes"),
			"model_bytes": _sum_int("model_communication_bytes") or _sum_int("communication_cost_bytes"),
			"secagg_control_bytes": _sum_int("secagg_control_uplink_bytes") + _sum_int("secagg_control_downlink_bytes"),
			"secagg_state_sync_bytes": _sum_int("secagg_state_uplink_bytes") + _sum_int("secagg_state_downlink_bytes"),
		},
		"latency": {
			"avg_aggregation_ms": round((sum(agg_latencies) / max(len(agg_latencies), 1)) * 1000.0, 3),
			"max_aggregation_ms": round(max(agg_latencies, default=0.0) * 1000.0, 3),
			"avg_client_phase_ms": round(sum(client_phase_latencies) / max(len(client_phase_latencies), 1), 3),
			"max_client_phase_ms": round(max(client_phase_latencies, default=0.0), 3),
		},
		"resources": {
			"max_straggler_delay_s": round(max(straggler_values), 4) if straggler_values else None,
			"total_energy_mj": round(sum(energy_values), 2) if energy_values else None,
		},
		"host_metrics": {
			"client_compute_s": round(sum(host_compute_values), 6),
			"peak_rss_mb": round(max(host_rss_values), 6) if host_rss_values else None,
		},
		"modeled_resource_metrics": {
			"modeled_total_experiment_time_s": round(sum(modeled_phase_times), 6),
			"modeled_total_energy_j": round(sum(modeled_energy_values), 6),
			"legacy_total_energy_mj_deprecated": round(sum(energy_values), 2) if energy_values else None,
		},
		"dropout_metrics": dropout_metrics,
		"phase_summary": phase_summary,
	}


def persist_final_artifacts(state: PreparedState) -> None:
	if LatestModelStore.latest_global_ndarrays is None:
		raise RuntimeError("No aggregated global model found in LatestModelStore")

	final_model = rt.build_model(
		model_type=str(state.config["model_type"]),
		model_cfg=state.config,
		input_dim=state.input_dim,
		num_classes=state.num_classes,
	)
	rt.set_model_parameters(final_model, LatestModelStore.latest_global_ndarrays)

	total_training_time_s = time.time() - state.training_start_time

	# Convergence round: earliest round within 1% of final accuracy
	final_acc = state.centralized_history[-1]["accuracy"] if state.centralized_history else 0.0
	threshold = 0.01 * max(final_acc, 1e-9)
	convergence_round: int | None = None
	for h in state.centralized_history:
		if abs(h["accuracy"] - final_acc) <= threshold:
			convergence_round = int(h["round"])
			break

	performance_summary = summarize_fit_history(state.fit_history)
	performance_summary.setdefault("host_metrics", {})["wall_clock_s"] = round(total_training_time_s, 3)
	profile_assumptions = {
		"resource_model_mode": str(state.config.get("resource_model_mode", RESOURCE_MODEL_MODE)),
		"profile_assignment_source": state.config.get("profile_assignment_source"),
		"profile_sampling_weights": state.config.get("profile_sampling_weights"),
		"resolved_profile_assignment": [p.name for p in state.device_profiles],
		"device_profile_summary": profile_summary(state.device_profiles),
		"profiles": [p.to_dict() for p in state.device_profiles],
	}
	dropout_analytics = {
		"dropout_seed": int(state.config.get("dropout_seed", state.config.get("random_state", 42))),
		"dropout_phase": state.config.get("secagg_dropout_phase"),
		"observed": performance_summary.get("dropout_metrics", {}),
		"analytical": dropout_expectations(
			[p.dropout_prob for p in state.device_profiles],
			threshold=7,
		),
	}
	concurrency_metadata = {
		"backend": "ray",
		"num_cpus_per_client": float(state.config.get("num_cpus_per_client", 1)),
		"num_gpus_per_client": float(state.config.get("num_gpus_per_client", 0)),
		"host_logical_cpus": os.cpu_count(),
		"configured_client_resources": {
			"num_cpus": float(state.config.get("num_cpus_per_client", 1)),
			"num_gpus": float(state.config.get("num_gpus_per_client", 0)),
		},
		"profile_cpu_allocation_note": "Profiles affect modeled device behavior, not Ray CPU scheduling.",
	}
	final_metrics = state.centralized_history[-1] if state.centralized_history else None
	baseline_metadata = (
		flower_secagg_metadata()
		if str(state.config.get("aggregation", "")).lower() == "flower_secagg" and flower_secagg_metadata is not None
		else {}
	)
	comparison_summary = {
		"aggregation_method": str(state.config.get("aggregation", "fedavg")).lower(),
		"model_type": str(state.config["model_type"]),
		"num_clients": int(state.config["num_clients"]),
		"configured_rounds": int(state.config["num_rounds"]),
		"completed_server_rounds": int(performance_summary["rounds_completed"]),
		"logical_rounds_completed": int(
			performance_summary["phase_summary"].get("collect_reveals", {}).get("rounds", performance_summary["rounds_completed"])
		),
		"final_accuracy": float(final_metrics["accuracy"]) if final_metrics else None,
		"final_balanced_accuracy": float(final_metrics["balanced_accuracy"]) if final_metrics else None,
		"final_f1_macro": float(final_metrics["f1_macro"]) if final_metrics else None,
		"final_loss": float(final_metrics["test_loss"]) if final_metrics else None,
		"convergence_round": convergence_round,
		"total_training_time_s": round(total_training_time_s, 3),
		"total_communication_bytes": int(performance_summary["communication"]["total_bytes"]),
		"model_communication_bytes": int(performance_summary["communication"]["model_bytes"]),
		"secagg_control_bytes": int(performance_summary["communication"]["secagg_control_bytes"]),
		"secagg_state_sync_bytes": int(performance_summary["communication"]["secagg_state_sync_bytes"]),
		"avg_aggregation_ms": float(performance_summary["latency"]["avg_aggregation_ms"]),
		"max_aggregation_ms": float(performance_summary["latency"]["max_aggregation_ms"]),
		"avg_client_phase_ms": float(performance_summary["latency"]["avg_client_phase_ms"]),
		"max_client_phase_ms": float(performance_summary["latency"]["max_client_phase_ms"]),
		"max_straggler_delay_s": performance_summary["resources"]["max_straggler_delay_s"],
		"total_energy_mj": performance_summary["resources"]["total_energy_mj"],
		"modeled_total_energy_j": performance_summary["modeled_resource_metrics"]["modeled_total_energy_j"],
		"modeled_total_experiment_time_s": performance_summary["modeled_resource_metrics"]["modeled_total_experiment_time_s"],
		"resource_model_mode": str(state.config.get("resource_model_mode", RESOURCE_MODEL_MODE)),
		"baseline_metadata": baseline_metadata,
	}
	if performance_summary["resources"]["total_energy_mj"] is not None:
		comparison_summary["legacy_total_energy_mj_conversions"] = legacy_mj_conversions(
			performance_summary["resources"]["total_energy_mj"]
		)

	run_log_path = Path(str(state.config["run_log_path"]))
	run_log_path.parent.mkdir(parents=True, exist_ok=True)
	mapping_path = run_log_path.with_name(f"{run_log_path.stem}_profile_mapping.json")
	dropout_path = run_log_path.with_name(f"{run_log_path.stem}_dropout_realization.json")
	log_payload = {
		"timestamp": datetime.now().isoformat(timespec="seconds"),
		"config": state.config,
		"resource_model_mode": str(state.config.get("resource_model_mode", RESOURCE_MODEL_MODE)),
		"baseline_metadata": baseline_metadata,
		"prep_stats": state.prep_stats,
		"num_classes": state.num_classes,
		"label_order": [str(c) for c in state.label_encoder.classes_],
		"device_profile_assignment": [p.name for p in state.device_profiles],
		"device_profile_summary": profile_summary(state.device_profiles),
		"centralized_history": state.centralized_history,
		"fit_history": state.fit_history,
		"performance_summary": performance_summary,
		"comparison_summary": comparison_summary,
		"host_metrics": performance_summary["host_metrics"],
		"modeled_resource_metrics": performance_summary["modeled_resource_metrics"],
		"profile_assumptions": profile_assumptions,
		"communication_metrics": performance_summary["communication"],
		"dropout_metrics": dropout_analytics,
		"concurrency_metadata": concurrency_metadata,
		"final_metrics": final_metrics,
		"convergence_round": convergence_round,
		"total_training_time_s": round(total_training_time_s, 3),
	}
	run_log_path.write_text(json.dumps(log_payload, indent=2), encoding="utf-8")
	mapping_path.write_text(json.dumps(profile_assumptions, indent=2), encoding="utf-8")
	dropout_path.write_text(json.dumps(dropout_analytics, indent=2), encoding="utf-8")

	save_artifact(
		state.config["artifact_path"],
		{
			"model": final_model,
			"model_type": state.config["model_type"],
			"model_backend": "torch",
			"fl_framework": "flower-app",
			"fl_strategy": str(state.config.get("aggregation", "fedavg")).lower(),
			"scaler": state.scaler,
			"label_encoder": state.label_encoder,
			"feature_columns": state.feature_columns,
			"label_column": state.config["label_column"],
			"label_mode": state.config["label_mode"],
			"torch_training": final_model.to_artifact(),
			"fl_config": state.config,
			"metrics": final_metrics,
			"performance_summary": performance_summary,
			"comparison_summary": comparison_summary,
			"baseline_metadata": baseline_metadata,
			"convergence_round": convergence_round,
			"total_training_time_s": round(total_training_time_s, 3),
			"run_log_path": str(run_log_path.resolve()),
			"profile_mapping_path": str(mapping_path.resolve()),
			"dropout_realization_path": str(dropout_path.resolve()),
		},
	)
