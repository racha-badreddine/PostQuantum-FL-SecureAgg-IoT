from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "final_revision"
SEEDS = [42, 52, 62, 72, 82]
DROP_OUT_SEEDS = [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010]
FIXED_PROFILE_ASSIGNMENT = [
	"low",
	"low",
	"medium",
	"low",
	"ultra_low",
	"medium",
	"low",
	"low",
	"ultra_low",
	"low",
]
PROFILE_SAMPLING_WEIGHTS = [["ultra_low", 0.35], ["low", 0.45], ["medium", 0.2]]
STUDENT_T_95_N5 = 2.7764451051977987


MAIN_METHOD_CONFIGS = {
	"flower_secagg": "configs/app_config_flower_secagg.json",
	"pqsecagg": "configs/app_config_secagg.json",
	"fedavg": "configs/app_config_initial.json",
	"fedprox": "configs/app_config_fedprox.json",
	"scaffold": "configs/app_config_scaffold.json",
	"fedmedian": "configs/app_config_fedmedian.json",
}


@dataclass(frozen=True)
class PlannedRun:
	category: str
	method: str
	seed: int
	config_path: Path
	run_log_path: Path
	stdout_path: Path
	artifact_path: Path
	expected_rounds: int
	threshold: int | None = None


def _mkdirs() -> None:
	for rel in [
		"manifest",
		"main_runs/fedavg/configs",
		"main_runs/fedavg/stdout",
		"main_runs/flower_secagg/configs",
		"main_runs/flower_secagg/stdout",
		"main_runs/pqsecagg/configs",
		"main_runs/pqsecagg/stdout",
		"main_runs/fedprox/configs",
		"main_runs/fedprox/stdout",
		"main_runs/scaffold/configs",
		"main_runs/scaffold/stdout",
		"main_runs/fedmedian/configs",
		"main_runs/fedmedian/stdout",
		"dropout/configs",
		"dropout/stdout",
		"threshold/configs",
		"threshold/stdout",
		"communication",
		"resource",
		"statistics",
		"figures",
		"reviewer_mapping",
	]:
		(RESULTS / rel).mkdir(parents=True, exist_ok=True)


def _run_capture(args: list[str]) -> str:
	try:
		return subprocess.check_output(args, cwd=ROOT, text=True, stderr=subprocess.STDOUT).strip()
	except Exception as exc:
		return f"unavailable: {exc}"


def _version(module: str, package: str | None = None) -> str:
	code = (
		"import importlib.metadata as md; "
		f"print(md.version({package or module!r}))"
	)
	return _run_capture([sys.executable, "-c", code])


def _hardware_metadata() -> dict[str, Any]:
	data: dict[str, Any] = {
		"os": platform.platform(),
		"machine": platform.machine(),
		"processor": platform.processor(),
		"python": sys.version,
		"host_logical_cpus": os.cpu_count(),
		"ram_bytes": None,
	}
	try:
		import psutil  # type: ignore

		data["ram_bytes"] = int(psutil.virtual_memory().total)
		data["cpu"] = platform.processor() or getattr(psutil.cpu_freq(), "current", None)
	except Exception:
		data["cpu"] = platform.processor()
	return data


def _native_crypto_versions() -> dict[str, Any]:
	code = r"""
from SecAgg.python_bindings.secagg_ctypes import _lib
def get(name):
    try:
        fn = getattr(_lib, name)
    except Exception:
        return None
    try:
        fn.restype = __import__('ctypes').c_char_p
        out = fn()
        return out.decode() if out else None
    except Exception as exc:
        return 'unavailable: ' + str(exc)
print({
    'liboqs': get('OQS_version'),
    'libsodium': get('sodium_version_string'),
})
"""
	out = _run_capture([sys.executable, "-c", code])
	return {"probe": out}


def write_manifest() -> None:
	_mkdirs()
	import numpy as np
	import torch
	import flwr
	import cryptography

	config = json.loads((ROOT / "configs" / "app_config_secagg.json").read_text(encoding="utf-8"))
	manifest = {
		"created_at": datetime.now().isoformat(timespec="seconds"),
		"git_commit": _run_capture(["git", "rev-parse", "HEAD"]),
		"git_status_short": _run_capture(["git", "status", "--short"]),
		"environment": {
			"python_version": sys.version,
			"flower_version": getattr(flwr, "__version__", _version("flwr")),
			"torch_version": torch.__version__,
			"numpy_version": np.__version__,
			"cryptography_version": cryptography.__version__,
			"native_crypto_versions": _native_crypto_versions(),
			**_hardware_metadata(),
		},
		"baseline_names": {
			"fedavg": "Non-secure standard Flower FedAvg",
			"fedprox": "Existing non-secure FedProx baseline",
			"scaffold": "Existing non-secure SCAFFOLD baseline",
			"fedmedian": "Existing non-secure robust aggregation baseline",
			"flower_secagg": "Flower SecAgg",
			"pqsecagg": "Proposed corrected PQSecAgg implementation",
		},
		"flower_secagg_metadata": {
			"protocol_origin": "Bonawitz et al., Practical Secure Aggregation for Privacy-Preserving Machine Learning, ACM CCS 2017",
			"implementation": "Flower 1.28.0 SecAggWorkflow/secagg_mod",
			"implementation_primitives": [
				"SECP384R1 ECDH",
				"HKDF-SHA256",
				"Fernet share encryption",
				"PyCryptodome Shamir",
				"NumPy PRG masking",
				"Flower clipping/integer quantization",
			],
			"not_exact_bonawitz_prototype": True,
			"modulus_range": 2**31,
			"quantization_range": 2**22,
			"modulus_range_reason": "Flower 1.28/NumPy RandomState Windows int32 limitation with 2**32.",
			"validated_plaintext_vs_secagg_max_abs_diff": 9.170078191594877e-06,
			"validated_plaintext_vs_secagg_mean_abs_diff": 3.200298985194414e-06,
		},
		"experiment_freeze": {
			"dataset": "CICIoT2023",
			"num_clients": 10,
			"global_rounds": 50,
			"local_epochs": 5,
			"batch_size": 128,
			"model_type": config.get("model_type"),
			"model_configuration": {
				"hidden_layer_sizes": config.get("hidden_layer_sizes"),
				"use_batch_norm": config.get("use_batch_norm"),
				"dropout": config.get("dropout"),
				"grad_clip_norm": config.get("grad_clip_norm"),
			},
			"optimizer": {
				"name": config.get("optimizer"),
				"learning_rate": config.get("learning_rate"),
				"weight_decay": config.get("weight_decay"),
				"scheduler": config.get("scheduler"),
			},
			"data_preprocessing": {
				"label_mode": config.get("label_mode"),
				"label_column": config.get("label_column"),
				"drop_columns": config.get("drop_columns"),
				"sample_size": config.get("sample_size"),
				"test_size": config.get("test_size"),
			},
			"data_partition_policy": config.get("partition"),
			"profile_assignment": FIXED_PROFILE_ASSIGNMENT,
			"profile_counts": {"ultra_low": 2, "low": 6, "medium": 2},
			"profile_sampling_weights_metadata_only": PROFILE_SAMPLING_WEIGHTS,
			"main_seeds": SEEDS,
			"pqsecagg_threshold": 7,
			"pqsecagg_kem_refresh_interval": 10,
			"pqsecagg_refresh_rounds": [1, 11, 21, 31, 41],
			"flower_secagg_threshold": 7,
			"resource_model": {
				"mode": "analytical",
				"isolated_host_local_training_compute_s": 13.588777625,
				"benchmark_batches": 1565,
				"relative_compute_speed": {"ultra_low": 0.04, "low": 0.12, "medium": 0.35},
				"energy_model": "analytical_assumed_power",
				"physical_throttling": False,
			},
			"ray_backend_configuration": {
				"backend": "ray",
				"num_cpus_per_client": config.get("num_cpus_per_client"),
				"num_gpus_per_client": config.get("num_gpus_per_client"),
				"gpu_use": config.get("use_gpu"),
			},
		},
		"threshold_sensitivity_limitation": {
			"status": "not_runtime_configurable",
			"reason": "PQSecAgg threshold is compiled as SECAGG_THRESHOLD in SecAgg/include/types.h. Running t=6/t=8 would require rebuilding native variants, which violates the frozen implementation constraint unless explicitly approved.",
		},
	}
	path = RESULTS / "manifest" / "experiment_manifest.json"
	path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
	write_csv(RESULTS / "manifest" / "fixed_profile_mapping.csv", [
		{"client": idx, "profile": profile}
		for idx, profile in enumerate(FIXED_PROFILE_ASSIGNMENT)
	])


def load_base_config(method: str) -> dict[str, Any]:
	return json.loads((ROOT / MAIN_METHOD_CONFIGS[method]).read_text(encoding="utf-8"))


def prepare_run_config(
	*,
	category: str,
	method: str,
	seed: int,
	dropout_seed: int | None = None,
	threshold: int | None = None,
) -> PlannedRun:
	if category == "dropout":
		cfg = json.loads((ROOT / "configs" / "app_config_secagg_dropout.json").read_text(encoding="utf-8"))
		dir_root = RESULTS / "dropout"
		name = f"pqsecagg_dropout_trainseed_{seed}_dropoutseed_{dropout_seed}"
	elif category == "threshold":
		cfg = json.loads((ROOT / "configs" / "app_config_secagg_dropout.json").read_text(encoding="utf-8"))
		dir_root = RESULTS / "threshold"
		name = f"pqsecagg_t{threshold}_trainseed_{seed}_dropoutseed_{dropout_seed}"
	else:
		cfg = load_base_config(method)
		dir_root = RESULTS / "main_runs" / method
		name = f"{method}_seed_{seed}"

	cfg.update(
		{
			"random_state": int(seed),
			"profile_seed": int(seed),
			"training_seed": int(seed),
			"data_partition_seed": int(seed),
			"profile_assignment": FIXED_PROFILE_ASSIGNMENT,
			"device_distribution": PROFILE_SAMPLING_WEIGHTS,
			"num_rounds": 50,
			"num_clients": 10,
			"local_epochs": 5,
			"batch_size": 128,
			"resource_model_mode": "analytical",
			"isolated_host_local_training_compute_s": 13.588777625,
			"inject_wallclock_delay": False,
			"device": "cpu",
			"use_gpu": False,
			"num_cpus_per_client": 1,
			"num_gpus_per_client": 0.0,
		}
	)
	if category == "dropout":
		cfg["dropout_seed"] = int(dropout_seed if dropout_seed is not None else seed)
		cfg["simulate_dropout"] = True
		cfg["secagg_dropout_phase"] = "post_setup"
		cfg["aggregation"] = "pqsecagg"
	elif category == "threshold":
		cfg["dropout_seed"] = int(dropout_seed if dropout_seed is not None else seed)
		cfg["simulate_dropout"] = True
		cfg["secagg_dropout_phase"] = "post_setup"
		cfg["aggregation"] = "pqsecagg"
		cfg["requested_secagg_threshold"] = int(threshold or 7)
	else:
		cfg["dropout_seed"] = int(seed)
		cfg["simulate_dropout"] = False
		if method == "pqsecagg":
			cfg["secagg_refresh_interval"] = 10
			cfg["secagg_collect_keys_once"] = True
		if method == "flower_secagg":
			cfg["flower_secagg_threshold"] = 7
			cfg["flower_secagg_max_weight"] = 40004.0
			cfg["flower_secagg_modulus_range"] = 2**31
			cfg["flower_secagg_quantization_range"] = 2**22
			cfg["flower_secagg_protocol_origin"] = (
				"Bonawitz et al., Practical Secure Aggregation for Privacy-Preserving Machine Learning, ACM CCS 2017"
			)
			cfg["flower_secagg_implementation"] = "Flower 1.28.0 SecAggWorkflow/secagg_mod"

	cfg["artifact_path"] = str((dir_root / f"{name}.joblib").relative_to(ROOT)).replace("\\", "/")
	cfg["run_log_path"] = str((dir_root / f"{name}_log.json").relative_to(ROOT)).replace("\\", "/")
	config_path = dir_root / "configs" / f"{name}.json"
	stdout_path = dir_root / "stdout" / f"{name}.txt"
	config_path.parent.mkdir(parents=True, exist_ok=True)
	stdout_path.parent.mkdir(parents=True, exist_ok=True)
	config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
	return PlannedRun(
		category=category,
		method=method,
		seed=seed,
		config_path=config_path,
		run_log_path=ROOT / cfg["run_log_path"],
		stdout_path=stdout_path,
		artifact_path=ROOT / cfg["artifact_path"],
		expected_rounds=50,
		threshold=threshold,
	)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	if not rows:
		path.write_text("", encoding="utf-8")
		return
	keys: list[str] = []
	for row in rows:
		for key in row:
			if key not in keys:
				keys.append(key)
	with path.open("w", newline="", encoding="utf-8") as handle:
		writer = csv.DictWriter(handle, fieldnames=keys)
		writer.writeheader()
		writer.writerows(rows)


def run_one(planned: PlannedRun, force: bool = False) -> dict[str, Any]:
	if planned.run_log_path.exists() and not force:
		return validate_run(planned)
	cmd = [sys.executable, "run_app.py", "--config", str(planned.config_path.relative_to(ROOT))]
	started = datetime.now().isoformat(timespec="seconds")
	with planned.stdout_path.open("w", encoding="utf-8") as stdout:
		stdout.write(f"started_at={started}\ncmd={' '.join(cmd)}\n")
		stdout.flush()
		proc = subprocess.run(
			cmd,
			cwd=ROOT,
			stdout=stdout,
			stderr=subprocess.STDOUT,
			text=True,
		)
		stdout.write(f"\nfinished_at={datetime.now().isoformat(timespec='seconds')}\nreturncode={proc.returncode}\n")
	result = validate_run(planned)
	result["returncode"] = proc.returncode
	return result


def _last_metric(history: list[dict[str, Any]], key: str) -> Any:
	if not history:
		return None
	return history[-1].get(key)


def validate_run(planned: PlannedRun) -> dict[str, Any]:
	result: dict[str, Any] = {
		"category": planned.category,
		"method": planned.method,
		"seed": planned.seed,
		"threshold": planned.threshold,
		"run_log_path": str(planned.run_log_path.relative_to(ROOT)) if planned.run_log_path.exists() else str(planned.run_log_path),
		"stdout_path": str(planned.stdout_path.relative_to(ROOT)),
		"valid": False,
		"validity_errors": [],
	}
	if not planned.run_log_path.exists():
		result["validity_errors"].append("missing_output_artifact")
		return result
	try:
		log = json.loads(planned.run_log_path.read_text(encoding="utf-8"))
	except Exception as exc:
		result["validity_errors"].append(f"log_parse_error:{exc}")
		return result

	errors: list[str] = []
	cfg = log.get("config", {})
	fit_history = log.get("fit_history", [])
	central = log.get("centralized_history", [])
	summary = log.get("performance_summary", {})
	comparison = log.get("comparison_summary", {})
	method = str(cfg.get("aggregation", planned.method)).lower()
	logical_completed = int(comparison.get("logical_rounds_completed", summary.get("logical_rounds_completed", 0)) or 0)
	if logical_completed < planned.expected_rounds:
		errors.append("incomplete_number_of_rounds")
	if not central:
		errors.append("missing_centralized_history")
	for row in fit_history:
		total = int(row.get("communication_cost_bytes", 0) or 0)
		up = int(row.get("uplink_bytes", 0) or 0)
		down = int(row.get("downlink_bytes", 0) or 0)
		if up + down != total:
			errors.append(f"communication_accounting_mismatch_round_{row.get('round')}")
			break
	for row in central:
		for key in ("test_loss", "accuracy", "balanced_accuracy", "f1_macro"):
			value = row.get(key)
			if value is not None and isinstance(value, (int, float)) and math.isnan(float(value)):
				errors.append(f"nan_{key}")
	if method == "pqsecagg":
		comm = summary.get("communication", {})
		if int(comm.get("secagg_state_sync_bytes", 0) or 0) != 0:
			errors.append("client_private_state_traffic_nonzero")
		for row in fit_history:
			phase = str(row.get("secagg_phase", "train"))
			if phase != "masked_fit" and int(row.get("model_communication_bytes", 0) or 0) != 0:
				errors.append(f"non_training_model_bytes_round_{row.get('round')}")
				break
	stdout_text = ""
	if planned.stdout_path.exists():
		stdout_text = planned.stdout_path.read_text(encoding="utf-8", errors="replace")
	for needle in [
		"server-auth",
		"session-ID failure",
		"participant commitment failure",
		"active-set consistency failure",
		"plaintext peer share",
	]:
		if needle.lower() in stdout_text.lower():
			errors.append(needle.replace(" ", "_"))
	result.update(extract_final_row(planned, log))
	result["validity_errors"] = sorted(set(errors))
	result["valid"] = not errors
	return result


def extract_final_row(planned: PlannedRun, log: dict[str, Any]) -> dict[str, Any]:
	final = log.get("final_metrics") or (log.get("centralized_history") or [{}])[-1]
	summary = log.get("performance_summary", {})
	comparison = log.get("comparison_summary", {})
	comm = summary.get("communication", {})
	fit_history = log.get("fit_history", [])
	aborted = sorted({
		int(row.get("logical_round", row.get("round", 0)) or 0)
		for row in fit_history
		if bool(row.get("secagg_protocol_aborted", False))
	})
	return {
		"method": planned.method,
		"seed": planned.seed,
		"final_accuracy": final.get("accuracy"),
		"final_balanced_accuracy": final.get("balanced_accuracy"),
		"final_macro_f1": final.get("f1_macro"),
		"final_weighted_f1": final.get("f1_weighted") or final.get("weighted_f1"),
		"final_precision": final.get("precision_macro"),
		"final_recall": final.get("recall_macro"),
		"final_loss": final.get("test_loss"),
		"host_wall_clock_s": summary.get("host_metrics", {}).get("wall_clock_s") or comparison.get("total_training_time_s"),
		"modeled_total_experiment_time_s": summary.get("modeled_resource_metrics", {}).get("modeled_total_experiment_time_s"),
		"modeled_total_energy_j": summary.get("modeled_resource_metrics", {}).get("modeled_total_energy_j"),
		"model_bytes": comm.get("model_bytes"),
		"protocol_bytes": comm.get("secagg_control_bytes"),
		"total_payload_bytes": comm.get("total_bytes"),
		"successful_rounds": comparison.get("logical_rounds_completed", summary.get("logical_rounds_completed")),
		"aborted_rounds": len(aborted),
		"abort_rounds": " ".join(str(v) for v in aborted),
	}


def extract_per_round(planned: PlannedRun) -> list[dict[str, Any]]:
	if not planned.run_log_path.exists():
		return []
	log = json.loads(planned.run_log_path.read_text(encoding="utf-8"))
	central = {int(row["round"]): row for row in log.get("centralized_history", []) if "round" in row}
	rows: list[dict[str, Any]] = []
	for row in log.get("fit_history", []):
		logical = int(row.get("logical_round", row.get("round", 0)) or 0)
		eval_row = central.get(logical, {})
		rows.append({
			"category": planned.category,
			"method": planned.method,
			"seed": planned.seed,
			"threshold": planned.threshold,
			"run_log_path": str(planned.run_log_path.relative_to(ROOT)),
			"round": logical,
			"server_round": row.get("round"),
			"phase": row.get("secagg_phase", "train"),
			"train_loss": row.get("train_loss"),
			"evaluation_loss": eval_row.get("test_loss"),
			"accuracy": eval_row.get("accuracy"),
			"balanced_accuracy": eval_row.get("balanced_accuracy"),
			"macro_f1": eval_row.get("f1_macro"),
			"weighted_f1": eval_row.get("f1_weighted") or eval_row.get("weighted_f1"),
			"macro_precision": eval_row.get("precision_macro"),
			"macro_recall": eval_row.get("recall_macro"),
			"active_clients": row.get("secagg_survivor_count", row.get("num_clients")),
			"number_of_failures": row.get("num_dropped_clients"),
			"protocol_aborted": row.get("secagg_protocol_aborted", False),
			"host_phase_compute_s": row.get("host_phase_compute_s"),
			"modeled_compute_time_s": row.get("modeled_phase_compute_reference_s"),
			"modeled_upload_time_s": row.get("modeled_upload_time_s"),
			"modeled_download_time_s": row.get("modeled_download_time_s"),
			"modeled_synchronous_phase_time_s": row.get("modeled_phase_time_s"),
			"modeled_energy_j": row.get("modeled_phase_total_energy_j"),
			"uplink_bytes": row.get("uplink_bytes"),
			"downlink_bytes": row.get("downlink_bytes"),
			"model_bytes": row.get("model_communication_bytes"),
			"protocol_control_bytes": int(row.get("secagg_control_uplink_bytes", 0) or 0) + int(row.get("secagg_control_downlink_bytes", 0) or 0),
		})
	return rows


def summarize(values: list[float]) -> dict[str, Any]:
	values = [float(v) for v in values if v is not None]
	n = len(values)
	if n == 0:
		return {"n": 0, "mean": None, "sd": None, "se": None, "ci95_low": None, "ci95_high": None}
	mean = sum(values) / n
	sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
	se = sd / math.sqrt(n) if n else None
	tcrit = STUDENT_T_95_N5 if n == 5 else 1.96
	margin = tcrit * se if se is not None else 0.0
	return {"n": n, "mean": mean, "sd": sd, "se": se, "ci95_low": mean - margin, "ci95_high": mean + margin}


def generate_tables(planned_runs: list[PlannedRun]) -> None:
	validations = [validate_run(run) for run in planned_runs]
	final_rows = [row for row in validations if row.get("category") in {"main", "dropout", "threshold"}]
	main_rows = [row for row in final_rows if row.get("category") == "main"]
	write_csv(RESULTS / "statistics" / "run_validity.csv", validations)
	write_csv(RESULTS / "statistics" / "main_per_seed_results.csv", main_rows)

	per_round: list[dict[str, Any]] = []
	for run in planned_runs:
		per_round.extend(extract_per_round(run))
	write_csv(RESULTS / "statistics" / "per_round_metrics.csv", per_round)

	summary_rows: list[dict[str, Any]] = []
	for method in sorted({str(row["method"]) for row in main_rows}):
		method_rows = [row for row in main_rows if row["method"] == method and row.get("valid")]
		for metric in [
			"final_accuracy",
			"final_balanced_accuracy",
			"final_macro_f1",
			"final_precision",
			"final_recall",
			"final_loss",
			"host_wall_clock_s",
			"modeled_total_experiment_time_s",
			"modeled_total_energy_j",
			"model_bytes",
			"protocol_bytes",
			"total_payload_bytes",
		]:
			stats = summarize([row.get(metric) for row in method_rows])
			summary_rows.append({"method": method, "metric": metric, **stats, "ci_method": "Student-t for n=5; normal approximation otherwise"})
	write_csv(RESULTS / "statistics" / "main_summary_statistics.csv", summary_rows)

	paired_rows: list[dict[str, Any]] = []
	for left, right in [("pqsecagg", "flower_secagg"), ("pqsecagg", "fedavg")]:
		for metric in ["final_macro_f1", "final_accuracy", "final_balanced_accuracy"]:
			diffs = []
			for seed in SEEDS:
				lrow = next((row for row in main_rows if row["method"] == left and row["seed"] == seed and row.get("valid")), None)
				rrow = next((row for row in main_rows if row["method"] == right and row["seed"] == seed and row.get("valid")), None)
				if lrow and rrow and lrow.get(metric) is not None and rrow.get(metric) is not None:
					diff = float(lrow[metric]) - float(rrow[metric])
					diffs.append(diff)
					paired_rows.append({"comparison": f"{left}-{right}", "seed": seed, "metric": metric, "difference": diff})
			stats = summarize(diffs)
			paired_rows.append({"comparison": f"{left}-{right}", "seed": "summary", "metric": metric, **stats})
	write_csv(RESULTS / "statistics" / "paired_differences.csv", paired_rows)

	comm_rows: list[dict[str, Any]] = []
	for method in ["fedavg", "flower_secagg", "pqsecagg"]:
		method_rows = [row for row in main_rows if row["method"] == method and row.get("valid")]
		stats_total = summarize([row.get("total_payload_bytes") for row in method_rows])
		stats_model = summarize([row.get("model_bytes") for row in method_rows])
		stats_protocol = summarize([row.get("protocol_bytes") for row in method_rows])
		fedavg_rows = [row for row in main_rows if row["method"] == "fedavg" and row.get("valid")]
		fedavg_mean = summarize([row.get("total_payload_bytes") for row in fedavg_rows])["mean"]
		overhead = None
		if fedavg_mean and stats_total["mean"] is not None:
			overhead = (float(stats_total["mean"]) / float(fedavg_mean)) - 1.0
		comm_rows.append({
			"method": method,
			"model_bytes_mean": stats_model["mean"],
			"protocol_bytes_mean": stats_protocol["mean"],
			"total_payload_bytes_mean": stats_total["mean"],
			"overhead_relative_to_fedavg": overhead,
			"label": "serialized application payload bytes",
		})
	write_csv(RESULTS / "communication" / "communication_comparison.csv", comm_rows)

	dropout_rows = [row for row in final_rows if row.get("category") == "dropout"]
	write_csv(RESULTS / "dropout" / "pqsecagg_dropout_summary.csv", dropout_rows)
	dropout_per_round = [row for row in per_round if row.get("category") == "dropout" and row["method"] == "pqsecagg"]
	write_csv(RESULTS / "dropout" / "pqsecagg_dropout_per_round.csv", dropout_per_round)

	threshold_rows = []
	for t in [6, 7, 8]:
		rows_t = [row for row in final_rows if row.get("category") == "threshold" and row.get("threshold") == t and row.get("valid")]
		if rows_t:
			total_aborts = sum(int(row.get("aborted_rounds", 0) or 0) for row in rows_t)
			total_rounds = len(rows_t) * 50
			threshold_rows.append({
				"threshold": t,
				"maximum_nominal_tolerated_dropouts": 10 - t,
				"status": "completed",
				"runs": len(rows_t),
				"successful_rounds_mean": summarize([row.get("successful_rounds") for row in rows_t])["mean"],
				"aborted_rounds_mean": summarize([row.get("aborted_rounds") for row in rows_t])["mean"],
				"empirical_abort_probability": total_aborts / total_rounds if total_rounds else None,
				"final_accuracy_mean": summarize([row.get("final_accuracy") for row in rows_t])["mean"],
				"final_macro_f1_mean": summarize([row.get("final_macro_f1") for row in rows_t])["mean"],
				"reason": "",
			})
		else:
			threshold_rows.append({
				"threshold": t,
				"maximum_nominal_tolerated_dropouts": 10 - t,
				"status": "not_run",
				"runs": 0,
				"successful_rounds_mean": None,
				"aborted_rounds_mean": None,
				"empirical_abort_probability": None,
				"final_accuracy_mean": None,
				"final_macro_f1_mean": None,
				"reason": "PQSecAgg threshold is compiled as SECAGG_THRESHOLD=7; t=6/t=8 require native rebuild variants under frozen implementation.",
			})
	write_csv(RESULTS / "threshold" / "threshold_sensitivity.csv", threshold_rows)

	write_csv(RESULTS / "resource" / "memory_feasibility.csv", memory_rows())
	write_csv(RESULTS / "resource" / "energy_summary.csv", [
		{
			"method": row["method"],
			"seed": row["seed"],
			"modeled_total_energy_j": row.get("modeled_total_energy_j"),
			"energy_model": "analytical_assumed_power",
		}
		for row in main_rows
	])
	write_csv(RESULTS / "resource" / "resource_summary.csv", [
		{
			"method": row["method"],
			"seed": row["seed"],
			"host_wall_clock_s": row.get("host_wall_clock_s"),
			"modeled_total_experiment_time_s": row.get("modeled_total_experiment_time_s"),
			"modeled_total_energy_j": row.get("modeled_total_energy_j"),
		}
		for row in main_rows
	])
	write_reviewer_mapping()
	write_claim_audit()
	write_figures(per_round, main_rows)


def memory_rows() -> list[dict[str, Any]]:
	requirement = 2_219_872
	profiles = {
		"ultra_low": 2.0,
		"low": 128.0,
		"medium": 2048.0,
	}
	rows = []
	for profile, nominal_mb in profiles.items():
		nominal_b_decimal = int(nominal_mb * 1_000_000)
		nominal_b_mib = int(nominal_mb * 1024 * 1024)
		rows.append({
			"profile": profile,
			"nominal_ram_mb": nominal_mb,
			"model_parameters_bytes": 554_968,
			"gradient_estimate_bytes": 554_968,
			"optimizer_state_estimate_bytes": 1_109_936,
			"training_state_requirement_bytes": requirement,
			"exceeds_decimal_nominal": requirement > nominal_b_decimal,
			"exceeds_mib_nominal": requirement > nominal_b_mib,
			"full_stack_feasible": requirement <= nominal_b_mib,
			"note": "Process RSS is recorded separately; nominal RAM is not physically enforced.",
		})
	return rows


def write_reviewer_mapping() -> None:
	rows = [
		{"reviewer_concern": "missing classical secure-aggregation baseline", "new_evidence_results": "Flower SecAgg five-seed final runs", "artifact_file": "statistics/main_per_seed_results.csv"},
		{"reviewer_concern": "lack of statistical validation", "new_evidence_results": "mean, SD, SE, Student-t 95% CI", "artifact_file": "statistics/main_summary_statistics.csv"},
		{"reviewer_concern": "resource-model ambiguity", "new_evidence_results": "host vs modeled resource tables", "artifact_file": "resource/resource_summary.csv"},
		{"reviewer_concern": "communication overhead attribution", "new_evidence_results": "serialized application payload decomposition", "artifact_file": "communication/communication_comparison.csv"},
		{"reviewer_concern": "dropout evaluation", "new_evidence_results": "PQSecAgg deterministic dropout seeds", "artifact_file": "dropout/pqsecagg_dropout_summary.csv"},
		{"reviewer_concern": "threshold robustness", "new_evidence_results": "threshold runtime limitation documented", "artifact_file": "threshold/threshold_sensitivity.csv"},
		{"reviewer_concern": "memory realism", "new_evidence_results": "training-state requirement vs nominal RAM", "artifact_file": "resource/memory_feasibility.csv"},
		{"reviewer_concern": "energy methodology", "new_evidence_results": "analytical assumed-power energy only", "artifact_file": "resource/energy_summary.csv"},
	]
	write_csv(RESULTS / "reviewer_mapping" / "reviewer_coverage_map.csv", rows)


def write_claim_audit() -> None:
	rows = [
		{"original_claim": "communication overhead includes Flower/Ray state synchronization", "old_value": "historical artifact dependent", "new_value": "secagg_state_sync_bytes=0 required for PQSecAgg", "reason_changed": "client-private state no longer crosses server boundary", "manuscript_section": "communication overhead"},
		{"original_claim": "non-training SecAgg phases transport full model", "old_value": "historical redundant model copies", "new_value": "non_training_model_bytes=0 required for PQSecAgg", "reason_changed": "non-training phases now use empty parameters", "manuscript_section": "communication overhead"},
		{"original_claim": "energy reported from mJ values as MJ", "old_value": "ambiguous legacy total_energy_mj", "new_value": "modeled_total_energy_j", "reason_changed": "correct SI conversion and labeling", "manuscript_section": "resource/energy"},
		{"original_claim": "35/45/20 realized fleet split", "old_value": "sampling weights", "new_value": "2 ultra_low / 6 low / 2 medium", "reason_changed": "fixed seed/profile assignment is the realized fleet", "manuscript_section": "experimental setup"},
	]
	write_csv(RESULTS / "reviewer_mapping" / "original_claim_audit.csv", rows)


def write_figures(per_round: list[dict[str, Any]], main_rows: list[dict[str, Any]]) -> None:
	try:
		import matplotlib.pyplot as plt  # type: ignore
	except Exception:
		(RESULTS / "figures" / "FIGURES_NOT_GENERATED.txt").write_text(
			"matplotlib unavailable; CSV tables were generated.\n",
			encoding="utf-8",
		)
		return
	for metric, filename, ylabel in [
		("macro_f1", "figure_a_macro_f1_convergence.png", "Macro F1"),
		("accuracy", "figure_a_accuracy_convergence.png", "Accuracy"),
		("evaluation_loss", "figure_a_loss_convergence.png", "Loss"),
	]:
		plt.figure(figsize=(7, 4))
		for method in sorted({row["method"] for row in per_round if row.get("phase") in {"train", "collect_reveals", "masked_fit"}}):
			points: dict[int, list[float]] = {}
			for row in per_round:
				if row["method"] != method or row.get(metric) is None:
					continue
				points.setdefault(int(row["round"]), []).append(float(row[metric]))
			if not points:
				continue
			xs = sorted(points)
			means = [sum(points[x]) / len(points[x]) for x in xs]
			plt.plot(xs, means, label=method)
		plt.xlabel("Round")
		plt.ylabel(ylabel)
		plt.legend()
		plt.tight_layout()
		plt.savefig(RESULTS / "figures" / filename, dpi=200)
		plt.close()
	plt.figure(figsize=(7, 4))
	for method in ["fedavg", "flower_secagg", "pqsecagg"]:
		rows = [row for row in main_rows if row["method"] == method and row.get("valid")]
		if not rows:
			continue
		model = sum(float(row.get("model_bytes") or 0) for row in rows) / len(rows)
		protocol = sum(float(row.get("protocol_bytes") or 0) for row in rows) / len(rows)
		plt.bar(method, model, label="model" if method == "fedavg" else None)
		plt.bar(method, protocol, bottom=model, label="protocol" if method == "fedavg" else None)
	plt.ylabel("Serialized application payload bytes")
	plt.legend()
	plt.tight_layout()
	plt.savefig(RESULTS / "figures" / "figure_b_communication_decomposition.png", dpi=200)
	plt.close()


def run_priority(priority: int, force: bool = False) -> list[PlannedRun]:
	_mkdirs()
	planned: list[PlannedRun] = []
	if priority >= 1:
		planned.extend(prepare_run_config(category="main", method="flower_secagg", seed=s) for s in SEEDS)
	if priority >= 2:
		planned.extend(prepare_run_config(category="main", method="pqsecagg", seed=s) for s in SEEDS)
	if priority >= 3:
		planned.extend(prepare_run_config(category="main", method="fedavg", seed=s) for s in SEEDS)
	if priority >= 4:
		planned.extend(
			prepare_run_config(category="dropout", method="pqsecagg", seed=42, dropout_seed=s)
			for s in DROP_OUT_SEEDS
		)
	if priority >= 5:
		for threshold in [6, 7, 8]:
			for dropout_seed in DROP_OUT_SEEDS:
				planned.append(prepare_run_config(category="threshold", method="pqsecagg", seed=42, dropout_seed=dropout_seed, threshold=threshold))
	if priority >= 6:
		for method in ["fedprox", "scaffold", "fedmedian"]:
			planned.extend(prepare_run_config(category="main", method=method, seed=s) for s in SEEDS)

	run_results = []
	for idx, run in enumerate(planned, start=1):
		if run.category == "threshold" and run.threshold != 7:
			run_results.append({
				"category": run.category,
				"method": run.method,
				"seed": run.seed,
				"threshold": run.threshold,
				"valid": False,
				"validity_errors": ["not_run_threshold_not_runtime_configurable"],
			})
			continue
		print(f"[{idx}/{len(planned)}] {run.category}:{run.method} seed={run.seed} threshold={run.threshold}", flush=True)
		run_results.append(run_one(run, force=force))
	write_csv(RESULTS / "statistics" / "run_results_incremental.csv", run_results)
	generate_tables(planned)
	return planned


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--priority", type=int, default=5, help="Run through this priority level, default core priority 5")
	parser.add_argument("--manifest-only", action="store_true")
	parser.add_argument("--analyze-only", action="store_true")
	parser.add_argument("--force", action="store_true")
	args = parser.parse_args()
	write_manifest()
	if args.manifest_only:
		return
	if args.analyze_only:
		planned: list[PlannedRun] = []
		if args.priority >= 1:
			planned.extend(prepare_run_config(category="main", method="flower_secagg", seed=s) for s in SEEDS)
		if args.priority >= 2:
			planned.extend(prepare_run_config(category="main", method="pqsecagg", seed=s) for s in SEEDS)
		if args.priority >= 3:
			planned.extend(prepare_run_config(category="main", method="fedavg", seed=s) for s in SEEDS)
		if args.priority >= 4:
			planned.extend(prepare_run_config(category="dropout", method="pqsecagg", seed=42, dropout_seed=s) for s in DROP_OUT_SEEDS)
		if args.priority >= 5:
			for threshold in [6, 7, 8]:
				for dropout_seed in DROP_OUT_SEEDS:
					planned.append(prepare_run_config(category="threshold", method="pqsecagg", seed=42, dropout_seed=dropout_seed, threshold=threshold))
		if args.priority >= 6:
			for method in ["fedprox", "scaffold", "fedmedian"]:
				planned.extend(prepare_run_config(category="main", method=method, seed=s) for s in SEEDS)
		generate_tables(planned)
		return
	run_priority(args.priority, force=args.force)


if __name__ == "__main__":
	main()
