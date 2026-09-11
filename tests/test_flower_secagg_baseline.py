from __future__ import annotations

import importlib

import numpy as np
import pytest
from flwr.common.secure_aggregation.ndarrays_arithmetic import (
	factor_combine,
	factor_extract,
	parameters_addition,
	parameters_mod,
	parameters_multiply,
)
from flwr.common.secure_aggregation.quantization import dequantize, quantize

from src import shared
from src.flower_secagg_baseline import (
	IMPLEMENTATION,
	PROTOCOL_ORIGIN,
	estimate_masked_model_uplink_bytes,
	estimate_protocol_payload_bytes,
	metadata,
)
from src.server_app import _flower_secagg_workflow, build_aggregator


def _flower_quantized_average(
	updates: list[list[np.ndarray]],
	weights: list[int],
	*,
	max_weight: float = 1000.0,
	clipping_range: float = 8.0,
	quantization_range: int = 4_194_304,
	modulus_range: int = 2_147_483_648,
) -> list[np.ndarray]:
	masked_vector = None
	for update, weight in zip(updates, weights, strict=True):
		ratio = weight / max_weight
		q_ratio = round(ratio * quantization_range)
		dq_ratio = q_ratio / quantization_range
		params = parameters_multiply(update, dq_ratio)
		quantized = quantize(params, clipping_range, quantization_range)
		quantized = [arr.astype(np.int64) for arr in quantized]
		quantized = factor_combine(q_ratio, quantized)
		masked_vector = quantized if masked_vector is None else parameters_addition(masked_vector, quantized)
	assert masked_vector is not None
	recon_parameters = parameters_mod(masked_vector, modulus_range)
	q_total_ratio, recon_parameters = factor_extract(recon_parameters)
	inv_dq_total_ratio = quantization_range / q_total_ratio
	aggregated = dequantize(recon_parameters, clipping_range, quantization_range)
	offset = -(len(updates) - 1) * clipping_range
	for vec in aggregated:
		vec += offset
		vec *= inv_dq_total_ratio
	return aggregated


def test_flower_secagg_modules_are_installed() -> None:
	assert importlib.import_module("flwr.server.workflow.secure_aggregation").SecAggWorkflow
	assert importlib.import_module("flwr.client.mod.secure_aggregation").secagg_mod
	assert importlib.import_module("flwr.client.mod.secure_aggregation").secaggplus_mod


def test_flower_secagg_config_selects_builtin_workflow() -> None:
	cfg = shared.normalize_config(
		{
			"aggregation": "flower_secagg",
			"num_clients": 10,
			"num_rounds": 1,
			"local_epochs": 1,
			"test_size": 0.2,
		},
		config_path="dummy.json",
	)
	assert cfg["protocol_origin"] == PROTOCOL_ORIGIN
	assert cfg["implementation"] == IMPLEMENTATION
	assert build_aggregator(cfg).__class__.__name__ == "FedAvgAggregator"
	assert _flower_secagg_workflow(cfg).__class__.__name__ == "DefaultWorkflow"


def test_flower_secagg_metadata_records_non_custom_implementation() -> None:
	info = metadata()
	assert info["protocol_origin"] == "Bonawitz et al. CCS 2017"
	assert info["implementation"] == "Flower 1.28 SecAgg"
	assert "flwr.server.workflow.secure_aggregation.SecAggWorkflow" in info["flower_modules"].values()
	assert "SECP384R1" in info["flower_1_28_primitives"]["key_agreement"]


def test_flower_secagg_payload_accounting_balances_directions() -> None:
	params = [np.zeros((3, 4), dtype=np.float32), np.zeros((2,), dtype=np.float32)]
	masked_uplink = estimate_masked_model_uplink_bytes(params, num_clients=10)
	estimate = estimate_protocol_payload_bytes(
		num_clients=10,
		threshold=7,
		active_clients=10,
		model_downlink_bytes=560,
		masked_model_uplink_bytes=masked_uplink,
		round_id=1,
	)
	assert estimate.secagg_state_sync_bytes == 0
	assert estimate.uplink_bytes + estimate.downlink_bytes == estimate.total_bytes
	assert estimate.model_bytes == 560 + masked_uplink
	assert estimate.encrypted_share_bytes > 0
	assert "excludes_ray_grpc_framing" in estimate.measurement_basis


def test_flower_quantization_introduces_bounded_numerical_error() -> None:
	rng = np.random.default_rng(42)
	updates = [[rng.normal(0.0, 0.1, size=32).astype(np.float64)] for _ in range(10)]
	weights = [100] * 10
	plain = sum(update[0] * weight for update, weight in zip(updates, weights, strict=True)) / sum(weights)
	np.random.seed(42)
	secured = _flower_quantized_average(updates, weights)[0]
	max_abs_diff = float(np.max(np.abs(plain - secured)))
	assert max_abs_diff < 2e-5
	assert max_abs_diff > 0.0
