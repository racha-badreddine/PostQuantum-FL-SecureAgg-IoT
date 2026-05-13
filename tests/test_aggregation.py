"""
tests/test_aggregation.py — Unit tests for aggregation backends.

Run with:  pytest tests/test_aggregation.py -v
"""
import json
from pathlib import Path

import numpy as np
import pytest

from src.aggregation.base import AggregationContext
from src.aggregation.fedavg import FedAvgAggregator
from src.aggregation.secagg_aggregator import (
    SecAggAggregator,
    _flatten,
    _unflatten,
    _round_id,
)
from src.flower_runtime import _dropout_applies_in_phase
from src.server_app import weighted_average_metrics
from src.shared import summarize_fit_history


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_context(n_clients: int, weights: list[int] | None = None, server_round: int = 1) -> AggregationContext:
    if weights is None:
        weights = [100] * n_clients
    ids = list(range(n_clients))
    return AggregationContext(server_round=server_round, client_weights=weights, client_ids=ids)


def random_params(shapes: list[tuple], seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(s).astype(np.float32) for s in shapes]


LAYER_SHAPES = [(64, 37), (64,), (8, 64), (8,)]  # toy LSTM-like shapes


# ── AggregationContext ────────────────────────────────────────────────────────

class TestAggregationContext:
    def test_total_samples(self):
        ctx = make_context(3, weights=[100, 200, 150])
        assert ctx.total_samples == 450

    def test_num_clients(self):
        ctx = make_context(5)
        assert ctx.num_clients == 5

    def test_empty_weights(self):
        ctx = AggregationContext(server_round=1, client_weights=[], client_ids=[])
        assert ctx.total_samples == 0
        assert ctx.num_clients == 0


# ── FedAvgAggregator ──────────────────────────────────────────────────────────

class TestFedAvgAggregator:
    def test_single_client_returns_same_params(self):
        """With one client the result must equal that client's params."""
        agg = FedAvgAggregator()
        params = random_params(LAYER_SHAPES)
        result = agg.aggregate([params], make_context(1, weights=[42]))
        for r, p in zip(result, params):
            np.testing.assert_allclose(r, p, rtol=1e-5)

    def test_equal_weights_is_plain_mean(self):
        agg = FedAvgAggregator()
        p1 = random_params(LAYER_SHAPES, seed=1)
        p2 = random_params(LAYER_SHAPES, seed=2)
        result = agg.aggregate([p1, p2], make_context(2, weights=[1, 1]))
        for r, a, b in zip(result, p1, p2):
            expected = (a + b) / 2.0
            np.testing.assert_allclose(r, expected, rtol=1e-5)

    def test_weighted_mean_correct(self):
        """Client A has 3× more samples — result should be 0.75·A + 0.25·B."""
        agg = FedAvgAggregator()
        shapes = [(4,)]
        p_a = [np.array([4.0, 4.0, 4.0, 4.0], dtype=np.float32)]
        p_b = [np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)]
        result = agg.aggregate([p_a, p_b], make_context(2, weights=[300, 100]))
        expected = np.array([3.0, 3.0, 3.0, 3.0], dtype=np.float32)
        np.testing.assert_allclose(result[0], expected, rtol=1e-5)

    def test_result_shapes_match_inputs(self):
        agg = FedAvgAggregator()
        updates = [random_params(LAYER_SHAPES, seed=i) for i in range(4)]
        result = agg.aggregate(updates, make_context(4))
        assert len(result) == len(LAYER_SHAPES)
        for r, shape in zip(result, LAYER_SHAPES):
            assert r.shape == shape

    def test_empty_updates_raises(self):
        """FedAvgAggregator must refuse to aggregate with zero total samples."""
        agg = FedAvgAggregator()
        with pytest.raises(ValueError, match="total sample count"):
            agg.aggregate([], make_context(0, weights=[]))


# ── _flatten / _unflatten ─────────────────────────────────────────────────────

class TestFlattenUnflatten:
    def test_roundtrip_preserves_values(self):
        params = random_params(LAYER_SHAPES)
        flat, shapes = _flatten(params)
        restored = _unflatten(flat, shapes)
        for orig, rest in zip(params, restored):
            np.testing.assert_allclose(rest, orig, rtol=1e-6)

    def test_roundtrip_preserves_shapes(self):
        params = random_params(LAYER_SHAPES)
        flat, shapes = _flatten(params)
        restored = _unflatten(flat, shapes)
        for orig, rest in zip(params, restored):
            assert orig.shape == rest.shape

    def test_flat_is_float32_contiguous(self):
        params = random_params(LAYER_SHAPES)
        flat, _ = _flatten(params)
        assert flat.dtype == np.float32
        assert flat.flags["C_CONTIGUOUS"]

    def test_flat_length_equals_total_elements(self):
        shapes = [(10, 5), (5,), (3, 5), (3,)]
        total = sum(np.prod(s) for s in shapes)
        params = random_params(shapes)
        flat, _ = _flatten(params)
        assert len(flat) == total

    def test_scalar_array(self):
        """Arrays with shape () (scalar) must survive the roundtrip."""
        params = [np.array(3.14, dtype=np.float32)]
        flat, shapes = _flatten(params)
        restored = _unflatten(flat, shapes)
        np.testing.assert_allclose(restored[0], params[0], rtol=1e-6)


# ── _round_id ─────────────────────────────────────────────────────────────────

class TestRoundId:
    def test_is_16_bytes(self):
        assert len(_round_id(1)) == 16

    def test_different_rounds_different_ids(self):
        assert _round_id(1) != _round_id(2)

    def test_same_round_same_id(self):
        assert _round_id(42) == _round_id(42)

    def test_is_bytes(self):
        assert isinstance(_round_id(1), bytes)


class TestSecAggScheduling:
    def test_refresh_interval_reduces_total_server_rounds(self):
        agg = SecAggAggregator(
            n_clients=10,
            workflow_mode=True,
            refresh_interval=10,
            collect_keys_once=True,
            num_logical_rounds=50,
        )
        assert agg.total_server_rounds(50) == 156

    def test_non_refresh_round_skips_collect_keys(self):
        agg = SecAggAggregator(
            n_clients=10,
            workflow_mode=True,
            refresh_interval=10,
            collect_keys_once=True,
            num_logical_rounds=12,
        )
        assert agg.phase_name(1) == "collect_keys"
        assert agg.phase_name(2) == "collect_kems"
        assert agg.phase_name(5) == "collect_reveals"
        assert agg.logical_round(6) == 2
        assert agg.phase_name(6) == "collect_shares"
        assert agg.phase_name(7) == "masked_fit"
        assert agg.phase_name(8) == "collect_reveals"
        assert agg.phase_name(9) == "collect_shares"
        assert agg.logical_round(10) == 3
        assert agg.phase_name(10) == "masked_fit"
        assert agg.logical_round(51) == 16
        assert agg.phase_name(51) == "collect_reveals"

    def test_collect_kems_each_round_when_enabled(self):
        agg = SecAggAggregator(
            n_clients=10,
            workflow_mode=True,
            refresh_interval=10,
            collect_keys_once=True,
            num_logical_rounds=3,
            collect_kems_each_round=True,
        )
        assert agg.phase_name(1) == "collect_keys"
        assert agg.phase_name(2) == "collect_kems"
        assert agg.phase_name(5) == "collect_reveals"
        assert agg.logical_round(6) == 2
        assert agg.phase_name(6) == "collect_kems"
        assert agg.phase_name(7) == "collect_shares"
        assert agg.phase_name(8) == "masked_fit"
        assert agg.phase_name(9) == "collect_reveals"

    def test_post_setup_dropout_keeps_reduced_round_schedule(self):
        agg = SecAggAggregator(
            n_clients=10,
            workflow_mode=True,
            refresh_interval=10,
            collect_keys_once=True,
            num_logical_rounds=3,
            collect_keys_each_round=False,
            collect_kems_each_round=False,
        )
        assert agg.phase_name(1) == "collect_keys"
        assert agg.phase_name(2) == "collect_kems"
        assert agg.phase_name(5) == "collect_reveals"
        assert agg.logical_round(6) == 2
        assert agg.phase_name(6) == "collect_shares"
        assert agg.phase_name(7) == "masked_fit"
        assert agg.phase_name(8) == "collect_reveals"


class TestDropoutPhaseSelection:
    def test_post_setup_dropout_applies_only_after_setup(self):
        cfg = {"simulate_dropout": True, "secagg_dropout_phase": "post_setup"}
        assert _dropout_applies_in_phase(cfg, "collect_keys") is False
        assert _dropout_applies_in_phase(cfg, "collect_kems") is False
        assert _dropout_applies_in_phase(cfg, "collect_shares") is False
        assert _dropout_applies_in_phase(cfg, "masked_fit") is True
        assert _dropout_applies_in_phase(cfg, "collect_reveals") is True

    def test_full_round_dropout_applies_everywhere(self):
        cfg = {"simulate_dropout": True, "secagg_dropout_phase": "full_round"}
        assert _dropout_applies_in_phase(cfg, "collect_keys") is True
        assert _dropout_applies_in_phase(cfg, "masked_fit") is True
        assert _dropout_applies_in_phase(cfg, "train") is True

    def test_collect_keys_each_round_when_enabled(self):
        agg = SecAggAggregator(
            n_clients=10,
            workflow_mode=True,
            refresh_interval=10,
            collect_keys_once=True,
            num_logical_rounds=3,
            collect_keys_each_round=True,
            collect_kems_each_round=True,
        )
        assert agg.phase_name(1) == "collect_keys"
        assert agg.phase_name(2) == "collect_kems"
        assert agg.phase_name(5) == "collect_reveals"
        assert agg.logical_round(6) == 2
        assert agg.phase_name(6) == "collect_keys"
        assert agg.phase_name(7) == "collect_kems"
        assert agg.phase_name(8) == "collect_shares"
        assert agg.phase_name(9) == "masked_fit"
        assert agg.phase_name(10) == "collect_reveals"


# ── SecAggAggregator fallback ──────────────────────────────────────────────────

class TestSecAggAggregatorFallback:
    """When the C library is not built, SecAggAggregator must fall back to FedAvg."""

    def _make_agg_with_no_lib(self) -> SecAggAggregator:
        agg = SecAggAggregator(n_clients=4)
        # Force library unavailable regardless of build state
        agg._lib_ok = False
        return agg

    def test_fallback_produces_result(self):
        agg = self._make_agg_with_no_lib()
        updates = [random_params(LAYER_SHAPES, seed=i) for i in range(4)]
        result = agg.aggregate(updates, make_context(4))
        assert len(result) == len(LAYER_SHAPES)

    def test_fallback_matches_fedavg(self):
        agg = self._make_agg_with_no_lib()
        fedavg = FedAvgAggregator()
        updates = [random_params(LAYER_SHAPES, seed=i) for i in range(3)]
        ctx = make_context(3, weights=[100, 200, 150])
        result_secagg = agg.aggregate(updates, ctx)
        result_fedavg = fedavg.aggregate(updates, ctx)
        for r_sa, r_fa in zip(result_secagg, result_fedavg):
            np.testing.assert_allclose(r_sa, r_fa, rtol=1e-5)

    def test_empty_updates_returns_empty(self):
        agg = self._make_agg_with_no_lib()
        assert agg.aggregate([], make_context(0, weights=[])) == []


# ── SecAggAggregator with real library (if available) ─────────────────────────

class TestSecAggAggregatorLive:
    """Full-protocol tests that only run when the C library is built."""

    @pytest.fixture(autouse=True)
    def skip_if_no_lib(self):
        from SecAgg.python_bindings.secagg_ctypes import is_available
        if not is_available():
            pytest.skip("SecAgg C library not built — skipping live protocol tests")

    def test_protocol_produces_correct_weighted_sum(self):
        """SecAgg unmasked result must equal the plain weighted sum."""
        n = 10
        shapes = [(16,)]
        rng = np.random.default_rng(7)
        updates = [rng.standard_normal(shapes[0]).astype(np.float32) for _ in range(n)]
        weights = [rng.integers(50, 200) for _ in range(n)]
        total = sum(weights)

        # Expected: weighted average via plain FedAvg
        fedavg = FedAvgAggregator()
        ctx = AggregationContext(
            server_round=1,
            client_weights=weights,
            client_ids=list(range(n)),
        )
        expected = fedavg.aggregate([[u] for u in updates], ctx)

        # SecAgg result
        agg = SecAggAggregator(n_clients=n)
        result = agg.aggregate([[u] for u in updates], ctx)

        np.testing.assert_allclose(result[0], expected[0], rtol=1e-4, atol=1e-4)


class TestReportingSummaries:
    def test_weighted_average_metrics_skips_secagg_transport_fields(self):
        metrics = [
            (
                2,
                {
                    "best_val_loss": 1.0,
                    "client_id": 1.0,
                    "secagg_phase": "collect_keys",
                    "secagg_control_uplink_bytes": 100.0,
                    "secagg_control_downlink_bytes": 50.0,
                    "secagg_state_uplink_bytes": 10.0,
                    "secagg_state_downlink_bytes": 5.0,
                },
            ),
            (
                1,
                {
                    "best_val_loss": 4.0,
                    "client_id": 2.0,
                    "secagg_phase": "collect_keys",
                    "secagg_control_uplink_bytes": 200.0,
                    "secagg_control_downlink_bytes": 60.0,
                    "secagg_state_uplink_bytes": 20.0,
                    "secagg_state_downlink_bytes": 6.0,
                },
            ),
        ]

        result = weighted_average_metrics(metrics)

        assert "client_id" not in result
        assert "secagg_phase" not in result
        assert "secagg_control_uplink_bytes" not in result
        assert result["best_val_loss"] == pytest.approx((2.0 * 1.0 + 1.0 * 4.0) / 3.0)

    def test_summarize_fit_history_non_secagg_defaults(self):
        fit_history = [
            {
                "round": 1,
                "aggregation_latency_s": 0.01,
                "communication_cost_bytes": 1000,
                "straggler_delay_s": 1.5,
                "total_energy_mj": 10.0,
            },
            {
                "round": 2,
                "aggregation_latency_s": 0.02,
                "communication_cost_bytes": 3000,
                "straggler_delay_s": 2.5,
                "total_energy_mj": 20.0,
            },
        ]

        summary = summarize_fit_history(fit_history)

        assert summary["rounds_completed"] == 2
        assert summary["logical_rounds_completed"] == 2
        assert summary["communication"]["total_bytes"] == 4000
        assert summary["communication"]["model_bytes"] == 4000
        assert summary["communication"]["secagg_control_bytes"] == 0
        assert summary["communication"]["secagg_state_sync_bytes"] == 0
        assert summary["latency"]["avg_aggregation_ms"] == pytest.approx(15.0)
        assert summary["latency"]["max_aggregation_ms"] == pytest.approx(20.0)
        assert summary["latency"]["avg_client_phase_ms"] == pytest.approx(0.0)
        assert summary["latency"]["max_client_phase_ms"] == pytest.approx(0.0)
        assert summary["resources"]["max_straggler_delay_s"] == pytest.approx(2.5)
        assert summary["resources"]["total_energy_mj"] == pytest.approx(30.0)
        assert summary["phase_summary"]["train"]["rounds"] == 2

    def test_summarize_fit_history_secagg_phase_breakdown(self):
        fit_history = [
            {
                "round": 1,
                "secagg_phase": "collect_keys",
                "aggregation_latency_s": 0.001,
                "secagg_client_phase_ms": 5.0,
                "communication_cost_bytes": 100,
                "model_communication_bytes": 10,
                "secagg_control_uplink_bytes": 20,
                "secagg_control_downlink_bytes": 30,
                "secagg_state_uplink_bytes": 5,
                "secagg_state_downlink_bytes": 35,
                "secagg_reused_keys": 7,
            },
            {
                "round": 2,
                "secagg_phase": "collect_reveals",
                "aggregation_latency_s": 0.002,
                "secagg_client_phase_ms": 12.0,
                "communication_cost_bytes": 200,
                "model_communication_bytes": 20,
                "secagg_control_uplink_bytes": 40,
                "secagg_control_downlink_bytes": 10,
                "secagg_state_uplink_bytes": 15,
                "secagg_state_downlink_bytes": 115,
                "secagg_survivor_count": 7,
                "secagg_dropout_count": 3,
            },
        ]

        summary = summarize_fit_history(fit_history)

        assert summary["rounds_completed"] == 2
        assert summary["logical_rounds_completed"] == 1
        assert summary["communication"]["total_bytes"] == 300
        assert summary["communication"]["model_bytes"] == 30
        assert summary["communication"]["secagg_control_bytes"] == 100
        assert summary["communication"]["secagg_state_sync_bytes"] == 170
        assert summary["latency"]["avg_client_phase_ms"] == pytest.approx(8.5)
        assert summary["latency"]["max_client_phase_ms"] == pytest.approx(12.0)
        assert summary["phase_summary"]["collect_keys"]["communication_bytes"] == 100
        assert summary["phase_summary"]["collect_reveals"]["secagg_control_bytes"] == 50
        assert summary["phase_summary"]["collect_keys"]["reused_keys"] == 7
        assert summary["phase_summary"]["collect_reveals"]["survivor_count"] == 7
        assert summary["phase_summary"]["collect_reveals"]["dropout_count"] == 3


class TestExperimentConfigs:
    def test_method_configs_share_same_baseline(self):
        config_dir = Path(__file__).resolve().parents[1] / "configs"
        config_names = [
            "app_config_initial.json",
            "app_config_fedprox.json",
            "app_config_fedmedian.json",
            "app_config_scaffold.json",
            "app_config_secagg.json",
        ]
        configs = {
            name: json.loads((config_dir / name).read_text(encoding="utf-8"))
            for name in config_names
        }

        baseline_keys = [
            "label_mode",
            "num_rounds",
            "num_clients",
            "local_epochs",
            "batch_size",
            "learning_rate",
            "scheduler",
            "partition",
            "class_weight_power",
            "class_weight_clip_max",
            "hidden_layer_sizes",
            "use_batch_norm",
            "grad_clip_norm",
            "model_type",
            "dataset_dir",
            "label_column",
            "sample_size",
            "sample_size_mode",
            "test_size",
            "random_state",
            "drop_columns",
            "weight_decay",
            "optimizer",
            "dropout",
            "fraction_fit",
            "fraction_evaluate",
            "secagg_refresh_interval",
            "secagg_collect_keys_once",
            "device_heterogeneity",
            "simulate_dropout",
            "no_class_weights",
            "device",
            "use_gpu",
            "gpu_id",
            "num_cpus_per_client",
            "num_gpus_per_client",
            "disable_cudnn_for_lstm",
        ]

        reference = configs["app_config_initial.json"]
        for name, cfg in configs.items():
            for key in baseline_keys:
                assert cfg[key] == reference[key], f"{name} drifted on baseline key '{key}'"

        assert configs["app_config_initial.json"]["aggregation"] == "fedavg"
        assert configs["app_config_fedprox.json"]["aggregation"] == "fedprox"
        assert configs["app_config_fedprox.json"]["fedprox_mu"] == pytest.approx(0.01)
        assert configs["app_config_fedmedian.json"]["aggregation"] == "fedmedian"
        assert configs["app_config_scaffold.json"]["aggregation"] == "scaffold"
        assert configs["app_config_scaffold.json"]["scaffold_server_lr"] == pytest.approx(1.0)
        assert configs["app_config_secagg.json"]["aggregation"] == "pqsecagg"
