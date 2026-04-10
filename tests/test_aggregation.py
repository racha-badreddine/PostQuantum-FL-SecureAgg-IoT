"""
tests/test_aggregation.py — Unit tests for aggregation backends.

Run with:  pytest tests/test_aggregation.py -v
"""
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
