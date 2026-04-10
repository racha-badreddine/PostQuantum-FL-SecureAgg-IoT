"""
tests/test_fl_pipeline.py — Integration tests for the FL workflow.

Exercises the full path:
  build_model → get_model_parameters → set_model_parameters → fit → predict

No real dataset is needed — all data is synthetic.

Run with:  pytest tests/test_fl_pipeline.py -v
"""
import numpy as np
import pytest
import torch

from utils.model import TorchLSTMClassifier, TorchMLPClassifier
from utils.dataset import _allocate_samples_per_file
from src.flower_runtime import (
    build_model,
    get_model_parameters,
    set_model_parameters,
    compute_client_class_weights,
    ensure_min_samples_per_present_class,
    scale_class_weights,
)


# ── Synthetic data helpers ────────────────────────────────────────────────────

INPUT_DIM = 37
NUM_CLASSES = 8


def make_xy(n: int = 200, n_classes: int = NUM_CLASSES, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, INPUT_DIM)).astype(np.float32)
    y = rng.integers(0, n_classes, size=n)
    # Ensure every class appears at least once
    for c in range(n_classes):
        y[c] = c
    return x, y


def _base_cfg() -> dict:
    return {
        "model_type": "lstm",
        "random_state": 42,
        "dropout": 0.0,          # no dropout for deterministic tests
        "local_epochs": 2,
        "batch_size": 32,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "scheduler": "none",
        "scheduler_t_max": None,
        "scheduler_patience": 2,
        "scheduler_factor": 0.5,
        "min_learning_rate": 1e-6,
        "label_smoothing": 0.0,
        "grad_clip_norm": 0.0,
        "patience": 999,          # never early-stop in tests
        "validation_split": 0.1,
        "device": "cpu",
        "log_every": 999,
        "disable_cudnn_for_lstm": False,
    }


# ── build_model ───────────────────────────────────────────────────────────────

class TestBuildModel:
    def test_build_lstm(self):
        cfg = _base_cfg()
        model = build_model("lstm", cfg, INPUT_DIM, NUM_CLASSES)
        assert isinstance(model, TorchLSTMClassifier)

    def test_build_mlp(self):
        cfg = _base_cfg()
        cfg["hidden_layer_sizes"] = [64, 32]
        cfg["use_batch_norm"] = False
        model = build_model("mlp", cfg, INPUT_DIM, NUM_CLASSES)
        assert isinstance(model, TorchMLPClassifier)

    def test_build_unknown_raises(self):
        with pytest.raises(ValueError):
            build_model("transformer", _base_cfg(), INPUT_DIM, NUM_CLASSES)


# ── get_model_parameters / set_model_parameters ───────────────────────────────

class TestParameterRoundtrip:
    def _build(self) -> TorchLSTMClassifier:
        cfg = _base_cfg()
        return build_model("lstm", cfg, INPUT_DIM, NUM_CLASSES)

    def test_get_returns_list_of_arrays(self):
        model = self._build()
        params = get_model_parameters(model)
        assert isinstance(params, list)
        assert all(isinstance(p, np.ndarray) for p in params)

    def test_parameter_count_matches_state_dict(self):
        model = self._build()
        params = get_model_parameters(model)
        assert len(params) == len(model.model.state_dict())

    def test_set_and_get_roundtrip(self):
        """Parameters survived a set→get cycle must be bit-identical."""
        model = self._build()
        orig_params = get_model_parameters(model)
        # Perturb the model
        for p in model.model.parameters():
            p.data.fill_(0.0)
        # Restore
        set_model_parameters(model, orig_params)
        restored = get_model_parameters(model)
        for orig, rest in zip(orig_params, restored):
            np.testing.assert_array_equal(orig, rest)

    def test_set_wrong_count_raises(self):
        model = self._build()
        params = get_model_parameters(model)
        with pytest.raises(ValueError, match="mismatch"):
            set_model_parameters(model, params[:-1])


# ── TorchLSTMClassifier.fit / predict ────────────────────────────────────────

class TestLSTMClassifierFitPredict:
    def _classifier(self) -> TorchLSTMClassifier:
        return TorchLSTMClassifier(
            input_dim=INPUT_DIM,
            num_classes=NUM_CLASSES,
            dropout=0.0,
            epochs=2,
            batch_size=32,
            learning_rate=1e-3,
            weight_decay=0.0,
            optimizer_name="adamw",
            scheduler_name="none",
            patience=999,
            validation_split=0.1,
            random_state=42,
            device="cpu",
            verbose=False,
        )

    def test_fit_returns_dict_with_required_keys(self):
        clf = self._classifier()
        x, y = make_xy()
        summary = clf.fit(x, y)
        assert "best_epoch" in summary
        assert "best_val_loss" in summary
        assert "history" in summary

    def test_predict_shape(self):
        clf = self._classifier()
        x, y = make_xy()
        clf.fit(x, y)
        preds = clf.predict(x)
        assert preds.shape == (len(x),)

    def test_predict_values_in_range(self):
        clf = self._classifier()
        x, y = make_xy()
        clf.fit(x, y)
        preds = clf.predict(x)
        assert preds.min() >= 0
        assert preds.max() < NUM_CLASSES

    def test_predict_before_fit_raises(self):
        clf = self._classifier()
        x, _ = make_xy(n=10)
        with pytest.raises(RuntimeError, match="fitted"):
            clf.predict(x)

    def test_evaluate_returns_loss_and_accuracy(self):
        clf = self._classifier()
        x, y = make_xy()
        clf.fit(x, y)
        result = clf.evaluate(x, y)
        assert "loss" in result and "accuracy" in result
        assert result["accuracy"] >= 0.0 and result["accuracy"] <= 1.0

    def test_fit_is_fitted_flag_set(self):
        clf = self._classifier()
        x, y = make_xy()
        assert not clf.is_fitted
        clf.fit(x, y)
        assert clf.is_fitted

    def test_parameters_change_after_fit(self):
        """At least one parameter must change from the initial random values."""
        clf = self._classifier()
        x, y = make_xy()
        # .copy() is essential: get_model_parameters returns numpy views into
        # the model's parameter storage, so without copy we'd be comparing
        # the final weights against themselves.
        params_before = [p.copy() for p in get_model_parameters(clf)]
        clf.fit(x, y)
        params_after = get_model_parameters(clf)
        any_changed = any(
            not np.allclose(b, a) for b, a in zip(params_before, params_after)
        )
        assert any_changed, "no parameters changed after fit — something is wrong"

    def test_predict_proba_shape_and_sums_to_one(self):
        clf = self._classifier()
        # Need enough samples so stratified 10%-val split has ≥2 per class
        x, y = make_xy(n=200)
        clf.fit(x, y)
        proba = clf.predict_proba(x)
        assert proba.shape == (len(x), NUM_CLASSES)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)


# ── compute_client_class_weights ──────────────────────────────────────────────

class TestComputeClientClassWeights:
    def test_returns_array_of_correct_length(self):
        y = np.array([0, 0, 0, 1, 1, 2])
        weights = compute_client_class_weights(y, num_classes=4, power=1.0, clip_max=None)
        assert weights is not None
        assert len(weights) == 4

    def test_minority_class_gets_higher_weight(self):
        # Class 0: 90 samples, class 1: 10 samples → class 1 should have higher weight
        y = np.array([0] * 90 + [1] * 10)
        weights = compute_client_class_weights(y, num_classes=2, power=1.0, clip_max=None)
        assert weights is not None
        assert weights[1] > weights[0], "minority class must have higher weight"

    def test_single_class_returns_none(self):
        y = np.array([2, 2, 2])
        result = compute_client_class_weights(y, num_classes=4, power=1.0, clip_max=None)
        assert result is None, "single-class partition must return None"

    def test_clip_max_applied(self):
        y = np.array([0] * 1000 + [1] * 1)
        weights = compute_client_class_weights(y, num_classes=2, power=1.0, clip_max=5.0)
        assert weights is not None
        assert weights.max() <= 5.0 + 1e-9

    def test_power_zero_point_five_reduces_imbalance(self):
        y = np.array([0] * 100 + [1] * 1)
        w1 = compute_client_class_weights(y, num_classes=2, power=1.0, clip_max=None)
        w05 = compute_client_class_weights(y, num_classes=2, power=0.5, clip_max=None)
        assert w1 is not None and w05 is not None
        # power=0.5 should compress the ratio compared to power=1.0
        ratio_1 = w1[1] / w1[0]
        ratio_05 = w05[1] / w05[0]
        assert ratio_05 < ratio_1, "power < 1 must reduce class imbalance"


# ── scale_class_weights ───────────────────────────────────────────────────────

class TestScaleClassWeights:
    def test_power_one_no_change(self):
        raw = np.array([1.0, 2.0, 4.0])
        result = scale_class_weights(raw, power=1.0, clip_max=None)
        np.testing.assert_allclose(result, raw)

    def test_power_half_takes_sqrt(self):
        raw = np.array([4.0, 9.0])
        result = scale_class_weights(raw, power=0.5, clip_max=None)
        np.testing.assert_allclose(result, [2.0, 3.0])

    def test_clip_max_caps_values(self):
        raw = np.array([1.0, 100.0, 50.0])
        result = scale_class_weights(raw, power=1.0, clip_max=10.0)
        assert result.max() <= 10.0 + 1e-9

    def test_invalid_power_raises(self):
        with pytest.raises(ValueError):
            scale_class_weights(np.array([1.0]), power=0.0, clip_max=None)


# ── ensure_min_samples_per_present_class ──────────────────────────────────────

class TestEnsureMinSamples:
    def test_upsamples_minority_class(self):
        x = np.eye(10)
        y = np.array([0] * 9 + [1])   # class 1 has only 1 sample
        x_aug, y_aug = ensure_min_samples_per_present_class(x, y, min_count=3, random_state=0)
        _, counts = np.unique(y_aug, return_counts=True)
        assert counts.min() >= 3

    def test_no_change_when_all_classes_sufficient(self):
        x = np.ones((20, 5))
        y = np.array([0] * 10 + [1] * 10)
        x_aug, y_aug = ensure_min_samples_per_present_class(x, y, min_count=2, random_state=0)
        assert len(x_aug) == len(x)

    def test_min_count_one_no_change(self):
        x = np.ones((5, 3))
        y = np.array([0, 0, 0, 1, 2])
        x_aug, y_aug = ensure_min_samples_per_present_class(x, y, min_count=1, random_state=0)
        assert len(x_aug) == len(x)

    def test_augmented_x_y_same_length(self):
        x = np.ones((10, 4))
        y = np.array([0] * 9 + [1])
        x_aug, y_aug = ensure_min_samples_per_present_class(x, y, min_count=5, random_state=1)
        assert len(x_aug) == len(y_aug)


# ── _allocate_samples_per_file ────────────────────────────────────────────────

class TestAllocateSamplesPerFile:
    def test_total_allocated_equals_sample_size(self):
        row_counts = [1000, 2000, 500, 800]
        alloc = _allocate_samples_per_file(row_counts, sample_size=1000)
        assert sum(alloc) == 1000

    def test_allocation_proportional(self):
        """Larger file should receive more samples."""
        row_counts = [100, 900]
        alloc = _allocate_samples_per_file(row_counts, sample_size=100)
        assert alloc[1] > alloc[0]

    def test_no_file_gets_more_than_its_rows(self):
        row_counts = [5, 10, 3]
        alloc = _allocate_samples_per_file(row_counts, sample_size=20)
        for a, r in zip(alloc, row_counts):
            assert a <= r

    def test_zero_row_count_raises(self):
        with pytest.raises(ValueError):
            _allocate_samples_per_file([0, 0], sample_size=10)

    def test_sample_size_larger_than_available(self):
        """When sample_size > total rows, allocate what's available."""
        row_counts = [5, 5]
        alloc = _allocate_samples_per_file(row_counts, sample_size=100)
        assert sum(alloc) <= sum(row_counts)
