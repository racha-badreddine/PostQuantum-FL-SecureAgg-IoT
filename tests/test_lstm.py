"""
tests/test_lstm.py — Unit tests for LSTMTabularNet.

Run with:  pytest tests/test_lstm.py -v
"""
import pytest
import torch

from models.lstm import LSTMTabularNet


INPUT_DIM = 37    # CICIoT feature count
NUM_CLASSES = 8   # 8-class label_mode


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_batch(batch_size: int, input_dim: int = INPUT_DIM) -> torch.Tensor:
    """Return a random (batch, 1, input_dim) tensor — the expected LSTM input."""
    return torch.randn(batch_size, 1, input_dim)


def make_model(input_dim: int = INPUT_DIM, num_classes: int = NUM_CLASSES, dropout: float = 0.0) -> LSTMTabularNet:
    return LSTMTabularNet(input_dim=input_dim, num_classes=num_classes, dropout=dropout)


# ── Shape tests ────────────────────────────────────────────────────────────────

class TestForwardShape:
    def test_output_shape_single_sample(self):
        model = make_model()
        model.eval()
        x = make_batch(1)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, NUM_CLASSES)

    def test_output_shape_typical_batch(self):
        model = make_model()
        model.eval()
        x = make_batch(64)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (64, NUM_CLASSES)

    def test_output_shape_large_batch(self):
        model = make_model()
        model.eval()
        x = make_batch(512)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (512, NUM_CLASSES)

    def test_output_shape_different_num_classes(self):
        for n in (2, 5, 34):
            model = make_model(num_classes=n)
            model.eval()
            with torch.no_grad():
                out = model(make_batch(16))
            assert out.shape == (16, n), f"failed for num_classes={n}"

    def test_output_shape_different_input_dims(self):
        for d in (10, 20, 37, 64):
            model = make_model(input_dim=d)
            model.eval()
            with torch.no_grad():
                out = model(make_batch(8, input_dim=d))
            assert out.shape == (8, NUM_CLASSES), f"failed for input_dim={d}"


# ── Architecture correctness ───────────────────────────────────────────────────

class TestArchitecture:
    def test_head_is_contracting(self):
        """fc1 must reduce dimension (not expand), to avoid the old 32→64 bug."""
        model = make_model()
        assert model.fc1.out_features < model.fc1.in_features, (
            f"head must contract: fc1 {model.fc1.in_features}→{model.fc1.out_features} expands"
        )

    def test_fc1_feeds_fc_out(self):
        """fc_out input must match fc1 output."""
        model = make_model()
        assert model.fc_out.in_features == model.fc1.out_features

    def test_fc_out_matches_num_classes(self):
        for n in (2, 8, 34):
            model = make_model(num_classes=n)
            assert model.fc_out.out_features == n

    def test_lstm1_hidden_size(self):
        model = make_model()
        assert model.lstm1.hidden_size == LSTMTabularNet.HIDDEN_1

    def test_lstm2_input_matches_lstm1_hidden(self):
        model = make_model()
        assert model.lstm2.input_size == LSTMTabularNet.HIDDEN_1

    def test_lstm2_hidden_size(self):
        model = make_model()
        assert model.lstm2.hidden_size == LSTMTabularNet.HIDDEN_2

    def test_input_norm_exists(self):
        import torch.nn as nn
        model = make_model()
        assert isinstance(model.input_norm, nn.LayerNorm), "input_norm must be LayerNorm"
        assert model.input_norm.normalized_shape == (INPUT_DIM,)

    def test_output_norm_exists(self):
        import torch.nn as nn
        model = make_model()
        assert isinstance(model.output_norm, nn.LayerNorm), "output_norm must be LayerNorm"
        assert model.output_norm.normalized_shape == (LSTMTabularNet.HIDDEN_2,)

    def test_class_constants_consistent(self):
        """HIDDEN_1, HIDDEN_2, HEAD_DIM must match the actual layer sizes."""
        model = make_model()
        assert model.lstm1.hidden_size == LSTMTabularNet.HIDDEN_1
        assert model.lstm2.hidden_size == LSTMTabularNet.HIDDEN_2
        assert model.fc1.out_features == LSTMTabularNet.HEAD_DIM


# ── Determinism & dropout ──────────────────────────────────────────────────────

class TestEvalDeterminism:
    def test_eval_mode_is_deterministic(self):
        """Two forward passes in eval mode must produce identical outputs."""
        model = make_model(dropout=0.5)
        model.eval()
        x = make_batch(32)
        with torch.no_grad():
            out1 = model(x)
            out2 = model(x)
        assert torch.allclose(out1, out2), "eval-mode forward is not deterministic"

    def test_train_mode_differs_due_to_dropout(self):
        """With high dropout, train-mode outputs should differ across calls."""
        torch.manual_seed(0)
        model = make_model(dropout=0.9)
        model.train()
        x = make_batch(64)
        out1 = model(x)
        out2 = model(x)
        # With 90% dropout on 64-sample batches they will almost certainly differ
        assert not torch.allclose(out1, out2), "dropout should make train outputs differ"


# ── Gradient flow ─────────────────────────────────────────────────────────────

class TestGradientFlow:
    def test_all_parameters_receive_gradients(self):
        model = make_model()
        model.train()
        x = make_batch(16)
        loss = model(x).sum()
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, f"no gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"

    def test_no_nan_in_forward(self):
        model = make_model()
        model.eval()
        x = make_batch(64)
        with torch.no_grad():
            out = model(x)
        assert not torch.isnan(out).any(), "NaN in forward output"
        assert not torch.isinf(out).any(), "Inf in forward output"

    def test_handles_zero_input(self):
        """LayerNorm of all-zeros has defined behaviour (outputs zeros)."""
        model = make_model()
        model.eval()
        x = torch.zeros(8, 1, INPUT_DIM)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (8, NUM_CLASSES)
        assert not torch.isnan(out).any()
