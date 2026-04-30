from __future__ import annotations

import sys
import types

import numpy as np

if "flwr" not in sys.modules:
    flwr_stub = types.ModuleType("flwr")
    flwr_stub.client = types.SimpleNamespace(NumPyClient=object)
    sys.modules["flwr"] = flwr_stub

from src.flower_runtime import flatten_parameters, unflatten_parameters
from src.parameter_layout import infer_parameter_layout


def test_infer_parameter_layout_is_cached_for_same_signature() -> None:
    params_a = [np.zeros((2, 3), dtype=np.float32), np.zeros((3,), dtype=np.float32)]
    params_b = [np.ones((2, 3), dtype=np.float32), np.ones((3,), dtype=np.float32)]

    layout_a = infer_parameter_layout(params_a)
    layout_b = infer_parameter_layout(params_b)

    assert layout_a is layout_b


def test_flatten_and_unflatten_roundtrip_with_cached_layout() -> None:
    params = [
        np.arange(6, dtype=np.float32).reshape(2, 3),
        np.array([1.5, 2.5], dtype=np.float32),
    ]

    flat, shapes = flatten_parameters(params)
    restored = unflatten_parameters(flat, shapes)

    for original, recovered in zip(params, restored):
        np.testing.assert_allclose(original, recovered)
