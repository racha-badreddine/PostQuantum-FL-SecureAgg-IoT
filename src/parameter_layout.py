from __future__ import annotations

from functools import lru_cache
from typing import TypeAlias

import numpy as np

Shape: TypeAlias = tuple[int, ...]
LayoutEntry: TypeAlias = tuple[Shape, str, int]
ParameterLayout: TypeAlias = tuple[LayoutEntry, ...]
ParameterSignature: TypeAlias = tuple[tuple[Shape, str], ...]


def parameter_signature(parameters: list[np.ndarray]) -> ParameterSignature:
    return tuple((tuple(int(dim) for dim in param.shape), np.dtype(param.dtype).str) for param in parameters)


@lru_cache(maxsize=128)
def _cached_layout(signature: ParameterSignature) -> ParameterLayout:
    return tuple(
        (
            shape,
            dtype_str,
            int(np.prod(shape, dtype=np.int64)) if shape else 1,
        )
        for shape, dtype_str in signature
    )


def infer_parameter_layout(parameters: list[np.ndarray]) -> ParameterLayout:
    return _cached_layout(parameter_signature(parameters))


def flatten_with_layout(
    parameters: list[np.ndarray],
    layout: ParameterLayout | None = None,
) -> tuple[np.ndarray, ParameterLayout]:
    resolved_layout = layout if layout is not None else infer_parameter_layout(parameters)
    flat = np.concatenate([param.astype(np.float32, copy=False).ravel() for param in parameters])
    return np.ascontiguousarray(flat, dtype=np.float32), resolved_layout


def unflatten_with_layout(flat: np.ndarray, layout: ParameterLayout) -> list[np.ndarray]:
    restored: list[np.ndarray] = []
    offset = 0
    for shape, dtype_str, n_elems in layout:
        restored.append(flat[offset: offset + n_elems].reshape(shape).astype(np.dtype(dtype_str)))
        offset += n_elems
    return restored
