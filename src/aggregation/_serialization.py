"""Compact numpy array list ↔ bytes serialization for Flower config/metrics.

Flower's FitIns.config and FitRes.metrics only support primitive scalars and
bytes.  This module packs/unpacks a list of numpy arrays (e.g. SCAFFOLD
control variates) into a single bytes object so they can be passed through
those dictionaries.

Format (little-endian):
    [4 bytes: n]                         number of arrays
    for each array:
        [1 byte : len(dtype_str)]        length of dtype string
        [N bytes: dtype_str]             numpy dtype string (e.g. "float64")
        [4 bytes: ndim]                  number of dimensions
        [4*ndim bytes: shape]            shape as uint32 ints
        [dtype.itemsize * prod(shape)]   raw data bytes (C-contiguous)
"""

from __future__ import annotations

import struct
import numpy as np


def encode_arrays(arrays: list[np.ndarray]) -> bytes:
    parts: list[bytes] = []
    parts.append(struct.pack("<I", len(arrays)))
    for arr in arrays:
        arr_c = np.ascontiguousarray(arr)
        dtype_str = arr_c.dtype.str.encode()        # e.g. b"<f4"
        parts.append(struct.pack("<B", len(dtype_str)))
        parts.append(dtype_str)
        parts.append(struct.pack("<I", arr_c.ndim))
        parts.append(struct.pack(f"<{arr_c.ndim}I", *arr_c.shape))
        parts.append(arr_c.tobytes())
    return b"".join(parts)


def decode_arrays(data: bytes) -> list[np.ndarray]:
    offset = 0
    (n,) = struct.unpack_from("<I", data, offset); offset += 4
    arrays: list[np.ndarray] = []
    for _ in range(n):
        (dtype_len,) = struct.unpack_from("<B", data, offset); offset += 1
        dtype_str = data[offset: offset + dtype_len].decode(); offset += dtype_len
        (ndim,) = struct.unpack_from("<I", data, offset); offset += 4
        shape = struct.unpack_from(f"<{ndim}I", data, offset); offset += 4 * ndim
        dtype = np.dtype(dtype_str)
        nbytes = dtype.itemsize * int(np.prod(shape)) if shape else dtype.itemsize
        arr = np.frombuffer(data[offset: offset + nbytes], dtype=dtype).reshape(shape).copy()
        offset += nbytes
        arrays.append(arr)
    return arrays
