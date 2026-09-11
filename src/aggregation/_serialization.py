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


SECAGG_CONTROL_VERSION = 1
SECAGG_CONTROL_MESSAGE_TYPE = 0x20
SECAGG_EMPTY_HASH = b"\x00" * 32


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


def encode_blob_list(blobs: list[bytes]) -> bytes:
    parts: list[bytes] = [struct.pack("<I", len(blobs))]
    for blob in blobs:
        parts.append(struct.pack("<I", len(blob)))
        parts.append(blob)
    return b"".join(parts)


def decode_blob_list(data: bytes) -> list[bytes]:
    offset = 0
    (count,) = struct.unpack_from("<I", data, offset)
    offset += 4
    blobs: list[bytes] = []
    for _ in range(count):
        (length,) = struct.unpack_from("<I", data, offset)
        offset += 4
        blob = data[offset: offset + length]
        offset += length
        blobs.append(bytes(blob))
    return blobs


def encode_indexed_blobs(entries: list[tuple[int, bytes]]) -> bytes:
    parts: list[bytes] = [struct.pack("<I", len(entries))]
    for idx, blob in entries:
        parts.append(struct.pack("<II", idx, len(blob)))
        parts.append(blob)
    return b"".join(parts)


def decode_indexed_blobs(data: bytes) -> list[tuple[int, bytes]]:
    offset = 0
    (count,) = struct.unpack_from("<I", data, offset)
    offset += 4
    entries: list[tuple[int, bytes]] = []
    for _ in range(count):
        idx, length = struct.unpack_from("<II", data, offset)
        offset += 8
        blob = data[offset: offset + length]
        offset += length
        entries.append((int(idx), bytes(blob)))
    return entries


def encode_int_list(values: list[int]) -> bytes:
    return struct.pack(f"<I{len(values)}I", len(values), *values)


def decode_int_list(data: bytes) -> list[int]:
    offset = 0
    (count,) = struct.unpack_from("<I", data, offset)
    offset += 4
    if count == 0:
        return []
    values = struct.unpack_from(f"<{count}I", data, offset)
    return [int(v) for v in values]


def encode_control_signable(
    *,
    phase: str,
    logical_round: int,
    client_id: int,
    fields: list[tuple[str, bytes]],
) -> bytes:
    phase_b = phase.encode("utf-8")
    parts: list[bytes] = [
        struct.pack("<B", len(phase_b)),
        phase_b,
        struct.pack("<II", int(logical_round), int(client_id)),
        struct.pack("<I", len(fields)),
    ]
    for key, value in fields:
        key_b = key.encode("utf-8")
        parts.append(struct.pack("<H", len(key_b)))
        parts.append(key_b)
        parts.append(struct.pack("<I", len(value)))
        parts.append(value)
    return b"".join(parts)


def encode_server_control_signable(
    *,
    protocol_version: int = SECAGG_CONTROL_VERSION,
    message_type: int = SECAGG_CONTROL_MESSAGE_TYPE,
    session_id: bytes,
    logical_round: int,
    phase: str,
    recipient_client_id: int,
    participant_set_hash: bytes,
    active_set_hash: bytes,
    fields: list[tuple[str, bytes]],
) -> bytes:
    if len(session_id) != 32:
        raise ValueError("session_id must be 32 bytes")
    if len(participant_set_hash) != 32:
        raise ValueError("participant_set_hash must be 32 bytes")
    if len(active_set_hash) != 32:
        raise ValueError("active_set_hash must be 32 bytes")
    phase_b = phase.encode("utf-8")
    parts: list[bytes] = [
        struct.pack("<B", int(protocol_version)),
        session_id,
        struct.pack("<B", int(message_type)),
        struct.pack("<I", int(logical_round)),
        struct.pack("<H", len(phase_b)),
        phase_b,
        struct.pack("<I", int(recipient_client_id)),
        participant_set_hash,
        active_set_hash,
        struct.pack("<I", len(fields)),
    ]
    for key, value in fields:
        key_b = key.encode("utf-8")
        parts.append(struct.pack("<H", len(key_b)))
        parts.append(key_b)
        parts.append(struct.pack("<I", len(value)))
        parts.append(value)
    return b"".join(parts)


def encode_control_int(value: int) -> bytes:
    return struct.pack("<q", int(value))


def encode_control_float(value: float) -> bytes:
    return struct.pack("<d", float(value))


def encode_control_bool(value: bool) -> bytes:
    return b"\x01" if value else b"\x00"
