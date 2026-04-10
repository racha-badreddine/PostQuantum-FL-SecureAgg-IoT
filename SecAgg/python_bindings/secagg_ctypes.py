"""
secagg_ctypes.py — ctypes bindings for the SecAgg C bridge shared library.

The library (secagg_bridge.dll / libsecagg_bridge.so) must be built before
this module is useful.  Build instructions:

    cd SecAgg
    cmake -B build
    cmake --build build

If the library is not found, is_available() returns False and
SecAggSimulator raises RuntimeError on construction.
"""
from __future__ import annotations

import ctypes
import pathlib
import sys
from typing import Optional

import numpy as np


# ── Locate the shared library ──────────────────────────────────────────────────

def _find_library() -> Optional[pathlib.Path]:
    # This file lives at  SecAgg/python_bindings/secagg_ctypes.py
    here = pathlib.Path(__file__).parent          # SecAgg/python_bindings/
    root = here.parent                             # SecAgg/

    platform = sys.platform
    if platform.startswith("win"):
        names = ["secagg_bridge.dll"]
    elif platform == "darwin":
        names = ["libsecagg_bridge.dylib"]
    else:
        names = ["libsecagg_bridge.so"]

    search_dirs = [
        root / "build" / "Release",
        root / "build" / "Debug",
        root / "build",
        root,
    ]

    for d in search_dirs:
        for name in names:
            candidate = d / name
            if candidate.exists():
                return candidate

    return None


# ── Load the library and bind function signatures ──────────────────────────────

_LIB_PATH = _find_library()
_lib: Optional[ctypes.CDLL] = None

if _LIB_PATH is not None:
    try:
        _lib = ctypes.CDLL(str(_LIB_PATH))

        # int secagg_sim_crypto_init(void)
        _lib.secagg_sim_crypto_init.argtypes = []
        _lib.secagg_sim_crypto_init.restype  = ctypes.c_int

        # secagg_sim_t *secagg_sim_new(int, uint32_t, const uint8_t *)
        _lib.secagg_sim_new.argtypes = [
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_char_p,
        ]
        _lib.secagg_sim_new.restype = ctypes.c_void_p

        # void secagg_sim_free(secagg_sim_t *)
        _lib.secagg_sim_free.argtypes = [ctypes.c_void_p]
        _lib.secagg_sim_free.restype  = None

        # int secagg_sim_setup(secagg_sim_t *)
        _lib.secagg_sim_setup.argtypes = [ctypes.c_void_p]
        _lib.secagg_sim_setup.restype  = ctypes.c_int

        # int secagg_sim_set_participants(secagg_sim_t *, const int *, int)
        _lib.secagg_sim_set_participants.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
        ]
        _lib.secagg_sim_set_participants.restype = ctypes.c_int

        # int secagg_sim_process_update(secagg_sim_t *, int, float *)
        _lib.secagg_sim_process_update.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        _lib.secagg_sim_process_update.restype = ctypes.c_int

        # int secagg_sim_recover(secagg_sim_t *, float *)
        _lib.secagg_sim_recover.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
        ]
        _lib.secagg_sim_recover.restype = ctypes.c_int

        # const char *secagg_sim_last_error(void)
        _lib.secagg_sim_last_error.argtypes = []
        _lib.secagg_sim_last_error.restype  = ctypes.c_char_p

        # Initialize libsodium once at import time
        rc = _lib.secagg_sim_crypto_init()
        if rc != 0:
            _lib = None   # treat as unavailable if sodium fails to init

    except (OSError, AttributeError):
        _lib = None


def is_available() -> bool:
    """Return True iff the SecAgg C bridge library is loaded and ready."""
    return _lib is not None


def _last_error() -> str:
    if _lib is None:
        return "(library not loaded)"
    msg = _lib.secagg_sim_last_error()
    return msg.decode("utf-8", errors="replace") if msg else "(no error)"


# ── High-level Python wrapper ──────────────────────────────────────────────────

class SecAggSimulator:
    """Full SecAgg+ protocol simulator backed by the C library.

    Simulates the protocol server-side:
      1. setup()                — key exchange for all n_clients
      2. set_participants()     — declare which clients respond this round
      3. process_update()       — mask + accumulate one client's update
      4. recover()              — reveal phase + aggregate reconstruction

    The result of recover() is the **sum** of all surviving clients'
    (unmasked) updates.  The FL aggregator divides by the total sample
    count (or applies per-client weights) to produce the global model.

    In a real deployment clients would run the masking on their own devices.
    Here everything runs server-side to demonstrate protocol correctness.

    Raises:
        RuntimeError: If the C library is not built or any protocol step fails.
    """

    def __init__(self, n_clients: int, update_len: int, round_id: bytes) -> None:
        if _lib is None:
            raise RuntimeError(
                "SecAgg C library not found. Build it first:\n"
                "  cd SecAgg\n"
                "  cmake -B build\n"
                "  cmake --build build\n"
                f"Searched: {_LIB_PATH}"
            )
        if len(round_id) != 16:
            raise ValueError(f"round_id must be exactly 16 bytes, got {len(round_id)}")

        self._update_len = update_len
        self._n_clients  = n_clients
        self._finalized  = False

        self._handle = _lib.secagg_sim_new(n_clients, update_len, round_id)
        if self._handle is None:
            raise RuntimeError(f"secagg_sim_new failed: {_last_error()}")

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        if h is not None and _lib is not None:
            _lib.secagg_sim_free(h)
            self._handle = None

    # ── Protocol steps ─────────────────────────────────────────────────────

    def setup(self) -> None:
        """Run full key exchange: keygen → peer registration → pairwise KEM → Shamir shares."""
        rc = _lib.secagg_sim_setup(self._handle)
        if rc != 0:
            raise RuntimeError(f"secagg_sim_setup failed (rc={rc}): {_last_error()}")

    def set_participants(self, received_ids: list[int]) -> None:
        """Declare which client IDs will submit updates this round.

        Must be called after setup() and before the first process_update().

        Args:
            received_ids: List of 0-based client partition IDs that responded.
        """
        n = len(received_ids)
        arr = (ctypes.c_int * n)(*received_ids)
        rc = _lib.secagg_sim_set_participants(self._handle, arr, n)
        if rc != 0:
            raise RuntimeError(
                f"secagg_sim_set_participants failed (rc={rc}): {_last_error()}"
            )

    def process_update(self, client_id: int, update: np.ndarray) -> np.ndarray:
        """Apply the SecAgg mask for client_id, then feed into server accumulator.

        Args:
            client_id: 0-based client partition ID.
            update:    Flat float32 numpy array of length update_len.
                       The array is modified **in-place** (mask is added).

        Returns:
            The same array, now containing the masked update.
        """
        # Fast path: _flatten() always produces a float32 C-contiguous array.
        # Only fall back to ascontiguousarray when the caller breaks that contract.
        if update.dtype == np.float32 and update.flags["C_CONTIGUOUS"]:
            buf = update
        else:
            buf = np.ascontiguousarray(update, dtype=np.float32)
        ptr = buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        rc = _lib.secagg_sim_process_update(self._handle, client_id, ptr)
        if rc != 0:
            raise RuntimeError(
                f"secagg_sim_process_update(client={client_id}) "
                f"failed (rc={rc}): {_last_error()}"
            )
        return buf

    def recover(self) -> np.ndarray:
        """Run reveal phase and recover the unmasked aggregate.

        Returns:
            1-D float32 array of length update_len — the **sum** of all
            surviving clients' original (unmasked) updates.
        """
        result = np.zeros(self._update_len, dtype=np.float32)
        ptr = result.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        rc = _lib.secagg_sim_recover(self._handle, ptr)
        if rc != 0:
            raise RuntimeError(
                f"secagg_sim_recover failed (rc={rc}): {_last_error()}"
            )
        self._finalized = True
        return result
