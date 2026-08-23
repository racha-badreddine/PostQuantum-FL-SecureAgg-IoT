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
import os
import pathlib
import sys
from typing import Optional

import numpy as np

SECAGG_SIGN_PK_LEN = 1952
SECAGG_SIGN_SK_LEN = 4032
SECAGG_SIG_LEN = 3309
SECAGG_BOX_PK_LEN = 1184
SECAGG_SESSION_ID_LEN = 32
DEFAULT_SESSION_ID = b"\x00" * SECAGG_SESSION_ID_LEN


# ── Locate the shared library ──────────────────────────────────────────────────

def _find_library() -> Optional[pathlib.Path]:
    # This file lives at  SecAgg/python_bindings/secagg_ctypes.py
    here = pathlib.Path(__file__).parent          # SecAgg/python_bindings/
    root = here.parent                             # SecAgg/

    platform = sys.platform
    variant = os.environ.get("SECAGG_BRIDGE_VARIANT", "").strip().lower()
    if variant and variant not in {"t6", "t7", "t8"}:
        variant = ""

    if platform.startswith("win"):
        names = [f"secagg_bridge_{variant}.dll"] if variant else ["secagg_bridge.dll"]
    elif platform == "darwin":
        names = [f"libsecagg_bridge_{variant}.dylib"] if variant else ["libsecagg_bridge.dylib"]
    else:
        names = [f"libsecagg_bridge_{variant}.so"] if variant else ["libsecagg_bridge.so"]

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

        _lib.secagg_sign_keygen.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        _lib.secagg_sign_keygen.restype = ctypes.c_int

        _lib.secagg_sign_message.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        _lib.secagg_sign_message.restype = ctypes.c_int

        _lib.secagg_verify_message.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        _lib.secagg_verify_message.restype = ctypes.c_int

        _lib.secagg_buffer_free.argtypes = [ctypes.c_void_p]
        _lib.secagg_buffer_free.restype = None

        _lib.secagg_client_new.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        _lib.secagg_client_new.restype = ctypes.c_void_p

        _lib.secagg_client_free.argtypes = [ctypes.c_void_p]
        _lib.secagg_client_free.restype = None

        _lib.secagg_client_get_public_keys.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        _lib.secagg_client_get_public_keys.restype = ctypes.c_int

        _lib.secagg_client_register_peer_keys.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        _lib.secagg_client_register_peer_keys.restype = ctypes.c_int

        _lib.secagg_client_make_peer_kem_ciphertext.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        _lib.secagg_client_make_peer_kem_ciphertext.restype = ctypes.c_int

        _lib.secagg_client_make_peer_kem_envelope.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        _lib.secagg_client_make_peer_kem_envelope.restype = ctypes.c_int

        _lib.secagg_client_accept_peer_kem_ciphertext.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        _lib.secagg_client_accept_peer_kem_ciphertext.restype = ctypes.c_int

        _lib.secagg_client_accept_peer_kem_envelope.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        _lib.secagg_client_accept_peer_kem_envelope.restype = ctypes.c_int

        _lib.secagg_client_build_shares.argtypes = [ctypes.c_void_p]
        _lib.secagg_client_build_shares.restype = ctypes.c_int

        _lib.secagg_client_prepare_next_round.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        _lib.secagg_client_prepare_next_round.restype = ctypes.c_int

        for fn_name in ("secagg_client_export_self_share", "secagg_client_export_recovery_share"):
            fn = getattr(_lib, fn_name)
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_uint32),
            ]
            fn.restype = ctypes.c_int

        for fn_name in ("secagg_client_export_encrypted_self_share", "secagg_client_export_encrypted_recovery_share"):
            fn = getattr(_lib, fn_name)
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_uint32),
            ]
            fn.restype = ctypes.c_int

        for fn_name in ("secagg_client_install_self_share", "secagg_client_install_recovery_share"):
            fn = getattr(_lib, fn_name)
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_uint32,
            ]
            fn.restype = ctypes.c_int

        for fn_name in ("secagg_client_install_encrypted_self_share", "secagg_client_install_encrypted_recovery_share"):
            fn = getattr(_lib, fn_name)
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_uint32,
            ]
            fn.restype = ctypes.c_int

        for fn_name in ("secagg_client_make_self_reveal_envelope", "secagg_client_make_recovery_reveal_envelope"):
            fn = getattr(_lib, fn_name)
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_uint32),
            ]
            fn.restype = ctypes.c_int

        _lib.secagg_client_derive_peer_share_key.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        _lib.secagg_client_derive_peer_share_key.restype = ctypes.c_int

        _lib.secagg_client_mask_update.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
        ]
        _lib.secagg_client_mask_update.restype = ctypes.c_int

        _lib.secagg_client_export_identity.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        _lib.secagg_client_export_identity.restype = ctypes.c_int

        _lib.secagg_client_new_with_identity.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        _lib.secagg_client_new_with_identity.restype = ctypes.c_void_p

        _lib.secagg_client_export_state.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        _lib.secagg_client_export_state.restype = ctypes.c_int

        _lib.secagg_client_import_state.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        _lib.secagg_client_import_state.restype = ctypes.c_void_p

        _lib.secagg_server_new.argtypes = [
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        _lib.secagg_server_new.restype = ctypes.c_void_p

        _lib.secagg_server_free.argtypes = [ctypes.c_void_p]
        _lib.secagg_server_free.restype = None

        _lib.secagg_server_get_public_key.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        _lib.secagg_server_get_public_key.restype = ctypes.c_int

        _lib.secagg_server_register_client_keys.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        _lib.secagg_server_register_client_keys.restype = ctypes.c_int

        _lib.secagg_server_accumulate_masked_update.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
        ]
        _lib.secagg_server_accumulate_masked_update.restype = ctypes.c_int

        _lib.secagg_server_finalize_round.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
        ]
        _lib.secagg_server_finalize_round.restype = ctypes.c_int

        _lib.secagg_server_install_self_share.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        _lib.secagg_server_install_self_share.restype = ctypes.c_int

        _lib.secagg_server_install_recovery_share.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        _lib.secagg_server_install_recovery_share.restype = ctypes.c_int

        for fn_name in ("secagg_server_accept_self_reveal_envelope", "secagg_server_accept_recovery_reveal_envelope"):
            fn = getattr(_lib, fn_name)
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_uint32,
            ]
            fn.restype = ctypes.c_int

        _lib.secagg_server_recover_aggregate.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
        ]
        _lib.secagg_server_recover_aggregate.restype = ctypes.c_int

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


def _require_lib() -> None:
    if _lib is None:
        raise RuntimeError(
            "SecAgg C library not found. Build it first:\n"
            "  cd SecAgg\n"
            "  cmake -B build\n"
            "  cmake --build build\n"
            f"Searched: {_LIB_PATH}"
        )


def _copy_out_buffer(ptr: ctypes.c_void_p, length: int) -> bytes:
    try:
        return ctypes.string_at(ptr, length)
    finally:
        _lib.secagg_buffer_free(ptr)


def _as_u8_array(data: bytes):
    return (ctypes.c_uint8 * len(data)).from_buffer_copy(data)


def _check_rc(rc: int, op: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{op} failed (rc={rc}): {_last_error()}")


def sign_keygen() -> tuple[bytes, bytes]:
    _require_lib()
    pk_ptr = ctypes.c_void_p()
    pk_len = ctypes.c_uint32()
    sk_ptr = ctypes.c_void_p()
    sk_len = ctypes.c_uint32()
    rc = _lib.secagg_sign_keygen(
        ctypes.byref(pk_ptr),
        ctypes.byref(pk_len),
        ctypes.byref(sk_ptr),
        ctypes.byref(sk_len),
    )
    _check_rc(rc, "secagg_sign_keygen")
    pk = _copy_out_buffer(pk_ptr, pk_len.value)
    sk = _copy_out_buffer(sk_ptr, sk_len.value)
    return pk, sk


def sign_message(message: bytes, sign_sk: bytes) -> bytes:
    _require_lib()
    sig_ptr = ctypes.c_void_p()
    sig_len = ctypes.c_uint32()
    rc = _lib.secagg_sign_message(
        _as_u8_array(message),
        len(message),
        _as_u8_array(sign_sk),
        len(sign_sk),
        ctypes.byref(sig_ptr),
        ctypes.byref(sig_len),
    )
    _check_rc(rc, "secagg_sign_message")
    return _copy_out_buffer(sig_ptr, sig_len.value)


def verify_message(message: bytes, signature: bytes, sign_pk: bytes) -> bool:
    _require_lib()
    rc = _lib.secagg_verify_message(
        _as_u8_array(message),
        len(message),
        _as_u8_array(signature),
        len(signature),
        _as_u8_array(sign_pk),
        len(sign_pk),
    )
    return rc == 0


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
        _require_lib()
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


class SecAggClientState:
    """Client-local SecAgg round state for real protocol integration."""

    def __init__(
        self,
        client_id: int,
        n_clients: int,
        update_len: int,
        round_id: bytes,
        session_id: bytes | None = None,
    ) -> None:
        _require_lib()
        if len(round_id) != 16:
            raise ValueError(f"round_id must be exactly 16 bytes, got {len(round_id)}")
        session_id = session_id if session_id is not None else DEFAULT_SESSION_ID
        if len(session_id) != SECAGG_SESSION_ID_LEN:
            raise ValueError(f"session_id must be exactly {SECAGG_SESSION_ID_LEN} bytes, got {len(session_id)}")
        self.client_id = client_id
        self.n_clients = n_clients
        self.update_len = update_len
        self.session_id = session_id
        self._handle = _lib.secagg_client_new(client_id, n_clients, update_len, session_id, round_id)
        if self._handle is None:
            raise RuntimeError(f"secagg_client_new failed: {_last_error()}")

    @classmethod
    def from_identity(
        cls,
        client_id: int,
        n_clients: int,
        update_len: int,
        round_id: bytes,
        identity_data: bytes,
        session_id: bytes | None = None,
    ) -> "SecAggClientState":
        _require_lib()
        if len(round_id) != 16:
            raise ValueError(f"round_id must be exactly 16 bytes, got {len(round_id)}")
        session_id = session_id if session_id is not None else DEFAULT_SESSION_ID
        if len(session_id) != SECAGG_SESSION_ID_LEN:
            raise ValueError(f"session_id must be exactly {SECAGG_SESSION_ID_LEN} bytes, got {len(session_id)}")
        obj = cls.__new__(cls)
        obj.client_id = client_id
        obj.n_clients = n_clients
        obj.update_len = update_len
        obj.session_id = session_id
        obj._handle = _lib.secagg_client_new_with_identity(
            client_id,
            n_clients,
            update_len,
            session_id,
            round_id,
            _as_u8_array(identity_data),
            len(identity_data),
        )
        if obj._handle is None:
            raise RuntimeError(f"secagg_client_new_with_identity failed: {_last_error()}")
        return obj

    @classmethod
    def import_state(cls, state_data: bytes) -> "SecAggClientState":
        _require_lib()
        obj = cls.__new__(cls)
        obj.client_id = -1
        obj.n_clients = 0
        obj.update_len = 0
        obj.session_id = None
        obj._handle = _lib.secagg_client_import_state(_as_u8_array(state_data), len(state_data))
        if obj._handle is None:
            raise RuntimeError(f"secagg_client_import_state failed: {_last_error()}")
        return obj

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        if h is not None and _lib is not None:
            _lib.secagg_client_free(h)
            self._handle = None

    def get_public_keys(self) -> tuple[bytes, bytes]:
        sign_pk = (ctypes.c_uint8 * SECAGG_SIGN_PK_LEN)()
        box_pk = (ctypes.c_uint8 * SECAGG_BOX_PK_LEN)()
        rc = _lib.secagg_client_get_public_keys(
            self._handle, sign_pk, SECAGG_SIGN_PK_LEN, box_pk, SECAGG_BOX_PK_LEN
        )
        _check_rc(rc, "secagg_client_get_public_keys")
        return bytes(sign_pk), bytes(box_pk)

    def register_peer_keys(self, peer_id: int, sign_pk: bytes, box_pk: bytes) -> None:
        rc = _lib.secagg_client_register_peer_keys(
            self._handle,
            peer_id,
            _as_u8_array(sign_pk),
            len(sign_pk),
            _as_u8_array(box_pk),
            len(box_pk),
        )
        _check_rc(rc, f"secagg_client_register_peer_keys(peer={peer_id})")

    def make_peer_kem_ciphertext(self, peer_id: int) -> bytes:
        ptr = ctypes.c_void_p()
        length = ctypes.c_uint32()
        rc = _lib.secagg_client_make_peer_kem_ciphertext(self._handle, peer_id, ctypes.byref(ptr), ctypes.byref(length))
        _check_rc(rc, f"secagg_client_make_peer_kem_ciphertext(peer={peer_id})")
        return _copy_out_buffer(ptr, length.value)

    def make_peer_kem_envelope(self, peer_id: int) -> bytes:
        ptr = ctypes.c_void_p()
        length = ctypes.c_uint32()
        rc = _lib.secagg_client_make_peer_kem_envelope(self._handle, peer_id, ctypes.byref(ptr), ctypes.byref(length))
        _check_rc(rc, f"secagg_client_make_peer_kem_envelope(peer={peer_id})")
        return _copy_out_buffer(ptr, length.value)

    def accept_peer_kem_ciphertext(self, peer_id: int, kem_ct: bytes) -> None:
        rc = _lib.secagg_client_accept_peer_kem_ciphertext(
            self._handle, peer_id, _as_u8_array(kem_ct), len(kem_ct)
        )
        _check_rc(rc, f"secagg_client_accept_peer_kem_ciphertext(peer={peer_id})")

    def accept_peer_kem_envelope(self, peer_id: int, envelope: bytes) -> None:
        rc = _lib.secagg_client_accept_peer_kem_envelope(
            self._handle, peer_id, _as_u8_array(envelope), len(envelope)
        )
        _check_rc(rc, f"secagg_client_accept_peer_kem_envelope(peer={peer_id})")

    def build_shares(self) -> None:
        _check_rc(_lib.secagg_client_build_shares(self._handle), "secagg_client_build_shares")

    def prepare_next_round(self, round_id: bytes) -> None:
        if len(round_id) != 16:
            raise ValueError(f"round_id must be exactly 16 bytes, got {len(round_id)}")
        _check_rc(
            _lib.secagg_client_prepare_next_round(self._handle, round_id),
            "secagg_client_prepare_next_round",
        )

    def export_self_share(self, recipient_id: int) -> bytes:
        ptr = ctypes.c_void_p()
        length = ctypes.c_uint32()
        rc = _lib.secagg_client_export_self_share(self._handle, recipient_id, ctypes.byref(ptr), ctypes.byref(length))
        _check_rc(rc, f"secagg_client_export_self_share(recipient={recipient_id})")
        return _copy_out_buffer(ptr, length.value)

    def export_encrypted_self_share(self, recipient_id: int) -> bytes:
        ptr = ctypes.c_void_p()
        length = ctypes.c_uint32()
        rc = _lib.secagg_client_export_encrypted_self_share(self._handle, recipient_id, ctypes.byref(ptr), ctypes.byref(length))
        _check_rc(rc, f"secagg_client_export_encrypted_self_share(recipient={recipient_id})")
        return _copy_out_buffer(ptr, length.value)

    def export_recovery_share(self, recipient_id: int) -> bytes:
        ptr = ctypes.c_void_p()
        length = ctypes.c_uint32()
        rc = _lib.secagg_client_export_recovery_share(self._handle, recipient_id, ctypes.byref(ptr), ctypes.byref(length))
        _check_rc(rc, f"secagg_client_export_recovery_share(recipient={recipient_id})")
        return _copy_out_buffer(ptr, length.value)

    def export_encrypted_recovery_share(self, recipient_id: int) -> bytes:
        ptr = ctypes.c_void_p()
        length = ctypes.c_uint32()
        rc = _lib.secagg_client_export_encrypted_recovery_share(self._handle, recipient_id, ctypes.byref(ptr), ctypes.byref(length))
        _check_rc(rc, f"secagg_client_export_encrypted_recovery_share(recipient={recipient_id})")
        return _copy_out_buffer(ptr, length.value)

    def install_self_share(self, owner_id: int, share_data: bytes) -> None:
        rc = _lib.secagg_client_install_self_share(
            self._handle, owner_id, _as_u8_array(share_data), len(share_data)
        )
        _check_rc(rc, f"secagg_client_install_self_share(owner={owner_id})")

    def install_encrypted_self_share(self, sender_id: int, envelope: bytes) -> None:
        rc = _lib.secagg_client_install_encrypted_self_share(
            self._handle, sender_id, _as_u8_array(envelope), len(envelope)
        )
        _check_rc(rc, f"secagg_client_install_encrypted_self_share(sender={sender_id})")

    def install_recovery_share(self, owner_id: int, share_data: bytes) -> None:
        rc = _lib.secagg_client_install_recovery_share(
            self._handle, owner_id, _as_u8_array(share_data), len(share_data)
        )
        _check_rc(rc, f"secagg_client_install_recovery_share(owner={owner_id})")

    def install_encrypted_recovery_share(self, sender_id: int, envelope: bytes) -> None:
        rc = _lib.secagg_client_install_encrypted_recovery_share(
            self._handle, sender_id, _as_u8_array(envelope), len(envelope)
        )
        _check_rc(rc, f"secagg_client_install_encrypted_recovery_share(sender={sender_id})")

    def make_self_reveal_envelope(self, target_id: int, server_box_pk: bytes) -> bytes:
        ptr = ctypes.c_void_p()
        length = ctypes.c_uint32()
        rc = _lib.secagg_client_make_self_reveal_envelope(
            self._handle,
            target_id,
            _as_u8_array(server_box_pk),
            len(server_box_pk),
            ctypes.byref(ptr),
            ctypes.byref(length),
        )
        _check_rc(rc, f"secagg_client_make_self_reveal_envelope(target={target_id})")
        return _copy_out_buffer(ptr, length.value)

    def make_recovery_reveal_envelope(self, target_id: int, server_box_pk: bytes) -> bytes:
        ptr = ctypes.c_void_p()
        length = ctypes.c_uint32()
        rc = _lib.secagg_client_make_recovery_reveal_envelope(
            self._handle,
            target_id,
            _as_u8_array(server_box_pk),
            len(server_box_pk),
            ctypes.byref(ptr),
            ctypes.byref(length),
        )
        _check_rc(rc, f"secagg_client_make_recovery_reveal_envelope(target={target_id})")
        return _copy_out_buffer(ptr, length.value)

    def derive_peer_share_key(self, sender_id: int, receiver_id: int) -> bytes:
        key = (ctypes.c_uint8 * 32)()
        rc = _lib.secagg_client_derive_peer_share_key(self._handle, sender_id, receiver_id, key, 32)
        _check_rc(rc, f"secagg_client_derive_peer_share_key(sender={sender_id}, receiver={receiver_id})")
        return bytes(key)

    def mask_update(self, update: np.ndarray, active_bits: int) -> np.ndarray:
        if update.dtype == np.float32 and update.flags["C_CONTIGUOUS"]:
            buf = update
        else:
            buf = np.ascontiguousarray(update, dtype=np.float32)
        rc = _lib.secagg_client_mask_update(
            self._handle,
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            active_bits,
        )
        _check_rc(rc, "secagg_client_mask_update")
        return buf

    def export_state(self) -> bytes:
        ptr = ctypes.c_void_p()
        length = ctypes.c_uint32()
        rc = _lib.secagg_client_export_state(self._handle, ctypes.byref(ptr), ctypes.byref(length))
        _check_rc(rc, "secagg_client_export_state")
        return _copy_out_buffer(ptr, length.value)

    def export_identity(self) -> bytes:
        ptr = ctypes.c_void_p()
        length = ctypes.c_uint32()
        rc = _lib.secagg_client_export_identity(self._handle, ctypes.byref(ptr), ctypes.byref(length))
        _check_rc(rc, "secagg_client_export_identity")
        return _copy_out_buffer(ptr, length.value)


class SecAggServerState:
    """Server-local SecAgg round state for real protocol integration."""

    def __init__(
        self,
        n_clients: int,
        update_len: int,
        round_id: bytes,
        session_id: bytes | None = None,
    ) -> None:
        _require_lib()
        if len(round_id) != 16:
            raise ValueError(f"round_id must be exactly 16 bytes, got {len(round_id)}")
        session_id = session_id if session_id is not None else DEFAULT_SESSION_ID
        if len(session_id) != SECAGG_SESSION_ID_LEN:
            raise ValueError(f"session_id must be exactly {SECAGG_SESSION_ID_LEN} bytes, got {len(session_id)}")
        self.session_id = session_id
        self._handle = _lib.secagg_server_new(n_clients, update_len, session_id, round_id)
        if self._handle is None:
            raise RuntimeError(f"secagg_server_new failed: {_last_error()}")

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        if h is not None and _lib is not None:
            _lib.secagg_server_free(h)
            self._handle = None

    def get_public_key(self) -> bytes:
        box_pk = (ctypes.c_uint8 * SECAGG_BOX_PK_LEN)()
        rc = _lib.secagg_server_get_public_key(self._handle, box_pk, SECAGG_BOX_PK_LEN)
        _check_rc(rc, "secagg_server_get_public_key")
        return bytes(box_pk)

    def register_client_keys(self, client_id: int, sign_pk: bytes, box_pk: bytes) -> None:
        rc = _lib.secagg_server_register_client_keys(
            self._handle,
            client_id,
            _as_u8_array(sign_pk),
            len(sign_pk),
            _as_u8_array(box_pk),
            len(box_pk),
        )
        _check_rc(rc, f"secagg_server_register_client_keys(client={client_id})")

    def accumulate_masked_update(self, update: np.ndarray) -> None:
        if update.dtype == np.float32 and update.flags["C_CONTIGUOUS"]:
            buf = update
        else:
            buf = np.ascontiguousarray(update, dtype=np.float32)
        rc = _lib.secagg_server_accumulate_masked_update(
            self._handle, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        _check_rc(rc, "secagg_server_accumulate_masked_update")

    def finalize_round(self, received_ids: list[int]) -> None:
        arr = (ctypes.c_int * len(received_ids))(*received_ids)
        rc = _lib.secagg_server_finalize_round(self._handle, arr, len(received_ids))
        _check_rc(rc, "secagg_server_finalize_round")

    def install_self_share(self, target_id: int, share_data: bytes) -> None:
        rc = _lib.secagg_server_install_self_share(
            self._handle, target_id, _as_u8_array(share_data), len(share_data)
        )
        _check_rc(rc, f"secagg_server_install_self_share(target={target_id})")

    def install_recovery_share(self, target_id: int, share_data: bytes) -> None:
        rc = _lib.secagg_server_install_recovery_share(
            self._handle, target_id, _as_u8_array(share_data), len(share_data)
        )
        _check_rc(rc, f"secagg_server_install_recovery_share(target={target_id})")

    def accept_self_reveal_envelope(self, envelope: bytes) -> None:
        rc = _lib.secagg_server_accept_self_reveal_envelope(
            self._handle, _as_u8_array(envelope), len(envelope)
        )
        _check_rc(rc, "secagg_server_accept_self_reveal_envelope")

    def accept_recovery_reveal_envelope(self, envelope: bytes) -> None:
        rc = _lib.secagg_server_accept_recovery_reveal_envelope(
            self._handle, _as_u8_array(envelope), len(envelope)
        )
        _check_rc(rc, "secagg_server_accept_recovery_reveal_envelope")

    def recover_aggregate(self, update_len: int) -> np.ndarray:
        result = np.zeros(update_len, dtype=np.float32)
        rc = _lib.secagg_server_recover_aggregate(
            self._handle, result.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        _check_rc(rc, "secagg_server_recover_aggregate")
        return result
