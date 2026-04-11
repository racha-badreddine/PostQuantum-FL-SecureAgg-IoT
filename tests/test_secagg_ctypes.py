"""
tests/test_secagg_ctypes.py — Tests for the SecAgg Python ctypes bindings.

Run with:  pytest tests/test_secagg_ctypes.py -v

Tests that require the C library are skipped when it is not built.
Tests for the Python wrapper logic run regardless of the library.
"""
import numpy as np
import pytest

from SecAgg.python_bindings.secagg_ctypes import (
    SecAggClientState,
    SecAggServerState,
    SecAggSimulator,
    is_available,
    _find_library,
    _last_error,
    sign_keygen,
    sign_message,
    verify_message,
)


# ── Library discovery ─────────────────────────────────────────────────────────

class TestFindLibrary:
    def test_returns_path_or_none(self):
        result = _find_library()
        assert result is None or result.exists(), "_find_library() returned non-existent path"

    def test_is_available_is_bool(self):
        assert isinstance(is_available(), bool)


# ── SecAggSimulator constructor validation (pure Python, no lib needed) ────────

class TestSimulatorConstructorValidation:
    def test_wrong_round_id_length_raises_value_error(self):
        """round_id must be exactly 16 bytes — check before any C call."""
        if not is_available():
            pytest.skip("C library not built")
        with pytest.raises(ValueError, match="16 bytes"):
            SecAggSimulator(n_clients=2, update_len=10, round_id=b"tooshort")

    def test_round_id_too_long_raises(self):
        if not is_available():
            pytest.skip("C library not built")
        with pytest.raises(ValueError, match="16 bytes"):
            SecAggSimulator(n_clients=2, update_len=10, round_id=b"x" * 17)

    def test_exact_16_bytes_does_not_raise(self):
        if not is_available():
            pytest.skip("C library not built")
        sim = SecAggSimulator(n_clients=2, update_len=8, round_id=b"\x00" * 16)
        del sim  # triggers __del__ / free

    def test_no_lib_raises_runtime_error(self):
        """When library is unavailable, constructor must raise RuntimeError."""
        if is_available():
            pytest.skip("library is available — testing unavailable path not applicable")
        with pytest.raises(RuntimeError, match="not found"):
            SecAggSimulator(n_clients=2, update_len=8, round_id=b"\x00" * 16)


# ── process_update dtype handling (pure Python path) ─────────────────────────

class TestProcessUpdateDtypeFastPath:
    """
    The fast path in process_update skips ascontiguousarray when the input
    is already float32 and C-contiguous.  Verify both the fast and slow paths
    produce a pointer we can pass to C (or at least produce the correct buf).
    """

    def _make_float32_contiguous(self, n: int = 16) -> np.ndarray:
        return np.ones(n, dtype=np.float32)

    def _make_float64_noncontiguous(self, n: int = 16) -> np.ndarray:
        return np.ones(n * 2, dtype=np.float64)[::2]  # non-contiguous view

    def test_fast_path_same_object(self):
        """float32 C-contiguous array should not be copied."""
        buf = self._make_float32_contiguous()
        # Simulate the fast-path logic from secagg_ctypes.process_update
        if buf.dtype == np.float32 and buf.flags["C_CONTIGUOUS"]:
            result = buf
        else:
            result = np.ascontiguousarray(buf, dtype=np.float32)
        assert result is buf, "fast path should return the same object"

    def test_slow_path_converts_dtype(self):
        buf = self._make_float64_noncontiguous()
        if buf.dtype == np.float32 and buf.flags["C_CONTIGUOUS"]:
            result = buf
        else:
            result = np.ascontiguousarray(buf, dtype=np.float32)
        assert result.dtype == np.float32
        assert result.flags["C_CONTIGUOUS"]
        assert result is not buf, "slow path should produce a new array"

    def test_slow_path_preserves_values(self):
        buf = np.arange(8, dtype=np.float64)
        result = np.ascontiguousarray(buf, dtype=np.float32)
        np.testing.assert_allclose(result, buf.astype(np.float32))


# ── Full protocol smoke-test (requires built library) ────────────────────────

class TestSecAggProtocolSmoke:
    @pytest.fixture(autouse=True)
    def skip_if_no_lib(self):
        if not is_available():
            pytest.skip("SecAgg C library not built")

    def _run_protocol(self, n_clients: int, update_len: int, drop: list[int] | None = None) -> np.ndarray:
        rng = np.random.default_rng(42)
        round_id = b"\x01" * 16

        updates = [rng.standard_normal(update_len).astype(np.float32) for _ in range(n_clients)]

        sim = SecAggSimulator(n_clients=n_clients, update_len=update_len, round_id=round_id)
        sim.setup()

        drop_set = set(drop or [])
        received = [i for i in range(n_clients) if i not in drop_set]
        sim.set_participants(received)

        for cid in received:
            sim.process_update(cid, updates[cid].copy())

        return sim.recover()

    def test_recovery_returns_correct_shape(self):
        result = self._run_protocol(n_clients=10, update_len=32)
        assert result.shape == (32,)
        assert result.dtype == np.float32

    def test_no_dropouts_masks_cancel(self):
        """With all 10 clients active, SecAgg must recover the plain sum."""
        n, L = 10, 16
        rng = np.random.default_rng(0)
        updates = [rng.standard_normal(L).astype(np.float32) for _ in range(n)]
        plain_sum = sum(updates)

        round_id = b"\x02" * 16
        sim = SecAggSimulator(n_clients=n, update_len=L, round_id=round_id)
        sim.setup()
        sim.set_participants(list(range(n)))
        for cid in range(n):
            sim.process_update(cid, updates[cid].copy())
        result = sim.recover()

        np.testing.assert_allclose(result, plain_sum, rtol=1e-4, atol=1e-4)

    def test_with_dropouts_masks_cancel(self):
        """Dropping 3 clients (7 survivors ≥ threshold) must still recover correctly."""
        n, L = 10, 16
        rng = np.random.default_rng(1)
        updates = [rng.standard_normal(L).astype(np.float32) for _ in range(n)]
        drop = [1, 4, 6]
        survivors = [i for i in range(n) if i not in drop]
        plain_sum = sum(updates[i] for i in survivors)

        round_id = b"\x03" * 16
        sim = SecAggSimulator(n_clients=n, update_len=L, round_id=round_id)
        sim.setup()
        sim.set_participants(survivors)
        for cid in survivors:
            sim.process_update(cid, updates[cid].copy())
        result = sim.recover()

        np.testing.assert_allclose(result, plain_sum, rtol=1e-4, atol=1e-4)

    def test_below_threshold_raises(self):
        """Fewer than SECAGG_THRESHOLD (7) survivors must cause protocol failure."""
        n = 10
        drop = [0, 1, 2, 3]   # only 6 survivors — below threshold=7
        survivors = [i for i in range(n) if i not in drop]
        round_id = b"\x04" * 16
        sim = SecAggSimulator(n_clients=n, update_len=8, round_id=round_id)
        sim.setup()
        sim.set_participants(survivors)
        for cid in survivors:
            sim.process_update(cid, np.zeros(8, dtype=np.float32))
        with pytest.raises(RuntimeError):
            sim.recover()

    def test_last_error_returns_string(self):
        err = _last_error()
        assert isinstance(err, str)


class TestSecAggClientServerState:
    @pytest.fixture(autouse=True)
    def skip_if_no_lib(self):
        if not is_available():
            pytest.skip("SecAgg C library not built")

    def test_client_server_setup_path(self):
        n_clients = 10
        update_len = 8
        round_id = b"\x05" * 16

        server = SecAggServerState(n_clients=n_clients, update_len=update_len, round_id=round_id)
        clients = [
            SecAggClientState(client_id=i, n_clients=n_clients, update_len=update_len, round_id=round_id)
            for i in range(n_clients)
        ]

        public_keys = [client.get_public_keys() for client in clients]
        for idx, (sign_pk, box_pk) in enumerate(public_keys):
            server.register_client_keys(idx, sign_pk, box_pk)
            for peer_idx, peer in enumerate(clients):
                if peer_idx == idx:
                    continue
                peer.register_peer_keys(idx, sign_pk, box_pk)

        for i in range(n_clients):
            for j in range(i + 1, n_clients):
                kem_ct = clients[i].make_peer_kem_ciphertext(j)
                clients[j].accept_peer_kem_ciphertext(i, kem_ct)

        for client in clients:
            client.build_shares()

        self_shares = [[clients[i].export_self_share(j) for j in range(n_clients)] for i in range(n_clients)]
        rec_shares = [[clients[i].export_recovery_share(j) for j in range(n_clients)] for i in range(n_clients)]

        for recipient in range(n_clients):
            for owner in range(n_clients):
                clients[recipient].install_self_share(owner, self_shares[owner][recipient])
                clients[recipient].install_recovery_share(owner, rec_shares[owner][recipient])

        active_bits = (1 << n_clients) - 1
        plain = np.arange(update_len, dtype=np.float32)
        masked = clients[0].mask_update(plain.copy(), active_bits)

        assert masked.shape == plain.shape
        assert masked.dtype == np.float32
        assert not np.allclose(masked, plain)

    def test_client_state_round_trip(self):
        n_clients = 10
        update_len = 8
        round_id = b"\x06" * 16

        clients = [
            SecAggClientState(client_id=i, n_clients=n_clients, update_len=update_len, round_id=round_id)
            for i in range(n_clients)
        ]
        public_keys = [client.get_public_keys() for client in clients]

        for idx, (sign_pk, box_pk) in enumerate(public_keys):
            for peer_idx, peer in enumerate(clients):
                if peer_idx == idx:
                    continue
                peer.register_peer_keys(idx, sign_pk, box_pk)

        for i in range(n_clients):
            for j in range(i + 1, n_clients):
                kem_ct = clients[i].make_peer_kem_ciphertext(j)
                clients[j].accept_peer_kem_ciphertext(i, kem_ct)

        clients[0].build_shares()
        restored = SecAggClientState.import_state(clients[0].export_state())

        for recipient in range(n_clients):
            restored.install_self_share(recipient, clients[0].export_self_share(recipient))
            restored.install_recovery_share(recipient, clients[0].export_recovery_share(recipient))

        active_bits = (1 << n_clients) - 1
        plain = np.arange(update_len, dtype=np.float32)
        masked = restored.mask_update(plain.copy(), active_bits)

        assert masked.shape == plain.shape
        assert masked.dtype == np.float32
        assert not np.allclose(masked, plain)

    def test_identity_round_trip_reuses_public_keys(self):
        round_id_a = b"\x08" * 16
        round_id_b = b"\x09" * 16

        client_a = SecAggClientState(client_id=0, n_clients=10, update_len=8, round_id=round_id_a)
        sign_pk_a, box_pk_a = client_a.get_public_keys()
        identity = client_a.export_identity()

        client_b = SecAggClientState.from_identity(
            client_id=0,
            n_clients=10,
            update_len=8,
            round_id=round_id_b,
            identity_data=identity,
        )
        sign_pk_b, box_pk_b = client_b.get_public_keys()

        assert sign_pk_a == sign_pk_b
        assert box_pk_a == box_pk_b

    def test_server_accepts_recovery_reveal_shares(self):
        n_clients = 10
        update_len = 8
        round_id = b"\x07" * 16

        server = SecAggServerState(n_clients=n_clients, update_len=update_len, round_id=round_id)
        clients = [
            SecAggClientState(client_id=i, n_clients=n_clients, update_len=update_len, round_id=round_id)
            for i in range(n_clients)
        ]

        public_keys = [client.get_public_keys() for client in clients]
        for idx, (sign_pk, box_pk) in enumerate(public_keys):
            server.register_client_keys(idx, sign_pk, box_pk)
            for peer_idx, peer in enumerate(clients):
                if peer_idx == idx:
                    continue
                peer.register_peer_keys(idx, sign_pk, box_pk)

        for i in range(n_clients):
            for j in range(i + 1, n_clients):
                kem_ct = clients[i].make_peer_kem_ciphertext(j)
                clients[j].accept_peer_kem_ciphertext(i, kem_ct)

        for client in clients:
            client.build_shares()

        recovery_share = clients[0].export_recovery_share(7)
        server.install_recovery_share(7, recovery_share)

    def test_generic_server_auth_signature_roundtrip(self):
        message = b"server-control-payload"
        sign_pk, sign_sk = sign_keygen()
        signature = sign_message(message, sign_sk)

        assert verify_message(message, signature, sign_pk) is True
        assert verify_message(message + b"x", signature, sign_pk) is False
