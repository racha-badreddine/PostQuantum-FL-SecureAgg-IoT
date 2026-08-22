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

    def test_authenticated_kem_and_encrypted_peer_share_envelope(self):
        n_clients = 10
        update_len = 8
        round_id = b"\x15" * 16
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

        kem_env = clients[0].make_peer_kem_envelope(1)
        tampered_kem = bytearray(kem_env)
        tampered_kem[-1] ^= 0x01
        with pytest.raises(RuntimeError):
            clients[1].accept_peer_kem_envelope(0, bytes(tampered_kem))
        clients[1].accept_peer_kem_envelope(0, kem_env)

        key_sender = clients[0].derive_peer_share_key(0, 1)
        key_receiver = clients[1].derive_peer_share_key(0, 1)
        key_reverse = clients[0].derive_peer_share_key(1, 0)
        assert key_sender == key_receiver
        assert key_sender != key_reverse

        clients[0].build_shares()
        plaintext_share = clients[0].export_self_share(1)
        envelope = clients[0].export_encrypted_self_share(1)
        assert plaintext_share not in envelope

        tampered_share = bytearray(envelope)
        tampered_share[-1] ^= 0x01
        with pytest.raises(RuntimeError):
            clients[1].install_encrypted_self_share(0, bytes(tampered_share))
        clients[1].install_encrypted_self_share(0, envelope)
        clients[1].install_encrypted_self_share(0, envelope)

    def test_duplicate_encrypted_peer_share_replaces_same_owner_slot(self):
        n_clients = 10
        update_len = 8
        round_id = b"\x17" * 16
        clients = [
            SecAggClientState(client_id=i, n_clients=n_clients, update_len=update_len, round_id=round_id)
            for i in range(n_clients)
        ]
        public_keys = [client.get_public_keys() for client in clients]
        for idx, (sign_pk, box_pk) in enumerate(public_keys):
            for peer_idx, peer in enumerate(clients):
                if peer_idx != idx:
                    peer.register_peer_keys(idx, sign_pk, box_pk)

        kem_env = clients[0].make_peer_kem_envelope(1)
        clients[1].accept_peer_kem_envelope(0, kem_env)
        clients[0].build_shares()
        envelope = clients[0].export_encrypted_self_share(1)

        clients[1].install_encrypted_self_share(0, envelope)
        clients[1].install_encrypted_self_share(0, envelope)

    def test_cross_session_peer_kem_and_share_replay_are_rejected(self):
        n_clients = 10
        update_len = 8
        round_id = b"\x19" * 16
        session_a = b"a" * 32
        session_b = b"b" * 32

        a0 = SecAggClientState(client_id=0, n_clients=n_clients, update_len=update_len, round_id=round_id, session_id=session_a)
        a1 = SecAggClientState(client_id=1, n_clients=n_clients, update_len=update_len, round_id=round_id, session_id=session_a)
        sign0, box0 = a0.get_public_keys()
        sign1, box1 = a1.get_public_keys()
        identity0 = a0.export_identity()
        identity1 = a1.export_identity()
        for left, right_id, right_sign, right_box in ((a0, 1, sign1, box1), (a1, 0, sign0, box0)):
            left.register_peer_keys(right_id, right_sign, right_box)

        kem_a = a0.make_peer_kem_envelope(1)
        a1.accept_peer_kem_envelope(0, kem_a)
        a0.build_shares()
        share_a = a0.export_encrypted_self_share(1)

        b0 = SecAggClientState.from_identity(
            client_id=0,
            n_clients=n_clients,
            update_len=update_len,
            round_id=round_id,
            session_id=session_b,
            identity_data=identity0,
        )
        b1 = SecAggClientState.from_identity(
            client_id=1,
            n_clients=n_clients,
            update_len=update_len,
            round_id=round_id,
            session_id=session_b,
            identity_data=identity1,
        )
        b0.register_peer_keys(1, sign1, box1)
        b1.register_peer_keys(0, sign0, box0)

        with pytest.raises(RuntimeError):
            b1.accept_peer_kem_envelope(0, kem_a)

        kem_b = b0.make_peer_kem_envelope(1)
        b1.accept_peer_kem_envelope(0, kem_b)
        with pytest.raises(RuntimeError):
            b1.install_encrypted_self_share(0, share_a)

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

    def test_server_accepts_encrypted_reveal_and_rejects_tampering(self):
        n_clients = 10
        update_len = 8
        round_id = b"\x16" * 16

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

        for client in clients:
            client.build_shares()
        server.finalize_round(list(range(7)))
        server_box_pk = server.get_public_key()

        envelope = clients[0].make_self_reveal_envelope(0, server_box_pk)
        tampered = bytearray(envelope)
        tampered[-1] ^= 0x01
        with pytest.raises(RuntimeError):
            server.accept_self_reveal_envelope(bytes(tampered))
        server.accept_self_reveal_envelope(envelope)

    def test_duplicate_encrypted_reveal_envelope_is_rejected(self):
        n_clients = 10
        update_len = 8
        round_id = b"\x18" * 16

        server = SecAggServerState(n_clients=n_clients, update_len=update_len, round_id=round_id)
        clients = [
            SecAggClientState(client_id=i, n_clients=n_clients, update_len=update_len, round_id=round_id)
            for i in range(n_clients)
        ]
        public_keys = [client.get_public_keys() for client in clients]
        for idx, (sign_pk, box_pk) in enumerate(public_keys):
            server.register_client_keys(idx, sign_pk, box_pk)
            for peer_idx, peer in enumerate(clients):
                if peer_idx != idx:
                    peer.register_peer_keys(idx, sign_pk, box_pk)

        for client in clients:
            client.build_shares()
        server.finalize_round(list(range(7)))
        server_box_pk = server.get_public_key()

        self_envelope = clients[0].make_self_reveal_envelope(0, server_box_pk)
        server.accept_self_reveal_envelope(self_envelope)
        with pytest.raises(RuntimeError):
            server.accept_self_reveal_envelope(self_envelope)

        recovery_envelope = clients[0].make_recovery_reveal_envelope(7, server_box_pk)
        server.accept_recovery_reveal_envelope(recovery_envelope)
        with pytest.raises(RuntimeError):
            server.accept_recovery_reveal_envelope(recovery_envelope)

    def test_cross_session_reveal_envelope_replay_is_rejected(self):
        n_clients = 10
        update_len = 8
        round_id = b"\x1a" * 16
        session_a = b"a" * 32
        session_b = b"b" * 32

        server_a = SecAggServerState(n_clients=n_clients, update_len=update_len, round_id=round_id, session_id=session_a)
        server_b = SecAggServerState(n_clients=n_clients, update_len=update_len, round_id=round_id, session_id=session_b)
        clients = [
            SecAggClientState(client_id=i, n_clients=n_clients, update_len=update_len, round_id=round_id, session_id=session_a)
            for i in range(n_clients)
        ]
        public_keys = [client.get_public_keys() for client in clients]
        for idx, (sign_pk, box_pk) in enumerate(public_keys):
            server_a.register_client_keys(idx, sign_pk, box_pk)
            server_b.register_client_keys(idx, sign_pk, box_pk)
            for peer_idx, peer in enumerate(clients):
                if peer_idx != idx:
                    peer.register_peer_keys(idx, sign_pk, box_pk)

        for client in clients:
            client.build_shares()
        server_a.finalize_round(list(range(7)))
        server_b.finalize_round(list(range(7)))

        envelope = clients[0].make_self_reveal_envelope(0, server_a.get_public_key())
        with pytest.raises(RuntimeError):
            server_b.accept_self_reveal_envelope(envelope)

    def test_generic_server_auth_signature_roundtrip(self):
        message = b"server-control-payload"
        sign_pk, sign_sk = sign_keygen()
        signature = sign_message(message, sign_sk)

        assert verify_message(message, signature, sign_pk) is True
        assert verify_message(message + b"x", signature, sign_pk) is False
