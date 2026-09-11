from __future__ import annotations

import types

import numpy as np
import pytest

from SecAgg.python_bindings.secagg_ctypes import SecAggClientState, is_available
from src.aggregation._serialization import decode_indexed_blobs, encode_indexed_blobs
from src.aggregation.secagg_aggregator import SecAggAggregator, _round_id
from src.flower_runtime import TorchFlowerClient


def _client(cid: int, local_state: dict | None = None) -> TorchFlowerClient:
    client = object.__new__(TorchFlowerClient)
    client.cid = cid
    client.config = {"num_clients": 10}
    client._local_state = local_state if local_state is not None else {}
    client._secagg_round_states = {}
    client._secagg_persistent_state = None
    return client


@pytest.mark.skipif(not is_available(), reason="PQSecAgg C library not built")
def test_collect_keys_uses_local_model_shape_without_transporting_parameters() -> None:
    client = _client(0)
    client.config = {"num_clients": 2, "log_client_phase_details": False}
    client.y_client = np.array([0, 1])
    local_params = [
        np.array([1.0, 2.0], dtype=np.float32),
        np.array([[3.0, 4.0]], dtype=np.float32),
    ]
    before = [arr.copy() for arr in local_params]

    client.get_parameters = types.MethodType(lambda self, _config: [arr.copy() for arr in local_params], client)
    client._verify_server_control = types.MethodType(
        lambda self, _config, phase, logical_round, round_id: None,
        client,
    )

    returned_params, num_examples, metrics = client._fit_secagg(
        [],
        {
            "secagg_phase": "collect_keys",
            "secagg_logical_round": 1,
            "server_round": 1,
            "secagg_round_id": _round_id(1),
            "secagg_session_id": b"s" * 32,
            "secagg_refresh_round": True,
            "secagg_commit_refresh_round": 0,
            "secagg_discard_refresh_round": 0,
        },
        heterogeneity_on=False,
    )

    assert returned_params == []
    assert num_examples == 2
    assert isinstance(metrics["secagg_sign_pk"], bytes)
    assert isinstance(metrics["secagg_box_pk"], bytes)
    assert client._load_committed_secagg_state() is not None
    assert all(np.array_equal(current, original) for current, original in zip(local_params, before))


@pytest.mark.skipif(not is_available(), reason="PQSecAgg C library not built")
def test_secagg_fails_closed_without_server_auth(monkeypatch) -> None:
    monkeypatch.delenv("SECAGG_SERVER_AUTH_PK_B64", raising=False)
    monkeypatch.delenv("SECAGG_SERVER_AUTH_SK_B64", raising=False)
    with pytest.raises(RuntimeError, match="requires SECAGG_SERVER_AUTH"):
        SecAggAggregator(n_clients=10, workflow_mode=True)


@pytest.mark.skipif(not is_available(), reason="PQSecAgg C library not built")
def test_server_control_redirected_to_wrong_client_is_rejected() -> None:
    agg = SecAggAggregator(n_clients=10, workflow_mode=True, collect_keys_once=True)
    cfg = agg.get_fit_config(client_id=0, server_round=1)

    wrong_client = _client(1)
    with pytest.raises(RuntimeError, match="server auth verification failed"):
        wrong_client._verify_server_control(
            cfg,
            phase=str(cfg["secagg_phase"]),
            logical_round=int(cfg["secagg_logical_round"]),
            round_id=bytes(cfg["secagg_round_id"]),
        )


@pytest.mark.skipif(not is_available(), reason="PQSecAgg C library not built")
def test_collect_keys_bootstrap_control_verifies_with_raw_flower_proxy_id() -> None:
    agg = SecAggAggregator(n_clients=10, workflow_mode=True, collect_keys_once=True)
    cfg = agg.get_fit_config(client_id=48874817611958755, server_round=1)

    assert "secagg_server_auth_sigs" in cfg
    assert "secagg_server_auth_sig" not in cfg

    client = _client(0)
    client._verify_server_control(
        cfg,
        phase=str(cfg["secagg_phase"]),
        logical_round=int(cfg["secagg_logical_round"]),
        round_id=bytes(cfg["secagg_round_id"]),
    )


@pytest.mark.skipif(not is_available(), reason="PQSecAgg C library not built")
def test_participant_key_substitution_is_rejected() -> None:
    round_id = _round_id(1)
    client0 = SecAggClientState(client_id=0, n_clients=10, update_len=4, round_id=round_id)
    client1 = SecAggClientState(client_id=1, n_clients=10, update_len=4, round_id=round_id)
    attacker = SecAggClientState(client_id=2, n_clients=10, update_len=4, round_id=round_id)

    sign0, box0 = client0.get_public_keys()
    sign1, box1 = client1.get_public_keys()
    sign_attacker, box_attacker = attacker.get_public_keys()

    agg = SecAggAggregator(n_clients=10, workflow_mode=True, collect_keys_once=True)
    agg.set_round_active_clients(1, [0, 1])
    agg._phase_public_keys = {0: (sign0, box0), 1: (sign1, box1)}
    cfg = agg.get_fit_config(client_id=0, server_round=2)

    entries = decode_indexed_blobs(cfg["secagg_peer_public_keys"])
    cfg["secagg_peer_public_keys"] = encode_indexed_blobs(
        [(idx, sign_attacker + box_attacker if idx == 1 else payload) for idx, payload in entries]
    )

    local_state: dict = {}
    runtime_client = _client(0, local_state)
    runtime_client._private_set_many(identity=client0.export_identity())
    runtime_client._store_committed_secagg_state(client0)

    with pytest.raises(RuntimeError, match="participant-directory commitment mismatch|server auth verification failed"):
        runtime_client._verify_server_control(
            cfg,
            phase=str(cfg["secagg_phase"]),
            logical_round=int(cfg["secagg_logical_round"]),
            round_id=bytes(cfg["secagg_round_id"]),
        )


@pytest.mark.skipif(not is_available(), reason="PQSecAgg C library not built")
def test_active_set_tampering_is_rejected_before_masking() -> None:
    agg = SecAggAggregator(n_clients=10, workflow_mode=True, collect_keys_once=True)
    agg.set_round_active_clients(1, [0, 1, 2])
    cfg = agg.get_fit_config(client_id=0, server_round=4)
    cfg["secagg_active_bits"] ^= 1 << 4

    runtime_client = _client(0)
    with pytest.raises(RuntimeError, match="active-set commitment mismatch"):
        runtime_client._verify_server_control(
            cfg,
            phase=str(cfg["secagg_phase"]),
            logical_round=int(cfg["secagg_logical_round"]),
            round_id=bytes(cfg["secagg_round_id"]),
        )


@pytest.mark.skipif(not is_available(), reason="PQSecAgg C library not built")
def test_old_server_control_replay_is_rejected() -> None:
    agg = SecAggAggregator(n_clients=10, workflow_mode=True, collect_keys_each_round=True)
    client = _client(0)

    cfg_round1 = agg.get_fit_config(client_id=0, server_round=1)
    cfg_round2 = agg.get_fit_config(client_id=0, server_round=6)

    client._verify_server_control(
        cfg_round1,
        phase=str(cfg_round1["secagg_phase"]),
        logical_round=int(cfg_round1["secagg_logical_round"]),
        round_id=bytes(cfg_round1["secagg_round_id"]),
    )
    client._verify_server_control(
        cfg_round2,
        phase=str(cfg_round2["secagg_phase"]),
        logical_round=int(cfg_round2["secagg_logical_round"]),
        round_id=bytes(cfg_round2["secagg_round_id"]),
    )
    with pytest.raises(RuntimeError, match="stale server control replay rejected"):
        client._verify_server_control(
            cfg_round1,
            phase=str(cfg_round1["secagg_phase"]),
            logical_round=int(cfg_round1["secagg_logical_round"]),
            round_id=bytes(cfg_round1["secagg_round_id"]),
        )


@pytest.mark.skipif(not is_available(), reason="PQSecAgg C library not built")
def test_cross_session_server_control_replay_is_rejected() -> None:
    agg_a = SecAggAggregator(n_clients=10, workflow_mode=True, collect_keys_once=True)
    agg_b = SecAggAggregator(n_clients=10, workflow_mode=True, collect_keys_once=True)
    client = _client(0)

    cfg_a = agg_a.get_fit_config(client_id=0, server_round=1)
    cfg_b = agg_b.get_fit_config(client_id=0, server_round=1)
    assert cfg_a["secagg_session_id"] != cfg_b["secagg_session_id"]

    client._verify_server_control(
        cfg_b,
        phase=str(cfg_b["secagg_phase"]),
        logical_round=int(cfg_b["secagg_logical_round"]),
        round_id=bytes(cfg_b["secagg_round_id"]),
    )
    with pytest.raises(RuntimeError, match="session changed"):
        client._verify_server_control(
            cfg_a,
            phase=str(cfg_a["secagg_phase"]),
            logical_round=int(cfg_a["secagg_logical_round"]),
            round_id=bytes(cfg_a["secagg_round_id"]),
        )


@pytest.mark.skipif(not is_available(), reason="PQSecAgg C library not built")
def test_active_set_local_inconsistency_is_rejected() -> None:
    agg = SecAggAggregator(n_clients=10, workflow_mode=True, collect_keys_once=True)
    client = _client(0)

    agg.set_round_active_clients(1, [0, 1, 2])
    cfg_a = agg.get_fit_config(client_id=0, server_round=4)
    agg.set_round_active_clients(1, [0, 1, 2, 3])
    cfg_b = agg.get_fit_config(client_id=0, server_round=4)

    client._verify_server_control(
        cfg_a,
        phase=str(cfg_a["secagg_phase"]),
        logical_round=int(cfg_a["secagg_logical_round"]),
        round_id=bytes(cfg_a["secagg_round_id"]),
    )
    with pytest.raises(RuntimeError, match="active-set commitment changed"):
        client._verify_server_control(
            cfg_b,
            phase=str(cfg_b["secagg_phase"]),
            logical_round=int(cfg_b["secagg_logical_round"]),
            round_id=bytes(cfg_b["secagg_round_id"]),
        )


@pytest.mark.skipif(not is_available(), reason="PQSecAgg C library not built")
def test_active_set_commitment_does_not_carry_across_logical_rounds_before_masking() -> None:
    agg = SecAggAggregator(n_clients=10, workflow_mode=True, collect_keys_once=True)
    client = _client(0)

    agg.set_round_active_clients(1, list(range(10)))
    cfg_round1_mask = agg.get_fit_config(client_id=0, server_round=4)
    client._verify_server_control(
        cfg_round1_mask,
        phase=str(cfg_round1_mask["secagg_phase"]),
        logical_round=int(cfg_round1_mask["secagg_logical_round"]),
        round_id=bytes(cfg_round1_mask["secagg_round_id"]),
    )

    agg.set_round_active_clients(2, list(range(10)))
    cfg_round2_shares = agg.get_fit_config(client_id=0, server_round=6)
    client._verify_server_control(
        cfg_round2_shares,
        phase=str(cfg_round2_shares["secagg_phase"]),
        logical_round=int(cfg_round2_shares["secagg_logical_round"]),
        round_id=bytes(cfg_round2_shares["secagg_round_id"]),
    )

    cfg_round2_mask = agg.get_fit_config(client_id=0, server_round=7)
    client._verify_server_control(
        cfg_round2_mask,
        phase=str(cfg_round2_mask["secagg_phase"]),
        logical_round=int(cfg_round2_mask["secagg_logical_round"]),
        round_id=bytes(cfg_round2_mask["secagg_round_id"]),
    )


@pytest.mark.skipif(not is_available(), reason="PQSecAgg C library not built")
def test_post_setup_dropout_keeps_participant_directory_stable() -> None:
    round_id = _round_id(1)
    states = [
        SecAggClientState(client_id=i, n_clients=10, update_len=4, round_id=round_id)
        for i in range(10)
    ]
    agg = SecAggAggregator(n_clients=10, workflow_mode=True, collect_keys_once=True)
    agg._phase_public_keys = {i: state.get_public_keys() for i, state in enumerate(states)}

    agg.set_round_active_clients(1, list(range(10)))
    cfg_setup = agg.get_fit_config(client_id=0, server_round=2)
    agg.set_round_active_clients(1, [0, 1, 2, 3, 4, 5, 7, 9])
    cfg_mask = agg.get_fit_config(client_id=0, server_round=4)

    assert cfg_setup["secagg_participant_set_hash"] == cfg_mask["secagg_participant_set_hash"]
    assert cfg_setup["secagg_active_set_hash"] != cfg_mask["secagg_active_set_hash"]
