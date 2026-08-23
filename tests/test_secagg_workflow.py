from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from SecAgg.python_bindings.secagg_ctypes import SecAggClientState, is_available
from src.aggregation._serialization import decode_indexed_blobs, decode_int_list, encode_indexed_blobs, encode_int_list
from src.aggregation.base import AggregationContext
from src.aggregation.secagg_aggregator import SecAggAggregator, _flatten, _round_id, _unflatten
from src.server_app import _resolve_proxy_id

if "flwr" not in sys.modules:
    flwr_stub = types.ModuleType("flwr")
    flwr_stub.client = types.SimpleNamespace(NumPyClient=object)
    sys.modules["flwr"] = flwr_stub

from src.flower_runtime import TorchFlowerClient
from src.shared import normalize_config


def _context(client_ids: list[int], server_round: int) -> AggregationContext:
    return AggregationContext(
        server_round=server_round,
        client_weights=[1] * len(client_ids),
        client_ids=list(client_ids),
    )


def _private_client(local_state: dict | None = None) -> TorchFlowerClient:
    client = object.__new__(TorchFlowerClient)
    client.cid = 0
    client.config = {"num_clients": 10}
    client._local_state = local_state if local_state is not None else {}
    client._secagg_round_states = {}
    client._secagg_persistent_state = None
    return client


def test_normalize_config_rejects_secagg_over_native_client_limit() -> None:
    cfg = {
        "aggregation": "pqsecagg",
        "num_rounds": 1,
        "num_clients": 11,
        "local_epochs": 1,
        "sample_size_mode": "fixed",
        "test_size": 0.2,
        "secagg_refresh_interval": 10,
    }

    with pytest.raises(ValueError, match="at most 10 clients"):
        normalize_config(cfg, config_path="dummy.json")


def test_normalize_config_accepts_secagg_alias_and_canonicalizes_to_pqsecagg() -> None:
    cfg = {
        "aggregation": "secagg",
        "num_rounds": 1,
        "num_clients": 10,
        "local_epochs": 1,
        "sample_size_mode": "fixed",
        "test_size": 0.2,
        "secagg_refresh_interval": 10,
    }

    normalized = normalize_config(cfg, config_path="dummy.json")
    assert normalized["aggregation"] == "pqsecagg"


def test_resolve_proxy_id_prefers_partition_id_over_node_id() -> None:
    proxy = types.SimpleNamespace(partition_id=4, node_id=123456789)
    assert _resolve_proxy_id(proxy) == 4


def test_resolve_proxy_id_matches_client_node_id_modulo_mapping() -> None:
    proxy = types.SimpleNamespace(node_id=123456789)
    assert _resolve_proxy_id(proxy, num_clients=7) == 1


def test_resolve_proxy_id_treats_large_proxy_cid_as_flower_node_id() -> None:
    proxy = types.SimpleNamespace(cid="48874817611958755", node_id=0)
    assert _resolve_proxy_id(proxy, num_clients=7) == 4


@pytest.mark.skipif(not is_available(), reason="PQSecAgg C library not built")
def test_workflow_mode_secagg_dropout_round_recovers_expected_sum() -> None:
    n_clients = 8
    logical_round = 1
    update_len = 6
    survivors = list(range(7))
    all_client_counts = [10, 20, 30, 40, 50, 60, 70, 80]
    total_count = sum(all_client_counts)

    agg = SecAggAggregator(
        n_clients=n_clients,
        client_example_counts=all_client_counts,
        workflow_mode=True,
        refresh_interval=10,
        collect_keys_once=True,
        num_logical_rounds=1,
    )
    agg.set_round_active_clients(logical_round, survivors)

    client_states: dict[int, SecAggClientState] = {}
    plain_updates: dict[int, list[np.ndarray]] = {
        cid: [np.arange(update_len, dtype=np.float32) + (cid + 1)]
        for cid in survivors
    }
    expected_sum = sum(
        plain_updates[cid][0] * (all_client_counts[cid] / total_count)
        for cid in survivors
    )

    for server_round in range(1, 6):
        phase = agg.phase_name(server_round)
        metrics_by_client: dict[int, dict] = {}
        phase_updates: list[list[np.ndarray]]

        phase_updates = []

        for cid in survivors:
            cfg = agg.get_fit_config(client_id=cid, server_round=server_round)
            if bool(cfg.get("secagg_skip", False)):
                continue

            if phase == "collect_keys":
                state = SecAggClientState(
                    client_id=cid,
                    n_clients=n_clients,
                    update_len=update_len,
                    round_id=bytes(cfg["secagg_round_id"]),
                    session_id=bytes(cfg["secagg_session_id"]),
                )
                client_states[cid] = state
                sign_pk, box_pk = state.get_public_keys()
                metrics = {
                    "client_id": float(cid),
                    "secagg_sign_pk": sign_pk,
                    "secagg_box_pk": box_pk,
                }
            elif phase == "collect_kems":
                state = client_states[cid]
                if bool(cfg.get("secagg_refresh_round", False)):
                    state.prepare_next_round(bytes(cfg["secagg_round_id"]))
                for peer_id, payload in decode_indexed_blobs(cfg["secagg_peer_public_keys"]):
                    sign_pk, box_pk = payload[:1952], payload[1952:]
                    state.register_peer_keys(peer_id, sign_pk, box_pk)
                peer_kems: list[tuple[int, bytes]] = []
                peer_ids: list[int] = []
                for peer_id, _payload in decode_indexed_blobs(cfg["secagg_peer_public_keys"]):
                    peer_ids.append(int(peer_id))
                    if peer_id > cid:
                        peer_kems.append((peer_id, state.make_peer_kem_envelope(peer_id)))
                metrics = {
                    "client_id": float(cid),
                    "secagg_peer_kems": encode_indexed_blobs(peer_kems),
                    "secagg_peer_ids": encode_int_list(sorted(peer_ids)),
                }
                client_states[cid] = state
            elif phase == "collect_shares":
                state = client_states[cid]
                state.prepare_next_round(bytes(cfg["secagg_round_id"]))
                for peer_id, kem_ct in decode_indexed_blobs(cfg["secagg_inbound_peer_kems"]):
                    state.accept_peer_kem_envelope(peer_id, kem_ct)
                state.build_shares()
                share_targets = sorted(pid for pid in decode_int_list(cfg["secagg_peer_ids"]) if int(pid) != int(cid))
                metrics = {
                    "client_id": float(cid),
                    "secagg_self_shares": encode_indexed_blobs(
                        [(target_id, state.export_encrypted_self_share(target_id)) for target_id in share_targets]
                    ),
                    "secagg_recovery_shares": encode_indexed_blobs(
                        [(target_id, state.export_encrypted_recovery_share(target_id)) for target_id in share_targets]
                    ),
                }
                client_states[cid] = state
            elif phase == "masked_fit":
                state = client_states[cid]
                for owner_id, share_data in decode_indexed_blobs(cfg["secagg_inbound_self_shares"]):
                    state.install_encrypted_self_share(owner_id, share_data)
                for owner_id, share_data in decode_indexed_blobs(cfg["secagg_inbound_recovery_shares"]):
                    state.install_encrypted_recovery_share(owner_id, share_data)

                scaled = [plain_updates[cid][0] * float(cfg["secagg_weight_scale"])]
                flat, shapes = _flatten(scaled)
                masked_flat = state.mask_update(flat.copy(), int(cfg["secagg_active_bits"]))
                masked_params = _unflatten(masked_flat, shapes)
                phase_updates.append(masked_params)
                metrics = {
                    "client_id": float(cid),
                }
                client_states[cid] = state
            else:
                state = client_states[cid]
                peer_ids = {int(pid) for pid in decode_int_list(cfg["secagg_peer_ids"])}
                server_box_pk = bytes(cfg["secagg_server_box_pk"])
                self_reveals = [
                    (target_id, state.make_self_reveal_envelope(target_id, server_box_pk))
                    for target_id in decode_int_list(cfg["secagg_self_reveal_targets"])
                    if int(target_id) == cid or int(target_id) in peer_ids
                ]
                recovery_reveals = [
                    (target_id, state.make_recovery_reveal_envelope(target_id, server_box_pk))
                    for target_id in decode_int_list(cfg["secagg_recovery_reveal_targets"])
                    if int(target_id) == cid or int(target_id) in peer_ids
                ]
                metrics = {
                    "client_id": float(cid),
                    "secagg_self_reveals": encode_indexed_blobs(self_reveals),
                    "secagg_recovery_reveals": encode_indexed_blobs(recovery_reveals),
                }

            metrics_by_client[cid] = metrics

        for cid in survivors:
            agg.process_fit_result(cid, metrics_by_client[cid])

        result = agg.aggregate(phase_updates, _context(survivors, server_round))

        if phase == "collect_reveals":
            assert result is not None
            np.testing.assert_allclose(result[0], expected_sum, rtol=1e-4, atol=1e-4)
            stats = agg.phase_stats(phase, len(survivors))
            assert stats["secagg_survivor_count"] == len(survivors)
            assert stats["secagg_dropout_count"] == n_clients - len(survivors)
            assert stats["secagg_protocol_aborted"] is False


@pytest.mark.skipif(not is_available(), reason="PQSecAgg C library not built")
def test_workflow_mode_secagg_reuses_kem_state_between_refresh_rounds() -> None:
    n_clients = 8
    update_len = 4
    survivors = list(range(7))
    all_client_counts = [10, 20, 30, 40, 50, 60, 70, 80]
    total_count = sum(all_client_counts)

    agg = SecAggAggregator(
        n_clients=n_clients,
        client_example_counts=all_client_counts,
        workflow_mode=True,
        refresh_interval=10,
        collect_keys_once=True,
        num_logical_rounds=2,
    )
    for logical_round in (1, 2):
        agg.set_round_active_clients(logical_round, survivors)

    client_states: dict[int, SecAggClientState] = {}
    plain_updates_by_round: dict[int, dict[int, list[np.ndarray]]] = {
        1: {cid: [np.arange(update_len, dtype=np.float32) + (cid + 1)] for cid in survivors},
        2: {cid: [np.arange(update_len, dtype=np.float32) + (cid + 3)] for cid in survivors},
    }
    expected_sum_by_round = {
        logical_round: sum(
            plain_updates_by_round[logical_round][cid][0] * (all_client_counts[cid] / total_count)
            for cid in survivors
        )
        for logical_round in (1, 2)
    }

    observed_kem_rounds: list[int] = []
    total_server_rounds = agg.total_server_rounds(2)
    for server_round in range(1, total_server_rounds + 1):
        logical_round = agg.logical_round(server_round)
        phase = agg.phase_name(server_round)
        metrics_by_client: dict[int, dict] = {}
        phase_updates: list[list[np.ndarray]] = []

        if phase == "collect_kems":
            observed_kem_rounds.append(logical_round)

        for cid in survivors:
            cfg = agg.get_fit_config(client_id=cid, server_round=server_round)
            if bool(cfg.get("secagg_skip", False)):
                continue

            if phase == "collect_keys":
                state = SecAggClientState(
                    client_id=cid,
                    n_clients=n_clients,
                    update_len=update_len,
                    round_id=bytes(cfg["secagg_round_id"]),
                    session_id=bytes(cfg["secagg_session_id"]),
                )
                client_states[cid] = state
                sign_pk, box_pk = state.get_public_keys()
                metrics = {
                    "client_id": float(cid),
                    "secagg_sign_pk": sign_pk,
                    "secagg_box_pk": box_pk,
                }
            elif phase == "collect_kems":
                state = client_states[cid]
                if bool(cfg.get("secagg_refresh_round", False)):
                    state.prepare_next_round(bytes(cfg["secagg_round_id"]))
                for peer_id, payload in decode_indexed_blobs(cfg["secagg_peer_public_keys"]):
                    sign_pk, box_pk = payload[:1952], payload[1952:]
                    state.register_peer_keys(peer_id, sign_pk, box_pk)
                peer_kems: list[tuple[int, bytes]] = []
                peer_ids: list[int] = []
                for peer_id, _payload in decode_indexed_blobs(cfg["secagg_peer_public_keys"]):
                    peer_ids.append(int(peer_id))
                    if peer_id > cid:
                        peer_kems.append((peer_id, state.make_peer_kem_envelope(peer_id)))
                metrics = {
                    "client_id": float(cid),
                    "secagg_peer_kems": encode_indexed_blobs(peer_kems),
                    "secagg_peer_ids": encode_int_list(sorted(peer_ids)),
                }
                client_states[cid] = state
            elif phase == "collect_shares":
                state = client_states[cid]
                state.prepare_next_round(bytes(cfg["secagg_round_id"]))
                for peer_id, kem_ct in decode_indexed_blobs(cfg.get("secagg_inbound_peer_kems", b"")):
                    state.accept_peer_kem_envelope(peer_id, kem_ct)
                state.build_shares()
                share_targets = sorted(pid for pid in decode_int_list(cfg["secagg_peer_ids"]) if int(pid) != int(cid))
                metrics = {
                    "client_id": float(cid),
                    "secagg_self_shares": encode_indexed_blobs(
                        [(target_id, state.export_encrypted_self_share(target_id)) for target_id in share_targets]
                    ),
                    "secagg_recovery_shares": encode_indexed_blobs(
                        [(target_id, state.export_encrypted_recovery_share(target_id)) for target_id in share_targets]
                    ),
                }
                client_states[cid] = state
            elif phase == "masked_fit":
                state = client_states[cid]
                for owner_id, share_data in decode_indexed_blobs(cfg["secagg_inbound_self_shares"]):
                    state.install_encrypted_self_share(owner_id, share_data)
                for owner_id, share_data in decode_indexed_blobs(cfg["secagg_inbound_recovery_shares"]):
                    state.install_encrypted_recovery_share(owner_id, share_data)

                scaled = [
                    plain_updates_by_round[logical_round][cid][0] * float(cfg["secagg_weight_scale"])
                ]
                flat, shapes = _flatten(scaled)
                masked_flat = state.mask_update(flat.copy(), int(cfg["secagg_active_bits"]))
                masked_params = _unflatten(masked_flat, shapes)
                phase_updates.append(masked_params)
                metrics = {
                    "client_id": float(cid),
                }
                client_states[cid] = state
            else:
                state = client_states[cid]
                peer_ids = {int(pid) for pid in decode_int_list(cfg["secagg_peer_ids"])}
                server_box_pk = bytes(cfg["secagg_server_box_pk"])
                self_reveals = [
                    (target_id, state.make_self_reveal_envelope(target_id, server_box_pk))
                    for target_id in decode_int_list(cfg["secagg_self_reveal_targets"])
                    if int(target_id) == cid or int(target_id) in peer_ids
                ]
                recovery_reveals = [
                    (target_id, state.make_recovery_reveal_envelope(target_id, server_box_pk))
                    for target_id in decode_int_list(cfg["secagg_recovery_reveal_targets"])
                    if int(target_id) == cid or int(target_id) in peer_ids
                ]
                metrics = {
                    "client_id": float(cid),
                    "secagg_self_reveals": encode_indexed_blobs(self_reveals),
                    "secagg_recovery_reveals": encode_indexed_blobs(recovery_reveals),
                }
                client_states[cid] = state

            metrics_by_client[cid] = metrics

        for cid in survivors:
            agg.process_fit_result(cid, metrics_by_client[cid])

        result = agg.aggregate(phase_updates, _context(survivors, server_round))
        if phase == "collect_reveals":
            assert result is not None
            np.testing.assert_allclose(
                result[0],
                expected_sum_by_round[logical_round],
                rtol=1e-4,
                atol=1e-4,
            )

    assert observed_kem_rounds == [1]


@pytest.mark.skipif(not is_available(), reason="PQSecAgg C library not built")
def test_failed_kem_refresh_rolls_back_and_next_round_aggregates_correctly() -> None:
    n_clients = 8
    update_len = 5
    survivors = list(range(7))
    all_client_counts = [10, 20, 30, 40, 50, 60, 70, 80]
    total_count = sum(all_client_counts)

    agg = SecAggAggregator(
        n_clients=n_clients,
        client_example_counts=all_client_counts,
        workflow_mode=True,
        refresh_interval=2,
        collect_keys_once=True,
        num_logical_rounds=4,
    )
    for logical_round in range(1, 5):
        agg.set_round_active_clients(logical_round, survivors)

    local_states: dict[int, dict] = {cid: {} for cid in survivors}
    plain_updates_by_round: dict[int, dict[int, list[np.ndarray]]] = {
        logical_round: {
            cid: [np.arange(update_len, dtype=np.float32) + (logical_round * 10 + cid)]
            for cid in survivors
        }
        for logical_round in range(1, 5)
    }
    expected_sum_by_round = {
        logical_round: sum(
            plain_updates_by_round[logical_round][cid][0] * (all_client_counts[cid] / total_count)
            for cid in survivors
        )
        for logical_round in range(1, 5)
    }

    committed_before_failed_refresh: dict[int, bytes] = {}
    saw_failed_refresh_round = False
    saw_post_rollback_success = False
    checked_discard_sync: set[int] = set()

    for server_round in range(1, agg.total_server_rounds(4) + 1):
        logical_round = agg.logical_round(server_round)
        phase = agg.phase_name(server_round)
        metrics_by_client: dict[int, dict] = {}
        phase_updates: list[list[np.ndarray]] = []

        for cid in survivors:
            private = _private_client(local_states[cid])
            cfg = agg.get_fit_config(client_id=cid, server_round=server_round)
            private._sync_secagg_refresh_decisions(cfg)
            if logical_round == 4 and phase == "collect_shares" and cid not in checked_discard_sync:
                record = private._private_record()
                assert "pending_state" not in record
                assert record.get("committed_state") == committed_before_failed_refresh[cid]
                checked_discard_sync.add(cid)
            if bool(cfg.get("secagg_skip", False)):
                continue

            is_refresh = bool(cfg.get("secagg_refresh_round", False))

            if phase == "collect_keys":
                state = SecAggClientState(
                    client_id=cid,
                    n_clients=n_clients,
                    update_len=update_len,
                    round_id=bytes(cfg["secagg_round_id"]),
                    session_id=bytes(cfg["secagg_session_id"]),
                )
                private._private_set_many(identity=state.export_identity())
                private._store_committed_secagg_state(state)
                sign_pk, box_pk = state.get_public_keys()
                metrics = {
                    "client_id": float(cid),
                    "secagg_sign_pk": sign_pk,
                    "secagg_box_pk": box_pk,
                }
            elif phase == "collect_kems":
                state = private._load_committed_secagg_state()
                assert state is not None
                if logical_round == 3 and cid not in committed_before_failed_refresh:
                    committed_before_failed_refresh[cid] = private._private_get("committed_state")
                if bool(cfg.get("secagg_refresh_round", False)):
                    state.prepare_next_round(bytes(cfg["secagg_round_id"]))
                for peer_id, payload in decode_indexed_blobs(cfg["secagg_peer_public_keys"]):
                    sign_pk, box_pk = payload[:1952], payload[1952:]
                    state.register_peer_keys(peer_id, sign_pk, box_pk)
                peer_kems: list[tuple[int, bytes]] = []
                peer_ids: list[int] = []
                for peer_id, _payload in decode_indexed_blobs(cfg["secagg_peer_public_keys"]):
                    peer_ids.append(int(peer_id))
                    if peer_id > cid:
                        peer_kems.append((peer_id, state.make_peer_kem_envelope(peer_id)))
                private._store_pending_secagg_state(state, logical_round=logical_round)
                metrics = {
                    "client_id": float(cid),
                    "secagg_peer_kems": encode_indexed_blobs(peer_kems),
                    "secagg_peer_ids": encode_int_list(sorted(peer_ids)),
                }
            elif phase == "collect_shares":
                state = (
                    private._load_pending_secagg_state(logical_round)
                    if is_refresh
                    else private._load_committed_secagg_state()
                )
                assert state is not None
                state.prepare_next_round(bytes(cfg["secagg_round_id"]))
                for peer_id, kem_ct in decode_indexed_blobs(cfg.get("secagg_inbound_peer_kems", b"")):
                    state.accept_peer_kem_envelope(peer_id, kem_ct)
                state.build_shares()
                share_targets = sorted(pid for pid in decode_int_list(cfg["secagg_peer_ids"]) if int(pid) != int(cid))
                if is_refresh:
                    private._store_pending_secagg_state(state, logical_round=logical_round)
                else:
                    private._store_committed_secagg_state(state)
                metrics = {
                    "client_id": float(cid),
                    "secagg_self_shares": encode_indexed_blobs(
                        [(target_id, state.export_encrypted_self_share(target_id)) for target_id in share_targets]
                    ),
                    "secagg_recovery_shares": encode_indexed_blobs(
                        [(target_id, state.export_encrypted_recovery_share(target_id)) for target_id in share_targets]
                    ),
                }
            elif phase == "masked_fit":
                state = (
                    private._load_pending_secagg_state(logical_round)
                    if is_refresh
                    else private._load_committed_secagg_state()
                )
                assert state is not None
                for owner_id, share_data in decode_indexed_blobs(cfg["secagg_inbound_self_shares"]):
                    state.install_encrypted_self_share(owner_id, share_data)
                for owner_id, share_data in decode_indexed_blobs(cfg["secagg_inbound_recovery_shares"]):
                    state.install_encrypted_recovery_share(owner_id, share_data)

                scaled = [
                    plain_updates_by_round[logical_round][cid][0] * float(cfg["secagg_weight_scale"])
                ]
                flat, shapes = _flatten(scaled)
                masked_flat = state.mask_update(flat.copy(), int(cfg["secagg_active_bits"]))
                phase_updates.append(_unflatten(masked_flat, shapes))
                if is_refresh:
                    private._store_pending_secagg_state(state, logical_round=logical_round)
                else:
                    private._store_committed_secagg_state(state)
                metrics = {"client_id": float(cid)}
            else:
                state = (
                    private._load_pending_secagg_state(logical_round)
                    if is_refresh
                    else private._load_committed_secagg_state()
                )
                assert state is not None
                peer_ids = {int(pid) for pid in decode_int_list(cfg["secagg_peer_ids"])}
                server_box_pk = bytes(cfg["secagg_server_box_pk"])
                self_targets = decode_int_list(cfg["secagg_self_reveal_targets"])
                if logical_round == 3 and cid == survivors[0]:
                    self_targets = [target_id for target_id in self_targets if int(target_id) != survivors[0]]
                self_reveals = [
                    (target_id, state.make_self_reveal_envelope(target_id, server_box_pk))
                    for target_id in self_targets
                    if int(target_id) == cid or int(target_id) in peer_ids
                ]
                recovery_reveals = [
                    (target_id, state.make_recovery_reveal_envelope(target_id, server_box_pk))
                    for target_id in decode_int_list(cfg["secagg_recovery_reveal_targets"])
                    if int(target_id) == cid or int(target_id) in peer_ids
                ]
                metrics = {
                    "client_id": float(cid),
                    "secagg_self_reveals": encode_indexed_blobs(self_reveals),
                    "secagg_recovery_reveals": encode_indexed_blobs(recovery_reveals),
                }

            metrics_by_client[cid] = metrics

        for cid in survivors:
            agg.process_fit_result(cid, metrics_by_client[cid])

        result = agg.aggregate(phase_updates, _context(survivors, server_round))

        if phase == "collect_reveals" and logical_round == 3:
            assert result is None
            assert agg.phase_stats(phase, len(survivors))["secagg_protocol_aborted"] is True
            assert agg._last_discarded_refresh_round == 3
            saw_failed_refresh_round = True
        elif phase == "collect_reveals":
            assert result is not None
            np.testing.assert_allclose(
                result[0],
                expected_sum_by_round[logical_round],
                rtol=1e-4,
                atol=1e-4,
            )
            if logical_round == 4:
                saw_post_rollback_success = True
                for cid in survivors:
                    private = _private_client(local_states[cid])
                    record = private._private_record()
                    assert "pending_state" not in record

    assert saw_failed_refresh_round
    assert saw_post_rollback_success
    assert checked_discard_sync == set(survivors)


def test_aborted_workflow_reveal_without_active_server_state_does_not_raise() -> None:
    agg = SecAggAggregator(
        n_clients=10,
        workflow_mode=True,
        refresh_interval=10,
        collect_keys_once=True,
        num_logical_rounds=2,
    )

    reveal_round = 5
    agg.mark_phase_aborted(reveal_round, [])

    result = agg.aggregate([], _context([], reveal_round))

    assert result is None
    stats = agg.phase_stats("collect_reveals", 0)
    assert stats["secagg_protocol_aborted"] is True
    assert stats["secagg_survivor_count"] == 0


@pytest.mark.skipif(not is_available(), reason="PQSecAgg C library not built")
def test_initial_kem_bootstrap_failure_retries_next_non_scheduled_round() -> None:
    n_clients = 8
    update_len = 5
    setup_clients = list(range(n_clients))
    round_survivors = {1: list(range(6)), 2: list(range(7)), 3: list(range(7))}
    all_client_counts = [10, 20, 30, 40, 50, 60, 70, 80]
    total_count = sum(all_client_counts)

    agg = SecAggAggregator(
        n_clients=n_clients,
        client_example_counts=all_client_counts,
        workflow_mode=True,
        refresh_interval=10,
        collect_keys_once=True,
        num_logical_rounds=3,
    )
    for logical_round, survivors in round_survivors.items():
        agg.set_round_active_clients(logical_round, survivors)

    client_states: dict[int, SecAggClientState] = {}
    plain_updates = {
        logical_round: {
            cid: [np.arange(update_len, dtype=np.float32) + (logical_round * 10 + cid)]
            for cid in survivors
        }
        for logical_round, survivors in round_survivors.items()
    }
    expected_round2 = sum(
        plain_updates[2][cid][0] * (all_client_counts[cid] / total_count)
        for cid in round_survivors[2]
    )
    expected_round3 = sum(
        plain_updates[3][cid][0] * (all_client_counts[cid] / total_count)
        for cid in round_survivors[3]
    )

    saw_round1_abort = False
    saw_round2_forced_kem = False
    saw_round2_success = False
    saw_round3_success = False
    round3_phases: list[str] = []

    server_round = 1
    while True:
        logical_round = agg.logical_round(server_round)
        if logical_round > 3:
            break
        phase = agg.phase_name(server_round)
        if logical_round == 3:
            round3_phases.append(phase)
        clients = setup_clients if phase in {"collect_keys", "collect_kems", "collect_shares"} else round_survivors[logical_round]
        metrics_by_client: dict[int, dict] = {}
        phase_updates: list[list[np.ndarray]] = []

        if logical_round == 2 and phase == "collect_kems":
            assert bool(agg.get_fit_config(clients[0], server_round)["secagg_refresh_round"]) is True
            assert bool(agg.get_fit_config(clients[0], server_round)["secagg_bootstrap_refresh_round"]) is True
            saw_round2_forced_kem = True

        for cid in clients:
            cfg = agg.get_fit_config(client_id=cid, server_round=server_round)
            if bool(cfg.get("secagg_skip", False)):
                continue

            if phase == "collect_keys":
                state = SecAggClientState(
                    client_id=cid,
                    n_clients=n_clients,
                    update_len=update_len,
                    round_id=bytes(cfg["secagg_round_id"]),
                    session_id=bytes(cfg["secagg_session_id"]),
                )
                client_states[cid] = state
                sign_pk, box_pk = state.get_public_keys()
                metrics = {"client_id": float(cid), "secagg_sign_pk": sign_pk, "secagg_box_pk": box_pk}
            elif phase == "collect_kems":
                state = client_states[cid]
                if bool(cfg.get("secagg_refresh_round", False)):
                    state.prepare_next_round(bytes(cfg["secagg_round_id"]))
                for peer_id, payload in decode_indexed_blobs(cfg["secagg_peer_public_keys"]):
                    sign_pk, box_pk = payload[:1952], payload[1952:]
                    state.register_peer_keys(peer_id, sign_pk, box_pk)
                peer_kems = []
                peer_ids = []
                for peer_id, _payload in decode_indexed_blobs(cfg["secagg_peer_public_keys"]):
                    peer_ids.append(int(peer_id))
                    if int(peer_id) > cid:
                        peer_kems.append((peer_id, state.make_peer_kem_envelope(peer_id)))
                metrics = {
                    "client_id": float(cid),
                    "secagg_peer_kems": encode_indexed_blobs(peer_kems),
                    "secagg_peer_ids": encode_int_list(sorted(peer_ids)),
                }
                client_states[cid] = state
            elif phase == "collect_shares":
                state = client_states[cid]
                state.prepare_next_round(bytes(cfg["secagg_round_id"]))
                for peer_id, kem_ct in decode_indexed_blobs(cfg.get("secagg_inbound_peer_kems", b"")):
                    state.accept_peer_kem_envelope(peer_id, kem_ct)
                state.build_shares()
                share_targets = sorted(pid for pid in decode_int_list(cfg["secagg_peer_ids"]) if int(pid) != int(cid))
                metrics = {
                    "client_id": float(cid),
                    "secagg_self_shares": encode_indexed_blobs(
                        [(target_id, state.export_self_share(target_id)) for target_id in share_targets]
                    ),
                    "secagg_recovery_shares": encode_indexed_blobs(
                        [(target_id, state.export_recovery_share(target_id)) for target_id in share_targets]
                    ),
                }
                client_states[cid] = state
            elif phase == "masked_fit":
                state = client_states[cid]
                for owner_id, share_data in decode_indexed_blobs(cfg["secagg_inbound_self_shares"]):
                    state.install_self_share(owner_id, share_data)
                for owner_id, share_data in decode_indexed_blobs(cfg["secagg_inbound_recovery_shares"]):
                    state.install_recovery_share(owner_id, share_data)
                scaled = [plain_updates[logical_round][cid][0] * float(cfg["secagg_weight_scale"])]
                flat, shapes = _flatten(scaled)
                phase_updates.append(_unflatten(state.mask_update(flat.copy(), int(cfg["secagg_active_bits"])), shapes))
                metrics = {"client_id": float(cid)}
                client_states[cid] = state
            else:
                state = client_states[cid]
                peer_ids = {int(pid) for pid in decode_int_list(cfg["secagg_peer_ids"])}
                server_box_pk = bytes(cfg["secagg_server_box_pk"])
                self_reveals = [
                    (target_id, state.make_self_reveal_envelope(target_id, server_box_pk))
                    for target_id in decode_int_list(cfg["secagg_self_reveal_targets"])
                    if int(target_id) == cid or int(target_id) in peer_ids
                ]
                recovery_reveals = [
                    (target_id, state.make_recovery_reveal_envelope(target_id, server_box_pk))
                    for target_id in decode_int_list(cfg["secagg_recovery_reveal_targets"])
                    if int(target_id) == cid or int(target_id) in peer_ids
                ]
                metrics = {
                    "client_id": float(cid),
                    "secagg_self_reveals": encode_indexed_blobs(self_reveals),
                    "secagg_recovery_reveals": encode_indexed_blobs(recovery_reveals),
                }

            metrics_by_client[cid] = metrics

        for cid, metrics in metrics_by_client.items():
            agg.process_fit_result(cid, metrics)

        result = agg.aggregate(phase_updates, _context(clients, server_round))

        if phase == "collect_reveals" and logical_round == 1:
            assert result is None
            assert agg.phase_stats(phase, len(clients))["secagg_protocol_aborted"] is True
            assert agg._kem_base_state_established is False
            saw_round1_abort = True
        if phase == "collect_reveals" and logical_round == 2:
            assert result is not None
            np.testing.assert_allclose(result[0], expected_round2, rtol=1e-4, atol=1e-4)
            assert agg._kem_base_state_established is True
            saw_round2_success = True
        if phase == "collect_reveals" and logical_round == 3:
            assert result is not None
            np.testing.assert_allclose(result[0], expected_round3, rtol=1e-4, atol=1e-4)
            saw_round3_success = True
        server_round += 1

    assert saw_round1_abort
    assert saw_round2_forced_kem
    assert saw_round2_success
    assert round3_phases == ["collect_shares", "masked_fit", "collect_reveals"]
    assert saw_round3_success
