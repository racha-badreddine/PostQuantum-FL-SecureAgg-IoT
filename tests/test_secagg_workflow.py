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

from src.shared import normalize_config


def _dummy_updates(client_ids: list[int], update_len: int) -> list[list[np.ndarray]]:
    return [[np.zeros(update_len, dtype=np.float32)] for _ in client_ids]


def _context(client_ids: list[int], server_round: int) -> AggregationContext:
    return AggregationContext(
        server_round=server_round,
        client_weights=[1] * len(client_ids),
        client_ids=list(client_ids),
    )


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


def test_resolve_proxy_id_falls_back_to_raw_node_id_when_partition_id_is_missing() -> None:
    proxy = types.SimpleNamespace(node_id=123456789)
    assert _resolve_proxy_id(proxy, num_clients=7) == 123456789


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

        if phase in {"collect_keys", "collect_kems", "collect_shares", "collect_reveals"}:
            phase_updates = _dummy_updates(survivors, update_len)
        else:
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
                )
                client_states[cid] = state
                sign_pk, box_pk = state.get_public_keys()
                metrics = {
                    "client_id": float(cid),
                    "secagg_sign_pk": sign_pk,
                    "secagg_box_pk": box_pk,
                    "secagg_identity": state.export_identity(),
                    "secagg_client_state": state.export_state(),
                }
            elif phase == "collect_kems":
                state = client_states[cid]
                for peer_id, payload in decode_indexed_blobs(cfg["secagg_peer_public_keys"]):
                    sign_pk, box_pk = payload[:1952], payload[1952:]
                    state.register_peer_keys(peer_id, sign_pk, box_pk)
                peer_kems: list[tuple[int, bytes]] = []
                peer_ids: list[int] = []
                for peer_id, _payload in decode_indexed_blobs(cfg["secagg_peer_public_keys"]):
                    peer_ids.append(int(peer_id))
                    if peer_id > cid:
                        peer_kems.append((peer_id, state.make_peer_kem_ciphertext(peer_id)))
                metrics = {
                    "client_id": float(cid),
                    "secagg_peer_kems": encode_indexed_blobs(peer_kems),
                    "secagg_peer_ids": encode_int_list(sorted(peer_ids)),
                    "secagg_client_state": state.export_state(),
                }
                client_states[cid] = state
            elif phase == "collect_shares":
                state = SecAggClientState.import_state(bytes(cfg["secagg_client_state"]))
                for peer_id, kem_ct in decode_indexed_blobs(cfg["secagg_inbound_peer_kems"]):
                    state.accept_peer_kem_ciphertext(peer_id, kem_ct)
                state.build_shares()
                share_targets = sorted({cid, *decode_int_list(cfg["secagg_peer_ids"])})
                metrics = {
                    "client_id": float(cid),
                    "secagg_self_shares": encode_indexed_blobs(
                        [(target_id, state.export_self_share(target_id)) for target_id in share_targets]
                    ),
                    "secagg_recovery_shares": encode_indexed_blobs(
                        [(target_id, state.export_recovery_share(target_id)) for target_id in share_targets]
                    ),
                    "secagg_client_state": state.export_state(),
                }
                client_states[cid] = state
            elif phase == "masked_fit":
                state = SecAggClientState.import_state(bytes(cfg["secagg_client_state"]))
                for owner_id, share_data in decode_indexed_blobs(cfg["secagg_inbound_self_shares"]):
                    state.install_self_share(owner_id, share_data)
                for owner_id, share_data in decode_indexed_blobs(cfg["secagg_inbound_recovery_shares"]):
                    state.install_recovery_share(owner_id, share_data)

                scaled = [plain_updates[cid][0] * float(cfg["secagg_weight_scale"])]
                flat, shapes = _flatten(scaled)
                masked_flat = state.mask_update(flat.copy(), int(cfg["secagg_active_bits"]))
                masked_params = _unflatten(masked_flat, shapes)
                phase_updates.append(masked_params)
                metrics = {
                    "client_id": float(cid),
                    "secagg_client_state": state.export_state(),
                }
                client_states[cid] = state
            else:
                state = SecAggClientState.import_state(bytes(cfg["secagg_client_state"]))
                peer_ids = {int(pid) for pid in decode_int_list(cfg["secagg_peer_ids"])}
                self_reveals = [
                    (target_id, state.export_self_share(target_id))
                    for target_id in decode_int_list(cfg["secagg_self_reveal_targets"])
                    if int(target_id) == cid or int(target_id) in peer_ids
                ]
                recovery_reveals = [
                    (target_id, state.export_recovery_share(target_id))
                    for target_id in decode_int_list(cfg["secagg_recovery_reveal_targets"])
                    if int(target_id) == cid or int(target_id) in peer_ids
                ]
                metrics = {
                    "client_id": float(cid),
                    "secagg_self_reveals": encode_indexed_blobs(self_reveals),
                    "secagg_recovery_reveals": encode_indexed_blobs(recovery_reveals),
                    "secagg_client_state": state.export_state(),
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

        if phase in {"collect_keys", "collect_kems", "collect_shares", "collect_reveals"}:
            phase_updates = _dummy_updates(survivors, update_len)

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
                )
                client_states[cid] = state
                sign_pk, box_pk = state.get_public_keys()
                metrics = {
                    "client_id": float(cid),
                    "secagg_sign_pk": sign_pk,
                    "secagg_box_pk": box_pk,
                    "secagg_identity": state.export_identity(),
                }
            elif phase == "collect_kems":
                state = client_states[cid]
                for peer_id, payload in decode_indexed_blobs(cfg["secagg_peer_public_keys"]):
                    sign_pk, box_pk = payload[:1952], payload[1952:]
                    state.register_peer_keys(peer_id, sign_pk, box_pk)
                peer_kems: list[tuple[int, bytes]] = []
                peer_ids: list[int] = []
                for peer_id, _payload in decode_indexed_blobs(cfg["secagg_peer_public_keys"]):
                    peer_ids.append(int(peer_id))
                    if peer_id > cid:
                        peer_kems.append((peer_id, state.make_peer_kem_ciphertext(peer_id)))
                metrics = {
                    "client_id": float(cid),
                    "secagg_peer_kems": encode_indexed_blobs(peer_kems),
                    "secagg_peer_ids": encode_int_list(sorted(peer_ids)),
                    "secagg_client_state": state.export_state(),
                }
                client_states[cid] = state
            elif phase == "collect_shares":
                state_blob = cfg.get("secagg_client_state", b"")
                state = (
                    SecAggClientState.import_state(bytes(state_blob))
                    if isinstance(state_blob, bytes) and state_blob
                    else client_states[cid]
                )
                state.prepare_next_round(bytes(cfg["secagg_round_id"]))
                for peer_id, kem_ct in decode_indexed_blobs(cfg.get("secagg_inbound_peer_kems", b"")):
                    state.accept_peer_kem_ciphertext(peer_id, kem_ct)
                state.build_shares()
                share_targets = sorted({cid, *decode_int_list(cfg["secagg_peer_ids"])})
                metrics = {
                    "client_id": float(cid),
                    "secagg_self_shares": encode_indexed_blobs(
                        [(target_id, state.export_self_share(target_id)) for target_id in share_targets]
                    ),
                    "secagg_recovery_shares": encode_indexed_blobs(
                        [(target_id, state.export_recovery_share(target_id)) for target_id in share_targets]
                    ),
                    "secagg_client_state": state.export_state(),
                }
                client_states[cid] = state
            elif phase == "masked_fit":
                state = SecAggClientState.import_state(bytes(cfg["secagg_client_state"]))
                for owner_id, share_data in decode_indexed_blobs(cfg["secagg_inbound_self_shares"]):
                    state.install_self_share(owner_id, share_data)
                for owner_id, share_data in decode_indexed_blobs(cfg["secagg_inbound_recovery_shares"]):
                    state.install_recovery_share(owner_id, share_data)

                scaled = [
                    plain_updates_by_round[logical_round][cid][0] * float(cfg["secagg_weight_scale"])
                ]
                flat, shapes = _flatten(scaled)
                masked_flat = state.mask_update(flat.copy(), int(cfg["secagg_active_bits"]))
                masked_params = _unflatten(masked_flat, shapes)
                phase_updates.append(masked_params)
                metrics = {
                    "client_id": float(cid),
                    "secagg_client_state": state.export_state(),
                }
                client_states[cid] = state
            else:
                state = SecAggClientState.import_state(bytes(cfg["secagg_client_state"]))
                peer_ids = {int(pid) for pid in decode_int_list(cfg["secagg_peer_ids"])}
                self_reveals = [
                    (target_id, state.export_self_share(target_id))
                    for target_id in decode_int_list(cfg["secagg_self_reveal_targets"])
                    if int(target_id) == cid or int(target_id) in peer_ids
                ]
                recovery_reveals = [
                    (target_id, state.export_recovery_share(target_id))
                    for target_id in decode_int_list(cfg["secagg_recovery_reveal_targets"])
                    if int(target_id) == cid or int(target_id) in peer_ids
                ]
                metrics = {
                    "client_id": float(cid),
                    "secagg_self_reveals": encode_indexed_blobs(self_reveals),
                    "secagg_recovery_reveals": encode_indexed_blobs(recovery_reveals),
                    "secagg_client_state": state.export_state(),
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
