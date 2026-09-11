from __future__ import annotations

import sys
import types

import pytest

if "flwr" not in sys.modules:
    flwr_stub = types.ModuleType("flwr")
    flwr_stub.client = types.SimpleNamespace(NumPyClient=object)
    sys.modules["flwr"] = flwr_stub

from SecAgg.python_bindings.secagg_ctypes import SecAggClientState, is_available
from src.aggregation.secagg_aggregator import SecAggAggregator
from src.flower_runtime import TorchFlowerClient


def _private_client(local_state: dict | None = None) -> TorchFlowerClient:
    client = object.__new__(TorchFlowerClient)
    client.cid = 0
    client.config = {"num_clients": 10}
    client._local_state = local_state if local_state is not None else {}
    client._secagg_round_states = {}
    client._secagg_persistent_state = None
    return client


@pytest.mark.skipif(not is_available(), reason="PQSecAgg C library not built")
def test_client_private_secagg_state_never_reaches_aggregator() -> None:
    state = SecAggClientState(client_id=0, n_clients=10, update_len=4, round_id=b"\x01" * 16)
    sign_pk, box_pk = state.get_public_keys()
    identity_blob = state.export_identity()
    state_blob = state.export_state()

    agg = SecAggAggregator(n_clients=10, workflow_mode=True, refresh_interval=10, collect_keys_once=True)
    agg.process_fit_result(
        0,
        {
            "client_id": 0.0,
            "secagg_sign_pk": sign_pk,
            "secagg_box_pk": box_pk,
            "secagg_identity": identity_blob,
            "secagg_client_state": state_blob,
        },
    )

    server_visible = repr(agg.__dict__).encode("utf-8", errors="ignore")
    assert not hasattr(agg, "_client_identities")
    assert not hasattr(agg, "_phase_client_states")
    assert identity_blob not in server_visible
    assert state_blob not in server_visible
    assert agg._phase_public_keys[0] == (sign_pk, box_pk)


@pytest.mark.skipif(not is_available(), reason="PQSecAgg C library not built")
def test_client_local_identity_persists_without_server_state() -> None:
    local_state: dict = {}
    first = _private_client(local_state)
    state_a = SecAggClientState(client_id=0, n_clients=10, update_len=4, round_id=b"\x02" * 16)
    sign_pk_a, box_pk_a = state_a.get_public_keys()
    first._private_set_many(identity=state_a.export_identity())
    first._store_committed_secagg_state(state_a)

    second = _private_client(local_state)
    identity = second._private_get("identity")
    state_b = second._load_committed_secagg_state()
    assert isinstance(identity, bytes)
    assert state_b is not None
    sign_pk_b, box_pk_b = state_b.get_public_keys()
    assert sign_pk_a == sign_pk_b
    assert box_pk_a == box_pk_b


@pytest.mark.skipif(not is_available(), reason="PQSecAgg C library not built")
def test_pending_refresh_discard_keeps_committed_state() -> None:
    local_state: dict = {}
    client = _private_client(local_state)
    committed = SecAggClientState(client_id=0, n_clients=10, update_len=4, round_id=b"\x03" * 16)
    committed_blob = client._store_committed_secagg_state(committed)

    pending = SecAggClientState.import_state(committed_blob)
    pending.prepare_next_round(b"\x04" * 16)
    pending_blob = client._store_pending_secagg_state(pending, logical_round=11)
    assert pending_blob != committed_blob

    resumed = _private_client(local_state)
    resumed._sync_secagg_refresh_decisions({"secagg_discard_refresh_round": 11})
    record = resumed._private_record()
    assert record.get("committed_state") == committed_blob
    assert "pending_state" not in record
    assert "pending_round" not in record


@pytest.mark.skipif(not is_available(), reason="PQSecAgg C library not built")
def test_pending_refresh_commit_promotes_state() -> None:
    local_state: dict = {}
    client = _private_client(local_state)
    committed = SecAggClientState(client_id=0, n_clients=10, update_len=4, round_id=b"\x05" * 16)
    committed_blob = client._store_committed_secagg_state(committed)

    pending = SecAggClientState.import_state(committed_blob)
    pending.prepare_next_round(b"\x06" * 16)
    pending_blob = client._store_pending_secagg_state(pending, logical_round=11)

    resumed = _private_client(local_state)
    resumed._sync_secagg_refresh_decisions({"secagg_commit_refresh_round": 11})
    record = resumed._private_record()
    assert record.get("committed_state") == pending_blob
    assert record.get("committed_state") != committed_blob
    assert "pending_state" not in record
    assert "pending_round" not in record
