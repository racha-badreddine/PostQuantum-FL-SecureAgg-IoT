from __future__ import annotations

from src.aggregation.secagg_aggregator import SecAggAggregator


def test_masked_fit_uses_active_client_bitmask() -> None:
    agg = SecAggAggregator(
        n_clients=5,
        workflow_mode=True,
        refresh_interval=10,
        collect_keys_once=True,
        num_logical_rounds=2,
    )

    agg.set_round_active_clients(1, [0, 2, 4])
    agg._phase_client_states[0] = b"state"

    cfg = agg.get_fit_config(client_id=0, server_round=4)

    assert cfg["secagg_phase"] == "masked_fit"
    assert cfg["secagg_active_bits"] == ((1 << 0) | (1 << 2) | (1 << 4))


def test_masked_fit_defaults_to_all_clients_when_active_set_missing() -> None:
    agg = SecAggAggregator(
        n_clients=5,
        workflow_mode=True,
        refresh_interval=10,
        collect_keys_once=True,
        num_logical_rounds=2,
    )

    agg._phase_client_states[0] = b"state"

    cfg = agg.get_fit_config(client_id=0, server_round=4)

    assert cfg["secagg_active_bits"] == (1 << 5) - 1


def test_clear_workflow_state_can_preserve_last_phase_stats() -> None:
    agg = SecAggAggregator(
        n_clients=5,
        workflow_mode=True,
        refresh_interval=10,
        collect_keys_once=True,
        num_logical_rounds=2,
    )

    agg._last_phase_stats = {
        "secagg_active_clients": 3,
        "secagg_survivor_count": 3,
        "secagg_dropout_count": 2,
        "secagg_reused_keys": 1,
        "secagg_protocol_aborted": False,
    }
    agg._active_survivors = [0, 2, 4]
    agg._active_dropouts = [1, 3]
    agg._phase_key_reuse_count = 1

    agg._clear_workflow_state(preserve_last_phase_stats=True)
    stats = agg.phase_stats("collect_reveals", 3)

    assert stats["secagg_survivor_count"] == 3
    assert stats["secagg_dropout_count"] == 2
    assert stats["secagg_protocol_aborted"] is False


def test_collect_keys_once_schedule_skips_collect_kems_until_refresh_window() -> None:
    agg = SecAggAggregator(
        n_clients=5,
        workflow_mode=True,
        refresh_interval=10,
        collect_keys_once=True,
        num_logical_rounds=12,
    )

    assert agg._phases_for_logical_round(1) == [
        "collect_keys",
        "collect_kems",
        "collect_shares",
        "masked_fit",
        "collect_reveals",
    ]
    assert agg._phases_for_logical_round(2) == [
        "collect_shares",
        "masked_fit",
        "collect_reveals",
    ]
    assert agg._phases_for_logical_round(10) == [
        "collect_shares",
        "masked_fit",
        "collect_reveals",
    ]
    assert agg._phases_for_logical_round(11) == [
        "collect_kems",
        "collect_shares",
        "masked_fit",
        "collect_reveals",
    ]
