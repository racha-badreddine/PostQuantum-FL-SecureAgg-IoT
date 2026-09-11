from __future__ import annotations

import json
from pathlib import Path

import pytest
from flwr.common import Parameters, ndarrays_to_parameters, parameters_to_ndarrays

from src import shared
from src.device_profiles import assign_profiles, profile_summary, profiles_from_assignment
from src.flower_runtime import _round_availability
from src.resource_model import (
    dropout_expectations,
    legacy_mj_conversions,
    memory_feasibility,
    modeled_compute_time_s,
    modeled_energy_j,
    modeled_transfer_time_s,
    synchronous_phase_time_s,
)
from src.server_app import AggregatingFedAvg


FIXED_ASSIGNMENT = [
    "low",
    "low",
    "medium",
    "low",
    "ultra_low",
    "medium",
    "low",
    "low",
    "ultra_low",
    "low",
]


def test_fixed_profile_assignment_resolves_paper_fleet() -> None:
    profiles = profiles_from_assignment(FIXED_ASSIGNMENT, num_clients=10)
    assert [p.name for p in profiles] == FIXED_ASSIGNMENT
    assert profile_summary(profiles) == {"low": 6, "medium": 2, "ultra_low": 2}


def test_paper_method_configs_share_fixed_profile_assignment() -> None:
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    config_names = [
        "app_config_initial.json",
        "app_config_fedprox.json",
        "app_config_fedmedian.json",
        "app_config_scaffold.json",
        "app_config_secagg.json",
        "app_config_flower_secagg.json",
    ]
    for name in config_names:
        cfg = json.loads((config_dir / name).read_text(encoding="utf-8"))
        assert cfg["profile_assignment"] == FIXED_ASSIGNMENT
        assert cfg["device_distribution"] == [["ultra_low", 0.35], ["low", 0.45], ["medium", 0.2]]
        assert cfg["isolated_host_local_training_compute_s"] == pytest.approx(13.588777625)


def test_seed_independence_for_profile_and_dropout() -> None:
    base = {
        "num_clients": 10,
        "profile_assignment": FIXED_ASSIGNMENT,
        "device_distribution": [["ultra_low", 0.35], ["low", 0.45], ["medium", 0.2]],
        "random_state": 42,
        "profile_seed": 42,
        "dropout_seed": 42,
        "training_seed": 42,
        "data_partition_seed": 42,
    }
    changed_training = {**base, "training_seed": 99}
    assert base["profile_assignment"] == changed_training["profile_assignment"]
    profile = profiles_from_assignment(FIXED_ASSIGNMENT)[4]
    assert _round_availability(
        client_id=4,
        logical_round=3,
        random_state=int(base["dropout_seed"]),
        dropout_prob=profile.dropout_prob,
    ) == _round_availability(
        client_id=4,
        logical_round=3,
        random_state=int(changed_training["dropout_seed"]),
        dropout_prob=profile.dropout_prob,
    )


def test_weighted_profile_assignment_remains_optional() -> None:
    dist = [("ultra_low", 0.35), ("low", 0.45), ("medium", 0.2)]
    profiles = assign_profiles(10, dist, random_state=42)
    assert [p.name for p in profiles] == FIXED_ASSIGNMENT


def test_compute_scaling_from_host_measurement() -> None:
    assert modeled_compute_time_s(10.0, 0.5) == pytest.approx(20.0)


def test_upload_and_downlink_units() -> None:
    assert modeled_transfer_time_s(1_000, 8.0) == pytest.approx(1.0)
    assert modeled_transfer_time_s(125_000, 1_000.0) == pytest.approx(1.0)


def test_synchronous_phase_model_uses_slowest_client() -> None:
    assert synchronous_phase_time_s([1.0, 4.5, 2.0]) == pytest.approx(4.5)


def test_memory_classification_flags_infeasible_nominal_profile() -> None:
    result = memory_feasibility(
        nominal_ram_mb=2.0,
        host_rss_mb=100.0,
        model_parameter_bytes=1024,
    )
    assert result["memory_feasible"] is False
    assert result["memory_feasibility_basis"] == "host_rss_after_mb"


def test_energy_units_joules() -> None:
    assert modeled_energy_j(1000.0, 1.0) == pytest.approx(1.0)


def test_historical_energy_conversion_is_not_megajoule_scaled() -> None:
    converted = legacy_mj_conversions(18_282_954.0)
    assert converted["joules"] == pytest.approx(18_282.954)
    assert converted["kilojoules"] == pytest.approx(18.282954)
    assert converted["megajoules"] == pytest.approx(0.018282954)


def test_dropout_expectation_for_fixed_fleet() -> None:
    profiles = profiles_from_assignment(FIXED_ASSIGNMENT, num_clients=10)
    result = dropout_expectations([p.dropout_prob for p in profiles], threshold=7)
    assert result["expected_active_clients"] == pytest.approx(7.9)
    assert result["abort_probability"] == pytest.approx(0.1344971776)


def test_result_schema_keeps_measured_and_modeled_fields_distinct() -> None:
    summary = shared.summarize_fit_history(
        [
            {
                "round": 1,
                "aggregation_latency_s": 0.01,
                "communication_cost_bytes": 100,
                "modeled_phase_time_s": 4.0,
                "modeled_phase_total_energy_j": 2.5,
                "host_phase_compute_s": 0.2,
                "host_rss_after_mb": 80.0,
                "secagg_survivor_count": 8,
                "secagg_dropout_count": 2,
            }
        ]
    )
    assert "host_metrics" in summary
    assert "modeled_resource_metrics" in summary
    assert summary["host_metrics"]["client_compute_s"] == pytest.approx(0.2)
    assert summary["modeled_resource_metrics"]["modeled_total_experiment_time_s"] == pytest.approx(4.0)
    assert summary["modeled_resource_metrics"]["modeled_total_energy_j"] == pytest.approx(2.5)


def test_flower_empty_parameters_round_trip_for_non_training_secagg_phases() -> None:
    empty = Parameters(tensors=[], tensor_type="numpy.ndarray")
    assert parameters_to_ndarrays(empty) == []
    assert ndarrays_to_parameters([]).tensors == []


def test_secagg_parameter_policy_only_masked_fit_transports_model() -> None:
    assert AggregatingFedAvg._phase_transports_model("masked_fit") is True
    for phase in ["collect_keys", "collect_kems", "collect_shares", "collect_reveals"]:
        assert AggregatingFedAvg._phase_transports_model(phase) is False

    full = Parameters(tensors=[b"model"], tensor_type="numpy.ndarray")
    empty = AggregatingFedAvg._empty_parameters_like(full)
    assert empty.tensors == []
    assert empty.tensor_type == "numpy.ndarray"
