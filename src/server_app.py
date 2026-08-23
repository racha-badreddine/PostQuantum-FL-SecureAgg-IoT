from __future__ import annotations

import time
from typing import Any

from flwr.common import Context, FitIns, FitRes, Parameters, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.compat import start_grid
from flwr.server.compat.legacy_context import LegacyContext
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg
from flwr.server.workflow.default_workflows import DefaultWorkflow
from flwr.server.workflow.secure_aggregation import SecAggWorkflow

from src import shared
from src.aggregation import Aggregator, AggregationContext, FedAvgAggregator
from src.aggregation.fedmedian import FedMedianAggregator
from src.aggregation.fedprox import FedProxAggregator
from src.aggregation.scaffold import ScaffoldAggregator
from src.aggregation.secagg_aggregator import SecAggAggregator
from src.flower_secagg_baseline import estimate_masked_model_uplink_bytes, estimate_protocol_payload_bytes
from src.flower_runtime import _dropout_applies_in_phase, _round_availability
from src.resource_model import synchronous_phase_time_s


def _planned_initial_bootstrap_retries(cfg: dict[str, Any], state: shared.PreparedState | None) -> set[int]:
    if state is None or not bool(cfg.get("simulate_dropout", False)):
        return set()
    if str(cfg.get("secagg_dropout_phase", "full_round")).strip().lower() != "post_setup":
        return set()
    threshold = int(cfg.get("secagg_threshold", 7))
    num_clients = int(cfg["num_clients"])
    dropout_seed = int(cfg.get("dropout_seed", cfg.get("random_state", 42)))
    retries: set[int] = set()
    for logical_round in range(1, int(cfg["num_rounds"]) + 1):
        active = sum(
            1
            for cid, profile in enumerate(state.device_profiles)
            if _round_availability(
                client_id=cid,
                logical_round=logical_round,
                random_state=dropout_seed,
                dropout_prob=float(profile.dropout_prob),
            )
        )
        if active >= threshold:
            break
        if logical_round < int(cfg["num_rounds"]):
            retries.add(logical_round + 1)
    return retries


def build_aggregator(cfg: dict[str, Any], state: shared.PreparedState | None = None) -> Aggregator:
    """Construct the aggregator from the JSON config ``aggregation`` key.

    Supported values:
        fedavg        — weighted mean (McMahan et al., 2017)
        fedmedian     — coordinate-wise median (Yin et al., 2018)
        fedprox       — FedAvg + proximal term on clients (Li et al., 2020)
        scaffold      — variance-reduced with control variates (Karimireddy et al., 2020)
        pqsecagg      — PQ secure aggregation: ML-KEM-768 + ML-DSA-65 + Shamir
        flower_secagg — Flower 1.28 built-in SecAgg workflow/mod baseline
        secagg        — compatibility alias for ``pqsecagg``
    """
    method = str(cfg.get("aggregation", "fedavg")).lower()
    if method == "fedavg":
        return FedAvgAggregator()
    if method == "flower_secagg":
        return FedAvgAggregator()
    if method == "fedmedian":
        return FedMedianAggregator()
    if method == "fedprox":
        return FedProxAggregator(mu=float(cfg.get("fedprox_mu", 0.01)))
    if method == "scaffold":
        return ScaffoldAggregator(
            num_clients=int(cfg["num_clients"]),
            server_lr=float(cfg.get("scaffold_server_lr", 1.0)),
        )
    if method in {"pqsecagg", "secagg"}:
        counts = [len(y) for _, y in state.partitions] if state is not None else None
        aggregator = SecAggAggregator(
            n_clients=int(cfg["num_clients"]),
            client_example_counts=counts,
            workflow_mode=True,
            refresh_interval=int(cfg.get("secagg_refresh_interval", 10)),
            collect_keys_once=bool(cfg.get("secagg_collect_keys_once", False)),
            num_logical_rounds=int(cfg["num_rounds"]),
            collect_keys_each_round=(
                bool(cfg.get("simulate_dropout", False))
                and str(cfg.get("secagg_dropout_phase", "full_round")).strip().lower() == "full_round"
            ),
            collect_kems_each_round=(
                bool(cfg.get("simulate_dropout", False))
                and str(cfg.get("secagg_dropout_phase", "full_round")).strip().lower() == "full_round"
            ),
        )
        if not getattr(aggregator, "_lib_ok", False):
            # When the native bridge is unavailable, disable the staged PQSecAgg
            # workflow so the app falls back cleanly to standard FedAvg rounds.
            aggregator._workflow_mode = False
        aggregator._bootstrap_retry_rounds.update(_planned_initial_bootstrap_retries(cfg, state))
        return aggregator
    raise ValueError(f"Unknown aggregation method: '{method}'")


class AggregatingFedAvg(FedAvg):
    """FedAvg strategy with a pluggable ``Aggregator`` backend.

    Replaces Flower's internal weighted-mean with ``aggregator.aggregate()``.
    Additionally:
    • Calls ``aggregator.get_fit_config()`` per client to inject per-round
      config (e.g. FedProx μ, SCAFFOLD control variates).
    • Calls ``aggregator.process_fit_result()`` per client before aggregating
      (e.g. SCAFFOLD delta_c from client metrics).
    """

    _SECAGG_MODEL_PHASES = {"masked_fit"}

    @staticmethod
    def _empty_parameters_like(parameters: Parameters) -> Parameters:
        tensor_type = parameters.tensor_type if isinstance(parameters.tensor_type, str) else "numpy.ndarray"
        return Parameters(tensors=[], tensor_type=tensor_type or "numpy.ndarray")

    @classmethod
    def _phase_transports_model(cls, phase: str) -> bool:
        return str(phase).strip().lower() in cls._SECAGG_MODEL_PHASES

    def __init__(self, aggregator: Aggregator, state: shared.PreparedState, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.aggregator = aggregator
        self._state = state
        self._latest_parameters: Parameters | None = None

    def _verbose_logging(self) -> bool:
        return bool(self._state.config.get("verbose_system_logging", True))

    def _log_server_event(self, message: str) -> None:
        if not self._verbose_logging():
            return
        print(message, flush=True)

    def _proxy_key(self, proxy: ClientProxy) -> int:
        proxy_cid = getattr(proxy, "cid", None)
        if proxy_cid is not None:
            try:
                return int(proxy_cid)
            except (TypeError, ValueError):
                pass
        return int(getattr(proxy, "node_id", 0))

    def _active_client_ids_for_round(self, logical_round: int, phase_name: str) -> list[int]:
        cfg = self._state.config
        if not _dropout_applies_in_phase(cfg, phase_name):
            return list(range(int(cfg["num_clients"])))
        active: list[int] = []
        for cid, profile in enumerate(self._state.device_profiles):
            if _round_availability(
				client_id=cid,
				logical_round=int(logical_round),
				random_state=int(cfg.get("dropout_seed", cfg.get("random_state", 42))),
				dropout_prob=float(profile.dropout_prob),
			):
                active.append(cid)
        return active

    # ── Inject per-client fit config ──────────────────────────────────────

    def configure_fit(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager,
    ) -> list[tuple[ClientProxy, FitIns]]:
        self._latest_parameters = parameters
        fit_pairs = super().configure_fit(server_round, parameters, client_manager)
        logical_round = (
            self.aggregator.logical_round(server_round)
            if isinstance(self.aggregator, SecAggAggregator)
            else server_round
        )
        phase_name = self.aggregator.phase_name(server_round) if isinstance(self.aggregator, SecAggAggregator) else "train"
        active_ids = self._active_client_ids_for_round(logical_round, phase_name)
        if isinstance(self.aggregator, SecAggAggregator):
            self.aggregator.set_round_active_clients(logical_round, active_ids)
        active_suffix = (
            f" active_ids={active_ids}"
            if bool(self._state.config.get('log_active_client_ids', True))
            else f" active_count={len(active_ids)}"
        )
        self._log_server_event(
            f"[dispatch] server_round={server_round:03d} logical_round={logical_round:03d} "
            f"phase={phase_name} sampled_clients={len(fit_pairs)}{active_suffix}"
        )
        result = []
        for proxy, fit_ins in fit_pairs:
            client_key = self._proxy_key(proxy)
            if isinstance(self.aggregator, SecAggAggregator):
                client_id = (
                    self.aggregator._logical_client_id(client_key)
                    if client_key in self.aggregator._proxy_client_map
                    else client_key
                )
            else:
                client_id = _resolve_proxy_id(proxy, int(self._state.config["num_clients"]))
            extra = {
                "server_round": int(server_round),
                "logical_round": int(logical_round),
                **self.aggregator.get_fit_config(client_id, server_round),
            }
            if str(self._state.config.get("aggregation", "")).lower() == "flower_secagg":
                extra.update(
                    {
                        "flower_secagg_max_weight": float(self._state.config.get("flower_secagg_max_weight", 1000.0)),
                        "flower_secagg_clipping_range": float(self._state.config.get("flower_secagg_clipping_range", 8.0)),
                        "flower_secagg_quantization_range": int(self._state.config.get("flower_secagg_quantization_range", 4194304)),
                        "flower_secagg_modulus_range": int(self._state.config.get("flower_secagg_modulus_range", 2147483648)),
                    }
                )
            if extra:
                merged = {**fit_ins.config, **extra}
                fit_parameters = fit_ins.parameters
                if isinstance(self.aggregator, SecAggAggregator) and not self._phase_transports_model(phase_name):
                    fit_parameters = self._empty_parameters_like(parameters)
                fit_ins = FitIns(fit_parameters, merged)
            self._log_server_event(
                f"[dispatch] server_round={server_round:03d} logical_round={logical_round:03d} "
                f"phase={phase_name} -> client={client_id:02d}"
            )
            result.append((proxy, fit_ins))
        return result

    # ── Aggregate fit results ─────────────────────────────────────────────

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        _failures: list[BaseException] | list[tuple[ClientProxy, FitRes]],
    ):
        if not results:
            secagg_phase = self.aggregator.phase_name(server_round) if isinstance(self.aggregator, SecAggAggregator) else "train"
            logical_round = (
                self.aggregator.logical_round(server_round)
                if isinstance(self.aggregator, SecAggAggregator)
                else server_round
            )
            self._log_server_event(
                f"[aggregate] server_round={server_round:03d} logical_round={logical_round:03d} "
                f"phase={secagg_phase} no_results=1"
            )
            if isinstance(self.aggregator, SecAggAggregator):
                self.aggregator.mark_phase_aborted(server_round, [])
            return None, {}

        sampled_results = results
        active_results = [
            (proxy, fit_res)
            for proxy, fit_res in results
            if float(fit_res.metrics.get("dropped_out", 0.0)) < 0.5
        ]
        dropped_results = len(sampled_results) - len(active_results)
        results = active_results
        if not results:
            secagg_phase = self.aggregator.phase_name(server_round) if isinstance(self.aggregator, SecAggAggregator) else "train"
            logical_round = (
                self.aggregator.logical_round(server_round)
                if isinstance(self.aggregator, SecAggAggregator)
                else server_round
            )
            self._log_server_event(
                f"[aggregate] server_round={server_round:03d} logical_round={logical_round:03d} "
                f"phase={secagg_phase} all_clients_dropped=1 sampled={len(sampled_results)}"
            )
            if isinstance(self.aggregator, SecAggAggregator):
                self.aggregator.mark_phase_aborted(server_round, [])
            return self._latest_parameters, {"dropped_out_clients": float(dropped_results)}

        # Let each aggregator inspect per-client metrics before aggregating
        for proxy, fit_res in results:
            client_id = (
                self._proxy_key(proxy)
                if isinstance(self.aggregator, SecAggAggregator)
                else _resolve_proxy_id(proxy, int(self._state.config["num_clients"]))
            )
            self.aggregator.process_fit_result(client_id, fit_res.metrics)

        secagg_phase = self.aggregator.phase_name(server_round) if isinstance(self.aggregator, SecAggAggregator) else "train"
        updates = [parameters_to_ndarrays(fit_res.parameters) for _, fit_res in results]
        weights = [int(fit_res.num_examples) for _, fit_res in results]
        client_ids = [
            int(fit_res.metrics.get("client_id", _resolve_proxy_id(proxy, int(self._state.config["num_clients"]))))
            for proxy, fit_res in results
        ]

        is_flower_secagg = str(self._state.config.get("aggregation", "")).lower() == "flower_secagg"
        model_downlink_bytes = 0
        model_uplink_bytes = 0
        outbound_params = parameters_to_ndarrays(self._latest_parameters) if self._latest_parameters is not None else []
        if not isinstance(self.aggregator, SecAggAggregator) or self._phase_transports_model(secagg_phase):
            outbound_param_bytes = sum(arr.nbytes for arr in outbound_params)
            model_downlink_bytes = outbound_param_bytes * len(sampled_results)
            model_uplink_bytes = sum(sum(arr.nbytes for arr in client_update) for client_update in updates)
        flower_secagg_accounting: dict[str, Any] = {}
        if is_flower_secagg:
            masked_uplink_bytes = estimate_masked_model_uplink_bytes(
                outbound_params if outbound_params else updates[0],
                len(results),
            )
            payload_estimate = estimate_protocol_payload_bytes(
                num_clients=int(self._state.config["num_clients"]),
                threshold=int(self._state.config.get("flower_secagg_threshold", 7)),
                active_clients=len(results),
                model_downlink_bytes=model_downlink_bytes,
                masked_model_uplink_bytes=masked_uplink_bytes,
                round_id=server_round,
            )
            model_uplink_bytes = int(masked_uplink_bytes)
            model_comm_cost_bytes = int(payload_estimate.model_bytes)
            flower_secagg_accounting = {
                "flower_secagg_protocol_uplink_bytes": int(payload_estimate.uplink_bytes - payload_estimate.model_bytes + model_downlink_bytes),
                "flower_secagg_protocol_downlink_bytes": int(payload_estimate.downlink_bytes - model_downlink_bytes),
                "flower_secagg_public_key_bytes": int(payload_estimate.public_key_bytes),
                "flower_secagg_peer_kem_envelope_bytes": 0,
                "flower_secagg_encrypted_share_bytes": int(payload_estimate.encrypted_share_bytes),
                "flower_secagg_server_control_bytes": int(payload_estimate.server_control_bytes),
                "flower_secagg_reveal_bytes": int(payload_estimate.reveal_bytes),
                "flower_secagg_serialization_framing_remainder_bytes": int(payload_estimate.serialization_framing_remainder_bytes),
                "flower_secagg_accounting_basis": payload_estimate.measurement_basis,
            }
        else:
            model_comm_cost_bytes = model_downlink_bytes + model_uplink_bytes
        secagg_control_up_bytes = int(
            sum(float(fit_res.metrics.get("secagg_control_uplink_bytes", 0.0)) for _, fit_res in results)
        )
        secagg_control_down_bytes = int(
            sum(float(fit_res.metrics.get("secagg_control_downlink_bytes", 0.0)) for _, fit_res in results)
        )
        secagg_state_up_bytes = int(
            sum(float(fit_res.metrics.get("secagg_state_uplink_bytes", 0.0)) for _, fit_res in results)
        )
        secagg_state_down_bytes = int(
            sum(float(fit_res.metrics.get("secagg_state_downlink_bytes", 0.0)) for _, fit_res in results)
        )
        secagg_client_phase_ms = (
            sum(float(fit_res.metrics.get("secagg_phase_client_ms", 0.0)) for _, fit_res in results)
            / max(len(results), 1)
        )
        logical_round = (
            self.aggregator.logical_round(server_round)
            if isinstance(self.aggregator, SecAggAggregator)
            else server_round
        )
        self._log_server_event(
            f"[aggregate] server_round={server_round:03d} logical_round={logical_round:03d} "
            f"phase={secagg_phase} received={len(results)} sampled={len(sampled_results)} "
            f"dropped={dropped_results} client_ids={client_ids} total_examples={sum(weights)}"
        )
        if is_flower_secagg:
            secagg_control_up_bytes = int(flower_secagg_accounting["flower_secagg_protocol_uplink_bytes"])
            secagg_control_down_bytes = int(flower_secagg_accounting["flower_secagg_protocol_downlink_bytes"])
            secagg_state_up_bytes = 0
            secagg_state_down_bytes = 0
        comm_cost_bytes = (
            model_comm_cost_bytes
            + secagg_control_up_bytes
            + secagg_control_down_bytes
            + secagg_state_up_bytes
            + secagg_state_down_bytes
        )

        context = AggregationContext(
            server_round=server_round,
            client_weights=weights,
            client_ids=client_ids,
        )
        t0 = time.perf_counter()
        aggregated = self.aggregator.aggregate(updates, context)
        aggregation_latency_s = time.perf_counter() - t0
        if aggregated is None:
            if self._latest_parameters is None:
                return None, {}
            aggregated = parameters_to_ndarrays(self._latest_parameters)

        metrics_aggregated: dict[str, Any] = {}
        if self.fit_metrics_aggregation_fn:
            fit_metrics = [(fit_res.num_examples, fit_res.metrics) for _, fit_res in results]
            metrics_aggregated = self.fit_metrics_aggregation_fn(fit_metrics)
        metrics_aggregated["dropped_out_clients"] = float(dropped_results)
        phase_stats = (
            self.aggregator.phase_stats(secagg_phase, len(results))
            if isinstance(self.aggregator, SecAggAggregator)
            else {}
        )

        # Per-client resource metrics collected from fit results
        client_delays = [
            float(fit_res.metrics.get("modeled_phase_time_s", fit_res.metrics.get("simulated_total_delay_s")))
            for _, fit_res in results
            if "modeled_phase_time_s" in fit_res.metrics or "simulated_total_delay_s" in fit_res.metrics
        ]
        client_energies = [
            float(fit_res.metrics["energy_mj"])
            for _, fit_res in results
            if "energy_mj" in fit_res.metrics
        ]
        client_modeled_energies_j = [
            float(fit_res.metrics["modeled_total_energy_j"])
            for _, fit_res in results
            if "modeled_total_energy_j" in fit_res.metrics
        ]
        host_compute_values = [
            float(fit_res.metrics.get("host_phase_compute_s", 0.0) or 0.0)
            for _, fit_res in results
        ]
        host_rss_after_values = [
            float(fit_res.metrics["host_rss_after_mb"])
            for _, fit_res in results
            if "host_rss_after_mb" in fit_res.metrics
        ]
        host_peak_rss_values = [
            float(fit_res.metrics["host_peak_rss_mb"])
            for _, fit_res in results
            if "host_peak_rss_mb" in fit_res.metrics
        ]
        straggler_delay_s = max(client_delays) if client_delays else None
        modeled_phase_time_s = synchronous_phase_time_s(client_delays) if client_delays else None
        total_energy_mj = sum(client_energies) if client_energies else None
        modeled_phase_total_energy_j = sum(client_modeled_energies_j) if client_modeled_energies_j else None

        _skip = {
            "best_val_loss", "simulated_total_delay_s", "simulated_compute_s",
            "simulated_upload_s", "energy_mj", "effective_batch_size", "device_profile",
            "modeled_compute_time_s", "modeled_upload_time_s", "modeled_download_time_s",
            "modeled_phase_time_s", "modeled_round_time_s", "modeled_total_energy_j",
            "modeled_compute_energy_j", "modeled_tx_energy_j", "modeled_rx_energy_j",
            "host_local_training_compute_s", "host_secagg_compute_s", "host_mask_compute_s",
            "host_serialization_s", "host_phase_compute_s", "host_rss_before_mb",
            "host_rss_after_mb", "host_peak_rss_mb", "resource_model_mode", "resource_phase",
            "modeled_compute_reference_source", "modeled_phase_compute_reference_s",
            "device_profile_name", "relative_compute_speed", "nominal_ram_mb",
            "nominal_uplink_kbps", "nominal_downlink_kbps", "downlink_assumed_symmetric",
            "modeled_batch_cap", "memory_feasible", "memory_feasibility_basis",
            "memory_feasibility_compared_mb", "model_parameter_bytes", "gradient_bytes",
            "optimizer_state_bytes", "tensor_storage_estimate_mb", "uplink_bytes",
            "downlink_bytes", "legacy_single_power_model",
        }
        self._state.fit_history.append(
            {
                "round": server_round,
                "logical_round": logical_round,
                "num_clients": len(results),
                "num_sampled_clients": len(sampled_results),
                "num_dropped_clients": dropped_results,
                "secagg_phase": secagg_phase,
                "total_examples": sum(weights),
                "aggregation_latency_s": round(aggregation_latency_s, 6),
                "secagg_client_phase_ms": round(secagg_client_phase_ms, 3) if isinstance(self.aggregator, SecAggAggregator) else None,
                "communication_cost_bytes": comm_cost_bytes,
                "model_communication_bytes": model_comm_cost_bytes,
                "model_uplink_bytes": model_uplink_bytes,
                "model_downlink_bytes": model_downlink_bytes,
                "uplink_bytes": model_uplink_bytes + secagg_control_up_bytes + secagg_state_up_bytes,
                "downlink_bytes": model_downlink_bytes + secagg_control_down_bytes + secagg_state_down_bytes,
                "secagg_protocol_uplink_bytes": secagg_control_up_bytes,
                "secagg_protocol_downlink_bytes": secagg_control_down_bytes,
                "secagg_control_uplink_bytes": secagg_control_up_bytes,
                "secagg_control_downlink_bytes": secagg_control_down_bytes,
                "secagg_state_uplink_bytes": secagg_state_up_bytes,
                "secagg_state_downlink_bytes": secagg_state_down_bytes,
                "straggler_delay_s": round(straggler_delay_s, 4) if straggler_delay_s is not None else None,
                "total_energy_mj": round(total_energy_mj, 2) if total_energy_mj is not None else None,
                "modeled_phase_time_s": round(modeled_phase_time_s, 6) if modeled_phase_time_s is not None else None,
                "modeled_phase_total_energy_j": round(modeled_phase_total_energy_j, 6) if modeled_phase_total_energy_j is not None else None,
                "host_phase_compute_s": round(sum(host_compute_values), 6) if host_compute_values else 0.0,
                "host_rss_after_mb": round(max(host_rss_after_values), 6) if host_rss_after_values else None,
                "host_peak_rss_mb": round(max(host_peak_rss_values), 6) if host_peak_rss_values else None,
                "train_loss": metrics_aggregated.get("best_val_loss"),
                **flower_secagg_accounting,
                **phase_stats,
                **{k: v for k, v in metrics_aggregated.items() if k not in _skip},
            }
        )
        extra_log = ""
        if straggler_delay_s is not None:
            extra_log += f" straggler={straggler_delay_s:.1f}s"
        if total_energy_mj is not None:
            extra_log += f" energy={total_energy_mj/1000:.1f}J"
        print(
            f"[round {server_round:03d}] logical_round={logical_round:03d} phase={secagg_phase} "
            f"agg_latency={aggregation_latency_s*1000:.1f}ms "
            f"client_phase={secagg_client_phase_ms:.1f}ms "
            f"comm_total={comm_cost_bytes/1024:.1f}KB "
            f"model={model_comm_cost_bytes/1024:.1f}KB "
            f"secagg_ctrl={(secagg_control_up_bytes + secagg_control_down_bytes)/1024:.1f}KB "
            f"state_sync={(secagg_state_up_bytes + secagg_state_down_bytes)/1024:.1f}KB"
            + (
                f" survivors={phase_stats.get('secagg_survivor_count')} "
                f"dropouts={phase_stats.get('secagg_dropout_count')}"
                if isinstance(self.aggregator, SecAggAggregator) and phase_stats.get("secagg_survivor_count") is not None
                else ""
            )
            + (
                f" reused_keys={phase_stats.get('secagg_reused_keys')}"
                if isinstance(self.aggregator, SecAggAggregator) and phase_stats.get("secagg_reused_keys") is not None
                else ""
            )
            + (
                " protocol_aborted=1"
                if isinstance(self.aggregator, SecAggAggregator) and phase_stats.get("secagg_protocol_aborted")
                else ""
            )
            + (
                f" sampled={len(sampled_results)} dropped={dropped_results}"
                if dropped_results > 0
                else ""
            )
            + extra_log,
            flush=True,
        )

        out_parameters = ndarrays_to_parameters(aggregated)
        self._latest_parameters = out_parameters
        return out_parameters, metrics_aggregated

    def configure_evaluate(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager,
    ):
        if isinstance(self.aggregator, SecAggAggregator) and not self.aggregator.is_model_update_round(server_round):
            return []
        return super().configure_evaluate(server_round, parameters, client_manager)


def _resolve_proxy_id(proxy: ClientProxy, num_clients: int | None = None) -> int:
    """Extract a stable integer ID from a ClientProxy.

    Mirror the client-side fallback in ``flower_runtime.resolve_client_index``:
    when Flower does not expose an explicit partition ID, simulations identify
    the client partition as ``node_id % num_clients``. Using the raw node ID on
    the server breaks any protocol that needs stable per-client routing across
    phases, such as PQSecAgg.
    """
    partition_id = getattr(proxy, "partition_id", None)
    if partition_id is not None:
        return int(partition_id)
    node_config = getattr(proxy, "node_config", {}) or {}
    for key in ("partition-id", "partition_id", "cid"):
        if key in node_config:
            return int(node_config[key])
    proxy_cid = getattr(proxy, "cid", None)
    if proxy_cid is not None:
        try:
            cid = int(proxy_cid)
            if num_clients is not None:
                if int(num_clients) <= 0:
                    raise ValueError("num_clients must be > 0")
                return cid % int(num_clients)
            return cid
        except (TypeError, ValueError):
            pass
    node_id = int(getattr(proxy, "node_id", 0))
    if num_clients is not None:
        if int(num_clients) <= 0:
            raise ValueError("num_clients must be > 0")
        return node_id % int(num_clients)
    return node_id


def weighted_average_metrics(metrics: list[tuple[int, dict[str, Any]]]) -> dict[str, float]:
    if not metrics:
        return {}
    total_examples = sum(int(num_examples) for num_examples, _ in metrics)
    if total_examples <= 0:
        return {}

    agg: dict[str, float] = {}
    skip_keys = {
        "client_id",
        "secagg_phase",
        "secagg_control_uplink_bytes",
        "secagg_control_downlink_bytes",
        "secagg_state_uplink_bytes",
        "secagg_state_downlink_bytes",
        "secagg_key_reused",
        "secagg_phase_client_ms",
    }
    for key in metrics[0][1].keys():
        # Skip bytes payloads (e.g. scaffold_delta_c) — not meaningful to average
        if key in skip_keys or isinstance(metrics[0][1][key], bytes):
            continue
        try:
            numerator = sum(
                float(metric_dict[key]) * float(num_examples)
                for num_examples, metric_dict in metrics
                if key in metric_dict
            )
            agg[key] = numerator / float(total_examples)
        except (TypeError, ValueError):
            pass
    return agg


def server_fn(context: Context) -> ServerAppComponents:
    state = shared.get_or_prepare_state(shared.resolve_config_path_from_context(context))
    cfg = state.config

    aggregator = build_aggregator(cfg, state=state)

    def evaluate_fn(server_round: int, parameters: list[Any], _config: dict[str, Any]):
        if isinstance(aggregator, SecAggAggregator) and not aggregator.is_model_update_round(server_round):
            return None
        display_round = (
            aggregator.logical_round(server_round)
            if isinstance(aggregator, SecAggAggregator) and server_round > 0
            else server_round
        )
        return shared.evaluate_global_model(server_round=display_round, parameters=parameters, state=state)

    strategy = AggregatingFedAvg(
        aggregator=aggregator,
        state=state,
        fraction_fit=float(cfg["fraction_fit"]),
        fraction_evaluate=float(cfg["fraction_evaluate"]),
        min_fit_clients=int(cfg["num_clients"]),
        min_evaluate_clients=int(cfg["num_clients"]),
        min_available_clients=int(cfg["num_clients"]),
        evaluate_fn=evaluate_fn,
        fit_metrics_aggregation_fn=weighted_average_metrics,
        evaluate_metrics_aggregation_fn=weighted_average_metrics,
    )
    total_rounds = int(cfg["num_rounds"])
    if isinstance(aggregator, SecAggAggregator):
        total_rounds = aggregator.total_server_rounds(total_rounds)
    server_config = ServerConfig(num_rounds=total_rounds)
    return ServerAppComponents(strategy=strategy, config=server_config)


def _build_strategy_and_config(context: Context) -> tuple[shared.PreparedState, Aggregator, AggregatingFedAvg, ServerConfig]:
    state = shared.get_or_prepare_state(shared.resolve_config_path_from_context(context))
    cfg = state.config

    aggregator = build_aggregator(cfg, state=state)

    def evaluate_fn(server_round: int, parameters: list[Any], _config: dict[str, Any]):
        if isinstance(aggregator, SecAggAggregator) and not aggregator.is_model_update_round(server_round):
            return None
        display_round = (
            aggregator.logical_round(server_round)
            if isinstance(aggregator, SecAggAggregator) and server_round > 0
            else server_round
        )
        return shared.evaluate_global_model(server_round=display_round, parameters=parameters, state=state)

    strategy = AggregatingFedAvg(
        aggregator=aggregator,
        state=state,
        fraction_fit=float(cfg["fraction_fit"]),
        fraction_evaluate=float(cfg["fraction_evaluate"]),
        min_fit_clients=int(cfg["num_clients"]),
        min_evaluate_clients=int(cfg["num_clients"]),
        min_available_clients=int(cfg["num_clients"]),
        evaluate_fn=evaluate_fn,
        fit_metrics_aggregation_fn=weighted_average_metrics,
        evaluate_metrics_aggregation_fn=weighted_average_metrics,
    )
    total_rounds = int(cfg["num_rounds"])
    if isinstance(aggregator, SecAggAggregator):
        total_rounds = aggregator.total_server_rounds(total_rounds)
    return state, aggregator, strategy, ServerConfig(num_rounds=total_rounds)


def _flower_secagg_workflow(cfg: dict[str, Any]) -> DefaultWorkflow:
    secagg = SecAggWorkflow(
        reconstruction_threshold=int(cfg.get("flower_secagg_threshold", 7)),
        max_weight=float(cfg.get("flower_secagg_max_weight", 1000.0)),
        clipping_range=float(cfg.get("flower_secagg_clipping_range", 8.0)),
        quantization_range=int(cfg.get("flower_secagg_quantization_range", 4194304)),
        modulus_range=int(cfg.get("flower_secagg_modulus_range", 2147483648)),
    )
    return DefaultWorkflow(fit_workflow=secagg)


app = ServerApp()


@app.main()
def main(grid, context: Context) -> None:
    state, _aggregator, strategy, server_config = _build_strategy_and_config(context)
    if str(state.config.get("aggregation", "")).lower() == "flower_secagg":
        legacy_context = LegacyContext(context, config=server_config, strategy=strategy)
        _flower_secagg_workflow(state.config)(grid, legacy_context)
        return
    start_grid(grid=grid, config=server_config, strategy=strategy)
