from __future__ import annotations

import argparse
import json
import sys
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src import shared
from src.device_profiles import PROFILES
from src.flower_runtime import TorchFlowerClient, get_model_parameters
from src.resource_model import memory_feasibility, process_memory_snapshot


def _stats(values: list[float]) -> dict[str, float]:
    return {
        "median_s": float(statistics.median(values)),
        "mean_s": float(statistics.mean(values)),
        "std_s": float(statistics.pstdev(values)),
        "repetitions": float(len(values)),
    }


def _time_call(fn: Callable[[], Any], reps: int) -> dict[str, Any]:
    values: list[float] = []
    last: Any = None
    for _ in range(reps):
        t0 = time.perf_counter()
        last = fn()
        values.append(time.perf_counter() - t0)
    result = _stats(values)
    if isinstance(last, bytes):
        result["last_output_bytes"] = float(len(last))
    return result


def _safe_time_call(fn: Callable[[], Any], reps: int) -> dict[str, Any]:
    try:
        return _time_call(fn, reps)
    except Exception as exc:
        return {"available": False, "reason": repr(exc)}


def isolated_training_reference(
    *,
    config_path: str,
    sample_count: int,
    repetitions: int,
    warmup: int,
    profile_name: str,
) -> dict[str, Any]:
    cfg = shared.normalize_config(shared.load_config(config_path), config_path=config_path)
    input_dim = int(cfg.get("sample_size_auto_feature_hint", 39))
    # Prefer saved paper metadata when available.
    run_log = Path(str(cfg.get("run_log_path", "")))
    if run_log.exists():
        try:
            saved = json.loads(run_log.read_text(encoding="utf-8"))
            input_dim = int(saved.get("prep_stats", {}).get("num_features", input_dim))
            num_classes = int(saved.get("num_classes", 8))
        except Exception:
            num_classes = 8
    else:
        num_classes = 8

    rng = np.random.default_rng(int(cfg.get("training_seed", cfg.get("random_state", 42))))
    x = rng.normal(size=(int(sample_count), input_dim)).astype(np.float32)
    y = np.arange(int(sample_count), dtype=np.int64) % int(num_classes)
    profile = PROFILES[profile_name]

    times: list[float] = []
    rss_before = process_memory_snapshot()
    last_metrics: dict[str, Any] = {}
    for idx in range(int(warmup) + int(repetitions)):
        client = TorchFlowerClient(
            cid=0,
            x_client=x,
            y_client=y,
            input_dim=input_dim,
            num_classes=num_classes,
            config={**cfg, "inject_wallclock_delay": False, "verbose_system_logging": False},
            device_profile=profile,
        )
        params = get_model_parameters(client.model)
        t0 = time.perf_counter()
        _, _, metrics = client.fit(params, {"server_round": 1, "logical_round": 1})
        elapsed = time.perf_counter() - t0
        if idx >= int(warmup):
            times.append(float(metrics.get("host_local_training_compute_s", elapsed)))
        last_metrics = metrics
    rss_after = process_memory_snapshot()

    param_bytes = int(last_metrics.get("model_parameter_bytes", 0))
    return {
        "config_path": str(Path(config_path).resolve()),
        "model_type": cfg["model_type"],
        "sample_count": int(sample_count),
        "input_dim": input_dim,
        "num_classes": num_classes,
        "local_epochs": int(cfg["local_epochs"]),
        "configured_batch_size": int(cfg["batch_size"]),
        "effective_batch_size": int(last_metrics.get("effective_batch_size", cfg["batch_size"])),
        "profile_name": profile.name,
        "warmup": int(warmup),
        **_stats(times),
        "host_client_process_rss_before_mb": rss_before.rss_mb,
        "host_client_process_rss_after_mb": rss_after.rss_mb,
        "model_parameter_bytes": param_bytes,
        "gradient_bytes_estimate": param_bytes,
        "optimizer_state_bytes_estimate": 2 * param_bytes,
        "training_state_bytes_estimate": 4 * param_bytes,
        "memory_feasibility": memory_feasibility(
            nominal_ram_mb=profile.nominal_ram_mb,
            host_rss_mb=rss_after.rss_mb,
            model_parameter_bytes=param_bytes,
            gradient_bytes=param_bytes,
            optimizer_state_bytes=2 * param_bytes,
        ),
    }


def crypto_reference(repetitions: int) -> dict[str, Any]:
    try:
        from SecAgg.python_bindings.secagg_ctypes import (
            SECAGG_BOX_PK_LEN,
            SecAggClientState,
            is_available,
            sign_keygen,
            sign_message,
            verify_message,
        )
    except Exception as exc:
        return {"available": False, "reason": repr(exc)}

    if not is_available():
        return {"available": False, "reason": "SecAgg C bridge unavailable"}

    out: dict[str, Any] = {"available": True, "repetitions": int(repetitions)}
    msg = b"resource-validation-message"
    pk, sk = sign_keygen()
    sig = sign_message(msg, sk)
    out["ml_dsa_keygen"] = _time_call(lambda: sign_keygen(), repetitions)
    out["ml_dsa_sign"] = _time_call(lambda: sign_message(msg, sk), repetitions)
    out["ml_dsa_verify"] = _time_call(lambda: verify_message(msg, sig, pk), repetitions)

    round_id = b"R" * 16
    session_id = b"S" * 32
    a = SecAggClientState(0, 2, 1024, round_id=round_id, session_id=session_id)
    b = SecAggClientState(1, 2, 1024, round_id=round_id, session_id=session_id)
    a_sign, a_box = a.get_public_keys()
    b_sign, b_box = b.get_public_keys()
    a.register_peer_keys(1, b_sign, b_box)
    b.register_peer_keys(0, a_sign, a_box)
    out["ml_kem_keygen_identity"] = _time_call(lambda: SecAggClientState(0, 2, 1024, round_id=round_id, session_id=session_id), repetitions)
    out["ml_kem_encapsulation_envelope"] = _time_call(lambda: a.make_peer_kem_envelope(1), repetitions)
    kem_env = a.make_peer_kem_envelope(1)
    out["ml_kem_decapsulation_envelope"] = _time_call(lambda: b.accept_peer_kem_envelope(0, kem_env), repetitions)

    # Build a fresh 10-client group for threshold-dependent share/mask timings.
    n_clients = 10
    states = [
        SecAggClientState(cid, n_clients, 1024, round_id=round_id, session_id=session_id)
        for cid in range(n_clients)
    ]
    public_keys = [state.get_public_keys() for state in states]
    for cid, state in enumerate(states):
        for peer_id, (peer_sign, peer_box) in enumerate(public_keys):
            if peer_id != cid:
                state.register_peer_keys(peer_id, peer_sign, peer_box)
    for sender in range(n_clients):
        for receiver in range(sender + 1, n_clients):
            states[receiver].accept_peer_kem_envelope(
                sender,
                states[sender].make_peer_kem_envelope(receiver),
            )
    out["shamir_build_shares"] = _time_call(lambda: states[0].build_shares(), 1)
    for state in states:
        try:
            state.build_shares()
        except RuntimeError:
            pass
    self_share = states[0].export_encrypted_self_share(1)
    recovery_share = states[0].export_encrypted_recovery_share(1)
    out["peer_share_encrypt_self_export"] = _safe_time_call(lambda: states[0].export_encrypted_self_share(1), repetitions)
    out["peer_share_decrypt_self_install"] = _safe_time_call(lambda: states[1].install_encrypted_self_share(0, self_share), repetitions)
    out["peer_share_encrypt_recovery_export"] = _safe_time_call(lambda: states[0].export_encrypted_recovery_share(1), repetitions)
    out["peer_share_decrypt_recovery_install"] = _safe_time_call(lambda: states[1].install_encrypted_recovery_share(0, recovery_share), repetitions)
    update = np.ones(1024, dtype=np.float32)
    out["masking_1024_float_update"] = _safe_time_call(lambda: states[0].mask_update(update, (1 << n_clients) - 1), repetitions)

    # Server reveal envelopes use an ML-KEM public key as recipient.
    server_box_pk = bytes(public_keys[0][1][:SECAGG_BOX_PK_LEN])
    out["self_reveal_envelope"] = _safe_time_call(lambda: states[0].make_self_reveal_envelope(0, server_box_pk), repetitions)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate analytical resource-model reference timings")
    parser.add_argument("--config", default="./configs/app_config_secagg.json")
    parser.add_argument("--sample-count", type=int, default=1000)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--profile", default="low", choices=sorted(PROFILES))
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    payload = {
        "isolated_training_reference": isolated_training_reference(
            config_path=args.config,
            sample_count=args.sample_count,
            repetitions=args.repetitions,
            warmup=args.warmup,
            profile_name=args.profile,
        ),
        "crypto_reference": crypto_reference(args.repetitions),
    }
    text = json.dumps(payload, indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
