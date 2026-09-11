from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
FROZEN_COMMIT = "0b972db93d3739d2eb8e7168e6306dcbc27762a2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_manifest() -> dict[str, Any]:
    manifest_path = ROOT / "results/paper_final/manifest/experiment_manifest.json"
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def derive_lstm_parameter_shapes(input_dim: int, num_classes: int) -> list[tuple[str, tuple[int, ...]]]:
    h1 = 128
    h2 = 64
    head = 32
    return [
        ("input_norm.weight", (input_dim,)),
        ("input_norm.bias", (input_dim,)),
        ("lstm1.weight_ih_l0", (4 * h1, input_dim)),
        ("lstm1.weight_hh_l0", (4 * h1, h1)),
        ("lstm1.bias_ih_l0", (4 * h1,)),
        ("lstm1.bias_hh_l0", (4 * h1,)),
        ("lstm2.weight_ih_l0", (4 * h2, h1)),
        ("lstm2.weight_hh_l0", (4 * h2, h2)),
        ("lstm2.bias_ih_l0", (4 * h2,)),
        ("lstm2.bias_hh_l0", (4 * h2,)),
        ("output_norm.weight", (h2,)),
        ("output_norm.bias", (h2,)),
        ("fc1.weight", (head, h2)),
        ("fc1.bias", (head,)),
        ("fc_out.weight", (num_classes, head)),
        ("fc_out.bias", (num_classes,)),
    ]


def numel(shape: tuple[int, ...]) -> int:
    n = 1
    for dim in shape:
        n *= int(dim)
    return n


def derive_activation_components(batch_size: int, seq_len: int, input_dim: int, num_classes: int) -> list[dict[str, Any]]:
    f32 = 4
    i64 = 8
    h1 = 128
    h2 = 64
    head = 32

    def tensor_row(name: str, shape: tuple[int, ...], classification: str, notes: str) -> dict[str, Any]:
        return {
            "component": name,
            "bytes": numel(shape) * f32,
            "derivation": f"{' x '.join(str(v) for v in shape)} x 4 B",
            "classification": classification,
            "source": "models/lstm.py forward tensor shape",
            "simultaneous_with_training_peak": "framework-dependent",
            "notes": notes,
        }

    rows = [
        {
            "component": "input_batch_tensor_xb",
            "bytes": batch_size * seq_len * input_dim * f32,
            "derivation": f"{batch_size} x {seq_len} x {input_dim} x 4 B",
            "classification": "guaranteed-resident lower bound",
            "source": "utils/model.py TorchLSTMClassifier._build_loader",
            "simultaneous_with_training_peak": "yes",
            "notes": "Input batch is torch.float32 and resident during forward/backward.",
        },
        {
            "component": "target_label_batch_yb",
            "bytes": batch_size * i64,
            "derivation": f"{batch_size} x 8 B",
            "classification": "guaranteed-resident lower bound",
            "source": "utils/model.py TorchLSTMClassifier._build_loader",
            "simultaneous_with_training_peak": "yes",
            "notes": "Target labels are torch.long/int64 and resident for CrossEntropyLoss.",
        },
        tensor_row("input_norm_output", (batch_size, seq_len, input_dim), "exact tensor size", "LayerNorm output; liveness during backward is PyTorch-dependent."),
        tensor_row("lstm1_output", (batch_size, seq_len, h1), "exact tensor size", "Returned LSTM output tensor."),
        tensor_row("lstm1_h_n", (1, batch_size, h1), "exact tensor size", "Returned then discarded via '_'; retention is framework/runtime-dependent."),
        tensor_row("lstm1_c_n", (1, batch_size, h1), "exact tensor size", "Returned then discarded via '_'; retention is framework/runtime-dependent."),
        tensor_row("dropout1_output", (batch_size, seq_len, h1), "exact tensor size", "Dropout output tensor; mask representation is not specified here."),
        tensor_row("lstm2_output", (batch_size, seq_len, h2), "exact tensor size", "Returned LSTM output tensor."),
        tensor_row("lstm2_h_n", (1, batch_size, h2), "exact tensor size", "Returned then discarded via '_'; retention is framework/runtime-dependent."),
        tensor_row("lstm2_c_n", (1, batch_size, h2), "exact tensor size", "Returned then discarded via '_'; retention is framework/runtime-dependent."),
        tensor_row("output_norm_output", (batch_size, seq_len, h2), "exact tensor size", "LayerNorm output; liveness during backward is PyTorch-dependent."),
        tensor_row("dropout2_output", (batch_size, seq_len, h2), "exact tensor size", "Dropout output tensor; mask representation is not specified here."),
        tensor_row("last_timestep_view", (batch_size, h2), "exact logical tensor size", "May be a view rather than new storage."),
        tensor_row("fc1_relu_output", (batch_size, head), "exact tensor size", "Dense hidden activation after ReLU."),
        tensor_row("logits", (batch_size, num_classes), "exact tensor size", "CrossEntropyLoss input."),
    ]
    return rows


def derive_crypto_components(update_len: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    n = 10
    seed = 32
    session = 32
    round_id = 16
    sign_pk = 1952
    sign_sk = 4032
    sig = 3309
    kem_pk = 1184
    kem_sk = 2400
    kem_ct = 1088
    nonce = 24
    mac = 16
    share_header = 5
    self_secret = seed
    recovery_secret = n * seed
    identity = 4 + sign_pk + sign_sk + kem_pk + kem_sk
    peer_key_slot = 4 + sign_pk + kem_pk
    serialized_share_field_empty = 1
    serialized_self_share_field = 1 + 4 + share_header + self_secret
    serialized_recovery_share_field = 1 + 4 + share_header + recovery_secret
    state_no_shares = (
        4 + 4 + 4 + 4 + session + round_id
        + sign_pk + sign_sk + kem_pk + kem_sk
        + n * peer_key_slot
        + 4
        + 4 + 4 + 4 + seed
        + n * seed
        + 4
        + n * seed
        + session + round_id
        + 4 + 4
        + n * serialized_share_field_empty
        + n * serialized_share_field_empty
    )
    state_with_built_shares = state_no_shares - (2 * n * serialized_share_field_empty) + n * serialized_self_share_field + n * serialized_recovery_share_field

    def row(component: str, bytes_: int, derivation: str, classification: str, source: str, simultaneous: str, notes: str) -> dict[str, Any]:
        return {
            "component": component,
            "bytes": bytes_,
            "derivation": derivation,
            "classification": classification,
            "source": source,
            "simultaneous_with_training_peak": simultaneous,
            "notes": notes,
        }

    rows = [
        row("ml_kem_768_public_key", kem_pk, "SECAGG_PQ_KEM_PK_MAX", "exact constant", "SecAgg/include/pq_config.h", "yes for PQSecAgg client identity/state", "One own key plus peer public keys in registered directory."),
        row("ml_kem_768_secret_key", kem_sk, "SECAGG_PQ_KEM_SK_MAX", "exact constant", "SecAgg/include/pq_config.h", "yes for PQSecAgg client identity/state", "One own private KEM key per client."),
        row("ml_kem_768_ciphertext", kem_ct, "SECAGG_PQ_KEM_CT_MAX", "exact constant", "SecAgg/include/pq_config.h", "phase-specific", "Per KEM envelope, not persistent across all phases."),
        row("ml_dsa_65_public_key", sign_pk, "SECAGG_PQ_SIG_PK_MAX", "exact constant", "SecAgg/include/pq_config.h", "yes for PQSecAgg client identity/state", "One own key plus peer public keys in registered directory."),
        row("ml_dsa_65_secret_key", sign_sk, "SECAGG_PQ_SIG_SK_MAX", "exact constant", "SecAgg/include/pq_config.h", "yes for PQSecAgg client identity/state", "One own private signing key per client."),
        row("ml_dsa_65_signature", sig, "SECAGG_PQ_SIG_MAX", "exact constant", "SecAgg/include/pq_config.h", "phase-specific", "Per signed protocol message."),
        row("self_mask_seed", seed, "SECAGG_SEED_LEN", "exact constant", "SecAgg/include/types.h", "yes for PQSecAgg masked_fit", "One per client round state."),
        row("pairwise_base_seed_array", n * seed, f"{n} peers x {seed} B", "exact serialized field size", "SecAgg/include/masks.h", "yes for PQSecAgg masked_fit", "Array includes unused self slot."),
        row("pairwise_current_seed_array", n * seed, f"{n} peers x {seed} B", "exact serialized field size", "SecAgg/include/masks.h", "yes for PQSecAgg masked_fit", "Array includes unused self slot."),
        row("peer_public_key_directory", n * peer_key_slot, f"{n} x (4 B client_id + {sign_pk} B sign_pk + {kem_pk} B kem_pk)", "exact serialized field size", "SecAgg/python_bridge/secagg_bridge.c", "yes for PQSecAgg client state", "Directory has MAX_CLIENTS slots."),
        row("client_identity_serialized", identity, f"4 B header + {sign_pk}+{sign_sk}+{kem_pk}+{kem_sk}", "exact serialized lower bound", "SecAgg/python_bridge/secagg_bridge.c", "yes as client-local persistent state", "Serialized identity bytes, not C allocator overhead."),
        row("client_state_serialized_no_built_shares", state_no_shares, "SCS3 export formula with empty share fields", "exact serialized lower bound", "SecAgg/python_bridge/secagg_bridge.c", "yes as client-local persistent state", "Serialized state bytes, not C allocator overhead."),
        row("client_state_serialized_with_built_shares", state_with_built_shares, "SCS3 export formula with 10 self + 10 recovery share fields", "exact serialized lower bound", "SecAgg/python_bridge/secagg_bridge.c", "phase-specific/persistent if saved after shares", "Serialized state bytes, not C allocator overhead."),
        row("self_shamir_share_payloads_for_all_recipients", n * self_secret, f"{n} shares x {self_secret} B y-value", "exact payload lower bound", "SecAgg/src/client_round.c", "phase-specific", "Excludes shamir_share_t struct/pointer/allocator overhead."),
        row("recovery_shamir_share_payloads_for_all_recipients", n * recovery_secret, f"{n} shares x {recovery_secret} B y-value", "exact payload lower bound", "SecAgg/src/client_round.c", "phase-specific", "Excludes shamir_share_t struct/pointer/allocator overhead."),
        row("peer_share_transport_key", seed, "SECAGG_SEED_LEN", "exact temporary tensor size", "SecAgg/src/peer_transport.c", "no", "Temporary derived AEAD key; zeroized after use."),
        row("xchacha20_poly1305_nonce", nonce, "crypto_aead_xchacha20poly1305_ietf_NPUBBYTES", "exact constant", "libsodium via SecAgg/include/types.h", "phase-specific", "Per encrypted envelope."),
        row("xchacha20_poly1305_mac", mac, "crypto_aead_xchacha20poly1305_ietf_ABYTES", "exact constant", "libsodium via SecAgg/include/types.h", "phase-specific", "Per encrypted envelope authentication tag."),
        row("masked_update_float32_vector", update_len * 4, f"{update_len} model elements x 4 B", "exact protocol vector size", "SecAgg/src/client_round.c and model layout", "after local training, during masking", "A separate flattened/masked update vector may exist during PQSecAgg masking/serialization."),
    ]
    summary = {
        "identity_serialized_bytes": identity,
        "client_state_serialized_no_built_shares_bytes": state_no_shares,
        "client_state_serialized_with_built_shares_bytes": state_with_built_shares,
        "pq_persistent_serialized_identity_plus_state_no_shares_bytes": identity + state_no_shares,
        "pq_persistent_serialized_identity_plus_state_with_shares_bytes": identity + state_with_built_shares,
    }
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results/resource_reanalysis_v2")
    parser.add_argument("--timestamp", default=None)
    args = parser.parse_args()

    out_dir = ROOT / args.output_dir
    manifest = load_manifest()
    timestamp = args.timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds")

    model_cfg = manifest["model"]
    optimizer_name = str(model_cfg.get("optimizer", "adamw")).lower()
    input_dim = 39
    num_classes = 8
    batch_size = int(model_cfg["batch_size"])
    seq_len = 1
    dtype_bytes = 4
    label_dtype_bytes = 8

    shapes = derive_lstm_parameter_shapes(input_dim, num_classes)
    param_elements = sum(numel(shape) for _, shape in shapes)
    parameter_bytes = param_elements * dtype_bytes
    gradient_bytes = parameter_bytes
    adam_first_moment_bytes = parameter_bytes
    adam_second_moment_bytes = parameter_bytes
    optimizer_state_bytes = adam_first_moment_bytes + adam_second_moment_bytes
    training_state_bytes = parameter_bytes + gradient_bytes + optimizer_state_bytes
    expected_parameter_bytes = int(model_cfg["parameter_count_bytes_expected"])
    if parameter_bytes != expected_parameter_bytes:
        raise RuntimeError(f"Derived parameter bytes {parameter_bytes} != manifest {expected_parameter_bytes}")

    input_batch_bytes = batch_size * seq_len * input_dim * dtype_bytes
    label_batch_bytes = batch_size * label_dtype_bytes
    training_batch_lower_bound = training_state_bytes + input_batch_bytes + label_batch_bytes

    update_len = param_elements
    crypto_rows, crypto_summary = derive_crypto_components(update_len)
    activation_rows = derive_activation_components(batch_size, seq_len, input_dim, num_classes)

    component_rows: list[dict[str, Any]] = [
        {
            "component": "model_parameters",
            "bytes": parameter_bytes,
            "derivation": f"{param_elements} float32 parameter elements x 4 B",
            "classification": "guaranteed-resident lower bound",
            "source": "models/lstm.py parameter shapes; utils/model.py default torch float32 parameters",
            "simultaneous_with_training_peak": "yes",
            "notes": "Independently derived from LSTMTabularNet shapes.",
        },
        {
            "component": "gradients",
            "bytes": gradient_bytes,
            "derivation": f"{param_elements} float32 gradient elements x 4 B",
            "classification": "guaranteed-resident lower bound after backward",
            "source": "utils/model.py loss.backward and optimizer.step",
            "simultaneous_with_training_peak": "yes",
            "notes": "optimizer.zero_grad(set_to_none=True) releases old grads before backward; grads exist after backward.",
        },
        {
            "component": "adam_first_moment",
            "bytes": adam_first_moment_bytes,
            "derivation": f"{param_elements} float32 exp_avg elements x 4 B",
            "classification": "optimizer-state lower bound after first step",
            "source": "utils/model.py torch.optim.Adam/AdamW",
            "simultaneous_with_training_peak": "yes after first optimizer step",
            "notes": f"Frozen manifest uses optimizer='{optimizer_name}'; Adam and AdamW both keep first moment per parameter.",
        },
        {
            "component": "adam_second_moment",
            "bytes": adam_second_moment_bytes,
            "derivation": f"{param_elements} float32 exp_avg_sq elements x 4 B",
            "classification": "optimizer-state lower bound after first step",
            "source": "utils/model.py torch.optim.Adam/AdamW",
            "simultaneous_with_training_peak": "yes after first optimizer step",
            "notes": "Per-parameter scalar step counters are intentionally excluded from the historical byte estimate.",
        },
        {
            "component": "optimizer_state_total",
            "bytes": optimizer_state_bytes,
            "derivation": "adam_first_moment + adam_second_moment",
            "classification": "rollup",
            "source": "derived from optimizer state components",
            "simultaneous_with_training_peak": "yes after first optimizer step",
            "notes": "Equals 2 x model_parameter_bytes.",
        },
        {
            "component": "training_state_lower_bound",
            "bytes": training_state_bytes,
            "derivation": "parameters + gradients + Adam first moment + Adam second moment",
            "classification": "proven lower bound",
            "source": "derived from frozen architecture and optimizer",
            "simultaneous_with_training_peak": "yes after first optimizer step/backward",
            "notes": "This is the frozen paper_final memory table quantity.",
        },
        {
            "component": "training_state_plus_current_batch_lower_bound",
            "bytes": training_batch_lower_bound,
            "derivation": "training_state_lower_bound + input_batch_tensor_xb + target_label_batch_yb",
            "classification": "proven lower bound",
            "source": "derived from frozen architecture and batch dtype",
            "simultaneous_with_training_peak": "yes",
            "notes": "Does not include activations, PyTorch saved backward tensors, full local TensorDataset storage, or native crypto workspace.",
        },
    ]
    component_rows.extend(activation_rows)
    component_rows.extend(crypto_rows)

    memory_csv = ROOT / "results/paper_final/memory/memory_feasibility.csv"
    frozen_memory_rows = list(csv.DictReader(memory_csv.open(newline="", encoding="utf-8")))
    if not frozen_memory_rows:
        raise RuntimeError("Frozen memory feasibility table is empty")
    frozen_training_state = int(frozen_memory_rows[0]["training_state_requirement_bytes"])
    if frozen_training_state != training_state_bytes:
        raise RuntimeError(f"Derived training state {training_state_bytes} != frozen CSV {frozen_training_state}")

    profile_defs = [
        ("ultra_low", 2.0),
        ("low", 512.0),
        ("medium", 2048.0),
    ]
    feasibility_rows = []
    for name, nominal_mb in profile_defs:
        decimal_bytes = int(nominal_mb * 1_000_000)
        binary_bytes = int(nominal_mb * 1024 * 1024)
        lower = training_batch_lower_bound
        if lower > decimal_bytes:
            status = "PROVEN INFEASIBLE"
            interp = "The proven lower bound exceeds nominal decimal RAM before unmeasured activations/runtime workspace."
        else:
            status = "NOT RULED OUT BY LOWER BOUND"
            interp = "The proven lower bound fits nominal decimal RAM, but exact runtime peak remains unmeasured."
        feasibility_rows.append(
            {
                "profile": name,
                "nominal_ram_mb": nominal_mb,
                "nominal_ram_bytes_decimal": decimal_bytes,
                "nominal_ram_bytes_binary_if_relevant": binary_bytes,
                "training_state_lower_bound_bytes": training_state_bytes,
                "additional_known_memory_bytes": input_batch_bytes + label_batch_bytes,
                "combined_proven_lower_bound_bytes": lower,
                "status": status,
                "interpretation": interp,
            }
        )

    input_files = [
        "results/paper_final/FINAL_RESULTS_FREEZE.json",
        "results/paper_final/manifest/experiment_manifest.json",
        "results/paper_final/manifest/source_hashes.json",
        "results/paper_final/manifest/result_provenance.json",
        "results/paper_final/memory/memory_feasibility.csv",
        "results/paper_final/resource/resource_summary.csv",
        "models/lstm.py",
        "utils/model.py",
        "src/flower_runtime.py",
        "src/resource_model.py",
        "SecAgg/include/pq_config.h",
        "SecAgg/include/types.h",
        "SecAgg/include/masks.h",
        "SecAgg/include/client_round.h",
        "SecAgg/include/secret_sharing.h",
        "SecAgg/python_bridge/secagg_bridge.c",
        "SecAgg/src/client_round.c",
        "SecAgg/src/peer_transport.c",
    ]
    input_hashes = {rel: sha256_file(ROOT / rel) for rel in input_files}

    methodology = {
        "frozen_commit": FROZEN_COMMIT,
        "frozen_result_root": "results/paper_final/",
        "generation_timestamp_utc": timestamp,
        "input_file_hashes": input_hashes,
        "script_hash": sha256_file(Path(__file__).resolve()),
        "model_architecture": {
            "model": "LSTMTabularNet",
            "input_dim": input_dim,
            "sequence_length": seq_len,
            "num_classes": num_classes,
            "hidden_1": 128,
            "hidden_2": 64,
            "head_dim": 32,
            "parameter_shapes": [{"name": name, "shape": list(shape), "elements": numel(shape)} for name, shape in shapes],
            "parameter_elements": param_elements,
        },
        "dtype_information": {
            "parameter_dtype": "torch.float32",
            "gradient_dtype": "torch.float32",
            "input_tensor_dtype": "torch.float32",
            "target_label_dtype": "torch.long/int64",
            "optimizer_state_dtype": "torch.float32 for exp_avg and exp_avg_sq",
            "optimizer_name": optimizer_name,
            "sources": [
                "utils/model.py TorchLSTMClassifier._build_loader",
                "utils/model.py TorchMLPClassifier._build_optimizer",
            ],
        },
        "formulas": {
            "parameter_bytes": "sum(parameter_elements) * 4",
            "gradient_bytes": "parameter_bytes",
            "optimizer_state_bytes": "2 * parameter_bytes for Adam exp_avg and exp_avg_sq",
            "training_state_lower_bound": "parameters + gradients + optimizer_state",
            "input_batch_bytes": "batch_size * sequence_length * input_features * 4",
            "label_batch_bytes": "batch_size * 8",
            "combined_proven_lower_bound": "training_state_lower_bound + input_batch_bytes + label_batch_bytes",
        },
        "verified_values": {
            "model_parameter_bytes": parameter_bytes,
            "gradient_bytes": gradient_bytes,
            "optimizer_state_bytes": optimizer_state_bytes,
            "training_state_lower_bound_bytes": training_state_bytes,
            "input_batch_bytes": input_batch_bytes,
            "target_label_batch_bytes": label_batch_bytes,
            "training_state_plus_batch_lower_bound_bytes": training_batch_lower_bound,
            "ultra_low_exceeds_2_000_000_bytes": training_state_bytes > 2_000_000,
            "ultra_low_exceeds_2_mib": training_state_bytes > 2_097_152,
        },
        "crypto_summary": crypto_summary,
        "assumptions": [
            "No model training, inference, Flower simulation, or result regeneration is performed.",
            "Only deterministic lower-bound tensor/storage sizes are reported.",
            "PyTorch allocator overhead, saved backward internals, cuDNN workspaces, and native temporary buffers are excluded unless exact source constants exist.",
            "Host RSS remains a Python/PyTorch/Flower process observation and is not treated as embedded IoT memory.",
        ],
        "excluded_unmeasured_memory_terms": [
            "PyTorch autograd saved-tensor peak and allocator fragmentation",
            "Dropout mask internal representation",
            "LSTM backend workspace/reserve buffers",
            "Native C struct padding, malloc metadata, and temporary crypto workspace",
            "Operating-system, Python interpreter, Ray, and Flower framework overhead",
        ],
    }

    write_csv(
        out_dir / "memory_components.csv",
        component_rows,
        [
            "component",
            "bytes",
            "derivation",
            "classification",
            "source",
            "simultaneous_with_training_peak",
            "notes",
        ],
    )
    write_csv(
        out_dir / "memory_profile_feasibility.csv",
        feasibility_rows,
        [
            "profile",
            "nominal_ram_mb",
            "nominal_ram_bytes_decimal",
            "nominal_ram_bytes_binary_if_relevant",
            "training_state_lower_bound_bytes",
            "additional_known_memory_bytes",
            "combined_proven_lower_bound_bytes",
            "status",
            "interpretation",
        ],
    )
    write_json(out_dir / "memory_methodology.json", methodology)

    output_hashes = {
        rel: sha256_file(out_dir / rel)
        for rel in [
            "memory_components.csv",
            "memory_profile_feasibility.csv",
            "memory_methodology.json",
        ]
    }
    write_json(out_dir / "output_hashes.json", {"outputs": output_hashes})


if __name__ == "__main__":
    main()
