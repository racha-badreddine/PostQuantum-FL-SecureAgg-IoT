from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any

import numpy as np
from cryptography.fernet import Fernet
from flwr.supercore.primitives.asymmetric import (
	generate_key_pairs,
	private_key_to_bytes,
	public_key_to_bytes,
)


PROTOCOL_ORIGIN = "Bonawitz et al. CCS 2017"
IMPLEMENTATION = "Flower 1.28 SecAgg"


@dataclass(frozen=True)
class FlowerSecAggPayloadEstimate:
	round: int
	uplink_bytes: int
	downlink_bytes: int
	total_bytes: int
	model_bytes: int
	public_key_bytes: int
	encrypted_share_bytes: int
	server_control_bytes: int
	reveal_bytes: int
	serialization_framing_remainder_bytes: int
	secagg_state_sync_bytes: int
	measurement_basis: str


def metadata() -> dict[str, Any]:
	return {
		"protocol_origin": PROTOCOL_ORIGIN,
		"implementation": IMPLEMENTATION,
		"flower_modules": {
			"server_workflow": "flwr.server.workflow.secure_aggregation.SecAggWorkflow",
			"client_mod": "flwr.client.mod.secure_aggregation.secagg_mod",
			"shared_mod": "flwr.client.mod.secure_aggregation.secaggplus_mod",
		},
		"flower_1_28_primitives": {
			"key_agreement": "ECDH over SECP384R1 via cryptography",
			"kdf": "HKDF-SHA256",
			"share_encryption": "Fernet (AES-128-CBC + HMAC-SHA256)",
			"secret_sharing": "PyCryptodome Shamir",
			"mask_prg": "NumPy RandomState seeded from SHA/HKDF-derived bytes",
			"quantization": "Flower clipping/integer quantization",
		},
	}


def _fernet_ciphertext_len(plaintext_len: int) -> int:
	key = base64.urlsafe_b64encode(b"0" * 32)
	return len(Fernet(key).encrypt(b"x" * plaintext_len))


def _sample_key_lengths() -> tuple[int, int]:
	private_key, public_key = generate_key_pairs()
	return len(private_key_to_bytes(private_key)), len(public_key_to_bytes(public_key))


def _padded_shamir_share_len(secret_len: int) -> int:
	pad_len = 16 - (secret_len % 16)
	padded_len = secret_len + pad_len
	chunks = padded_len // 16
	return chunks * (2 + 16)


def estimate_protocol_payload_bytes(
	*,
	num_clients: int,
	threshold: int,
	active_clients: int,
	model_downlink_bytes: int,
	masked_model_uplink_bytes: int,
	round_id: int,
) -> FlowerSecAggPayloadEstimate:
	"""Estimate Flower SecAgg payload bytes excluding Ray/gRPC framing.

	Flower's built-in workflow does not expose per-stage wire counters to the
	user strategy. These values are therefore computed from Flower 1.28's actual
	message fields and primitive encodings, and are labelled as payload-level
	estimates rather than observed transport traffic.
	"""
	num_clients = int(num_clients)
	active_clients = int(active_clients)
	dropped_clients = max(num_clients - active_clients, 0)
	private_key_len, public_key_len = _sample_key_lengths()
	public_keys_per_client = 2 * public_key_len
	public_key_uplink = num_clients * public_keys_per_client
	public_key_downlink = num_clients * num_clients * public_keys_per_client

	rd_share_len = _padded_shamir_share_len(32)
	sk1_share_len = _padded_shamir_share_len(private_key_len)
	share_plaintext_len = 8 + 8 + 4 + rd_share_len + sk1_share_len
	encrypted_share_len = _fernet_ciphertext_len(share_plaintext_len)
	encrypted_share_count = num_clients * max(num_clients - 1, 0)
	encrypted_share_uplink = encrypted_share_count * encrypted_share_len
	encrypted_share_downlink = encrypted_share_count * encrypted_share_len

	setup_control_down = num_clients * 6 * 8
	share_key_control_down = public_key_downlink
	masked_vector_control_down = encrypted_share_downlink
	unmask_control_down = num_clients * ((active_clients + dropped_clients) * 8)
	server_control_bytes = setup_control_down + share_key_control_down + masked_vector_control_down + unmask_control_down

	reveal_share_len = rd_share_len
	reveal_uplink = active_clients * active_clients * reveal_share_len
	if dropped_clients:
		reveal_uplink += active_clients * dropped_clients * sk1_share_len

	uplink = public_key_uplink + encrypted_share_uplink + int(masked_model_uplink_bytes) + reveal_uplink
	downlink = int(model_downlink_bytes) + server_control_bytes
	total = uplink + downlink
	return FlowerSecAggPayloadEstimate(
		round=int(round_id),
		uplink_bytes=uplink,
		downlink_bytes=downlink,
		total_bytes=total,
		model_bytes=int(model_downlink_bytes) + int(masked_model_uplink_bytes),
		public_key_bytes=public_key_uplink + public_key_downlink,
		encrypted_share_bytes=encrypted_share_uplink + encrypted_share_downlink,
		server_control_bytes=server_control_bytes,
		reveal_bytes=reveal_uplink,
		serialization_framing_remainder_bytes=0,
		secagg_state_sync_bytes=0,
		measurement_basis="payload_estimate_from_flower_1_28_message_fields_excludes_ray_grpc_framing",
	)


def estimate_masked_model_uplink_bytes(parameters: list[np.ndarray], num_clients: int) -> int:
	# Flower uploads one modular integer vector plus a q-ratio scalar per model
	# array. The scalar is represented as an int64 array by factor_combine.
	per_client = sum(int(arr.size + 1) * np.dtype(np.int64).itemsize for arr in parameters)
	return per_client * int(num_clients)
