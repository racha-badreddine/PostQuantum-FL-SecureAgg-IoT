/**
 * secagg_bridge.h — Python-facing C API for SecAgg.
 *
 * Exposes:
 *   1. Lower-level client/server round handles for real protocol wiring.
 *   2. The older all-in-one simulator kept for compatibility while Python
 *      integration is migrated away from server-side-only simulation.
 *
 * Build:
 *   cmake -B build -DBUILD_PYTHON_BRIDGE=ON
 *   cmake --build build
 *   → build/secagg_bridge.dll  (Windows)
 *   → build/libsecagg_bridge.so (Linux/macOS)
 */

#ifndef SECAGG_BRIDGE_H
#define SECAGG_BRIDGE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* DLL export/import decoration (no-op on non-Windows) */
#if defined(_WIN32) || defined(__CYGWIN__)
  #ifdef SECAGG_BRIDGE_BUILD
    #define SECAGG_API __declspec(dllexport)
  #else
    #define SECAGG_API __declspec(dllimport)
  #endif
#else
  #define SECAGG_API __attribute__((visibility("default")))
#endif

/** Opaque handles used by the bridge. */
typedef struct secagg_client_handle secagg_client_handle_t;
typedef struct secagg_server_handle secagg_server_handle_t;
typedef struct secagg_sim secagg_sim_t;

/**
 * Serialized Shamir share format used by the bridge:
 *   byte 0      : x coordinate
 *   bytes 1..4  : little-endian uint32 secret_len
 *   bytes 5..   : y payload (secret_len bytes)
 */
#define SECAGG_SERIALIZED_SHARE_HEADER_LEN 5

/**
 * secagg_sim_crypto_init — initialize libsodium.
 * Must be called once before any other function.
 * Returns 0 on success, non-zero on failure.
 */
SECAGG_API int secagg_sim_crypto_init(void);

/* Generic ML-DSA helpers used to authenticate server control traffic. */
SECAGG_API int secagg_sign_keygen(
    uint8_t  **sign_pk_out,
    uint32_t  *sign_pk_len_out,
    uint8_t  **sign_sk_out,
    uint32_t  *sign_sk_len_out
);

SECAGG_API int secagg_sign_message(
    const uint8_t *msg,
    uint32_t       msg_len,
    const uint8_t *sign_sk,
    uint32_t       sign_sk_len,
    uint8_t      **sig_out,
    uint32_t      *sig_len_out
);

SECAGG_API int secagg_verify_message(
    const uint8_t *msg,
    uint32_t       msg_len,
    const uint8_t *signature,
    uint32_t       sig_len,
    const uint8_t *sign_pk,
    uint32_t       sign_pk_len
);

/* ── Client handle API ───────────────────────────────────────────── */

SECAGG_API secagg_client_handle_t *secagg_client_new(
    int            client_id,
    int            n_clients,
    uint32_t       update_len,
    const uint8_t *session_id,
    const uint8_t *round_id
);

SECAGG_API void secagg_client_free(secagg_client_handle_t *client);

SECAGG_API int secagg_client_get_public_keys(
    const secagg_client_handle_t *client,
    uint8_t                      *sign_pk_out,
    uint32_t                      sign_pk_cap,
    uint8_t                      *box_pk_out,
    uint32_t                      box_pk_cap
);

SECAGG_API int secagg_client_register_peer_keys(
    secagg_client_handle_t *client,
    int                     peer_id,
    const uint8_t          *sign_pk,
    uint32_t                sign_pk_len,
    const uint8_t          *box_pk,
    uint32_t                box_pk_len
);

SECAGG_API int secagg_client_make_peer_kem_ciphertext(
    secagg_client_handle_t *client,
    int                     peer_id,
    uint8_t               **kem_ct_out,
    uint32_t               *kem_ct_len_out
);

SECAGG_API int secagg_client_make_peer_kem_envelope(
    secagg_client_handle_t *client,
    int                     peer_id,
    uint8_t               **env_out,
    uint32_t               *env_len_out
);

SECAGG_API int secagg_client_accept_peer_kem_ciphertext(
    secagg_client_handle_t *client,
    int                     peer_id,
    const uint8_t          *kem_ct,
    uint32_t                kem_ct_len
);

SECAGG_API int secagg_client_accept_peer_kem_envelope(
    secagg_client_handle_t *client,
    int                     peer_id,
    const uint8_t          *env,
    uint32_t                env_len
);

SECAGG_API int secagg_client_build_shares(secagg_client_handle_t *client);

SECAGG_API int secagg_client_prepare_next_round(
    secagg_client_handle_t *client,
    const uint8_t          *round_id
);

SECAGG_API int secagg_client_export_self_share(
    secagg_client_handle_t *client,
    int                     recipient_id,
    uint8_t               **share_out,
    uint32_t               *share_len_out
);

SECAGG_API int secagg_client_export_encrypted_self_share(
    secagg_client_handle_t *client,
    int                     recipient_id,
    uint8_t               **env_out,
    uint32_t               *env_len_out
);

SECAGG_API int secagg_client_export_recovery_share(
    secagg_client_handle_t *client,
    int                     recipient_id,
    uint8_t               **share_out,
    uint32_t               *share_len_out
);

SECAGG_API int secagg_client_export_encrypted_recovery_share(
    secagg_client_handle_t *client,
    int                     recipient_id,
    uint8_t               **env_out,
    uint32_t               *env_len_out
);

SECAGG_API int secagg_client_install_self_share(
    secagg_client_handle_t *client,
    int                     owner_id,
    const uint8_t          *share_data,
    uint32_t                share_len
);

SECAGG_API int secagg_client_install_encrypted_self_share(
    secagg_client_handle_t *client,
    int                     sender_id,
    const uint8_t          *env,
    uint32_t                env_len
);

SECAGG_API int secagg_client_install_recovery_share(
    secagg_client_handle_t *client,
    int                     owner_id,
    const uint8_t          *share_data,
    uint32_t                share_len
);

SECAGG_API int secagg_client_install_encrypted_recovery_share(
    secagg_client_handle_t *client,
    int                     sender_id,
    const uint8_t          *env,
    uint32_t                env_len
);

SECAGG_API int secagg_client_make_self_reveal_envelope(
    secagg_client_handle_t *client,
    int                     target_id,
    const uint8_t          *server_box_pk,
    uint32_t                server_box_pk_len,
    uint8_t               **env_out,
    uint32_t               *env_len_out
);

SECAGG_API int secagg_client_make_recovery_reveal_envelope(
    secagg_client_handle_t *client,
    int                     target_id,
    const uint8_t          *server_box_pk,
    uint32_t                server_box_pk_len,
    uint8_t               **env_out,
    uint32_t               *env_len_out
);

SECAGG_API int secagg_client_derive_peer_share_key(
    secagg_client_handle_t *client,
    int                     sender_id,
    int                     receiver_id,
    uint8_t                *key_out,
    uint32_t                key_cap
);

SECAGG_API int secagg_client_mask_update(
    secagg_client_handle_t *client,
    float                  *update,
    uint32_t                active_bits
);

SECAGG_API int secagg_client_export_identity(
    const secagg_client_handle_t *client,
    uint8_t                     **identity_out,
    uint32_t                     *identity_len_out
);

SECAGG_API secagg_client_handle_t *secagg_client_new_with_identity(
    int            client_id,
    int            n_clients,
    uint32_t       update_len,
    const uint8_t *session_id,
    const uint8_t *round_id,
    const uint8_t *identity_data,
    uint32_t       identity_len
);

SECAGG_API int secagg_client_export_state(
    const secagg_client_handle_t *client,
    uint8_t                     **state_out,
    uint32_t                     *state_len_out
);

SECAGG_API secagg_client_handle_t *secagg_client_import_state(
    const uint8_t *state_data,
    uint32_t       state_len
);

SECAGG_API void secagg_buffer_free(void *ptr);

/* ── Server handle API ───────────────────────────────────────────── */

SECAGG_API secagg_server_handle_t *secagg_server_new(
    int            n_clients,
    uint32_t       update_len,
    const uint8_t *session_id,
    const uint8_t *round_id
);

SECAGG_API void secagg_server_free(secagg_server_handle_t *server);

SECAGG_API int secagg_server_get_public_key(
    const secagg_server_handle_t *server,
    uint8_t                      *box_pk_out,
    uint32_t                      box_pk_cap
);

SECAGG_API int secagg_server_register_client_keys(
    secagg_server_handle_t *server,
    int                     client_id,
    const uint8_t          *sign_pk,
    uint32_t                sign_pk_len,
    const uint8_t          *box_pk,
    uint32_t                box_pk_len
);

SECAGG_API int secagg_server_accumulate_masked_update(
    secagg_server_handle_t *server,
    const float            *masked_update
);

SECAGG_API int secagg_server_finalize_round(
    secagg_server_handle_t *server,
    const int              *received_ids,
    int                     n_received
);

SECAGG_API int secagg_server_install_self_share(
    secagg_server_handle_t *server,
    int                     target_id,
    const uint8_t          *share_data,
    uint32_t                share_len
);

SECAGG_API int secagg_server_install_recovery_share(
    secagg_server_handle_t *server,
    int                     target_id,
    const uint8_t          *share_data,
    uint32_t                share_len
);

SECAGG_API int secagg_server_accept_self_reveal_envelope(
    secagg_server_handle_t *server,
    const uint8_t          *env,
    uint32_t                env_len
);

SECAGG_API int secagg_server_accept_recovery_reveal_envelope(
    secagg_server_handle_t *server,
    const uint8_t          *env,
    uint32_t                env_len
);

SECAGG_API int secagg_server_recover_aggregate(
    secagg_server_handle_t *server,
    float                  *result_out
);

/**
 * secagg_sim_new — allocate a new simulation context.
 *
 * @param n_clients   Number of FL clients (≤ SECAGG_MAX_CLIENTS = 10).
 * @param update_len  Total number of float32 model parameters.
 * @param round_id    Exactly 16 bytes identifying this FL round.
 * @return            Pointer to the context, or NULL on failure.
 *                    Call secagg_sim_last_error() for details.
 */
SECAGG_API secagg_sim_t *secagg_sim_new(
    int            n_clients,
    uint32_t       update_len,
    const uint8_t *round_id
);

/**
 * secagg_sim_free — release all resources held by the context.
 */
SECAGG_API void secagg_sim_free(secagg_sim_t *sim);

/**
 * secagg_sim_setup — run the full key-exchange protocol.
 *
 * Performs in order:
 *   1. ML-DSA + ML-KEM keygen for all clients and the server
 *   2. Server registers all client public keys
 *   3. Each client registers all peer public keys
 *   4. Pairwise ML-KEM secret establishment (i < j: i initiates)
 *   5. Shamir share generation and "virtual delivery" between clients
 *
 * Must be called once after secagg_sim_new() and before
 * secagg_sim_set_participants() / secagg_sim_process_update().
 *
 * Returns 0 on success, non-zero on failure.
 */
SECAGG_API int secagg_sim_setup(secagg_sim_t *sim);

/**
 * secagg_sim_set_participants — declare which clients will submit updates.
 *
 * Must be called after setup() and before the first process_update().
 * Determines active_bits used in client_round_mask_update().
 *
 * @param received_ids  Array of n_received client IDs (0-based).
 * @param n_received    Length of received_ids.
 * Returns 0 on success.
 */
SECAGG_API int secagg_sim_set_participants(
    secagg_sim_t *sim,
    const int    *received_ids,
    int           n_received
);

/**
 * secagg_sim_process_update — mask one client's update and feed it into
 * the server accumulator.
 *
 * Applies the SecAgg mask for client_id to update[] in-place (modifying
 * the caller's buffer), then calls server_accept_masked_update().
 * Must be called after set_participants().
 *
 * @param client_id  Integer client index matching the Flower partition-id.
 * @param update     float32 array of length update_len (modified in-place).
 * Returns 0 on success.
 */
SECAGG_API int secagg_sim_process_update(
    secagg_sim_t *sim,
    int           client_id,
    float        *update
);

/**
 * secagg_sim_recover — finalize the round and reconstruct the aggregate.
 *
 * Runs server_finalize_round(), collects self-reveal and recovery-reveal
 * messages from each surviving client (generated from stored round state),
 * and calls server_recover_aggregate().
 *
 * @param result  Output buffer of update_len float32 values.
 *                Receives the SUM of all surviving clients' (unmasked) updates.
 * Returns 0 on success.
 */
SECAGG_API int secagg_sim_recover(secagg_sim_t *sim, float *result);

/**
 * secagg_sim_last_error — return a human-readable description of the last
 * error that occurred in this process (not thread-safe).
 */
SECAGG_API const char *secagg_sim_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* SECAGG_BRIDGE_H */
