/**
 * secagg_bridge.h — Python-facing C API for the SecAgg simulation.
 *
 * Provides an opaque handle that encapsulates the full SecAgg+ protocol
 * (ML-KEM-768 key exchange, ML-DSA-65 signatures, Shamir sharing, masking,
 * and server-side recovery) in a simulation where all parties run server-side.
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

/** Opaque simulation handle — one per FL round. */
typedef struct secagg_sim secagg_sim_t;

/**
 * secagg_sim_crypto_init — initialize libsodium.
 * Must be called once before any other function.
 * Returns 0 on success, non-zero on failure.
 */
SECAGG_API int secagg_sim_crypto_init(void);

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
