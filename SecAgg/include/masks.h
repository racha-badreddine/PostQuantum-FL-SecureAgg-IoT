#ifndef SECAGG_MASKS_H
#define SECAGG_MASKS_H

#include "types.h"

typedef struct {
    int    client_id;
    int    n_clients;
    size_t update_len;

    secagg_seed_t self_seed;
    secagg_seed_t pairwise_base_seed[SECAGG_MAX_CLIENTS]; /* [client_id] unused */
    secagg_seed_t pairwise_seed[SECAGG_MAX_CLIENTS]; /* [client_id] unused */
    uint32_t pairwise_base_mask;

    secagg_session_id_t session_id;
    secagg_round_id_t round_id;
    float *scratch;
    size_t scratch_len;
} secagg_mask_state_t;

int  masks_init(secagg_mask_state_t *s, int client_id, int n,
                size_t update_len, const secagg_session_id_t session_id,
                const secagg_round_id_t round_id);

/*
 * Register shared secret and derive pairwise seed immediately.
 * Shared secret is NOT stored after derivation.
 */
int  masks_register_peer_secret(secagg_mask_state_t *s, int peer,
                                 const uint8_t shared_secret[SECAGG_SHARED_SECRET_LEN]);

int  masks_prepare_round(
    secagg_mask_state_t *s,
    const secagg_round_id_t round_id
);

/*
 * Apply masking in-place:
 *   y_i = x_i + b_i + sum_{j active, j!=i} sign(i,j)*m_ij
 *
 * active_bits: bit j set = peer j is active in this round.
 */
int  masks_apply(secagg_mask_state_t *s, float *update, uint32_t active_bits);

/* Expand self-mask seed into a float vector. Caller allocates out[update_len]. */
int  masks_expand_self(const secagg_mask_state_t *s, float *out);

/* Expand pairwise mask with peer j, applying sign. Caller allocates out[update_len]. */
int  masks_expand_pairwise(const secagg_mask_state_t *s, int peer_j, float *out);

void masks_destroy(secagg_mask_state_t *s);

#endif
