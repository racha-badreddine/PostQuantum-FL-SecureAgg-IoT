#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include "masks.h"
#include "crypto_core.h"

int masks_init(secagg_mask_state_t *s, int client_id, int n,
               size_t update_len, const secagg_round_id_t round_id)
{
    if (!s || client_id < 0 || client_id >= n) return SECAGG_ERR_PARAM;
    if (n > SECAGG_MAX_CLIENTS || update_len == 0) return SECAGG_ERR_PARAM;

    memset(s, 0, sizeof(*s));
    s->client_id  = client_id;
    s->n_clients  = n;
    s->update_len = update_len;
    memcpy(s->round_id, round_id, SECAGG_ROUND_ID_LEN);

    secagg_random_bytes(s->self_seed, SECAGG_SEED_LEN);
    return SECAGG_OK;
}

int masks_register_peer_secret(secagg_mask_state_t *s, int peer,
                                const uint8_t shared_secret[SECAGG_SHARED_SECRET_LEN])
{
    if (!s || !shared_secret) return SECAGG_ERR_PARAM;
    if (peer < 0 || peer >= s->n_clients || peer == s->client_id)
        return SECAGG_ERR_PARAM;

    /*
     * Derive pairwise seed directly and discard the shared secret.
     * Label includes both client IDs to guarantee uniqueness and
     * symmetry: client i and client j derive the SAME seed because
     * they hold the SAME shared secret and use the SAME label.
     *
     * Label format: "pw:LO:HI" where LO=min(i,j), HI=max(i,j).
     * This ensures seed is identical on both sides without storing
     * the shared secret.
     */
    char label[32];
    int lo = (s->client_id < peer) ? s->client_id : peer;
    int hi = (s->client_id < peer) ? peer : s->client_id;
    snprintf(label, sizeof(label), "pw:%d:%d", lo, hi);

    int rc = secagg_kdf(s->pairwise_seed[peer],
                        shared_secret, SECAGG_SHARED_SECRET_LEN,
                        s->round_id, label);
    return rc;
}

int masks_apply(secagg_mask_state_t *s, float *update, uint32_t active_bits)
{
    if (!s || !update) return SECAGG_ERR_PARAM;
    size_t len = s->update_len;

    float *tmp = malloc(len * sizeof(float));
    if (!tmp) return SECAGG_ERR_MEMORY;
    int rc;

    /* Self-mask */
    rc = secagg_prg(tmp, s->self_seed, len);
    if (rc != SECAGG_OK) goto done;
    for (size_t k = 0; k < len; k++) update[k] += tmp[k];

    /* Pairwise masks */
    for (int j = 0; j < s->n_clients; j++) {
        if (j == s->client_id) continue;
        if (!(active_bits & (1u << j))) continue;

        rc = secagg_prg(tmp, s->pairwise_seed[j], len);
        if (rc != SECAGG_OK) goto done;
        int sign = secagg_mask_sign(s->client_id, j);
        for (size_t k = 0; k < len; k++)
            update[k] += (float)sign * tmp[k];
    }
    rc = SECAGG_OK;

done:
    secagg_secure_zero(tmp, len * sizeof(float));
    free(tmp);
    return rc;
}

int masks_expand_self(const secagg_mask_state_t *s, float *out)
{
    if (!s || !out) return SECAGG_ERR_PARAM;
    return secagg_prg(out, s->self_seed, s->update_len);
}

int masks_expand_pairwise(const secagg_mask_state_t *s, int peer_j, float *out)
{
    if (!s || !out) return SECAGG_ERR_PARAM;
    if (peer_j < 0 || peer_j >= s->n_clients || peer_j == s->client_id)
        return SECAGG_ERR_PARAM;

    int rc = secagg_prg(out, s->pairwise_seed[peer_j], s->update_len);
    if (rc != SECAGG_OK) return rc;
    if (secagg_mask_sign(s->client_id, peer_j) == -1)
        for (size_t k = 0; k < s->update_len; k++) out[k] = -out[k];
    return SECAGG_OK;
}

void masks_destroy(secagg_mask_state_t *s) {
    if (s) secagg_secure_zero(s, sizeof(*s));
}