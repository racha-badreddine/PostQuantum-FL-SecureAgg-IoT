#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include "masks.h"
#include "crypto_core.h"

static void pairwise_label(char *label, size_t label_len, int client_id, int peer) {
    int lo = (client_id < peer) ? client_id : peer;
    int hi = (client_id < peer) ? peer : client_id;
    snprintf(label, label_len, "pw:%d:%d", lo, hi);
}

static void session_round_salt(const secagg_mask_state_t *s, uint8_t out[SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN]) {
    memcpy(out, s->session_id, SECAGG_SESSION_ID_LEN);
    memcpy(out + SECAGG_SESSION_ID_LEN, s->round_id, SECAGG_ROUND_ID_LEN);
}

static int derive_pairwise_seed(secagg_mask_state_t *s, int peer) {
    if (!(s->pairwise_base_mask & (1u << peer))) {
        memset(s->pairwise_seed[peer], 0, SECAGG_SEED_LEN);
        return SECAGG_OK;
    }

    char label[32];
    pairwise_label(label, sizeof(label), s->client_id, peer);
    uint8_t salt[SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN];
    session_round_salt(s, salt);
    return secagg_kdf_info(
        s->pairwise_seed[peer],
        s->pairwise_base_seed[peer],
        SECAGG_SEED_LEN,
        salt,
        sizeof(salt),
        (const uint8_t *)label,
        strlen(label)
    );
}

int masks_init(secagg_mask_state_t *s, int client_id, int n,
               size_t update_len, const secagg_session_id_t session_id,
               const secagg_round_id_t round_id)
{
    if (!s || !session_id || client_id < 0 || client_id >= n) return SECAGG_ERR_PARAM;
    if (n > SECAGG_MAX_CLIENTS || update_len == 0) return SECAGG_ERR_PARAM;

    memset(s, 0, sizeof(*s));
    s->client_id  = client_id;
    s->n_clients  = n;
    s->update_len = update_len;
    memcpy(s->session_id, session_id, SECAGG_SESSION_ID_LEN);
    memcpy(s->round_id, round_id, SECAGG_ROUND_ID_LEN);
    s->scratch = malloc(update_len * sizeof(float));
    if (!s->scratch) return SECAGG_ERR_MEMORY;
    s->scratch_len = update_len;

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
    static const uint8_t base_salt[SECAGG_ROUND_ID_LEN] = {
        'p','w','-','b','a','s','e','-','v','1',0,0,0,0,0,0
    };
    char label[32];
    pairwise_label(label, sizeof(label), s->client_id, peer);

    int rc = secagg_kdf(
        s->pairwise_base_seed[peer],
        shared_secret,
        SECAGG_SHARED_SECRET_LEN,
        base_salt,
        label
    );
    if (rc != SECAGG_OK) return rc;

    s->pairwise_base_mask |= (1u << peer);
    return derive_pairwise_seed(s, peer);
}

int masks_prepare_round(
    secagg_mask_state_t *s,
    const secagg_round_id_t round_id
) {
    if (!s || !round_id) return SECAGG_ERR_PARAM;

    memcpy(s->round_id, round_id, SECAGG_ROUND_ID_LEN);
    secagg_random_bytes(s->self_seed, SECAGG_SEED_LEN);

    for (int peer = 0; peer < s->n_clients; peer++) {
        if (peer == s->client_id) continue;
        int rc = derive_pairwise_seed(s, peer);
        if (rc != SECAGG_OK) return rc;
    }
    return SECAGG_OK;
}

int masks_apply(secagg_mask_state_t *s, float *update, uint32_t active_bits)
{
    if (!s || !update) return SECAGG_ERR_PARAM;
    size_t len = s->update_len;
    float *tmp = s->scratch;
    if (!tmp || s->scratch_len < len) return SECAGG_ERR_STATE;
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
    if (!s) return;
    if (s->scratch) {
        secagg_secure_zero(s->scratch, s->scratch_len * sizeof(float));
        free(s->scratch);
        s->scratch = NULL;
        s->scratch_len = 0;
    }
    secagg_secure_zero(s, sizeof(*s));
}
