#include <string.h>
#include <stdlib.h>
#include "recovery.h"
#include "crypto_core.h"

int recovery_pack(
    const secagg_seed_t pairwise_seeds[SECAGG_MAX_CLIENTS],
    int                 client_id,
    uint8_t             out[SECAGG_RECOVERY_SECRET_LEN]
) {
    if (!pairwise_seeds || !out) return SECAGG_ERR_PARAM;
    if (client_id < 0 || client_id >= SECAGG_MAX_CLIENTS) return SECAGG_ERR_PARAM;

    memset(out, 0, SECAGG_RECOVERY_SECRET_LEN);
    for (int j = 0; j < SECAGG_MAX_CLIENTS; j++) {
        /* Slot for self is left as zero — never read during recovery */
        if (j == client_id) continue;
        memcpy(out + j * SECAGG_SEED_LEN,
               pairwise_seeds[j],
               SECAGG_SEED_LEN);
    }
    return SECAGG_OK;
}

int recovery_unpack(
    const uint8_t secret[SECAGG_RECOVERY_SECRET_LEN],
    int           client_id,
    secagg_seed_t seeds_out[SECAGG_MAX_CLIENTS]
) {
    if (!secret || !seeds_out) return SECAGG_ERR_PARAM;
    if (client_id < 0 || client_id >= SECAGG_MAX_CLIENTS) return SECAGG_ERR_PARAM;

    for (int j = 0; j < SECAGG_MAX_CLIENTS; j++) {
        if (j == client_id) {
            memset(seeds_out[j], 0, SECAGG_SEED_LEN);
            continue;
        }
        memcpy(seeds_out[j],
               secret + j * SECAGG_SEED_LEN,
               SECAGG_SEED_LEN);
    }
    return SECAGG_OK;
}

int recovery_split(
    const secagg_seed_t pairwise_seeds[SECAGG_MAX_CLIENTS],
    int                 client_id,
    int                 n,
    int                 t,
    shamir_share_t    **shares_out
) {
    if (!pairwise_seeds || !shares_out) return SECAGG_ERR_PARAM;

    uint8_t secret[SECAGG_RECOVERY_SECRET_LEN];
    int rc = recovery_pack(pairwise_seeds, client_id, secret);
    if (rc != SECAGG_OK) return rc;

    rc = shamir_split(secret, SECAGG_RECOVERY_SECRET_LEN, n, t, shares_out);
    secagg_secure_zero(secret, SECAGG_RECOVERY_SECRET_LEN);
    return rc;
}

int recovery_reconstruct(
    shamir_share_t **shares,
    int              count,
    int              t,
    int              client_id,
    secagg_seed_t    seeds_out[SECAGG_MAX_CLIENTS]
) {
    if (!shares || !seeds_out) return SECAGG_ERR_PARAM;

    uint8_t secret[SECAGG_RECOVERY_SECRET_LEN];
    int rc = shamir_reconstruct(shares, count, t, secret, SECAGG_RECOVERY_SECRET_LEN);
    if (rc != SECAGG_OK) {
        secagg_secure_zero(secret, SECAGG_RECOVERY_SECRET_LEN);
        return rc;
    }

    rc = recovery_unpack(secret, client_id, seeds_out);
    secagg_secure_zero(secret, SECAGG_RECOVERY_SECRET_LEN);
    return rc;
}