#ifndef SECAGG_RECOVERY_H
#define SECAGG_RECOVERY_H

#include "types.h"
#include "secret_sharing.h"

/*
 * Recovery secret encoding for a dropped client d.
 *
 * The recovery secret is a flat byte array of SECAGG_RECOVERY_SECRET_LEN
 * (= SECAGG_MAX_CLIENTS * SECAGG_SEED_LEN = 320) bytes.
 *
 * Layout:
 *   bytes [j * SECAGG_SEED_LEN .. (j+1)*SECAGG_SEED_LEN - 1]
 *   = pairwise_seed[d][j]   for j in 0..MAX_CLIENTS-1, j != d
 *   = zero bytes             for j == d (self-slot, never used)
 *
 * This allows the server, after reconstructing the recovery secret,
 * to re-derive any pairwise mask m_dj for any survivor j.
 *
 * All pairwise seeds stored here are the same seeds that client d
 * derived using secagg_kdf(shared_secret[d][j], round_id, "pairwise").
 * No re-derivation is needed; the seeds are stored directly.
 */

/*
 * Pack pairwise seeds into a recovery secret buffer.
 *
 * pairwise_seeds: array of MAX_CLIENTS seeds; entry [client_id] is ignored.
 * client_id:      the client whose recovery secret is being packed.
 * out:            output buffer, SECAGG_RECOVERY_SECRET_LEN bytes.
 */
int recovery_pack(
    const secagg_seed_t pairwise_seeds[SECAGG_MAX_CLIENTS],
    int                 client_id,
    uint8_t             out[SECAGG_RECOVERY_SECRET_LEN]
);

/*
 * Unpack a recovered recovery secret back into individual pairwise seeds.
 *
 * secret:         input, SECAGG_RECOVERY_SECRET_LEN bytes (reconstructed).
 * client_id:      the dropped client whose secret this is.
 * seeds_out:      output array of MAX_CLIENTS seeds; entry [client_id] = zero.
 */
int recovery_unpack(
    const uint8_t       secret[SECAGG_RECOVERY_SECRET_LEN],
    int                 client_id,
    secagg_seed_t       seeds_out[SECAGG_MAX_CLIENTS]
);

/*
 * Convenience: allocate and split a recovery secret into n shares.
 * Caller must free each share with shamir_share_free().
 *
 * pairwise_seeds: the client's full pairwise seed table.
 * client_id:      the client packing its own recovery secret.
 * n, t:           Shamir parameters.
 * shares_out:     caller-allocated array of n shamir_share_t* (via shamir_share_alloc).
 */
int recovery_split(
    const secagg_seed_t pairwise_seeds[SECAGG_MAX_CLIENTS],
    int                 client_id,
    int                 n,
    int                 t,
    shamir_share_t    **shares_out
);

/*
 * Convenience: reconstruct a recovery secret and unpack pairwise seeds.
 *
 * shares:      array of count shamir_share_t* (with secret_len = RECOVERY_SECRET_LEN).
 * count:       number of shares available.
 * t:           threshold.
 * client_id:   the dropped client.
 * seeds_out:   output, SECAGG_MAX_CLIENTS seeds.
 */
int recovery_reconstruct(
    shamir_share_t    **shares,
    int                 count,
    int                 t,
    int                 client_id,
    secagg_seed_t       seeds_out[SECAGG_MAX_CLIENTS]
);

#endif /* SECAGG_RECOVERY_H */