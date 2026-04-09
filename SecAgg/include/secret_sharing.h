#ifndef SECAGG_SECRET_SHARING_H
#define SECAGG_SECRET_SHARING_H

#include "types.h"

/*
 * Variable-length Shamir over GF(2^8).
 *
 * A secret of `secret_len` bytes is treated as `secret_len` independent
 * single-byte secrets.  Each byte gets its own degree-(t-1) polynomial.
 * A share is therefore a pair (x, y[0..secret_len-1]).
 *
 * Share layout in memory (shamir_share_t):
 *   .x          : uint8_t x-coordinate, 1..255
 *   .y          : uint8_t[secret_len]
 *   .secret_len : size_t (must match across split/reconstruct)
 *
 * We support two concrete lengths:
 *   SECAGG_SEED_LEN     = 32   (self-mask seed)
 *   SECAGG_RECOVERY_SECRET_LEN = 320   (recovery secret)
 *
 * The caller is responsible for allocating share arrays.
 * Use shamir_share_alloc() / shamir_share_free() for heap allocation.
 */

typedef struct {
    uint8_t  x;
    size_t   secret_len;
    uint8_t *y;   /* heap-allocated, secret_len bytes */
} shamir_share_t;

/* Allocate/free a single share */
shamir_share_t *shamir_share_alloc(size_t secret_len);
void            shamir_share_free(shamir_share_t *share);

/*
 * Split `secret` (secret_len bytes) into n shares with threshold t.
 * shares_out must be an array of n already-allocated shamir_share_t*
 * (via shamir_share_alloc), all with matching secret_len.
 */
int shamir_split(
    const uint8_t   *secret,
    size_t           secret_len,
    int              n,
    int              t,
    shamir_share_t **shares_out   /* array of n pointers */
);

/*
 * Reconstruct secret from at least t shares.
 * secret_out must be pre-allocated (secret_len bytes).
 * Uses only the first t shares from the array.
 */
int shamir_reconstruct(
    shamir_share_t **shares,
    int              count,
    int              t,
    uint8_t         *secret_out,
    size_t           secret_len
);

/* GF(2^8) primitives (exposed for unit tests) */
uint8_t gf256_add(uint8_t a, uint8_t b);
uint8_t gf256_mul(uint8_t a, uint8_t b);
uint8_t gf256_inv(uint8_t a);

#endif /* SECAGG_SECRET_SHARING_H */