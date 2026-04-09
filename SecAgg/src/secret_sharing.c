#include <stdlib.h>
#include <string.h>
#include "secret_sharing.h"
#include "crypto_core.h"

/* ── GF(2^8) — AES field x^8+x^4+x^3+x+1 ──────────────────────── */

uint8_t gf256_add(uint8_t a, uint8_t b) { return a ^ b; }

uint8_t gf256_mul(uint8_t a, uint8_t b) {
    uint8_t p = 0;
    for (int i = 0; i < 8; i++) {
        if (b & 1) p ^= a;
        uint8_t hi = a & 0x80;
        a = (uint8_t)(a << 1);
        if (hi) a ^= 0x1b;
        b >>= 1;
    }
    return p;
}

uint8_t gf256_inv(uint8_t a) {
    /* a^254 via square-and-multiply */
    if (a == 0) return 0;
    uint8_t r = 1, base = a;
    for (int exp = 254; exp > 0; exp >>= 1) {
        if (exp & 1) r = gf256_mul(r, base);
        base = gf256_mul(base, base);
    }
    return r;
}

/* ── Share alloc/free ────────────────────────────────────────────── */

shamir_share_t *shamir_share_alloc(size_t secret_len) {
    if (secret_len == 0) return NULL;
    shamir_share_t *s = malloc(sizeof(shamir_share_t));
    if (!s) return NULL;
    s->y = malloc(secret_len);
    if (!s->y) { free(s); return NULL; }
    s->x = 0;
    s->secret_len = secret_len;
    return s;
}

void shamir_share_free(shamir_share_t *share) {
    if (!share) return;
    if (share->y) {
        secagg_secure_zero(share->y, share->secret_len);
        free(share->y);
    }
    secagg_secure_zero(share, sizeof(*share));
    free(share);
}

/* ── Polynomial evaluation over GF(2^8), Horner's method ────────── */

static uint8_t poly_eval(const uint8_t *coeffs, int t, uint8_t x) {
    uint8_t r = 0;
    for (int i = t - 1; i >= 0; i--)
        r = gf256_add(gf256_mul(r, x), coeffs[i]);
    return r;
}

/* ── Split ───────────────────────────────────────────────────────── */

int shamir_split(
    const uint8_t   *secret,
    size_t           secret_len,
    int              n,
    int              t,
    shamir_share_t **shares_out
) {
    if (!secret || !shares_out || secret_len == 0) return SECAGG_ERR_PARAM;
    if (t < 1 || n < t || n > 255)                 return SECAGG_ERR_PARAM;

    /* Validate all output share structs */
    for (int i = 0; i < n; i++) {
        if (!shares_out[i] || !shares_out[i]->y) return SECAGG_ERR_PARAM;
        if (shares_out[i]->secret_len != secret_len) return SECAGG_ERR_PARAM;
    }

    /* Coefficients buffer: t bytes (one per polynomial degree) */
    uint8_t *coeffs = malloc((size_t)t);
    if (!coeffs) return SECAGG_ERR_MEMORY;

    for (size_t b = 0; b < secret_len; b++) {
        coeffs[0] = secret[b];              /* constant term = secret byte */
        secagg_random_bytes(&coeffs[1], (size_t)(t - 1));

        for (int i = 0; i < n; i++) {
            shares_out[i]->x    = (uint8_t)(i + 1);
            shares_out[i]->y[b] = poly_eval(coeffs, t, (uint8_t)(i + 1));
        }
    }

    secagg_secure_zero(coeffs, (size_t)t);
    free(coeffs);
    return SECAGG_OK;
}

/* ── Reconstruct — Lagrange at x=0 ──────────────────────────────── */

int shamir_reconstruct(
    shamir_share_t **shares,
    int              count,
    int              t,
    uint8_t         *secret_out,
    size_t           secret_len
) {
    if (!shares || !secret_out || secret_len == 0) return SECAGG_ERR_PARAM;
    if (count < t)                                  return SECAGG_ERR_THRESHOLD;

    for (int i = 0; i < t; i++) {
        if (!shares[i] || !shares[i]->y)            return SECAGG_ERR_PARAM;
        if (shares[i]->secret_len != secret_len)    return SECAGG_ERR_PARAM;
    }

    for (size_t b = 0; b < secret_len; b++) {
        uint8_t result = 0;
        for (int i = 0; i < t; i++) {
            uint8_t num = 1, den = 1;
            for (int j = 0; j < t; j++) {
                if (i == j) continue;
                /* Lagrange basis at 0: Π x_j / (x_i XOR x_j) */
                num = gf256_mul(num, shares[j]->x);
                den = gf256_mul(den, gf256_add(shares[i]->x, shares[j]->x));
            }
            uint8_t basis = gf256_mul(num, gf256_inv(den));
            result = gf256_add(result, gf256_mul(shares[i]->y[b], basis));
        }
        secret_out[b] = result;
    }
    return SECAGG_OK;
}