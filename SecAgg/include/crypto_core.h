#ifndef SECAGG_CRYPTO_CORE_H
#define SECAGG_CRYPTO_CORE_H

#include "types.h"

int  secagg_crypto_init(void);

/*
 * KDF: HKDF-SHA-256 with:
 *   salt = round_id
 *   ikm  = key_material
 *   info = context_label
 *
 * out: SECAGG_SEED_LEN bytes
 */
int secagg_kdf(
    uint8_t                  out[SECAGG_SEED_LEN],
    const uint8_t           *key_material,
    size_t                   key_len,
    const secagg_round_id_t  round_id,
    const char              *label
);

int secagg_kdf_info(
    uint8_t                  out[SECAGG_SEED_LEN],
    const uint8_t           *key_material,
    size_t                   key_len,
    const uint8_t           *salt,
    size_t                   salt_len,
    const uint8_t           *info,
    size_t                   info_len
);

/*
 * PRG: XSalsa20 keystream from seed → float array in (-1,1].
 * Nonce = 0 (seed is fresh uniform per use).
 */
int secagg_prg(
    float         *out,
    const uint8_t  seed[SECAGG_SEED_LEN],
    size_t         n_floats
);

/* +1 if i < j, -1 if i > j. Caller must ensure i != j. */
int secagg_mask_sign(int i, int j);

void secagg_random_bytes(uint8_t *buf, size_t n);
void secagg_secure_zero(void *buf, size_t n);

#endif
