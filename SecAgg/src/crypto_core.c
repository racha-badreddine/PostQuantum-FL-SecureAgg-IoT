#include <string.h>
#include <stdlib.h>
#include <sodium.h>
#include "crypto_core.h"

static int secagg_hkdf_sha256(
    uint8_t       *out,
    size_t         out_len,
    const uint8_t *ikm,
    size_t         ikm_len,
    const uint8_t *salt,
    size_t         salt_len,
    const uint8_t *info,
    size_t         info_len
) {
    if (!out || out_len == 0 || !ikm || ikm_len == 0) {
        return SECAGG_ERR_PARAM;
    }

    uint8_t prk[crypto_auth_hmacsha256_BYTES];
    uint8_t zero_salt[crypto_auth_hmacsha256_KEYBYTES];
    const uint8_t *extract_salt = salt;
    size_t extract_salt_len = salt_len;

    if (!extract_salt || extract_salt_len == 0) {
        memset(zero_salt, 0, sizeof(zero_salt));
        extract_salt = zero_salt;
        extract_salt_len = sizeof(zero_salt);
    }

    if (extract_salt_len > crypto_auth_hmacsha256_KEYBYTES) {
        crypto_hash_sha256_state salt_hash;
        crypto_hash_sha256_init(&salt_hash);
        crypto_hash_sha256_update(&salt_hash, extract_salt, (unsigned long long)extract_salt_len);
        crypto_hash_sha256_final(&salt_hash, prk);
        memcpy(zero_salt, prk, crypto_auth_hmacsha256_KEYBYTES);
        extract_salt = zero_salt;
        extract_salt_len = crypto_auth_hmacsha256_KEYBYTES;
    }

    if (crypto_auth_hmacsha256_statebytes() == 0) {
        /* Defensive check for unusual libsodium builds. */
        return SECAGG_ERR_CRYPTO;
    }

    crypto_auth_hmacsha256_state extract_state;
    crypto_auth_hmacsha256_init(&extract_state, extract_salt, extract_salt_len);
    crypto_auth_hmacsha256_update(&extract_state, ikm, (unsigned long long)ikm_len);
    crypto_auth_hmacsha256_final(&extract_state, prk);

    size_t hash_len = crypto_auth_hmacsha256_BYTES;
    size_t blocks = (out_len + hash_len - 1) / hash_len;
    if (blocks == 0 || blocks > 255) {
        secagg_secure_zero(prk, sizeof(prk));
        return SECAGG_ERR_PARAM;
    }

    uint8_t t[crypto_auth_hmacsha256_BYTES];
    size_t t_len = 0;
    size_t offset = 0;

    for (size_t block = 1; block <= blocks; ++block) {
        uint8_t counter = (uint8_t)block;
        crypto_auth_hmacsha256_state expand_state;
        crypto_auth_hmacsha256_init(&expand_state, prk, sizeof(prk));
        if (t_len > 0) {
            crypto_auth_hmacsha256_update(&expand_state, t, (unsigned long long)t_len);
        }
        if (info && info_len > 0) {
            crypto_auth_hmacsha256_update(&expand_state, info, (unsigned long long)info_len);
        }
        crypto_auth_hmacsha256_update(&expand_state, &counter, 1);
        crypto_auth_hmacsha256_final(&expand_state, t);

        size_t chunk_len = (out_len - offset < hash_len) ? (out_len - offset) : hash_len;
        memcpy(out + offset, t, chunk_len);
        offset += chunk_len;
        t_len = hash_len;
    }

    secagg_secure_zero(t, sizeof(t));
    secagg_secure_zero(prk, sizeof(prk));
    secagg_secure_zero(zero_salt, sizeof(zero_salt));
    return SECAGG_OK;
}

int secagg_crypto_init(void) {
    return (sodium_init() < 0) ? SECAGG_ERR_CRYPTO : SECAGG_OK;
}

int secagg_kdf(
    uint8_t                  out[SECAGG_SEED_LEN],
    const uint8_t           *key_material,
    size_t                   key_len,
    const secagg_round_id_t  round_id,
    const char              *label
) {
    if (!out || !key_material || key_len == 0 || !round_id || !label)
        return SECAGG_ERR_PARAM;

    return secagg_hkdf_sha256(
        out,
        SECAGG_SEED_LEN,
        key_material,
        key_len,
        round_id,
        SECAGG_ROUND_ID_LEN,
        (const uint8_t *)label,
        strlen(label)
    );
}

int secagg_kdf_info(
    uint8_t        out[SECAGG_SEED_LEN],
    const uint8_t *key_material,
    size_t         key_len,
    const uint8_t *salt,
    size_t         salt_len,
    const uint8_t *info,
    size_t         info_len
) {
    if (!out || !key_material || key_len == 0 || !salt || salt_len == 0 || !info || info_len == 0)
        return SECAGG_ERR_PARAM;
    return secagg_hkdf_sha256(out, SECAGG_SEED_LEN, key_material, key_len, salt, salt_len, info, info_len);
}

int secagg_prg(float *out, const uint8_t seed[SECAGG_SEED_LEN], size_t n_floats) {
    if (!out || !seed || n_floats == 0) return SECAGG_ERR_PARAM;

    /* crypto_stream_KEYBYTES == 32 == SECAGG_SEED_LEN */
    _Static_assert(crypto_stream_KEYBYTES == SECAGG_SEED_LEN,
                   "stream key size mismatch");

    uint8_t nonce[crypto_stream_NONCEBYTES];
    memset(nonce, 0, sizeof(nonce));

    size_t byte_len = n_floats * 4;
    uint8_t *raw = malloc(byte_len);
    if (!raw) return SECAGG_ERR_MEMORY;

    int rc = crypto_stream(raw, byte_len, nonce, seed);
    if (rc != 0) { secagg_secure_zero(raw, byte_len); free(raw); return SECAGG_ERR_CRYPTO; }

    for (size_t i = 0; i < n_floats; i++) {
        int32_t v;
        memcpy(&v, raw + i * 4, 4);
        out[i] = (float)v / (float)INT32_MAX;
    }
    secagg_secure_zero(raw, byte_len);
    free(raw);
    return SECAGG_OK;
}

int secagg_mask_sign(int i, int j) { return (i < j) ? +1 : -1; }

void secagg_random_bytes(uint8_t *buf, size_t n) { randombytes_buf(buf, n); }
void secagg_secure_zero(void *buf, size_t n)      { sodium_memzero(buf, n); }
