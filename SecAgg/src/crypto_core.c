#include <string.h>
#include <stdlib.h>
#include <sodium.h>
#include "crypto_core.h"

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

    size_t label_len = strlen(label);
    size_t msg_len   = SECAGG_ROUND_ID_LEN + label_len;

    uint8_t *msg = malloc(msg_len);
    if (!msg) return SECAGG_ERR_MEMORY;
    memcpy(msg, round_id, SECAGG_ROUND_ID_LEN);
    memcpy(msg + SECAGG_ROUND_ID_LEN, label, label_len);

    /* Clamp key length to BLAKE2b limits [16,64] */
    size_t kl = key_len;
    if (kl > crypto_generichash_KEYBYTES_MAX) kl = crypto_generichash_KEYBYTES_MAX;
    if (kl < crypto_generichash_KEYBYTES_MIN) kl = crypto_generichash_KEYBYTES_MIN;

    int rc = crypto_generichash(out, SECAGG_SEED_LEN,
                                msg, msg_len,
                                key_material, kl);
    secagg_secure_zero(msg, msg_len);
    free(msg);
    return (rc == 0) ? SECAGG_OK : SECAGG_ERR_CRYPTO;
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