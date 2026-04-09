#include <stdlib.h>
#include <string.h>
#include <sodium.h>
#include "transport.h"
#include "crypto_core.h"
#include "crypto.h"   /* dilithium_* + kyber_* wrappers */

static int derive_transport_key(
    const uint8_t *shared_secret,
    size_t         shared_secret_len,
    uint8_t        key_out[crypto_aead_xchacha20poly1305_ietf_KEYBYTES]
) {
    if (!shared_secret || !key_out || shared_secret_len == 0) {
        return SECAGG_ERR_PARAM;
    }

    static const char label[] = "secagg-transport-aead";
    crypto_generichash_state st;

    if (crypto_generichash_init(&st, NULL, 0,
            crypto_aead_xchacha20poly1305_ietf_KEYBYTES) != 0) {
        return SECAGG_ERR_CRYPTO;
    }

    if (crypto_generichash_update(&st,
            (const unsigned char *)label, sizeof(label) - 1) != 0) {
        return SECAGG_ERR_CRYPTO;
    }

    if (crypto_generichash_update(&st,
            shared_secret, (unsigned long long)shared_secret_len) != 0) {
        return SECAGG_ERR_CRYPTO;
    }

    if (crypto_generichash_final(&st,
            key_out, crypto_aead_xchacha20poly1305_ietf_KEYBYTES) != 0) {
        return SECAGG_ERR_CRYPTO;
    }

    return SECAGG_OK;
}

/* ── Encrypt share with KEM + AEAD ─────────────────────────────── */

int transport_encrypt_share(
    const shamir_share_t         *share,
    const uint8_t                 receiver_box_pk[SECAGG_BOX_PK_LEN],
    const uint8_t                 sender_box_sk[SECAGG_BOX_SK_LEN],
    secagg_encrypted_share_t     *enc
) {
    (void)sender_box_sk; /* kept only to preserve old API shape */

    if (!share || !share->y || !receiver_box_pk || !enc) {
        return SECAGG_ERR_PARAM;
    }

    _Static_assert(
        crypto_aead_xchacha20poly1305_ietf_NPUBBYTES == SECAGG_BOX_NONCE_LEN,
        "SECAGG_BOX_NONCE_LEN must match XChaCha20-Poly1305 nonce size"
    );

    _Static_assert(
        crypto_aead_xchacha20poly1305_ietf_ABYTES == SECAGG_BOX_MAC_LEN,
        "SECAGG_BOX_MAC_LEN must match XChaCha20-Poly1305 tag size"
    );

    memset(enc, 0, sizeof(*enc));

    /* Share plaintext layout:
     * [0]    x
     * [1..4] secret_len (LE)
     * [5..]  y bytes
     */
    size_t pt_len = 1 + 4 + share->secret_len;
    uint8_t *pt = malloc(pt_len);
    if (!pt) return SECAGG_ERR_MEMORY;

    pt[0] = share->x;
    write_u32le(pt + 1, (uint32_t)share->secret_len);
    memcpy(pt + 5, share->y, share->secret_len);

    /* KEM encapsulation */
    size_t kem_pk_len = kyber_public_key_size();
    size_t kem_ct_len = kyber_ciphertext_size();
    size_t ss_len     = kyber_shared_secret_size();

    if (kem_pk_len == 0 || kem_ct_len == 0 || ss_len == 0) {
        secagg_secure_zero(pt, pt_len);
        free(pt);
        return SECAGG_ERR_CRYPTO;
    }

    uint8_t *kem_ct = malloc(kem_ct_len);
    uint8_t *shared_secret = malloc(ss_len);
    if (!kem_ct || !shared_secret) {
        if (kem_ct) free(kem_ct);
        if (shared_secret) free(shared_secret);
        secagg_secure_zero(pt, pt_len);
        free(pt);
        return SECAGG_ERR_MEMORY;
    }

    size_t kem_ct_len_out = kem_ct_len;
    size_t ss_len_out     = ss_len;

    if (kyber_encapsulate(receiver_box_pk, kem_pk_len,
                          kem_ct, &kem_ct_len_out,
                          shared_secret, &ss_len_out) != 0) {
        secagg_secure_zero(shared_secret, ss_len);
        free(shared_secret);
        free(kem_ct);
        secagg_secure_zero(pt, pt_len);
        free(pt);
        return SECAGG_ERR_CRYPTO;
    }

    /* Derive AEAD key from shared secret */
    uint8_t aead_key[crypto_aead_xchacha20poly1305_ietf_KEYBYTES];
    int rc = derive_transport_key(shared_secret, ss_len_out, aead_key);
    secagg_secure_zero(shared_secret, ss_len);
    free(shared_secret);
    if (rc != SECAGG_OK) {
        free(kem_ct);
        secagg_secure_zero(pt, pt_len);
        free(pt);
        return rc;
    }

    /* AEAD encrypt */
    secagg_random_bytes(enc->nonce, SECAGG_BOX_NONCE_LEN);

    size_t ct_cap = pt_len + crypto_aead_xchacha20poly1305_ietf_ABYTES;
    uint8_t *ct = malloc(ct_cap);
    if (!ct) {
        secagg_secure_zero(aead_key, sizeof(aead_key));
        free(kem_ct);
        secagg_secure_zero(pt, pt_len);
        free(pt);
        return SECAGG_ERR_MEMORY;
    }

    unsigned long long ct_len_out = 0;
    if (crypto_aead_xchacha20poly1305_ietf_encrypt(
            ct, &ct_len_out,
            pt, (unsigned long long)pt_len,
            NULL, 0,
            NULL,
            enc->nonce,
            aead_key) != 0) {
        secagg_secure_zero(aead_key, sizeof(aead_key));
        free(ct);
        free(kem_ct);
        secagg_secure_zero(pt, pt_len);
        free(pt);
        return SECAGG_ERR_CRYPTO;
    }

    secagg_secure_zero(aead_key, sizeof(aead_key));
    secagg_secure_zero(pt, pt_len);
    free(pt);

    enc->kem_ciphertext = kem_ct;
    enc->kem_ciphertext_len = (uint32_t)kem_ct_len_out;
    enc->ciphertext = ct;
    enc->ciphertext_len = (uint32_t)ct_len_out;

    return SECAGG_OK;
}

/* ── Decrypt share with KEM + AEAD ─────────────────────────────── */

int transport_decrypt_share(
    const secagg_encrypted_share_t *enc,
    const uint8_t                   sender_box_pk[SECAGG_BOX_PK_LEN],
    const uint8_t                   receiver_box_sk[SECAGG_BOX_SK_LEN],
    shamir_share_t                 *share
) {
    (void)sender_box_pk; /* kept only to preserve old API shape */

    if (!enc || !enc->ciphertext || !enc->kem_ciphertext ||
        !receiver_box_sk || !share) {
        return SECAGG_ERR_PARAM;
    }

    if (enc->ciphertext_len <= SECAGG_BOX_MAC_LEN) {
        return SECAGG_ERR_PARAM;
    }

    size_t kem_sk_len = kyber_secret_key_size();
    size_t expected_ss_len = kyber_shared_secret_size();
    if (kem_sk_len == 0 || expected_ss_len == 0) {
        return SECAGG_ERR_CRYPTO;
    }

    uint8_t *shared_secret = malloc(expected_ss_len);
    if (!shared_secret) return SECAGG_ERR_MEMORY;

    size_t ss_len_out = expected_ss_len;
    if (kyber_decapsulate(enc->kem_ciphertext, (size_t)enc->kem_ciphertext_len,
                          receiver_box_sk, kem_sk_len,
                          shared_secret, &ss_len_out) != 0) {
        secagg_secure_zero(shared_secret, expected_ss_len);
        free(shared_secret);
        return SECAGG_ERR_CRYPTO;
    }

    uint8_t aead_key[crypto_aead_xchacha20poly1305_ietf_KEYBYTES];
    int rc = derive_transport_key(shared_secret, ss_len_out, aead_key);
    secagg_secure_zero(shared_secret, expected_ss_len);
    free(shared_secret);
    if (rc != SECAGG_OK) return rc;

    size_t pt_cap = (size_t)enc->ciphertext_len - SECAGG_BOX_MAC_LEN;
    uint8_t *pt = malloc(pt_cap);
    if (!pt) {
        secagg_secure_zero(aead_key, sizeof(aead_key));
        return SECAGG_ERR_MEMORY;
    }

    unsigned long long pt_len_out = 0;
    if (crypto_aead_xchacha20poly1305_ietf_decrypt(
            pt, &pt_len_out,
            NULL,
            enc->ciphertext, (unsigned long long)enc->ciphertext_len,
            NULL, 0,
            enc->nonce,
            aead_key) != 0) {
        secagg_secure_zero(aead_key, sizeof(aead_key));
        secagg_secure_zero(pt, pt_cap);
        free(pt);
        return SECAGG_ERR_CRYPTO;
    }

    secagg_secure_zero(aead_key, sizeof(aead_key));

    if (pt_len_out < 5) {
        secagg_secure_zero(pt, pt_cap);
        free(pt);
        return SECAGG_ERR_PARAM;
    }

    share->x = pt[0];
    size_t sec_len = read_u32le(pt + 1);

    if (sec_len != share->secret_len || pt_len_out != 1 + 4 + sec_len) {
        secagg_secure_zero(pt, pt_cap);
        free(pt);
        return SECAGG_ERR_PARAM;
    }

    memcpy(share->y, pt + 5, sec_len);

    secagg_secure_zero(pt, pt_cap);
    free(pt);
    return SECAGG_OK;
}

void transport_encrypted_share_free(secagg_encrypted_share_t *enc) {
    if (!enc) return;

    if (enc->kem_ciphertext) {
        secagg_secure_zero(enc->kem_ciphertext, enc->kem_ciphertext_len);
        free(enc->kem_ciphertext);
        enc->kem_ciphertext = NULL;
    }
    enc->kem_ciphertext_len = 0;

    if (enc->ciphertext) {
        secagg_secure_zero(enc->ciphertext, enc->ciphertext_len);
        free(enc->ciphertext);
        enc->ciphertext = NULL;
    }
    enc->ciphertext_len = 0;
}

/* ── Dilithium sign / verify ───────────────────────────────────── */

static size_t pq_sig_pk_len(void) {
    return dilithium_public_key_size();
}

static size_t pq_sig_sk_len(void) {
    return dilithium_secret_key_size();
}

int transport_sign(
    const uint8_t *msg,
    size_t         msg_len,
    const uint8_t  sign_sk[SECAGG_SIGN_SK_LEN],
    uint8_t        sig_out[SECAGG_SIG_LEN],
    size_t        *actual_sig_len
) {
    if (!msg || !sign_sk || !sig_out || !actual_sig_len) return SECAGG_ERR_PARAM;

    size_t sk_len = pq_sig_sk_len();
    if (sk_len == 0 || sk_len > SECAGG_SIGN_SK_LEN) return SECAGG_ERR_CRYPTO;

    *actual_sig_len = SECAGG_SIG_LEN;
    int rc = dilithium_sign(msg, msg_len,
                            sign_sk, sk_len,
                            sig_out, actual_sig_len);
    return (rc == 0) ? SECAGG_OK : SECAGG_ERR_CRYPTO;
}

int transport_verify(
    const uint8_t *msg,
    size_t         msg_len,
    const uint8_t  signature[SECAGG_SIG_LEN],
    size_t         sig_len,
    const uint8_t  sign_pk[SECAGG_SIGN_PK_LEN]
) {
    if (!msg || !signature || !sign_pk) return SECAGG_ERR_PARAM;

    size_t pk_len = pq_sig_pk_len();
    if (pk_len == 0 || pk_len > SECAGG_SIGN_PK_LEN) return SECAGG_ERR_CRYPTO;

    int rc = dilithium_verify(msg, msg_len,
                              signature, sig_len,
                              sign_pk, pk_len);
    return (rc == 0) ? SECAGG_OK : SECAGG_ERR_CRYPTO;
}