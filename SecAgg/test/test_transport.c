/*
 * Tests for transport layer (current PQ design):
 *   - ML-KEM + AEAD encrypt/decrypt roundtrip
 *   - tampered AEAD ciphertext is rejected
 *   - tampered KEM ciphertext is rejected
 *   - wrong receiver KEM key is rejected
 *   - Dilithium sign/verify roundtrip
 *   - tampered message is rejected
 *   - wrong signing key is rejected
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sodium.h>
#include "transport.h"
#include "secret_sharing.h"
#include "crypto_core.h"
#include "crypto.h"
#include "client_round.h"
#include "server_round.h"

static int test_box_roundtrip(void) {
    uint8_t sender_pk[SECAGG_BOX_PK_LEN], sender_sk[SECAGG_BOX_SK_LEN];
    uint8_t recvr_pk[SECAGG_BOX_PK_LEN],  recvr_sk[SECAGG_BOX_SK_LEN];

    if (client_keygen_box(sender_pk, sender_sk) != SECAGG_OK) {
        printf("FAIL [box_roundtrip] sender keygen\n");
        return -1;
    }
    if (server_keygen_box(recvr_pk, recvr_sk) != SECAGG_OK) {
        printf("FAIL [box_roundtrip] receiver keygen\n");
        return -1;
    }

    shamir_share_t *orig = shamir_share_alloc(SECAGG_SEED_LEN);
    if (!orig) {
        printf("FAIL [box_roundtrip] alloc orig\n");
        return -1;
    }

    orig->x = 3;
    secagg_random_bytes(orig->y, SECAGG_SEED_LEN);

    secagg_encrypted_share_t enc = {0};
    int rc = transport_encrypt_share(orig, recvr_pk, sender_sk, &enc);
    if (rc != SECAGG_OK) {
        printf("FAIL [box_roundtrip] encrypt: %d\n", rc);
        shamir_share_free(orig);
        return -1;
    }

    shamir_share_t *dec = shamir_share_alloc(SECAGG_SEED_LEN);
    if (!dec) {
        printf("FAIL [box_roundtrip] alloc dec\n");
        transport_encrypted_share_free(&enc);
        shamir_share_free(orig);
        return -1;
    }

    rc = transport_decrypt_share(&enc, sender_pk, recvr_sk, dec);
    if (rc != SECAGG_OK) {
        printf("FAIL [box_roundtrip] decrypt: %d\n", rc);
        transport_encrypted_share_free(&enc);
        shamir_share_free(orig);
        shamir_share_free(dec);
        return -1;
    }

    if (dec->x != orig->x || memcmp(dec->y, orig->y, SECAGG_SEED_LEN) != 0) {
        printf("FAIL [box_roundtrip] content mismatch\n");
        transport_encrypted_share_free(&enc);
        shamir_share_free(orig);
        shamir_share_free(dec);
        return -1;
    }

    printf("PASS [box_roundtrip]\n");

    transport_encrypted_share_free(&enc);
    shamir_share_free(orig);
    shamir_share_free(dec);
    return 0;
}

static int test_tampered_ciphertext_rejected(void) {
    uint8_t sender_pk[SECAGG_BOX_PK_LEN], sender_sk[SECAGG_BOX_SK_LEN];
    uint8_t recvr_pk[SECAGG_BOX_PK_LEN],  recvr_sk[SECAGG_BOX_SK_LEN];

    if (client_keygen_box(sender_pk, sender_sk) != SECAGG_OK ||
        server_keygen_box(recvr_pk, recvr_sk) != SECAGG_OK) {
        printf("FAIL [tampered_ciphertext_rejected] keygen\n");
        return -1;
    }

    shamir_share_t *orig = shamir_share_alloc(SECAGG_SEED_LEN);
    if (!orig) return -1;
    orig->x = 1;
    secagg_random_bytes(orig->y, SECAGG_SEED_LEN);

    secagg_encrypted_share_t enc = {0};
    int rc = transport_encrypt_share(orig, recvr_pk, sender_sk, &enc);
    if (rc != SECAGG_OK) {
        printf("FAIL [tampered_ciphertext_rejected] encrypt: %d\n", rc);
        shamir_share_free(orig);
        return -1;
    }

    /* Flip a byte in AEAD ciphertext */
    enc.ciphertext[enc.ciphertext_len / 2] ^= 0xFF;

    shamir_share_t *dec = shamir_share_alloc(SECAGG_SEED_LEN);
    rc = transport_decrypt_share(&enc, sender_pk, recvr_sk, dec);

    if (rc == SECAGG_ERR_CRYPTO) {
        printf("PASS [tampered_ciphertext_rejected]\n");
    } else {
        printf("FAIL [tampered_ciphertext_rejected] expected CRYPTO error, got %d\n", rc);
    }

    transport_encrypted_share_free(&enc);
    shamir_share_free(orig);
    shamir_share_free(dec);
    return (rc == SECAGG_ERR_CRYPTO) ? 0 : -1;
}

static int test_tampered_kem_ciphertext_rejected(void) {
    uint8_t sender_pk[SECAGG_BOX_PK_LEN], sender_sk[SECAGG_BOX_SK_LEN];
    uint8_t recvr_pk[SECAGG_BOX_PK_LEN],  recvr_sk[SECAGG_BOX_SK_LEN];

    if (client_keygen_box(sender_pk, sender_sk) != SECAGG_OK ||
        server_keygen_box(recvr_pk, recvr_sk) != SECAGG_OK) {
        printf("FAIL [tampered_kem_ciphertext_rejected] keygen\n");
        return -1;
    }

    shamir_share_t *orig = shamir_share_alloc(SECAGG_SEED_LEN);
    if (!orig) return -1;
    orig->x = 4;
    secagg_random_bytes(orig->y, SECAGG_SEED_LEN);

    secagg_encrypted_share_t enc = {0};
    int rc = transport_encrypt_share(orig, recvr_pk, sender_sk, &enc);
    if (rc != SECAGG_OK) {
        printf("FAIL [tampered_kem_ciphertext_rejected] encrypt: %d\n", rc);
        shamir_share_free(orig);
        return -1;
    }

    /* Flip a byte in KEM ciphertext */
    enc.kem_ciphertext[enc.kem_ciphertext_len / 2] ^= 0xAA;

    shamir_share_t *dec = shamir_share_alloc(SECAGG_SEED_LEN);
    rc = transport_decrypt_share(&enc, sender_pk, recvr_sk, dec);

    if (rc == SECAGG_ERR_CRYPTO) {
        printf("PASS [tampered_kem_ciphertext_rejected]\n");
    } else {
        printf("FAIL [tampered_kem_ciphertext_rejected] expected CRYPTO error, got %d\n", rc);
    }

    transport_encrypted_share_free(&enc);
    shamir_share_free(orig);
    shamir_share_free(dec);
    return (rc == SECAGG_ERR_CRYPTO) ? 0 : -1;
}

static int test_wrong_key_rejected(void) {
    uint8_t sender_pk[SECAGG_BOX_PK_LEN], sender_sk[SECAGG_BOX_SK_LEN];
    uint8_t recvr_pk[SECAGG_BOX_PK_LEN],  recvr_sk[SECAGG_BOX_SK_LEN];
    uint8_t wrong_pk[SECAGG_BOX_PK_LEN],  wrong_sk[SECAGG_BOX_SK_LEN];

    if (client_keygen_box(sender_pk, sender_sk) != SECAGG_OK ||
        server_keygen_box(recvr_pk, recvr_sk) != SECAGG_OK ||
        server_keygen_box(wrong_pk, wrong_sk) != SECAGG_OK) {
        printf("FAIL [wrong_key_rejected] keygen\n");
        return -1;
    }

    shamir_share_t *orig = shamir_share_alloc(SECAGG_SEED_LEN);
    if (!orig) return -1;
    orig->x = 2;
    secagg_random_bytes(orig->y, SECAGG_SEED_LEN);

    secagg_encrypted_share_t enc = {0};
    int rc = transport_encrypt_share(orig, recvr_pk, sender_sk, &enc);
    if (rc != SECAGG_OK) {
        printf("FAIL [wrong_key_rejected] encrypt: %d\n", rc);
        shamir_share_free(orig);
        return -1;
    }

    shamir_share_t *dec = shamir_share_alloc(SECAGG_SEED_LEN);
    rc = transport_decrypt_share(&enc, sender_pk, wrong_sk, dec);

    if (rc == SECAGG_ERR_CRYPTO) {
        printf("PASS [wrong_key_rejected]\n");
    } else {
        printf("FAIL [wrong_key_rejected] expected CRYPTO error, got %d\n", rc);
    }

    transport_encrypted_share_free(&enc);
    shamir_share_free(orig);
    shamir_share_free(dec);
    return (rc == SECAGG_ERR_CRYPTO) ? 0 : -1;
}

static int test_sign_verify(void) {
    uint8_t pk[SECAGG_SIGN_PK_LEN], sk[SECAGG_SIGN_SK_LEN];
    if (client_keygen_sign(pk, sk) != SECAGG_OK) {
        printf("FAIL [sign_verify] keygen failed\n");
        return -1;
    }

    uint8_t msg[64];
    secagg_random_bytes(msg, sizeof(msg));

    uint8_t sig[SECAGG_SIG_LEN];
    size_t sig_len = 0;

    int rc = transport_sign(msg, sizeof(msg), sk, sig, &sig_len);
    if (rc != SECAGG_OK) {
        printf("FAIL [sign_verify] sign: %d\n", rc);
        return -1;
    }

    rc = transport_verify(msg, sizeof(msg), sig, sig_len, pk);
    if (rc != SECAGG_OK) {
        printf("FAIL [sign_verify] verify: %d\n", rc);
        return -1;
    }

    printf("PASS [sign_verify]\n");
    return 0;
}

static int test_tampered_message_rejected(void) {
    uint8_t pk[SECAGG_SIGN_PK_LEN], sk[SECAGG_SIGN_SK_LEN];
    if (client_keygen_sign(pk, sk) != SECAGG_OK) {
        printf("FAIL [tampered_message_rejected] keygen failed\n");
        return -1;
    }

    uint8_t msg[64];
    secagg_random_bytes(msg, sizeof(msg));

    uint8_t sig[SECAGG_SIG_LEN];
    size_t sig_len = 0;
    transport_sign(msg, sizeof(msg), sk, sig, &sig_len);

    msg[0] ^= 0x01;
    int rc = transport_verify(msg, sizeof(msg), sig, sig_len, pk);

    if (rc == SECAGG_ERR_CRYPTO) {
        printf("PASS [tampered_message_rejected]\n");
    } else {
        printf("FAIL [tampered_message_rejected] expected CRYPTO error, got %d\n", rc);
    }

    return (rc == SECAGG_ERR_CRYPTO) ? 0 : -1;
}

static int test_wrong_signer_rejected(void) {
    uint8_t pk[SECAGG_SIGN_PK_LEN], sk[SECAGG_SIGN_SK_LEN];
    uint8_t wrong_pk[SECAGG_SIGN_PK_LEN], wrong_sk[SECAGG_SIGN_SK_LEN];

    if (client_keygen_sign(pk, sk) != SECAGG_OK ||
        client_keygen_sign(wrong_pk, wrong_sk) != SECAGG_OK) {
        printf("FAIL [wrong_signer_rejected] keygen failed\n");
        return -1;
    }

    uint8_t msg[64];
    secagg_random_bytes(msg, sizeof(msg));

    uint8_t sig[SECAGG_SIG_LEN];
    size_t sig_len = 0;
    transport_sign(msg, sizeof(msg), wrong_sk, sig, &sig_len);

    int rc = transport_verify(msg, sizeof(msg), sig, sig_len, pk);

    if (rc == SECAGG_ERR_CRYPTO) {
        printf("PASS [wrong_signer_rejected]\n");
    } else {
        printf("FAIL [wrong_signer_rejected] expected CRYPTO error, got %d\n", rc);
    }

    return (rc == SECAGG_ERR_CRYPTO) ? 0 : -1;
}

int main(void) {
    if (secagg_crypto_init() != SECAGG_OK) {
        fprintf(stderr, "sodium init failed\n");
        return 1;
    }

    int rc = 0;
    rc |= test_box_roundtrip();
    rc |= test_tampered_ciphertext_rejected();
    rc |= test_tampered_kem_ciphertext_rejected();
    rc |= test_wrong_key_rejected();
    rc |= test_sign_verify();
    rc |= test_tampered_message_rejected();
    rc |= test_wrong_signer_rejected();

    printf("\n%s\n", rc == 0 ? "ALL TRANSPORT TESTS PASSED" : "SOME TRANSPORT TESTS FAILED");
    return rc == 0 ? 0 : 1;
}