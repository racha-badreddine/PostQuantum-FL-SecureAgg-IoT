#include "crypto.h"

static int load_kem(OQS_KEM **kem_out) {
    if (kem_out == NULL) {
        return -1;
    }
    *kem_out = OQS_KEM_new(PQ_KEM_ALG);
    return *kem_out != NULL ? 0 : -1;
}

static int ensure_output_space(size_t provided, size_t required) {
    return provided >= required ? 0 : -1;
}

size_t kyber_public_key_size(void) {
    OQS_KEM *kem = NULL;
    if (load_kem(&kem) != 0) {
        return 0;
    }
    size_t len = kem->length_public_key;
    OQS_KEM_free(kem);
    return len;
}

size_t kyber_secret_key_size(void) {
    OQS_KEM *kem = NULL;
    if (load_kem(&kem) != 0) {
        return 0;
    }
    size_t len = kem->length_secret_key;
    OQS_KEM_free(kem);
    return len;
}

size_t kyber_ciphertext_size(void) {
    OQS_KEM *kem = NULL;
    if (load_kem(&kem) != 0) {
        return 0;
    }
    size_t len = kem->length_ciphertext;
    OQS_KEM_free(kem);
    return len;
}

size_t kyber_shared_secret_size(void) {
    OQS_KEM *kem = NULL;
    if (load_kem(&kem) != 0) {
        return 0;
    }
    size_t len = kem->length_shared_secret;
    OQS_KEM_free(kem);
    return len;
}

int kyber_generate_keypair(uint8_t *public_key, size_t *public_key_len, uint8_t *secret_key, size_t *secret_key_len) {
    if (public_key == NULL || secret_key == NULL || public_key_len == NULL || secret_key_len == NULL) {
        return -1;
    }

    OQS_KEM *kem = NULL;
    if (load_kem(&kem) != 0) {
        return -1;
    }

    size_t required_pub = kem->length_public_key;
    size_t required_sec = kem->length_secret_key;

    if (ensure_output_space(*public_key_len, required_pub) != 0 || ensure_output_space(*secret_key_len, required_sec) != 0) {
        *public_key_len = required_pub;
        *secret_key_len = required_sec;
        OQS_KEM_free(kem);
        return -1;
    }

    OQS_STATUS rc = OQS_KEM_keypair(kem, public_key, secret_key);

    *public_key_len = required_pub;
    *secret_key_len = required_sec;

    OQS_KEM_free(kem);
    return rc == OQS_SUCCESS ? 0 : -1;
}

int kyber_encapsulate(const uint8_t *public_key, size_t public_key_len, uint8_t *ciphertext, size_t *ciphertext_len, uint8_t *shared_secret, size_t *shared_secret_len) {
    if (public_key == NULL || ciphertext == NULL || shared_secret == NULL || ciphertext_len == NULL || shared_secret_len == NULL) {
        return -1;
    }

    OQS_KEM *kem = NULL;
    if (load_kem(&kem) != 0) {
        return -1;
    }

    size_t required_ct = kem->length_ciphertext;
    size_t required_ss = kem->length_shared_secret;

    if (public_key_len != kem->length_public_key) {
        OQS_KEM_free(kem);
        return -1;
    }

    if (ensure_output_space(*ciphertext_len, required_ct) != 0 || ensure_output_space(*shared_secret_len, required_ss) != 0) {
        *ciphertext_len = required_ct;
        *shared_secret_len = required_ss;
        OQS_KEM_free(kem);
        return -1;
    }

    OQS_STATUS rc = OQS_KEM_encaps(kem, ciphertext, shared_secret, public_key);

    *ciphertext_len = required_ct;
    *shared_secret_len = required_ss;

    OQS_KEM_free(kem);
    return rc == OQS_SUCCESS ? 0 : -1;
}

int kyber_decapsulate(const uint8_t *ciphertext, size_t ciphertext_len, const uint8_t *secret_key, size_t secret_key_len, uint8_t *shared_secret, size_t *shared_secret_len) {
    if (ciphertext == NULL || secret_key == NULL || shared_secret == NULL || shared_secret_len == NULL) {
        return -1;
    }

    OQS_KEM *kem = NULL;
    if (load_kem(&kem) != 0) {
        return -1;
    }

    size_t required_ct = kem->length_ciphertext;
    size_t required_ss = kem->length_shared_secret;

    if (ciphertext_len != required_ct || secret_key_len != kem->length_secret_key) {
        OQS_KEM_free(kem);
        return -1;
    }

    if (ensure_output_space(*shared_secret_len, required_ss) != 0) {
        *shared_secret_len = required_ss;
        OQS_KEM_free(kem);
        return -1;
    }

    OQS_STATUS rc = OQS_KEM_decaps(kem, shared_secret, ciphertext, secret_key);

    *shared_secret_len = required_ss;

    OQS_KEM_free(kem);
    return rc == OQS_SUCCESS ? 0 : -1;
}
