#include "crypto.h"

static int load_sig(OQS_SIG **sig_out) {
    if (sig_out == NULL) {
        return -1;
    }
    *sig_out = OQS_SIG_new(PQ_SIG_ALG);
    return *sig_out != NULL ? 0 : -1;
}

static int ensure_output_space(size_t provided, size_t required) {
    return provided >= required ? 0 : -1;
}

size_t dilithium_public_key_size(void) {
    OQS_SIG *sig = NULL;
    if (load_sig(&sig) != 0) {
        return 0;
    }
    size_t len = sig->length_public_key;
    OQS_SIG_free(sig);
    return len;
}

size_t dilithium_secret_key_size(void) {
    OQS_SIG *sig = NULL;
    if (load_sig(&sig) != 0) {
        return 0;
    }
    size_t len = sig->length_secret_key;
    OQS_SIG_free(sig);
    return len;
}

size_t dilithium_max_signature_size(void) {
    OQS_SIG *sig = NULL;
    if (load_sig(&sig) != 0) {
        return 0;
    }
    size_t len = sig->length_signature;
    OQS_SIG_free(sig);
    return len;
}

int dilithium_generate_keypair(uint8_t *public_key, size_t *public_key_len,
                               uint8_t *secret_key, size_t *secret_key_len) {
    if (public_key == NULL || secret_key == NULL ||
        public_key_len == NULL || secret_key_len == NULL) {
        return -1;
    }

    OQS_SIG *sig = NULL;
    if (load_sig(&sig) != 0) {
        return -1;
    }

    size_t required_pub = sig->length_public_key;
    size_t required_sec = sig->length_secret_key;

    if (ensure_output_space(*public_key_len, required_pub) != 0 ||
        ensure_output_space(*secret_key_len, required_sec) != 0) {
        *public_key_len = required_pub;
        *secret_key_len = required_sec;
        OQS_SIG_free(sig);
        return -1;
    }

    OQS_STATUS rc = OQS_SIG_keypair(sig, public_key, secret_key);

    *public_key_len = required_pub;
    *secret_key_len = required_sec;

    OQS_SIG_free(sig);
    return rc == OQS_SUCCESS ? 0 : -1;
}

int dilithium_sign(const uint8_t *message, size_t message_len,
                   const uint8_t *secret_key, size_t secret_key_len,
                   uint8_t *signature, size_t *signature_len) {
    if (message == NULL || secret_key == NULL ||
        signature == NULL || signature_len == NULL) {
        return -1;
    }

    OQS_SIG *sig = NULL;
    if (load_sig(&sig) != 0) {
        return -1;
    }

    size_t required_sig = sig->length_signature;

    if (secret_key_len != sig->length_secret_key) {
        OQS_SIG_free(sig);
        return -1;
    }

    if (ensure_output_space(*signature_len, required_sig) != 0) {
        *signature_len = required_sig;
        OQS_SIG_free(sig);
        return -1;
    }

    OQS_STATUS rc = OQS_SIG_sign(sig, signature, signature_len,
                                 message, message_len, secret_key);

    OQS_SIG_free(sig);
    return rc == OQS_SUCCESS ? 0 : -1;
}

int dilithium_verify(const uint8_t *message, size_t message_len,
                     const uint8_t *signature, size_t signature_len,
                     const uint8_t *public_key, size_t public_key_len) {
    if (message == NULL || signature == NULL || public_key == NULL) {
        return -1;
    }

    OQS_SIG *sig = NULL;
    if (load_sig(&sig) != 0) {
        return -1;
    }

    if (public_key_len != sig->length_public_key ||
        signature_len > sig->length_signature) {
        OQS_SIG_free(sig);
        return -1;
    }

    OQS_STATUS rc = OQS_SIG_verify(sig, message, message_len,
                                   signature, signature_len, public_key);

    OQS_SIG_free(sig);
    return rc == OQS_SUCCESS ? 0 : -1;
}