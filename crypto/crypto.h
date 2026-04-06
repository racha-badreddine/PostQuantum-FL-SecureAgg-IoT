#ifndef PQ_CRYPTO_H
#define PQ_CRYPTO_H

#include <stddef.h>
#include <stdint.h>

#include <oqs/oqs.h>


#ifndef PQ_KEM_ALG
#define PQ_KEM_ALG OQS_KEM_alg_kyber_768
#endif

#ifndef PQ_SIG_ALG
#define PQ_SIG_ALG OQS_SIG_alg_dilithium_3
#endif

int kyber_generate_keypair(uint8_t *public_key, size_t *public_key_len, uint8_t *secret_key, size_t *secret_key_len);
int kyber_encapsulate(const uint8_t *public_key, size_t public_key_len, uint8_t *ciphertext, size_t *ciphertext_len, uint8_t *shared_secret, size_t *shared_secret_len);
int kyber_decapsulate(const uint8_t *ciphertext, size_t ciphertext_len, const uint8_t *secret_key, size_t secret_key_len, uint8_t *shared_secret, size_t *shared_secret_len);

size_t kyber_public_key_size(void);
size_t kyber_secret_key_size(void);
size_t kyber_ciphertext_size(void);
size_t kyber_shared_secret_size(void);

int dilithium_generate_keypair(uint8_t *public_key, size_t *public_key_len, uint8_t *secret_key, size_t *secret_key_len);
int dilithium_sign(const uint8_t *message, size_t message_len, const uint8_t *secret_key, size_t secret_key_len, uint8_t *signature, size_t *signature_len);
int dilithium_verify(const uint8_t *message, size_t message_len, const uint8_t *signature, size_t signature_len, const uint8_t *public_key, size_t public_key_len);

size_t dilithium_public_key_size(void);
size_t dilithium_secret_key_size(void);
size_t dilithium_max_signature_size(void);

#endif /* PQ_CRYPTO_H */
