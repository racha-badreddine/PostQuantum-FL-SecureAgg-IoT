#ifndef SECAGG_MESSAGES_H
#define SECAGG_MESSAGES_H

#include <stdint.h>
#include <stddef.h>
#include <sodium.h>
#include "pq_config.h"
#include "types.h"

typedef enum {
    MSG_MASKED_UPDATE   = 0x01,
    MSG_SELF_REVEAL     = 0x02,
    MSG_RECOVERY_REVEAL = 0x03,
} secagg_msg_type_t;

#define SECAGG_SIGN_PK_LEN SECAGG_PQ_SIG_PK_MAX
#define SECAGG_SIGN_SK_LEN SECAGG_PQ_SIG_SK_MAX
#define SECAGG_SIG_LEN     SECAGG_PQ_SIG_MAX

/*
 * Per-client public identity.
 * sign_pk: Dilithium / ML-DSA public key
 * box_pk : Kyber / ML-KEM public key
 */
typedef struct {
    int     client_id;
    uint8_t sign_pk[SECAGG_SIGN_PK_LEN];
    uint8_t box_pk[SECAGG_BOX_PK_LEN];
} secagg_client_pubkey_t;

/*
 * Encrypted reveal share:
 *   kem_ciphertext  : ML-KEM encapsulation output
 *   nonce           : XChaCha20-Poly1305 nonce
 *   ciphertext      : AEAD-encrypted share payload
 */
typedef struct {
    uint8_t  nonce[SECAGG_BOX_NONCE_LEN];

    uint8_t *kem_ciphertext;
    uint32_t kem_ciphertext_len;

    uint8_t *ciphertext;
    uint32_t ciphertext_len;
} secagg_encrypted_share_t;

typedef struct {
    uint8_t  msg_type;
    secagg_session_id_t session_id;
    secagg_round_id_t round_id;
    int32_t  sender_id;
    uint32_t update_len;
    float   *masked_update;
    uint32_t sig_len;
    uint8_t  signature[SECAGG_SIG_LEN];
} secagg_masked_update_msg_t;

typedef struct {
    uint8_t  msg_type;
    secagg_session_id_t session_id;
    secagg_round_id_t round_id;
    int32_t  sender_id;
    int32_t  target_id;
    secagg_encrypted_share_t enc_share;
    uint32_t sig_len;
    uint8_t  signature[SECAGG_SIG_LEN];
} secagg_self_reveal_msg_t;

typedef struct {
    uint8_t  msg_type;
    secagg_session_id_t session_id;
    secagg_round_id_t round_id;
    int32_t  sender_id;
    int32_t  dropped_client_id;
    secagg_encrypted_share_t enc_share;
    uint32_t sig_len;
    uint8_t  signature[SECAGG_SIG_LEN];
} secagg_recovery_reveal_msg_t;

/* Signable byte string builders */
size_t msg_masked_update_signable(
    const secagg_masked_update_msg_t *msg,
    uint8_t *out, size_t out_cap);

size_t msg_self_reveal_signable(
    const secagg_self_reveal_msg_t *msg,
    uint8_t *out, size_t out_cap);

size_t msg_recovery_reveal_signable(
    const secagg_recovery_reveal_msg_t *msg,
    uint8_t *out, size_t out_cap);

static inline void write_u32le(uint8_t *buf, uint32_t v) {
    buf[0] = (uint8_t)(v);
    buf[1] = (uint8_t)(v >> 8);
    buf[2] = (uint8_t)(v >> 16);
    buf[3] = (uint8_t)(v >> 24);
}

static inline uint32_t read_u32le(const uint8_t *buf) {
    return (uint32_t)buf[0]
         | ((uint32_t)buf[1] << 8)
         | ((uint32_t)buf[2] << 16)
         | ((uint32_t)buf[3] << 24);
}

#endif /* SECAGG_MESSAGES_H */
