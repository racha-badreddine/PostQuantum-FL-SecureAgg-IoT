#ifndef SECAGG_TRANSPORT_H
#define SECAGG_TRANSPORT_H

#include "types.h"
#include "messages.h"
#include "secret_sharing.h"

/*
 * Reveal-share transport:
 *
 *   1. Sender encapsulates to receiver's ML-KEM public key
 *   2. Shared secret is derived from decapsulation
 *   3. Share payload is encrypted with XChaCha20-Poly1305
 *
 * The old "box" naming is preserved only to avoid broad refactors.
 */

int transport_encrypt_share(
    const shamir_share_t         *share,
    const uint8_t                 receiver_box_pk[SECAGG_BOX_PK_LEN],
    const uint8_t                 sender_box_sk[SECAGG_BOX_SK_LEN],
    secagg_encrypted_share_t     *enc
);

int transport_decrypt_share(
    const secagg_encrypted_share_t *enc,
    const uint8_t                   sender_box_pk[SECAGG_BOX_PK_LEN],
    const uint8_t                   receiver_box_sk[SECAGG_BOX_SK_LEN],
    shamir_share_t                 *share
);

void transport_encrypted_share_free(secagg_encrypted_share_t *enc);

/*
 * Message authentication:
 *   - Dilithium / ML-DSA signatures
 *   - actual signature length is returned by transport_sign()
 *   - caller must pass sig_len to transport_verify()
 */
int transport_sign(
    const uint8_t *msg,
    size_t         msg_len,
    const uint8_t  sign_sk[SECAGG_SIGN_SK_LEN],
    uint8_t        sig_out[SECAGG_SIG_LEN],
    size_t        *actual_sig_len
);

int transport_verify(
    const uint8_t *msg,
    size_t         msg_len,
    const uint8_t  signature[SECAGG_SIG_LEN],
    size_t         sig_len,
    const uint8_t  sign_pk[SECAGG_SIGN_PK_LEN]
);

#endif /* SECAGG_TRANSPORT_H */