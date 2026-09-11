#ifndef SECAGG_TYPES_H
#define SECAGG_TYPES_H

#include <stdint.h>
#include <stddef.h>
#include <sodium.h>
#include "pq_config.h"

#define SECAGG_MAX_CLIENTS         10
#ifndef SECAGG_THRESHOLD
#define SECAGG_THRESHOLD            7
#endif
#ifndef SECAGG_MAX_DROPOUTS
#define SECAGG_MAX_DROPOUTS        (SECAGG_MAX_CLIENTS - SECAGG_THRESHOLD)
#endif
#define SECAGG_SEED_LEN            32
#define SECAGG_SHARED_SECRET_LEN   32
#define SECAGG_ROUND_ID_LEN        16
#define SECAGG_SESSION_ID_LEN      32

/*
 * "BOX" names are kept to avoid breaking old logic and struct names,
 * but they now represent PQ KEM key material + AEAD transport sizes.
 *
 * box_pk / box_sk  => Kyber/ML-KEM public/secret key
 * nonce            => XChaCha20-Poly1305 nonce
 * mac len          => XChaCha20-Poly1305 authentication tag
 */
#define SECAGG_BOX_PK_LEN    SECAGG_PQ_KEM_PK_MAX
#define SECAGG_BOX_SK_LEN    SECAGG_PQ_KEM_SK_MAX
#define SECAGG_BOX_NONCE_LEN crypto_aead_xchacha20poly1305_ietf_NPUBBYTES
#define SECAGG_BOX_MAC_LEN   crypto_aead_xchacha20poly1305_ietf_ABYTES

#define SECAGG_RECOVERY_SECRET_LEN (SECAGG_MAX_CLIENTS * SECAGG_SEED_LEN)

typedef uint8_t secagg_seed_t[SECAGG_SEED_LEN];
typedef uint8_t secagg_round_id_t[SECAGG_ROUND_ID_LEN];
typedef uint8_t secagg_session_id_t[SECAGG_SESSION_ID_LEN];

typedef enum {
    SECAGG_OK              =  0,
    SECAGG_ERR_THRESHOLD   = -1,
    SECAGG_ERR_CRYPTO      = -2,
    SECAGG_ERR_PARAM       = -3,
    SECAGG_ERR_MEMORY      = -4,
    SECAGG_ERR_INVARIANT   = -5,
    SECAGG_ERR_STATE       = -6,
} secagg_status_t;

#endif
