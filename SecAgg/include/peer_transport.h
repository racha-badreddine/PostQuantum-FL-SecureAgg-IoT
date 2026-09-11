#ifndef SECAGG_PEER_TRANSPORT_H
#define SECAGG_PEER_TRANSPORT_H

#include <stdint.h>
#include <stddef.h>
#include "client_round.h"

#define SECAGG_PEER_ENV_VERSION 1
#define SECAGG_MSG_PEER_KEM     0x10
#define SECAGG_MSG_PEER_SHARE   0x11

#define SECAGG_SHARE_TYPE_SELF     1
#define SECAGG_SHARE_TYPE_RECOVERY 2

int peer_kem_make_envelope(
    secagg_client_round_t *cr,
    int                    peer_j,
    uint8_t              **env_out,
    uint32_t              *env_len_out
);

int peer_kem_accept_envelope(
    secagg_client_round_t *cr,
    int                    peer_j,
    const uint8_t         *env,
    uint32_t               env_len
);

int peer_share_derive_key(
    const secagg_client_round_t *cr,
    int                          sender_id,
    int                          receiver_id,
    uint8_t                      key_out[SECAGG_SEED_LEN]
);

int peer_share_encrypt(
    secagg_client_round_t *cr,
    int                    receiver_id,
    uint8_t                share_type,
    uint8_t              **env_out,
    uint32_t              *env_len_out
);

int peer_share_decrypt_install(
    secagg_client_round_t *cr,
    int                    sender_id,
    uint8_t                expected_share_type,
    const uint8_t         *env,
    uint32_t               env_len
);

#endif
