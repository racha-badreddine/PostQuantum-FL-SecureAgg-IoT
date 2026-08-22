#ifndef SECAGG_SERVER_ROUND_H
#define SECAGG_SERVER_ROUND_H

#include "types.h"
#include "secret_sharing.h"
#include "messages.h"
#include "transport.h"

typedef enum {
    CLIENT_UNKNOWN  = 0,
    CLIENT_SURVIVOR = 1,
    CLIENT_DROPPED  = 2,
} client_role_t;

typedef struct {
    client_role_t role;
    shamir_share_t *self_shares[SECAGG_MAX_CLIENTS];
    int             self_share_count;
    shamir_share_t *rec_shares[SECAGG_MAX_CLIENTS];
    int             rec_share_count;
} server_client_state_t;

typedef struct {
    int    n_clients;
    int    n_survivors;
    int    n_dropped;
    int    survivor_ids[SECAGG_MAX_CLIENTS];
    int    dropped_ids[SECAGG_MAX_CLIENTS];
    size_t update_len;

    secagg_session_id_t session_id;
    secagg_round_id_t round_id;

    /* Registered client public keys */
    secagg_client_pubkey_t client_keys[SECAGG_MAX_CLIENTS];
    int client_keys_registered;

    /* Server's own ML-KEM keypair for decrypting reveal shares */
    uint8_t server_box_pk[SECAGG_BOX_PK_LEN];
    uint8_t server_box_sk[SECAGG_BOX_SK_LEN];

    server_client_state_t clients[SECAGG_MAX_CLIENTS];
    float *masked_sum;
} secagg_server_t;

/* Generate server ML-KEM keypair */
int server_keygen_box(uint8_t pk[SECAGG_BOX_PK_LEN], uint8_t sk[SECAGG_BOX_SK_LEN]);

int server_init(
    secagg_server_t        *srv,
    int                     n_clients,
    size_t                  update_len,
    const secagg_session_id_t session_id,
    const secagg_round_id_t round_id,
    const uint8_t           server_box_pk[SECAGG_BOX_PK_LEN],
    const uint8_t           server_box_sk[SECAGG_BOX_SK_LEN]
);

int server_register_client_keys(
    secagg_server_t              *srv,
    const secagg_client_pubkey_t *keys
);

/*
 * Accept and verify a masked update message.
 * Signature = Dilithium / ML-DSA.
 */
int server_accept_masked_update(
    secagg_server_t                  *srv,
    const secagg_masked_update_msg_t *msg
);

int server_finalize_round(
    secagg_server_t *srv,
    const int       *received_ids,
    int              n_received
);

/*
 * Accept and verify reveal messages.
 * Reveal shares are decrypted using ML-KEM + AEAD transport.
 */
int server_accept_self_reveal(
    secagg_server_t                *srv,
    const secagg_self_reveal_msg_t *msg
);

int server_accept_recovery_reveal(
    secagg_server_t                    *srv,
    const secagg_recovery_reveal_msg_t *msg
);

int server_recover_aggregate(secagg_server_t *srv, float *result);
void server_destroy(secagg_server_t *srv);

#endif /* SECAGG_SERVER_ROUND_H */
