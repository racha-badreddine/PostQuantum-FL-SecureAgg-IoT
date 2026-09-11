#ifndef SECAGG_CLIENT_ROUND_H
#define SECAGG_CLIENT_ROUND_H

#include "types.h"
#include "masks.h"
#include "secret_sharing.h"
#include "messages.h"
#include "transport.h"

/*
 * Client-side round state.
 *
 * Lifecycle:
 *   1. client_round_init()
 *   2. client_round_register_peer_keys()        — once per peer
 *   3. For each pair (i,j), exactly one side initiates peer KEM:
 *        if i < j:
 *          client_round_make_peer_kem_ciphertext(i, j, ...)
 *          client_round_accept_peer_kem_ciphertext(j, i, ...)
 *   4. client_round_build_shares()
 *   5. client_round_mask_update()
 *   6. client_round_make_masked_msg()
 *   7. client_round_make_self_reveal() / client_round_make_recovery_reveal()
 *   8. client_round_destroy()
 *
 * Key material:
 *   sign_sk / sign_pk : Dilithium / ML-DSA keypair
 *   box_sk  / box_pk  : Kyber / ML-KEM keypair
 *
 * The old "box" naming is preserved for compatibility with the rest
 * of the secure aggregation code.
 */

typedef struct {
    int    client_id;
    int    n_clients;
    size_t update_len;

    secagg_session_id_t session_id;
    secagg_round_id_t round_id;

    /* Own keypairs */
    uint8_t sign_pk[SECAGG_SIGN_PK_LEN];
    uint8_t sign_sk[SECAGG_SIGN_SK_LEN];
    uint8_t box_pk[SECAGG_BOX_PK_LEN];
    uint8_t box_sk[SECAGG_BOX_SK_LEN];

    /* Peer public keys */
    secagg_client_pubkey_t peer_keys[SECAGG_MAX_CLIENTS];
    int peer_keys_registered;

    /* Mask state */
    secagg_mask_state_t mask;

    /*
     * Shares created during build_shares().
     * self_shares[j] = share of our self-mask seed addressed to client j
     * rec_shares[j]  = share of our recovery secret addressed to client j
     */
    shamir_share_t *self_shares[SECAGG_MAX_CLIENTS];
    shamir_share_t *rec_shares[SECAGG_MAX_CLIENTS];

    int shares_built;
    int update_masked;
} secagg_client_round_t;

int client_round_init(
    secagg_client_round_t  *cr,
    int                     client_id,
    int                     n_clients,
    size_t                  update_len,
    const secagg_session_id_t session_id,
    const secagg_round_id_t round_id,
    const uint8_t           sign_pk[SECAGG_SIGN_PK_LEN],
    const uint8_t           sign_sk[SECAGG_SIGN_SK_LEN],
    const uint8_t           box_pk[SECAGG_BOX_PK_LEN],
    const uint8_t           box_sk[SECAGG_BOX_SK_LEN]
);

int client_round_register_peer_keys(
    secagg_client_round_t        *cr,
    const secagg_client_pubkey_t *peer
);

/*
 * Legacy direct shared-secret registration.
 * Still supported internally after KEM secret normalization.
 */
int client_round_register_peer_secret(
    secagg_client_round_t *cr,
    int                    peer_j,
    const uint8_t          shared_secret[SECAGG_SHARED_SECRET_LEN]
);

/*
 * Lower client id initiates KEM for the pair:
 *   if i < j, client i calls this and sends kem_ct to client j.
 *
 * On success:
 *   - peer shared secret is derived and registered locally
 *   - *kem_ct_out is heap-allocated and must be freed by caller
 */
int client_round_make_peer_kem_ciphertext(
    secagg_client_round_t *cr,
    int                    peer_j,
    uint8_t              **kem_ct_out,
    uint32_t              *kem_ct_len_out
);

/*
 * Higher client id accepts the KEM ciphertext from lower id peer:
 *   if i < j, client j calls this with ciphertext from client i.
 *
 * On success:
 *   - same peer shared secret is derived and registered locally
 */
int client_round_accept_peer_kem_ciphertext(
    secagg_client_round_t *cr,
    int                    peer_j,
    const uint8_t         *kem_ct,
    uint32_t               kem_ct_len
);

int client_round_build_shares(secagg_client_round_t *cr);

int client_round_prepare_next_round(
    secagg_client_round_t *cr,
    const secagg_round_id_t round_id
);

int client_round_mask_update(
    secagg_client_round_t *cr,
    float                 *update,
    uint32_t               active_bits
);

int client_round_make_masked_msg(
    secagg_client_round_t      *cr,
    secagg_masked_update_msg_t *msg
);

/*
 * Build signed, KEM+AEAD-encrypted reveal messages to the server.
 * server_box_pk is the server's ML-KEM public key.
 */
int client_round_make_self_reveal(
    secagg_client_round_t    *cr,
    int                       target_client,
    const uint8_t             server_box_pk[SECAGG_BOX_PK_LEN],
    secagg_self_reveal_msg_t *msg_out
);

int client_round_make_recovery_reveal(
    secagg_client_round_t        *cr,
    int                           dropped_client,
    const uint8_t                 server_box_pk[SECAGG_BOX_PK_LEN],
    secagg_recovery_reveal_msg_t *msg_out
);

void client_round_destroy(secagg_client_round_t *cr);

/* Generate Dilithium / ML-DSA keypair */
int client_keygen_sign(uint8_t pk[SECAGG_SIGN_PK_LEN], uint8_t sk[SECAGG_SIGN_SK_LEN]);

/* Generate Kyber / ML-KEM keypair */
int client_keygen_box(uint8_t pk[SECAGG_BOX_PK_LEN], uint8_t sk[SECAGG_BOX_SK_LEN]);

#endif /* SECAGG_CLIENT_ROUND_H */
