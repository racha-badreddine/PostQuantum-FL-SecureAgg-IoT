#include <string.h>
#include <stdlib.h>
#include <sodium.h>
#include "server_round.h"
#include "crypto_core.h"
#include "recovery.h"
#include "messages.h"
#include "crypto.h"

/* ── Keygen ────────────────────────────────────────────────────── */

int server_keygen_box(uint8_t pk[SECAGG_BOX_PK_LEN], uint8_t sk[SECAGG_BOX_SK_LEN]) {
    size_t pk_len = SECAGG_BOX_PK_LEN;
    size_t sk_len = SECAGG_BOX_SK_LEN;

    int rc = kyber_generate_keypair(pk, &pk_len, sk, &sk_len);
    return (rc == 0) ? SECAGG_OK : SECAGG_ERR_CRYPTO;
}

/* ── Init / destroy ────────────────────────────────────────────── */

int server_init(
    secagg_server_t        *srv,
    int                     n_clients,
    size_t                  update_len,
    const secagg_session_id_t session_id,
    const secagg_round_id_t round_id,
    const uint8_t           server_box_pk[SECAGG_BOX_PK_LEN],
    const uint8_t           server_box_sk[SECAGG_BOX_SK_LEN]
) {
    if (!srv || !session_id || !round_id || !server_box_pk || !server_box_sk) return SECAGG_ERR_PARAM;
    if (n_clients <= 0 || n_clients > SECAGG_MAX_CLIENTS || update_len == 0)
        return SECAGG_ERR_PARAM;

    memset(srv, 0, sizeof(*srv));
    srv->n_clients  = n_clients;
    srv->update_len = update_len;
    memcpy(srv->session_id,    session_id,    SECAGG_SESSION_ID_LEN);
    memcpy(srv->round_id,      round_id,      SECAGG_ROUND_ID_LEN);
    memcpy(srv->server_box_pk, server_box_pk, SECAGG_BOX_PK_LEN);
    memcpy(srv->server_box_sk, server_box_sk, SECAGG_BOX_SK_LEN);

    srv->masked_sum = calloc(update_len, sizeof(float));
    if (!srv->masked_sum) return SECAGG_ERR_MEMORY;
    return SECAGG_OK;
}

void server_destroy(secagg_server_t *srv) {
    if (!srv) return;
    if (srv->masked_sum) {
        secagg_secure_zero(srv->masked_sum, srv->update_len * sizeof(float));
        free(srv->masked_sum);
    }
    for (int i = 0; i < srv->n_clients; i++) {
        server_client_state_t *c = &srv->clients[i];
        for (int k = 0; k < c->self_share_count; k++) shamir_share_free(c->self_shares[k]);
        for (int k = 0; k < c->rec_share_count;  k++) shamir_share_free(c->rec_shares[k]);
    }
    secagg_secure_zero(srv, sizeof(*srv));
}

/* ── Register client keys ──────────────────────────────────────── */

int server_register_client_keys(
    secagg_server_t              *srv,
    const secagg_client_pubkey_t *keys
) {
    if (!srv || !keys) return SECAGG_ERR_PARAM;
    int id = keys->client_id;
    if (id < 0 || id >= srv->n_clients) return SECAGG_ERR_PARAM;
    srv->client_keys[id] = *keys;
    srv->client_keys_registered |= (1 << id);
    return SECAGG_OK;
}

/* ── Internal: verify sender signature ────────────────────────── */

static int verify_sender(
    secagg_server_t *srv,
    int              sender_id,
    const uint8_t   *signable,
    size_t           signable_len,
    const uint8_t    signature[SECAGG_SIG_LEN],
    size_t           sig_len
) {
    if (sender_id < 0 || sender_id >= srv->n_clients) return SECAGG_ERR_PARAM;
    if (!(srv->client_keys_registered & (1 << sender_id))) return SECAGG_ERR_PARAM;

    return transport_verify(signable, signable_len,
                            signature, sig_len,
                            srv->client_keys[sender_id].sign_pk);
}

/* ── Accept masked update ──────────────────────────────────────── */

int server_accept_masked_update(
    secagg_server_t                  *srv,
    const secagg_masked_update_msg_t *msg
) {
    if (!srv || !msg || !msg->masked_update) return SECAGG_ERR_PARAM;
    if (msg->sender_id < 0 || msg->sender_id >= srv->n_clients) return SECAGG_ERR_PARAM;

    if (memcmp(msg->session_id, srv->session_id, SECAGG_SESSION_ID_LEN) != 0)
        return SECAGG_ERR_PARAM;
    if (memcmp(msg->round_id, srv->round_id, SECAGG_ROUND_ID_LEN) != 0)
        return SECAGG_ERR_PARAM;
    if ((size_t)msg->update_len != srv->update_len) return SECAGG_ERR_PARAM;

    size_t sb_cap = 1 + SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN + 4 + srv->update_len * 4;
    uint8_t *sb = malloc(sb_cap);
    if (!sb) return SECAGG_ERR_MEMORY;

    size_t sb_len = msg_masked_update_signable(msg, sb, sb_cap);
    if (sb_len == 0) { free(sb); return SECAGG_ERR_PARAM; }

    int rc = verify_sender(srv, msg->sender_id, sb, sb_len, msg->signature, (size_t)msg->sig_len);
    secagg_secure_zero(sb, sb_cap);
    free(sb);
    if (rc != SECAGG_OK) return rc;

    for (size_t k = 0; k < srv->update_len; k++)
        srv->masked_sum[k] += msg->masked_update[k];
    return SECAGG_OK;
}

/* ── Finalize round ────────────────────────────────────────────── */

int server_finalize_round(
    secagg_server_t *srv,
    const int       *received_ids,
    int              n_received
) {
    if (!srv || !received_ids) return SECAGG_ERR_PARAM;
    if (n_received < SECAGG_THRESHOLD) return SECAGG_ERR_THRESHOLD;

    uint8_t got[SECAGG_MAX_CLIENTS] = {0};
    for (int i = 0; i < n_received; i++) {
        if (received_ids[i] < 0 || received_ids[i] >= srv->n_clients)
            return SECAGG_ERR_PARAM;
        got[received_ids[i]] = 1;
    }

    srv->n_survivors = 0;
    srv->n_dropped   = 0;
    for (int i = 0; i < srv->n_clients; i++) {
        if (got[i]) {
            srv->survivor_ids[srv->n_survivors++] = i;
            srv->clients[i].role = CLIENT_SURVIVOR;
        } else {
            srv->dropped_ids[srv->n_dropped++] = i;
            srv->clients[i].role = CLIENT_DROPPED;
        }
    }
    return SECAGG_OK;
}

/* ── Internal: decrypt a share from an encrypted_share_t ──────── */

static shamir_share_t *decrypt_and_copy_share(
    secagg_server_t                *srv,
    int                             sender_id,
    const secagg_encrypted_share_t *enc,
    size_t                          expected_secret_len
) {
    shamir_share_t *share = shamir_share_alloc(expected_secret_len);
    if (!share) return NULL;

    int rc = transport_decrypt_share(
        enc,
        srv->client_keys[sender_id].box_pk,  /* unused now, kept for API compatibility */
        srv->server_box_sk,
        share
    );
    if (rc != SECAGG_OK) { shamir_share_free(share); return NULL; }
    return share;
}

static int append_unique_share_by_x(
    shamir_share_t **shares,
    int *share_count,
    shamir_share_t *share
) {
    if (!shares || !share_count || !share) return SECAGG_ERR_PARAM;
    for (int i = 0; i < *share_count; i++) {
        if (shares[i] && shares[i]->x == share->x) {
            shamir_share_free(share);
            return SECAGG_ERR_STATE;
        }
    }
    if (*share_count >= SECAGG_MAX_CLIENTS) {
        shamir_share_free(share);
        return SECAGG_ERR_PARAM;
    }
    shares[(*share_count)++] = share;
    return SECAGG_OK;
}

/* ── Accept self reveal ────────────────────────────────────────── */

int server_accept_self_reveal(
    secagg_server_t                *srv,
    const secagg_self_reveal_msg_t *msg
) {
    if (!srv || !msg) return SECAGG_ERR_PARAM;

    int sender = msg->sender_id;
    int target = msg->target_id;
    if (sender < 0 || sender >= srv->n_clients) return SECAGG_ERR_PARAM;
    if (target < 0 || target >= srv->n_clients) return SECAGG_ERR_PARAM;
    if (memcmp(msg->session_id, srv->session_id, SECAGG_SESSION_ID_LEN) != 0)
        return SECAGG_ERR_PARAM;
    if (memcmp(msg->round_id, srv->round_id, SECAGG_ROUND_ID_LEN) != 0)
        return SECAGG_ERR_PARAM;

    if (srv->clients[target].role == CLIENT_DROPPED) return SECAGG_ERR_INVARIANT;

    size_t sb_cap = 1 + SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN + 4 + 4
                  + 4 + msg->enc_share.kem_ciphertext_len
                  + SECAGG_BOX_NONCE_LEN
                  + 4 + msg->enc_share.ciphertext_len;
    uint8_t *sb = malloc(sb_cap);
    if (!sb) return SECAGG_ERR_MEMORY;

    size_t sb_len = msg_self_reveal_signable(msg, sb, sb_cap);
    if (sb_len == 0) { free(sb); return SECAGG_ERR_PARAM; }

    int rc = verify_sender(srv, sender, sb, sb_len, msg->signature, (size_t)msg->sig_len);
    secagg_secure_zero(sb, sb_cap);
    free(sb);
    if (rc != SECAGG_OK) return rc;

    shamir_share_t *share = decrypt_and_copy_share(srv, sender, &msg->enc_share,
                                                    SECAGG_SEED_LEN);
    if (!share) return SECAGG_ERR_CRYPTO;

    server_client_state_t *tc = &srv->clients[target];
    return append_unique_share_by_x(tc->self_shares, &tc->self_share_count, share);
}

/* ── Accept recovery reveal ────────────────────────────────────── */

int server_accept_recovery_reveal(
    secagg_server_t                    *srv,
    const secagg_recovery_reveal_msg_t *msg
) {
    if (!srv || !msg) return SECAGG_ERR_PARAM;

    int sender  = msg->sender_id;
    int dropped = msg->dropped_client_id;
    if (sender  < 0 || sender  >= srv->n_clients) return SECAGG_ERR_PARAM;
    if (dropped < 0 || dropped >= srv->n_clients) return SECAGG_ERR_PARAM;
    if (memcmp(msg->session_id, srv->session_id, SECAGG_SESSION_ID_LEN) != 0)
        return SECAGG_ERR_PARAM;
    if (memcmp(msg->round_id, srv->round_id, SECAGG_ROUND_ID_LEN) != 0)
        return SECAGG_ERR_PARAM;

    if (srv->clients[dropped].role == CLIENT_SURVIVOR) return SECAGG_ERR_INVARIANT;

    size_t sb_cap = 1 + SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN + 4 + 4
                  + 4 + msg->enc_share.kem_ciphertext_len
                  + SECAGG_BOX_NONCE_LEN
                  + 4 + msg->enc_share.ciphertext_len;
    uint8_t *sb = malloc(sb_cap);
    if (!sb) return SECAGG_ERR_MEMORY;

    size_t sb_len = msg_recovery_reveal_signable(msg, sb, sb_cap);
    if (sb_len == 0) { free(sb); return SECAGG_ERR_PARAM; }

    int rc = verify_sender(srv, sender, sb, sb_len, msg->signature, (size_t)msg->sig_len);
    secagg_secure_zero(sb, sb_cap);
    free(sb);
    if (rc != SECAGG_OK) return rc;

    shamir_share_t *share = decrypt_and_copy_share(srv, sender, &msg->enc_share,
                                                    SECAGG_RECOVERY_SECRET_LEN);
    if (!share) return SECAGG_ERR_CRYPTO;

    server_client_state_t *dc = &srv->clients[dropped];
    return append_unique_share_by_x(dc->rec_shares, &dc->rec_share_count, share);
}

/* ── Recover aggregate ─────────────────────────────────────────── */

int server_recover_aggregate(secagg_server_t *srv, float *result) {
    if (!srv || !result) return SECAGG_ERR_PARAM;
    if (srv->n_survivors < SECAGG_THRESHOLD) return SECAGG_ERR_THRESHOLD;

    memcpy(result, srv->masked_sum, srv->update_len * sizeof(float));

    float *tmp = malloc(srv->update_len * sizeof(float));
    if (!tmp) return SECAGG_ERR_MEMORY;

    int rc = SECAGG_OK;

    /*
     * Pairwise masks between survivors cancel automatically in the masked sum:
     * masks_apply() uses active_bits = survivors-only, so survivor↔dropout
     * pairwise masks are never added and need no removal here.
     * Only each survivor's self-mask must be subtracted.
     */
    for (int si = 0; si < srv->n_survivors && rc == SECAGG_OK; si++) {
        int s = srv->survivor_ids[si];
        server_client_state_t *sc = &srv->clients[s];

        if (sc->role != CLIENT_SURVIVOR) { rc = SECAGG_ERR_INVARIANT; break; }
        if (sc->self_share_count < SECAGG_THRESHOLD) { rc = SECAGG_ERR_THRESHOLD; break; }

        secagg_seed_t self_seed;
        rc = shamir_reconstruct(sc->self_shares, sc->self_share_count,
                                SECAGG_THRESHOLD, self_seed, SECAGG_SEED_LEN);
        if (rc != SECAGG_OK) { secagg_secure_zero(self_seed, SECAGG_SEED_LEN); break; }

        rc = secagg_prg(tmp, self_seed, srv->update_len);
        secagg_secure_zero(self_seed, SECAGG_SEED_LEN);
        if (rc != SECAGG_OK) break;

        for (size_t k = 0; k < srv->update_len; k++)
            result[k] -= tmp[k];
    }

    secagg_secure_zero(tmp, srv->update_len * sizeof(float));
    free(tmp);
    return rc;
}
