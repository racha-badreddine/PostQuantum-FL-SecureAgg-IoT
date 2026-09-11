#include <string.h>
#include <stdlib.h>
#include <sodium.h>
#include "client_round.h"
#include "recovery.h"
#include "crypto_core.h"
#include "crypto.h"

/* ── Internal helpers ──────────────────────────────────────────── */

/*
 * Normalize arbitrary KEM shared secret length into the fixed
 * SECAGG_SHARED_SECRET_LEN expected by masks_register_peer_secret().
 *
 * We intentionally hash the raw KEM shared secret into a fixed-size
 * buffer so the rest of the secure aggregation logic does not need
 * to change.
 */
static int normalize_kem_shared_secret(
    const uint8_t *raw_ss,
    size_t         raw_ss_len,
    uint8_t        out[SECAGG_SHARED_SECRET_LEN]
) {
    if (!raw_ss || !out || raw_ss_len == 0) return SECAGG_ERR_PARAM;

    static const uint8_t round_salt[SECAGG_ROUND_ID_LEN] = {
        'k','e','m','-','n','o','r','m','-','v','1',0,0,0,0,0
    };
    return secagg_kdf(
        out,
        raw_ss,
        raw_ss_len,
        round_salt,
        "secagg-peer-kem"
    );
}

/* ── Keygen ────────────────────────────────────────────────────── */

int client_keygen_sign(uint8_t pk[SECAGG_SIGN_PK_LEN], uint8_t sk[SECAGG_SIGN_SK_LEN]) {
    size_t pk_len = dilithium_public_key_size();
    size_t sk_len = dilithium_secret_key_size();

    if (pk_len == 0 || sk_len == 0) return SECAGG_ERR_CRYPTO;
    if (pk_len > SECAGG_SIGN_PK_LEN || sk_len > SECAGG_SIGN_SK_LEN) return SECAGG_ERR_PARAM;

    int rc = dilithium_generate_keypair(pk, &pk_len, sk, &sk_len);
    return (rc == 0) ? SECAGG_OK : SECAGG_ERR_CRYPTO;
}

int client_keygen_box(uint8_t pk[SECAGG_BOX_PK_LEN], uint8_t sk[SECAGG_BOX_SK_LEN]) {
    size_t pk_len = SECAGG_BOX_PK_LEN;
    size_t sk_len = SECAGG_BOX_SK_LEN;

    int rc = kyber_generate_keypair(pk, &pk_len, sk, &sk_len);
    return (rc == 0) ? SECAGG_OK : SECAGG_ERR_CRYPTO;
}

/* ── Init ──────────────────────────────────────────────────────── */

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
) {
    if (!cr || !session_id || !round_id || !sign_pk || !sign_sk || !box_pk || !box_sk)
        return SECAGG_ERR_PARAM;
    if (client_id < 0 || client_id >= n_clients) return SECAGG_ERR_PARAM;
    if (n_clients > SECAGG_MAX_CLIENTS || update_len == 0) return SECAGG_ERR_PARAM;

    memset(cr, 0, sizeof(*cr));
    cr->client_id  = client_id;
    cr->n_clients  = n_clients;
    cr->update_len = update_len;
    memcpy(cr->session_id, session_id, SECAGG_SESSION_ID_LEN);
    memcpy(cr->round_id, round_id, SECAGG_ROUND_ID_LEN);
    memcpy(cr->sign_pk,  sign_pk,  SECAGG_SIGN_PK_LEN);
    memcpy(cr->sign_sk,  sign_sk,  SECAGG_SIGN_SK_LEN);
    memcpy(cr->box_pk,   box_pk,   SECAGG_BOX_PK_LEN);
    memcpy(cr->box_sk,   box_sk,   SECAGG_BOX_SK_LEN);

    return masks_init(&cr->mask, client_id, n_clients, update_len, session_id, round_id);
}

/* ── Register peer keys ────────────────────────────────────────── */

int client_round_register_peer_keys(
    secagg_client_round_t        *cr,
    const secagg_client_pubkey_t *peer
) {
    if (!cr || !peer) return SECAGG_ERR_PARAM;
    int j = peer->client_id;
    if (j < 0 || j >= cr->n_clients || j == cr->client_id) return SECAGG_ERR_PARAM;

    cr->peer_keys[j] = *peer;
    cr->peer_keys_registered |= (1 << j);
    return SECAGG_OK;
}

/* ── Legacy direct shared-secret registration ─────────────────── */

int client_round_register_peer_secret(
    secagg_client_round_t *cr,
    int                    peer_j,
    const uint8_t          shared_secret[SECAGG_SHARED_SECRET_LEN]
) {
    if (!cr || !shared_secret) return SECAGG_ERR_PARAM;
    return masks_register_peer_secret(&cr->mask, peer_j, shared_secret);
}

/* ── NEW: KEM initiation for peer shared secret ───────────────── */

/*
 * Rule:
 *   - Only the LOWER client id initiates encapsulation for a pair.
 *   - Example: for pair (1, 4), client 1 calls this function,
 *     client 4 later calls client_round_accept_peer_kem_ciphertext().
 *
 * This prevents both sides from creating different shared secrets.
 */
int client_round_make_peer_kem_ciphertext(
    secagg_client_round_t *cr,
    int                    peer_j,
    uint8_t              **kem_ct_out,
    uint32_t              *kem_ct_len_out
) {
    if (!cr || !kem_ct_out || !kem_ct_len_out) return SECAGG_ERR_PARAM;
    if (peer_j < 0 || peer_j >= cr->n_clients || peer_j == cr->client_id)
        return SECAGG_ERR_PARAM;

    /* Enforce one-way initiation convention */
    if (cr->client_id >= peer_j) return SECAGG_ERR_STATE;

    if (!(cr->peer_keys_registered & (1u << peer_j))) return SECAGG_ERR_STATE;

    size_t pk_len = kyber_public_key_size();
    size_t ct_len = kyber_ciphertext_size();
    size_t ss_len = kyber_shared_secret_size();

    if (pk_len == 0 || ct_len == 0 || ss_len == 0) return SECAGG_ERR_CRYPTO;
    if (pk_len > SECAGG_BOX_PK_LEN) return SECAGG_ERR_PARAM;

    uint8_t *kem_ct = malloc(ct_len);
    uint8_t *raw_ss = malloc(ss_len);
    if (!kem_ct || !raw_ss) {
        if (kem_ct) free(kem_ct);
        if (raw_ss) free(raw_ss);
        return SECAGG_ERR_MEMORY;
    }

    size_t ct_len_out = ct_len;
    size_t ss_len_out = ss_len;

    int rc = kyber_encapsulate(
        cr->peer_keys[peer_j].box_pk,
        pk_len,
        kem_ct, &ct_len_out,
        raw_ss, &ss_len_out
    );
    if (rc != 0) {
        secagg_secure_zero(raw_ss, ss_len);
        free(raw_ss);
        free(kem_ct);
        return SECAGG_ERR_CRYPTO;
    }

    uint8_t shared_secret[SECAGG_SHARED_SECRET_LEN];
    rc = normalize_kem_shared_secret(raw_ss, ss_len_out, shared_secret);
    secagg_secure_zero(raw_ss, ss_len);
    free(raw_ss);
    if (rc != SECAGG_OK) {
        free(kem_ct);
        secagg_secure_zero(shared_secret, sizeof(shared_secret));
        return rc;
    }

    rc = client_round_register_peer_secret(cr, peer_j, shared_secret);
    secagg_secure_zero(shared_secret, sizeof(shared_secret));
    if (rc != SECAGG_OK) {
        free(kem_ct);
        return rc;
    }

    *kem_ct_out = kem_ct;
    *kem_ct_len_out = (uint32_t)ct_len_out;
    return SECAGG_OK;
}

/* ── NEW: KEM acceptance for peer shared secret ───────────────── */

/*
 * Rule:
 *   - Only the HIGHER client id accepts the encapsulated ciphertext.
 *   - Example: for pair (1, 4), client 4 calls this function using
 *     the ciphertext received from client 1.
 */
int client_round_accept_peer_kem_ciphertext(
    secagg_client_round_t *cr,
    int                    peer_j,
    const uint8_t         *kem_ct,
    uint32_t               kem_ct_len
) {
    if (!cr || !kem_ct) return SECAGG_ERR_PARAM;
    if (peer_j < 0 || peer_j >= cr->n_clients || peer_j == cr->client_id)
        return SECAGG_ERR_PARAM;

    /* Enforce one-way initiation convention */
    if (peer_j >= cr->client_id) return SECAGG_ERR_STATE;

    size_t sk_len = kyber_secret_key_size();
    size_t ss_len = kyber_shared_secret_size();
    size_t expected_ct_len = kyber_ciphertext_size();

    if (sk_len == 0 || ss_len == 0 || expected_ct_len == 0) return SECAGG_ERR_CRYPTO;
    if (sk_len > SECAGG_BOX_SK_LEN) return SECAGG_ERR_PARAM;
    if ((size_t)kem_ct_len != expected_ct_len) return SECAGG_ERR_PARAM;

    uint8_t *raw_ss = malloc(ss_len);
    if (!raw_ss) return SECAGG_ERR_MEMORY;

    size_t ss_len_out = ss_len;
    int rc = kyber_decapsulate(
        kem_ct, (size_t)kem_ct_len,
        cr->box_sk, sk_len,
        raw_ss, &ss_len_out
    );
    if (rc != 0) {
        secagg_secure_zero(raw_ss, ss_len);
        free(raw_ss);
        return SECAGG_ERR_CRYPTO;
    }

    uint8_t shared_secret[SECAGG_SHARED_SECRET_LEN];
    rc = normalize_kem_shared_secret(raw_ss, ss_len_out, shared_secret);
    secagg_secure_zero(raw_ss, ss_len);
    free(raw_ss);
    if (rc != SECAGG_OK) {
        secagg_secure_zero(shared_secret, sizeof(shared_secret));
        return rc;
    }

    rc = client_round_register_peer_secret(cr, peer_j, shared_secret);
    secagg_secure_zero(shared_secret, sizeof(shared_secret));
    return rc;
}

/* ── Build shares ──────────────────────────────────────────────── */

int client_round_build_shares(secagg_client_round_t *cr) {
    if (!cr) return SECAGG_ERR_PARAM;
    if (cr->shares_built) return SECAGG_ERR_STATE;

    int n = cr->n_clients, t = SECAGG_THRESHOLD;

    for (int j = 0; j < n; j++) {
        cr->self_shares[j] = shamir_share_alloc(SECAGG_SEED_LEN);
        cr->rec_shares[j]  = shamir_share_alloc(SECAGG_RECOVERY_SECRET_LEN);
        if (!cr->self_shares[j] || !cr->rec_shares[j]) return SECAGG_ERR_MEMORY;
    }

    shamir_share_t *sp[SECAGG_MAX_CLIENTS];
    for (int j = 0; j < n; j++) sp[j] = cr->self_shares[j];
    int rc = shamir_split(cr->mask.self_seed, SECAGG_SEED_LEN, n, t, sp);
    if (rc != SECAGG_OK) return rc;

    shamir_share_t *rp[SECAGG_MAX_CLIENTS];
    for (int j = 0; j < n; j++) rp[j] = cr->rec_shares[j];
    rc = recovery_split(cr->mask.pairwise_seed, cr->client_id, n, t, rp);
    if (rc != SECAGG_OK) return rc;

    cr->shares_built = 1;
    return SECAGG_OK;
}

/* ── Mask update ───────────────────────────────────────────────── */

int client_round_prepare_next_round(
    secagg_client_round_t *cr,
    const secagg_round_id_t round_id
) {
    if (!cr || !round_id) return SECAGG_ERR_PARAM;

    for (int j = 0; j < SECAGG_MAX_CLIENTS; j++) {
        shamir_share_free(cr->self_shares[j]);
        shamir_share_free(cr->rec_shares[j]);
        cr->self_shares[j] = NULL;
        cr->rec_shares[j] = NULL;
    }

    memcpy(cr->round_id, round_id, SECAGG_ROUND_ID_LEN);
    cr->shares_built = 0;
    cr->update_masked = 0;
    return masks_prepare_round(&cr->mask, round_id);
}

int client_round_mask_update(
    secagg_client_round_t *cr,
    float                 *update,
    uint32_t               active_bits
) {
    if (!cr || !update) return SECAGG_ERR_PARAM;
    if (!cr->shares_built) return SECAGG_ERR_STATE;
    if (cr->update_masked)  return SECAGG_ERR_STATE;

    int rc = masks_apply(&cr->mask, update, active_bits);
    if (rc == SECAGG_OK) cr->update_masked = 1;
    return rc;
}

/* ── Sign masked update ────────────────────────────────────────── */

int client_round_make_masked_msg(
    secagg_client_round_t      *cr,
    secagg_masked_update_msg_t *msg
) {
    if (!cr || !msg || !msg->masked_update) return SECAGG_ERR_PARAM;
    if (!cr->update_masked) return SECAGG_ERR_STATE;

    msg->msg_type   = MSG_MASKED_UPDATE;
    msg->sender_id  = cr->client_id;
    msg->update_len = (uint32_t)cr->update_len;
    memcpy(msg->session_id, cr->session_id, SECAGG_SESSION_ID_LEN);
    memcpy(msg->round_id, cr->round_id, SECAGG_ROUND_ID_LEN);

    size_t sb_cap = 1 + SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN + 4 + cr->update_len * 4;
    uint8_t *sb = malloc(sb_cap);
    if (!sb) return SECAGG_ERR_MEMORY;

    size_t sb_len = msg_masked_update_signable(msg, sb, sb_cap);
    if (sb_len == 0) {
        free(sb);
        return SECAGG_ERR_PARAM;
    }

    size_t actual_sig_len = 0;
    int rc = transport_sign(sb, sb_len, cr->sign_sk, msg->signature, &actual_sig_len);
    msg->sig_len = (uint32_t)actual_sig_len;

    secagg_secure_zero(sb, sb_cap);
    free(sb);
    return rc;
}

/* ── Helper: build and sign a reveal message ───────────────────── */

static int make_reveal_and_sign(
    secagg_client_round_t    *cr,
    int                       target_id,
    shamir_share_t           *share,
    const uint8_t             server_box_pk[SECAGG_BOX_PK_LEN],
    secagg_msg_type_t         msg_type,
    secagg_encrypted_share_t *enc_out,
    uint8_t                   sig_out[SECAGG_SIG_LEN],
    uint32_t                 *sig_len_out
) {
    int rc = transport_encrypt_share(share, server_box_pk, cr->box_sk, enc_out);
    if (rc != SECAGG_OK) return rc;

    size_t total = 1 + SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN + 4 + 4
                 + 4 + enc_out->kem_ciphertext_len
                 + SECAGG_BOX_NONCE_LEN
                 + 4 + enc_out->ciphertext_len;

    uint8_t *sb = malloc(total);
    if (!sb) {
        transport_encrypted_share_free(enc_out);
        return SECAGG_ERR_MEMORY;
    }

    size_t pos = 0;
    sb[pos++] = (uint8_t)msg_type;
    memcpy(sb + pos, cr->session_id, SECAGG_SESSION_ID_LEN); pos += SECAGG_SESSION_ID_LEN;
    memcpy(sb + pos, cr->round_id, SECAGG_ROUND_ID_LEN); pos += SECAGG_ROUND_ID_LEN;
    write_u32le(sb + pos, (uint32_t)cr->client_id);      pos += 4;
    write_u32le(sb + pos, (uint32_t)target_id);          pos += 4;

    write_u32le(sb + pos, enc_out->kem_ciphertext_len);  pos += 4;
    memcpy(sb + pos, enc_out->kem_ciphertext, enc_out->kem_ciphertext_len);
    pos += enc_out->kem_ciphertext_len;

    memcpy(sb + pos, enc_out->nonce, SECAGG_BOX_NONCE_LEN);
    pos += SECAGG_BOX_NONCE_LEN;

    write_u32le(sb + pos, enc_out->ciphertext_len);      pos += 4;
    memcpy(sb + pos, enc_out->ciphertext, enc_out->ciphertext_len);
    pos += enc_out->ciphertext_len;

    size_t actual_sig_len = 0;
    rc = transport_sign(sb, pos, cr->sign_sk, sig_out, &actual_sig_len);
    *sig_len_out = (uint32_t)actual_sig_len;

    secagg_secure_zero(sb, total);
    free(sb);
    if (rc != SECAGG_OK) transport_encrypted_share_free(enc_out);
    return rc;
}

/* ── Self reveal ───────────────────────────────────────────────── */

int client_round_make_self_reveal(
    secagg_client_round_t    *cr,
    int                       target_client,
    const uint8_t             server_box_pk[SECAGG_BOX_PK_LEN],
    secagg_self_reveal_msg_t *msg_out
) {
    if (!cr || !msg_out || !server_box_pk) return SECAGG_ERR_PARAM;
    if (!cr->shares_built) return SECAGG_ERR_STATE;
    if (target_client < 0 || target_client >= cr->n_clients) return SECAGG_ERR_PARAM;

    msg_out->msg_type  = MSG_SELF_REVEAL;
    msg_out->sender_id = cr->client_id;
    msg_out->target_id = target_client;
    memcpy(msg_out->session_id, cr->session_id, SECAGG_SESSION_ID_LEN);
    memcpy(msg_out->round_id, cr->round_id, SECAGG_ROUND_ID_LEN);

    return make_reveal_and_sign(cr, target_client,
                            cr->self_shares[target_client],
                            server_box_pk,
                            MSG_SELF_REVEAL,
                            &msg_out->enc_share,
                            msg_out->signature,
                            &msg_out->sig_len);
}

/* ── Recovery reveal ───────────────────────────────────────────── */

int client_round_make_recovery_reveal(
    secagg_client_round_t        *cr,
    int                           dropped_client,
    const uint8_t                 server_box_pk[SECAGG_BOX_PK_LEN],
    secagg_recovery_reveal_msg_t *msg_out
) {
    if (!cr || !msg_out || !server_box_pk) return SECAGG_ERR_PARAM;
    if (!cr->shares_built) return SECAGG_ERR_STATE;
    if (dropped_client < 0 || dropped_client >= cr->n_clients) return SECAGG_ERR_PARAM;

    msg_out->msg_type          = MSG_RECOVERY_REVEAL;
    msg_out->sender_id         = cr->client_id;
    msg_out->dropped_client_id = dropped_client;
    memcpy(msg_out->session_id, cr->session_id, SECAGG_SESSION_ID_LEN);
    memcpy(msg_out->round_id, cr->round_id, SECAGG_ROUND_ID_LEN);

    return make_reveal_and_sign(cr, dropped_client,
                            cr->rec_shares[dropped_client],
                            server_box_pk,
                            MSG_RECOVERY_REVEAL,
                            &msg_out->enc_share,
                            msg_out->signature,
                            &msg_out->sig_len);
}

/* ── Destroy ───────────────────────────────────────────────────── */

void client_round_destroy(secagg_client_round_t *cr) {
    if (!cr) return;
    for (int j = 0; j < SECAGG_MAX_CLIENTS; j++) {
        shamir_share_free(cr->self_shares[j]);
        shamir_share_free(cr->rec_shares[j]);
        cr->self_shares[j] = NULL;
        cr->rec_shares[j]  = NULL;
    }
    masks_destroy(&cr->mask);
    secagg_secure_zero(cr, sizeof(*cr));
}
