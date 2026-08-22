#include <stdlib.h>
#include <string.h>
#include <sodium.h>
#include "peer_transport.h"
#include "crypto_core.h"

static void wr32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

static uint32_t rd32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int serialize_share_local(const shamir_share_t *share, uint8_t **out, uint32_t *out_len) {
    if (!share || !share->y || !out || !out_len) return SECAGG_ERR_PARAM;
    size_t total = 5 + share->secret_len;
    if (total > UINT32_MAX) return SECAGG_ERR_PARAM;
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return SECAGG_ERR_MEMORY;
    buf[0] = share->x;
    wr32(buf + 1, (uint32_t)share->secret_len);
    memcpy(buf + 5, share->y, share->secret_len);
    *out = buf;
    *out_len = (uint32_t)total;
    return SECAGG_OK;
}

static shamir_share_t *deserialize_share_local(const uint8_t *data, uint32_t len) {
    if (!data || len < 5) return NULL;
    uint32_t secret_len = rd32(data + 1);
    if (len != 5u + secret_len) return NULL;
    shamir_share_t *share = shamir_share_alloc(secret_len);
    if (!share) return NULL;
    share->x = data[0];
    memcpy(share->y, data + 5, secret_len);
    return share;
}

static size_t peer_kem_signable(uint8_t *out, size_t cap, const secagg_session_id_t session_id,
                                const secagg_round_id_t round_id,
                                int sender, int receiver, const uint8_t *ct, uint32_t ct_len) {
    size_t total = 1 + SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN + 4 + 4 + 4 + ct_len;
    if (!out) return total;
    if (cap < total || !session_id || !ct) return 0;
    size_t pos = 0;
    out[pos++] = SECAGG_MSG_PEER_KEM;
    memcpy(out + pos, session_id, SECAGG_SESSION_ID_LEN); pos += SECAGG_SESSION_ID_LEN;
    memcpy(out + pos, round_id, SECAGG_ROUND_ID_LEN); pos += SECAGG_ROUND_ID_LEN;
    wr32(out + pos, (uint32_t)sender); pos += 4;
    wr32(out + pos, (uint32_t)receiver); pos += 4;
    wr32(out + pos, ct_len); pos += 4;
    memcpy(out + pos, ct, ct_len); pos += ct_len;
    return pos;
}

int peer_kem_make_envelope(secagg_client_round_t *cr, int peer_j, uint8_t **env_out, uint32_t *env_len_out) {
    if (!cr || !env_out || !env_len_out) return SECAGG_ERR_PARAM;
    uint8_t *ct = NULL;
    uint32_t ct_len = 0;
    int rc = client_round_make_peer_kem_ciphertext(cr, peer_j, &ct, &ct_len);
    if (rc != SECAGG_OK) return rc;
    size_t sb_len = peer_kem_signable(NULL, 0, cr->session_id, cr->round_id, cr->client_id, peer_j, ct, ct_len);
    uint8_t *sb = (uint8_t *)malloc(sb_len);
    uint8_t sig[SECAGG_SIG_LEN];
    size_t sig_len = SECAGG_SIG_LEN;
    if (!sb) { free(ct); return SECAGG_ERR_MEMORY; }
    peer_kem_signable(sb, sb_len, cr->session_id, cr->round_id, cr->client_id, peer_j, ct, ct_len);
    rc = transport_sign(sb, sb_len, cr->sign_sk, sig, &sig_len);
    secagg_secure_zero(sb, sb_len);
    free(sb);
    if (rc != SECAGG_OK) { free(ct); return rc; }
    size_t total = 1 + 1 + SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN + 4 + 4 + 4 + ct_len + 4 + sig_len;
    uint8_t *env = (uint8_t *)malloc(total);
    if (!env) { free(ct); return SECAGG_ERR_MEMORY; }
    size_t pos = 0;
    env[pos++] = SECAGG_PEER_ENV_VERSION;
    env[pos++] = SECAGG_MSG_PEER_KEM;
    memcpy(env + pos, cr->session_id, SECAGG_SESSION_ID_LEN); pos += SECAGG_SESSION_ID_LEN;
    memcpy(env + pos, cr->round_id, SECAGG_ROUND_ID_LEN); pos += SECAGG_ROUND_ID_LEN;
    wr32(env + pos, (uint32_t)cr->client_id); pos += 4;
    wr32(env + pos, (uint32_t)peer_j); pos += 4;
    wr32(env + pos, ct_len); pos += 4;
    memcpy(env + pos, ct, ct_len); pos += ct_len;
    wr32(env + pos, (uint32_t)sig_len); pos += 4;
    memcpy(env + pos, sig, sig_len); pos += sig_len;
    secagg_secure_zero(ct, ct_len);
    free(ct);
    *env_out = env;
    *env_len_out = (uint32_t)pos;
    return SECAGG_OK;
}

int peer_kem_accept_envelope(secagg_client_round_t *cr, int peer_j, const uint8_t *env, uint32_t env_len) {
    if (!cr || !env || env_len < 1 + 1 + SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN + 4 + 4 + 4 + 4) return SECAGG_ERR_PARAM;
    size_t pos = 0;
    if (env[pos++] != SECAGG_PEER_ENV_VERSION) return SECAGG_ERR_PARAM;
    if (env[pos++] != SECAGG_MSG_PEER_KEM) return SECAGG_ERR_PARAM;
    if (memcmp(env + pos, cr->session_id, SECAGG_SESSION_ID_LEN) != 0) return SECAGG_ERR_PARAM;
    pos += SECAGG_SESSION_ID_LEN;
    if (memcmp(env + pos, cr->round_id, SECAGG_ROUND_ID_LEN) != 0) return SECAGG_ERR_PARAM;
    pos += SECAGG_ROUND_ID_LEN;
    int sender = (int)rd32(env + pos); pos += 4;
    int receiver = (int)rd32(env + pos); pos += 4;
    if (sender != peer_j || receiver != cr->client_id) return SECAGG_ERR_PARAM;
    if (!(cr->peer_keys_registered & (1u << sender))) return SECAGG_ERR_STATE;
    uint32_t ct_len = rd32(env + pos); pos += 4;
    if (ct_len > env_len || pos + ct_len + 4 > env_len) return SECAGG_ERR_PARAM;
    const uint8_t *ct = env + pos; pos += ct_len;
    uint32_t sig_len = rd32(env + pos); pos += 4;
    if (sig_len > SECAGG_SIG_LEN || pos + sig_len != env_len) return SECAGG_ERR_PARAM;
    const uint8_t *sig = env + pos;
    size_t sb_len = peer_kem_signable(NULL, 0, cr->session_id, cr->round_id, sender, receiver, ct, ct_len);
    uint8_t *sb = (uint8_t *)malloc(sb_len);
    if (!sb) return SECAGG_ERR_MEMORY;
    peer_kem_signable(sb, sb_len, cr->session_id, cr->round_id, sender, receiver, ct, ct_len);
    int rc = transport_verify(sb, sb_len, sig, sig_len, cr->peer_keys[sender].sign_pk);
    secagg_secure_zero(sb, sb_len);
    free(sb);
    if (rc != SECAGG_OK) return rc;
    return client_round_accept_peer_kem_ciphertext(cr, sender, ct, ct_len);
}

int peer_share_derive_key(const secagg_client_round_t *cr, int sender_id, int receiver_id, uint8_t key_out[SECAGG_SEED_LEN]) {
    if (!cr || !key_out) return SECAGG_ERR_PARAM;
    int peer = (cr->client_id == sender_id) ? receiver_id : sender_id;
    if (peer < 0 || peer >= cr->n_clients || peer == cr->client_id) return SECAGG_ERR_PARAM;
    if (!(cr->mask.pairwise_base_mask & (1u << peer))) return SECAGG_ERR_STATE;
    uint8_t info[sizeof("secagg-peer-share-v1") - 1 + 8];
    memcpy(info, "secagg-peer-share-v1", sizeof("secagg-peer-share-v1") - 1);
    wr32(info + sizeof("secagg-peer-share-v1") - 1, (uint32_t)sender_id);
    wr32(info + sizeof("secagg-peer-share-v1") - 1 + 4, (uint32_t)receiver_id);
    uint8_t salt[SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN];
    memcpy(salt, cr->session_id, SECAGG_SESSION_ID_LEN);
    memcpy(salt + SECAGG_SESSION_ID_LEN, cr->round_id, SECAGG_ROUND_ID_LEN);
    return secagg_kdf_info(key_out, cr->mask.pairwise_base_seed[peer], SECAGG_SEED_LEN,
                           salt, sizeof(salt), info, sizeof(info));
}

static size_t share_ad(uint8_t *out, size_t cap, const secagg_session_id_t sid,
                       const secagg_round_id_t rid, int sender, int receiver,
                       uint8_t share_type, int owner, uint8_t share_x) {
    size_t total = 1 + 1 + SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN + 4 + 4 + 1 + 4 + 1;
    if (!out) return total;
    if (cap < total || !sid) return 0;
    size_t pos = 0;
    out[pos++] = SECAGG_PEER_ENV_VERSION;
    out[pos++] = SECAGG_MSG_PEER_SHARE;
    memcpy(out + pos, sid, SECAGG_SESSION_ID_LEN); pos += SECAGG_SESSION_ID_LEN;
    memcpy(out + pos, rid, SECAGG_ROUND_ID_LEN); pos += SECAGG_ROUND_ID_LEN;
    wr32(out + pos, (uint32_t)sender); pos += 4;
    wr32(out + pos, (uint32_t)receiver); pos += 4;
    out[pos++] = share_type;
    wr32(out + pos, (uint32_t)owner); pos += 4;
    out[pos++] = share_x;
    return pos;
}

int peer_share_encrypt(secagg_client_round_t *cr, int receiver_id, uint8_t share_type, uint8_t **env_out, uint32_t *env_len_out) {
    if (!cr || !env_out || !env_len_out) return SECAGG_ERR_PARAM;
    if (receiver_id < 0 || receiver_id >= cr->n_clients) return SECAGG_ERR_PARAM;
    shamir_share_t *share = NULL;
    if (share_type == SECAGG_SHARE_TYPE_SELF) share = cr->self_shares[receiver_id];
    else if (share_type == SECAGG_SHARE_TYPE_RECOVERY) share = cr->rec_shares[receiver_id];
    else return SECAGG_ERR_PARAM;
    uint8_t *pt = NULL;
    uint32_t pt_len = 0;
    int rc = serialize_share_local(share, &pt, &pt_len);
    if (rc != SECAGG_OK) return rc;
    uint8_t key[SECAGG_SEED_LEN];
    rc = peer_share_derive_key(cr, cr->client_id, receiver_id, key);
    if (rc != SECAGG_OK) { secagg_secure_zero(pt, pt_len); free(pt); return rc; }
    uint8_t nonce[SECAGG_BOX_NONCE_LEN];
    secagg_random_bytes(nonce, sizeof(nonce));
    uint8_t ad[1 + 1 + SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN + 4 + 4 + 1 + 4 + 1];
    size_t ad_len = share_ad(ad, sizeof(ad), cr->session_id, cr->round_id, cr->client_id, receiver_id, share_type, cr->client_id, share->x);
    size_t ct_cap = pt_len + crypto_aead_xchacha20poly1305_ietf_ABYTES;
    uint8_t *ct = (uint8_t *)malloc(ct_cap);
    if (!ct) { secagg_secure_zero(key, sizeof(key)); secagg_secure_zero(pt, pt_len); free(pt); return SECAGG_ERR_MEMORY; }
    unsigned long long ct_len = 0;
    if (crypto_aead_xchacha20poly1305_ietf_encrypt(ct, &ct_len, pt, pt_len, ad, ad_len, NULL, nonce, key) != 0) {
        secagg_secure_zero(key, sizeof(key)); secagg_secure_zero(pt, pt_len); free(pt); free(ct); return SECAGG_ERR_CRYPTO;
    }
    secagg_secure_zero(key, sizeof(key));
    secagg_secure_zero(pt, pt_len);
    free(pt);
    size_t total = ad_len + SECAGG_BOX_NONCE_LEN + 4 + (size_t)ct_len;
    uint8_t *env = (uint8_t *)malloc(total);
    if (!env) { free(ct); return SECAGG_ERR_MEMORY; }
    size_t pos = 0;
    memcpy(env + pos, ad, ad_len); pos += ad_len;
    memcpy(env + pos, nonce, SECAGG_BOX_NONCE_LEN); pos += SECAGG_BOX_NONCE_LEN;
    wr32(env + pos, (uint32_t)ct_len); pos += 4;
    memcpy(env + pos, ct, (size_t)ct_len); pos += (size_t)ct_len;
    free(ct);
    *env_out = env;
    *env_len_out = (uint32_t)pos;
    return SECAGG_OK;
}

int peer_share_decrypt_install(secagg_client_round_t *cr, int sender_id, uint8_t expected_share_type, const uint8_t *env, uint32_t env_len) {
    if (!cr || !env) return SECAGG_ERR_PARAM;
    size_t ad_len = 1 + 1 + SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN + 4 + 4 + 1 + 4 + 1;
    if (env_len < ad_len + SECAGG_BOX_NONCE_LEN + 4) return SECAGG_ERR_PARAM;
    size_t pos = 0;
    if (env[pos++] != SECAGG_PEER_ENV_VERSION) return SECAGG_ERR_PARAM;
    if (env[pos++] != SECAGG_MSG_PEER_SHARE) return SECAGG_ERR_PARAM;
    if (memcmp(env + pos, cr->session_id, SECAGG_SESSION_ID_LEN) != 0) return SECAGG_ERR_PARAM;
    pos += SECAGG_SESSION_ID_LEN;
    if (memcmp(env + pos, cr->round_id, SECAGG_ROUND_ID_LEN) != 0) return SECAGG_ERR_PARAM;
    pos += SECAGG_ROUND_ID_LEN;
    int sender = (int)rd32(env + pos); pos += 4;
    int receiver = (int)rd32(env + pos); pos += 4;
    uint8_t share_type = env[pos++];
    int owner = (int)rd32(env + pos); pos += 4;
    uint8_t share_x = env[pos++];
    if (sender != sender_id || receiver != cr->client_id || share_type != expected_share_type || owner != sender) return SECAGG_ERR_PARAM;
    const uint8_t *nonce = env + pos; pos += SECAGG_BOX_NONCE_LEN;
    uint32_t ct_len = rd32(env + pos); pos += 4;
    if (pos + ct_len != env_len || ct_len <= SECAGG_BOX_MAC_LEN) return SECAGG_ERR_PARAM;
    const uint8_t *ct = env + pos;
    uint8_t key[SECAGG_SEED_LEN];
    int rc = peer_share_derive_key(cr, sender, receiver, key);
    if (rc != SECAGG_OK) return rc;
    size_t pt_cap = ct_len - SECAGG_BOX_MAC_LEN;
    uint8_t *pt = (uint8_t *)malloc(pt_cap);
    if (!pt) { secagg_secure_zero(key, sizeof(key)); return SECAGG_ERR_MEMORY; }
    unsigned long long pt_len = 0;
    if (crypto_aead_xchacha20poly1305_ietf_decrypt(pt, &pt_len, NULL, ct, ct_len, env, ad_len, nonce, key) != 0) {
        secagg_secure_zero(key, sizeof(key)); secagg_secure_zero(pt, pt_cap); free(pt); return SECAGG_ERR_CRYPTO;
    }
    secagg_secure_zero(key, sizeof(key));
    shamir_share_t *share = deserialize_share_local(pt, (uint32_t)pt_len);
    secagg_secure_zero(pt, pt_cap);
    free(pt);
    if (!share) return SECAGG_ERR_PARAM;
    if (share->x != share_x) { shamir_share_free(share); return SECAGG_ERR_PARAM; }
    shamir_share_t **slot = (share_type == SECAGG_SHARE_TYPE_SELF) ? &cr->self_shares[owner] : &cr->rec_shares[owner];
    shamir_share_free(*slot);
    *slot = share;
    return SECAGG_OK;
}
