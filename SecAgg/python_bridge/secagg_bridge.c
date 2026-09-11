/**
 * secagg_bridge.c — Implementation of the Python-facing SecAgg API.
 *
 * The bridge now exposes both:
 *   - lower-level client/server round handles for real workflow integration
 *   - the older all-in-one simulator kept for compatibility
 */

/* SECAGG_BRIDGE_BUILD is passed by CMake via -D; no need to redefine here. */
#include "secagg_bridge.h"

#include "../include/crypto_core.h"
#include "../include/client_round.h"
#include "../include/server_round.h"
#include "../include/messages.h"
#include "../include/transport.h"
#include "../include/peer_transport.h"
#include "../include/secret_sharing.h"
#include "../include/types.h"
#include "../include/crypto.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdarg.h>

/* ── Error reporting ──────────────────────────────────────────────────────── */

static char s_last_error[512] = {0};

static void set_error(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(s_last_error, sizeof(s_last_error), fmt, ap);
    va_end(ap);
}

const char *secagg_sim_last_error(void) {
    return s_last_error;
}

/* ── Simulation context ───────────────────────────────────────────────────── */

struct secagg_sim {
    int      n_clients;
    uint32_t update_len;
    uint8_t  session_id[SECAGG_SESSION_ID_LEN];
    uint8_t  round_id[SECAGG_ROUND_ID_LEN];

    /* Server ML-KEM keypair */
    uint8_t srv_box_pk[SECAGG_BOX_PK_LEN];
    uint8_t srv_box_sk[SECAGG_BOX_SK_LEN];

    /* Per-client public keypairs (for server registration and reveal signing) */
    uint8_t sign_pk[SECAGG_MAX_CLIENTS][SECAGG_SIGN_PK_LEN];
    uint8_t sign_sk[SECAGG_MAX_CLIENTS][SECAGG_SIGN_SK_LEN];
    uint8_t box_pk [SECAGG_MAX_CLIENTS][SECAGG_BOX_PK_LEN];
    uint8_t box_sk [SECAGG_MAX_CLIENTS][SECAGG_BOX_SK_LEN];

    /* Per-client round state (heap-allocated array of n_clients entries) */
    secagg_client_round_t *clients;

    /* Server aggregation state */
    secagg_server_t server;

    /* Participant tracking */
    int active_bits;            /* bitmask: bit i set → client i participates */
    int received_ids[SECAGG_MAX_CLIENTS];
    int n_received;

    int setup_done;
    int participants_set;
};

struct secagg_client_handle {
    secagg_client_round_t round;
};

struct secagg_server_handle {
    secagg_server_t round;
};

static int share_secret_len_for_payload(const uint8_t *data, uint32_t len, size_t *secret_len_out) {
    if (!data || !secret_len_out || len < SECAGG_SERIALIZED_SHARE_HEADER_LEN) {
        return SECAGG_ERR_PARAM;
    }
    uint32_t secret_len = read_u32le(data + 1);
    if ((size_t)len != (size_t)SECAGG_SERIALIZED_SHARE_HEADER_LEN + (size_t)secret_len) {
        return SECAGG_ERR_PARAM;
    }
    *secret_len_out = (size_t)secret_len;
    return SECAGG_OK;
}

static int serialize_share(const shamir_share_t *share, uint8_t **out, uint32_t *out_len) {
    if (!share || !share->y || !out || !out_len) return SECAGG_ERR_PARAM;
    if (share->secret_len > UINT32_MAX) return SECAGG_ERR_PARAM;

    size_t total = SECAGG_SERIALIZED_SHARE_HEADER_LEN + share->secret_len;
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return SECAGG_ERR_MEMORY;

    buf[0] = share->x;
    write_u32le(buf + 1, (uint32_t)share->secret_len);
    memcpy(buf + SECAGG_SERIALIZED_SHARE_HEADER_LEN, share->y, share->secret_len);

    *out = buf;
    *out_len = (uint32_t)total;
    return SECAGG_OK;
}

static shamir_share_t *deserialize_share(const uint8_t *data, uint32_t len) {
    size_t secret_len = 0;
    if (share_secret_len_for_payload(data, len, &secret_len) != SECAGG_OK) return NULL;

    shamir_share_t *share = shamir_share_alloc(secret_len);
    if (!share) return NULL;

    share->x = data[0];
    memcpy(share->y, data + SECAGG_SERIALIZED_SHARE_HEADER_LEN, secret_len);
    return share;
}

static int install_share(shamir_share_t **slot, const uint8_t *data, uint32_t len) {
    shamir_share_t *share = deserialize_share(data, len);
    if (!share) return SECAGG_ERR_PARAM;
    shamir_share_free(*slot);
    *slot = share;
    return SECAGG_OK;
}

static int export_share(shamir_share_t **slot, uint8_t **out, uint32_t *out_len) {
    if (!slot || !*slot) return SECAGG_ERR_STATE;
    return serialize_share(*slot, out, out_len);
}

static int serialize_reveal_envelope(
    uint8_t msg_type,
    const secagg_session_id_t session_id,
    const secagg_round_id_t round_id,
    int sender_id,
    int target_id,
    const secagg_encrypted_share_t *enc,
    const uint8_t signature[SECAGG_SIG_LEN],
    uint32_t sig_len,
    uint8_t **out,
    uint32_t *out_len
) {
    if (!enc || !enc->kem_ciphertext || !enc->ciphertext || !out || !out_len) return SECAGG_ERR_PARAM;
    if (!session_id) return SECAGG_ERR_PARAM;
    size_t total = 1 + 1 + SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN + 4 + 4
        + 4 + enc->kem_ciphertext_len
        + SECAGG_BOX_NONCE_LEN
        + 4 + enc->ciphertext_len
        + 4 + sig_len;
    if (total > UINT32_MAX) return SECAGG_ERR_PARAM;
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return SECAGG_ERR_MEMORY;
    size_t pos = 0;
    buf[pos++] = 1;
    buf[pos++] = msg_type;
    memcpy(buf + pos, session_id, SECAGG_SESSION_ID_LEN); pos += SECAGG_SESSION_ID_LEN;
    memcpy(buf + pos, round_id, SECAGG_ROUND_ID_LEN); pos += SECAGG_ROUND_ID_LEN;
    write_u32le(buf + pos, (uint32_t)sender_id); pos += 4;
    write_u32le(buf + pos, (uint32_t)target_id); pos += 4;
    write_u32le(buf + pos, enc->kem_ciphertext_len); pos += 4;
    memcpy(buf + pos, enc->kem_ciphertext, enc->kem_ciphertext_len); pos += enc->kem_ciphertext_len;
    memcpy(buf + pos, enc->nonce, SECAGG_BOX_NONCE_LEN); pos += SECAGG_BOX_NONCE_LEN;
    write_u32le(buf + pos, enc->ciphertext_len); pos += 4;
    memcpy(buf + pos, enc->ciphertext, enc->ciphertext_len); pos += enc->ciphertext_len;
    write_u32le(buf + pos, sig_len); pos += 4;
    memcpy(buf + pos, signature, sig_len); pos += sig_len;
    *out = buf;
    *out_len = (uint32_t)pos;
    return SECAGG_OK;
}

static int parse_reveal_envelope(
    const uint8_t *env,
    uint32_t env_len,
    uint8_t expected_msg_type,
    secagg_session_id_t session_id_out,
    secagg_round_id_t round_id_out,
    int *sender_id_out,
    int *target_id_out,
    secagg_encrypted_share_t *enc_out,
    uint8_t signature_out[SECAGG_SIG_LEN],
    uint32_t *sig_len_out
) {
    if (!env || !session_id_out || !sender_id_out || !target_id_out || !enc_out || !signature_out || !sig_len_out) return SECAGG_ERR_PARAM;
    if (env_len < 1 + 1 + SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN + 4 + 4 + 4 + SECAGG_BOX_NONCE_LEN + 4 + 4) return SECAGG_ERR_PARAM;
    memset(enc_out, 0, sizeof(*enc_out));
    size_t pos = 0;
    if (env[pos++] != 1) return SECAGG_ERR_PARAM;
    if (env[pos++] != expected_msg_type) return SECAGG_ERR_PARAM;
    memcpy(session_id_out, env + pos, SECAGG_SESSION_ID_LEN); pos += SECAGG_SESSION_ID_LEN;
    memcpy(round_id_out, env + pos, SECAGG_ROUND_ID_LEN); pos += SECAGG_ROUND_ID_LEN;
    *sender_id_out = (int)read_u32le(env + pos); pos += 4;
    *target_id_out = (int)read_u32le(env + pos); pos += 4;
    uint32_t kem_len = read_u32le(env + pos); pos += 4;
    if (pos + kem_len + SECAGG_BOX_NONCE_LEN + 4 + 4 > env_len) return SECAGG_ERR_PARAM;
    enc_out->kem_ciphertext = (uint8_t *)malloc(kem_len);
    if (!enc_out->kem_ciphertext) return SECAGG_ERR_MEMORY;
    memcpy(enc_out->kem_ciphertext, env + pos, kem_len); pos += kem_len;
    enc_out->kem_ciphertext_len = kem_len;
    memcpy(enc_out->nonce, env + pos, SECAGG_BOX_NONCE_LEN); pos += SECAGG_BOX_NONCE_LEN;
    uint32_t ct_len = read_u32le(env + pos); pos += 4;
    if (pos + ct_len + 4 > env_len) { transport_encrypted_share_free(enc_out); return SECAGG_ERR_PARAM; }
    enc_out->ciphertext = (uint8_t *)malloc(ct_len);
    if (!enc_out->ciphertext) { transport_encrypted_share_free(enc_out); return SECAGG_ERR_MEMORY; }
    memcpy(enc_out->ciphertext, env + pos, ct_len); pos += ct_len;
    enc_out->ciphertext_len = ct_len;
    uint32_t sig_len = read_u32le(env + pos); pos += 4;
    if (sig_len > SECAGG_SIG_LEN || pos + sig_len != env_len) {
        transport_encrypted_share_free(enc_out);
        return SECAGG_ERR_PARAM;
    }
    memcpy(signature_out, env + pos, sig_len);
    *sig_len_out = sig_len;
    return SECAGG_OK;
}

static int generate_client_identity(
    uint8_t sign_pk[SECAGG_SIGN_PK_LEN],
    uint8_t sign_sk[SECAGG_SIGN_SK_LEN],
    uint8_t box_pk[SECAGG_BOX_PK_LEN],
    uint8_t box_sk[SECAGG_BOX_SK_LEN]
) {
    int rc = client_keygen_sign(sign_pk, sign_sk);
    if (rc != SECAGG_OK) return rc;
    return client_keygen_box(box_pk, box_sk);
}

static int parse_identity_blob(
    const uint8_t *identity_data,
    uint32_t identity_len,
    uint8_t sign_pk[SECAGG_SIGN_PK_LEN],
    uint8_t sign_sk[SECAGG_SIGN_SK_LEN],
    uint8_t box_pk[SECAGG_BOX_PK_LEN],
    uint8_t box_sk[SECAGG_BOX_SK_LEN]
) {
    size_t expected = 4 + SECAGG_SIGN_PK_LEN + SECAGG_SIGN_SK_LEN + SECAGG_BOX_PK_LEN + SECAGG_BOX_SK_LEN;
    if (!identity_data || identity_len != expected) return SECAGG_ERR_PARAM;
    if (memcmp(identity_data, "SCI1", 4) != 0) return SECAGG_ERR_PARAM;

    const uint8_t *cursor = identity_data + 4;
    memcpy(sign_pk, cursor, SECAGG_SIGN_PK_LEN);
    cursor += SECAGG_SIGN_PK_LEN;
    memcpy(sign_sk, cursor, SECAGG_SIGN_SK_LEN);
    cursor += SECAGG_SIGN_SK_LEN;
    memcpy(box_pk, cursor, SECAGG_BOX_PK_LEN);
    cursor += SECAGG_BOX_PK_LEN;
    memcpy(box_sk, cursor, SECAGG_BOX_SK_LEN);
    return SECAGG_OK;
}

static size_t serialized_share_field_size(shamir_share_t *const *slot) {
    if (!slot || !*slot) return 1;
    return 1 + 4 + SECAGG_SERIALIZED_SHARE_HEADER_LEN + (*slot)->secret_len;
}

static int append_u32(uint8_t **cursor, uint8_t *end, uint32_t value) {
    if (!cursor || !*cursor || !end || (size_t)(end - *cursor) < 4) return SECAGG_ERR_PARAM;
    write_u32le(*cursor, value);
    *cursor += 4;
    return SECAGG_OK;
}

static int append_bytes(uint8_t **cursor, uint8_t *end, const uint8_t *src, size_t len) {
    if (!cursor || !*cursor || !end || !src || (size_t)(end - *cursor) < len) return SECAGG_ERR_PARAM;
    memcpy(*cursor, src, len);
    *cursor += len;
    return SECAGG_OK;
}

static int append_share_field(uint8_t **cursor, uint8_t *end, shamir_share_t *const *slot) {
    if (!cursor || !*cursor || !end) return SECAGG_ERR_PARAM;
    if (!slot || !*slot) {
        if ((size_t)(end - *cursor) < 1) return SECAGG_ERR_PARAM;
        *(*cursor)++ = 0;
        return SECAGG_OK;
    }

    uint8_t *payload = NULL;
    uint32_t payload_len = 0;
    int rc = serialize_share(*slot, &payload, &payload_len);
    if (rc != SECAGG_OK) return rc;

    if ((size_t)(end - *cursor) < 1 + 4 + payload_len) {
        free(payload);
        return SECAGG_ERR_PARAM;
    }

    *(*cursor)++ = 1;
    write_u32le(*cursor, payload_len);
    *cursor += 4;
    memcpy(*cursor, payload, payload_len);
    *cursor += payload_len;
    free(payload);
    return SECAGG_OK;
}

static int read_u32_field(const uint8_t **cursor, const uint8_t *end, uint32_t *value_out) {
    if (!cursor || !*cursor || !end || !value_out || (size_t)(end - *cursor) < 4) return SECAGG_ERR_PARAM;
    *value_out = read_u32le(*cursor);
    *cursor += 4;
    return SECAGG_OK;
}

static int read_bytes_field(const uint8_t **cursor, const uint8_t *end, uint8_t *dst, size_t len) {
    if (!cursor || !*cursor || !end || !dst || (size_t)(end - *cursor) < len) return SECAGG_ERR_PARAM;
    memcpy(dst, *cursor, len);
    *cursor += len;
    return SECAGG_OK;
}

static int read_share_field(const uint8_t **cursor, const uint8_t *end, shamir_share_t **slot) {
    if (!cursor || !*cursor || !end || !slot || (size_t)(end - *cursor) < 1) return SECAGG_ERR_PARAM;

    uint8_t present = *(*cursor)++;
    shamir_share_free(*slot);
    *slot = NULL;
    if (!present) return SECAGG_OK;

    uint32_t payload_len = 0;
    int rc = read_u32_field(cursor, end, &payload_len);
    if (rc != SECAGG_OK || (size_t)(end - *cursor) < payload_len) return SECAGG_ERR_PARAM;

    shamir_share_t *share = deserialize_share(*cursor, payload_len);
    if (!share) return SECAGG_ERR_PARAM;
    *slot = share;
    *cursor += payload_len;
    return SECAGG_OK;
}

/* ── Init ─────────────────────────────────────────────────────────────────── */

int secagg_sim_crypto_init(void) {
    return secagg_crypto_init();
}

void secagg_buffer_free(void *ptr) {
    if (ptr) free(ptr);
}

int secagg_sign_keygen(
    uint8_t **sign_pk_out,
    uint32_t *sign_pk_len_out,
    uint8_t **sign_sk_out,
    uint32_t *sign_sk_len_out
) {
    if (!sign_pk_out || !sign_pk_len_out || !sign_sk_out || !sign_sk_len_out) {
        return SECAGG_ERR_PARAM;
    }

    uint8_t *pk = (uint8_t *)malloc(SECAGG_SIGN_PK_LEN);
    uint8_t *sk = (uint8_t *)malloc(SECAGG_SIGN_SK_LEN);
    if (!pk || !sk) {
        if (pk) free(pk);
        if (sk) free(sk);
        return SECAGG_ERR_MEMORY;
    }

    size_t pk_len = SECAGG_SIGN_PK_LEN;
    size_t sk_len = SECAGG_SIGN_SK_LEN;
    int rc = dilithium_generate_keypair(pk, &pk_len, sk, &sk_len);
    if (rc != 0) {
        secagg_secure_zero(sk, SECAGG_SIGN_SK_LEN);
        free(pk);
        free(sk);
        return SECAGG_ERR_CRYPTO;
    }

    *sign_pk_out = pk;
    *sign_pk_len_out = (uint32_t)pk_len;
    *sign_sk_out = sk;
    *sign_sk_len_out = (uint32_t)sk_len;
    return SECAGG_OK;
}

int secagg_sign_message(
    const uint8_t *msg,
    uint32_t msg_len,
    const uint8_t *sign_sk,
    uint32_t sign_sk_len,
    uint8_t **sig_out,
    uint32_t *sig_len_out
) {
    if (!msg || !sign_sk || !sig_out || !sig_len_out) return SECAGG_ERR_PARAM;
    if (sign_sk_len != SECAGG_SIGN_SK_LEN) return SECAGG_ERR_PARAM;

    uint8_t *sig = (uint8_t *)malloc(SECAGG_SIG_LEN);
    if (!sig) return SECAGG_ERR_MEMORY;

    size_t actual_sig_len = SECAGG_SIG_LEN;
    int rc = dilithium_sign(msg, (size_t)msg_len, sign_sk, (size_t)sign_sk_len, sig, &actual_sig_len);
    if (rc != 0) {
        free(sig);
        return SECAGG_ERR_CRYPTO;
    }

    *sig_out = sig;
    *sig_len_out = (uint32_t)actual_sig_len;
    return SECAGG_OK;
}

int secagg_verify_message(
    const uint8_t *msg,
    uint32_t msg_len,
    const uint8_t *signature,
    uint32_t sig_len,
    const uint8_t *sign_pk,
    uint32_t sign_pk_len
) {
    if (!msg || !signature || !sign_pk) return SECAGG_ERR_PARAM;
    if (sign_pk_len != SECAGG_SIGN_PK_LEN || sig_len > SECAGG_SIG_LEN) return SECAGG_ERR_PARAM;
    return dilithium_verify(msg, (size_t)msg_len, signature, (size_t)sig_len, sign_pk, (size_t)sign_pk_len) == 0
        ? SECAGG_OK
        : SECAGG_ERR_CRYPTO;
}

secagg_client_handle_t *secagg_client_new(
    int client_id,
    int n_clients,
    uint32_t update_len,
    const uint8_t *session_id,
    const uint8_t *round_id
) {
    if (client_id < 0 || client_id >= n_clients || n_clients < 1 || n_clients > SECAGG_MAX_CLIENTS) {
        set_error("secagg_client_new: invalid client_id=%d n_clients=%d", client_id, n_clients);
        return NULL;
    }
    if (!session_id || !round_id || update_len == 0) {
        set_error("secagg_client_new: invalid session_id/round_id/update_len");
        return NULL;
    }

    secagg_client_handle_t *client = (secagg_client_handle_t *)calloc(1, sizeof(*client));
    if (!client) {
        set_error("secagg_client_new: out of memory");
        return NULL;
    }

    uint8_t sign_pk[SECAGG_SIGN_PK_LEN], sign_sk[SECAGG_SIGN_SK_LEN];
    uint8_t box_pk[SECAGG_BOX_PK_LEN], box_sk[SECAGG_BOX_SK_LEN];
    int rc = generate_client_identity(sign_pk, sign_sk, box_pk, box_sk);
    if (rc != SECAGG_OK) {
        free(client);
        set_error("secagg_client_new: key generation failed: %d", rc);
        return NULL;
    }

    rc = client_round_init(
        &client->round, client_id, n_clients, (size_t)update_len,
        session_id, round_id, sign_pk, sign_sk, box_pk, box_sk
    );
    secagg_secure_zero(sign_sk, sizeof(sign_sk));
    secagg_secure_zero(box_sk, sizeof(box_sk));
    if (rc != SECAGG_OK) {
        free(client);
        set_error("secagg_client_new: client_round_init failed: %d", rc);
        return NULL;
    }

    return client;
}

secagg_client_handle_t *secagg_client_new_with_identity(
    int client_id,
    int n_clients,
    uint32_t update_len,
    const uint8_t *session_id,
    const uint8_t *round_id,
    const uint8_t *identity_data,
    uint32_t identity_len
) {
    if (client_id < 0 || client_id >= n_clients || n_clients < 1 || n_clients > SECAGG_MAX_CLIENTS) {
        set_error("secagg_client_new_with_identity: invalid client_id=%d n_clients=%d", client_id, n_clients);
        return NULL;
    }
    if (!session_id || !round_id || update_len == 0) {
        set_error("secagg_client_new_with_identity: invalid session_id/round_id/update_len");
        return NULL;
    }

    uint8_t sign_pk[SECAGG_SIGN_PK_LEN] = {0};
    uint8_t sign_sk[SECAGG_SIGN_SK_LEN] = {0};
    uint8_t box_pk[SECAGG_BOX_PK_LEN] = {0};
    uint8_t box_sk[SECAGG_BOX_SK_LEN] = {0};
    int rc = parse_identity_blob(identity_data, identity_len, sign_pk, sign_sk, box_pk, box_sk);
    if (rc != SECAGG_OK) {
        set_error("secagg_client_new_with_identity: invalid identity blob");
        return NULL;
    }

    secagg_client_handle_t *client = (secagg_client_handle_t *)calloc(1, sizeof(*client));
    if (!client) {
        set_error("secagg_client_new_with_identity: out of memory");
        return NULL;
    }

    rc = client_round_init(
        &client->round, client_id, n_clients, (size_t)update_len,
        session_id, round_id, sign_pk, sign_sk, box_pk, box_sk
    );
    if (rc != SECAGG_OK) {
        free(client);
        set_error("secagg_client_new_with_identity: client_round_init failed: %d", rc);
        return NULL;
    }

    return client;
}

void secagg_client_free(secagg_client_handle_t *client) {
    if (!client) return;
    client_round_destroy(&client->round);
    free(client);
}

int secagg_client_get_public_keys(
    const secagg_client_handle_t *client,
    uint8_t *sign_pk_out,
    uint32_t sign_pk_cap,
    uint8_t *box_pk_out,
    uint32_t box_pk_cap
) {
    if (!client || !sign_pk_out || !box_pk_out) return SECAGG_ERR_PARAM;
    if (sign_pk_cap < SECAGG_SIGN_PK_LEN || box_pk_cap < SECAGG_BOX_PK_LEN) return SECAGG_ERR_PARAM;
    memcpy(sign_pk_out, client->round.sign_pk, SECAGG_SIGN_PK_LEN);
    memcpy(box_pk_out, client->round.box_pk, SECAGG_BOX_PK_LEN);
    return SECAGG_OK;
}

int secagg_client_register_peer_keys(
    secagg_client_handle_t *client,
    int peer_id,
    const uint8_t *sign_pk,
    uint32_t sign_pk_len,
    const uint8_t *box_pk,
    uint32_t box_pk_len
) {
    if (!client || !sign_pk || !box_pk) return SECAGG_ERR_PARAM;
    if (sign_pk_len != SECAGG_SIGN_PK_LEN || box_pk_len != SECAGG_BOX_PK_LEN) return SECAGG_ERR_PARAM;

    secagg_client_pubkey_t peer = {0};
    peer.client_id = peer_id;
    memcpy(peer.sign_pk, sign_pk, SECAGG_SIGN_PK_LEN);
    memcpy(peer.box_pk, box_pk, SECAGG_BOX_PK_LEN);
    return client_round_register_peer_keys(&client->round, &peer);
}

int secagg_client_make_peer_kem_ciphertext(
    secagg_client_handle_t *client,
    int peer_id,
    uint8_t **kem_ct_out,
    uint32_t *kem_ct_len_out
) {
    if (!client) return SECAGG_ERR_PARAM;
    return client_round_make_peer_kem_ciphertext(&client->round, peer_id, kem_ct_out, kem_ct_len_out);
}

int secagg_client_make_peer_kem_envelope(
    secagg_client_handle_t *client,
    int peer_id,
    uint8_t **env_out,
    uint32_t *env_len_out
) {
    if (!client || !env_out || !env_len_out) return SECAGG_ERR_PARAM;
    return peer_kem_make_envelope(&client->round, peer_id, env_out, env_len_out);
}

int secagg_client_accept_peer_kem_ciphertext(
    secagg_client_handle_t *client,
    int peer_id,
    const uint8_t *kem_ct,
    uint32_t kem_ct_len
) {
    if (!client) return SECAGG_ERR_PARAM;
    return client_round_accept_peer_kem_ciphertext(&client->round, peer_id, kem_ct, kem_ct_len);
}

int secagg_client_accept_peer_kem_envelope(
    secagg_client_handle_t *client,
    int peer_id,
    const uint8_t *env,
    uint32_t env_len
) {
    if (!client || !env) return SECAGG_ERR_PARAM;
    return peer_kem_accept_envelope(&client->round, peer_id, env, env_len);
}

int secagg_client_build_shares(secagg_client_handle_t *client) {
    if (!client) return SECAGG_ERR_PARAM;
    return client_round_build_shares(&client->round);
}

int secagg_client_prepare_next_round(
    secagg_client_handle_t *client,
    const uint8_t *round_id
) {
    if (!client || !round_id) return SECAGG_ERR_PARAM;
    return client_round_prepare_next_round(&client->round, round_id);
}

int secagg_client_export_self_share(
    secagg_client_handle_t *client,
    int recipient_id,
    uint8_t **share_out,
    uint32_t *share_len_out
) {
    if (!client || recipient_id < 0 || recipient_id >= client->round.n_clients) return SECAGG_ERR_PARAM;
    return export_share(&client->round.self_shares[recipient_id], share_out, share_len_out);
}

int secagg_client_export_encrypted_self_share(
    secagg_client_handle_t *client,
    int recipient_id,
    uint8_t **env_out,
    uint32_t *env_len_out
) {
    if (!client || recipient_id < 0 || recipient_id >= client->round.n_clients) return SECAGG_ERR_PARAM;
    return peer_share_encrypt(&client->round, recipient_id, SECAGG_SHARE_TYPE_SELF, env_out, env_len_out);
}

int secagg_client_export_recovery_share(
    secagg_client_handle_t *client,
    int recipient_id,
    uint8_t **share_out,
    uint32_t *share_len_out
) {
    if (!client || recipient_id < 0 || recipient_id >= client->round.n_clients) return SECAGG_ERR_PARAM;
    return export_share(&client->round.rec_shares[recipient_id], share_out, share_len_out);
}

int secagg_client_export_encrypted_recovery_share(
    secagg_client_handle_t *client,
    int recipient_id,
    uint8_t **env_out,
    uint32_t *env_len_out
) {
    if (!client || recipient_id < 0 || recipient_id >= client->round.n_clients) return SECAGG_ERR_PARAM;
    return peer_share_encrypt(&client->round, recipient_id, SECAGG_SHARE_TYPE_RECOVERY, env_out, env_len_out);
}

int secagg_client_install_self_share(
    secagg_client_handle_t *client,
    int owner_id,
    const uint8_t *share_data,
    uint32_t share_len
) {
    if (!client || owner_id < 0 || owner_id >= client->round.n_clients) return SECAGG_ERR_PARAM;
    return install_share(&client->round.self_shares[owner_id], share_data, share_len);
}

int secagg_client_install_encrypted_self_share(
    secagg_client_handle_t *client,
    int sender_id,
    const uint8_t *env,
    uint32_t env_len
) {
    if (!client || !env || sender_id < 0 || sender_id >= client->round.n_clients) return SECAGG_ERR_PARAM;
    return peer_share_decrypt_install(&client->round, sender_id, SECAGG_SHARE_TYPE_SELF, env, env_len);
}

int secagg_client_install_recovery_share(
    secagg_client_handle_t *client,
    int owner_id,
    const uint8_t *share_data,
    uint32_t share_len
) {
    if (!client || owner_id < 0 || owner_id >= client->round.n_clients) return SECAGG_ERR_PARAM;
    return install_share(&client->round.rec_shares[owner_id], share_data, share_len);
}

int secagg_client_install_encrypted_recovery_share(
    secagg_client_handle_t *client,
    int sender_id,
    const uint8_t *env,
    uint32_t env_len
) {
    if (!client || !env || sender_id < 0 || sender_id >= client->round.n_clients) return SECAGG_ERR_PARAM;
    return peer_share_decrypt_install(&client->round, sender_id, SECAGG_SHARE_TYPE_RECOVERY, env, env_len);
}

int secagg_client_make_self_reveal_envelope(
    secagg_client_handle_t *client,
    int target_id,
    const uint8_t *server_box_pk,
    uint32_t server_box_pk_len,
    uint8_t **env_out,
    uint32_t *env_len_out
) {
    if (!client || !server_box_pk || server_box_pk_len != SECAGG_BOX_PK_LEN || !env_out || !env_len_out)
        return SECAGG_ERR_PARAM;
    secagg_self_reveal_msg_t msg;
    memset(&msg, 0, sizeof(msg));
    int rc = client_round_make_self_reveal(&client->round, target_id, server_box_pk, &msg);
    if (rc != SECAGG_OK) return rc;
    rc = serialize_reveal_envelope(
        MSG_SELF_REVEAL,
        msg.session_id,
        msg.round_id,
        msg.sender_id,
        msg.target_id,
        &msg.enc_share,
        msg.signature,
        msg.sig_len,
        env_out,
        env_len_out
    );
    transport_encrypted_share_free(&msg.enc_share);
    return rc;
}

int secagg_client_make_recovery_reveal_envelope(
    secagg_client_handle_t *client,
    int target_id,
    const uint8_t *server_box_pk,
    uint32_t server_box_pk_len,
    uint8_t **env_out,
    uint32_t *env_len_out
) {
    if (!client || !server_box_pk || server_box_pk_len != SECAGG_BOX_PK_LEN || !env_out || !env_len_out)
        return SECAGG_ERR_PARAM;
    secagg_recovery_reveal_msg_t msg;
    memset(&msg, 0, sizeof(msg));
    int rc = client_round_make_recovery_reveal(&client->round, target_id, server_box_pk, &msg);
    if (rc != SECAGG_OK) return rc;
    rc = serialize_reveal_envelope(
        MSG_RECOVERY_REVEAL,
        msg.session_id,
        msg.round_id,
        msg.sender_id,
        msg.dropped_client_id,
        &msg.enc_share,
        msg.signature,
        msg.sig_len,
        env_out,
        env_len_out
    );
    transport_encrypted_share_free(&msg.enc_share);
    return rc;
}

int secagg_client_derive_peer_share_key(
    secagg_client_handle_t *client,
    int sender_id,
    int receiver_id,
    uint8_t *key_out,
    uint32_t key_cap
) {
    if (!client || !key_out || key_cap < SECAGG_SEED_LEN) return SECAGG_ERR_PARAM;
    return peer_share_derive_key(&client->round, sender_id, receiver_id, key_out);
}

int secagg_client_mask_update(
    secagg_client_handle_t *client,
    float *update,
    uint32_t active_bits
) {
    if (!client) return SECAGG_ERR_PARAM;
    return client_round_mask_update(&client->round, update, active_bits);
}

int secagg_client_export_identity(
    const secagg_client_handle_t *client,
    uint8_t **identity_out,
    uint32_t *identity_len_out
) {
    if (!client || !identity_out || !identity_len_out) return SECAGG_ERR_PARAM;

    size_t total = 4 + SECAGG_SIGN_PK_LEN + SECAGG_SIGN_SK_LEN + SECAGG_BOX_PK_LEN + SECAGG_BOX_SK_LEN;
    if (total > UINT32_MAX) return SECAGG_ERR_PARAM;

    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return SECAGG_ERR_MEMORY;

    uint8_t *cursor = buf;
    memcpy(cursor, "SCI1", 4);
    cursor += 4;
    memcpy(cursor, client->round.sign_pk, SECAGG_SIGN_PK_LEN);
    cursor += SECAGG_SIGN_PK_LEN;
    memcpy(cursor, client->round.sign_sk, SECAGG_SIGN_SK_LEN);
    cursor += SECAGG_SIGN_SK_LEN;
    memcpy(cursor, client->round.box_pk, SECAGG_BOX_PK_LEN);
    cursor += SECAGG_BOX_PK_LEN;
    memcpy(cursor, client->round.box_sk, SECAGG_BOX_SK_LEN);

    *identity_out = buf;
    *identity_len_out = (uint32_t)total;
    return SECAGG_OK;
}

int secagg_client_export_state(
    const secagg_client_handle_t *client,
    uint8_t **state_out,
    uint32_t *state_len_out
) {
    if (!client || !state_out || !state_len_out) return SECAGG_ERR_PARAM;

    const secagg_client_round_t *round = &client->round;
    size_t total =
        4 + 4 + 4 + 4 + SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN +
        SECAGG_SIGN_PK_LEN + SECAGG_SIGN_SK_LEN +
        SECAGG_BOX_PK_LEN + SECAGG_BOX_SK_LEN +
        (size_t)SECAGG_MAX_CLIENTS * (4 + SECAGG_SIGN_PK_LEN + SECAGG_BOX_PK_LEN) +
        4 +
        4 + 4 + 4 + SECAGG_SEED_LEN +
        (size_t)SECAGG_MAX_CLIENTS * SECAGG_SEED_LEN +
        4 +
        (size_t)SECAGG_MAX_CLIENTS * SECAGG_SEED_LEN +
        SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN +
        4 + 4;

    for (int i = 0; i < SECAGG_MAX_CLIENTS; i++) {
        total += serialized_share_field_size(&round->self_shares[i]);
        total += serialized_share_field_size(&round->rec_shares[i]);
    }
    if (total > UINT32_MAX) return SECAGG_ERR_PARAM;

    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return SECAGG_ERR_MEMORY;

    uint8_t *cursor = buf;
    uint8_t *end = buf + total;
    int rc = SECAGG_OK;

    rc = append_bytes(&cursor, end, (const uint8_t *)"SCS3", 4);
    if (rc == SECAGG_OK) rc = append_u32(&cursor, end, (uint32_t)round->client_id);
    if (rc == SECAGG_OK) rc = append_u32(&cursor, end, (uint32_t)round->n_clients);
    if (rc == SECAGG_OK) rc = append_u32(&cursor, end, (uint32_t)round->update_len);
    if (rc == SECAGG_OK) rc = append_bytes(&cursor, end, round->session_id, SECAGG_SESSION_ID_LEN);
    if (rc == SECAGG_OK) rc = append_bytes(&cursor, end, round->round_id, SECAGG_ROUND_ID_LEN);
    if (rc == SECAGG_OK) rc = append_bytes(&cursor, end, round->sign_pk, SECAGG_SIGN_PK_LEN);
    if (rc == SECAGG_OK) rc = append_bytes(&cursor, end, round->sign_sk, SECAGG_SIGN_SK_LEN);
    if (rc == SECAGG_OK) rc = append_bytes(&cursor, end, round->box_pk, SECAGG_BOX_PK_LEN);
    if (rc == SECAGG_OK) rc = append_bytes(&cursor, end, round->box_sk, SECAGG_BOX_SK_LEN);

    for (int i = 0; rc == SECAGG_OK && i < SECAGG_MAX_CLIENTS; i++) {
        rc = append_u32(&cursor, end, (uint32_t)round->peer_keys[i].client_id);
        if (rc == SECAGG_OK) rc = append_bytes(&cursor, end, round->peer_keys[i].sign_pk, SECAGG_SIGN_PK_LEN);
        if (rc == SECAGG_OK) rc = append_bytes(&cursor, end, round->peer_keys[i].box_pk, SECAGG_BOX_PK_LEN);
    }

    if (rc == SECAGG_OK) rc = append_u32(&cursor, end, (uint32_t)round->peer_keys_registered);
    if (rc == SECAGG_OK) rc = append_u32(&cursor, end, (uint32_t)round->mask.client_id);
    if (rc == SECAGG_OK) rc = append_u32(&cursor, end, (uint32_t)round->mask.n_clients);
    if (rc == SECAGG_OK) rc = append_u32(&cursor, end, (uint32_t)round->mask.update_len);
    if (rc == SECAGG_OK) rc = append_bytes(&cursor, end, round->mask.self_seed, SECAGG_SEED_LEN);
    for (int i = 0; rc == SECAGG_OK && i < SECAGG_MAX_CLIENTS; i++) {
        rc = append_bytes(&cursor, end, round->mask.pairwise_base_seed[i], SECAGG_SEED_LEN);
    }
    if (rc == SECAGG_OK) rc = append_u32(&cursor, end, round->mask.pairwise_base_mask);
    for (int i = 0; rc == SECAGG_OK && i < SECAGG_MAX_CLIENTS; i++) {
        rc = append_bytes(&cursor, end, round->mask.pairwise_seed[i], SECAGG_SEED_LEN);
    }
    if (rc == SECAGG_OK) rc = append_bytes(&cursor, end, round->mask.session_id, SECAGG_SESSION_ID_LEN);
    if (rc == SECAGG_OK) rc = append_bytes(&cursor, end, round->mask.round_id, SECAGG_ROUND_ID_LEN);
    if (rc == SECAGG_OK) rc = append_u32(&cursor, end, (uint32_t)round->shares_built);
    if (rc == SECAGG_OK) rc = append_u32(&cursor, end, (uint32_t)round->update_masked);

    for (int i = 0; rc == SECAGG_OK && i < SECAGG_MAX_CLIENTS; i++) {
        rc = append_share_field(&cursor, end, &round->self_shares[i]);
    }
    for (int i = 0; rc == SECAGG_OK && i < SECAGG_MAX_CLIENTS; i++) {
        rc = append_share_field(&cursor, end, &round->rec_shares[i]);
    }

    if (rc != SECAGG_OK || cursor != end) {
        free(buf);
        return SECAGG_ERR_PARAM;
    }

    *state_out = buf;
    *state_len_out = (uint32_t)total;
    return SECAGG_OK;
}

secagg_client_handle_t *secagg_client_import_state(
    const uint8_t *state_data,
    uint32_t state_len
) {
    if (!state_data || state_len < 4) {
        set_error("secagg_client_import_state: invalid state payload");
        return NULL;
    }

    const uint8_t *cursor = state_data;
    const uint8_t *end = state_data + state_len;
    int state_version = 0;
    if ((size_t)(end - cursor) >= 4 && memcmp(cursor, "SCS3", 4) == 0) {
        state_version = 3;
    } else if ((size_t)(end - cursor) >= 4 && memcmp(cursor, "SCS2", 4) == 0) {
        state_version = 2;
    } else if ((size_t)(end - cursor) >= 4 && memcmp(cursor, "SCS1", 4) == 0) {
        state_version = 1;
    } else {
        set_error("secagg_client_import_state: unsupported state header");
        return NULL;
    }
    cursor += 4;

    uint32_t client_id = 0, n_clients = 0, update_len = 0;
    int rc = read_u32_field(&cursor, end, &client_id);
    if (rc == SECAGG_OK) rc = read_u32_field(&cursor, end, &n_clients);
    if (rc == SECAGG_OK) rc = read_u32_field(&cursor, end, &update_len);
    if (rc != SECAGG_OK || n_clients < 1 || n_clients > SECAGG_MAX_CLIENTS || client_id >= n_clients || update_len == 0) {
        set_error("secagg_client_import_state: invalid dimensions");
        return NULL;
    }

    secagg_session_id_t session_id = {0};
    secagg_round_id_t round_id = {0};
    uint8_t sign_pk[SECAGG_SIGN_PK_LEN] = {0};
    uint8_t sign_sk[SECAGG_SIGN_SK_LEN] = {0};
    uint8_t box_pk[SECAGG_BOX_PK_LEN] = {0};
    uint8_t box_sk[SECAGG_BOX_SK_LEN] = {0};

    if (state_version >= 3) {
        rc = read_bytes_field(&cursor, end, session_id, SECAGG_SESSION_ID_LEN);
    }
    if (rc == SECAGG_OK) rc = read_bytes_field(&cursor, end, round_id, SECAGG_ROUND_ID_LEN);
    if (rc == SECAGG_OK) rc = read_bytes_field(&cursor, end, sign_pk, SECAGG_SIGN_PK_LEN);
    if (rc == SECAGG_OK) rc = read_bytes_field(&cursor, end, sign_sk, SECAGG_SIGN_SK_LEN);
    if (rc == SECAGG_OK) rc = read_bytes_field(&cursor, end, box_pk, SECAGG_BOX_PK_LEN);
    if (rc == SECAGG_OK) rc = read_bytes_field(&cursor, end, box_sk, SECAGG_BOX_SK_LEN);
    if (rc != SECAGG_OK) {
        set_error("secagg_client_import_state: truncated state");
        return NULL;
    }

    secagg_client_handle_t *client = (secagg_client_handle_t *)calloc(1, sizeof(*client));
    if (!client) {
        set_error("secagg_client_import_state: out of memory");
        return NULL;
    }

    rc = client_round_init(
        &client->round,
        (int)client_id,
        (int)n_clients,
        (size_t)update_len,
        session_id,
        round_id,
        sign_pk,
        sign_sk,
        box_pk,
        box_sk
    );
    if (rc != SECAGG_OK) {
        free(client);
        set_error("secagg_client_import_state: client_round_init failed: %d", rc);
        return NULL;
    }

    for (int i = 0; i < SECAGG_MAX_CLIENTS; i++) {
        uint32_t peer_id = 0;
        rc = read_u32_field(&cursor, end, &peer_id);
        if (rc == SECAGG_OK) rc = read_bytes_field(&cursor, end, client->round.peer_keys[i].sign_pk, SECAGG_SIGN_PK_LEN);
        if (rc == SECAGG_OK) rc = read_bytes_field(&cursor, end, client->round.peer_keys[i].box_pk, SECAGG_BOX_PK_LEN);
        client->round.peer_keys[i].client_id = (int)peer_id;
        if (rc != SECAGG_OK) break;
    }

    uint32_t peer_keys_registered = 0;
    uint32_t mask_client_id = 0;
    uint32_t mask_n_clients = 0;
    uint32_t mask_update_len = 0;
    uint32_t shares_built = 0;
    uint32_t update_masked = 0;

    if (rc == SECAGG_OK) rc = read_u32_field(&cursor, end, &peer_keys_registered);
    if (rc == SECAGG_OK) rc = read_u32_field(&cursor, end, &mask_client_id);
    if (rc == SECAGG_OK) rc = read_u32_field(&cursor, end, &mask_n_clients);
    if (rc == SECAGG_OK) rc = read_u32_field(&cursor, end, &mask_update_len);
    if (rc == SECAGG_OK) rc = read_bytes_field(&cursor, end, client->round.mask.self_seed, SECAGG_SEED_LEN);
    if (state_version >= 2) {
        for (int i = 0; rc == SECAGG_OK && i < SECAGG_MAX_CLIENTS; i++) {
            rc = read_bytes_field(&cursor, end, client->round.mask.pairwise_base_seed[i], SECAGG_SEED_LEN);
        }
        if (rc == SECAGG_OK) rc = read_u32_field(&cursor, end, &client->round.mask.pairwise_base_mask);
    }
    for (int i = 0; rc == SECAGG_OK && i < SECAGG_MAX_CLIENTS; i++) {
        rc = read_bytes_field(&cursor, end, client->round.mask.pairwise_seed[i], SECAGG_SEED_LEN);
        if (state_version == 1 && rc == SECAGG_OK) {
            memcpy(
                client->round.mask.pairwise_base_seed[i],
                client->round.mask.pairwise_seed[i],
                SECAGG_SEED_LEN
            );
        }
    }
    if (state_version == 1) {
        client->round.mask.pairwise_base_mask = peer_keys_registered;
    }
    if (state_version >= 3) {
        if (rc == SECAGG_OK) rc = read_bytes_field(&cursor, end, client->round.mask.session_id, SECAGG_SESSION_ID_LEN);
    } else {
        memcpy(client->round.mask.session_id, session_id, SECAGG_SESSION_ID_LEN);
    }
    if (rc == SECAGG_OK) rc = read_bytes_field(&cursor, end, client->round.mask.round_id, SECAGG_ROUND_ID_LEN);
    if (rc == SECAGG_OK) rc = read_u32_field(&cursor, end, &shares_built);
    if (rc == SECAGG_OK) rc = read_u32_field(&cursor, end, &update_masked);

    client->round.peer_keys_registered = (int)peer_keys_registered;
    client->round.mask.client_id = (int)mask_client_id;
    client->round.mask.n_clients = (int)mask_n_clients;
    client->round.mask.update_len = (size_t)mask_update_len;
    client->round.shares_built = (int)shares_built;
    client->round.update_masked = (int)update_masked;

    for (int i = 0; rc == SECAGG_OK && i < SECAGG_MAX_CLIENTS; i++) {
        rc = read_share_field(&cursor, end, &client->round.self_shares[i]);
    }
    for (int i = 0; rc == SECAGG_OK && i < SECAGG_MAX_CLIENTS; i++) {
        rc = read_share_field(&cursor, end, &client->round.rec_shares[i]);
    }

    if (rc != SECAGG_OK || cursor != end) {
        secagg_client_free(client);
        set_error("secagg_client_import_state: malformed state payload");
        return NULL;
    }

    return client;
}

secagg_server_handle_t *secagg_server_new(
    int n_clients,
    uint32_t update_len,
    const uint8_t *session_id,
    const uint8_t *round_id
) {
    if (n_clients < 1 || n_clients > SECAGG_MAX_CLIENTS || !session_id || !round_id || update_len == 0) {
        set_error("secagg_server_new: invalid args");
        return NULL;
    }

    secagg_server_handle_t *server = (secagg_server_handle_t *)calloc(1, sizeof(*server));
    if (!server) {
        set_error("secagg_server_new: out of memory");
        return NULL;
    }

    uint8_t box_pk[SECAGG_BOX_PK_LEN], box_sk[SECAGG_BOX_SK_LEN];
    int rc = server_keygen_box(box_pk, box_sk);
    if (rc != SECAGG_OK) {
        free(server);
        set_error("secagg_server_new: key generation failed: %d", rc);
        return NULL;
    }

    rc = server_init(&server->round, n_clients, (size_t)update_len, session_id, round_id, box_pk, box_sk);
    secagg_secure_zero(box_sk, sizeof(box_sk));
    if (rc != SECAGG_OK) {
        free(server);
        set_error("secagg_server_new: server_init failed: %d", rc);
        return NULL;
    }

    return server;
}

void secagg_server_free(secagg_server_handle_t *server) {
    if (!server) return;
    server_destroy(&server->round);
    free(server);
}

int secagg_server_get_public_key(
    const secagg_server_handle_t *server,
    uint8_t *box_pk_out,
    uint32_t box_pk_cap
) {
    if (!server || !box_pk_out || box_pk_cap < SECAGG_BOX_PK_LEN) return SECAGG_ERR_PARAM;
    memcpy(box_pk_out, server->round.server_box_pk, SECAGG_BOX_PK_LEN);
    return SECAGG_OK;
}

int secagg_server_register_client_keys(
    secagg_server_handle_t *server,
    int client_id,
    const uint8_t *sign_pk,
    uint32_t sign_pk_len,
    const uint8_t *box_pk,
    uint32_t box_pk_len
) {
    if (!server || !sign_pk || !box_pk) return SECAGG_ERR_PARAM;
    if (sign_pk_len != SECAGG_SIGN_PK_LEN || box_pk_len != SECAGG_BOX_PK_LEN) return SECAGG_ERR_PARAM;

    secagg_client_pubkey_t client_pk = {0};
    client_pk.client_id = client_id;
    memcpy(client_pk.sign_pk, sign_pk, SECAGG_SIGN_PK_LEN);
    memcpy(client_pk.box_pk, box_pk, SECAGG_BOX_PK_LEN);
    return server_register_client_keys(&server->round, &client_pk);
}

int secagg_server_accumulate_masked_update(
    secagg_server_handle_t *server,
    const float *masked_update
) {
    if (!server || !masked_update) return SECAGG_ERR_PARAM;
    for (size_t k = 0; k < server->round.update_len; k++) {
        server->round.masked_sum[k] += masked_update[k];
    }
    return SECAGG_OK;
}

int secagg_server_finalize_round(
    secagg_server_handle_t *server,
    const int *received_ids,
    int n_received
) {
    if (!server) return SECAGG_ERR_PARAM;
    return server_finalize_round(&server->round, received_ids, n_received);
}

int secagg_server_install_self_share(
    secagg_server_handle_t *server,
    int target_id,
    const uint8_t *share_data,
    uint32_t share_len
) {
    if (!server || target_id < 0 || target_id >= server->round.n_clients) return SECAGG_ERR_PARAM;
    server_client_state_t *target = &server->round.clients[target_id];
    if (target->self_share_count >= SECAGG_MAX_CLIENTS) return SECAGG_ERR_PARAM;

    shamir_share_t *share = deserialize_share(share_data, share_len);
    if (!share) return SECAGG_ERR_PARAM;

    target->self_shares[target->self_share_count++] = share;
    return SECAGG_OK;
}

int secagg_server_install_recovery_share(
    secagg_server_handle_t *server,
    int target_id,
    const uint8_t *share_data,
    uint32_t share_len
) {
    if (!server || target_id < 0 || target_id >= server->round.n_clients) return SECAGG_ERR_PARAM;
    server_client_state_t *target = &server->round.clients[target_id];
    if (target->rec_share_count >= SECAGG_MAX_CLIENTS) return SECAGG_ERR_PARAM;

    shamir_share_t *share = deserialize_share(share_data, share_len);
    if (!share) return SECAGG_ERR_PARAM;

    target->rec_shares[target->rec_share_count++] = share;
    return SECAGG_OK;
}

int secagg_server_accept_self_reveal_envelope(
    secagg_server_handle_t *server,
    const uint8_t *env,
    uint32_t env_len
) {
    if (!server || !env) return SECAGG_ERR_PARAM;
    secagg_self_reveal_msg_t msg;
    memset(&msg, 0, sizeof(msg));
    int target = 0;
    int rc = parse_reveal_envelope(
        env,
        env_len,
        MSG_SELF_REVEAL,
        msg.session_id,
        msg.round_id,
        &msg.sender_id,
        &target,
        &msg.enc_share,
        msg.signature,
        &msg.sig_len
    );
    if (rc != SECAGG_OK) return rc;
    msg.msg_type = MSG_SELF_REVEAL;
    msg.target_id = target;
    rc = server_accept_self_reveal(&server->round, &msg);
    transport_encrypted_share_free(&msg.enc_share);
    return rc;
}

int secagg_server_accept_recovery_reveal_envelope(
    secagg_server_handle_t *server,
    const uint8_t *env,
    uint32_t env_len
) {
    if (!server || !env) return SECAGG_ERR_PARAM;
    secagg_recovery_reveal_msg_t msg;
    memset(&msg, 0, sizeof(msg));
    int target = 0;
    int rc = parse_reveal_envelope(
        env,
        env_len,
        MSG_RECOVERY_REVEAL,
        msg.session_id,
        msg.round_id,
        &msg.sender_id,
        &target,
        &msg.enc_share,
        msg.signature,
        &msg.sig_len
    );
    if (rc != SECAGG_OK) return rc;
    msg.msg_type = MSG_RECOVERY_REVEAL;
    msg.dropped_client_id = target;
    rc = server_accept_recovery_reveal(&server->round, &msg);
    transport_encrypted_share_free(&msg.enc_share);
    return rc;
}

int secagg_server_recover_aggregate(
    secagg_server_handle_t *server,
    float *result_out
) {
    if (!server || !result_out) return SECAGG_ERR_PARAM;
    return server_recover_aggregate(&server->round, result_out);
}

/* ── New / Free ───────────────────────────────────────────────────────────── */

secagg_sim_t *secagg_sim_new(int n_clients, uint32_t update_len,
                              const uint8_t *round_id) {
    if (n_clients < 1 || n_clients > SECAGG_MAX_CLIENTS) {
        set_error("secagg_sim_new: n_clients=%d out of range [1,%d]",
                  n_clients, SECAGG_MAX_CLIENTS);
        return NULL;
    }
    if (update_len == 0) {
        set_error("secagg_sim_new: update_len must be > 0");
        return NULL;
    }
    if (!round_id) {
        set_error("secagg_sim_new: round_id is NULL");
        return NULL;
    }

    secagg_sim_t *sim = (secagg_sim_t *)calloc(1, sizeof(secagg_sim_t));
    if (!sim) {
        set_error("secagg_sim_new: out of memory");
        return NULL;
    }

    sim->clients = (secagg_client_round_t *)calloc(
        (size_t)n_clients, sizeof(secagg_client_round_t)
    );
    if (!sim->clients) {
        free(sim);
        set_error("secagg_sim_new: out of memory for client states");
        return NULL;
    }

    sim->n_clients  = n_clients;
    sim->update_len = update_len;
    secagg_random_bytes(sim->session_id, SECAGG_SESSION_ID_LEN);
    memcpy(sim->round_id, round_id, SECAGG_ROUND_ID_LEN);

    return sim;
}

void secagg_sim_free(secagg_sim_t *sim) {
    if (!sim) return;
    if (sim->clients) {
        for (int i = 0; i < sim->n_clients; i++) {
            client_round_destroy(&sim->clients[i]);
        }
        free(sim->clients);
    }
    server_destroy(&sim->server);
    free(sim);
}

/* ── Setup ────────────────────────────────────────────────────────────────── */

int secagg_sim_setup(secagg_sim_t *sim) {
    int rc;
    int n = sim->n_clients;

    /* 1. Server ML-KEM keygen */
    rc = server_keygen_box(sim->srv_box_pk, sim->srv_box_sk);
    if (rc != SECAGG_OK) {
        set_error("server_keygen_box failed: %d", rc);
        return rc;
    }

    /* 2. Per-client keygen */
    for (int i = 0; i < n; i++) {
        rc = client_keygen_sign(sim->sign_pk[i], sim->sign_sk[i]);
        if (rc != SECAGG_OK) {
            set_error("client_keygen_sign[%d] failed: %d", i, rc);
            return rc;
        }
        rc = client_keygen_box(sim->box_pk[i], sim->box_sk[i]);
        if (rc != SECAGG_OK) {
            set_error("client_keygen_box[%d] failed: %d", i, rc);
            return rc;
        }
    }

    /* 3. Initialize server */
    rc = server_init(&sim->server, n, (size_t)sim->update_len,
                     sim->session_id, sim->round_id, sim->srv_box_pk, sim->srv_box_sk);
    if (rc != SECAGG_OK) {
        set_error("server_init failed: %d", rc);
        return rc;
    }

    /* 4. Initialize each client round + register client pubkeys with server */
    for (int i = 0; i < n; i++) {
        rc = client_round_init(
            &sim->clients[i], i, n, (size_t)sim->update_len,
            sim->session_id, sim->round_id,
            sim->sign_pk[i], sim->sign_sk[i],
            sim->box_pk[i],  sim->box_sk[i]
        );
        if (rc != SECAGG_OK) {
            set_error("client_round_init[%d] failed: %d", i, rc);
            return rc;
        }

        secagg_client_pubkey_t cpk;
        cpk.client_id = i;
        memcpy(cpk.sign_pk, sim->sign_pk[i], SECAGG_SIGN_PK_LEN);
        memcpy(cpk.box_pk,  sim->box_pk[i],  SECAGG_BOX_PK_LEN);
        rc = server_register_client_keys(&sim->server, &cpk);
        if (rc != SECAGG_OK) {
            set_error("server_register_client_keys[%d] failed: %d", i, rc);
            return rc;
        }
    }

    /* 5. Each client registers all peer public keys */
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (i == j) continue;
            secagg_client_pubkey_t pk;
            pk.client_id = j;
            memcpy(pk.sign_pk, sim->sign_pk[j], SECAGG_SIGN_PK_LEN);
            memcpy(pk.box_pk,  sim->box_pk[j],  SECAGG_BOX_PK_LEN);
            rc = client_round_register_peer_keys(&sim->clients[i], &pk);
            if (rc != SECAGG_OK) {
                set_error("client_round_register_peer_keys[%d→%d] failed: %d",
                          i, j, rc);
                return rc;
            }
        }
    }

    /* 6. Pairwise ML-KEM secret establishment: i < j, client i initiates */
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            uint8_t *kem_ct     = NULL;
            uint32_t kem_ct_len = 0;

            rc = client_round_make_peer_kem_ciphertext(
                &sim->clients[i], j, &kem_ct, &kem_ct_len
            );
            if (rc != SECAGG_OK) {
                set_error("make_peer_kem_ct(%d,%d) failed: %d", i, j, rc);
                return rc;
            }

            rc = client_round_accept_peer_kem_ciphertext(
                &sim->clients[j], i, kem_ct, kem_ct_len
            );
            free(kem_ct);
            if (rc != SECAGG_OK) {
                set_error("accept_peer_kem_ct(%d,%d) failed: %d", i, j, rc);
                return rc;
            }
        }
    }

    /* 7. Shamir share generation for all clients, then virtual distribution.
     *
     * client i generates shares:
     *   self_shares[j] = share of client i's self-mask seed, addressed to j
     *   rec_shares[j]  = share of client i's recovery secret, addressed to j
     *
     * After distribution, client j holds:
     *   self_shares[i] = client i's share given to j    (for unmasking i's self-mask)
     *   rec_shares[i]  = client i's recovery share given to j  (for dropout recovery)
     */
    shamir_share_t *self_dist[SECAGG_MAX_CLIENTS][SECAGG_MAX_CLIENTS];
    shamir_share_t *rec_dist [SECAGG_MAX_CLIENTS][SECAGG_MAX_CLIENTS];
    memset(self_dist, 0, sizeof(self_dist));
    memset(rec_dist,  0, sizeof(rec_dist));

    for (int i = 0; i < n; i++) {
        rc = client_round_build_shares(&sim->clients[i]);
        if (rc != SECAGG_OK) {
            set_error("client_round_build_shares[%d] failed: %d", i, rc);
            return rc;
        }

        /* Transfer ownership: share j from client i → client j receives it */
        for (int j = 0; j < n; j++) {
            self_dist[j][i] = sim->clients[i].self_shares[j];
            rec_dist [j][i] = sim->clients[i].rec_shares[j];
            sim->clients[i].self_shares[j] = NULL;
            sim->clients[i].rec_shares[j]  = NULL;
        }
        sim->clients[i].shares_built = 0;
    }

    /* Install received shares into each client */
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < n; i++) {
            sim->clients[j].self_shares[i] = self_dist[j][i];
            sim->clients[j].rec_shares[i]  = rec_dist [j][i];
        }
        sim->clients[j].shares_built = 1;
    }

    sim->setup_done = 1;
    return SECAGG_OK;
}

/* ── Set participants ─────────────────────────────────────────────────────── */

int secagg_sim_set_participants(secagg_sim_t *sim,
                                const int *received_ids, int n_received) {
    if (!sim->setup_done) {
        set_error("set_participants: call setup() first");
        return SECAGG_ERR_STATE;
    }
    if (n_received < 0 || n_received > sim->n_clients) {
        set_error("set_participants: n_received=%d out of range", n_received);
        return SECAGG_ERR_PARAM;
    }

    sim->active_bits = 0;
    sim->n_received  = n_received;
    for (int k = 0; k < n_received; k++) {
        int cid = received_ids[k];
        if (cid < 0 || cid >= sim->n_clients) {
            set_error("set_participants: client id %d out of range", cid);
            return SECAGG_ERR_PARAM;
        }
        sim->active_bits |= (1 << cid);
        sim->received_ids[k] = cid;
    }

    sim->participants_set = 1;
    return SECAGG_OK;
}

/* ── Process one client update ────────────────────────────────────────────── */

int secagg_sim_process_update(secagg_sim_t *sim, int client_id, float *update) {
    if (!sim->participants_set) {
        set_error("process_update: call set_participants() first");
        return SECAGG_ERR_STATE;
    }
    if (client_id < 0 || client_id >= sim->n_clients) {
        set_error("process_update: client_id=%d out of range", client_id);
        return SECAGG_ERR_PARAM;
    }
    if (!update) {
        set_error("process_update: update buffer is NULL");
        return SECAGG_ERR_PARAM;
    }

    int rc;

    /* Apply SecAgg mask to the update in-place */
    rc = client_round_mask_update(
        &sim->clients[client_id], update, (uint32_t)sim->active_bits
    );
    if (rc != SECAGG_OK) {
        set_error("client_round_mask_update[%d] failed: %d", client_id, rc);
        return rc;
    }

    /* Build a Dilithium-signed masked-update message and submit to server */
    secagg_masked_update_msg_t umsg;
    memset(&umsg, 0, sizeof(umsg));
    umsg.masked_update = update;   /* points into caller's buffer */

    rc = client_round_make_masked_msg(&sim->clients[client_id], &umsg);
    if (rc != SECAGG_OK) {
        set_error("client_round_make_masked_msg[%d] failed: %d", client_id, rc);
        return rc;
    }

    rc = server_accept_masked_update(&sim->server, &umsg);
    if (rc != SECAGG_OK) {
        set_error("server_accept_masked_update[%d] failed: %d", client_id, rc);
        return rc;
    }

    return SECAGG_OK;
}

/* ── Recovery ─────────────────────────────────────────────────────────────── */

int secagg_sim_recover(secagg_sim_t *sim, float *result) {
    if (!sim->participants_set) {
        set_error("recover: call set_participants() first");
        return SECAGG_ERR_STATE;
    }

    int rc;

    /* Determine survivors and dropouts */
    rc = server_finalize_round(&sim->server, sim->received_ids, sim->n_received);
    if (rc != SECAGG_OK) {
        set_error("server_finalize_round failed: %d (need ≥ %d survivors, got %d)",
                  rc, SECAGG_THRESHOLD, sim->n_received);
        return rc;
    }

    secagg_server_t *srv = &sim->server;

    /*
     * Each surviving client s sends:
     *   - For each surviving client t: a self-reveal of t's self-mask share
     *     (client s holds a Shamir share of client t's self-mask seed,
     *      which the server needs to remove t's self-mask).
     *   - For each dropped client d: a recovery reveal
     *     (client s holds a Shamir share of client d's recovery secret,
     *      which the server needs to reconstruct d's pairwise masks).
     */
    for (int si = 0; si < srv->n_survivors; si++) {
        int s = srv->survivor_ids[si];

        /* Self reveals: s reveals its share of each survivor t's self-mask seed */
        for (int ti = 0; ti < srv->n_survivors; ti++) {
            int t = srv->survivor_ids[ti];

            secagg_self_reveal_msg_t smsg;
            memset(&smsg, 0, sizeof(smsg));

            rc = client_round_make_self_reveal(
                &sim->clients[s], t, sim->srv_box_pk, &smsg
            );
            if (rc != SECAGG_OK) {
                set_error("make_self_reveal(s=%d, t=%d) failed: %d", s, t, rc);
                transport_encrypted_share_free(&smsg.enc_share);
                return rc;
            }

            rc = server_accept_self_reveal(srv, &smsg);
            transport_encrypted_share_free(&smsg.enc_share);
            if (rc != SECAGG_OK) {
                set_error("server_accept_self_reveal(s=%d, t=%d) failed: %d",
                          s, t, rc);
                return rc;
            }
        }

        /* Recovery reveals: s reveals its share of each dropped client d's secret */
        for (int di = 0; di < srv->n_dropped; di++) {
            int d = srv->dropped_ids[di];

            secagg_recovery_reveal_msg_t rmsg;
            memset(&rmsg, 0, sizeof(rmsg));

            rc = client_round_make_recovery_reveal(
                &sim->clients[s], d, sim->srv_box_pk, &rmsg
            );
            if (rc != SECAGG_OK) {
                set_error("make_recovery_reveal(s=%d, d=%d) failed: %d", s, d, rc);
                transport_encrypted_share_free(&rmsg.enc_share);
                return rc;
            }

            rc = server_accept_recovery_reveal(srv, &rmsg);
            transport_encrypted_share_free(&rmsg.enc_share);
            if (rc != SECAGG_OK) {
                set_error("server_accept_recovery_reveal(s=%d, d=%d) failed: %d",
                          s, d, rc);
                return rc;
            }
        }
    }

    /* Reconstruct the unmasked aggregate sum */
    rc = server_recover_aggregate(srv, result);
    if (rc != SECAGG_OK) {
        set_error("server_recover_aggregate failed: %d", rc);
        return rc;
    }

    return SECAGG_OK;
}
