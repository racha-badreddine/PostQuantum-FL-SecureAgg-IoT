#include <stdlib.h>
#include <string.h>
#include "messages.h"

/*
 * Build the canonical signable byte string for each message type.
 * These functions define the signing domain unambiguously.
 *
 * All return the number of bytes written, or 0 on error.
 */

size_t msg_masked_update_signable(
    const secagg_masked_update_msg_t *msg,
    uint8_t *out,
    size_t   out_cap
) {
    if (!msg || !out || !msg->masked_update) return 0;

    size_t float_bytes = msg->update_len * sizeof(float);
    size_t total = 1 + SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN + 4 + float_bytes;
    if (out_cap < total) return 0;

    size_t pos = 0;
    out[pos++] = MSG_MASKED_UPDATE;
    memcpy(out + pos, msg->session_id, SECAGG_SESSION_ID_LEN); pos += SECAGG_SESSION_ID_LEN;
    memcpy(out + pos, msg->round_id, SECAGG_ROUND_ID_LEN); pos += SECAGG_ROUND_ID_LEN;
    write_u32le(out + pos, (uint32_t)msg->sender_id);       pos += 4;
    memcpy(out + pos, msg->masked_update, float_bytes);     pos += float_bytes;
    return pos;
}

size_t msg_self_reveal_signable(
    const secagg_self_reveal_msg_t *msg,
    uint8_t *out,
    size_t   out_cap
) {
    if (!msg || !out || !msg->enc_share.kem_ciphertext || !msg->enc_share.ciphertext) {
        return 0;
    }

    size_t total = 1 + SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN + 4 + 4
                 + 4 + msg->enc_share.kem_ciphertext_len
                 + SECAGG_BOX_NONCE_LEN
                 + 4 + msg->enc_share.ciphertext_len;
    if (out_cap < total) return 0;

    size_t pos = 0;
    out[pos++] = MSG_SELF_REVEAL;
    memcpy(out + pos, msg->session_id, SECAGG_SESSION_ID_LEN); pos += SECAGG_SESSION_ID_LEN;
    memcpy(out + pos, msg->round_id, SECAGG_ROUND_ID_LEN); pos += SECAGG_ROUND_ID_LEN;
    write_u32le(out + pos, (uint32_t)msg->sender_id);       pos += 4;
    write_u32le(out + pos, (uint32_t)msg->target_id);       pos += 4;

    write_u32le(out + pos, msg->enc_share.kem_ciphertext_len); pos += 4;
    memcpy(out + pos, msg->enc_share.kem_ciphertext,
           msg->enc_share.kem_ciphertext_len);
    pos += msg->enc_share.kem_ciphertext_len;

    memcpy(out + pos, msg->enc_share.nonce, SECAGG_BOX_NONCE_LEN);
    pos += SECAGG_BOX_NONCE_LEN;

    write_u32le(out + pos, msg->enc_share.ciphertext_len); pos += 4;
    memcpy(out + pos, msg->enc_share.ciphertext,
           msg->enc_share.ciphertext_len);
    pos += msg->enc_share.ciphertext_len;

    return pos;
}

size_t msg_recovery_reveal_signable(
    const secagg_recovery_reveal_msg_t *msg,
    uint8_t *out,
    size_t   out_cap
) {
    if (!msg || !out || !msg->enc_share.kem_ciphertext || !msg->enc_share.ciphertext) {
        return 0;
    }

    size_t total = 1 + SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN + 4 + 4
                 + 4 + msg->enc_share.kem_ciphertext_len
                 + SECAGG_BOX_NONCE_LEN
                 + 4 + msg->enc_share.ciphertext_len;
    if (out_cap < total) return 0;

    size_t pos = 0;
    out[pos++] = MSG_RECOVERY_REVEAL;
    memcpy(out + pos, msg->session_id, SECAGG_SESSION_ID_LEN); pos += SECAGG_SESSION_ID_LEN;
    memcpy(out + pos, msg->round_id, SECAGG_ROUND_ID_LEN); pos += SECAGG_ROUND_ID_LEN;
    write_u32le(out + pos, (uint32_t)msg->sender_id);       pos += 4;
    write_u32le(out + pos, (uint32_t)msg->dropped_client_id); pos += 4;

    write_u32le(out + pos, msg->enc_share.kem_ciphertext_len); pos += 4;
    memcpy(out + pos, msg->enc_share.kem_ciphertext,
           msg->enc_share.kem_ciphertext_len);
    pos += msg->enc_share.kem_ciphertext_len;

    memcpy(out + pos, msg->enc_share.nonce, SECAGG_BOX_NONCE_LEN);
    pos += SECAGG_BOX_NONCE_LEN;

    write_u32le(out + pos, msg->enc_share.ciphertext_len); pos += 4;
    memcpy(out + pos, msg->enc_share.ciphertext,
           msg->enc_share.ciphertext_len);
    pos += msg->enc_share.ciphertext_len;

    return pos;
}
