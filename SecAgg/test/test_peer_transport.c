#include <stdio.h>
#include <string.h>
#include <sodium.h>
#include "client_round.h"
#include "peer_transport.h"
#include "crypto_core.h"

static int init_pair(secagg_client_round_t *a, secagg_client_round_t *b, const uint8_t rid[SECAGG_ROUND_ID_LEN]) {
    const uint8_t sid[SECAGG_SESSION_ID_LEN] = {1};
    uint8_t a_sign_pk[SECAGG_SIGN_PK_LEN], a_sign_sk[SECAGG_SIGN_SK_LEN];
    uint8_t b_sign_pk[SECAGG_SIGN_PK_LEN], b_sign_sk[SECAGG_SIGN_SK_LEN];
    uint8_t a_box_pk[SECAGG_BOX_PK_LEN], a_box_sk[SECAGG_BOX_SK_LEN];
    uint8_t b_box_pk[SECAGG_BOX_PK_LEN], b_box_sk[SECAGG_BOX_SK_LEN];
    if (client_keygen_sign(a_sign_pk, a_sign_sk) != SECAGG_OK) return -1;
    if (client_keygen_sign(b_sign_pk, b_sign_sk) != SECAGG_OK) return -1;
    if (client_keygen_box(a_box_pk, a_box_sk) != SECAGG_OK) return -1;
    if (client_keygen_box(b_box_pk, b_box_sk) != SECAGG_OK) return -1;
    if (client_round_init(a, 0, 2, 4, sid, rid, a_sign_pk, a_sign_sk, a_box_pk, a_box_sk) != SECAGG_OK) return -1;
    if (client_round_init(b, 1, 2, 4, sid, rid, b_sign_pk, b_sign_sk, b_box_pk, b_box_sk) != SECAGG_OK) return -1;
    secagg_client_pubkey_t apk = {.client_id = 0};
    secagg_client_pubkey_t bpk = {.client_id = 1};
    memcpy(apk.sign_pk, a_sign_pk, SECAGG_SIGN_PK_LEN);
    memcpy(apk.box_pk, a_box_pk, SECAGG_BOX_PK_LEN);
    memcpy(bpk.sign_pk, b_sign_pk, SECAGG_SIGN_PK_LEN);
    memcpy(bpk.box_pk, b_box_pk, SECAGG_BOX_PK_LEN);
    if (client_round_register_peer_keys(a, &bpk) != SECAGG_OK) return -1;
    if (client_round_register_peer_keys(b, &apk) != SECAGG_OK) return -1;
    uint8_t *env = NULL;
    uint32_t env_len = 0;
    if (peer_kem_make_envelope(a, 1, &env, &env_len) != SECAGG_OK) return -1;
    int rc = peer_kem_accept_envelope(b, 0, env, env_len);
    free(env);
    return rc == SECAGG_OK ? 0 : -1;
}

int main(void) {
    if (secagg_crypto_init() != SECAGG_OK) return 1;
    uint8_t rid1[SECAGG_ROUND_ID_LEN] = {1};
    uint8_t rid2[SECAGG_ROUND_ID_LEN] = {2};
    secagg_client_round_t a1, b1, a2, b2;
    memset(&a1, 0, sizeof(a1));
    memset(&b1, 0, sizeof(b1));
    memset(&a2, 0, sizeof(a2));
    memset(&b2, 0, sizeof(b2));
    if (init_pair(&a1, &b1, rid1) != 0) {
        printf("FAIL [peer_kem_authenticated_setup]\n");
        return 1;
    }

    uint8_t a_to_b[SECAGG_SEED_LEN], b_view[SECAGG_SEED_LEN], b_to_a[SECAGG_SEED_LEN];
    if (peer_share_derive_key(&a1, 0, 1, a_to_b) != SECAGG_OK) return 1;
    if (peer_share_derive_key(&b1, 0, 1, b_view) != SECAGG_OK) return 1;
    if (peer_share_derive_key(&a1, 1, 0, b_to_a) != SECAGG_OK) return 1;
    if (memcmp(a_to_b, b_view, SECAGG_SEED_LEN) != 0) {
        printf("FAIL [same_direction_same_key]\n");
        return 1;
    }
    if (memcmp(a_to_b, b_to_a, SECAGG_SEED_LEN) == 0) {
        printf("FAIL [opposite_directions_differ]\n");
        return 1;
    }
    if (memcmp(a_to_b, a1.mask.pairwise_seed[1], SECAGG_SEED_LEN) == 0) {
        printf("FAIL [share_key_differs_from_mask_key]\n");
        return 1;
    }

    if (init_pair(&a2, &b2, rid1) != 0) return 1;
    memcpy(a2.mask.pairwise_base_seed[1], a1.mask.pairwise_base_seed[1], SECAGG_SEED_LEN);
    a2.mask.pairwise_base_mask |= (1u << 1);
    memcpy(b2.mask.pairwise_base_seed[0], b1.mask.pairwise_base_seed[0], SECAGG_SEED_LEN);
    b2.mask.pairwise_base_mask |= (1u << 0);
    client_round_prepare_next_round(&a2, rid2);
    client_round_prepare_next_round(&b2, rid2);
    uint8_t round2_key[SECAGG_SEED_LEN];
    if (peer_share_derive_key(&a2, 0, 1, round2_key) != SECAGG_OK) return 1;
    if (memcmp(a_to_b, round2_key, SECAGG_SEED_LEN) == 0) {
        printf("FAIL [different_rounds_differ]\n");
        return 1;
    }

    client_round_build_shares(&a1);
    uint8_t *share_env = NULL;
    uint32_t share_env_len = 0;
    if (peer_share_encrypt(&a1, 1, SECAGG_SHARE_TYPE_SELF, &share_env, &share_env_len) != SECAGG_OK) return 1;
    if (peer_share_decrypt_install(&b1, 0, SECAGG_SHARE_TYPE_SELF, share_env, share_env_len) != SECAGG_OK) {
        printf("FAIL [peer_share_decrypt]\n");
        free(share_env);
        return 1;
    }
    share_env[share_env_len - 1] ^= 0x01;
    if (peer_share_decrypt_install(&b1, 0, SECAGG_SHARE_TYPE_SELF, share_env, share_env_len) == SECAGG_OK) {
        printf("FAIL [tampered_peer_share_rejected]\n");
        free(share_env);
        return 1;
    }
    free(share_env);

    printf("PASS [same_direction_same_key]\n");
    printf("PASS [opposite_directions_differ]\n");
    printf("PASS [different_rounds_differ]\n");
    printf("PASS [share_key_differs_from_mask_key]\n");
    printf("PASS [peer_share_envelope]\n");
    client_round_destroy(&a1);
    client_round_destroy(&b1);
    client_round_destroy(&a2);
    client_round_destroy(&b2);
    return 0;
}
