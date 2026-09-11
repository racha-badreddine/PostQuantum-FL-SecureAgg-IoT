/*
 * Tests pairwise mask cancellation:
 * If clients i and j both apply their masks to a zero vector,
 * the sum of their masked vectors should equal zero (masks cancel).
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "masks.h"
#include "crypto_core.h"

#define UPDATE_LEN 64

static const uint8_t TEST_SESSION_ID[SECAGG_SESSION_ID_LEN] = {3};
static const uint8_t TEST_SESSION_ID_2[SECAGG_SESSION_ID_LEN] = {4};

int main(void) {
    secagg_crypto_init();

    secagg_round_id_t rid;
    secagg_random_bytes(rid, SECAGG_ROUND_ID_LEN);

    /* Simulate shared secret between clients 0 and 1 */
    uint8_t shared[SECAGG_SHARED_SECRET_LEN];
    secagg_random_bytes(shared, SECAGG_SHARED_SECRET_LEN);

    secagg_mask_state_t c0, c1;
    masks_init(&c0, 0, 2, UPDATE_LEN, TEST_SESSION_ID, rid);
    masks_init(&c1, 1, 2, UPDATE_LEN, TEST_SESSION_ID, rid);

    masks_register_peer_secret(&c0, 1, shared);
    masks_register_peer_secret(&c1, 0, shared);

    /* Both start with zero updates */
    float u0[UPDATE_LEN], u1[UPDATE_LEN];
    memset(u0, 0, sizeof(u0));
    memset(u1, 0, sizeof(u1));

    uint32_t active = (1u << 0) | (1u << 1);
    masks_apply(&c0, u0, active);
    masks_apply(&c1, u1, active);

    /* Sum should equal sum of self-masks only (pairwise cancel) */
    float pairwise_sum[UPDATE_LEN];
    for (int k = 0; k < UPDATE_LEN; k++)
        pairwise_sum[k] = u0[k] + u1[k];

    /* Recompute self-masks */
    float b0[UPDATE_LEN], b1[UPDATE_LEN];
    masks_expand_self(&c0, b0);
    masks_expand_self(&c1, b1);

    float expected[UPDATE_LEN];
    for (int k = 0; k < UPDATE_LEN; k++)
        expected[k] = b0[k] + b1[k];

    float max_err = 0.0f;
    for (int k = 0; k < UPDATE_LEN; k++) {
        float e = fabsf(pairwise_sum[k] - expected[k]);
        if (e > max_err) max_err = e;
    }

    printf("Pairwise cancellation test: max_err = %.2e %s\n",
           max_err, max_err < 1e-6f ? "PASS" : "FAIL");

    masks_destroy(&c0);
    masks_destroy(&c1);
    if (max_err >= 1e-6f) return 1;

    secagg_round_id_t rid2;
    secagg_random_bytes(rid2, SECAGG_ROUND_ID_LEN);
    while (memcmp(rid, rid2, SECAGG_ROUND_ID_LEN) == 0) {
        secagg_random_bytes(rid2, SECAGG_ROUND_ID_LEN);
    }

    secagg_mask_state_t f0;
    masks_init(&f0, 0, 2, UPDATE_LEN, TEST_SESSION_ID, rid);
    masks_register_peer_secret(&f0, 1, shared);

    float pw_r1[UPDATE_LEN], pw_r2[UPDATE_LEN];
    masks_expand_pairwise(&f0, 1, pw_r1);
    masks_prepare_round(&f0, rid2);
    masks_expand_pairwise(&f0, 1, pw_r2);

    int pairwise_differs = 0;
    for (int k = 0; k < UPDATE_LEN; k++) {
        if (pw_r1[k] != pw_r2[k]) {
            pairwise_differs = 1;
            break;
        }
    }
    printf("Pairwise round freshness test: %s\n", pairwise_differs ? "PASS" : "FAIL");

    secagg_mask_state_t f_session;
    masks_init(&f_session, 0, 2, UPDATE_LEN, TEST_SESSION_ID_2, rid);
    masks_register_peer_secret(&f_session, 1, shared);
    float pw_session[UPDATE_LEN];
    masks_expand_pairwise(&f_session, 1, pw_session);
    int session_differs = 0;
    for (int k = 0; k < UPDATE_LEN; k++) {
        if (pw_r1[k] != pw_session[k]) {
            session_differs = 1;
            break;
        }
    }
    printf("Pairwise session separation test: %s\n", session_differs ? "PASS" : "FAIL");

    secagg_mask_state_t s0;
    masks_init(&s0, 0, 2, UPDATE_LEN, TEST_SESSION_ID, rid);
    float self_r1[UPDATE_LEN], self_r2[UPDATE_LEN];
    masks_expand_self(&s0, self_r1);
    masks_prepare_round(&s0, rid2);
    masks_expand_self(&s0, self_r2);

    int self_differs = 0;
    for (int k = 0; k < UPDATE_LEN; k++) {
        if (self_r1[k] != self_r2[k]) {
            self_differs = 1;
            break;
        }
    }
    printf("Self-mask freshness test: %s\n", self_differs ? "PASS" : "FAIL");

    masks_destroy(&f0);
    masks_destroy(&f_session);
    masks_destroy(&s0);
    return (pairwise_differs && session_differs && self_differs) ? 0 : 1;
}
