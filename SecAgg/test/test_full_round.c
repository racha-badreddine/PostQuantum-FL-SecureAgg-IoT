/*
 * End-to-end integration tests with authentication, peer-KEM secret setup,
 * and KEM+AEAD reveal transport.
 *
 * Tests:
 *   A) 10 clients, 0 dropouts
 *   B) 10 clients, 3 dropouts  (aggregate = sum of survivors)
 *   C) 10 clients, 4 dropouts  (abort)
 *   D) Spoofed sender rejected
 *   E) Tampered masked update rejected
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sodium.h>
#include "crypto_core.h"
#include "client_round.h"
#include "server_round.h"
#include "messages.h"

#define N          10
#define UPDATE_LEN 32

static const uint8_t TEST_SESSION_ID[SECAGG_SESSION_ID_LEN] = {2};

typedef struct {
    uint8_t sign_pk[SECAGG_SIGN_PK_LEN];
    uint8_t sign_sk[SECAGG_SIGN_SK_LEN];
    uint8_t box_pk[SECAGG_BOX_PK_LEN];
    uint8_t box_sk[SECAGG_BOX_SK_LEN];
} client_identity_t;

typedef struct {
    secagg_client_round_t cr;
    float update[UPDATE_LEN];
    float masked[UPDATE_LEN];
} round_client_t;

static void gen_identities(client_identity_t ids[N]) {
    for (int i = 0; i < N; i++) {
        if (client_keygen_sign(ids[i].sign_pk, ids[i].sign_sk) != SECAGG_OK) {
            fprintf(stderr, "FATAL: client_keygen_sign failed for client %d\n", i);
            exit(1);
        }
        if (client_keygen_box(ids[i].box_pk, ids[i].box_sk) != SECAGG_OK) {
            fprintf(stderr, "FATAL: client_keygen_box failed for client %d\n", i);
            exit(1);
        }
    }
}

static int install_peer_public_keys(round_client_t clients[N], client_identity_t ids[N]) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            if (i == j) continue;
            secagg_client_pubkey_t pk = { .client_id = j };
            memcpy(pk.sign_pk, ids[j].sign_pk, SECAGG_SIGN_PK_LEN);
            memcpy(pk.box_pk,  ids[j].box_pk,  SECAGG_BOX_PK_LEN);

            int rc = client_round_register_peer_keys(&clients[i].cr, &pk);
            if (rc != SECAGG_OK) {
                printf("FAIL register_peer_keys i=%d j=%d rc=%d\n", i, j, rc);
                return rc;
            }
        }
    }
    return SECAGG_OK;
}

static int establish_all_pairwise_secrets(round_client_t clients[N]) {
    for (int i = 0; i < N; i++) {
        for (int j = i + 1; j < N; j++) {
            uint8_t *kem_ct = NULL;
            uint32_t kem_ct_len = 0;

            int rc = client_round_make_peer_kem_ciphertext(&clients[i].cr, j, &kem_ct, &kem_ct_len);
            if (rc != SECAGG_OK) {
                printf("FAIL make_peer_kem_ciphertext (%d,%d): %d\n", i, j, rc);
                return rc;
            }

            rc = client_round_accept_peer_kem_ciphertext(&clients[j].cr, i, kem_ct, kem_ct_len);
            free(kem_ct);
            if (rc != SECAGG_OK) {
                printf("FAIL accept_peer_kem_ciphertext (%d,%d): %d\n", i, j, rc);
                return rc;
            }
        }
    }
    return SECAGG_OK;
}

static int build_and_distribute_shares(round_client_t clients[N]) {
    shamir_share_t *self_dist[N][N];
    shamir_share_t *rec_dist[N][N];
    memset(self_dist, 0, sizeof(self_dist));
    memset(rec_dist, 0, sizeof(rec_dist));

    for (int i = 0; i < N; i++) {
        int rc = client_round_build_shares(&clients[i].cr);
        if (rc != SECAGG_OK) {
            printf("FAIL client_round_build_shares client=%d rc=%d\n", i, rc);
            return rc;
        }

        /* Transfer ownership: share j from client i goes to client j */
        for (int j = 0; j < N; j++) {
            self_dist[j][i] = clients[i].cr.self_shares[j];
            rec_dist[j][i]  = clients[i].cr.rec_shares[j];
            clients[i].cr.self_shares[j] = NULL;
            clients[i].cr.rec_shares[j]  = NULL;
        }
        clients[i].cr.shares_built = 0;
    }

    /* Install received shares */
    for (int j = 0; j < N; j++) {
        for (int i = 0; i < N; i++) {
            clients[j].cr.self_shares[i] = self_dist[j][i];
            clients[j].cr.rec_shares[i]  = rec_dist[j][i];
        }
        clients[j].cr.shares_built = 1;
    }

    return SECAGG_OK;
}

static int run_round(
    client_identity_t ids[N],
    const int        *dropped_ids,
    int               n_dropped,
    const char       *test_name,
    int               expect_abort
) {
    printf("\n=== %s ===\n", test_name);

    secagg_round_id_t rid;
    secagg_random_bytes(rid, SECAGG_ROUND_ID_LEN);

    uint8_t srv_box_pk[SECAGG_BOX_PK_LEN], srv_box_sk[SECAGG_BOX_SK_LEN];
    if (server_keygen_box(srv_box_pk, srv_box_sk) != SECAGG_OK) {
        printf("FAIL server_keygen_box\n");
        return -1;
    }

    round_client_t clients[N];
    memset(clients, 0, sizeof(clients));

    uint32_t active_bits = 0;
    for (int i = 0; i < N; i++) {
        int drop = 0;
        for (int d = 0; d < n_dropped; d++) {
            if (dropped_ids && dropped_ids[d] == i) {
                drop = 1;
                break;
            }
        }
        if (!drop) active_bits |= (1u << i);
    }

    /* 1) Init clients */
    for (int i = 0; i < N; i++) {
        int rc = client_round_init(&clients[i].cr, i, N, UPDATE_LEN, TEST_SESSION_ID, rid,
                                   ids[i].sign_pk, ids[i].sign_sk,
                                   ids[i].box_pk,  ids[i].box_sk);
        if (rc != SECAGG_OK) {
            printf("FAIL client_round_init %d\n", rc);
            return -1;
        }

        for (int k = 0; k < UPDATE_LEN; k++) {
            clients[i].update[k] = (float)(i * 10 + k) * 0.001f;
        }
    }

    /* 2) Register public keys */
    int rc = install_peer_public_keys(clients, ids);
    if (rc != SECAGG_OK) return -1;

    /* 3) Establish all pairwise secrets using new peer-KEM API */
    rc = establish_all_pairwise_secrets(clients);
    if (rc != SECAGG_OK) return -1;

    /* 4) Build shares and distribute them to recipients */
    rc = build_and_distribute_shares(clients);
    if (rc != SECAGG_OK) return -1;

    /* 5) Mask updates.
     *
     * The production Flower workflow computes secagg_active_bits from the
     * clients selected for this logical round before masked updates are sent.
     * Keep this native test aligned with that path: clients mask only against
     * peers expected to upload in this round.
     */
    for (int i = 0; i < N; i++) {
        memcpy(clients[i].masked, clients[i].update, UPDATE_LEN * sizeof(float));
        rc = client_round_mask_update(&clients[i].cr, clients[i].masked, active_bits);
        if (rc != SECAGG_OK) {
            printf("FAIL client_round_mask_update client=%d rc=%d\n", i, rc);
            return -1;
        }
    }

    /* 6) Init server and register client public keys */
    secagg_server_t srv;
    rc = server_init(&srv, N, UPDATE_LEN, TEST_SESSION_ID, rid, srv_box_pk, srv_box_sk);
    if (rc != SECAGG_OK) {
        printf("FAIL server_init %d\n", rc);
        return -1;
    }

    for (int i = 0; i < N; i++) {
        secagg_client_pubkey_t cpk = { .client_id = i };
        memcpy(cpk.sign_pk, ids[i].sign_pk, SECAGG_SIGN_PK_LEN);
        memcpy(cpk.box_pk,  ids[i].box_pk,  SECAGG_BOX_PK_LEN);

        rc = server_register_client_keys(&srv, &cpk);
        if (rc != SECAGG_OK) {
            printf("FAIL server_register_client_keys %d\n", rc);
            server_destroy(&srv);
            return -1;
        }
    }

    /* 7) Survivors send masked updates */
    int received[N], n_received = 0;
    for (int i = 0; i < N; i++) {
        int drop = 0;
        for (int d = 0; d < n_dropped; d++) {
            if (dropped_ids[d] == i) {
                drop = 1;
                break;
            }
        }
        if (drop) continue;

        secagg_masked_update_msg_t umsg = {0};
        umsg.masked_update = clients[i].masked;

        rc = client_round_make_masked_msg(&clients[i].cr, &umsg);
        if (rc != SECAGG_OK) {
            printf("FAIL make_masked_msg %d\n", rc);
            server_destroy(&srv);
            return -1;
        }

        rc = server_accept_masked_update(&srv, &umsg);
        if (rc != SECAGG_OK) {
            printf("FAIL server_accept_masked %d\n", rc);
            server_destroy(&srv);
            return -1;
        }

        received[n_received++] = i;
    }

    /* 8) Finalize round */
    rc = server_finalize_round(&srv, received, n_received);
    if (rc == SECAGG_ERR_THRESHOLD) {
        if (expect_abort) {
            printf("PASS [abort correctly triggered: %d survivors]\n", n_received);
            server_destroy(&srv);
            for (int i = 0; i < N; i++) client_round_destroy(&clients[i].cr);
            return 0;
        }
        printf("FAIL unexpected abort\n");
        server_destroy(&srv);
        for (int i = 0; i < N; i++) client_round_destroy(&clients[i].cr);
        return -1;
    }
    if (rc != SECAGG_OK) {
        printf("FAIL finalize: %d\n", rc);
        server_destroy(&srv);
        for (int i = 0; i < N; i++) client_round_destroy(&clients[i].cr);
        return -1;
    }
    if (expect_abort) {
        printf("FAIL expected abort but got OK\n");
        server_destroy(&srv);
        for (int i = 0; i < N; i++) client_round_destroy(&clients[i].cr);
        return -1;
    }

    /* 9) Survivors send reveal messages */
    for (int si = 0; si < srv.n_survivors; si++) {
        int s = srv.survivor_ids[si];

        /* Self reveal for each survivor target */
        for (int ti = 0; ti < srv.n_survivors; ti++) {
            int target = srv.survivor_ids[ti];
            secagg_self_reveal_msg_t smsg = {0};

            rc = client_round_make_self_reveal(&clients[s].cr, target, srv_box_pk, &smsg);
            if (rc != SECAGG_OK) {
                printf("FAIL make_self_reveal: %d\n", rc);
                server_destroy(&srv);
                for (int i = 0; i < N; i++) client_round_destroy(&clients[i].cr);
                return -1;
            }

            rc = server_accept_self_reveal(&srv, &smsg);
            transport_encrypted_share_free(&smsg.enc_share);

            if (rc != SECAGG_OK) {
                printf("FAIL server_accept_self: %d\n", rc);
                server_destroy(&srv);
                for (int i = 0; i < N; i++) client_round_destroy(&clients[i].cr);
                return -1;
            }
        }

        /* Recovery reveal for each dropped client */
        for (int di = 0; di < srv.n_dropped; di++) {
            int d = srv.dropped_ids[di];
            secagg_recovery_reveal_msg_t rmsg = {0};

            rc = client_round_make_recovery_reveal(&clients[s].cr, d, srv_box_pk, &rmsg);
            if (rc != SECAGG_OK) {
                printf("FAIL make_recovery_reveal: %d\n", rc);
                server_destroy(&srv);
                for (int i = 0; i < N; i++) client_round_destroy(&clients[i].cr);
                return -1;
            }

            rc = server_accept_recovery_reveal(&srv, &rmsg);
            transport_encrypted_share_free(&rmsg.enc_share);

            if (rc != SECAGG_OK) {
                printf("FAIL server_accept_recovery: %d\n", rc);
                server_destroy(&srv);
                for (int i = 0; i < N; i++) client_round_destroy(&clients[i].cr);
                return -1;
            }
        }
    }

    /* 10) Recover aggregate */
    float result[UPDATE_LEN];
    rc = server_recover_aggregate(&srv, result);
    if (rc != SECAGG_OK) {
        printf("FAIL recover: %d\n", rc);
        server_destroy(&srv);
        for (int i = 0; i < N; i++) client_round_destroy(&clients[i].cr);
        return -1;
    }

    /* Expected = sum of survivors only */
    float expected[UPDATE_LEN] = {0};
    for (int si = 0; si < srv.n_survivors; si++) {
        int s = srv.survivor_ids[si];
        for (int k = 0; k < UPDATE_LEN; k++) {
            expected[k] += clients[s].update[k];
        }
    }

    float max_err = 0.0f;
    for (int k = 0; k < UPDATE_LEN; k++) {
        float e = fabsf(result[k] - expected[k]);
        if (e > max_err) max_err = e;
    }

    printf("Survivors=%d Dropped=%d | max_err=%.2e %s\n",
           srv.n_survivors, srv.n_dropped, max_err,
           max_err < 1e-4f ? "PASS" : "FAIL");
    if (max_err >= 1e-4f) {
        int first = -1;
        for (int k = 0; k < UPDATE_LEN; k++) {
            float e = fabsf(result[k] - expected[k]);
            if (e >= 1e-4f) {
                first = k;
                break;
            }
        }
        printf("FAIL detail: threshold=%d dropped=[", SECAGG_THRESHOLD);
        for (int d = 0; d < srv.n_dropped; d++) {
            printf("%s%d", d ? "," : "", srv.dropped_ids[d]);
        }
        printf("] survivors=[");
        for (int si = 0; si < srv.n_survivors; si++) {
            printf("%s%d", si ? "," : "", srv.survivor_ids[si]);
        }
        printf("] first_mismatch=%d", first);
        if (first >= 0) {
            printf(" expected=%.9f actual=%.9f residual=%.9f",
                   expected[first], result[first], result[first] - expected[first]);
        }
        printf("\n");
    }

    server_destroy(&srv);
    for (int i = 0; i < N; i++) client_round_destroy(&clients[i].cr);

    return max_err < 1e-4f ? 0 : -1;
}

/* ── Negative tests ────────────────────────────────────────────── */

static int test_spoofed_sender_rejected(client_identity_t ids[N]) {
    printf("\n=== spoofed sender rejected ===\n");

    secagg_round_id_t rid;
    secagg_random_bytes(rid, SECAGG_ROUND_ID_LEN);

    uint8_t srv_box_pk[SECAGG_BOX_PK_LEN], srv_box_sk[SECAGG_BOX_SK_LEN];
    server_keygen_box(srv_box_pk, srv_box_sk);

    secagg_server_t srv;
    server_init(&srv, N, UPDATE_LEN, TEST_SESSION_ID, rid, srv_box_pk, srv_box_sk);

    for (int i = 0; i < N; i++) {
        secagg_client_pubkey_t cpk = { .client_id = i };
        memcpy(cpk.sign_pk, ids[i].sign_pk, SECAGG_SIGN_PK_LEN);
        memcpy(cpk.box_pk,  ids[i].box_pk,  SECAGG_BOX_PK_LEN);
        server_register_client_keys(&srv, &cpk);
    }

    float fake_update[UPDATE_LEN];
    for (int k = 0; k < UPDATE_LEN; k++) fake_update[k] = 0.0f;

    secagg_masked_update_msg_t msg = {0};
    msg.msg_type      = MSG_MASKED_UPDATE;
    msg.sender_id     = 1; /* claims to be client 1 */
    msg.update_len    = UPDATE_LEN;
    msg.masked_update = fake_update;
    memcpy(msg.session_id, TEST_SESSION_ID, SECAGG_SESSION_ID_LEN);
    memcpy(msg.round_id, rid, SECAGG_ROUND_ID_LEN);

    size_t sb_cap = 1 + SECAGG_SESSION_ID_LEN + SECAGG_ROUND_ID_LEN + 4 + UPDATE_LEN * 4;
    uint8_t *sb = malloc(sb_cap);
    size_t sb_len = msg_masked_update_signable(&msg, sb, sb_cap);

    size_t sig_len = 0;
    transport_sign(sb, sb_len, ids[0].sign_sk, msg.signature, &sig_len); /* wrong key */
    msg.sig_len = (uint32_t)sig_len;
    free(sb);

    int rc = server_accept_masked_update(&srv, &msg);
    int pass = (rc == SECAGG_ERR_CRYPTO);

    printf("%s [spoofed_sender_rejected]\n", pass ? "PASS" : "FAIL");
    server_destroy(&srv);
    return pass ? 0 : -1;
}

static int test_tampered_update_rejected(client_identity_t ids[N]) {
    printf("\n=== tampered masked update rejected ===\n");

    secagg_round_id_t rid;
    secagg_random_bytes(rid, SECAGG_ROUND_ID_LEN);

    uint8_t srv_box_pk[SECAGG_BOX_PK_LEN], srv_box_sk[SECAGG_BOX_SK_LEN];
    server_keygen_box(srv_box_pk, srv_box_sk);

    secagg_server_t srv;
    server_init(&srv, N, UPDATE_LEN, TEST_SESSION_ID, rid, srv_box_pk, srv_box_sk);

    for (int i = 0; i < N; i++) {
        secagg_client_pubkey_t cpk = { .client_id = i };
        memcpy(cpk.sign_pk, ids[i].sign_pk, SECAGG_SIGN_PK_LEN);
        memcpy(cpk.box_pk,  ids[i].box_pk,  SECAGG_BOX_PK_LEN);
        server_register_client_keys(&srv, &cpk);
    }

    secagg_client_round_t cr;
    if (client_round_init(&cr, 0, N, UPDATE_LEN, TEST_SESSION_ID, rid,
                          ids[0].sign_pk, ids[0].sign_sk,
                          ids[0].box_pk,  ids[0].box_sk) != SECAGG_OK) {
        printf("FAIL [tampered_update_rejected] init\n");
        server_destroy(&srv);
        return -1;
    }

    for (int j = 1; j < N; j++) {
        secagg_client_pubkey_t pk = { .client_id = j };
        memcpy(pk.sign_pk, ids[j].sign_pk, SECAGG_SIGN_PK_LEN);
        memcpy(pk.box_pk,  ids[j].box_pk,  SECAGG_BOX_PK_LEN);
        if (client_round_register_peer_keys(&cr, &pk) != SECAGG_OK) {
            printf("FAIL [tampered_update_rejected] register_peer_keys\n");
            client_round_destroy(&cr);
            server_destroy(&srv);
            return -1;
        }
    }

    /* Establish pairwise secrets for client 0 against all j>0 */
    for (int j = 1; j < N; j++) {
        uint8_t *kem_ct = NULL;
        uint32_t kem_ct_len = 0;

        int rc = client_round_make_peer_kem_ciphertext(&cr, j, &kem_ct, &kem_ct_len);
        if (rc != SECAGG_OK) {
            printf("FAIL [tampered_update_rejected] make_peer_kem_ciphertext\n");
            client_round_destroy(&cr);
            server_destroy(&srv);
            return -1;
        }

        /* We only need client 0's local secret registration in this test */
        free(kem_ct);
    }

    if (client_round_build_shares(&cr) != SECAGG_OK) {
        printf("FAIL [tampered_update_rejected] build_shares\n");
        client_round_destroy(&cr);
        server_destroy(&srv);
        return -1;
    }

    float update[UPDATE_LEN];
    for (int k = 0; k < UPDATE_LEN; k++) update[k] = 0.1f;

    uint32_t all_active = (1u << N) - 1;
    if (client_round_mask_update(&cr, update, all_active) != SECAGG_OK) {
        printf("FAIL [tampered_update_rejected] mask_update\n");
        client_round_destroy(&cr);
        server_destroy(&srv);
        return -1;
    }

    secagg_masked_update_msg_t msg = {0};
    msg.masked_update = update;
    client_round_make_masked_msg(&cr, &msg);

    /* Tamper after signing */
    update[0] += 1.0f;

    int rc = server_accept_masked_update(&srv, &msg);
    int pass = (rc == SECAGG_ERR_CRYPTO);

    printf("%s [tampered_update_rejected]\n", pass ? "PASS" : "FAIL");

    client_round_destroy(&cr);
    server_destroy(&srv);
    return pass ? 0 : -1;
}

int main(void) {
    if (secagg_crypto_init() != SECAGG_OK) {
        fprintf(stderr, "sodium init failed\n");
        return 1;
    }

    client_identity_t ids[N];
    gen_identities(ids);

    int rc = 0;
    int drop_order[] = {0, 1, 4, 7, 8, 2, 3, 5, 6, 9};
    int max_tolerated_dropouts = N - SECAGG_THRESHOLD;

    for (int n_drop = 0; n_drop <= max_tolerated_dropouts; n_drop++) {
        char name[96];
        snprintf(
            name,
            sizeof(name),
            "threshold=%d, %d dropouts (expect success)",
            SECAGG_THRESHOLD,
            n_drop
        );
        rc |= run_round(ids, n_drop ? drop_order : NULL, n_drop, name, 0);
    }

    if (max_tolerated_dropouts + 1 <= N) {
        char name[96];
        snprintf(
            name,
            sizeof(name),
            "threshold=%d, %d dropouts (expect abort)",
            SECAGG_THRESHOLD,
            max_tolerated_dropouts + 1
        );
        rc |= run_round(ids, drop_order, max_tolerated_dropouts + 1, name, 1);
    }

    rc |= test_spoofed_sender_rejected(ids);
    rc |= test_tampered_update_rejected(ids);

    printf("\n%s\n", rc == 0 ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return rc == 0 ? 0 : 1;
}
