/**
 * secagg_bridge.c — Implementation of the Python-facing SecAgg simulation API.
 *
 * All SecAgg crypto (keygen, KEM, Shamir, masking, reveal, recovery) runs
 * server-side.  In a real deployment each client would run the masking
 * locally; here we demonstrate protocol correctness inside a single process.
 */

/* SECAGG_BRIDGE_BUILD is passed by CMake via -D; no need to redefine here. */
#include "secagg_bridge.h"

#include "../include/crypto_core.h"
#include "../include/client_round.h"
#include "../include/server_round.h"
#include "../include/messages.h"
#include "../include/transport.h"
#include "../include/secret_sharing.h"
#include "../include/types.h"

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

/* ── Init ─────────────────────────────────────────────────────────────────── */

int secagg_sim_crypto_init(void) {
    return secagg_crypto_init();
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
                     sim->round_id, sim->srv_box_pk, sim->srv_box_sk);
    if (rc != SECAGG_OK) {
        set_error("server_init failed: %d", rc);
        return rc;
    }

    /* 4. Initialize each client round + register client pubkeys with server */
    for (int i = 0; i < n; i++) {
        rc = client_round_init(
            &sim->clients[i], i, n, (size_t)sim->update_len,
            sim->round_id,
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
