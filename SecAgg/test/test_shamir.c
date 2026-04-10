#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "secret_sharing.h"
#include "crypto_core.h"

static int test_roundtrip(size_t secret_len, int n, int t, const char *name) {
    uint8_t *secret = malloc(secret_len);
    secagg_random_bytes(secret, secret_len);

    shamir_share_t **shares = malloc(n * sizeof(shamir_share_t *));
    for (int i = 0; i < n; i++) shares[i] = shamir_share_alloc(secret_len);

    int rc = shamir_split(secret, secret_len, n, t, shares);
    if (rc != SECAGG_OK) { printf("FAIL [%s] split: %d\n", name, rc); goto cleanup; }

    /* Reconstruct from exactly t shares (picks first t) */
    uint8_t *recovered = calloc(secret_len, 1);
    rc = shamir_reconstruct(shares, n, t, recovered, secret_len);
    if (rc != SECAGG_OK) { printf("FAIL [%s] reconstruct: %d\n", name, rc); goto cleanup2; }

    if (memcmp(secret, recovered, secret_len) != 0) {
        printf("FAIL [%s] mismatch\n", name);
        rc = -1;
    } else {
        printf("PASS [%s] n=%d t=%d secret_len=%zu\n", name, n, t, secret_len);
    }

cleanup2: free(recovered);
cleanup:
    for (int i = 0; i < n; i++) shamir_share_free(shares[i]);
    free(shares);
    free(secret);
    return rc;
}

static int test_threshold_enforced(size_t secret_len, int n, int t) {
    uint8_t *secret = malloc(secret_len);
    secagg_random_bytes(secret, secret_len);

    shamir_share_t **shares = malloc(n * sizeof(shamir_share_t *));
    for (int i = 0; i < n; i++) shares[i] = shamir_share_alloc(secret_len);
    shamir_split(secret, secret_len, n, t, shares);

    /* Use only t-1 shares — should fail */
    uint8_t *recovered = calloc(secret_len, 1);
    int rc = shamir_reconstruct(shares, t - 1, t, recovered, secret_len);
    if (rc == SECAGG_ERR_THRESHOLD) {
        printf("PASS [threshold_enforced] correctly rejected t-1 shares\n");
    } else {
        printf("FAIL [threshold_enforced] expected THRESHOLD error, got %d\n", rc);
    }

    free(recovered);
    for (int i = 0; i < n; i++) shamir_share_free(shares[i]);
    free(shares);
    free(secret);
    return 0;
}

int main(void) {
    secagg_crypto_init();

    int rc = 0;
    rc |= test_roundtrip(32,  10, 7, "seed_32");
    rc |= test_roundtrip(320, 10, 7, "recovery_320");
    rc |= test_roundtrip(32,   7, 7, "min_shares");
    rc |= test_roundtrip(320,  7, 7, "recovery_min");
    test_threshold_enforced(32, 10, 7);

    return rc == 0 ? 0 : 1;
}