#ifndef SECAGG_PQ_CONFIG_H
#define SECAGG_PQ_CONFIG_H

/*
 * Compile-time max buffer sizes for the selected PQ algorithms.
 * These should match the chosen algorithms in crypto.h:
 *   PQ_KEM_ALG = Kyber/ML-KEM-768
 *   PQ_SIG_ALG = Dilithium-3 / ML-DSA-65
 *
 * We still validate at runtime using the liboqs size getters.
 */

#define SECAGG_PQ_SIG_PK_MAX   1952
#define SECAGG_PQ_SIG_SK_MAX   4032
#define SECAGG_PQ_SIG_MAX      3309

#define SECAGG_PQ_KEM_PK_MAX   1184
#define SECAGG_PQ_KEM_SK_MAX   2400
#define SECAGG_PQ_KEM_CT_MAX   1088
#define SECAGG_PQ_KEM_SS_MAX   32

#endif /* SECAGG_PQ_CONFIG_H */