cmake_minimum_required(VERSION 3.16)
project(secagg C)

set(CMAKE_C_STANDARD 11)
add_compile_options(-Wall -Wextra -O2 -Wno-unused-parameter)

find_library(SODIUM_LIB sodium REQUIRED)
find_library(OQS_LIB oqs REQUIRED)
find_path(OQS_INCLUDE_DIR oqs/oqs.h REQUIRED)
find_package(OpenSSL REQUIRED)

include_directories(include ${OQS_INCLUDE_DIR})

set(SECAGG_SRC
    src/crypto_core.c
    src/masks.c
    src/secret_sharing.c
    src/recovery.c
    src/transport.c
    src/messages.c
    src/client_round.c
    src/server_round.c
    dilithium.c
    kyber.c
)

add_library(secagg STATIC ${SECAGG_SRC})

target_compile_definitions(secagg PRIVATE
    PQ_KEM_ALG=OQS_KEM_alg_ml_kem_768
    PQ_SIG_ALG=OQS_SIG_alg_ml_dsa_65
)

target_link_libraries(secagg PUBLIC ${SODIUM_LIB} ${OQS_LIB} OpenSSL::Crypto)

foreach(T test_shamir test_masks test_transport test_full_round)
    add_executable(${T} test/${T}.c)
    target_link_libraries(${T} secagg ${SODIUM_LIB} ${OQS_LIB} m)
endforeach()