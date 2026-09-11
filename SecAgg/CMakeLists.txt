cmake_minimum_required(VERSION 3.16)
project(secagg C)

set(CMAKE_C_STANDARD 11)

# Compiler flags — MSVC and GCC/Clang have different syntax.
if(MSVC)
    # /O2   = maximise speed  (equiv. -O2/-O3)
    # /GL   = whole-program optimisation (LTO at compile stage)
    # /arch:AVX2 = use AVX2 if available; remove if your CPU is older
    add_compile_options(/O2 /GL /W3 /wd4100)
    add_link_options(/LTCG)   # LTO at link stage (pairs with /GL)
else()
    # GCC / Clang on Linux / macOS
    add_compile_options(-Wall -Wextra -O3 -march=native -fomit-frame-pointer -Wno-unused-parameter)
endif()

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
    src/peer_transport.c
    src/messages.c
    src/client_round.c
    src/server_round.c
    dilithium.c
    kyber.c
)

# ── Static library (used by test executables) ─────────────────────────────────
add_library(secagg STATIC ${SECAGG_SRC})

target_compile_definitions(secagg PRIVATE
    PQ_KEM_ALG=OQS_KEM_alg_ml_kem_768
    PQ_SIG_ALG=OQS_SIG_alg_ml_dsa_65
)

target_link_libraries(secagg PUBLIC ${SODIUM_LIB} ${OQS_LIB} OpenSSL::Crypto)

function(configure_secagg_static_target TARGET_NAME THRESHOLD_VALUE)
    target_compile_definitions(${TARGET_NAME} PRIVATE
        PQ_KEM_ALG=OQS_KEM_alg_ml_kem_768
        PQ_SIG_ALG=OQS_SIG_alg_ml_dsa_65
        SECAGG_THRESHOLD=${THRESHOLD_VALUE}
    )
    target_link_libraries(${TARGET_NAME} PUBLIC ${SODIUM_LIB} ${OQS_LIB} OpenSSL::Crypto)
endfunction()

function(add_secagg_threshold_variant THRESHOLD_VALUE)
    add_library(secagg_t${THRESHOLD_VALUE} STATIC ${SECAGG_SRC})
    configure_secagg_static_target(secagg_t${THRESHOLD_VALUE} ${THRESHOLD_VALUE})

    add_executable(test_full_round_t${THRESHOLD_VALUE} test/test_full_round.c)
    target_compile_definitions(test_full_round_t${THRESHOLD_VALUE} PRIVATE
        SECAGG_THRESHOLD=${THRESHOLD_VALUE}
    )
    target_link_libraries(
        test_full_round_t${THRESHOLD_VALUE}
        secagg_t${THRESHOLD_VALUE}
        ${SODIUM_LIB}
        ${OQS_LIB}
        ${MATH_LIB}
    )
endfunction()

# ── Shared library for Python ctypes (secagg_bridge) ─────────────────────────
# Build with: cmake -B build && cmake --build build
# Produces:   build/secagg_bridge.dll  (Windows)
#             build/libsecagg_bridge.so (Linux / macOS)
add_library(secagg_bridge SHARED
    ${SECAGG_SRC}
    python_bridge/secagg_bridge.c
)

set_target_properties(secagg_bridge PROPERTIES
    OUTPUT_NAME  "secagg_bridge"
    C_VISIBILITY_PRESET hidden                # only SECAGG_API symbols exported
)
# LTO for GCC/Clang; MSVC uses /GL + /LTCG set above via add_compile/link_options.
if(NOT MSVC)
    set_target_properties(secagg_bridge PROPERTIES INTERPROCEDURAL_OPTIMIZATION TRUE)
endif()

target_include_directories(secagg_bridge PRIVATE
    include
    ${OQS_INCLUDE_DIR}
    python_bridge
)

target_compile_definitions(secagg_bridge PRIVATE
    PQ_KEM_ALG=OQS_KEM_alg_ml_kem_768
    PQ_SIG_ALG=OQS_SIG_alg_ml_dsa_65
    SECAGG_BRIDGE_BUILD
)

target_link_libraries(secagg_bridge PRIVATE
    ${SODIUM_LIB} ${OQS_LIB} OpenSSL::Crypto
)

function(add_secagg_bridge_variant THRESHOLD_VALUE)
    add_library(secagg_bridge_t${THRESHOLD_VALUE} SHARED
        ${SECAGG_SRC}
        python_bridge/secagg_bridge.c
    )
    set_target_properties(secagg_bridge_t${THRESHOLD_VALUE} PROPERTIES
        OUTPUT_NAME "secagg_bridge_t${THRESHOLD_VALUE}"
        C_VISIBILITY_PRESET hidden
    )
    if(NOT MSVC)
        set_target_properties(secagg_bridge_t${THRESHOLD_VALUE} PROPERTIES INTERPROCEDURAL_OPTIMIZATION TRUE)
    endif()
    target_include_directories(secagg_bridge_t${THRESHOLD_VALUE} PRIVATE
        include
        ${OQS_INCLUDE_DIR}
        python_bridge
    )
    target_compile_definitions(secagg_bridge_t${THRESHOLD_VALUE} PRIVATE
        PQ_KEM_ALG=OQS_KEM_alg_ml_kem_768
        PQ_SIG_ALG=OQS_SIG_alg_ml_dsa_65
        SECAGG_THRESHOLD=${THRESHOLD_VALUE}
        SECAGG_BRIDGE_BUILD
    )
    target_link_libraries(secagg_bridge_t${THRESHOLD_VALUE} PRIVATE
        ${SODIUM_LIB} ${OQS_LIB} OpenSSL::Crypto
    )
endfunction()

# ── Unit-test executables ────────────────────────────────────────────────────
# MSVC provides math functions in the CRT — no separate "m" library exists.
if(MSVC)
    set(MATH_LIB "")
else()
    set(MATH_LIB m)
endif()

foreach(THRESHOLD_VALUE 6 7 8)
    add_secagg_threshold_variant(${THRESHOLD_VALUE})
endforeach()

foreach(THRESHOLD_VALUE 6 8)
    add_secagg_bridge_variant(${THRESHOLD_VALUE})
endforeach()

foreach(T test_shamir test_masks test_transport test_full_round test_peer_transport)
    add_executable(${T} test/${T}.c)
    target_link_libraries(${T} secagg ${SODIUM_LIB} ${OQS_LIB} ${MATH_LIB})
endforeach()
