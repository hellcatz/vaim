// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
#pragma once

// crypto/common.h parses init_and_check_sodium. The hasher never calls it.
#ifdef __cplusplus
extern "C" {
#endif

int sodium_init(void);

#define crypto_sign_PUBLICKEYBYTES 32
#define crypto_sign_SECRETKEYBYTES 64
#define crypto_sign_BYTES 64

int crypto_sign_keypair(unsigned char* pk, unsigned char* sk);
int crypto_sign_detached(unsigned char* sig, unsigned long long* siglen_p,
                         const unsigned char* m, unsigned long long mlen,
                         const unsigned char* sk);
int crypto_sign_verify_detached(const unsigned char* sig, const unsigned char* m,
                                unsigned long long mlen, const unsigned char* pk);

#ifdef __cplusplus
}
#endif
