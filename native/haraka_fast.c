// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
// sse2neon.h leaves a parameter unused on aarch64. Silence that only while
// the vendored header is included. Clang honors the same diagnostic pragma.
// The rest of this file stays checked.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "crypto/haraka.h"
#pragma GCC diagnostic pop

#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>

// Two AES rounds. The first key is absorbed by AESE, so the pair is one EOR
// shorter than two sse2neon aesenc calls and the AESE/AESMC pairs stay adjacent.
static inline u128 vaim_aes2_fused(u128 s, u128 rk0, u128 rk1) {
    uint8x16_t v = vreinterpretq_u8_s64(s);
    v = vaeseq_u8(v, vdupq_n_u8(0));
    v = vaesmcq_u8(v);
    v = vaeseq_u8(v, vreinterpretq_u8_s64(rk0));
    v = vaesmcq_u8(v);
    return vreinterpretq_s64_u8(veorq_u8(v, vreinterpretq_u8_s64(rk1)));
}

// AES4 gives each lane two rounds, with the second key four slots later.
#define VAIM_AES4(s0, s1, s2, s3, rci)            \
    do {                                          \
        (s0) = vaim_aes2_fused((s0), (rc)[(rci)], (rc)[(rci) + 4]); \
        (s1) = vaim_aes2_fused((s1), (rc)[(rci) + 1], (rc)[(rci) + 5]); \
        (s2) = vaim_aes2_fused((s2), (rc)[(rci) + 2], (rc)[(rci) + 6]); \
        (s3) = vaim_aes2_fused((s3), (rc)[(rci) + 3], (rc)[(rci) + 7]); \
    } while (0)
#else
#define VAIM_AES4(s0, s1, s2, s3, rci) AES4(s0, s1, s2, s3, rci)
#endif

// The share test reads bytes 24..31 of the keyed final. The last MIX4 step
// leaves that lane in s3, so the other three lanes are not stored.
//
// AES4 reads the name `rc`. The parameter must use that name so the key
// replaces the global round constants.
#define MIX4_LAST(s0, s1, s2, s3) \
  s0 = _mm_unpackhi_epi32(s0, s1); \
  s2 = _mm_unpackhi_epi32(s2, s3); \
  s3 = _mm_unpacklo_epi32(s0, s2);

#define TRUNCSTORE_HI64(out, s3) \
  do { \
    u64 limb; \
    memcpy(&limb, &(s3), sizeof(limb)); \
    memcpy((out) + 24, &limb, sizeof(limb)); \
  } while (0)

void haraka512_keyed_hi64(unsigned char *out, const unsigned char *in, const u128 *rc) {
    u128 s[4], tmp;

    s[0] = LOAD(in);
    s[1] = LOAD(in + 16);
    s[2] = LOAD(in + 32);
    s[3] = LOAD(in + 48);

    VAIM_AES4(s[0], s[1], s[2], s[3], 0);
    MIX4(s[0], s[1], s[2], s[3]);

    VAIM_AES4(s[0], s[1], s[2], s[3], 8);
    MIX4(s[0], s[1], s[2], s[3]);

    VAIM_AES4(s[0], s[1], s[2], s[3], 16);
    MIX4(s[0], s[1], s[2], s[3]);

    VAIM_AES4(s[0], s[1], s[2], s[3], 24);
    MIX4(s[0], s[1], s[2], s[3]);

    VAIM_AES4(s[0], s[1], s[2], s[3], 32);
    MIX4_LAST(s[0], s[1], s[2], s[3]);

    s[3] = _mm_xor_si128(s[3], LOAD(in + 48));
    TRUNCSTORE_HI64(out, s[3]);
}
