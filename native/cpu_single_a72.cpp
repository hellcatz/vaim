// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 hellcatz
//
// Cortex-A72 kernel. Two nonces share one copy of the eight case bodies.
// Each round jumps to the pair of cases, runs nonce A, then nonce B, then
// the shared tail. The 1-8 step loops stay loops. Unrolling them into every
// pair filled the 48 KB instruction cache on the last attempt.
// vaim_a72_batch is that core's nonce loop. Other cores do not enter this
// file. It stays a separate object so single_clhash's schedule does not move.

#include "cpu_single_a72.h"
#include "verus_hash.h"
#include "vaim_log.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>

namespace {

#define VAIM_INLINE __attribute__((always_inline)) inline

struct MulHrs {
    int16x8_t minu;
};

VAIM_INLINE MulHrs mulhrs_state() {
    MulHrs state;
    state.minu = vdupq_n_s16(INT16_MIN);
    return state;
}

VAIM_INLINE __m128i mulhrs(__m128i a, __m128i b, const MulHrs& state) {
    const int16x8_t x = vreinterpretq_s16_s64(a);
    const int16x8_t y = vreinterpretq_s16_s64(b);
    const uint16x8_t wraps = vceqq_s16(vmaxq_s16(x, y), state.minu);
    return vreinterpretq_s64_s16(vsubq_s16(vqrdmulhq_s16(x, y), vreinterpretq_s16_u16(wraps)));
}

VAIM_INLINE __m128i clmul_lo_hi(__m128i a) {
    const uint64x2_t v = vreinterpretq_u64_s64(a);
    const poly64_t lo = vget_lane_p64(vreinterpret_p64_u64(vget_low_u64(v)), 0);
    const poly64_t hi = vget_lane_p64(vreinterpret_p64_u64(vget_high_u64(v)), 0);
    return vreinterpretq_s64_u64(vreinterpretq_u64_p128(vmull_p64(lo, hi)));
}

VAIM_INLINE __m128i clmul_hi_lo(__m128i a, __m128i b) {
    const uint64x2_t av = vreinterpretq_u64_s64(a);
    const uint64x2_t bv = vreinterpretq_u64_s64(b);
    const poly64_t hi = vget_lane_p64(vreinterpret_p64_u64(vget_high_u64(av)), 0);
    const poly64_t lo = vget_lane_p64(vreinterpret_p64_u64(vget_low_u64(bv)), 0);
    return vreinterpretq_s64_u64(vreinterpretq_u64_p128(vmull_p64(hi, lo)));
}

VAIM_INLINE __m128i aes2_fused(__m128i s, __m128i rk0, __m128i rk1) {
    uint8x16_t v = vreinterpretq_u8_s64(s);
    v = vaeseq_u8(v, vdupq_n_u8(0));
    v = vaesmcq_u8(v);
    v = vaeseq_u8(v, vreinterpretq_u8_s64(rk0));
    v = vaesmcq_u8(v);
    return vreinterpretq_s64_u8(veorq_u8(v, vreinterpretq_u8_s64(rk1)));
}

VAIM_INLINE void aes2(__m128i& s0, __m128i& s1, const __m128i* keys, uint64_t index) {
    s0 = aes2_fused(s0, keys[index], keys[index + 2]);
    s1 = aes2_fused(s1, keys[index + 1], keys[index + 3]);
}

VAIM_INLINE void mix2(__m128i& s0, __m128i& s1) {
    const uint32x4_t a = vreinterpretq_u32_s64(s0);
    const uint32x4_t b = vreinterpretq_u32_s64(s1);
    s0 = vreinterpretq_s64_u32(vzip1q_u32(a, b));
    s1 = vreinterpretq_s64_u32(vzip2q_u32(a, b));
}

VAIM_INLINE int64_t low_i64(__m128i v) {
    return static_cast<int64_t>(_mm_cvtsi128_si64(v));
}

VAIM_INLINE __m128i from_i32(int32_t v) {
    return _mm_cvtsi32_si128(v);
}

VAIM_INLINE __m128i reduce64(__m128i a) {
    const __m128i poly = _mm_cvtsi64_si128((1 << 4) + (1 << 3) + (1 << 1) + (1 << 0));
    const __m128i q2 = clmul_hi_lo(a, poly);
    const __m128i table = _mm_setr_epi8(
        0,
        27,
        54,
        45,
        108,
        119,
        90,
        65,
        static_cast<char>(216),
        static_cast<char>(195),
        static_cast<char>(238),
        static_cast<char>(245),
        static_cast<char>(180),
        static_cast<char>(175),
        static_cast<char>(130),
        static_cast<char>(153));
    const __m128i q3 = _mm_shuffle_epi8(table, _mm_srli_si128(q2, 8));
    return _mm_xor_si128(q3, _mm_xor_si128(q2, a));
}

VAIM_INLINE const __m128i* other_buf(const __m128i* pbuf, uint64_t selector) {
    return pbuf - (((selector & 1) << 1) - 1);
}

// The bodies match the aarch64 cases in single_clhash. acc is an lvalue.
#define VAIM_BODY_00(acc, prand, prandex, pbuf, other, selector, hrs)                                    \
    do {                                                                                                 \
        (void)(selector);                                                                                \
        const __m128i temp1 = _mm_load_si128(prandex);                                                   \
        const __m128i temp2 = _mm_load_si128(other);                                                     \
        const __m128i add1 = _mm_xor_si128(temp1, temp2);                                                \
        (acc) = _mm_xor_si128(clmul_lo_hi(add1), (acc));                                                 \
        const __m128i tempa2 = _mm_xor_si128(mulhrs((acc), temp1, (hrs)), temp1);                       \
        const __m128i temp12 = _mm_load_si128(prand);                                                    \
        _mm_store_si128((prand), tempa2);                                                                \
        const __m128i temp22 = _mm_load_si128(pbuf);                                                     \
        (acc) = _mm_xor_si128(clmul_lo_hi(_mm_xor_si128(temp12, temp22)), (acc));                        \
        _mm_store_si128((prandex), _mm_xor_si128(mulhrs((acc), temp12, (hrs)), temp12));                 \
    } while (0)

#define VAIM_BODY_04(acc, prand, prandex, pbuf, other, selector, hrs)                                    \
    do {                                                                                                 \
        (void)(selector);                                                                                \
        const __m128i temp1 = _mm_load_si128(prand);                                                     \
        const __m128i temp2 = _mm_load_si128(pbuf);                                                      \
        (acc) = _mm_xor_si128(clmul_lo_hi(_mm_xor_si128(temp1, temp2)), (acc));                          \
        (acc) = _mm_xor_si128(clmul_lo_hi(temp2), (acc));                                                \
        const __m128i tempa2 = _mm_xor_si128(mulhrs((acc), temp1, (hrs)), temp1);                       \
        const __m128i temp12 = _mm_load_si128(prandex);                                                  \
        _mm_store_si128((prandex), tempa2);                                                              \
        const __m128i temp22 = _mm_load_si128(other);                                                    \
        (acc) = _mm_xor_si128(_mm_xor_si128(temp12, temp22), (acc));                                     \
        _mm_store_si128((prand), _mm_xor_si128(mulhrs((acc), temp12, (hrs)), temp12));                   \
    } while (0)

#define VAIM_BODY_08(acc, prand, prandex, pbuf, other, selector, hrs)                                    \
    do {                                                                                                 \
        (void)(selector);                                                                                \
        const __m128i temp1 = _mm_load_si128(prandex);                                                   \
        const __m128i temp2 = _mm_load_si128(pbuf);                                                      \
        (acc) = _mm_xor_si128(_mm_xor_si128(temp1, temp2), (acc));                                       \
        const __m128i tempa2 = _mm_xor_si128(mulhrs((acc), temp1, (hrs)), temp1);                       \
        const __m128i temp12 = _mm_load_si128(prand);                                                    \
        _mm_store_si128((prand), tempa2);                                                                \
        const __m128i temp22 = _mm_load_si128(other);                                                    \
        const __m128i add12 = _mm_xor_si128(temp12, temp22);                                             \
        (acc) = _mm_xor_si128(clmul_lo_hi(add12), (acc));                                                \
        (acc) = _mm_xor_si128(clmul_lo_hi(temp22), (acc));                                               \
        _mm_store_si128((prandex), _mm_xor_si128(mulhrs((acc), temp12, (hrs)), temp12));                 \
    } while (0)

#define VAIM_BODY_0C(acc, prand, prandex, pbuf, other, selector, hrs)                                    \
    do {                                                                                                 \
        const __m128i temp1 = _mm_load_si128(prand);                                                     \
        const __m128i temp2 = _mm_load_si128(other);                                                     \
        const int32_t divisor = static_cast<int32_t>(static_cast<uint32_t>(selector));                   \
        (acc) = _mm_xor_si128(_mm_xor_si128(temp1, temp2), (acc));                                       \
        const int64_t dividend = low_i64(acc);                                                          \
        (acc) = _mm_xor_si128(from_i32(static_cast<int32_t>(dividend % divisor)), (acc));                \
        const __m128i tempa2 = _mm_xor_si128(mulhrs((acc), temp1, (hrs)), temp1);                       \
        if (dividend & 1) {                                                                              \
            const __m128i temp12 = _mm_load_si128(prandex);                                              \
            _mm_store_si128((prandex), tempa2);                                                          \
            const __m128i temp22 = _mm_load_si128(pbuf);                                                 \
            const __m128i add12 = _mm_xor_si128(temp12, temp22);                                         \
            (acc) = _mm_xor_si128(clmul_lo_hi(add12), (acc));                                            \
            (acc) = _mm_xor_si128(clmul_lo_hi(temp22), (acc));                                           \
            _mm_store_si128((prand), _mm_xor_si128(mulhrs((acc), temp12, (hrs)), temp12));               \
        } else {                                                                                         \
            const __m128i tempb3 = _mm_load_si128(prandex);                                              \
            _mm_store_si128((prandex), tempa2);                                                          \
            _mm_store_si128((prand), tempb3);                                                            \
            (acc) = _mm_xor_si128(_mm_load_si128(pbuf), (acc));                                          \
        }                                                                                                \
    } while (0)

#define VAIM_BODY_10(acc, prand, prandex, pbuf, other, selector, hrs)                                    \
    do {                                                                                                 \
        (void)(selector);                                                                                \
        __m128i temp1 = _mm_load_si128(other);                                                           \
        __m128i temp2 = _mm_load_si128(pbuf);                                                            \
        aes2(temp1, temp2, (prand), 0);                                                                  \
        mix2(temp1, temp2);                                                                              \
        aes2(temp1, temp2, (prand), 4);                                                                  \
        mix2(temp1, temp2);                                                                              \
        aes2(temp1, temp2, (prand), 8);                                                                  \
        mix2(temp1, temp2);                                                                              \
        (acc) = _mm_xor_si128(temp2, _mm_xor_si128(temp1, (acc)));                                       \
        const __m128i tempa1 = _mm_load_si128(prand);                                                    \
        const __m128i tempa4 = _mm_load_si128(prandex);                                                  \
        _mm_store_si128((prandex), _mm_xor_si128(tempa1, mulhrs((acc), tempa1, (hrs))));                 \
        _mm_store_si128((prand), tempa4);                                                                \
    } while (0)

#define VAIM_BODY_14(acc, prand, prandex, pbuf, other, selector, hrs)                                    \
    do {                                                                                                 \
        __m128i* rc = (prand);                                                                           \
        uint64_t rounds = (selector) >> 61;                                                              \
        uint64_t aes_at = 0;                                                                             \
        _Pragma("clang loop unroll(disable)")                                                            \
        do {                                                                                             \
            if ((selector) & (static_cast<uint64_t>(0x10000000) << rounds)) {                            \
                const __m128i onekey = _mm_load_si128(rc++);                                             \
                const __m128i temp2 = _mm_load_si128((rounds & 1) ? (pbuf) : (other));                   \
                (acc) = _mm_xor_si128(clmul_lo_hi(_mm_xor_si128(onekey, temp2)), (acc));                 \
            } else {                                                                                     \
                __m128i onekey = _mm_load_si128(rc++);                                                   \
                __m128i temp2 = _mm_load_si128((rounds & 1) ? (other) : (pbuf));                         \
                aes2(onekey, temp2, rc, aes_at);                                                         \
                aes_at += 4;                                                                             \
                mix2(onekey, temp2);                                                                     \
                (acc) = _mm_xor_si128(onekey, (acc));                                                    \
                (acc) = _mm_xor_si128(temp2, (acc));                                                     \
            }                                                                                            \
        } while (rounds--);                                                                              \
        const __m128i tempa1 = _mm_load_si128(prand);                                                    \
        const __m128i tempa4 = _mm_load_si128(prandex);                                                  \
        _mm_store_si128((prandex), _mm_xor_si128(tempa1, mulhrs((acc), tempa1, (hrs))));                 \
        _mm_store_si128((prand), tempa4);                                                                \
    } while (0)

#define VAIM_BODY_18(acc, prand, prandex, pbuf, other, selector, hrs)                                    \
    do {                                                                                                 \
        __m128i* rc = (prand);                                                                           \
        uint64_t rounds = (selector) >> 61;                                                              \
        __m128i onekey = _mm_setzero_si128();                                                            \
        _Pragma("clang loop unroll(disable)")                                                            \
        do {                                                                                             \
            if ((selector) & (static_cast<uint64_t>(0x10000000) << rounds)) {                            \
                onekey = _mm_load_si128(rc++);                                                           \
                const __m128i temp2 = _mm_load_si128((rounds & 1) ? (pbuf) : (other));                   \
                onekey = _mm_xor_si128(onekey, temp2);                                                   \
                const int32_t divisor = static_cast<int32_t>(static_cast<uint32_t>(selector));           \
                const int64_t dividend = low_i64(onekey);                                                \
                (acc) = _mm_xor_si128(from_i32(static_cast<int32_t>(dividend % divisor)), (acc));        \
            } else {                                                                                     \
                onekey = _mm_load_si128(rc++);                                                           \
                const __m128i temp2 = _mm_load_si128((rounds & 1) ? (other) : (pbuf));                   \
                onekey = clmul_lo_hi(_mm_xor_si128(onekey, temp2));                                      \
                (acc) = _mm_xor_si128(mulhrs((acc), onekey, (hrs)), (acc));                              \
            }                                                                                            \
        } while (rounds--);                                                                              \
        const __m128i saved = _mm_load_si128(prandex);                                                   \
        _mm_store_si128((prandex), onekey);                                                              \
        _mm_store_si128((prand), _mm_xor_si128(saved, (acc)));                                           \
    } while (0)

#define VAIM_BODY_1C(acc, prand, prandex, pbuf, other, selector, hrs)                                    \
    do {                                                                                                 \
        (void)(selector);                                                                                \
        const __m128i temp1 = _mm_load_si128(pbuf);                                                      \
        const __m128i temp2 = _mm_load_si128(prandex);                                                   \
        (acc) = _mm_xor_si128(clmul_lo_hi(_mm_xor_si128(temp1, temp2)), (acc));                          \
        const __m128i tempa2 = _mm_xor_si128(mulhrs((acc), temp2, (hrs)), temp2);                       \
        const __m128i tempa3 = _mm_load_si128(prand);                                                    \
        _mm_store_si128((prand), tempa2);                                                                \
        (acc) = _mm_xor_si128(tempa3, (acc));                                                            \
        (acc) = _mm_xor_si128(_mm_load_si128(other), (acc));                                             \
        _mm_store_si128((prandex), _mm_xor_si128(mulhrs((acc), tempa3, (hrs)), tempa3));                 \
    } while (0)

#define VAIM_PAIR(ia, ib, BODY_A, BODY_B)                                                                \
    pair_##ia##_##ib : VAIM_RUN(BODY_A, acc_a, prand_a, prandex_a, pbuf_a, other_a, selector_a, hrs);   \
    VAIM_RUN(BODY_B, acc_b, prand_b, prandex_b, pbuf_b, other_b, selector_b, hrs);                       \
    goto pair_tail;

// One more scan so BODY_A(...) invokes the body macro. A direct BODY_A(...)
// in VAIM_PAIR is not expanded when BODY_A itself arrived as an argument.
#define VAIM_RUN(BODY, acc, prand, prandex, pbuf, other, selector, hrs)                                  \
    BODY(acc, prand, prandex, pbuf, other, selector, hrs)

#define VAIM_ROW(ia, BODY_A)                                                                             \
    VAIM_PAIR(ia, 0, BODY_A, VAIM_BODY_00)                                                               \
    VAIM_PAIR(ia, 1, BODY_A, VAIM_BODY_04)                                                               \
    VAIM_PAIR(ia, 2, BODY_A, VAIM_BODY_08)                                                               \
    VAIM_PAIR(ia, 3, BODY_A, VAIM_BODY_0C)                                                               \
    VAIM_PAIR(ia, 4, BODY_A, VAIM_BODY_10)                                                               \
    VAIM_PAIR(ia, 5, BODY_A, VAIM_BODY_14)                                                               \
    VAIM_PAIR(ia, 6, BODY_A, VAIM_BODY_18)                                                               \
    VAIM_PAIR(ia, 7, BODY_A, VAIM_BODY_1C)

#define VAIM_TAIL(acc, selector, pbuf_copy, prand, prandex, round)                                       \
    do {                                                                                                 \
        const uint64_t pi = (selector) & 3;                                                              \
        const __m128i p = (pbuf_copy)[pi];                                                               \
        const __m128i q = (pbuf_copy)[pi ^ 1];                                                           \
        const __m128i px = (pbuf_copy)[pi ^ 2];                                                          \
        const __m128i qx = (pbuf_copy)[pi ^ 3];                                                          \
        const __m128i stamp = _mm_set_epi64x(-1, (round) + 1);                                           \
        const __m128i addp = _mm_xor_si128(                                                              \
            _mm_xor_si128(p, qx), _mm_xor_si128(_mm_load_si128(prand), _mm_load_si128(prandex)));        \
        const __m128i clp = clmul_lo_hi(addp);                                                           \
        const __m128i mixed = _mm_xor_si128(_mm_xor_si128(p, clp), stamp);                               \
        const __m128i clq = clmul_lo_hi(_mm_xor_si128(_mm_xor_si128(q, px), mixed));                     \
        (acc) = _mm_xor_si128((acc), _mm_xor_si128(_mm_xor_si128(clp, clq), stamp));                     \
    } while (0)

}  // namespace

extern "C" __attribute__((noinline)) void vaim_a72_pair(
    __m128i* key_a,
    __m128i* key_b,
    const __m128i buf_a[4],
    const __m128i buf_b[4],
    uint64_t key_mask,
    __m128i** touched_a,
    __m128i** touched_b,
    uint64_t* inter_a,
    uint64_t* inter_b) {
    const MulHrs hrs = mulhrs_state();
    const __m128i pbuf_a_copy[4] = {
        _mm_xor_si128(buf_a[0], buf_a[2]),
        _mm_xor_si128(buf_a[1], buf_a[3]),
        buf_a[2],
        buf_a[3]};
    const __m128i pbuf_b_copy[4] = {
        _mm_xor_si128(buf_b[0], buf_b[2]),
        _mm_xor_si128(buf_b[1], buf_b[3]),
        buf_b[2],
        buf_b[3]};
    key_mask >>= 4;
    __m128i acc_a = _mm_load_si128(key_a + (key_mask + 2));
    __m128i acc_b = _mm_load_si128(key_b + (key_mask + 2));
    const __m128i length = clmul_lo_hi(_mm_set_epi64x(1024, 64));
    __m128i** ta = touched_a;
    __m128i** tb = touched_b;

    // Published once. A thread-local label table is a descriptor call on every hash.
    static const void* pair_labels[64];
    static std::atomic<int> pair_state{0};
    if (__builtin_expect(pair_state.load(std::memory_order_acquire) != 2, 0)) {
        int expected = 0;
        if (pair_state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
            const void* init[64] = {
                &&pair_0_0, &&pair_0_1, &&pair_0_2, &&pair_0_3, &&pair_0_4, &&pair_0_5, &&pair_0_6, &&pair_0_7,
                &&pair_1_0, &&pair_1_1, &&pair_1_2, &&pair_1_3, &&pair_1_4, &&pair_1_5, &&pair_1_6, &&pair_1_7,
                &&pair_2_0, &&pair_2_1, &&pair_2_2, &&pair_2_3, &&pair_2_4, &&pair_2_5, &&pair_2_6, &&pair_2_7,
                &&pair_3_0, &&pair_3_1, &&pair_3_2, &&pair_3_3, &&pair_3_4, &&pair_3_5, &&pair_3_6, &&pair_3_7,
                &&pair_4_0, &&pair_4_1, &&pair_4_2, &&pair_4_3, &&pair_4_4, &&pair_4_5, &&pair_4_6, &&pair_4_7,
                &&pair_5_0, &&pair_5_1, &&pair_5_2, &&pair_5_3, &&pair_5_4, &&pair_5_5, &&pair_5_6, &&pair_5_7,
                &&pair_6_0, &&pair_6_1, &&pair_6_2, &&pair_6_3, &&pair_6_4, &&pair_6_5, &&pair_6_6, &&pair_6_7,
                &&pair_7_0, &&pair_7_1, &&pair_7_2, &&pair_7_3, &&pair_7_4, &&pair_7_5, &&pair_7_6, &&pair_7_7,
            };
            for (int i = 0; i < 64; ++i) {
                pair_labels[i] = init[i];
            }
            pair_state.store(2, std::memory_order_release);
        } else {
            while (pair_state.load(std::memory_order_acquire) != 2) {
            }
        }
    }
    const void* const* labels = pair_labels;

    for (int64_t round = 0; round < 32; ++round) {
        const uint64_t selector_a = static_cast<uint64_t>(low_i64(acc_a));
        const uint64_t selector_b = static_cast<uint64_t>(low_i64(acc_b));
        __m128i* prand_a = key_a + ((selector_a >> 5) & key_mask);
        __m128i* prandex_a = key_a + ((selector_a >> 32) & key_mask);
        __m128i* prand_b = key_b + ((selector_b >> 5) & key_mask);
        __m128i* prandex_b = key_b + ((selector_b >> 32) & key_mask);
        *(ta++) = prand_a;
        *(ta++) = prandex_a;
        *(tb++) = prand_b;
        *(tb++) = prandex_b;
        const __m128i* pbuf_a = pbuf_a_copy + (selector_a & 3);
        const __m128i* other_a = other_buf(pbuf_a, selector_a);
        const __m128i* pbuf_b = pbuf_b_copy + (selector_b & 3);
        const __m128i* other_b = other_buf(pbuf_b, selector_b);
        const unsigned slot = static_cast<unsigned>(((selector_a >> 2) & 7) << 3) | static_cast<unsigned>((selector_b >> 2) & 7);
        goto *labels[slot];

        VAIM_ROW(0, VAIM_BODY_00)
        VAIM_ROW(1, VAIM_BODY_04)
        VAIM_ROW(2, VAIM_BODY_08)
        VAIM_ROW(3, VAIM_BODY_0C)
        VAIM_ROW(4, VAIM_BODY_10)
        VAIM_ROW(5, VAIM_BODY_14)
        VAIM_ROW(6, VAIM_BODY_18)
        VAIM_ROW(7, VAIM_BODY_1C)

    pair_tail:
        VAIM_TAIL(acc_a, selector_a, pbuf_a_copy, prand_a, prandex_a, round);
        VAIM_TAIL(acc_b, selector_b, pbuf_b_copy, prand_b, prandex_b, round);
    }

    acc_a = _mm_xor_si128(acc_a, length);
    acc_b = _mm_xor_si128(acc_b, length);
    *inter_a = static_cast<uint64_t>(low_i64(reduce64(acc_a)));
    *inter_b = static_cast<uint64_t>(low_i64(reduce64(acc_b)));
}

#undef VAIM_TAIL
#undef VAIM_ROW
#undef VAIM_RUN
#undef VAIM_PAIR
#undef VAIM_BODY_1C
#undef VAIM_BODY_18
#undef VAIM_BODY_14
#undef VAIM_BODY_10
#undef VAIM_BODY_0C
#undef VAIM_BODY_08
#undef VAIM_BODY_04
#undef VAIM_BODY_00
#undef VAIM_INLINE

extern "C" void haraka512_keyed_hi64(unsigned char* out, const unsigned char* in, const u128* rc);

namespace {

__attribute__((always_inline)) inline __m128i shuffle_low(uint64_t value, __m128i index) {
    uint64x2_t data = vdupq_n_u64(0);
    data = vsetq_lane_u64(value, data, 0);
    const uint8x16_t out = vqtbl1q_u8(vreinterpretq_u8_u64(data), vreinterpretq_u8_s64(index));
    return vreinterpretq_s64_u8(out);
}

__attribute__((always_inline)) inline __m128i set_last_byte(__m128i v, unsigned char byte) {
    const __m128i mask = _mm_slli_si128(_mm_cvtsi32_si128(0xff), 15);
    const __m128i placed = _mm_slli_si128(_mm_cvtsi32_si128(byte), 15);
    return _mm_or_si128(_mm_andnot_si128(mask, v), placed);
}

// The base stays in registers. The stack image exists only so a runtime
// counter offset can be written without a 64-byte copy from the job.
__attribute__((always_inline)) inline void place_nonce(
    __m128i& w0, __m128i& w1, __m128i& w2, uint32_t at, uint32_t nonce) {
    alignas(16) unsigned char raw[48];
    _mm_store_si128(reinterpret_cast<__m128i*>(raw), w0);
    _mm_store_si128(reinterpret_cast<__m128i*>(raw + 16), w1);
    _mm_store_si128(reinterpret_cast<__m128i*>(raw + 32), w2);
    if (at < 48) {
        const unsigned room = 48u - at;
        const unsigned len = room < 4u ? room : 4u;
        std::memcpy(raw + at, &nonce, len);
    }
    w0 = _mm_load_si128(reinterpret_cast<const __m128i*>(raw));
    w1 = _mm_load_si128(reinterpret_cast<const __m128i*>(raw + 16));
    w2 = _mm_load_si128(reinterpret_cast<const __m128i*>(raw + 32));
}

__attribute__((always_inline)) inline void refresh_slots(__m128i** slots, uint32_t ofs) {
    for (int i = 0; i < 64; ++i) {
        _mm_store_si128(slots[i], *(slots[i] + ofs));
    }
}

// Working key plus the pristine image. The move-scratch tail is not included.
bool key_image_bytes(const VaimSingleJob* job, size_t* bytes) {
    if (job->ofs == 0 || job->ofs > 4096u || job->key_mask == 0 || job->key_mask > (1u << 20)) {
        return false;
    }
    *bytes = static_cast<size_t>(job->ofs) * sizeof(__m128i) + static_cast<size_t>(job->key_mask) + 1u;
    return true;
}

struct A72Shadow {
    __m128i* key;
    size_t bytes;
    ~A72Shadow() { std::free(key); }
};

A72Shadow& a72_shadow() {
    static thread_local A72Shadow slot{nullptr, 0};
    return slot;
}

__m128i* a72_shadow_key(size_t bytes) {
    A72Shadow& slot = a72_shadow();
    if (slot.key && slot.bytes >= bytes) {
        return slot.key;
    }
    std::free(slot.key);
    slot.key = nullptr;
    slot.bytes = 0;
    void* mem = nullptr;
    if (posix_memalign(&mem, 64, bytes) != 0) {
        return nullptr;
    }
    slot.key = static_cast<__m128i*>(mem);
    slot.bytes = bytes;
    return slot.key;
}

}  // namespace

// Compare the pair with two shared-walk calls, then put the main key back.
__attribute__((cold)) int vaim_a72_accept(const VaimSingleJob* job) {
    if (job->count < 2) {
        return 0;
    }
    size_t bytes = 0;
    if (!key_image_bytes(job, &bytes)) {
        return 0;
    }
    auto** slots = static_cast<__m128i**>(job->move_scratch);
    auto* key = static_cast<__m128i*>(job->hash_key);
    const __m128i* base = reinterpret_cast<const __m128i*>(job->base);
    const __m128i base0 = _mm_loadu_si128(base);
    const __m128i base1 = _mm_loadu_si128(base + 1);
    const __m128i base2 = _mm_loadu_si128(base + 2);
    const __m128i fill1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job->fill1));
    __m128i a0 = base0;
    __m128i a1 = base1;
    __m128i a2 = base2;
    place_nonce(a0, a1, a2, job->counter_at, static_cast<uint32_t>(job->first));
    a2 = set_last_byte(a2, job->ch);
    const __m128i words_a[4] = {a0, a1, a2, fill1};
    __m128i b0 = base0;
    __m128i b1 = base1;
    __m128i b2 = base2;
    place_nonce(b0, b1, b2, job->counter_at, static_cast<uint32_t>(job->first + 1));
    b2 = set_last_byte(b2, job->ch);
    const __m128i words_b[4] = {b0, b1, b2, fill1};
    __m128i* shadow = a72_shadow_key(bytes);
    unsigned char* saved = static_cast<unsigned char*>(std::malloc(bytes));
    unsigned char* after_a = static_cast<unsigned char*>(std::malloc(bytes));
    unsigned char* after_b = static_cast<unsigned char*>(std::malloc(bytes));
    if (!shadow || !saved || !after_a || !after_b) {
        std::free(saved);
        std::free(after_a);
        std::free(after_b);
        return 0;
    }
    std::memcpy(saved, key, bytes);
    const uint64_t expect_a = vaim_single_clhash(key, words_a, job->key_mask, slots);
    std::memcpy(after_a, key, bytes);
    std::memcpy(key, saved, bytes);
    const uint64_t expect_b = vaim_single_clhash(key, words_b, job->key_mask, slots);
    std::memcpy(after_b, key, bytes);
    std::memcpy(key, saved, bytes);
    std::memcpy(shadow, key, bytes);
    __m128i* slots_b[64];
    uint64_t got_a = 0;
    uint64_t got_b = 0;
    vaim_a72_pair(key, shadow, words_a, words_b, job->key_mask, slots, slots_b, &got_a, &got_b);
    const int same_a = got_a == expect_a && std::memcmp(key, after_a, bytes) == 0 ? 1 : 0;
    const int same_b = got_b == expect_b && std::memcmp(shadow, after_b, bytes) == 0 ? 1 : 0;
    std::memcpy(key, saved, bytes);
    std::free(saved);
    std::free(after_a);
    std::free(after_b);
    if (!same_a || !same_b) {
        vaim_logf(
            VAIM_LOG_WARN,
            "hash",
            "CPU hash mode=a72 mismatch a=%d b=%d",
            same_a,
            same_b);
        return 0;
    }
    return 1;
}

uint32_t vaim_a72_batch(const VaimSingleJob* job) {
    if (!job || !job->base || !job->hash_key || !job->move_scratch || !job->fill1 || !job->shuf2) {
        return 0;
    }
    if (job->stop && job->stop->load(std::memory_order_relaxed)) {
        return 0;
    }
    auto** slots = static_cast<__m128i**>(job->move_scratch);
    auto* key = static_cast<__m128i*>(job->hash_key);
    const __m128i* base = reinterpret_cast<const __m128i*>(job->base);
    const __m128i base0 = _mm_loadu_si128(base);
    const __m128i base1 = _mm_loadu_si128(base + 1);
    const __m128i base2 = _mm_loadu_si128(base + 2);
    const __m128i fill1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job->fill1));
    const __m128i shuf2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job->shuf2));
    alignas(64) unsigned char cur[64];
    alignas(16) unsigned char out[32];
    std::memset(out, 0, sizeof(out));
    uint32_t ran = 0;
    size_t image = 0;
    __m128i* shadow = nullptr;
    if (key_image_bytes(job, &image)) {
        shadow = a72_shadow_key(image);
    }
    if (shadow) {
        std::memcpy(shadow, key, image);
    }
    auto finish = [&](__m128i w0, __m128i w1, __m128i w2, uint32_t nonce, uint64_t intermediate,
                      __m128i* hash_key, __m128i** touched) {
        w2 = set_last_byte(w2, static_cast<unsigned char>(intermediate));
        const __m128i filled = shuffle_low(intermediate, shuf2);
        _mm_store_si128(reinterpret_cast<__m128i*>(cur), w0);
        _mm_store_si128(reinterpret_cast<__m128i*>(cur + 16), w1);
        _mm_store_si128(reinterpret_cast<__m128i*>(cur + 32), w2);
        _mm_store_si128(reinterpret_cast<__m128i*>(cur + 48), filled);
        const u128* round_key = reinterpret_cast<const u128*>(hash_key) + (intermediate & 511u);
        haraka512_keyed_hi64(out, cur, round_key);
        refresh_slots(touched, job->ofs);
        uint64_t limb = 0;
        std::memcpy(&limb, out + 24, sizeof(limb));
        if (job->target_limb > limb) {
            if (job->shares) {
                (*job->shares)++;
            }
            if (job->on_share) {
                job->on_share(nonce, out, job->user);
            }
        }
        ran++;
    };
    for (uint32_t i = 0; i < job->count; ++i) {
        if (job->stop && job->stop->load(std::memory_order_relaxed)) {
            break;
        }
        const uint32_t nonce = static_cast<uint32_t>(job->first + i);
        __m128i w0 = base0;
        __m128i w1 = base1;
        __m128i w2 = base2;
        place_nonce(w0, w1, w2, job->counter_at, nonce);
        w2 = set_last_byte(w2, job->ch);
        const __m128i words[4] = {w0, w1, w2, fill1};
        if (!shadow || i + 1 >= job->count) {
            const uint64_t intermediate = vaim_single_clhash(key, words, job->key_mask, slots);
            finish(w0, w1, w2, nonce, intermediate, key, slots);
            continue;
        }
        const uint32_t nonce_b = static_cast<uint32_t>(job->first + i + 1);
        __m128i b0 = base0;
        __m128i b1 = base1;
        __m128i b2 = base2;
        place_nonce(b0, b1, b2, job->counter_at, nonce_b);
        b2 = set_last_byte(b2, job->ch);
        const __m128i words_b[4] = {b0, b1, b2, fill1};
        uint64_t inter_a = 0;
        uint64_t inter_b = 0;
        __m128i* slots_b[64];
        vaim_a72_pair(key, shadow, words, words_b, job->key_mask, slots, slots_b, &inter_a, &inter_b);
        finish(w0, w1, w2, nonce, inter_a, key, slots);
        finish(b0, b1, b2, nonce_b, inter_b, shadow, slots_b);
        ++i;
    }
    return ran;
}

#endif
