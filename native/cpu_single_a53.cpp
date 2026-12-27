// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 hellcatz
//
// Cortex-A53 kernel. Cases 0x14 and 0x18 take their trip count from the same
// indirect branch as the case id, so each count is straight-line code.
// vaim_a53_batch is that core's nonce loop. Other cores do not enter this
// file. It stays a separate object so single_clhash's schedule does not move.

#include "cpu_single_a53.h"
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

// rounds is the constant N, N-1, ..., 0. The bit test stays. The loop back does not.
#define VAIM_C14_STEP(R)                                                                                 \
    do {                                                                                                 \
        if (selector & (static_cast<uint64_t>(0x10000000) << (R))) {                                    \
            const __m128i onekey = _mm_load_si128(rc++);                                                 \
            const __m128i temp2 = _mm_load_si128(((R) & 1) ? pbuf : other);                              \
            acc = _mm_xor_si128(clmul_lo_hi(_mm_xor_si128(onekey, temp2)), acc);                         \
        } else {                                                                                         \
            __m128i onekey = _mm_load_si128(rc++);                                                       \
            __m128i temp2 = _mm_load_si128(((R) & 1) ? other : pbuf);                                    \
            aes2(onekey, temp2, rc, aes_at);                                                             \
            aes_at += 4;                                                                                 \
            mix2(onekey, temp2);                                                                         \
            acc = _mm_xor_si128(onekey, acc);                                                            \
            acc = _mm_xor_si128(temp2, acc);                                                             \
        }                                                                                                \
    } while (0)

#define VAIM_C14_END()                                                                                   \
    do {                                                                                                 \
        const __m128i tempa1 = _mm_load_si128(prand);                                                    \
        const __m128i tempa4 = _mm_load_si128(prandex);                                                  \
        _mm_store_si128(prandex, _mm_xor_si128(tempa1, mulhrs(acc, tempa1, hrs)));                       \
        _mm_store_si128(prand, tempa4);                                                                  \
        goto round_tail;                                                                                 \
    } while (0)

#define VAIM_C18_STEP(R)                                                                                 \
    do {                                                                                                 \
        if (selector & (static_cast<uint64_t>(0x10000000) << (R))) {                                    \
            onekey = _mm_load_si128(rc++);                                                               \
            const __m128i temp2 = _mm_load_si128(((R) & 1) ? pbuf : other);                              \
            onekey = _mm_xor_si128(onekey, temp2);                                                       \
            const int64_t dividend = low_i64(onekey);                                                    \
            acc = _mm_xor_si128(from_i32(static_cast<int32_t>(dividend % divisor)), acc);                \
        } else {                                                                                         \
            onekey = _mm_load_si128(rc++);                                                               \
            const __m128i temp2 = _mm_load_si128(((R) & 1) ? other : pbuf);                              \
            onekey = clmul_lo_hi(_mm_xor_si128(onekey, temp2));                                          \
            acc = _mm_xor_si128(mulhrs(acc, onekey, hrs), acc);                                          \
        }                                                                                                \
    } while (0)

#define VAIM_C18_END()                                                                                   \
    do {                                                                                                 \
        const __m128i saved = _mm_load_si128(prandex);                                                   \
        _mm_store_si128(prandex, onekey);                                                                \
        _mm_store_si128(prand, _mm_xor_si128(saved, acc));                                               \
        goto round_tail;                                                                                 \
    } while (0)

}  // namespace

extern "C" __attribute__((noinline)) uint64_t vaim_a53_clhash(
    __m128i* key, const __m128i buf[4], uint64_t key_mask, __m128i** touched) {
    const MulHrs hrs = mulhrs_state();
    const __m128i pbuf_copy[4] = {
        _mm_xor_si128(buf[0], buf[2]), _mm_xor_si128(buf[1], buf[3]), buf[2], buf[3]};
    key_mask >>= 4;
    __m128i acc = _mm_load_si128(key + (key_mask + 2));
    const __m128i length = clmul_lo_hi(_mm_set_epi64x(1024, 64));

    // Published once. The hot path is one load of this flag, then the case branch.
    // A thread-local here is a descriptor call on every hash.
    static const void* fold_labels[64];
    static std::atomic<int> fold_state{0};
    if (__builtin_expect(fold_state.load(std::memory_order_acquire) != 2, 0)) {
        int expected = 0;
        if (fold_state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
            const void* init[64] = {
                &&case_00, &&case_04, &&case_08, &&case_0c, &&case_10, &&case_14_0, &&case_18_0, &&case_1c,
                &&case_00, &&case_04, &&case_08, &&case_0c, &&case_10, &&case_14_1, &&case_18_1, &&case_1c,
                &&case_00, &&case_04, &&case_08, &&case_0c, &&case_10, &&case_14_2, &&case_18_2, &&case_1c,
                &&case_00, &&case_04, &&case_08, &&case_0c, &&case_10, &&case_14_3, &&case_18_3, &&case_1c,
                &&case_00, &&case_04, &&case_08, &&case_0c, &&case_10, &&case_14_4, &&case_18_4, &&case_1c,
                &&case_00, &&case_04, &&case_08, &&case_0c, &&case_10, &&case_14_5, &&case_18_5, &&case_1c,
                &&case_00, &&case_04, &&case_08, &&case_0c, &&case_10, &&case_14_6, &&case_18_6, &&case_1c,
                &&case_00, &&case_04, &&case_08, &&case_0c, &&case_10, &&case_14_7, &&case_18_7, &&case_1c,
            };
            for (int i = 0; i < 64; ++i) {
                fold_labels[i] = init[i];
            }
            fold_state.store(2, std::memory_order_release);
        } else {
            while (fold_state.load(std::memory_order_acquire) != 2) {
            }
        }
    }
    const void* const* labels = fold_labels;

    for (int64_t round = 0; round < 32; ++round) {
        const uint64_t selector = static_cast<uint64_t>(low_i64(acc));
        __m128i* prand = key + ((selector >> 5) & key_mask);
        __m128i* prandex = key + ((selector >> 32) & key_mask);
        *(touched++) = prand;
        *(touched++) = prandex;
        const __m128i* pbuf = pbuf_copy + (selector & 3);
        const __m128i* other = other_buf(pbuf, selector);
        // Bits 63:61 are the trip count minus one. Bits 4:2 are the case.
        const uint64_t slot = ((selector >> 58) & 0x38) | ((selector >> 2) & 7);
        goto *labels[slot];

    case_00: {
        const __m128i temp1 = _mm_load_si128(prandex);
        const __m128i temp2 = _mm_load_si128(other);
        const __m128i add1 = _mm_xor_si128(temp1, temp2);
        acc = _mm_xor_si128(clmul_lo_hi(add1), acc);
        const __m128i tempa2 = _mm_xor_si128(mulhrs(acc, temp1, hrs), temp1);
        const __m128i temp12 = _mm_load_si128(prand);
        _mm_store_si128(prand, tempa2);
        const __m128i temp22 = _mm_load_si128(pbuf);
        acc = _mm_xor_si128(clmul_lo_hi(_mm_xor_si128(temp12, temp22)), acc);
        _mm_store_si128(prandex, _mm_xor_si128(mulhrs(acc, temp12, hrs), temp12));
        goto round_tail;
    }
    case_04: {
        const __m128i temp1 = _mm_load_si128(prand);
        const __m128i temp2 = _mm_load_si128(pbuf);
        acc = _mm_xor_si128(clmul_lo_hi(_mm_xor_si128(temp1, temp2)), acc);
        acc = _mm_xor_si128(clmul_lo_hi(temp2), acc);
        const __m128i tempa2 = _mm_xor_si128(mulhrs(acc, temp1, hrs), temp1);
        const __m128i temp12 = _mm_load_si128(prandex);
        _mm_store_si128(prandex, tempa2);
        const __m128i temp22 = _mm_load_si128(other);
        acc = _mm_xor_si128(_mm_xor_si128(temp12, temp22), acc);
        _mm_store_si128(prand, _mm_xor_si128(mulhrs(acc, temp12, hrs), temp12));
        goto round_tail;
    }
    case_08: {
        const __m128i temp1 = _mm_load_si128(prandex);
        const __m128i temp2 = _mm_load_si128(pbuf);
        acc = _mm_xor_si128(_mm_xor_si128(temp1, temp2), acc);
        const __m128i tempa2 = _mm_xor_si128(mulhrs(acc, temp1, hrs), temp1);
        const __m128i temp12 = _mm_load_si128(prand);
        _mm_store_si128(prand, tempa2);
        const __m128i temp22 = _mm_load_si128(other);
        const __m128i add12 = _mm_xor_si128(temp12, temp22);
        acc = _mm_xor_si128(clmul_lo_hi(add12), acc);
        acc = _mm_xor_si128(clmul_lo_hi(temp22), acc);
        _mm_store_si128(prandex, _mm_xor_si128(mulhrs(acc, temp12, hrs), temp12));
        goto round_tail;
    }
    case_0c: {
        const __m128i temp1 = _mm_load_si128(prand);
        const __m128i temp2 = _mm_load_si128(other);
        const int32_t divisor = static_cast<int32_t>(static_cast<uint32_t>(selector));
        acc = _mm_xor_si128(_mm_xor_si128(temp1, temp2), acc);
        const int64_t dividend = low_i64(acc);
        acc = _mm_xor_si128(from_i32(static_cast<int32_t>(dividend % divisor)), acc);
        const __m128i tempa2 = _mm_xor_si128(mulhrs(acc, temp1, hrs), temp1);
        if (dividend & 1) {
            const __m128i temp12 = _mm_load_si128(prandex);
            _mm_store_si128(prandex, tempa2);
            const __m128i temp22 = _mm_load_si128(pbuf);
            const __m128i add12 = _mm_xor_si128(temp12, temp22);
            acc = _mm_xor_si128(clmul_lo_hi(add12), acc);
            acc = _mm_xor_si128(clmul_lo_hi(temp22), acc);
            _mm_store_si128(prand, _mm_xor_si128(mulhrs(acc, temp12, hrs), temp12));
        } else {
            const __m128i tempb3 = _mm_load_si128(prandex);
            _mm_store_si128(prandex, tempa2);
            _mm_store_si128(prand, tempb3);
            acc = _mm_xor_si128(_mm_load_si128(pbuf), acc);
        }
        goto round_tail;
    }
    case_10: {
        __m128i temp1 = _mm_load_si128(other);
        __m128i temp2 = _mm_load_si128(pbuf);
        aes2(temp1, temp2, prand, 0);
        mix2(temp1, temp2);
        aes2(temp1, temp2, prand, 4);
        mix2(temp1, temp2);
        aes2(temp1, temp2, prand, 8);
        mix2(temp1, temp2);
        acc = _mm_xor_si128(temp2, _mm_xor_si128(temp1, acc));
        const __m128i tempa1 = _mm_load_si128(prand);
        const __m128i tempa4 = _mm_load_si128(prandex);
        _mm_store_si128(prandex, _mm_xor_si128(tempa1, mulhrs(acc, tempa1, hrs)));
        _mm_store_si128(prand, tempa4);
        goto round_tail;
    }
    case_14_0: {
        __m128i* rc = prand;
        uint64_t aes_at = 0;
        VAIM_C14_STEP(0);
        VAIM_C14_END();
    }
    case_14_1: {
        __m128i* rc = prand;
        uint64_t aes_at = 0;
        VAIM_C14_STEP(1);
        VAIM_C14_STEP(0);
        VAIM_C14_END();
    }
    case_14_2: {
        __m128i* rc = prand;
        uint64_t aes_at = 0;
        VAIM_C14_STEP(2);
        VAIM_C14_STEP(1);
        VAIM_C14_STEP(0);
        VAIM_C14_END();
    }
    case_14_3: {
        __m128i* rc = prand;
        uint64_t aes_at = 0;
        VAIM_C14_STEP(3);
        VAIM_C14_STEP(2);
        VAIM_C14_STEP(1);
        VAIM_C14_STEP(0);
        VAIM_C14_END();
    }
    case_14_4: {
        __m128i* rc = prand;
        uint64_t aes_at = 0;
        VAIM_C14_STEP(4);
        VAIM_C14_STEP(3);
        VAIM_C14_STEP(2);
        VAIM_C14_STEP(1);
        VAIM_C14_STEP(0);
        VAIM_C14_END();
    }
    case_14_5: {
        __m128i* rc = prand;
        uint64_t aes_at = 0;
        VAIM_C14_STEP(5);
        VAIM_C14_STEP(4);
        VAIM_C14_STEP(3);
        VAIM_C14_STEP(2);
        VAIM_C14_STEP(1);
        VAIM_C14_STEP(0);
        VAIM_C14_END();
    }
    case_14_6: {
        __m128i* rc = prand;
        uint64_t aes_at = 0;
        VAIM_C14_STEP(6);
        VAIM_C14_STEP(5);
        VAIM_C14_STEP(4);
        VAIM_C14_STEP(3);
        VAIM_C14_STEP(2);
        VAIM_C14_STEP(1);
        VAIM_C14_STEP(0);
        VAIM_C14_END();
    }
    case_14_7: {
        __m128i* rc = prand;
        uint64_t aes_at = 0;
        VAIM_C14_STEP(7);
        VAIM_C14_STEP(6);
        VAIM_C14_STEP(5);
        VAIM_C14_STEP(4);
        VAIM_C14_STEP(3);
        VAIM_C14_STEP(2);
        VAIM_C14_STEP(1);
        VAIM_C14_STEP(0);
        VAIM_C14_END();
    }
    case_18_0: {
        __m128i* rc = prand;
        __m128i onekey = _mm_setzero_si128();
        const int32_t divisor = static_cast<int32_t>(static_cast<uint32_t>(selector));
        VAIM_C18_STEP(0);
        VAIM_C18_END();
    }
    case_18_1: {
        __m128i* rc = prand;
        __m128i onekey = _mm_setzero_si128();
        const int32_t divisor = static_cast<int32_t>(static_cast<uint32_t>(selector));
        VAIM_C18_STEP(1);
        VAIM_C18_STEP(0);
        VAIM_C18_END();
    }
    case_18_2: {
        __m128i* rc = prand;
        __m128i onekey = _mm_setzero_si128();
        const int32_t divisor = static_cast<int32_t>(static_cast<uint32_t>(selector));
        VAIM_C18_STEP(2);
        VAIM_C18_STEP(1);
        VAIM_C18_STEP(0);
        VAIM_C18_END();
    }
    case_18_3: {
        __m128i* rc = prand;
        __m128i onekey = _mm_setzero_si128();
        const int32_t divisor = static_cast<int32_t>(static_cast<uint32_t>(selector));
        VAIM_C18_STEP(3);
        VAIM_C18_STEP(2);
        VAIM_C18_STEP(1);
        VAIM_C18_STEP(0);
        VAIM_C18_END();
    }
    case_18_4: {
        __m128i* rc = prand;
        __m128i onekey = _mm_setzero_si128();
        const int32_t divisor = static_cast<int32_t>(static_cast<uint32_t>(selector));
        VAIM_C18_STEP(4);
        VAIM_C18_STEP(3);
        VAIM_C18_STEP(2);
        VAIM_C18_STEP(1);
        VAIM_C18_STEP(0);
        VAIM_C18_END();
    }
    case_18_5: {
        __m128i* rc = prand;
        __m128i onekey = _mm_setzero_si128();
        const int32_t divisor = static_cast<int32_t>(static_cast<uint32_t>(selector));
        VAIM_C18_STEP(5);
        VAIM_C18_STEP(4);
        VAIM_C18_STEP(3);
        VAIM_C18_STEP(2);
        VAIM_C18_STEP(1);
        VAIM_C18_STEP(0);
        VAIM_C18_END();
    }
    case_18_6: {
        __m128i* rc = prand;
        __m128i onekey = _mm_setzero_si128();
        const int32_t divisor = static_cast<int32_t>(static_cast<uint32_t>(selector));
        VAIM_C18_STEP(6);
        VAIM_C18_STEP(5);
        VAIM_C18_STEP(4);
        VAIM_C18_STEP(3);
        VAIM_C18_STEP(2);
        VAIM_C18_STEP(1);
        VAIM_C18_STEP(0);
        VAIM_C18_END();
    }
    case_18_7: {
        __m128i* rc = prand;
        __m128i onekey = _mm_setzero_si128();
        const int32_t divisor = static_cast<int32_t>(static_cast<uint32_t>(selector));
        VAIM_C18_STEP(7);
        VAIM_C18_STEP(6);
        VAIM_C18_STEP(5);
        VAIM_C18_STEP(4);
        VAIM_C18_STEP(3);
        VAIM_C18_STEP(2);
        VAIM_C18_STEP(1);
        VAIM_C18_STEP(0);
        VAIM_C18_END();
    }
    case_1c: {
        const __m128i temp1 = _mm_load_si128(pbuf);
        const __m128i temp2 = _mm_load_si128(prandex);
        acc = _mm_xor_si128(clmul_lo_hi(_mm_xor_si128(temp1, temp2)), acc);
        const __m128i tempa2 = _mm_xor_si128(mulhrs(acc, temp2, hrs), temp2);
        const __m128i tempa3 = _mm_load_si128(prand);
        _mm_store_si128(prand, tempa2);
        acc = _mm_xor_si128(tempa3, acc);
        acc = _mm_xor_si128(_mm_load_si128(other), acc);
        _mm_store_si128(prandex, _mm_xor_si128(mulhrs(acc, tempa3, hrs), tempa3));
        goto round_tail;
    }
    round_tail:
        const uint64_t pi = selector & 3;
        const __m128i p = pbuf_copy[pi];
        const __m128i q = pbuf_copy[pi ^ 1];
        const __m128i px = pbuf_copy[pi ^ 2];
        const __m128i qx = pbuf_copy[pi ^ 3];
        const __m128i stamp = _mm_set_epi64x(-1, round + 1);
        const __m128i addp = _mm_xor_si128(
            _mm_xor_si128(p, qx), _mm_xor_si128(_mm_load_si128(prand), _mm_load_si128(prandex)));
        const __m128i clp = clmul_lo_hi(addp);
        const __m128i mixed = _mm_xor_si128(_mm_xor_si128(p, clp), stamp);
        const __m128i clq = clmul_lo_hi(_mm_xor_si128(_mm_xor_si128(q, px), mixed));
        acc = _mm_xor_si128(acc, _mm_xor_si128(_mm_xor_si128(clp, clq), stamp));
    }

    acc = _mm_xor_si128(acc, length);
    return static_cast<uint64_t>(low_i64(reduce64(acc)));
}

#undef VAIM_C14_STEP
#undef VAIM_C14_END
#undef VAIM_C18_STEP
#undef VAIM_C18_END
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

}  // namespace

// Compare the folded walk with the shared walk on this nonce, then put the key back.
// The move-scratch tail sits past the pristine image and is not part of the key.
__attribute__((cold)) int vaim_a53_accept(const VaimSingleJob* job) {
    const size_t work = static_cast<size_t>(job->ofs) * sizeof(__m128i);
    const size_t pristine = static_cast<size_t>(job->key_mask) + 1u;
    if (job->ofs == 0 || job->ofs > 4096u || job->key_mask == 0 || job->key_mask > (1u << 20)) {
        return 0;
    }
    auto** slots = static_cast<__m128i**>(job->move_scratch);
    auto* key = static_cast<__m128i*>(job->hash_key);
    const __m128i* base = reinterpret_cast<const __m128i*>(job->base);
    __m128i w0 = _mm_loadu_si128(base);
    __m128i w1 = _mm_loadu_si128(base + 1);
    __m128i w2 = _mm_loadu_si128(base + 2);
    place_nonce(w0, w1, w2, job->counter_at, static_cast<uint32_t>(job->first));
    w2 = set_last_byte(w2, job->ch);
    const __m128i fill1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job->fill1));
    const __m128i words[4] = {w0, w1, w2, fill1};
    const size_t bytes = work + pristine;
    unsigned char* saved = static_cast<unsigned char*>(std::malloc(bytes));
    unsigned char* after = static_cast<unsigned char*>(std::malloc(bytes));
    if (!saved || !after) {
        std::free(saved);
        std::free(after);
        return 0;
    }
    std::memcpy(saved, key, bytes);
    const uint64_t inter0 = vaim_single_clhash(key, words, job->key_mask, slots);
    std::memcpy(after, key, bytes);
    std::memcpy(key, saved, bytes);
    const uint64_t inter1 = vaim_a53_clhash(key, words, job->key_mask, slots);
    const int same_inter = inter0 == inter1 ? 1 : 0;
    const int same_key = std::memcmp(key, after, bytes) == 0 ? 1 : 0;
    std::memcpy(key, saved, bytes);
    std::free(saved);
    std::free(after);
    if (!same_inter || !same_key) {
        vaim_logf(
            VAIM_LOG_WARN,
            "hash",
            "CPU hash mode=a53 mismatch inter=%d key=%d",
            same_inter,
            same_key);
        return 0;
    }
    return 1;
}

uint32_t vaim_a53_batch(const VaimSingleJob* job) {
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
        const uint64_t intermediate = vaim_a53_clhash(key, words, job->key_mask, slots);
        w2 = set_last_byte(w2, static_cast<unsigned char>(intermediate));
        const __m128i filled = shuffle_low(intermediate, shuf2);
        _mm_store_si128(reinterpret_cast<__m128i*>(cur), w0);
        _mm_store_si128(reinterpret_cast<__m128i*>(cur + 16), w1);
        _mm_store_si128(reinterpret_cast<__m128i*>(cur + 32), w2);
        _mm_store_si128(reinterpret_cast<__m128i*>(cur + 48), filled);
        const u128* round_key = reinterpret_cast<const u128*>(key) + (intermediate & 511u);
        haraka512_keyed_hi64(out, cur, round_key);
        refresh_slots(slots, job->ofs);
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
    }
    return ran;
}

#endif
