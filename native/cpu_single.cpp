// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 hellcatz
//
// Derived from the VerusHash 2.3 single-nonce walk in VerusCoin
// verus_clhash.cpp, dev commit 09f8bfa13d9ecc22133b29537c576e8c30af8a18.
// The original file remains under native/crypto/ and keeps its own
// copyright notice.
//
// Changes from that walk: the job base stays in four vector registers, the
// AArch64 path uses NEON multiply, fused AES, a known-valid table lookup,
// and PMULL, and the x86_64 path uses SSE, AES-NI, and PCLMUL. The keyed
// final is vaim's haraka512_keyed_hi64. Cortex-A53 and Cortex-A72 batches
// live in their own files and are not called from this walk.

#include "cpu_single.h"
#include "verus_hash.h"

#include <cstdint>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

extern "C" void haraka512_keyed_hi64(unsigned char* out, const unsigned char* in, const u128* rc);

namespace {

#define VAIM_INLINE __attribute__((always_inline)) inline

struct MulHrs {
#if defined(__aarch64__)
    int16x8_t minu;
#endif
};

VAIM_INLINE MulHrs mulhrs_state() {
#if defined(__aarch64__)
    MulHrs state;
    state.minu = vdupq_n_s16(INT16_MIN);
    return state;
#else
    return MulHrs{};
#endif
}

VAIM_INLINE __m128i mulhrs(__m128i a, __m128i b, const MulHrs& state) {
#if defined(__aarch64__)
    const int16x8_t x = vreinterpretq_s16_s64(a);
    const int16x8_t y = vreinterpretq_s16_s64(b);
    const uint16x8_t wraps = vceqq_s16(vmaxq_s16(x, y), state.minu);
    return vreinterpretq_s64_s16(vsubq_s16(vqrdmulhq_s16(x, y), vreinterpretq_s16_u16(wraps)));
#else
    (void)state;
    return _mm_mulhrs_epi16(a, b);
#endif
}

VAIM_INLINE __m128i clmul_lo_hi(__m128i a) {
#if defined(__aarch64__)
    const uint64x2_t v = vreinterpretq_u64_s64(a);
    const poly64_t lo = vget_lane_p64(vreinterpret_p64_u64(vget_low_u64(v)), 0);
    const poly64_t hi = vget_lane_p64(vreinterpret_p64_u64(vget_high_u64(v)), 0);
    return vreinterpretq_s64_u64(vreinterpretq_u64_p128(vmull_p64(lo, hi)));
#else
    return _mm_clmulepi64_si128(a, a, 0x10);
#endif
}

VAIM_INLINE __m128i clmul_hi_lo(__m128i a, __m128i b) {
#if defined(__aarch64__)
    const uint64x2_t av = vreinterpretq_u64_s64(a);
    const uint64x2_t bv = vreinterpretq_u64_s64(b);
    const poly64_t hi = vget_lane_p64(vreinterpret_p64_u64(vget_high_u64(av)), 0);
    const poly64_t lo = vget_lane_p64(vreinterpret_p64_u64(vget_low_u64(bv)), 0);
    return vreinterpretq_s64_u64(vreinterpretq_u64_p128(vmull_p64(hi, lo)));
#else
    return _mm_clmulepi64_si128(a, b, 0x01);
#endif
}

VAIM_INLINE __m128i aes2_fused(__m128i s, __m128i rk0, __m128i rk1) {
#if defined(__aarch64__)
    uint8x16_t v = vreinterpretq_u8_s64(s);
    v = vaeseq_u8(v, vdupq_n_u8(0));
    v = vaesmcq_u8(v);
    v = vaeseq_u8(v, vreinterpretq_u8_s64(rk0));
    v = vaesmcq_u8(v);
    return vreinterpretq_s64_u8(veorq_u8(v, vreinterpretq_u8_s64(rk1)));
#else
    s = _mm_aesenc_si128(s, rk0);
    return _mm_aesenc_si128(s, rk1);
#endif
}

VAIM_INLINE void aes2(__m128i& s0, __m128i& s1, const __m128i* keys, uint64_t index) {
    s0 = aes2_fused(s0, keys[index], keys[index + 2]);
    s1 = aes2_fused(s1, keys[index + 1], keys[index + 3]);
}

VAIM_INLINE void mix2(__m128i& s0, __m128i& s1) {
#if defined(__aarch64__)
    const uint32x4_t a = vreinterpretq_u32_s64(s0);
    const uint32x4_t b = vreinterpretq_u32_s64(s1);
    s0 = vreinterpretq_s64_u32(vzip1q_u32(a, b));
    s1 = vreinterpretq_s64_u32(vzip2q_u32(a, b));
#else
    const __m128i tmp = _mm_unpacklo_epi32(s0, s1);
    s1 = _mm_unpackhi_epi32(s0, s1);
    s0 = tmp;
#endif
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

VAIM_INLINE __m128i shuffle_low(uint64_t value, __m128i index) {
#if defined(__aarch64__)
    uint64x2_t data = vdupq_n_u64(0);
    data = vsetq_lane_u64(value, data, 0);
    const uint8x16_t out = vqtbl1q_u8(vreinterpretq_u8_u64(data), vreinterpretq_u8_s64(index));
    return vreinterpretq_s64_u8(out);
#else
    alignas(16) uint64_t raw = value;
    return _mm_shuffle_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(&raw)), index);
#endif
}

VAIM_INLINE __m128i set_last_byte(__m128i v, unsigned char byte) {
    const __m128i mask = _mm_slli_si128(_mm_cvtsi32_si128(0xff), 15);
    const __m128i placed = _mm_slli_si128(_mm_cvtsi32_si128(byte), 15);
    return _mm_or_si128(_mm_andnot_si128(mask, v), placed);
}

// aarch64 keeps the branched cases below. The both-arms blend gained about
// 8% on Skylake-X and cost about 0.1 MH/s on the RockPro64.
#if !defined(__aarch64__)
// Same scalar high multiply as the stock lanes remainder. A __int128 product
// here was widened to 256-bit multiply on the grouped walk and dropped the
// Skylake-X clock. One nonce stays on mulq.
VAIM_INLINE uint64_t mulhi_u64(uint64_t a, uint64_t b) {
#if defined(__x86_64__)
    uint64_t hi;
    uint64_t lo;
    __asm__("mulq %2" : "=a"(lo), "=d"(hi) : "r"(b), "0"(a) : "cc");
    return hi;
#else
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}

VAIM_INLINE int32_t signedremainder(int64_t dividend, uint64_t divisor_size, uint64_t reciprocal) {
    const uint64_t sign = static_cast<uint64_t>(dividend >> 63);
    const uint64_t dividend_size = (static_cast<uint64_t>(dividend) ^ sign) - sign;
    const uint64_t quotient = mulhi_u64(dividend_size, reciprocal);
    uint64_t remainder = dividend_size - quotient * divisor_size;
    remainder -= divisor_size & (0 - static_cast<uint64_t>(remainder >= divisor_size));
    return static_cast<int32_t>((remainder ^ sign) - sign);
}

VAIM_INLINE __m128i selectbits(__m128i when_clear, __m128i when_set, uint64_t bit) {
    const __m128i mask = _mm_set1_epi64x(-static_cast<int64_t>(bit));
    return _mm_xor_si128(when_clear, _mm_and_si128(_mm_xor_si128(when_clear, when_set), mask));
}

VAIM_INLINE __m128i choose(__m128i when_clear, __m128i when_set, __m128i mask) {
    return _mm_xor_si128(when_clear, _mm_and_si128(_mm_xor_si128(when_clear, when_set), mask));
}

#if !defined(__clang__) && !defined(__aarch64__)
VAIM_INLINE __m128i choosesign(__m128i when_clear, __m128i when_set, __m128i sign) {
    return _mm_castpd_si128(
        _mm_blendv_pd(_mm_castsi128_pd(when_clear), _mm_castsi128_pd(when_set), _mm_castsi128_pd(sign)));
}

VAIM_INLINE __m128i choosebit(__m128i when_clear, __m128i when_set, __m128i selector, int bit) {
    return choosesign(when_clear, when_set, _mm_slli_epi64(selector, 63 - bit));
}
#else
VAIM_INLINE __m128i selectorbit(__m128i selector, int bit) {
    return _mm_cmpgt_epi64(_mm_setzero_si128(), _mm_slli_epi64(selector, 63 - bit));
}

VAIM_INLINE __m128i choosebit(__m128i when_clear, __m128i when_set, __m128i selector, int bit) {
    return choose(when_clear, when_set, selectorbit(selector, bit));
}
#endif

// Both arms of one case-14 step. The selector bit is data-dependent, so the
// lanes walk blends the carryless product with the AES mix instead of branching.
VAIM_INLINE void aesclmulround(
    __m128i& acc, uint64_t selector, __m128i buf, __m128i pair, const __m128i*& round_key,
    uint64_t& aes_at, uint64_t round) {
    const uint64_t clmul = (selector >> (28 + round)) & 1;
    const __m128i onekey = _mm_load_si128(round_key);
    round_key += 1;

    const __m128i add1 = _mm_xor_si128(onekey, round & 1 ? buf : pair);
    const __m128i clprod1 = clmul_lo_hi(add1);

    __m128i temp1 = _mm_aesenc_si128(onekey, round_key[aes_at]);
    __m128i temp2 = _mm_aesenc_si128(round & 1 ? pair : buf, round_key[aes_at + 1]);
    temp1 = _mm_aesenc_si128(temp1, round_key[aes_at + 2]);
    temp2 = _mm_aesenc_si128(temp2, round_key[aes_at + 3]);
    const __m128i mixed = _mm_xor_si128(_mm_unpacklo_epi32(temp1, temp2), _mm_unpackhi_epi32(temp1, temp2));

    const __m128i wide = _mm_set1_epi64x(static_cast<int64_t>(selector));
    acc = _mm_xor_si128(acc, choosebit(mixed, clprod1, wide, 28 + static_cast<int>(round)));
    aes_at += (clmul ^ 1) << 2;
}

// Both arms of one case-18 step. The remainder uses the lanes reciprocal.
VAIM_INLINE void moduloclmulround(
    __m128i& acc, __m128i& onekey, uint64_t selector, __m128i buf, __m128i pair, const __m128i*& round_key,
    uint64_t divisor_size, uint64_t reciprocal, uint64_t round, const MulHrs& hrs) {
    const __m128i key = _mm_load_si128(round_key);
    round_key += 1;

    const __m128i dividend_key = _mm_xor_si128(key, round & 1 ? buf : pair);
    const __m128i remainder = from_i32(signedremainder(low_i64(dividend_key), divisor_size, reciprocal));

    const __m128i add1 = _mm_xor_si128(key, round & 1 ? pair : buf);
    const __m128i clmul_key = clmul_lo_hi(add1);
    const __m128i clprod2 = mulhrs(acc, clmul_key, hrs);

    const __m128i wide = _mm_set1_epi64x(static_cast<int64_t>(selector));
    const int bit = 28 + static_cast<int>(round);
    acc = _mm_xor_si128(acc, choosebit(clprod2, remainder, wide, bit));
    onekey = choosebit(clmul_key, dividend_key, wide, bit);
}
#endif

// The base stays in registers. The stack image exists only so a runtime
// counter offset can be written without a 64-byte copy from the job.
VAIM_INLINE void place_nonce(__m128i& w0, __m128i& w1, __m128i& w2, uint32_t at, uint32_t nonce) {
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

VAIM_INLINE const __m128i* other_buf(const __m128i* pbuf, uint64_t selector) {
    return pbuf - (((selector & 1) << 1) - 1);
}

#if defined(__aarch64__) && !defined(__clang__)
// g++ refuses to copy an always_inline function that takes a label address.
// The call stays once per hash, which is the measured shape.
__attribute__((noinline))
#else
VAIM_INLINE
#endif
uint64_t single_clhash(
    __m128i* key, const __m128i buf[4], uint64_t key_mask, __m128i** touched, const MulHrs& hrs) {
    const __m128i pbuf_copy[4] = {
        _mm_xor_si128(buf[0], buf[2]), _mm_xor_si128(buf[1], buf[3]), buf[2], buf[3]};
    key_mask >>= 4;
    __m128i acc = _mm_load_si128(key + (key_mask + 2));
    const __m128i length = clmul_lo_hi(_mm_set_epi64x(1024, 64));
#if defined(__aarch64__)
    // The case bits are random. A comparison tree misses two or three times
    // a round on the A53 and the A72. These labels are one indirect branch.
    const void* const case_labels[] = {
        &&case_00, &&case_04, &&case_08, &&case_0c, &&case_10, &&case_14, &&case_18, &&case_1c,
    };
#endif

    for (int64_t round = 0; round < 32; ++round) {
        const uint64_t selector = static_cast<uint64_t>(low_i64(acc));
        __m128i* prand = key + ((selector >> 5) & key_mask);
        __m128i* prandex = key + ((selector >> 32) & key_mask);
        *(touched++) = prand;
        *(touched++) = prandex;
        const __m128i* pbuf = pbuf_copy + (selector & 3);
        const __m128i* other = other_buf(pbuf, selector);

#if defined(__aarch64__)
        goto *case_labels[(selector >> 2) & 7];
#define VAIM_NEXT goto round_tail
#else
        switch (selector & 0x1c) {
#define VAIM_NEXT break
#endif
#if defined(__aarch64__)
        case_00:
#else
        case 0:
#endif
        {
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
            VAIM_NEXT;
        }
#if defined(__aarch64__)
        case_04:
#else
        case 4:
#endif
        {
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
            VAIM_NEXT;
        }
#if defined(__aarch64__)
        case_08:
#else
        case 8:
#endif
        {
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
            VAIM_NEXT;
        }
#if defined(__aarch64__)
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
            VAIM_NEXT;
        }
#else
        case 0xc: {
            const __m128i rand = _mm_load_si128(prand);
            const __m128i randex = _mm_load_si128(prandex);
            const __m128i buf = _mm_load_si128(pbuf);
            const __m128i pair = _mm_load_si128(other);
            const int32_t divisor = static_cast<int32_t>(static_cast<uint32_t>(selector));
            acc = _mm_xor_si128(_mm_xor_si128(rand, pair), acc);
            const int64_t dividend = low_i64(acc);
            acc = _mm_xor_si128(from_i32(static_cast<int32_t>(dividend % divisor)), acc);
            const __m128i new_randex = _mm_xor_si128(mulhrs(acc, rand, hrs), rand);
            _mm_store_si128(prandex, new_randex);

            const __m128i add12 = _mm_xor_si128(randex, buf);
            const __m128i clprod12 = clmul_lo_hi(add12);
            const __m128i clprod22 = clmul_lo_hi(buf);
            const __m128i odd_acc = _mm_xor_si128(clprod22, _mm_xor_si128(clprod12, acc));
            const __m128i odd_rand = _mm_xor_si128(mulhrs(odd_acc, randex, hrs), randex);
            const __m128i even_acc = _mm_xor_si128(buf, acc);
            const uint64_t odd = static_cast<uint64_t>(dividend) & 1u;
            _mm_store_si128(prand, selectbits(randex, odd_rand, odd));
            acc = selectbits(even_acc, odd_acc, odd);
            VAIM_NEXT;
        }
#endif
#if defined(__aarch64__)
        case_10:
#else
        case 0x10:
#endif
        {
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
            VAIM_NEXT;
        }
#if defined(__aarch64__)
        case_14: {
            __m128i* rc = prand;
            uint64_t rounds = selector >> 61;
            uint64_t aes_at = 0;
            do {
                if (selector & ((static_cast<uint64_t>(0x10000000) << rounds))) {
                    const __m128i onekey = _mm_load_si128(rc++);
                    const __m128i temp2 = _mm_load_si128((rounds & 1) ? pbuf : other);
                    acc = _mm_xor_si128(clmul_lo_hi(_mm_xor_si128(onekey, temp2)), acc);
                } else {
                    __m128i onekey = _mm_load_si128(rc++);
                    __m128i temp2 = _mm_load_si128((rounds & 1) ? other : pbuf);
                    aes2(onekey, temp2, rc, aes_at);
                    aes_at += 4;
                    mix2(onekey, temp2);
                    acc = _mm_xor_si128(onekey, acc);
                    acc = _mm_xor_si128(temp2, acc);
                }
            } while (rounds--);
            const __m128i tempa1 = _mm_load_si128(prand);
            const __m128i tempa4 = _mm_load_si128(prandex);
            _mm_store_si128(prandex, _mm_xor_si128(tempa1, mulhrs(acc, tempa1, hrs)));
            _mm_store_si128(prand, tempa4);
            VAIM_NEXT;
        }
        case_18: {
            __m128i* rc = prand;
            uint64_t rounds = selector >> 61;
            __m128i onekey = _mm_setzero_si128();
            do {
                if (selector & ((static_cast<uint64_t>(0x10000000) << rounds))) {
                    onekey = _mm_load_si128(rc++);
                    const __m128i temp2 = _mm_load_si128((rounds & 1) ? pbuf : other);
                    onekey = _mm_xor_si128(onekey, temp2);
                    const int32_t divisor = static_cast<int32_t>(static_cast<uint32_t>(selector));
                    const int64_t dividend = low_i64(onekey);
                    acc = _mm_xor_si128(from_i32(static_cast<int32_t>(dividend % divisor)), acc);
                } else {
                    onekey = _mm_load_si128(rc++);
                    const __m128i temp2 = _mm_load_si128((rounds & 1) ? other : pbuf);
                    onekey = clmul_lo_hi(_mm_xor_si128(onekey, temp2));
                    acc = _mm_xor_si128(mulhrs(acc, onekey, hrs), acc);
                }
            } while (rounds--);
            const __m128i saved = _mm_load_si128(prandex);
            _mm_store_si128(prandex, onekey);
            _mm_store_si128(prand, _mm_xor_si128(saved, acc));
            VAIM_NEXT;
        }
#else
        case 0x14: {
            const __m128i rand = _mm_load_si128(prand);
            const __m128i randex = _mm_load_si128(prandex);
            const __m128i buf = _mm_load_si128(pbuf);
            const __m128i pair = _mm_load_si128(other);
            const __m128i* round_key = prand;
            uint64_t rounds = selector >> 61;
            uint64_t aes_at = 0;
            do {
                aesclmulround(acc, selector, buf, pair, round_key, aes_at, rounds);
            } while (rounds--);
            _mm_store_si128(prandex, _mm_xor_si128(rand, mulhrs(acc, rand, hrs)));
            _mm_store_si128(prand, randex);
            VAIM_NEXT;
        }
        case 0x18: {
            const __m128i randex = _mm_load_si128(prandex);
            const __m128i buf = _mm_load_si128(pbuf);
            const __m128i pair = _mm_load_si128(other);
            const int64_t divisor = static_cast<int32_t>(static_cast<uint32_t>(selector));
            const uint64_t divisor_sign = static_cast<uint64_t>(divisor >> 63);
            const uint64_t divisor_size = (static_cast<uint64_t>(divisor) ^ divisor_sign) - divisor_sign;
            const uint64_t reciprocal = ~static_cast<uint64_t>(0) / divisor_size;
            const __m128i* round_key = prand;
            uint64_t rounds = selector >> 61;
            __m128i onekey = _mm_setzero_si128();
            do {
                moduloclmulround(
                    acc, onekey, selector, buf, pair, round_key, divisor_size, reciprocal, rounds, hrs);
            } while (rounds--);
            _mm_store_si128(prandex, onekey);
            _mm_store_si128(prand, _mm_xor_si128(randex, acc));
            VAIM_NEXT;
        }
#endif
#if defined(__aarch64__)
        case_1c:
#else
        case 0x1c:
#endif
        {
            const __m128i temp1 = _mm_load_si128(pbuf);
            const __m128i temp2 = _mm_load_si128(prandex);
            acc = _mm_xor_si128(clmul_lo_hi(_mm_xor_si128(temp1, temp2)), acc);
            const __m128i tempa2 = _mm_xor_si128(mulhrs(acc, temp2, hrs), temp2);
            const __m128i tempa3 = _mm_load_si128(prand);
            _mm_store_si128(prand, tempa2);
            acc = _mm_xor_si128(tempa3, acc);
            acc = _mm_xor_si128(_mm_load_si128(other), acc);
            _mm_store_si128(prandex, _mm_xor_si128(mulhrs(acc, tempa3, hrs), tempa3));
            VAIM_NEXT;
        }
#if !defined(__aarch64__)
        default:
            break;
        }
#endif
#undef VAIM_NEXT
#if defined(__aarch64__)
    round_tail:
#endif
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

void refresh_slots(__m128i** slots, uint32_t ofs) {
    for (int i = 0; i < 64; ++i) {
        _mm_store_si128(slots[i], *(slots[i] + ofs));
    }
}

}  // namespace

#if defined(__aarch64__)
// Clang passes MulHrs in a vector register when single_clhash has only
// callers that own the value. That reschedules the walk. This forwarder
// takes the reference, so the argument stays a pointer and the body stays
// the measured one. The batch still calls single_clhash directly.
__attribute__((noinline)) static uint64_t vaim_single_forward(
    __m128i* key, const __m128i buf[4], uint64_t key_mask, __m128i** touched, const MulHrs& hrs) {
    return single_clhash(key, buf, key_mask, touched, hrs);
}

// Outlined copy for the core kernels' self-check and an odd leftover nonce.
extern "C" __attribute__((noinline)) uint64_t vaim_single_clhash(
    __m128i* key, const __m128i buf[4], uint64_t key_mask, __m128i** touched) {
    return vaim_single_forward(key, buf, key_mask, touched, mulhrs_state());
}
#endif

uint32_t vaim_single_batch(const VaimSingleJob* job) {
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
    const MulHrs hrs = mulhrs_state();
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
        const uint64_t intermediate = single_clhash(key, words, job->key_mask, slots, hrs);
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
