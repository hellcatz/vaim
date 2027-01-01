// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 hellcatz
//
// Derived from the lanes walk in VerusCoin verus_clhash.cpp, dev commit
// 09f8bfa13d9ecc22133b29537c576e8c30af8a18. The original file remains
// under native/crypto/ and keeps its own copyright notice.
//
// Changes from that walk: the width is dynamic, up to 64 lanes, and each
// class mask is one 64-bit word. The job input is vaim's. The keyed final
// is vaim's haraka512_keyed_hi64. Intel x86_64 prefetches the next lane.
// Lane keys are one cache line past the key so 4K pages do not alias, and
// the struct shares their allocation.

#include "cpu_lanes.h"
#include "hash_abi.h"
#include "verus_hash.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#if defined(_WIN32)
#include <malloc.h>
#endif
#if !defined(_WIN32)
#include <unistd.h>
#endif
#if defined(__linux__) && defined(__x86_64__)
#include <sys/mman.h>
#endif
#if defined(__x86_64__)
#include <cpuid.h>
#endif

extern "C" void haraka512_keyed_hi64(unsigned char* out, const unsigned char* in, const u128* rc);

namespace {

#define VAIM_INLINE __attribute__((always_inline)) inline

enum {
    kRounds = 32,
    kIdle = 0xff,
    kKeyBytes = VAIM_KEY_BYTES,
    kAccLane = 513
};

// aarch64 0x14 and 0x18 few/many trips are one counted loop, so those lanes
// share a class. x86 still splits them.
#if defined(__aarch64__)
constexpr int kClasses = 8;
#else
constexpr int kClasses = 10;
#endif

// The copy is kKeyBytes. One extra cache line keeps lanes 32 apart off the
// same 4K offset. Those padding bytes are not part of the key.
constexpr int kKeyStride = (kKeyBytes + 127) & ~63;

static_assert(VAIM_LANES_MAX == 64, "class masks are one 64-bit word");
static_assert(kKeyBytes % 64 == 0, "the key copy is a whole number of cache lines");
static_assert(kKeyStride == 8896, "lane keys are 8896 bytes apart");
static_assert(kKeyStride % 64 == 0, "each lane key stays 64-byte aligned");
static_assert((511u << 4) <= 65535u, "a key lane offset fits in the journal");

struct Operands {
    __m128i buf;
    __m128i pairBuf;
    __m128i mixFirst;
    __m128i mixSecond;
};

struct Step {
    __m128i acc;
    __m128i rand;
    __m128i randex;
    __m128i buf;
    __m128i pairBuf;
    __m128i* prand;
    __m128i* prandex;
    uint64_t selector;
};

#if defined(__aarch64__)
VAIM_INLINE __m128i lanemulhrs(__m128i a, __m128i b) {
    const int16x8_t x = vreinterpretq_s16_s64(a);
    const int16x8_t y = vreinterpretq_s16_s64(b);
    const uint16x8_t wraps = vceqq_s16(vmaxq_s16(x, y), vdupq_n_s16(INT16_MIN));
    return vreinterpretq_s64_s16(vsubq_s16(vqrdmulhq_s16(x, y), vreinterpretq_s16_u16(wraps)));
}
#else
VAIM_INLINE __m128i lanemulhrs(__m128i a, __m128i b) {
    return _mm_mulhrs_epi16(a, b);
}
#endif

#if defined(__aarch64__)
VAIM_INLINE unsigned char mineclass(uint64_t selector) {
    return static_cast<unsigned char>((selector >> 2) & 7u);
}
#else
VAIM_INLINE unsigned char mineclass(uint64_t selector) {
    static const unsigned char classes[64] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
        4, 4, 4, 4, 4, 4, 4, 4, 5, 8, 5, 8, 5, 8, 5, 8, 6, 9, 6, 9, 6, 9, 6, 9, 7, 7, 7, 7, 7, 7, 7, 7};
    return classes[((selector << 1) | (selector >> 63)) & 0x39];
}
#endif

#if defined(__aarch64__)
VAIM_INLINE void laneclasses64(const unsigned char* nextClass, uint64_t* pending) {
    static const uint8_t laneBits[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t bits = vld1q_u8(laneBits);
    const uint8x16_t classes[4] = {
        vld1q_u8(nextClass), vld1q_u8(nextClass + 16), vld1q_u8(nextClass + 32), vld1q_u8(nextClass + 48)};
    uint64_t plane[3];
    for (int i = 0; i < 3; i++) {
        const uint8x16_t wanted = vdupq_n_u8(static_cast<uint8_t>(1 << i));
        const uint8x16_t low = vpaddq_u8(
            vandq_u8(vtstq_u8(classes[0], wanted), bits), vandq_u8(vtstq_u8(classes[1], wanted), bits));
        const uint8x16_t high = vpaddq_u8(
            vandq_u8(vtstq_u8(classes[2], wanted), bits), vandq_u8(vtstq_u8(classes[3], wanted), bits));
        const uint8x16_t nibbles = vpaddq_u8(low, high);
        plane[i] = vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(nibbles, nibbles)), 0);
    }
    // 0xff marks a lane past the group. Its low 3 bits would match class 7.
    const uint8x16_t idleWanted = vdupq_n_u8(0xf8);
    const uint8x16_t idleLow = vpaddq_u8(
        vandq_u8(vtstq_u8(classes[0], idleWanted), bits), vandq_u8(vtstq_u8(classes[1], idleWanted), bits));
    const uint8x16_t idleHigh = vpaddq_u8(
        vandq_u8(vtstq_u8(classes[2], idleWanted), bits), vandq_u8(vtstq_u8(classes[3], idleWanted), bits));
    const uint8x16_t idleNibbles = vpaddq_u8(idleLow, idleHigh);
    const uint64_t idle = vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(idleNibbles, idleNibbles)), 0);
    for (int i = 0; i < kClasses; i++) {
        const uint64_t match = (i & 1 ? plane[0] : ~plane[0]) & (i & 2 ? plane[1] : ~plane[1]) &
                               (i & 4 ? plane[2] : ~plane[2]);
        pending[i] = match & ~idle;
    }
}

VAIM_INLINE void classmasks(const unsigned char* nextClass, uint64_t pending[kClasses]) {
    laneclasses64(nextClass, pending);
}
#else
VAIM_INLINE void classword(const unsigned char* nextClass, int minedClass, uint64_t* out) {
    const __m128i wanted = _mm_set1_epi8(static_cast<char>(minedClass));
    uint64_t lanes = 0;
    for (int i = 0; i < 64; i += 16) {
        const __m128i classes = _mm_load_si128(reinterpret_cast<const __m128i*>(nextClass + i));
        lanes |= static_cast<uint64_t>(static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(classes, wanted))))
                 << i;
    }
    *out = lanes;
}

VAIM_INLINE void classmasks(const unsigned char* nextClass, uint64_t pending[kClasses]) {
    for (int mined = 0; mined < kClasses; mined++) {
        classword(nextClass, mined, &pending[mined]);
    }
}
#endif

VAIM_INLINE __m128i selectbits(__m128i whenClear, __m128i whenSet, uint64_t bit) {
    const __m128i mask = _mm_set1_epi64x(-static_cast<int64_t>(bit));
    return _mm_xor_si128(whenClear, _mm_and_si128(_mm_xor_si128(whenClear, whenSet), mask));
}

VAIM_INLINE int32_t signedremainder(int64_t dividend, uint64_t divisorSize, uint64_t reciprocal) {
    const uint64_t sign = static_cast<uint64_t>(dividend >> 63);
    const uint64_t dividendSize = (static_cast<uint64_t>(dividend) ^ sign) - sign;
    const uint64_t quotient = static_cast<uint64_t>((static_cast<unsigned __int128>(dividendSize) * reciprocal) >> 64);
    uint64_t remainder = dividendSize - quotient * divisorSize;
    remainder -= divisorSize & (0 - static_cast<uint64_t>(remainder >= divisorSize));
    return static_cast<int32_t>((remainder ^ sign) - sign);
}

}  // namespace

struct VaimLanes {
    int width;
    alignas(16) unsigned char nextClass[VAIM_LANES_MAX];
    Operands operands[VAIM_LANES_MAX][4];
    __m128i acc[VAIM_LANES_MAX];
    alignas(16) unsigned char buf[VAIM_LANES_MAX][64];
    // Two byte offsets per round. Each offset is at most 8176.
    alignas(16) uint16_t touched[VAIM_LANES_MAX][2 * kRounds];
    unsigned char* laneKey[VAIM_LANES_MAX];
    unsigned char* keys;
};

namespace {

VAIM_INLINE Step beginlanestep(VaimLanes* lanes, __m128i* laneKey, uint32_t lane, uint32_t round) {
    Step step;
    step.acc = _mm_load_si128(lanes->acc + lane);
    std::memcpy(&step.selector, lanes->acc + lane, sizeof(step.selector));
    const uint64_t randOffset = (step.selector >> 1) & (511u << 4);
    const uint64_t randexOffset = (step.selector >> 28) & (511u << 4);
    const uint32_t offsets =
        static_cast<uint32_t>(randOffset) | (static_cast<uint32_t>(randexOffset) << 16);
    std::memcpy(&lanes->touched[lane][2 * round], &offsets, sizeof(offsets));
    step.prand = reinterpret_cast<__m128i*>(reinterpret_cast<unsigned char*>(laneKey) + randOffset);
    step.prandex = reinterpret_cast<__m128i*>(reinterpret_cast<unsigned char*>(laneKey) + randexOffset);
    step.rand = _mm_load_si128(step.prand);
    step.randex = _mm_load_si128(step.prandex);
    const Operands& operands = lanes->operands[lane][step.selector & 3];
    step.buf = operands.buf;
    step.pairBuf = operands.pairBuf;
    return step;
}

VAIM_INLINE void finishlanestep(VaimLanes* lanes, uint32_t lane, uint32_t round, const Step& step, bool v2_3) {
    __m128i acc = step.acc;
    if (v2_3) {
        const Operands& operands = lanes->operands[lane][step.selector & 3];
        const __m128i rcst = _mm_set_epi64x(-1, static_cast<int64_t>(round) + 1);
        __m128i written = _mm_setzero_si128();
        if (__builtin_expect(step.prand != step.prandex, 1)) {
            written = _mm_xor_si128(step.rand, step.randex);
        }
        const __m128i addp = _mm_xor_si128(operands.mixFirst, written);
        const __m128i clp = _mm_xor_si128(_mm_clmulepi64_si128(addp, addp, 0x10), rcst);
        const __m128i addq = _mm_xor_si128(operands.mixSecond, clp);
        const __m128i clq = _mm_clmulepi64_si128(addq, addq, 0x10);
        acc = _mm_xor_si128(acc, _mm_xor_si128(clp, clq));
    }
    _mm_store_si128(lanes->acc + lane, acc);
    lanes->nextClass[lane] = mineclass(static_cast<uint64_t>(_mm_cvtsi128_si64(acc)));
}

VAIM_INLINE void minecase00(Step& step) {
    const __m128i add1 = _mm_xor_si128(step.randex, step.pairBuf);
    const __m128i clprod1 = _mm_clmulepi64_si128(add1, add1, 0x10);
    __m128i acc = _mm_xor_si128(clprod1, step.acc);
    const __m128i newRand = _mm_xor_si128(lanemulhrs(acc, step.randex), step.randex);
    _mm_store_si128(step.prand, newRand);

    const __m128i add12 = _mm_xor_si128(step.rand, step.buf);
    const __m128i clprod12 = _mm_clmulepi64_si128(add12, add12, 0x10);
    acc = _mm_xor_si128(clprod12, acc);
    const __m128i newRandex = _mm_xor_si128(lanemulhrs(acc, step.rand), step.rand);
    _mm_store_si128(step.prandex, newRandex);

    step.acc = acc;
    step.rand = newRand;
    step.randex = newRandex;
}

VAIM_INLINE void minecase04(Step& step) {
    const __m128i add1 = _mm_xor_si128(step.rand, step.buf);
    const __m128i clprod1 = _mm_clmulepi64_si128(add1, add1, 0x10);
    __m128i acc = _mm_xor_si128(clprod1, step.acc);
    const __m128i clprod2 = _mm_clmulepi64_si128(step.buf, step.buf, 0x10);
    acc = _mm_xor_si128(clprod2, acc);
    const __m128i newRandex = _mm_xor_si128(lanemulhrs(acc, step.rand), step.rand);
    _mm_store_si128(step.prandex, newRandex);

    const __m128i add12 = _mm_xor_si128(step.randex, step.pairBuf);
    acc = _mm_xor_si128(add12, acc);
    const __m128i newRand = _mm_xor_si128(lanemulhrs(acc, step.randex), step.randex);
    _mm_store_si128(step.prand, newRand);

    step.acc = acc;
    step.rand = newRand;
    step.randex = newRandex;
}

VAIM_INLINE void minecase08(Step& step) {
    const __m128i add1 = _mm_xor_si128(step.randex, step.buf);
    __m128i acc = _mm_xor_si128(add1, step.acc);
    const __m128i newRand = _mm_xor_si128(lanemulhrs(acc, step.randex), step.randex);
    _mm_store_si128(step.prand, newRand);

    const __m128i add12 = _mm_xor_si128(step.rand, step.pairBuf);
    const __m128i clprod12 = _mm_clmulepi64_si128(add12, add12, 0x10);
    acc = _mm_xor_si128(clprod12, acc);
    const __m128i clprod22 = _mm_clmulepi64_si128(step.pairBuf, step.pairBuf, 0x10);
    acc = _mm_xor_si128(clprod22, acc);
    const __m128i newRandex = _mm_xor_si128(lanemulhrs(acc, step.rand), step.rand);
    _mm_store_si128(step.prandex, newRandex);

    step.acc = acc;
    step.rand = newRand;
    step.randex = newRandex;
}

VAIM_INLINE void minecase0c(Step& step) {
    const __m128i add1 = _mm_xor_si128(step.rand, step.pairBuf);
    const int32_t divisor = static_cast<uint32_t>(step.selector);
    __m128i acc = _mm_xor_si128(add1, step.acc);
    const int64_t dividend = _mm_cvtsi128_si64(acc);
    const __m128i modulo = _mm_cvtsi32_si128(static_cast<int32_t>(dividend % divisor));
    acc = _mm_xor_si128(modulo, acc);
    const __m128i newRandex = _mm_xor_si128(lanemulhrs(acc, step.rand), step.rand);
    _mm_store_si128(step.prandex, newRandex);

    const __m128i add12 = _mm_xor_si128(step.randex, step.buf);
    const __m128i clprod12 = _mm_clmulepi64_si128(add12, add12, 0x10);
    const __m128i clprod22 = _mm_clmulepi64_si128(step.buf, step.buf, 0x10);
    const __m128i oddAcc = _mm_xor_si128(clprod22, _mm_xor_si128(clprod12, acc));
    const __m128i oddRand = _mm_xor_si128(lanemulhrs(oddAcc, step.randex), step.randex);
    const __m128i evenAcc = _mm_xor_si128(step.buf, acc);
    const __m128i newRand = selectbits(step.randex, oddRand, dividend & 1);
    _mm_store_si128(step.prand, newRand);

    step.acc = selectbits(evenAcc, oddAcc, dividend & 1);
    step.rand = newRand;
    step.randex = newRandex;
}

VAIM_INLINE void minecase10(Step& step) {
    const __m128i* rc = step.prand;
    __m128i tmp;
    __m128i temp1 = step.pairBuf;
    __m128i temp2 = step.buf;

    AES2(temp1, temp2, 0);
    MIX2(temp1, temp2);

    AES2(temp1, temp2, 4);
    MIX2(temp1, temp2);

    AES2(temp1, temp2, 8);
    MIX2(temp1, temp2);

    const __m128i acc = _mm_xor_si128(temp2, _mm_xor_si128(temp1, step.acc));
    const __m128i newRandex = _mm_xor_si128(step.rand, lanemulhrs(acc, step.rand));
    _mm_store_si128(step.prandex, newRandex);
    _mm_store_si128(step.prand, step.randex);

    step.acc = acc;
    step.rand = step.randex;
    step.randex = newRandex;
}

VAIM_INLINE __m128i selectorbit(__m128i selector, int bit) {
    return _mm_cmpgt_epi64(_mm_setzero_si128(), _mm_slli_epi64(selector, 63 - bit));
}

VAIM_INLINE __m128i roundsatleast(__m128i selector, int round) {
    return _mm_cmpgt_epi64(_mm_srli_epi64(selector, 61), _mm_set1_epi64x(round - 1));
}

VAIM_INLINE __m128i choose(__m128i whenClear, __m128i whenSet, __m128i mask) {
    return _mm_xor_si128(whenClear, _mm_and_si128(_mm_xor_si128(whenClear, whenSet), mask));
}

#if !defined(__clang__) && !defined(__arm__) && !defined(__aarch64__)
VAIM_INLINE __m128i choosesign(__m128i whenClear, __m128i whenSet, __m128i sign) {
    return _mm_castpd_si128(_mm_blendv_pd(_mm_castsi128_pd(whenClear), _mm_castsi128_pd(whenSet), _mm_castsi128_pd(sign)));
}

VAIM_INLINE __m128i choosebit(__m128i whenClear, __m128i whenSet, __m128i selector, int bit) {
    return choosesign(whenClear, whenSet, _mm_slli_epi64(selector, 63 - bit));
}

VAIM_INLINE __m128i chooseifround(__m128i whenClear, __m128i whenSet, __m128i selector, int round) {
    return choosesign(whenClear, whenSet, _mm_sub_epi64(_mm_set1_epi64x(round - 1), _mm_srli_epi64(selector, 61)));
}
#else
VAIM_INLINE __m128i choosebit(__m128i whenClear, __m128i whenSet, __m128i selector, int bit) {
    return choose(whenClear, whenSet, selectorbit(selector, bit));
}

VAIM_INLINE __m128i chooseifround(__m128i whenClear, __m128i whenSet, __m128i selector, int round) {
    return choose(whenClear, whenSet, roundsatleast(selector, round));
}
#endif

VAIM_INLINE void aesclmulround(Step& step, const __m128i*& roundKey, uint64_t& aesRoundOffset, uint64_t round,
                               uint64_t active) {
    const uint64_t clmul = (step.selector >> (28 + round)) & 1;
    const __m128i onekey = _mm_load_si128(roundKey);
    roundKey += active;

    const __m128i add1 = _mm_xor_si128(onekey, round & 1 ? step.buf : step.pairBuf);
    const __m128i clprod1 = _mm_clmulepi64_si128(add1, add1, 0x10);

    __m128i temp1 = _mm_aesenc_si128(onekey, roundKey[aesRoundOffset]);
    __m128i temp2 = _mm_aesenc_si128(round & 1 ? step.pairBuf : step.buf, roundKey[aesRoundOffset + 1]);
    temp1 = _mm_aesenc_si128(temp1, roundKey[aesRoundOffset + 2]);
    temp2 = _mm_aesenc_si128(temp2, roundKey[aesRoundOffset + 3]);
    const __m128i mixed = _mm_xor_si128(_mm_unpacklo_epi32(temp1, temp2), _mm_unpackhi_epi32(temp1, temp2));

    const __m128i selector = _mm_set1_epi64x(static_cast<int64_t>(step.selector));
    __m128i chosen = choosebit(mixed, clprod1, selector, 28 + static_cast<int>(round));
    if (!(__builtin_constant_p(active) && active)) {
        chosen = chooseifround(_mm_setzero_si128(), chosen, selector, static_cast<int>(round));
    }
    step.acc = _mm_xor_si128(step.acc, chosen);
    aesRoundOffset += ((clmul ^ 1) & active) << 2;
}

#if defined(__aarch64__)
// Both class widths share one counted trip, high round down to zero. The
// pragma keeps -funroll-loops from expanding that 1..8 trip into the A53
// and A72 instruction caches.
__attribute__((noinline)) void minecase14_counted(Step& step) {
    const uint64_t rounds = step.selector >> 61;
    const __m128i* roundKey = step.prand;
    uint64_t aesRoundOffset = 0;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#else
#pragma GCC unroll 0
#endif
    for (uint64_t round = rounds;;) {
        aesclmulround(step, roundKey, aesRoundOffset, round, 1);
        if (round == 0) {
            break;
        }
        --round;
    }

    const __m128i newRandex = _mm_xor_si128(step.rand, lanemulhrs(step.acc, step.rand));
    _mm_store_si128(step.prandex, newRandex);
    _mm_store_si128(step.prand, step.randex);

    step.rand = step.randex;
    step.randex = newRandex;
}

VAIM_INLINE void minecase14few(Step& step) {
    minecase14_counted(step);
}
#else
VAIM_INLINE void minecase14(Step& step, bool manyRounds) {
    const uint64_t rounds = step.selector >> 61;
    const __m128i* roundKey = step.prand;
    uint64_t aesRoundOffset = 0;

    if (manyRounds) {
        aesclmulround(step, roundKey, aesRoundOffset, 7, rounds >= 7);
        aesclmulround(step, roundKey, aesRoundOffset, 6, rounds >= 6);
        aesclmulround(step, roundKey, aesRoundOffset, 5, rounds >= 5);
        aesclmulround(step, roundKey, aesRoundOffset, 4, 1);
        aesclmulround(step, roundKey, aesRoundOffset, 3, 1);
        aesclmulround(step, roundKey, aesRoundOffset, 2, 1);
        aesclmulround(step, roundKey, aesRoundOffset, 1, 1);
    } else {
        aesclmulround(step, roundKey, aesRoundOffset, 3, rounds >= 3);
        aesclmulround(step, roundKey, aesRoundOffset, 2, rounds >= 2);
        aesclmulround(step, roundKey, aesRoundOffset, 1, rounds >= 1);
    }
    aesclmulround(step, roundKey, aesRoundOffset, 0, 1);

    const __m128i newRandex = _mm_xor_si128(step.rand, lanemulhrs(step.acc, step.rand));
    _mm_store_si128(step.prandex, newRandex);
    _mm_store_si128(step.prand, step.randex);

    step.rand = step.randex;
    step.randex = newRandex;
}

VAIM_INLINE void minecase14few(Step& step) {
    minecase14(step, false);
}

VAIM_INLINE void minecase14many(Step& step) {
    minecase14(step, true);
}
#endif

VAIM_INLINE void moduloclmulround(Step& step, const __m128i*& roundKey, __m128i& onekey, uint64_t divisorSize,
                                  uint64_t reciprocal, uint64_t round, uint64_t active) {
    const __m128i key = _mm_load_si128(roundKey);
    roundKey += active;

    const __m128i dividendKey = _mm_xor_si128(key, round & 1 ? step.buf : step.pairBuf);
    const __m128i remainder =
        _mm_cvtsi32_si128(signedremainder(_mm_cvtsi128_si64(dividendKey), divisorSize, reciprocal));

    const __m128i add1 = _mm_xor_si128(key, round & 1 ? step.pairBuf : step.buf);
    const __m128i clmulKey = _mm_clmulepi64_si128(add1, add1, 0x10);
    const __m128i clprod2 = lanemulhrs(step.acc, clmulKey);

    const __m128i selector = _mm_set1_epi64x(static_cast<int64_t>(step.selector));
    __m128i picked = choosebit(clprod2, remainder, selector, 28 + static_cast<int>(round));
    const __m128i pickedKey = choosebit(clmulKey, dividendKey, selector, 28 + static_cast<int>(round));
    if (__builtin_constant_p(active) && active) {
        onekey = pickedKey;
    } else {
        picked = chooseifround(_mm_setzero_si128(), picked, selector, static_cast<int>(round));
        onekey = chooseifround(onekey, pickedKey, selector, static_cast<int>(round));
    }
    step.acc = _mm_xor_si128(step.acc, picked);
}

#if defined(__aarch64__)
__attribute__((noinline)) void minecase18_counted(Step& step) {
    __builtin_prefetch(step.prand, 0, 3);
    __builtin_prefetch(reinterpret_cast<const char*>(step.prand) + 64, 0, 3);
    const uint64_t rounds = step.selector >> 61;
    const int64_t divisor = static_cast<int32_t>(static_cast<uint32_t>(step.selector));
    const uint64_t divisorSign = static_cast<uint64_t>(divisor >> 63);
    const uint64_t divisorSize = (static_cast<uint64_t>(divisor) ^ divisorSign) - divisorSign;
    const uint64_t reciprocal = ~static_cast<uint64_t>(0) / divisorSize;
    const __m128i* roundKey = step.prand;
    __m128i onekey = _mm_setzero_si128();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#else
#pragma GCC unroll 0
#endif
    for (uint64_t round = rounds;;) {
        moduloclmulround(step, roundKey, onekey, divisorSize, reciprocal, round, 1);
        if (round == 0) {
            break;
        }
        --round;
    }

    const __m128i newRand = _mm_xor_si128(step.randex, step.acc);
    _mm_store_si128(step.prandex, onekey);
    _mm_store_si128(step.prand, newRand);

    step.rand = newRand;
    step.randex = onekey;
}

VAIM_INLINE void minecase18few(Step& step) {
    minecase18_counted(step);
}
#else
VAIM_INLINE void minecase18(Step& step, bool manyRounds) {
    const uint64_t rounds = step.selector >> 61;
    const int64_t divisor = static_cast<int32_t>(static_cast<uint32_t>(step.selector));
    const uint64_t divisorSign = static_cast<uint64_t>(divisor >> 63);
    const uint64_t divisorSize = (static_cast<uint64_t>(divisor) ^ divisorSign) - divisorSign;
    const uint64_t reciprocal = ~static_cast<uint64_t>(0) / divisorSize;
    const __m128i* roundKey = step.prand;
    __m128i onekey = _mm_setzero_si128();

    if (manyRounds) {
        moduloclmulround(step, roundKey, onekey, divisorSize, reciprocal, 7, rounds >= 7);
        moduloclmulround(step, roundKey, onekey, divisorSize, reciprocal, 6, rounds >= 6);
        moduloclmulround(step, roundKey, onekey, divisorSize, reciprocal, 5, rounds >= 5);
        moduloclmulround(step, roundKey, onekey, divisorSize, reciprocal, 4, 1);
        moduloclmulround(step, roundKey, onekey, divisorSize, reciprocal, 3, 1);
        moduloclmulround(step, roundKey, onekey, divisorSize, reciprocal, 2, 1);
        moduloclmulround(step, roundKey, onekey, divisorSize, reciprocal, 1, 1);
    } else {
        moduloclmulround(step, roundKey, onekey, divisorSize, reciprocal, 3, rounds >= 3);
        moduloclmulround(step, roundKey, onekey, divisorSize, reciprocal, 2, rounds >= 2);
        moduloclmulround(step, roundKey, onekey, divisorSize, reciprocal, 1, rounds >= 1);
    }
    moduloclmulround(step, roundKey, onekey, divisorSize, reciprocal, 0, 1);

    const __m128i newRand = _mm_xor_si128(step.randex, step.acc);
    _mm_store_si128(step.prandex, onekey);
    _mm_store_si128(step.prand, newRand);

    step.rand = newRand;
    step.randex = onekey;
}

VAIM_INLINE void minecase18few(Step& step) {
    minecase18(step, false);
}

VAIM_INLINE void minecase18many(Step& step) {
    minecase18(step, true);
}
#endif

VAIM_INLINE void minecase1c(Step& step) {
    const __m128i add1 = _mm_xor_si128(step.buf, step.randex);
    const __m128i clprod1 = _mm_clmulepi64_si128(add1, add1, 0x10);
    __m128i acc = _mm_xor_si128(clprod1, step.acc);
    const __m128i newRand = _mm_xor_si128(lanemulhrs(acc, step.randex), step.randex);
    _mm_store_si128(step.prand, newRand);

    acc = _mm_xor_si128(step.rand, acc);
    acc = _mm_xor_si128(step.pairBuf, acc);
    const __m128i newRandex = _mm_xor_si128(lanemulhrs(acc, step.rand), step.rand);
    _mm_store_si128(step.prandex, newRandex);

    step.acc = acc;
    step.rand = newRand;
    step.randex = newRandex;
}

template <void (*MineCase)(Step&)>
VAIM_INLINE void minelaneclass(VaimLanes* lanes, uint64_t pending, uint32_t round, bool v2_3) {
    for (uint64_t bits = pending; bits != 0; bits &= bits - 1) {
        const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(bits));
        Step step = beginlanestep(lanes, reinterpret_cast<__m128i*>(lanes->laneKey[lane]), lane, round);
        MineCase(step);
        finishlanestep(lanes, lane, round, step, v2_3);
    }
}

VAIM_INLINE uint64_t reduce_acc(__m128i acc) {
    // lazyLengthHash(1024, 64) is the constant 0x10000.
    acc = _mm_xor_si128(acc, _mm_cvtsi64_si128(0x10000));
    const __m128i poly = _mm_cvtsi64_si128((1u << 4) + (1u << 3) + (1u << 1) + 1u);
    const __m128i q2 = _mm_clmulepi64_si128(acc, poly, 0x01);
    const __m128i tab = _mm_setr_epi8(
        0, 27, 54, 45, 108, 119, 90, 65, static_cast<char>(216), static_cast<char>(195), static_cast<char>(238),
        static_cast<char>(245), static_cast<char>(180), static_cast<char>(175), static_cast<char>(130),
        static_cast<char>(153));
    const __m128i q3 = _mm_shuffle_epi8(tab, _mm_srli_si128(q2, 8));
    return static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_xor_si128(q3, _mm_xor_si128(q2, acc))));
}

void aligned_free(void* ptr) {
    if (!ptr) {
        return;
    }
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

void* allocate_lane_keys(size_t bytes) {
    void* ptr = nullptr;
#if defined(__linux__) && defined(__x86_64__)
    if (posix_memalign(&ptr, 2u * 1024u * 1024u, bytes) == 0) {
        // Transparent hugepages are optional. Keep the aligned buffer either way.
        (void)madvise(ptr, bytes, MADV_HUGEPAGE);
        return ptr;
    }
    ptr = nullptr;
#endif
    if (posix_memalign(&ptr, 64, bytes) != 0) {
        return nullptr;
    }
    return ptr;
}

#if defined(__x86_64__)
// GenuineIntel in CPUID vendor order: ebx, edx, ecx. Cached for the process.
// AMD and every other vendor skip software prefetch; it slows those cores down.
bool intel_vendor() {
    static const int cached = []() {
        unsigned int eax = 0;
        unsigned int ebx = 0;
        unsigned int ecx = 0;
        unsigned int edx = 0;
        if (__get_cpuid(0, &eax, &ebx, &ecx, &edx) == 0) {
            return 0;
        }
        if (ebx == 0x756e6547u && edx == 0x49656e69u && ecx == 0x6c65746eu) {
            return 1;
        }
        return 0;
    }();
    return cached != 0;
}

VAIM_INLINE void prefetch_line(const void* address) {
    _mm_prefetch(static_cast<const char*>(address), _MM_HINT_T0);
}

// Haraka's five AES4 steps read 40 round keys, 640 bytes, ten cache lines.
VAIM_INLINE void prefetch_round_keys(const unsigned char* laneKey, uint64_t intermediate) {
    const unsigned char* keys = laneKey + ((intermediate & 511u) * 16u);
    for (int line = 0; line < 10; line++) {
        prefetch_line(keys + static_cast<unsigned>(line) * 64u);
    }
}
#endif

VAIM_INLINE __m128i byte_index() {
    return _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

VAIM_INLINE __m128i shuffle_shift_left(__m128i value, unsigned shift) {
    const __m128i index = byte_index();
    const __m128i moved = _mm_sub_epi8(index, _mm_set1_epi8(static_cast<char>(shift)));
    const __m128i live = _mm_cmpgt_epi8(index, _mm_set1_epi8(static_cast<char>(static_cast<int>(shift) - 1)));
    const __m128i ctrl = _mm_or_si128(
        _mm_and_si128(moved, live), _mm_andnot_si128(live, _mm_set1_epi8(static_cast<char>(0x80))));
    return _mm_shuffle_epi8(value, ctrl);
}

VAIM_INLINE __m128i shuffle_shift_right(__m128i value, unsigned shift) {
    const __m128i index = byte_index();
    const __m128i moved = _mm_add_epi8(index, _mm_set1_epi8(static_cast<char>(shift)));
    const __m128i live = _mm_cmpgt_epi8(_mm_set1_epi8(16), moved);
    const __m128i ctrl = _mm_or_si128(
        _mm_and_si128(moved, live), _mm_andnot_si128(live, _mm_set1_epi8(static_cast<char>(0x80))));
    return _mm_shuffle_epi8(value, ctrl);
}

VAIM_INLINE void blend_bytes(__m128i& word, __m128i placed, __m128i mask) {
    word = _mm_or_si128(_mm_andnot_si128(mask, word), _mm_and_si128(placed, mask));
}

// counter_at is 0..44, so a 4-byte counter stays inside bytes 0..47.
VAIM_INLINE void place_counter(__m128i& w0, __m128i& w1, __m128i& w2, uint32_t at, uint32_t counter) {
    const __m128i raw = _mm_cvtsi32_si128(static_cast<int32_t>(counter));
    const unsigned lane = at >> 4;
    const unsigned shift = at & 15u;
    __m128i* words[3] = {&w0, &w1, &w2};
    const __m128i ones = _mm_cvtsi32_si128(-1);
    blend_bytes(*words[lane], shuffle_shift_left(raw, shift), shuffle_shift_left(ones, shift));
    if (shift > 12u) {
        const unsigned right = 16u - shift;
        blend_bytes(*words[lane + 1], shuffle_shift_right(raw, right), shuffle_shift_right(ones, right));
    }
}

VAIM_INLINE __m128i set_last_byte(__m128i value, unsigned char byte) {
    const __m128i mask = _mm_slli_si128(_mm_cvtsi32_si128(0xff), 15);
    const __m128i placed = _mm_slli_si128(_mm_cvtsi32_si128(byte), 15);
    return _mm_or_si128(_mm_andnot_si128(mask, value), placed);
}

template <bool Prefetch>
VAIM_INLINE void restorelanekey(unsigned char* laneKey, const unsigned char* pristine, const uint16_t* touched,
                                unsigned char* nextLaneKey, const uint16_t* nextTouched) {
    for (int i = 0; i < 2 * kRounds; i += 2) {
#if defined(__x86_64__)
        if (Prefetch && nextLaneKey != nullptr) {
            prefetch_line(nextLaneKey + nextTouched[i]);
            prefetch_line(nextLaneKey + nextTouched[i + 1]);
        }
#else
        (void)nextLaneKey;
        (void)nextTouched;
#endif
        const uint32_t first = touched[i];
        const uint32_t second = touched[i + 1];
        _mm_store_si128(
            reinterpret_cast<__m128i*>(laneKey + first),
            _mm_load_si128(reinterpret_cast<const __m128i*>(pristine + first)));
        _mm_store_si128(
            reinterpret_cast<__m128i*>(laneKey + second),
            _mm_load_si128(reinterpret_cast<const __m128i*>(pristine + second)));
    }
}

template <bool Prefetch>
void run_group(VaimLanes* lanes, const VaimLanesIn* in) {
    const int count = in->count;
    const __m128i fill1 = _mm_load_si128(reinterpret_cast<const __m128i*>(in->fill1));
    const __m128i shuf2 = _mm_load_si128(reinterpret_cast<const __m128i*>(in->shuf2));
    const __m128i* pristine = static_cast<const __m128i*>(in->pristine);
    __m128i* firstKey = reinterpret_cast<__m128i*>(lanes->laneKey[0]);
    const __m128i firstAcc = _mm_load_si128(firstKey + kAccLane);
    const unsigned char firstClass = mineclass(static_cast<uint64_t>(_mm_cvtsi128_si64(firstAcc)));

    for (int lane = 0; lane < VAIM_LANES_MAX; lane++) {
        lanes->nextClass[lane] = lane < count ? firstClass : static_cast<unsigned char>(kIdle);
    }

    const __m128i base0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in->base));
    const __m128i base1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in->base + 16));
    const __m128i base2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in->base + 32));
    for (int lane = 0; lane < count; lane++) {
        unsigned char* buf = lanes->buf[lane];
        const uint32_t counter = in->first + static_cast<uint32_t>(lane);
        __m128i w0 = base0;
        __m128i w1 = base1;
        __m128i w2 = base2;
        place_counter(w0, w1, w2, in->counter_at, counter);
        w2 = set_last_byte(w2, in->ch);
        _mm_store_si128(reinterpret_cast<__m128i*>(buf), w0);
        _mm_store_si128(reinterpret_cast<__m128i*>(buf + 16), w1);
        _mm_store_si128(reinterpret_cast<__m128i*>(buf + 32), w2);
        _mm_store_si128(reinterpret_cast<__m128i*>(buf + 48), fill1);

        const __m128i pbuf[4] = {_mm_xor_si128(w0, w2), _mm_xor_si128(w1, fill1), w2, fill1};
        for (int i = 0; i < 4; i++) {
            Operands& operands = lanes->operands[lane][i];
            operands.buf = pbuf[i];
            operands.pairBuf = pbuf[i ^ 1];
            operands.mixFirst = _mm_xor_si128(pbuf[i], pbuf[i ^ 3]);
            operands.mixSecond = _mm_xor_si128(_mm_xor_si128(pbuf[i ^ 1], pbuf[i ^ 2]), pbuf[i]);
        }
        _mm_store_si128(lanes->acc + lane, firstAcc);
    }

    for (uint32_t round = 0; round < kRounds; round++) {
        uint64_t pending[kClasses];
        classmasks(lanes->nextClass, pending);
        minelaneclass<minecase00>(lanes, pending[0], round, true);
        minelaneclass<minecase04>(lanes, pending[1], round, true);
        minelaneclass<minecase08>(lanes, pending[2], round, true);
        minelaneclass<minecase0c>(lanes, pending[3], round, true);
        minelaneclass<minecase10>(lanes, pending[4], round, true);
#if defined(__aarch64__)
        minelaneclass<minecase14few>(lanes, pending[5], round, true);
        minelaneclass<minecase18few>(lanes, pending[6], round, true);
        minelaneclass<minecase1c>(lanes, pending[7], round, true);
#else
        minelaneclass<minecase14few>(lanes, pending[5], round, true);
        minelaneclass<minecase18few>(lanes, pending[6], round, true);
        minelaneclass<minecase1c>(lanes, pending[7], round, true);
        minelaneclass<minecase14many>(lanes, pending[8], round, true);
        minelaneclass<minecase18many>(lanes, pending[9], round, true);
#endif
    }

    const unsigned char* pristineBytes = reinterpret_cast<const unsigned char*>(pristine);
    uint64_t ahead = reduce_acc(_mm_load_si128(lanes->acc));
    // hi64 writes bytes 24..31. One clear covers the group.
    std::memset(in->out, 0, static_cast<size_t>(count) * 32u);
    for (int lane = 0; lane < count; lane++) {
        const uint64_t intermediate = ahead;
        unsigned char* nextLaneKey = nullptr;
        const uint16_t* nextTouched = nullptr;
        if (lane + 1 < count) {
            ahead = reduce_acc(_mm_load_si128(lanes->acc + lane + 1));
            nextLaneKey = lanes->laneKey[lane + 1];
            nextTouched = lanes->touched[lane + 1];
#if defined(__x86_64__)
            if (Prefetch) {
                prefetch_round_keys(nextLaneKey, ahead);
            }
#endif
        }
        unsigned char* buf = lanes->buf[lane];
        unsigned char* laneKey = lanes->laneKey[lane];
        const __m128i fill2 =
            _mm_shuffle_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(&intermediate)), shuf2);
        _mm_store_si128(reinterpret_cast<__m128i*>(buf + 48), fill2);
        buf[47] = static_cast<unsigned char>(intermediate);
        haraka512_keyed_hi64(
            in->out[lane], buf, reinterpret_cast<const u128*>(laneKey) + (intermediate & 511u));
        restorelanekey<Prefetch>(laneKey, pristineBytes, lanes->touched[lane], nextLaneKey, nextTouched);
    }
}

}  // namespace

int vaim_lanes_width(void) {
    int n = 16;
#if !defined(_WIN32)
    const long l2 = sysconf(_SC_LEVEL2_CACHE_SIZE);
    if (l2 > 0) {
        const unsigned long share = static_cast<unsigned long>(l2) / 2ul;
        n = static_cast<int>(share * 4ul / 5ul / 9152ul);
    }
#endif
    n = ((n + 4) / 8) * 8;
    if (n < 8) {
        n = 8;
    }
    if (n > VAIM_LANES_MAX) {
        n = VAIM_LANES_MAX;
    }
    return n;
}

void vaim_lanes_destroy(VaimLanes* lanes) {
    if (!lanes) {
        return;
    }
    lanes->~VaimLanes();
    aligned_free(lanes);
}

int vaim_lanes_capacity(const VaimLanes* lanes) {
    return lanes ? lanes->width : 0;
}

VaimLanes* vaim_lanes_create(int width) {
    if (width < 1 || width > VAIM_LANES_MAX) {
        return nullptr;
    }
    // Keys start on the next 64-byte boundary so lane 0 matches the stride.
    const size_t header = (sizeof(VaimLanes) + 63u) & ~static_cast<size_t>(63);
    const size_t bytes = header + static_cast<size_t>(width) * static_cast<size_t>(kKeyStride);
    void* block = allocate_lane_keys(bytes);
    if (!block) {
        return nullptr;
    }
    VaimLanes* lanes = new (block) VaimLanes();
    lanes->width = width;
    lanes->keys = static_cast<unsigned char*>(block) + header;
    for (int i = 0; i < VAIM_LANES_MAX; i++) {
        lanes->nextClass[i] = static_cast<unsigned char>(kIdle);
        lanes->laneKey[i] = nullptr;
    }
    for (int i = 0; i < width; i++) {
        lanes->laneKey[i] = lanes->keys + static_cast<size_t>(i) * static_cast<size_t>(kKeyStride);
    }
    return lanes;
}

void vaim_lanes_load(VaimLanes* lanes, const void* working_key) {
    if (!lanes || !working_key) {
        return;
    }
    for (int i = 0; i < lanes->width; i++) {
        std::memcpy(lanes->laneKey[i], working_key, static_cast<size_t>(kKeyBytes));
    }
}

int vaim_lanes_run(VaimLanes* lanes, const VaimLanesIn* in) {
    if (!lanes || !in || !in->pristine || !in->base || !in->fill1 || !in->shuf2 || !in->out) {
        return 0;
    }
    if (in->count < 1 || in->count > lanes->width || in->counter_at > 44) {
        return 0;
    }
#if defined(__x86_64__)
    if (intel_vendor()) {
        run_group<true>(lanes, in);
        return 1;
    }
#endif
    run_group<false>(lanes, in);
    return 1;
}
