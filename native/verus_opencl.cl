// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 hellcatz
//
// Derived from the VerusHash 2.3 case walk in VerusCoin verus_clhash.cpp.
// The original file remains under native/crypto/ and keeps its own
// copyright notice.
//
// Shared VerusHash bodies for the three OpenCL kernels.
// opencl_single: one work-item, one nonce, full key in global scratch.
// opencl_lanes: the work-group bins each round by case so a warp runs one body.
// opencl_sparse: one work-item, pristine key stays in global memory, and a
// per-thread dirty bitset selects the written lanes in that nonce's scratch.
//
// A lane is a little-endian 16-byte value, matching the CPU __m128i layout.
// The share test keeps the top 64 bits of the keyed Haraka.

// The host passes -DKEY_LANES=(VAIM_KEY_BYTES/16). This fallback is the same
// 552 lanes, used only when that option is absent.
#ifndef KEY_LANES
#define KEY_LANES 552u
#endif
#define KEY_WORDS (KEY_LANES * 4u)

__constant uchar kReduce[16] = {
    0, 27, 54, 45, 108, 119, 90, 65, 216, 195, 238, 245, 180, 175, 130, 153
};

inline uint tab(__local uint* T, uint which, uint byte) {
    return T[(which << 8) + byte];
}

inline uint4 aesenc(uint4 s, uint4 rk, __local uint* T) {
    uint4 o;
    o.x = tab(T, 0u, s.x & 255u) ^ tab(T, 1u, (s.y >> 8) & 255u) ^
          tab(T, 2u, (s.z >> 16) & 255u) ^ tab(T, 3u, s.w >> 24) ^ rk.x;
    o.y = tab(T, 0u, s.y & 255u) ^ tab(T, 1u, (s.z >> 8) & 255u) ^
          tab(T, 2u, (s.w >> 16) & 255u) ^ tab(T, 3u, s.x >> 24) ^ rk.y;
    o.z = tab(T, 0u, s.z & 255u) ^ tab(T, 1u, (s.w >> 8) & 255u) ^
          tab(T, 2u, (s.x >> 16) & 255u) ^ tab(T, 3u, s.y >> 24) ^ rk.z;
    o.w = tab(T, 0u, s.w & 255u) ^ tab(T, 1u, (s.x >> 8) & 255u) ^
          tab(T, 2u, (s.y >> 16) & 255u) ^ tab(T, 3u, s.z >> 24) ^ rk.w;
    return o;
}

inline uint4 key_at(__global const uint* keys, uint index) {
    return vload4(index, keys);
}

inline ulong2 load_lane(__global const uint* keys, uint index) {
    return as_ulong2(vload4(index, keys));
}

inline void store_lane(__global uint* keys, uint index, ulong2 value) {
    vstore4(as_uint4(value), index, keys);
}

// 32-bit product as a 64-bit value. mul plus mul_hi is the 0.1.100 schedule:
// 80 registers and about 30.3 MH/s on the RTX 4070. A noinline mul.wide.u32
// drops Ada to 5 blocks. Inline PTX mul.wide.u32 stays at 80 registers and
// runs a slower body.
inline ulong mul32_wide(uint a, uint b) {
    return (ulong)(a * b) | ((ulong)mul_hi(a, b) << 32);
}

// 32x32 carryless product. Bits of one plane sit four apart, so an integer
// multiply cannot carry into the next plane. The four bit planes are below.
inline ulong clmul32(uint a, uint b) {
    uint a0 = a & 0x11111111u;
    uint a1 = a & 0x22222222u;
    uint a2 = a & 0x44444444u;
    uint a3 = a & 0x88888888u;
    uint b0 = b & 0x11111111u;
    uint b1 = b & 0x22222222u;
    uint b2 = b & 0x44444444u;
    uint b3 = b & 0x88888888u;
    ulong p0 = mul32_wide(a0, b0) ^ mul32_wide(a1, b3) ^ mul32_wide(a2, b2) ^ mul32_wide(a3, b1);
    ulong p1 = mul32_wide(a0, b1) ^ mul32_wide(a1, b0) ^ mul32_wide(a2, b3) ^ mul32_wide(a3, b2);
    ulong p2 = mul32_wide(a0, b2) ^ mul32_wide(a1, b1) ^ mul32_wide(a2, b0) ^ mul32_wide(a3, b3);
    ulong p3 = mul32_wide(a0, b3) ^ mul32_wide(a1, b2) ^ mul32_wide(a2, b1) ^ mul32_wide(a3, b0);
    return (p0 & 0x1111111111111111ul) | (p1 & 0x2222222222222222ul) | (p2 & 0x4444444444444444ul) |
           (p3 & 0x8888888888888888ul);
}

// 64x64 carryless product. Three 32-bit products, combined like Karatsuba.
// A per-lane set-bit walk makes a warp wait on its fullest thread.
inline ulong2 clmul64(ulong x, ulong y) {
    uint x0 = (uint)x;
    uint x1 = (uint)(x >> 32);
    uint y0 = (uint)y;
    uint y1 = (uint)(y >> 32);
    ulong lo = clmul32(x0, y0);
    ulong hi = clmul32(x1, y1);
    ulong mid = clmul32(x0 ^ x1, y0 ^ y1) ^ lo ^ hi;
    return (ulong2)(lo ^ (mid << 32), hi ^ (mid >> 32));
}

// The CLHash reduction constant 0x1b has only bits 0, 1, 3, and 4 set.
inline ulong2 clmul_0x1b(ulong value) {
    ulong lo = value;
    ulong hi = 0ul;
    lo ^= value << 1;
    hi ^= value >> 63;
    lo ^= value << 3;
    hi ^= value >> 61;
    lo ^= value << 4;
    hi ^= value >> 60;
    return (ulong2)(lo, hi);
}

// Low half times high half of the same lane. This is the CPU clmul imm 0x10.
inline ulong2 clmul_lh(ulong2 a) {
    return clmul64(a.x, a.y);
}

inline ulong2 mulhrs(ulong2 a, ulong2 b) {
    short8 sa = as_short8(a);
    short8 sb = as_short8(b);
    short8 so;
    so.s0 = (short)((((int)sa.s0 * (int)sb.s0) + 0x4000) >> 15);
    so.s1 = (short)((((int)sa.s1 * (int)sb.s1) + 0x4000) >> 15);
    so.s2 = (short)((((int)sa.s2 * (int)sb.s2) + 0x4000) >> 15);
    so.s3 = (short)((((int)sa.s3 * (int)sb.s3) + 0x4000) >> 15);
    so.s4 = (short)((((int)sa.s4 * (int)sb.s4) + 0x4000) >> 15);
    so.s5 = (short)((((int)sa.s5 * (int)sb.s5) + 0x4000) >> 15);
    so.s6 = (short)((((int)sa.s6 * (int)sb.s6) + 0x4000) >> 15);
    so.s7 = (short)((((int)sa.s7 * (int)sb.s7) + 0x4000) >> 15);
    return as_ulong2(so);
}

// Toward-zero remainder, matching the C++ signed division in the round.
inline int cpp_mod(long dividend, int divisor) {
    ulong ad = dividend < 0 ? (0ul - (ulong)dividend) : (ulong)dividend;
    uint av = divisor < 0 ? (0u - (uint)divisor) : (uint)divisor;
    ulong rem = ad % (ulong)av;
    if (dividend < 0 && rem != 0ul) {
        return -(int)rem;
    }
    return (int)rem;
}

// Low 32 bits hold the remainder. The upper 96 bits stay zero.
inline ulong2 modulo_lane(ulong2 value, ulong selector) {
    int divisor = as_int((uint)selector);
    int rem = cpp_mod(as_long(value.x), divisor);
    return (ulong2)((ulong)as_uint(rem), 0ul);
}

// High 64 bits of an unsigned 64x64 product.
inline ulong mul_hi_u64(ulong a, ulong b) {
    uint a0 = (uint)a;
    uint a1 = (uint)(a >> 32);
    uint b0 = (uint)b;
    uint b1 = (uint)(b >> 32);
    ulong p00 = mul32_wide(a0, b0);
    ulong p01 = mul32_wide(a0, b1);
    ulong p10 = mul32_wide(a1, b0);
    ulong p11 = mul32_wide(a1, b1);
    ulong mid = (p00 >> 32) + (ulong)(uint)p01 + (ulong)(uint)p10;
    return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

// Toward-zero remainder from a reciprocal built once for this divisor.
inline ulong2 remainder_lane(ulong dividend_bits, ulong divisor_size, ulong reciprocal) {
    long dividend = as_long(dividend_bits);
    ulong sign = (ulong)(dividend >> 63);
    ulong dividend_size = ((ulong)dividend ^ sign) - sign;
    ulong quotient = mul_hi_u64(dividend_size, reciprocal);
    ulong remainder = dividend_size - quotient * divisor_size;
    remainder -= divisor_size & (0ul - (ulong)(remainder >= divisor_size));
    ulong signed_bits = (remainder ^ sign) - sign;
    return (ulong2)((ulong)(uint)signed_bits, 0ul);
}

inline void lane_indexes(ulong selector, uint* pindex, uint* neighbor) {
    uint p = (uint)(selector & 3ul);
    *pindex = p;
    *neighbor = (selector & 1ul) ? (p - 1u) : (p + 1u);
}

inline void aes2_first(__global const uint* key, uint base, uint rci, uint4 first, uint4* s0, uint4* s1,
                       __local uint* T) {
    *s0 = aesenc(*s0, first, T);
    *s1 = aesenc(*s1, key_at(key, base + rci + 1u), T);
    *s0 = aesenc(*s0, key_at(key, base + rci + 2u), T);
    *s1 = aesenc(*s1, key_at(key, base + rci + 3u), T);
}

inline void aes2(__global const uint* key, uint base, uint rci, uint4* s0, uint4* s1,
                 __local uint* T) {
    *s0 = aesenc(*s0, key_at(key, base + rci), T);
    *s1 = aesenc(*s1, key_at(key, base + rci + 1u), T);
    *s0 = aesenc(*s0, key_at(key, base + rci + 2u), T);
    *s1 = aesenc(*s1, key_at(key, base + rci + 3u), T);
}

inline void mix2(uint4* s0, uint4* s1) {
    uint4 tmp = (uint4)(s0->x, s1->x, s0->y, s1->y);
    *s1 = (uint4)(s0->z, s1->z, s0->w, s1->w);
    *s0 = tmp;
}

// Rusticl duplicates the high 32 bits of a dynamically indexed private ulong.
// Constant indexes and plain values are fine, so the four lanes stay in
// registers and a branch picks one.
inline ulong2 pick_lane(ulong2 l0, ulong2 l1, ulong2 l2, ulong2 l3, uint index) {
    if (index == 1u) {
        return l1;
    }
    if (index == 2u) {
        return l2;
    }
    if (index == 3u) {
        return l3;
    }
    return l0;
}

// Same index rule as pick_lane. Cases 4, 8, and c use the product of one header lane.
inline ulong2 header_product(ulong2 p0, ulong2 p1, ulong2 p2, ulong2 p3, uint index) {
    if (index == 1u) {
        return p1;
    }
    if (index == 2u) {
        return p2;
    }
    if (index == 3u) {
        return p3;
    }
    return p0;
}

// x,y is the accumulator. z,w is the xor of the two lanes just stored.
// Equal lane indexes make that xor zero: both loads would see the second store.
inline ulong4 case_out(ulong2 acc, ulong2 keyxor) {
    return (ulong4)(acc.x, acc.y, keyxor.x, keyxor.y);
}

inline ulong2 stored_key_xor(uint prand, uint prandex, ulong2 at_prand, ulong2 at_prandex) {
    if (prand == prandex) {
        return (ulong2)(0ul, 0ul);
    }
    return at_prand ^ at_prandex;
}

inline ulong2 out_acc(ulong4 done) {
    return (ulong2)(done.x, done.y);
}

inline ulong2 out_key(ulong4 done) {
    return (ulong2)(done.z, done.w);
}

// Separate call so the barrier loop does not hold both products live.
__attribute__((noinline)) ulong2 mix_v23(ulong2 l0, ulong2 l1, ulong2 l2, ulong2 l3, ulong selector, ulong2 acc,
                                         int round_i, ulong2 keyxor) {
    uint pi = (uint)(selector & 3ul);
    ulong2 p = pick_lane(l0, l1, l2, l3, pi);
    ulong2 q = pick_lane(l0, l1, l2, l3, pi ^ 1u);
    ulong2 px = pick_lane(l0, l1, l2, l3, pi ^ 2u);
    ulong2 qx = pick_lane(l0, l1, l2, l3, pi ^ 3u);
    ulong2 rcst = (ulong2)((ulong)(round_i + 1), ~0ul);
    ulong2 clp = clmul_lh((p ^ qx) ^ keyxor);
    ulong2 p2 = (p ^ clp) ^ rcst;
    ulong2 clq = clmul_lh((q ^ px) ^ p2);
    acc ^= (clp ^ clq) ^ rcst;
    return acc;
}

// lazyLengthHash(1024, 64) is the constant 2^16, then the CLHash reduction.
inline ulong reduce64(ulong2 acc) {
    ulong x = acc.x ^ 0x10000ul;
    ulong2 q2 = clmul_0x1b(acc.y);
    ulong q3 = (ulong)kReduce[(uint)(q2.y & 15ul)];
    return q3 ^ q2.x ^ x;
}

inline void put_byte(__private uint* w, uint idx, uint byte) {
    uint word = idx >> 2;
    uint shift = (idx & 3u) * 8u;
    w[word] = (w[word] & ~(255u << shift)) | ((byte & 255u) << shift);
}

inline void write_intermediate(__private uint* w, ulong intermediate) {
    uint ib[8];
    for (int b = 0; b < 8; b++) {
        ib[b] = (uint)((intermediate >> (8 * b)) & 255ul);
    }
    const uint shuf[8] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 0u};
    for (uint i = 0u; i < 16u; i++) {
        put_byte(w, 48u + i, ib[shuf[i & 7u]]);
    }
    put_byte(w, 47u, ib[0]);
}

inline void aes4(__private uint4* s0, __private uint4* s1, __private uint4* s2, __private uint4* s3,
                 __global const uint* key, uint base, uint rci, __local uint* T) {
    *s0 = aesenc(*s0, key_at(key, base + rci), T);
    *s1 = aesenc(*s1, key_at(key, base + rci + 1u), T);
    *s2 = aesenc(*s2, key_at(key, base + rci + 2u), T);
    *s3 = aesenc(*s3, key_at(key, base + rci + 3u), T);
    *s0 = aesenc(*s0, key_at(key, base + rci + 4u), T);
    *s1 = aesenc(*s1, key_at(key, base + rci + 5u), T);
    *s2 = aesenc(*s2, key_at(key, base + rci + 6u), T);
    *s3 = aesenc(*s3, key_at(key, base + rci + 7u), T);
}

inline void mix4(__private uint4* s0, __private uint4* s1, __private uint4* s2, __private uint4* s3) {
    uint4 tmp = (uint4)(s0->x, s1->x, s0->y, s1->y);
    uint4 n0 = (uint4)(s0->z, s1->z, s0->w, s1->w);
    uint4 n1 = (uint4)(s2->x, s3->x, s2->y, s3->y);
    uint4 n2 = (uint4)(s2->z, s3->z, s2->w, s3->w);
    uint4 n3 = (uint4)(n0.x, n2.x, n0.y, n2.y);
    uint4 n0b = (uint4)(n0.z, n2.z, n0.w, n2.w);
    uint4 n2b = (uint4)(n1.z, tmp.z, n1.w, tmp.w);
    uint4 n1b = (uint4)(n1.x, tmp.x, n1.y, tmp.y);
    *s0 = n0b;
    *s1 = n1b;
    *s2 = n2b;
    *s3 = n3;
}

inline void fill_words(__global const uint* block, uint counter_at, uint nonce, __private uint* w) {
    for (int i = 0; i < 16; i++) {
        w[i] = block[i];
    }
    uint saved47 = (w[11] >> 24) & 255u;
    for (uint b = 0u; b < 4u; b++) {
        uint byte = (nonce >> (b * 8u)) & 255u;
        put_byte(w, counter_at + b, byte);
    }
    w[11] = (w[11] & 0x00ffffffu) | (saved47 << 24);
}

// The four lane values from a filled block. Kept as statements, not a
// private ulong2 pointer: Rusticl corrupts a dynamically indexed one.
#define LANES_FROM_W(w, l0, l1, l2, l3)                                                                                \
    do {                                                                                                               \
        ulong2 b0_ = as_ulong2((uint4)((w)[0], (w)[1], (w)[2], (w)[3]));                                               \
        ulong2 b1_ = as_ulong2((uint4)((w)[4], (w)[5], (w)[6], (w)[7]));                                               \
        ulong2 b2_ = as_ulong2((uint4)((w)[8], (w)[9], (w)[10], (w)[11]));                                             \
        ulong2 b3_ = as_ulong2((uint4)((w)[12], (w)[13], (w)[14], (w)[15]));                                           \
        (l0) = b0_ ^ b2_;                                                                                              \
        (l1) = b1_ ^ b3_;                                                                                              \
        (l2) = b2_;                                                                                                    \
        (l3) = b3_;                                                                                                    \
    } while (0)

// opencl_cases.cl is concatenated next. It defines the case bodies, then
// opencl_single.cl, opencl_lanes.cl, and opencl_sparse.cl.
