// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
// Full VerusHash for one nonce. The work-group copies the pristine key and
// the AES tables into local memory once. Each work-item then copies that key
// into its own scratch, because the rounds write it, writes its counter, runs
// the 32 carryless-multiply rounds, then the keyed Haraka. Every round mixes
// all four lanes into the accumulator.
//
// The round selector picks one of eight bodies. A warp that mixes those
// bodies runs them one after another. In a group of 32-wide chunks, chunk N
// runs only case N, so the eight bodies stay on eight different warps. That
// warp also runs the version-2.3 mix and publishes the accumulator once.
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

// 64x64 carryless product. Sixteen steps of 4 bits, every lane on the same
// shifts. A per-lane set-bit walk makes a warp wait on its fullest thread
// and was slower on the RTX 4070. A uint mask zero-extends, so the select
// is a 64-bit negation.
inline ulong2 clmul64(ulong x, ulong y) {
    ulong lo = 0ul;
    ulong hi = 0ul;
    ulong ylo = y;
    ulong yhi = 0ul;
    // Leave this rolled. On sm_61, unrolling it speeds a lone call and slows the full hash.
#pragma unroll 1
    for (uint step = 0u; step < 16u; step++) {
        uint nib = (uint)(x & 15ul);
        ulong m0 = 0ul - (ulong)(nib & 1u);
        ulong m1 = 0ul - (ulong)((nib >> 1) & 1u);
        ulong m2 = 0ul - (ulong)((nib >> 2) & 1u);
        ulong m3 = 0ul - (ulong)((nib >> 3) & 1u);
        lo ^= ylo & m0;
        hi ^= yhi & m0;
        ulong s1lo = ylo << 1;
        ulong s1hi = (yhi << 1) | (ylo >> 63);
        lo ^= s1lo & m1;
        hi ^= s1hi & m1;
        ulong s2lo = ylo << 2;
        ulong s2hi = (yhi << 2) | (ylo >> 62);
        lo ^= s2lo & m2;
        hi ^= s2hi & m2;
        ulong s3lo = ylo << 3;
        ulong s3hi = (yhi << 3) | (ylo >> 61);
        lo ^= s3lo & m3;
        hi ^= s3hi & m3;
        yhi = (yhi << 4) | (ylo >> 60);
        ylo <<= 4;
        x >>= 4;
    }
    return (ulong2)(lo, hi);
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

// Each body is its own call. A warp that owns one selector runs one of them.
__attribute__((noinline)) ulong4 case0(__global uint* key, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc) {
    uint prand = (uint)((selector >> 5) & 511ul);
    uint prandex = (uint)((selector >> 32) & 511ul);
    ulong2 temp1 = load_lane(key, prandex);
    ulong2 temp2 = lane_n;
    acc ^= clmul_lh(temp1 ^ temp2);
    ulong2 w1 = mulhrs(acc, temp1) ^ temp1;
    ulong2 temp12 = load_lane(key, prand);
    store_lane(key, prand, w1);
    acc ^= clmul_lh(temp12 ^ lane_p);
    ulong2 w2 = mulhrs(acc, temp12) ^ temp12;
    store_lane(key, prandex, w2);
    return case_out(acc, stored_key_xor(prand, prandex, w1, w2));
}

__attribute__((noinline)) ulong4 case4(__global uint* key, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc) {
    uint prand = (uint)((selector >> 5) & 511ul);
    uint prandex = (uint)((selector >> 32) & 511ul);
    ulong2 temp1 = load_lane(key, prand);
    ulong2 temp2 = lane_p;
    acc ^= clmul_lh(temp1 ^ temp2);
    acc ^= clmul_lh(temp2);
    ulong2 w1 = mulhrs(acc, temp1) ^ temp1;
    ulong2 temp12 = load_lane(key, prandex);
    store_lane(key, prandex, w1);
    acc ^= temp12 ^ lane_n;
    ulong2 w2 = mulhrs(acc, temp12) ^ temp12;
    store_lane(key, prand, w2);
    return case_out(acc, stored_key_xor(prand, prandex, w2, w1));
}

__attribute__((noinline)) ulong4 case8(__global uint* key, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc) {
    uint prand = (uint)((selector >> 5) & 511ul);
    uint prandex = (uint)((selector >> 32) & 511ul);
    ulong2 temp1 = load_lane(key, prandex);
    ulong2 temp2 = lane_p;
    acc ^= temp1 ^ temp2;
    ulong2 w1 = mulhrs(acc, temp1) ^ temp1;
    ulong2 temp12 = load_lane(key, prand);
    store_lane(key, prand, w1);
    ulong2 temp22 = lane_n;
    acc ^= clmul_lh(temp12 ^ temp22);
    acc ^= clmul_lh(temp22);
    ulong2 w2 = mulhrs(acc, temp12) ^ temp12;
    store_lane(key, prandex, w2);
    return case_out(acc, stored_key_xor(prand, prandex, w1, w2));
}

__attribute__((noinline)) ulong4 case_c(__global uint* key, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc) {
    uint prand = (uint)((selector >> 5) & 511ul);
    uint prandex = (uint)((selector >> 32) & 511ul);
    ulong2 temp1 = load_lane(key, prand);
    acc ^= temp1 ^ lane_n;
    ulong dividend = acc.x;
    acc ^= modulo_lane(acc, selector);
    ulong2 w1 = mulhrs(acc, temp1) ^ temp1;
    ulong2 held = load_lane(key, prandex);
    store_lane(key, prandex, w1);
    ulong2 at_prand;
    if (dividend & 1ul) {
        acc ^= clmul_lh(held ^ lane_p);
        acc ^= clmul_lh(lane_p);
        at_prand = mulhrs(acc, held) ^ held;
        store_lane(key, prand, at_prand);
    } else {
        at_prand = held;
        store_lane(key, prand, held);
        acc ^= lane_p;
    }
    return case_out(acc, stored_key_xor(prand, prandex, at_prand, w1));
}

__attribute__((noinline)) ulong4 case_10(__global uint* key, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc,
                      __local uint* T) {
    uint prand = (uint)((selector >> 5) & 511ul);
    uint prandex = (uint)((selector >> 32) & 511ul);
    ulong2 a1 = load_lane(key, prand);
    uint4 s0 = as_uint4(lane_n);
    uint4 s1 = as_uint4(lane_p);
    aes2_first(key, prand, 0u, as_uint4(a1), &s0, &s1, T);
    mix2(&s0, &s1);
    aes2(key, prand, 4u, &s0, &s1, T);
    mix2(&s0, &s1);
    aes2(key, prand, 8u, &s0, &s1, T);
    mix2(&s0, &s1);
    acc ^= as_ulong2(s0);
    acc ^= as_ulong2(s1);
    ulong2 at_prandex = a1 ^ mulhrs(acc, a1);
    ulong2 at_prand = load_lane(key, prandex);
    store_lane(key, prandex, at_prandex);
    store_lane(key, prand, at_prand);
    return case_out(acc, stored_key_xor(prand, prandex, at_prand, at_prandex));
}

__attribute__((noinline)) ulong4 case_14(__global uint* key, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc,
                      __local uint* T) {
    uint prand = (uint)((selector >> 5) & 511ul);
    uint prandex = (uint)((selector >> 32) & 511ul);
    uint rc = prand;
    uint aes_off = 0u;
    ulong rounds = selector >> 61;
    // The first pass consumes prand. That lane stays for the store.
    ulong2 a1 = load_lane(key, rc);
    rc += 1u;
    int odd = (rounds & 1ul) ? 1 : 0;
    if (selector & (0x10000000ul << rounds)) {
        ulong2 temp2 = odd ? lane_p : lane_n;
        acc ^= clmul_lh(a1 ^ temp2);
    } else {
        ulong2 temp2 = odd ? lane_n : lane_p;
        uint4 s0 = as_uint4(a1);
        uint4 s1 = as_uint4(temp2);
        aes2(key, rc, aes_off, &s0, &s1, T);
        aes_off += 4u;
        mix2(&s0, &s1);
        acc ^= as_ulong2(s0);
        acc ^= as_ulong2(s1);
    }
    while (rounds--) {
        odd = (rounds & 1ul) ? 1 : 0;
        if (selector & (0x10000000ul << rounds)) {
            ulong2 onekey = load_lane(key, rc);
            rc += 1u;
            ulong2 temp2 = odd ? lane_p : lane_n;
            acc ^= clmul_lh(onekey ^ temp2);
        } else {
            ulong2 onekey = load_lane(key, rc);
            rc += 1u;
            ulong2 temp2 = odd ? lane_n : lane_p;
            uint4 s0 = as_uint4(onekey);
            uint4 s1 = as_uint4(temp2);
            aes2(key, rc, aes_off, &s0, &s1, T);
            aes_off += 4u;
            mix2(&s0, &s1);
            acc ^= as_ulong2(s0);
            acc ^= as_ulong2(s1);
        }
    }
    ulong2 at_prandex = a1 ^ mulhrs(acc, a1);
    ulong2 at_prand = load_lane(key, prandex);
    store_lane(key, prandex, at_prandex);
    store_lane(key, prand, at_prand);
    return case_out(acc, stored_key_xor(prand, prandex, at_prand, at_prandex));
}

__attribute__((noinline)) ulong4 case_18(__global uint* key, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc) {
    uint prand = (uint)((selector >> 5) & 511ul);
    uint prandex = (uint)((selector >> 32) & 511ul);
    uint rc = prand;
    ulong2 onekey = (ulong2)(0ul, 0ul);
    ulong rounds = selector >> 61;
    do {
        int odd = (rounds & 1ul) ? 1 : 0;
        if (selector & (0x10000000ul << rounds)) {
            onekey = load_lane(key, rc);
            rc += 1u;
            onekey ^= odd ? lane_p : lane_n;
            acc ^= modulo_lane(onekey, selector);
        } else {
            onekey = load_lane(key, rc);
            rc += 1u;
            ulong2 temp2 = odd ? lane_n : lane_p;
            onekey = clmul_lh(onekey ^ temp2);
            acc ^= mulhrs(acc, onekey);
        }
    } while (rounds--);
    ulong2 at_prandex = onekey;
    ulong2 at_prand = load_lane(key, prandex) ^ acc;
    store_lane(key, prandex, at_prandex);
    store_lane(key, prand, at_prand);
    return case_out(acc, stored_key_xor(prand, prandex, at_prand, at_prandex));
}

__attribute__((noinline)) ulong4 case_1c(__global uint* key, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc) {
    uint prand = (uint)((selector >> 5) & 511ul);
    uint prandex = (uint)((selector >> 32) & 511ul);
    ulong2 temp2 = load_lane(key, prandex);
    acc ^= clmul_lh(lane_p ^ temp2);
    ulong2 w1 = mulhrs(acc, temp2) ^ temp2;
    ulong2 tempa3 = load_lane(key, prand);
    store_lane(key, prand, w1);
    acc ^= tempa3;
    acc ^= lane_n;
    ulong2 w2 = mulhrs(acc, tempa3) ^ tempa3;
    store_lane(key, prandex, w2);
    return case_out(acc, stored_key_xor(prand, prandex, w1, w2));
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

// Key mask 8191 shifted down by 4 is 511, and the accumulator starts two
// lanes past that. Those two lanes are never used as a round key first.
// Scalar fallback only. Kept out of line so its eight calls are not pasted
// into the cooperative kernel.
__attribute__((noinline)) ulong2 clhash_rounds(__global uint* key, ulong2 l0, ulong2 l1, ulong2 l2, ulong2 l3,
                                               __local uint* T) {
    ulong2 acc = load_lane(key, 513u);
    for (int i = 0; i < 32; i++) {
        ulong selector = acc.x;
        uint pindex, neighbor;
        lane_indexes(selector, &pindex, &neighbor);
        ulong2 lane_p = pick_lane(l0, l1, l2, l3, pindex);
        ulong2 lane_n = pick_lane(l0, l1, l2, l3, neighbor);
        uint which = (uint)(selector & 0x1cul);
        ulong4 done;
        if (which == 0u) {
            done = case0(key, lane_p, lane_n, selector, acc);
        } else if (which == 4u) {
            done = case4(key, lane_p, lane_n, selector, acc);
        } else if (which == 8u) {
            done = case8(key, lane_p, lane_n, selector, acc);
        } else if (which == 0xcu) {
            done = case_c(key, lane_p, lane_n, selector, acc);
        } else if (which == 0x10u) {
            done = case_10(key, lane_p, lane_n, selector, acc, T);
        } else if (which == 0x14u) {
            done = case_14(key, lane_p, lane_n, selector, acc, T);
        } else if (which == 0x18u) {
            done = case_18(key, lane_p, lane_n, selector, acc);
        } else {
            done = case_1c(key, lane_p, lane_n, selector, acc);
        }
        acc = mix_v23(l0, l1, l2, l3, selector, out_acc(done), i, out_key(done));
    }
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

// Top 64 bits after the last AES and the partial mix, xored with bytes 48..55.
inline ulong haraka_limb(__global const uint* key, uint base, __private uint* w, __local uint* T) {
    uint4 s0 = (uint4)(w[0], w[1], w[2], w[3]);
    uint4 s1 = (uint4)(w[4], w[5], w[6], w[7]);
    uint4 s2 = (uint4)(w[8], w[9], w[10], w[11]);
    uint4 s3 = (uint4)(w[12], w[13], w[14], w[15]);
    uint feed_x = w[12];
    uint feed_y = w[13];
    aes4(&s0, &s1, &s2, &s3, key, base, 0u, T);
    mix4(&s0, &s1, &s2, &s3);
    aes4(&s0, &s1, &s2, &s3, key, base, 8u, T);
    mix4(&s0, &s1, &s2, &s3);
    aes4(&s0, &s1, &s2, &s3, key, base, 16u, T);
    mix4(&s0, &s1, &s2, &s3);
    aes4(&s0, &s1, &s2, &s3, key, base, 24u, T);
    mix4(&s0, &s1, &s2, &s3);
    aes4(&s0, &s1, &s2, &s3, key, base, 32u, T);
    uint4 hi01 = (uint4)(s0.z, s1.z, s0.w, s1.w);
    uint4 hi23 = (uint4)(s2.z, s3.z, s2.w, s3.w);
    uint4 acc = (uint4)(hi01.x, hi23.x, hi01.y, hi23.y);
    acc.x ^= feed_x;
    acc.y ^= feed_y;
    return (ulong)acc.x | ((ulong)acc.y << 32);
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

// which is (selector & 0x1c) >> 2. Callers that pass one which for the whole
// warp keep this chain on a single path. The case bodies are their own
// calls; folding them here spilled hundreds of kilobytes per thread.
__attribute__((noinline)) ulong4 apply_case(__global uint* key, ulong2 lane_p, ulong2 lane_n, ulong selector,
                                            ulong2 acc, uint which, __local uint* T) {
    if (which == 0u) {
        return case0(key, lane_p, lane_n, selector, acc);
    }
    if (which == 1u) {
        return case4(key, lane_p, lane_n, selector, acc);
    }
    if (which == 2u) {
        return case8(key, lane_p, lane_n, selector, acc);
    }
    if (which == 3u) {
        return case_c(key, lane_p, lane_n, selector, acc);
    }
    if (which == 4u) {
        return case_10(key, lane_p, lane_n, selector, acc, T);
    }
    if (which == 5u) {
        return case_14(key, lane_p, lane_n, selector, acc, T);
    }
    if (which == 6u) {
        return case_18(key, lane_p, lane_n, selector, acc);
    }
    return case_1c(key, lane_p, lane_n, selector, acc);
}

__attribute__((noinline)) ulong hash_nonce(__global const uint* block, __local uint* pristine, __global uint* mine,
                                           __local uint* T, uint counter_at, uint nonce, uint mode) {
    for (uint i = 0u; i < KEY_LANES; i++) {
        vstore4(vload4(i, pristine), i, mine);
    }
    uint w[16];
    fill_words(block, counter_at, nonce, w);
    ulong2 l0, l1, l2, l3;
    LANES_FROM_W(w, l0, l1, l2, l3);

    ulong2 acc = clhash_rounds(mine, l0, l1, l2, l3, T);
    ulong intermediate = reduce64(acc);
    if (mode == 2u) {
        return intermediate;
    }
    write_intermediate(w, intermediate);
    return haraka_limb(mine, (uint)(intermediate & 511ul), w, T);
}

inline void record_hit(ulong limb, ulong target, uint nonce, uint hit_cap, volatile __global uint* hits) {
    if (target > limb) {
        uint slot = atomic_inc(hits);
        if (slot < hit_cap) {
            hits[2u + slot] = nonce;
        } else {
            hits[1] = 1u;
        }
    }
}

// One case and its mix for one nonce. The caller runs a single which across the warp.
__attribute__((noinline)) void run_owner(__global const uint* block, __global uint* scratch, __local uint* T,
                                         __local ulong* acc_lo, __local ulong* acc_hi, uint counter_at,
                                         ulong start_nonce, uint which, uint owner, int round_i) {
    size_t owner_gid = get_group_id(0) * get_local_size(0) + (size_t)owner;
    uint nonce = (uint)(start_nonce + (ulong)owner_gid);
    __global uint* mine = scratch + owner_gid * (size_t)KEY_WORDS;
    ulong selector = acc_lo[owner];
    ulong2 acc = (ulong2)(selector, acc_hi[owner]);
    uint w[16];
    fill_words(block, counter_at, nonce, w);
    ulong2 l0, l1, l2, l3;
    LANES_FROM_W(w, l0, l1, l2, l3);
    uint pindex, neighbor;
    lane_indexes(selector, &pindex, &neighbor);
    ulong2 lane_p = pick_lane(l0, l1, l2, l3, pindex);
    ulong2 lane_n = pick_lane(l0, l1, l2, l3, neighbor);
    ulong4 done = apply_case(mine, lane_p, lane_n, selector, acc, which, T);
    acc = mix_v23(l0, l1, l2, l3, selector, out_acc(done), round_i, out_key(done));
    acc_lo[owner] = acc.x;
    acc_hi[owner] = acc.y;
}

// mode 0 records nonces whose top limb loses to the target.
// mode 1 writes that limb. mode 2 writes the carryless-multiply intermediate.
// Lists are sized for 256 threads, eight cases. The host asks for that group.
__kernel void vaim_verus_hash(__global const uint* block, __global const uint* pristine, __global uint* scratch,
                              __global const uint* T, uint counter_at, uint target_lo, uint target_hi,
                              ulong start_nonce, uint count, uint mode, uint hit_cap, volatile __global uint* hits,
                              __global ulong* limbs) {
    __local uint local_t[1024];
    __local uint local_k[KEY_WORDS];
    __local ulong acc_lo[256];
    __local ulong acc_hi[256];
    volatile __local uint counts[8];
    __local uint lists[8][256];
    // Every work-item in the group copies, including items past the last nonce.
    uint lid = (uint)get_local_id(0);
    uint stride = (uint)get_local_size(0);
    for (uint i = lid; i < 1024u; i += stride) {
        local_t[i] = T[i];
    }
    for (uint i = lid; i < KEY_WORDS; i += stride) {
        local_k[i] = pristine[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (counter_at > 44u) {
        return;
    }
    size_t gid = get_global_id(0);
    int active = gid < (size_t)count;
    uint workers = (uint)get_local_size(0);
    // A partial warp races on the shared case lists. Only a whole number of
    // 32-wide warps, at most 256, takes the cooperative path.
    int cooperative = (workers >> 5) != 0u && workers <= 256u && (workers % 32u) == 0u;
    if (!cooperative) {
        if (active) {
            uint nonce = (uint)(start_nonce + (ulong)gid);
            __global uint* mine = scratch + gid * (size_t)KEY_WORDS;
            ulong value = hash_nonce(block, local_k, mine, local_t, counter_at, nonce, mode);
            if (mode == 1u || mode == 2u) {
                limbs[gid] = value;
            } else {
                ulong target = (ulong)target_lo | ((ulong)target_hi << 32);
                record_hit(value, target, nonce, hit_cap, hits);
            }
        }
        return;
    }
    uint nonce = 0u;
    __global uint* mine = scratch;
    if (active) {
        nonce = (uint)(start_nonce + (ulong)gid);
        mine = scratch + gid * (size_t)KEY_WORDS;
        for (uint i = 0u; i < KEY_LANES; i++) {
            vstore4(vload4(i, local_k), i, mine);
        }
        ulong2 acc = load_lane(mine, 513u);
        acc_lo[lid] = acc.x;
        acc_hi[lid] = acc.y;
    }
    barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);
    uint nwarps = workers >> 5;
    uint warp = lid >> 5;
    uint lane = lid & 31u;
    // The barrier keeps this loop from unrolling. Unrolling it copies every
    // case body and spills.
#pragma unroll 1
    for (int round_i = 0; round_i < 32; round_i++) {
        if (lid < 8u) {
            counts[lid] = 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        ulong my_selector = 0ul;
        if (active) {
            my_selector = acc_lo[lid];
            uint which = (uint)((my_selector & 0x1cul) >> 2);
            uint slot = atomic_inc(&counts[which]);
            lists[which][slot] = lid;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // which is the same on every lane of this warp, so the case body is too.
        for (uint which = warp; which < 8u; which += nwarps) {
            uint n = counts[which];
            for (uint i = lane; i < n; i += 32u) {
                uint owner = lists[which][i];
                run_owner(block, scratch, local_t, acc_lo, acc_hi, counter_at, start_nonce, which, owner,
                          round_i);
            }
        }
        barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);
    }
    if (!active) {
        return;
    }
    ulong2 acc = (ulong2)(acc_lo[lid], acc_hi[lid]);
    ulong intermediate = reduce64(acc);
    if (mode == 2u) {
        limbs[gid] = intermediate;
        return;
    }
    uint w[16];
    fill_words(block, counter_at, nonce, w);
    write_intermediate(w, intermediate);
    ulong value = haraka_limb(mine, (uint)(intermediate & 511ul), w, local_t);
    if (mode == 1u) {
        limbs[gid] = value;
        return;
    }
    ulong target = (ulong)target_lo | ((ulong)target_hi << 32);
    record_hit(value, target, nonce, hit_cap, hits);
}
