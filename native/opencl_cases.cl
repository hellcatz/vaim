// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 hellcatz
//
// Derived from the VerusHash 2.3 case walk in VerusCoin verus_clhash.cpp.
// The original file remains under native/crypto/ and keeps its own
// copyright notice.
//
// One copy of the eight case bodies and haraka_limb. The single and lanes
// kernels load a full key. Sparse loads through its dirty mask. Cases 4, 8,
// and c take the header-lane product the caller already computed.

#define VAIM_EMIT_CASES() \
VAIM_CASE_ATTR ulong4 VAIM_FN(case0)(VAIM_CASE_PARAMS, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc) { \
    uint prand = (uint)((selector >> 5) & 511ul); \
    uint prandex = (uint)((selector >> 32) & 511ul); \
    ulong2 temp1 = VAIM_LOAD(prandex); \
    ulong2 temp2 = lane_n; \
    acc ^= clmul_lh(temp1 ^ temp2); \
    ulong2 w1 = mulhrs(acc, temp1) ^ temp1; \
    ulong2 temp12 = VAIM_LOAD(prand); \
    VAIM_STORE(prand, w1); \
    acc ^= clmul_lh(temp12 ^ lane_p); \
    ulong2 w2 = mulhrs(acc, temp12) ^ temp12; \
    VAIM_STORE(prandex, w2); \
    return case_out(acc, stored_key_xor(prand, prandex, w1, w2)); \
} \
\
VAIM_CASE_ATTR ulong4 VAIM_FN(case4)(VAIM_CASE_PARAMS, ulong2 prod, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc) { \
    uint prand = (uint)((selector >> 5) & 511ul); \
    uint prandex = (uint)((selector >> 32) & 511ul); \
    ulong2 temp1 = VAIM_LOAD(prand); \
    ulong2 temp2 = lane_p; \
    acc ^= clmul_lh(temp1 ^ temp2); \
    acc ^= prod; \
    ulong2 w1 = mulhrs(acc, temp1) ^ temp1; \
    ulong2 temp12 = VAIM_LOAD(prandex); \
    VAIM_STORE(prandex, w1); \
    acc ^= temp12 ^ lane_n; \
    ulong2 w2 = mulhrs(acc, temp12) ^ temp12; \
    VAIM_STORE(prand, w2); \
    return case_out(acc, stored_key_xor(prand, prandex, w2, w1)); \
} \
\
VAIM_CASE_ATTR ulong4 VAIM_FN(case8)(VAIM_CASE_PARAMS, ulong2 prod, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc) { \
    uint prand = (uint)((selector >> 5) & 511ul); \
    uint prandex = (uint)((selector >> 32) & 511ul); \
    ulong2 temp1 = VAIM_LOAD(prandex); \
    ulong2 temp2 = lane_p; \
    acc ^= temp1 ^ temp2; \
    ulong2 w1 = mulhrs(acc, temp1) ^ temp1; \
    ulong2 temp12 = VAIM_LOAD(prand); \
    VAIM_STORE(prand, w1); \
    ulong2 temp22 = lane_n; \
    acc ^= clmul_lh(temp12 ^ temp22); \
    acc ^= prod; \
    ulong2 w2 = mulhrs(acc, temp12) ^ temp12; \
    VAIM_STORE(prandex, w2); \
    return case_out(acc, stored_key_xor(prand, prandex, w1, w2)); \
} \
\
VAIM_CASE_ATTR ulong4 VAIM_FN(case_c)(VAIM_CASE_PARAMS, ulong2 prod, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc) { \
    uint prand = (uint)((selector >> 5) & 511ul); \
    uint prandex = (uint)((selector >> 32) & 511ul); \
    ulong2 temp1 = VAIM_LOAD(prand); \
    acc ^= temp1 ^ lane_n; \
    ulong dividend = acc.x; \
    acc ^= modulo_lane(acc, selector); \
    ulong2 w1 = mulhrs(acc, temp1) ^ temp1; \
    ulong2 held = VAIM_LOAD(prandex); \
    VAIM_STORE(prandex, w1); \
    ulong2 at_prand; \
    if (dividend & 1ul) { \
        acc ^= clmul_lh(held ^ lane_p); \
        acc ^= prod; \
        at_prand = mulhrs(acc, held) ^ held; \
        VAIM_STORE(prand, at_prand); \
    } else { \
        at_prand = held; \
        VAIM_STORE(prand, held); \
        acc ^= lane_p; \
    } \
    return case_out(acc, stored_key_xor(prand, prandex, at_prand, w1)); \
} \
\
VAIM_CASE_ATTR ulong4 VAIM_FN(case_10)(VAIM_CASE_PARAMS, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc, __local uint* T) { \
    uint prand = (uint)((selector >> 5) & 511ul); \
    uint prandex = (uint)((selector >> 32) & 511ul); \
    ulong2 a1 = VAIM_LOAD(prand); \
    uint4 s0 = as_uint4(lane_n); \
    uint4 s1 = as_uint4(lane_p); \
    VAIM_AES2_FIRST(prand, 0u, as_uint4(a1), &s0, &s1, T); \
    mix2(&s0, &s1); \
    VAIM_AES2(prand, 4u, &s0, &s1, T); \
    mix2(&s0, &s1); \
    VAIM_AES2(prand, 8u, &s0, &s1, T); \
    mix2(&s0, &s1); \
    acc ^= as_ulong2(s0); \
    acc ^= as_ulong2(s1); \
    ulong2 at_prandex = a1 ^ mulhrs(acc, a1); \
    ulong2 at_prand = VAIM_LOAD(prandex); \
    VAIM_STORE(prandex, at_prandex); \
    VAIM_STORE(prand, at_prand); \
    return case_out(acc, stored_key_xor(prand, prandex, at_prand, at_prandex)); \
} \
\
VAIM_CASE_ATTR ulong4 VAIM_FN(case_14)(VAIM_CASE_PARAMS, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc, __local uint* T) { \
    uint prand = (uint)((selector >> 5) & 511ul); \
    uint prandex = (uint)((selector >> 32) & 511ul); \
    uint rc = prand; \
    uint aes_off = 0u; \
    ulong rounds = selector >> 61; \
 /* The first pass consumes prand. That lane stays for the store. */ \
    ulong2 a1 = VAIM_LOAD(rc); \
    rc += 1u; \
    int odd = (rounds & 1ul) ? 1 : 0; \
    if (selector & (0x10000000ul << rounds)) { \
        ulong2 temp2 = odd ? lane_p : lane_n; \
        acc ^= clmul_lh(a1 ^ temp2); \
    } else { \
        ulong2 temp2 = odd ? lane_n : lane_p; \
        uint4 s0 = as_uint4(a1); \
        uint4 s1 = as_uint4(temp2); \
        VAIM_AES2(rc, aes_off, &s0, &s1, T); \
        aes_off += 4u; \
        mix2(&s0, &s1); \
        acc ^= as_ulong2(s0); \
        acc ^= as_ulong2(s1); \
    } \
    while (rounds--) { \
        odd = (rounds & 1ul) ? 1 : 0; \
        if (selector & (0x10000000ul << rounds)) { \
            ulong2 onekey = VAIM_LOAD(rc); \
            rc += 1u; \
            ulong2 temp2 = odd ? lane_p : lane_n; \
            acc ^= clmul_lh(onekey ^ temp2); \
        } else { \
            ulong2 onekey = VAIM_LOAD(rc); \
            rc += 1u; \
            ulong2 temp2 = odd ? lane_n : lane_p; \
            uint4 s0 = as_uint4(onekey); \
            uint4 s1 = as_uint4(temp2); \
            VAIM_AES2(rc, aes_off, &s0, &s1, T); \
            aes_off += 4u; \
            mix2(&s0, &s1); \
            acc ^= as_ulong2(s0); \
            acc ^= as_ulong2(s1); \
        } \
    } \
    ulong2 at_prandex = a1 ^ mulhrs(acc, a1); \
    ulong2 at_prand = VAIM_LOAD(prandex); \
    VAIM_STORE(prandex, at_prandex); \
    VAIM_STORE(prand, at_prand); \
    return case_out(acc, stored_key_xor(prand, prandex, at_prand, at_prandex)); \
} \
\
VAIM_CASE_ATTR ulong4 VAIM_FN(case_18)(VAIM_CASE_PARAMS, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc) { \
    uint prand = (uint)((selector >> 5) & 511ul); \
    uint prandex = (uint)((selector >> 32) & 511ul); \
    uint rc = prand; \
    ulong2 onekey = (ulong2)(0ul, 0ul); \
    ulong rounds = selector >> 61; \
 /* The 1..8 passes share this divisor. One reciprocal replaces the */ \
 /* 64-bit remainder on every modulo pass. */ \
    long dsigned = (long)as_int((uint)selector); \
    ulong dsign = (ulong)(dsigned >> 63); \
    ulong divisor_size = ((ulong)dsigned ^ dsign) - dsign; \
    ulong reciprocal = ~0ul / divisor_size; \
    do { \
        int odd = (rounds & 1ul) ? 1 : 0; \
        if (selector & (0x10000000ul << rounds)) { \
            onekey = VAIM_LOAD(rc); \
            rc += 1u; \
            onekey ^= odd ? lane_p : lane_n; \
            acc ^= remainder_lane(onekey.x, divisor_size, reciprocal); \
        } else { \
            onekey = VAIM_LOAD(rc); \
            rc += 1u; \
            ulong2 temp2 = odd ? lane_n : lane_p; \
            onekey = clmul_lh(onekey ^ temp2); \
            acc ^= mulhrs(acc, onekey); \
        } \
    } while (rounds--); \
    ulong2 at_prandex = onekey; \
    ulong2 at_prand = VAIM_LOAD(prandex) ^ acc; \
    VAIM_STORE(prandex, at_prandex); \
    VAIM_STORE(prand, at_prand); \
    return case_out(acc, stored_key_xor(prand, prandex, at_prand, at_prandex)); \
} \
\
VAIM_CASE_ATTR ulong4 VAIM_FN(case_1c)(VAIM_CASE_PARAMS, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc) { \
    uint prand = (uint)((selector >> 5) & 511ul); \
    uint prandex = (uint)((selector >> 32) & 511ul); \
    ulong2 temp2 = VAIM_LOAD(prandex); \
    acc ^= clmul_lh(lane_p ^ temp2); \
    ulong2 w1 = mulhrs(acc, temp2) ^ temp2; \
    ulong2 tempa3 = VAIM_LOAD(prand); \
    VAIM_STORE(prand, w1); \
    acc ^= tempa3; \
    acc ^= lane_n; \
    ulong2 w2 = mulhrs(acc, tempa3) ^ tempa3; \
    VAIM_STORE(prandex, w2); \
    return case_out(acc, stored_key_xor(prand, prandex, w1, w2)); \
} \
\
VAIM_HARAKA_ATTR ulong VAIM_FN(haraka_limb)(VAIM_CASE_PARAMS, uint base, __private uint* w, __local uint* T) { \
    uint4 s0 = (uint4)(w[0], w[1], w[2], w[3]); \
    uint4 s1 = (uint4)(w[4], w[5], w[6], w[7]); \
    uint4 s2 = (uint4)(w[8], w[9], w[10], w[11]); \
    uint4 s3 = (uint4)(w[12], w[13], w[14], w[15]); \
    uint feed_x = w[12]; \
    uint feed_y = w[13]; \
    VAIM_AES4(&s0, &s1, &s2, &s3, base, 0u, T); \
    mix4(&s0, &s1, &s2, &s3); \
    VAIM_AES4(&s0, &s1, &s2, &s3, base, 8u, T); \
    mix4(&s0, &s1, &s2, &s3); \
    VAIM_AES4(&s0, &s1, &s2, &s3, base, 16u, T); \
    mix4(&s0, &s1, &s2, &s3); \
    VAIM_AES4(&s0, &s1, &s2, &s3, base, 24u, T); \
    mix4(&s0, &s1, &s2, &s3); \
    VAIM_AES4(&s0, &s1, &s2, &s3, base, 32u, T); \
    uint4 hi01 = (uint4)(s0.z, s1.z, s0.w, s1.w); \
    uint4 hi23 = (uint4)(s2.z, s3.z, s2.w, s3.w); \
    uint4 acc = (uint4)(hi01.x, hi23.x, hi01.y, hi23.y); \
    acc.x ^= feed_x; \
    acc.y ^= feed_y; \
    return (ulong)acc.x | ((ulong)acc.y << 32); \
}

#define VAIM_CASE_ATTR __attribute__((noinline))
#define VAIM_HARAKA_ATTR inline
#define VAIM_FN(name) name
#define VAIM_CASE_PARAMS __global uint* key
#define VAIM_LOAD(index) load_lane(key, (index))
#define VAIM_STORE(index, value) store_lane(key, (index), (value))
#define VAIM_AES2_FIRST(base, rci, first, s0, s1, T) aes2_first(key, base, rci, first, s0, s1, T)
#define VAIM_AES2(base, rci, s0, s1, T) aes2(key, base, rci, s0, s1, T)
#define VAIM_AES4(s0, s1, s2, s3, base, rci, T) aes4(s0, s1, s2, s3, key, base, rci, T)
VAIM_EMIT_CASES()
#undef VAIM_CASE_ATTR
#undef VAIM_HARAKA_ATTR
#undef VAIM_FN
#undef VAIM_CASE_PARAMS
#undef VAIM_LOAD
#undef VAIM_STORE
#undef VAIM_AES2_FIRST
#undef VAIM_AES2
#undef VAIM_AES4

// Scalar fallback only. Kept out of line so its eight calls are not pasted
// into the cooperative kernel. The four header products live across the
// 32 rounds. Cases 4, 8, and c reuse them.
__attribute__((noinline)) ulong2 clhash_rounds(__global uint* key, ulong2 l0, ulong2 l1, ulong2 l2, ulong2 l3,
                                               __local uint* T) {
    ulong2 c0 = clmul_lh(l0);
    ulong2 c1 = clmul_lh(l1);
    ulong2 c2 = clmul_lh(l2);
    ulong2 c3 = clmul_lh(l3);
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
            done = case4(key, header_product(c0, c1, c2, c3, pindex), lane_p, lane_n, selector, acc);
        } else if (which == 8u) {
            done = case8(key, header_product(c0, c1, c2, c3, neighbor), lane_p, lane_n, selector, acc);
        } else if (which == 0xcu) {
            done = case_c(key, header_product(c0, c1, c2, c3, pindex), lane_p, lane_n, selector, acc);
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

// which is (selector & 0x1c) >> 2. Callers that pass one which for the whole
// warp keep this chain on a single path. The case bodies are their own
// calls; folding them here spilled hundreds of kilobytes per thread.
// Lanes calls this once per round, so the header product is one clmul here.
__attribute__((noinline)) ulong4 apply_case(__global uint* key, ulong2 lane_p, ulong2 lane_n, ulong selector,
                                            ulong2 acc, uint which, __local uint* T) {
    if (which == 0u) {
        return case0(key, lane_p, lane_n, selector, acc);
    }
    if (which == 1u) {
        return case4(key, clmul_lh(lane_p), lane_p, lane_n, selector, acc);
    }
    if (which == 2u) {
        return case8(key, clmul_lh(lane_n), lane_p, lane_n, selector, acc);
    }
    if (which == 3u) {
        return case_c(key, clmul_lh(lane_p), lane_p, lane_n, selector, acc);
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
