// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 hellcatz
//
// Derived from the VerusHash 2.3 case walk in VerusCoin verus_clhash.cpp.
// The original file remains under native/crypto/ and keeps its own
// copyright notice.
//
// One nonce per work-item. The group is 128 wide.
// The pristine key stays in global memory. Each thread keeps a dirty-lane
// bitset in local memory, 18 groups of 32 lanes, interleaved so thread t
// owns word g*128+t. A set bit means that lane was written into this
// nonce's scratch; a clear bit reads the pristine key. The scratch slot
// is that one 16-byte lane.
//
// The round math is the shared scalar path. Header lanes stay in registers
// for mix_v23. clmul_lh of each header lane is computed once and kept in
// registers. Cases 4, 8, and c use that product. mix_v23 still multiplies,
// because its inputs change every round. The case bodies carry no inline
// attribute. The group width is 128.

#define VAIM_SPARSE_LOCAL 128u
#define VAIM_SPARSE_GROUPS 18u

// Same index rule as pick_lane: anything other than 1, 2, or 3 is lane 0.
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

inline ulong2 sparse_load(__global const uint* pristine, __global uint* mine, __local uint* mask, uint tid,
                          uint index) {
    uint bit = 1u << (index & 31u);
    uint slot = (index >> 5) * VAIM_SPARSE_LOCAL + tid;
    if (mask[slot] & bit) {
        return as_ulong2(vload4(index, mine));
    }
    return as_ulong2(vload4(index, pristine));
}

inline void sparse_store(__global uint* mine, __local uint* mask, uint tid, uint index, ulong2 value) {
    uint bit = 1u << (index & 31u);
    uint slot = (index >> 5) * VAIM_SPARSE_LOCAL + tid;
    mask[slot] |= bit;
    vstore4(as_uint4(value), index, mine);
}

inline uint4 sparse_at(__global const uint* pristine, __global uint* mine, __local uint* mask, uint tid,
                       uint index) {
    return as_uint4(sparse_load(pristine, mine, mask, tid, index));
}

inline void sparse_aes2_first(__global const uint* pristine, __global uint* mine, __local uint* mask, uint tid, uint base, uint rci, uint4 first, uint4* s0, uint4* s1,
                       __local uint* T) {
    *s0 = aesenc(*s0, first, T);
    *s1 = aesenc(*s1, sparse_at(pristine, mine, mask, tid, base + rci + 1u), T);
    *s0 = aesenc(*s0, sparse_at(pristine, mine, mask, tid, base + rci + 2u), T);
    *s1 = aesenc(*s1, sparse_at(pristine, mine, mask, tid, base + rci + 3u), T);
}


inline void sparse_aes2(__global const uint* pristine, __global uint* mine, __local uint* mask, uint tid, uint base, uint rci, uint4* s0, uint4* s1,
                 __local uint* T) {
    *s0 = aesenc(*s0, sparse_at(pristine, mine, mask, tid, base + rci), T);
    *s1 = aesenc(*s1, sparse_at(pristine, mine, mask, tid, base + rci + 1u), T);
    *s0 = aesenc(*s0, sparse_at(pristine, mine, mask, tid, base + rci + 2u), T);
    *s1 = aesenc(*s1, sparse_at(pristine, mine, mask, tid, base + rci + 3u), T);
}


ulong4 sparse_case0(__global const uint* pristine, __global uint* mine, __local uint* mask, uint tid, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc) {
    uint prand = (uint)((selector >> 5) & 511ul);
    uint prandex = (uint)((selector >> 32) & 511ul);
    ulong2 temp1 = sparse_load(pristine, mine, mask, tid, prandex);
    ulong2 temp2 = lane_n;
    acc ^= clmul_lh(temp1 ^ temp2);
    ulong2 w1 = mulhrs(acc, temp1) ^ temp1;
    ulong2 temp12 = sparse_load(pristine, mine, mask, tid, prand);
    sparse_store(mine, mask, tid, prand, w1);
    acc ^= clmul_lh(temp12 ^ lane_p);
    ulong2 w2 = mulhrs(acc, temp12) ^ temp12;
    sparse_store(mine, mask, tid, prandex, w2);
    return case_out(acc, stored_key_xor(prand, prandex, w1, w2));
}


ulong4 sparse_case4(__global const uint* pristine, __global uint* mine, __local uint* mask, uint tid, ulong2 prod_p, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc) {
    uint prand = (uint)((selector >> 5) & 511ul);
    uint prandex = (uint)((selector >> 32) & 511ul);
    ulong2 temp1 = sparse_load(pristine, mine, mask, tid, prand);
    ulong2 temp2 = lane_p;
    acc ^= clmul_lh(temp1 ^ temp2);
    acc ^= prod_p;
    ulong2 w1 = mulhrs(acc, temp1) ^ temp1;
    ulong2 temp12 = sparse_load(pristine, mine, mask, tid, prandex);
    sparse_store(mine, mask, tid, prandex, w1);
    acc ^= temp12 ^ lane_n;
    ulong2 w2 = mulhrs(acc, temp12) ^ temp12;
    sparse_store(mine, mask, tid, prand, w2);
    return case_out(acc, stored_key_xor(prand, prandex, w2, w1));
}


ulong4 sparse_case8(__global const uint* pristine, __global uint* mine, __local uint* mask, uint tid, ulong2 prod_n, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc) {
    uint prand = (uint)((selector >> 5) & 511ul);
    uint prandex = (uint)((selector >> 32) & 511ul);
    ulong2 temp1 = sparse_load(pristine, mine, mask, tid, prandex);
    ulong2 temp2 = lane_p;
    acc ^= temp1 ^ temp2;
    ulong2 w1 = mulhrs(acc, temp1) ^ temp1;
    ulong2 temp12 = sparse_load(pristine, mine, mask, tid, prand);
    sparse_store(mine, mask, tid, prand, w1);
    ulong2 temp22 = lane_n;
    acc ^= clmul_lh(temp12 ^ temp22);
    acc ^= prod_n;
    ulong2 w2 = mulhrs(acc, temp12) ^ temp12;
    sparse_store(mine, mask, tid, prandex, w2);
    return case_out(acc, stored_key_xor(prand, prandex, w1, w2));
}


ulong4 sparse_case_c(__global const uint* pristine, __global uint* mine, __local uint* mask, uint tid, ulong2 prod_p, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc) {
    uint prand = (uint)((selector >> 5) & 511ul);
    uint prandex = (uint)((selector >> 32) & 511ul);
    ulong2 temp1 = sparse_load(pristine, mine, mask, tid, prand);
    acc ^= temp1 ^ lane_n;
    ulong dividend = acc.x;
    acc ^= modulo_lane(acc, selector);
    ulong2 w1 = mulhrs(acc, temp1) ^ temp1;
    ulong2 held = sparse_load(pristine, mine, mask, tid, prandex);
    sparse_store(mine, mask, tid, prandex, w1);
    ulong2 at_prand;
    if (dividend & 1ul) {
        acc ^= clmul_lh(held ^ lane_p);
        acc ^= prod_p;
        at_prand = mulhrs(acc, held) ^ held;
        sparse_store(mine, mask, tid, prand, at_prand);
    } else {
        at_prand = held;
        sparse_store(mine, mask, tid, prand, held);
        acc ^= lane_p;
    }
    return case_out(acc, stored_key_xor(prand, prandex, at_prand, w1));
}


ulong4 sparse_case_10(__global const uint* pristine, __global uint* mine, __local uint* mask, uint tid, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc,
                      __local uint* T) {
    uint prand = (uint)((selector >> 5) & 511ul);
    uint prandex = (uint)((selector >> 32) & 511ul);
    ulong2 a1 = sparse_load(pristine, mine, mask, tid, prand);
    uint4 s0 = as_uint4(lane_n);
    uint4 s1 = as_uint4(lane_p);
    sparse_aes2_first(pristine, mine, mask, tid, prand, 0u, as_uint4(a1), &s0, &s1, T);
    mix2(&s0, &s1);
    sparse_aes2(pristine, mine, mask, tid, prand, 4u, &s0, &s1, T);
    mix2(&s0, &s1);
    sparse_aes2(pristine, mine, mask, tid, prand, 8u, &s0, &s1, T);
    mix2(&s0, &s1);
    acc ^= as_ulong2(s0);
    acc ^= as_ulong2(s1);
    ulong2 at_prandex = a1 ^ mulhrs(acc, a1);
    ulong2 at_prand = sparse_load(pristine, mine, mask, tid, prandex);
    sparse_store(mine, mask, tid, prandex, at_prandex);
    sparse_store(mine, mask, tid, prand, at_prand);
    return case_out(acc, stored_key_xor(prand, prandex, at_prand, at_prandex));
}


ulong4 sparse_case_14(__global const uint* pristine, __global uint* mine, __local uint* mask, uint tid, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc,
                      __local uint* T) {
    uint prand = (uint)((selector >> 5) & 511ul);
    uint prandex = (uint)((selector >> 32) & 511ul);
    uint rc = prand;
    uint aes_off = 0u;
    ulong rounds = selector >> 61;
    // The first pass consumes prand. That lane stays for the store.
    ulong2 a1 = sparse_load(pristine, mine, mask, tid, rc);
    rc += 1u;
    int odd = (rounds & 1ul) ? 1 : 0;
    if (selector & (0x10000000ul << rounds)) {
        ulong2 temp2 = odd ? lane_p : lane_n;
        acc ^= clmul_lh(a1 ^ temp2);
    } else {
        ulong2 temp2 = odd ? lane_n : lane_p;
        uint4 s0 = as_uint4(a1);
        uint4 s1 = as_uint4(temp2);
        sparse_aes2(pristine, mine, mask, tid, rc, aes_off, &s0, &s1, T);
        aes_off += 4u;
        mix2(&s0, &s1);
        acc ^= as_ulong2(s0);
        acc ^= as_ulong2(s1);
    }
    while (rounds--) {
        odd = (rounds & 1ul) ? 1 : 0;
        if (selector & (0x10000000ul << rounds)) {
            ulong2 onekey = sparse_load(pristine, mine, mask, tid, rc);
            rc += 1u;
            ulong2 temp2 = odd ? lane_p : lane_n;
            acc ^= clmul_lh(onekey ^ temp2);
        } else {
            ulong2 onekey = sparse_load(pristine, mine, mask, tid, rc);
            rc += 1u;
            ulong2 temp2 = odd ? lane_n : lane_p;
            uint4 s0 = as_uint4(onekey);
            uint4 s1 = as_uint4(temp2);
            sparse_aes2(pristine, mine, mask, tid, rc, aes_off, &s0, &s1, T);
            aes_off += 4u;
            mix2(&s0, &s1);
            acc ^= as_ulong2(s0);
            acc ^= as_ulong2(s1);
        }
    }
    ulong2 at_prandex = a1 ^ mulhrs(acc, a1);
    ulong2 at_prand = sparse_load(pristine, mine, mask, tid, prandex);
    sparse_store(mine, mask, tid, prandex, at_prandex);
    sparse_store(mine, mask, tid, prand, at_prand);
    return case_out(acc, stored_key_xor(prand, prandex, at_prand, at_prandex));
}


ulong4 sparse_case_18(__global const uint* pristine, __global uint* mine, __local uint* mask, uint tid, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc) {
    uint prand = (uint)((selector >> 5) & 511ul);
    uint prandex = (uint)((selector >> 32) & 511ul);
    uint rc = prand;
    ulong2 onekey = (ulong2)(0ul, 0ul);
    ulong rounds = selector >> 61;
    do {
        int odd = (rounds & 1ul) ? 1 : 0;
        if (selector & (0x10000000ul << rounds)) {
            onekey = sparse_load(pristine, mine, mask, tid, rc);
            rc += 1u;
            onekey ^= odd ? lane_p : lane_n;
            acc ^= modulo_lane(onekey, selector);
        } else {
            onekey = sparse_load(pristine, mine, mask, tid, rc);
            rc += 1u;
            ulong2 temp2 = odd ? lane_n : lane_p;
            onekey = clmul_lh(onekey ^ temp2);
            acc ^= mulhrs(acc, onekey);
        }
    } while (rounds--);
    ulong2 at_prandex = onekey;
    ulong2 at_prand = sparse_load(pristine, mine, mask, tid, prandex) ^ acc;
    sparse_store(mine, mask, tid, prandex, at_prandex);
    sparse_store(mine, mask, tid, prand, at_prand);
    return case_out(acc, stored_key_xor(prand, prandex, at_prand, at_prandex));
}


ulong4 sparse_case_1c(__global const uint* pristine, __global uint* mine, __local uint* mask, uint tid, ulong2 lane_p, ulong2 lane_n, ulong selector, ulong2 acc) {
    uint prand = (uint)((selector >> 5) & 511ul);
    uint prandex = (uint)((selector >> 32) & 511ul);
    ulong2 temp2 = sparse_load(pristine, mine, mask, tid, prandex);
    acc ^= clmul_lh(lane_p ^ temp2);
    ulong2 w1 = mulhrs(acc, temp2) ^ temp2;
    ulong2 tempa3 = sparse_load(pristine, mine, mask, tid, prand);
    sparse_store(mine, mask, tid, prand, w1);
    acc ^= tempa3;
    acc ^= lane_n;
    ulong2 w2 = mulhrs(acc, tempa3) ^ tempa3;
    sparse_store(mine, mask, tid, prandex, w2);
    return case_out(acc, stored_key_xor(prand, prandex, w1, w2));
}


inline void sparse_aes4(__private uint4* s0, __private uint4* s1, __private uint4* s2, __private uint4* s3,
                 __global const uint* pristine, __global uint* mine, __local uint* mask, uint tid, uint base, uint rci, __local uint* T) {
    *s0 = aesenc(*s0, sparse_at(pristine, mine, mask, tid, base + rci), T);
    *s1 = aesenc(*s1, sparse_at(pristine, mine, mask, tid, base + rci + 1u), T);
    *s2 = aesenc(*s2, sparse_at(pristine, mine, mask, tid, base + rci + 2u), T);
    *s3 = aesenc(*s3, sparse_at(pristine, mine, mask, tid, base + rci + 3u), T);
    *s0 = aesenc(*s0, sparse_at(pristine, mine, mask, tid, base + rci + 4u), T);
    *s1 = aesenc(*s1, sparse_at(pristine, mine, mask, tid, base + rci + 5u), T);
    *s2 = aesenc(*s2, sparse_at(pristine, mine, mask, tid, base + rci + 6u), T);
    *s3 = aesenc(*s3, sparse_at(pristine, mine, mask, tid, base + rci + 7u), T);
}


inline ulong sparse_haraka_limb(__global const uint* pristine, __global uint* mine, __local uint* mask, uint tid, uint base, __private uint* w, __local uint* T) {
    uint4 s0 = (uint4)(w[0], w[1], w[2], w[3]);
    uint4 s1 = (uint4)(w[4], w[5], w[6], w[7]);
    uint4 s2 = (uint4)(w[8], w[9], w[10], w[11]);
    uint4 s3 = (uint4)(w[12], w[13], w[14], w[15]);
    uint feed_x = w[12];
    uint feed_y = w[13];
    sparse_aes4(&s0, &s1, &s2, &s3, pristine, mine, mask, tid, base, 0u, T);
    mix4(&s0, &s1, &s2, &s3);
    sparse_aes4(&s0, &s1, &s2, &s3, pristine, mine, mask, tid, base, 8u, T);
    mix4(&s0, &s1, &s2, &s3);
    sparse_aes4(&s0, &s1, &s2, &s3, pristine, mine, mask, tid, base, 16u, T);
    mix4(&s0, &s1, &s2, &s3);
    sparse_aes4(&s0, &s1, &s2, &s3, pristine, mine, mask, tid, base, 24u, T);
    mix4(&s0, &s1, &s2, &s3);
    sparse_aes4(&s0, &s1, &s2, &s3, pristine, mine, mask, tid, base, 32u, T);
    uint4 hi01 = (uint4)(s0.z, s1.z, s0.w, s1.w);
    uint4 hi23 = (uint4)(s2.z, s3.z, s2.w, s3.w);
    uint4 acc = (uint4)(hi01.x, hi23.x, hi01.y, hi23.y);
    acc.x ^= feed_x;
    acc.y ^= feed_y;
    return (ulong)acc.x | ((ulong)acc.y << 32);
}


ulong2 sparse_rounds(__global const uint* pristine, __global uint* mine, __local uint* mask, uint tid,
                     ulong2 l0, ulong2 l1, ulong2 l2, ulong2 l3, __local uint* T) {
    ulong2 c0 = clmul_lh(l0);
    ulong2 c1 = clmul_lh(l1);
    ulong2 c2 = clmul_lh(l2);
    ulong2 c3 = clmul_lh(l3);
    ulong2 acc = sparse_load(pristine, mine, mask, tid, 513u);
    for (int i = 0; i < 32; i++) {
        ulong selector = acc.x;
        uint pindex, neighbor;
        lane_indexes(selector, &pindex, &neighbor);
        ulong2 lane_p = pick_lane(l0, l1, l2, l3, pindex);
        ulong2 lane_n = pick_lane(l0, l1, l2, l3, neighbor);
        uint which = (uint)(selector & 0x1cul);
        ulong4 done;
        if (which == 0u) {
            done = sparse_case0(pristine, mine, mask, tid, lane_p, lane_n, selector, acc);
        } else if (which == 4u) {
            done = sparse_case4(pristine, mine, mask, tid, header_product(c0, c1, c2, c3, pindex), lane_p, lane_n, selector, acc);
        } else if (which == 8u) {
            done = sparse_case8(pristine, mine, mask, tid, header_product(c0, c1, c2, c3, neighbor), lane_p, lane_n, selector, acc);
        } else if (which == 0xcu) {
            done = sparse_case_c(pristine, mine, mask, tid, header_product(c0, c1, c2, c3, pindex), lane_p, lane_n, selector, acc);
        } else if (which == 0x10u) {
            done = sparse_case_10(pristine, mine, mask, tid, lane_p, lane_n, selector, acc, T);
        } else if (which == 0x14u) {
            done = sparse_case_14(pristine, mine, mask, tid, lane_p, lane_n, selector, acc, T);
        } else if (which == 0x18u) {
            done = sparse_case_18(pristine, mine, mask, tid, lane_p, lane_n, selector, acc);
        } else {
            done = sparse_case_1c(pristine, mine, mask, tid, lane_p, lane_n, selector, acc);
        }
        acc = mix_v23(l0, l1, l2, l3, selector, out_acc(done), i, out_key(done));
    }
    return acc;
}



// mode 0 records a share. mode 1 writes the final limb. mode 2 writes the
// carryless intermediate. Group size 128 matches the mask layout.
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void vaim_verus_sparse(__global const uint* block, __global const uint* pristine, __global uint* scratch,
                                __global const uint* T, uint counter_at, uint target_lo, uint target_hi,
                                ulong start_nonce, uint count, uint mode, uint hit_cap, volatile __global uint* hits,
                                __global ulong* limbs) {
    __local uint local_t[1024];
    __local uint mask[VAIM_SPARSE_GROUPS * VAIM_SPARSE_LOCAL];
    uint lid = (uint)get_local_id(0);
    uint stride = (uint)get_local_size(0);
    for (uint i = lid; i < 1024u; i += stride) {
        local_t[i] = T[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (counter_at > 44u) {
        return;
    }
    size_t gid = get_global_id(0);
    if (gid >= (size_t)count) {
        return;
    }
    for (uint g = 0u; g < VAIM_SPARSE_GROUPS; g++) {
        mask[g * VAIM_SPARSE_LOCAL + lid] = 0u;
    }
    uint nonce = (uint)(start_nonce + (ulong)gid);
    __global uint* mine = scratch + gid * (size_t)KEY_WORDS;
    uint w[16];
    fill_words(block, counter_at, nonce, w);
    ulong2 l0, l1, l2, l3;
    LANES_FROM_W(w, l0, l1, l2, l3);
    ulong2 acc = sparse_rounds(pristine, mine, mask, lid, l0, l1, l2, l3, local_t);
    ulong intermediate = reduce64(acc);
    if (mode == 2u) {
        limbs[gid] = intermediate;
        return;
    }
    write_intermediate(w, intermediate);
    ulong value = sparse_haraka_limb(pristine, mine, mask, lid, (uint)(intermediate & 511ul), w, local_t);
    if (mode == 1u) {
        limbs[gid] = value;
        return;
    }
    ulong target = (ulong)target_lo | ((ulong)target_hi << 32);
    record_hit(value, target, nonce, hit_cap, hits);
}
