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


#define VAIM_CASE_ATTR
#define VAIM_HARAKA_ATTR inline
#define VAIM_FN(name) sparse_##name
#define VAIM_CASE_PARAMS __global const uint* pristine, __global uint* mine, __local uint* mask, uint tid
#define VAIM_LOAD(index) sparse_load(pristine, mine, mask, tid, (index))
#define VAIM_STORE(index, value) sparse_store(mine, mask, tid, (index), (value))
#define VAIM_AES2_FIRST(base, rci, first, s0, s1, T) sparse_aes2_first(pristine, mine, mask, tid, base, rci, first, s0, s1, T)
#define VAIM_AES2(base, rci, s0, s1, T) sparse_aes2(pristine, mine, mask, tid, base, rci, s0, s1, T)
#define VAIM_AES4(s0, s1, s2, s3, base, rci, T) sparse_aes4(s0, s1, s2, s3, pristine, mine, mask, tid, base, rci, T)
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
