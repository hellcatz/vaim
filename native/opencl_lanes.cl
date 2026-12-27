// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 hellcatz
//
// Derived from the VerusHash 2.3 case walk in VerusCoin verus_clhash.cpp.
// The original file remains under native/crypto/ and keeps its own
// copyright notice.
//
// The work-group bins each round into the eight carryless cases. One warp
// runs one case body, so the warp does not take different branches. The host
// launches a whole number of 32-wide warps, at most 256. Each nonce still
// keeps its key in global scratch.

// mode 0 records a share. mode 1 writes the final limb. mode 2 writes the
// carryless intermediate. Lists are sized for 256 threads and eight cases.
__kernel void vaim_verus_lanes(__global const uint* block, __global const uint* pristine, __global uint* scratch,
                               __global const uint* T, uint counter_at, uint target_lo, uint target_hi,
                               ulong start_nonce, uint count, uint mode, uint hit_cap, volatile __global uint* hits,
                               __global ulong* limbs) {
    __local uint local_t[1024];
    __local uint local_k[KEY_WORDS];
    __local ulong acc_lo[256];
    __local ulong acc_hi[256];
    volatile __local uint counts[8];
    __local uint lists[8][256];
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
    uint workers = (uint)get_local_size(0);
    // A partial warp races on the shared case lists.
    int cooperative = (workers >> 5) != 0u && workers <= 256u && (workers % 32u) == 0u;
    if (!cooperative) {
        return;
    }
    size_t gid = get_global_id(0);
    int active = gid < (size_t)count;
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
        if (active) {
            ulong my_selector = acc_lo[lid];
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
