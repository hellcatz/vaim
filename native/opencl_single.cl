// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 hellcatz
//
// Derived from the VerusHash 2.3 case walk in VerusCoin verus_clhash.cpp.
// The original file remains under native/crypto/ and keeps its own
// copyright notice.
//
// One work-item hashes one nonce. The work-group copies the pristine key and
// the AES tables into local memory once. The work-item then copies that key
// into its own global scratch, because the rounds write it.

// mode 0 records a share. mode 1 writes the final limb. mode 2 writes the
// carryless intermediate.
__kernel void vaim_verus_single(__global const uint* block, __global const uint* pristine, __global uint* scratch,
                                __global const uint* T, uint counter_at, uint target_lo, uint target_hi,
                                ulong start_nonce, uint count, uint mode, uint hit_cap, volatile __global uint* hits,
                                __global ulong* limbs) {
    __local uint local_t[1024];
    __local uint local_k[KEY_WORDS];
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
    if (gid >= (size_t)count) {
        return;
    }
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
