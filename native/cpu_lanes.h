// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
#pragma once

#include <cstdint>

// Interface for the CPU lanes walk. This header is vaim's own API and does
// not copy the upstream lanes code. The walk itself is in cpu_lanes.cpp,
// which is derived from the lanes code in VerusCoin verus_clhash.cpp.
//
// Several nonces run together on one CPU worker. Each nonce keeps a private
// key. A round builds one mask per carryless class and walks the set bits,
// with room for 64 lanes. After the keyed final, only the lanes that round
// wrote are copied back from the clean job key.
//
// The digest matches --mode stock. A CPU without the AES path does not use
// this. The width is between 8 and VAIM_LANES_MAX.

struct VaimLanes;

// Upper bound for one worker. The live width is between 8 and this.
enum { VAIM_LANES_MAX = 64 };

// Process-wide fallback: 80% of this core's L2 when two threads share it,
// rounded to the nearest multiple of 8. The result is between 8 and
// VAIM_LANES_MAX. A worker that already has its own share of the cache
// does not use this.
int vaim_lanes_width(void);

VaimLanes* vaim_lanes_create(int width);
void vaim_lanes_destroy(VaimLanes* lanes);
int vaim_lanes_capacity(const VaimLanes* lanes);

// Copy the clean working key into every slot. Call this when the job key
// changes or the slots were just created. One-nonce hashing restores the
// working key and leaves these slots clean, so it does not need another load.
void vaim_lanes_load(VaimLanes* lanes, const void* working_key);

struct VaimLanesIn {
    // Refresh source: the lane 552 steps past the working key.
    const void* pristine;
    // 64-byte template from prepare, before the counter is written.
    const unsigned char* base;
    // 16-byte fill placed at bytes 48..63 after the counter, then the
    // shuffle that spreads the intermediate over those same bytes.
    const unsigned char* fill1;
    const unsigned char* shuf2;
    unsigned char ch;
    uint32_t counter_at;
    uint32_t first;
    int count;
    unsigned char (*out)[32];
};

// Hash `count` counters starting at `first`. `count` must be from 1 to the
// lanes capacity. Each digest is 32 bytes. The key slots are clean on return.
// The 0x0c case uses one C remainder. The 0x18 case uses a reciprocal
// multiply. Both match the stock lanes walk.
// Returns 0 when the input is unusable. `out` is then left untouched.
// Returns 1 after every requested digest is written.
int vaim_lanes_run(VaimLanes* lanes, const VaimLanesIn* in);
