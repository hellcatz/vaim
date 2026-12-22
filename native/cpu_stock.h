// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
#pragma once

// Interface for the stock lanes walk. This header is vaim's own API and
// does not copy the upstream lanes code. The walk itself is in
// cpu_stock.cpp, which is derived from the lane setup and group walk of
// mine_verus_v2_lanes.

#include "crypto/verus_hash.h"

// Stock path entry points. They run the lanes walk of mine_verus_v2_lanes
// on vaim's job template, one group of nonces per call, with lane storage
// owned by the caller's hasher.
struct verus_mine_lanes;

// The job a group hashes. base is the 64-byte buffer after the block is
// written. fill1 is the 16 bytes stored at offset 48 and ch the byte stored
// at offset 47 before the carryless multiply. seed names the key, so the
// lane key copies are refreshed when it changes. keyed is the keyed Haraka.
struct vaim_stock_job
{
    const unsigned char *base;
    const unsigned char *fill1;
    const unsigned char *seed;
    void (*keyed)(unsigned char *out, const unsigned char *in, const __m128i *rc);
    uint32_t counterAt;
    unsigned char ch;
};

// Most nonces one call hashes.
uint32_t vaim_stock_lanes_width();
// Lane state and one key copy per lane for keys of keySize bytes.
verus_mine_lanes *vaim_stock_lanes_new(uint64_t keySize);
void vaim_stock_lanes_free(verus_mine_lanes *lanes);
// Hashes count nonces (1 to the width) from first with the pristine hashKey.
// The 32-bit nonce is written at counterAt. out[i] gets the digest of nonce
// first + i, zeroed where keyed does not write. Returns false and hashes
// nothing when vclh is not the VerusHash 2.2 or 2.3 AES function, the lanes
// were made for another key size, or an argument is out of range.
bool vaim_stock_lanes_hash(verus_mine_lanes *lanes, const verusclhasher &vclh, const __m128i *hashKey, const vaim_stock_job &job, uint32_t first, uint32_t count, unsigned char (*out)[32]);
