// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
#pragma once

#include <atomic>
#include <cstdint>

// One-nonce AES batch. The walk lives in cpu_single.cpp. This header does
// not copy that walk.

extern "C" {
typedef void (*vaim_single_share_fn)(uint32_t nonce, const uint8_t hash[32], void* user);
}

struct VaimSingleJob {
    // 64-byte template from prepare, before the counter is written.
    const unsigned char* base;
    // 16-byte fill placed at bytes 48..63, then the shuffle of the intermediate.
    const unsigned char* fill1;
    const unsigned char* shuf2;
    unsigned char ch;
    uint32_t counter_at;
    void* hash_key;
    // __m128i** recorded by the clhash. Restored after each nonce.
    void* move_scratch;
    uint32_t ofs;
    uint64_t key_mask;
    uint64_t first;
    uint32_t count;
    uint64_t target_limb;
    const std::atomic<int32_t>* stop;
    vaim_single_share_fn on_share;
    void* user;
    uint32_t* shares;
};

// Hash `count` counters starting at `first`. Returns how many ran.
// A stopped job returns before the next nonce. The working key is restored.
uint32_t vaim_single_batch(const VaimSingleJob* job);
