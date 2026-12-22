// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
// Shared hash ABI for the CPU hasher and the OpenCL host.
// The pristine key is one constant. OpenCL KEY_LANES is that size divided by 16.

#pragma once

#include <stddef.h>
#include <stdint.h>

constexpr int VAIM_KEY_BYTES = 8832;
static_assert(VAIM_KEY_BYTES == 8832, "the pristine Verus key is 8832 bytes");
static_assert(VAIM_KEY_BYTES % 16 == 0, "KEY_LANES is VAIM_KEY_BYTES/16");

struct VaimHasher;

extern "C" {
void vaim_hash_init(void);
VaimHasher* vaim_hasher_new(void);
void vaim_hasher_free(VaimHasher* hasher);
void vaim_hasher_set_counter_at(VaimHasher* hasher, uint32_t offset);
int vaim_hasher_prepare(VaimHasher* hasher, const uint8_t* block, size_t len);
void vaim_hasher_hash_one(VaimHasher* hasher, uint32_t nonce, uint8_t out[32]);
uint64_t vaim_hasher_intermediate(VaimHasher* hasher, uint32_t nonce);
int vaim_hasher_export_job(const VaimHasher* hasher, uint8_t block[64], uint8_t key[VAIM_KEY_BYTES],
                           uint32_t* counter_at);
const char* vaim_default_rusticl_enable(void);
}
