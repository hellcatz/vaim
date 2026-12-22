// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
// OpenCL VerusHash 2.3. One work-item hashes one nonce from a job uploaded once.
// A missing device, VAIM_OPENCL=0, or a limb that disagrees with the CPU
// leaves the device closed. The miner hashes that work on the CPU only when
// CPU workers were requested.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "hash_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

// 0 forces the device off, including when VAIM_OPENCL=1.
// 1 allows a probe. VAIM_OPENCL=0 still stays off.
void vaim_gpu_set_enabled(int on);

// Empty or null keeps automatic selection. A name keeps platforms that contain
// it, ignoring case. The next list or open uses this choice.
void vaim_gpu_set_platform(const char* name);

// Copies the last check or open failure. Returns 1 when a message is stored.
int vaim_gpu_check_message(char* out, size_t len);

// List devices without opening one. `lines` receives one row per GPU:
//   index \t name \t pci \t slot \n
// Indexes count from 0. `slot` is -1 because nothing was opened.
// Returns how many devices were listed, or -1 when the buffer cannot hold
// every row. A -1 leaves the buffer empty.
int vaim_gpu_list(char* lines, size_t len);

// Open the requested 0-based devices. A null list or a count of 0 opens the
// first usable GPU. Each device that matches the CPU limb becomes one slot,
// in request order.
// `lines` receives one row per listed GPU:
//   index \t name \t pci \t slot \n
// `slot` starts at 0, or -1 when that GPU was not selected.
// Returns how many devices are ready to hash, or -1 when the buffer cannot
// hold every row. A -1 leaves the buffer empty.
int vaim_gpu_open(const uint32_t* indexes, uint32_t count, char* lines, size_t len);

// Upload the prepared 64-byte buffer, the pristine key, the counter position,
// and the target limb. The key is VAIM_KEY_BYTES.
int vaim_gpu_set_job(int slot, const uint8_t block[64], const uint8_t key[VAIM_KEY_BYTES],
                     uint32_t counter_at, uint64_t target_limb);

// Nonces for the next launch. Launches move toward about 100 ms.
uint32_t vaim_gpu_step(int slot);

// Hash `count` nonces. Returns 1 when the device ran, including a stop before
// the launch (`*done_out == 0`). Returns 0 when the caller should hash on the CPU.
int vaim_gpu_batch(int slot, uint64_t start_nonce, uint32_t count,
                   void (*on_share)(uint32_t nonce, void* user), void* share_user,
                   int (*stop)(void*), void* stop_user, uint32_t* done_out, uint32_t* shares_out);

enum {
    VAIM_OPENCL_LISTED = 16,
    VAIM_OPENCL_ROW_BYTES = 400,
    VAIM_OPENCL_LIST_BYTES = VAIM_OPENCL_LISTED * VAIM_OPENCL_ROW_BYTES
};

// 256 clamped to the device max, then down to the preferred multiple.
// A size of at least 32 rounds down to a multiple of 32. Max 256 and
// preferred multiple 32 stays 256.
static inline size_t vaim_opencl_local_size(size_t max_wg, size_t pref) {
    size_t local = 256;
    if (max_wg > 0 && local > max_wg) {
        local = max_wg;
    }
    if (pref > 1 && local >= pref) {
        local = (local / pref) * pref;
    }
    if (local == 0) {
        local = pref > 0 ? pref : 1;
    }
    if (max_wg > 0 && local > max_wg) {
        local = max_wg;
    }
    if (local >= 32) {
        local = (local / 32) * 32;
    }
    return local == 0 ? 1 : local;
}

// Cooperative mode needs a whole number of 32-wide warps, at most 256.
static inline int vaim_opencl_cooperative(unsigned workers) {
    return ((workers >> 5) != 0u && workers <= 256u && (workers % 32u) == 0u) ? 1 : 0;
}

// Copy every row, or return -1 and leave `lines` empty when one does not fit.
static inline int vaim_pack_opencl_rows(char* lines, size_t len, const char* const* rows, int count) {
    if (lines == nullptr || len == 0 || count < 0 || (count > 0 && rows == nullptr)) {
        return -1;
    }
    lines[0] = 0;
    size_t used = 0;
    for (int i = 0; i < count; ++i) {
        const char* row = rows[i];
        if (row == nullptr) {
            lines[0] = 0;
            return -1;
        }
        size_t n = 0;
        while (row[n] != 0) {
            n += 1;
        }
        if (used + n + 1 >= len) {
            lines[0] = 0;
            return -1;
        }
        for (size_t k = 0; k < n; ++k) {
            lines[used + k] = row[k];
        }
        used += n;
        lines[used] = 0;
    }
    return 0;
}

#ifdef __cplusplus
}
#endif
