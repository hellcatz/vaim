// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz

#include "opencl_internal.h"

#include "vaim_log.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

using namespace vaim_ocl;

namespace {

constexpr int kMaxSlots = 8;
Slot g_slots[kMaxSlots];
int g_nslots = 0;
int g_enable = -1;
char g_fail[512] = {};
std::mutex g_mu;
// Guards g_fail only. A worker calls this while it holds its slot mutex,
// and open holds g_mu before that slot mutex. Never take g_mu or a slot
// mutex while holding g_diag.
std::mutex g_diag;

int copy_fail(char* out, size_t len) {
    std::lock_guard<std::mutex> lock(g_diag);
    const int present = g_fail[0] ? 1 : 0;
    if (out && len > 0) {
        std::snprintf(out, len, "%s", g_fail);
    }
    return present;
}

bool env_off() {
    const char* env = std::getenv("VAIM_OPENCL");
    return env && env[0] == '0' && env[1] == 0;
}

bool probe_allowed() {
    if (env_off() || g_enable == 0) {
        return false;
    }
    return g_enable == 1;
}

bool set_arg_mem(cl_kernel kernel, cl_uint index, cl_mem mem) {
    return g.clSetKernelArg(kernel, index, sizeof(mem), &mem) == CL_SUCCESS;
}

// One line per open, after the step stops moving.
void note_hash_step(Slot& s, uint32_t launched, uint32_t nonces, double ms) {
    if (s.hash_logged || !(ms > 0.0) || launched == 0 || nonces == 0 || nonces < launched / 2) {
        return;
    }
    const uint32_t next = s.step;
    bool hold = false;
    if (launched == s.scratch_n || launched == kMinStep) {
        hold = next == launched;
    } else {
        const double ratio = static_cast<double>(next) / static_cast<double>(launched);
        hold = ratio > 0.75 && ratio < 1.25;
    }
    if (!hold) {
        return;
    }
    s.hash_logged = 1;
    const double rate_mhs = static_cast<double>(nonces) / ms / 1000.0;
    vaim_logf(VAIM_LOG_INFO, "gpu",
              "Full hash launch settled index=%d step=%u nonces=%u launch_ms=%.3f rate_mhs=%.3f", s.list_index, next,
              nonces, ms, rate_mhs);
}

bool write_lines(char* lines, size_t len) {
    if (!lines || len == 0) {
        return g_listed_count == 0;
    }
    const char* rows[kMaxListed];
    char storage[kMaxListed][VAIM_OPENCL_ROW_BYTES];
    const int count = g_listed_count;
    if (count > kMaxListed) {
        return false;
    }
    for (int i = 0; i < count; ++i) {
        int slot = -1;
        for (int n = 0; n < g_nslots; ++n) {
            if (g_slots[n].ready == 1 && g_slots[n].list_index == i) {
                slot = n;
                break;
            }
        }
        std::snprintf(storage[i], sizeof(storage[i]), "%d\t%s\t%s\t%d\n", i, g_listed[i].name, g_listed[i].pci, slot);
        rows[i] = storage[i];
    }
    return vaim_pack_opencl_rows(lines, len, rows, count) == 0;
}

int finish_lines(char* lines, size_t len, int count) {
    if (!write_lines(lines, len)) {
        set_fail("OpenCL device list was truncated");
        return -1;
    }
    return count;
}

Slot* slot_at(int slot) {
    if (slot < 0 || slot >= g_nslots) {
        return nullptr;
    }
    return &g_slots[slot];
}

}  // namespace

namespace vaim_ocl {

char g_forced_platform[128] = {};
// -1 keeps VAIM_OPENCL_MODE. An empty VAIM_OPENCL_MODE measures each GPU.
// 0, 1, and 2 are single, lanes, and sparse for every GPU.
int g_mode_override = -1;
// -1 keeps VAIM_OPENCL_BENCH. 0 is off. 1 times the three kernels.
int g_bench_override = -1;
// 0 keeps VAIM_OPENCL_BATCH, else the automatic 131072 ceiling.
uint32_t g_batch_cap = 0;

void set_fail(const char* text) {
    std::lock_guard<std::mutex> lock(g_diag);
    if (!text) {
        g_fail[0] = 0;
        return;
    }
    std::snprintf(g_fail, sizeof(g_fail), "%s", text);
}

void set_fail_if_empty(const char* text) {
    if (!text) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_diag);
    if (g_fail[0] != 0) {
        return;
    }
    std::snprintf(g_fail, sizeof(g_fail), "%s", text);
}

void release_slot(Slot& s) {
    if (g.clReleaseMemObject) {
        if (s.block_mem) g.clReleaseMemObject(s.block_mem);
        if (s.key_mem) g.clReleaseMemObject(s.key_mem);
        if (s.scratch) g.clReleaseMemObject(s.scratch);
        if (s.tables) g.clReleaseMemObject(s.tables);
        if (s.hits) g.clReleaseMemObject(s.hits);
        if (s.limbs) g.clReleaseMemObject(s.limbs);
    }
    if (g.clReleaseKernel) {
        for (cl_kernel kernel : s.kernels) {
            if (kernel) {
                g.clReleaseKernel(kernel);
            }
        }
    }
    if (g.clReleaseProgram && s.program) g.clReleaseProgram(s.program);
    if (g.clReleaseCommandQueue && s.queue) g.clReleaseCommandQueue(s.queue);
    if (g.clReleaseContext && s.ctx) g.clReleaseContext(s.ctx);
    s.ready = 0;
    s.ctx = nullptr;
    s.queue = nullptr;
    s.program = nullptr;
    s.kernel = nullptr;
    for (cl_kernel& kernel : s.kernels) {
        kernel = nullptr;
    }
    s.kernel_pick = 1;
    for (int& ok : s.kernel_ok) {
        ok = 0;
    }
    s.device = nullptr;
    s.block_mem = nullptr;
    s.key_mem = nullptr;
    s.scratch = nullptr;
    s.tables = nullptr;
    s.hits = nullptr;
    s.limbs = nullptr;
    s.have_job = 0;
    s.local_ok = 0;
    s.local = 32;
    s.step = kInitialStep;
    s.scratch_n = 0;
    s.hash_logged = 0;
    s.list_index = 0;
    s.name[0] = 0;
    s.pci[0] = 0;
    s.platform[0] = 0;
    s.tune_set = 0;
    s.tune_measured = 0;
    s.tune_mode = -1;
    for (double& rate : s.tune_rates) {
        rate = 0;
    }
}

bool launch(Slot& s, uint64_t start_nonce, uint32_t count, uint32_t mode) {
    if (!s.kernel || !s.have_job || count == 0 || s.counter_at > 44 || s.scratch == nullptr) {
        return false;
    }
    if (count > s.scratch_n) {
        count = s.scratch_n;
    }
    if ((mode == 1 || mode == 2) && count > kLimbCap) {
        return false;
    }
    const uint32_t target_lo = static_cast<uint32_t>(s.target);
    const uint32_t target_hi = static_cast<uint32_t>(s.target >> 32);
    const uint32_t hit_cap = kHitCap;
    cl_uint arg = 0;
    if (!set_arg_mem(s.kernel, arg++, s.block_mem) || !set_arg_mem(s.kernel, arg++, s.key_mem) ||
        !set_arg_mem(s.kernel, arg++, s.scratch) || !set_arg_mem(s.kernel, arg++, s.tables) ||
        g.clSetKernelArg(s.kernel, arg++, sizeof(s.counter_at), &s.counter_at) != CL_SUCCESS ||
        g.clSetKernelArg(s.kernel, arg++, sizeof(target_lo), &target_lo) != CL_SUCCESS ||
        g.clSetKernelArg(s.kernel, arg++, sizeof(target_hi), &target_hi) != CL_SUCCESS ||
        g.clSetKernelArg(s.kernel, arg++, sizeof(start_nonce), &start_nonce) != CL_SUCCESS ||
        g.clSetKernelArg(s.kernel, arg++, sizeof(count), &count) != CL_SUCCESS ||
        g.clSetKernelArg(s.kernel, arg++, sizeof(mode), &mode) != CL_SUCCESS ||
        g.clSetKernelArg(s.kernel, arg++, sizeof(hit_cap), &hit_cap) != CL_SUCCESS ||
        !set_arg_mem(s.kernel, arg++, s.hits) || !set_arg_mem(s.kernel, arg++, s.limbs)) {
        set_fail("OpenCL argument setup failed");
        return false;
    }
    if (mode == 0) {
        const uint32_t zeros[2] = {0, 0};
        if (g.clEnqueueWriteBuffer(s.queue, s.hits, CL_TRUE, 0, sizeof(zeros), zeros, 0, nullptr, nullptr) !=
            CL_SUCCESS) {
            set_fail("OpenCL hit buffer write failed");
            return false;
        }
    }
    if (s.local_ok != 1 && !local_mem_covers(s.device, s.list_index)) {
        return false;
    }
    size_t local = s.local == 0 ? 1 : s.local;
    size_t global = count;
    if (local > 1) {
        global = ((static_cast<size_t>(count) + local - 1) / local) * local;
    }
    cl_int err = g.clEnqueueNDRangeKernel(s.queue, s.kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr);
    // Single may run one work-item wide. Lanes returns before hashing at
    // that size, and sparse requires 128. The kernel stays the one chosen
    // when the device was opened.
    if (err != CL_SUCCESS && s.kernel_pick == kKernelSingle && local != 1) {
        vaim_logf(VAIM_LOG_WARN, "gpu",
                  "OpenCL launch failed code=%d index=%d; falling back to local=1", int(err), s.list_index);
        local = 1;
        s.local = 1;
        s.locals[kKernelSingle] = 1;
        global = count;
        err = g.clEnqueueNDRangeKernel(s.queue, s.kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr);
    }
    if (err != CL_SUCCESS) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "OpenCL launch failed code=%d", int(err));
        set_fail(buf);
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL launch failed code=%d", int(err));
        return false;
    }
    return true;
}

bool upload_job(Slot& s, const uint8_t block[64], const uint8_t key[kKeyBytes], uint32_t counter_at,
                uint64_t target_limb) {
    if (!s.kernel || !s.block_mem || !s.key_mem || counter_at > 44) {
        return false;
    }
    if (g.clEnqueueWriteBuffer(s.queue, s.block_mem, CL_TRUE, 0, 64, block, 0, nullptr, nullptr) != CL_SUCCESS) {
        set_fail("OpenCL block upload failed");
        return false;
    }
    if (g.clEnqueueWriteBuffer(s.queue, s.key_mem, CL_TRUE, 0, kKeyBytes, key, 0, nullptr, nullptr) != CL_SUCCESS) {
        set_fail("OpenCL key upload failed");
        return false;
    }
    s.counter_at = counter_at;
    s.target = target_limb;
    s.have_job = 1;
    return true;
}

}  // namespace vaim_ocl

namespace {

// The list and open calls hold g_mu. These copy VaimGpuOpenOpts fields into
// the globals the list and open paths read.
void apply_platform(const char* name) {
    const char* text = (name != nullptr) ? name : "";
    if (std::strcmp(g_forced_platform, text) != 0) {
        std::snprintf(g_forced_platform, sizeof(g_forced_platform), "%s", text);
        g_listed_ready = false;
    }
}

void apply_mode(const char* name) {
    if (name == nullptr || name[0] == 0) {
        g_mode_override = -1;
        return;
    }
    const int named = kernel_named(name);
    if (named < 0) {
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL mode %s is unknown; using lanes", name);
        g_mode_override = kKernelLanes;
        return;
    }
    g_mode_override = named;
}

void apply_bench(int on) {
    if (on < 0) {
        g_bench_override = -1;
    } else {
        g_bench_override = on ? 1 : 0;
    }
}

void apply_batch(uint32_t nonces) {
    if (nonces == 0 || batch_allowed(nonces)) {
        g_batch_cap = nonces;
        return;
    }
    vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL batch %u is unknown; using %u", nonces, kMaxStep);
    g_batch_cap = 0;
}

}  // namespace

extern "C" {

void vaim_gpu_set_enabled(int on) {
    std::lock_guard<std::mutex> lock(g_mu);
    g_enable = on ? 1 : 0;
}

int vaim_gpu_tune_result(int slot, int* mode_out, double* rates, int rate_n, int* measured, char* platform,
                         size_t platform_len) {
    std::lock_guard<std::mutex> lock(g_mu);
    Slot* s = slot_at(slot);
    if (s == nullptr) {
        return 0;
    }
    std::lock_guard<std::mutex> slot_lock(s->mu);
    if (s->ready != 1 || s->tune_set != 1) {
        return 0;
    }
    if (mode_out != nullptr) {
        *mode_out = s->tune_mode;
    }
    if (rates != nullptr && rate_n > 0) {
        const int n = rate_n < kKernelCount ? rate_n : kKernelCount;
        for (int i = 0; i < n; ++i) {
            rates[i] = s->tune_rates[i];
        }
        for (int i = n; i < rate_n; ++i) {
            rates[i] = 0;
        }
    }
    if (measured != nullptr) {
        *measured = s->tune_measured;
    }
    if (platform != nullptr && platform_len > 0) {
        std::snprintf(platform, platform_len, "%s", s->platform);
    }
    return 1;
}

int vaim_gpu_check_message(char* out, size_t len) {
    std::lock_guard<std::mutex> lock(g_mu);
    return copy_fail(out, len);
}

int vaim_gpu_list(const char* platform, char* lines, size_t len) {
    std::lock_guard<std::mutex> lock(g_mu);
    apply_platform(platform);
    set_fail(nullptr);
    for (int i = 0; i < g_nslots; ++i) {
        std::lock_guard<std::mutex> slot_lock(g_slots[i].mu);
        release_slot(g_slots[i]);
    }
    g_nslots = 0;
    if (!probe_allowed()) {
        if (env_off() || g_enable == 0) {
            set_fail("OpenCL is off");
            vaim_logf(VAIM_LOG_INFO, "gpu", "GPU hashing is off");
        }
        return finish_lines(lines, len, 0);
    }
    list_gpus();
    return finish_lines(lines, len, g_listed_count);
}

int vaim_gpu_open(const VaimGpuOpenOpts* opts, const uint32_t* indexes, uint32_t count, char* lines,
                  size_t len) {
    std::lock_guard<std::mutex> lock(g_mu);
    const char* platform = nullptr;
    const char* mode = nullptr;
    int bench = -1;
    uint32_t batch = 0;
    const int32_t* device_modes = nullptr;
    uint32_t device_mode_count = 0;
    if (opts != nullptr) {
        platform = opts->platform;
        mode = opts->mode;
        bench = opts->bench;
        batch = opts->batch;
        device_modes = opts->device_modes;
        device_mode_count = opts->device_mode_count;
    }
    if (device_modes == nullptr) {
        device_mode_count = 0;
    }
    apply_platform(platform);
    apply_mode(mode);
    apply_bench(bench);
    apply_batch(batch);
    set_fail(nullptr);
    for (int i = 0; i < g_nslots; ++i) {
        std::lock_guard<std::mutex> slot_lock(g_slots[i].mu);
        release_slot(g_slots[i]);
    }
    g_nslots = 0;
    if (!probe_allowed()) {
        if (env_off() || g_enable == 0) {
            set_fail("OpenCL is off");
            vaim_logf(VAIM_LOG_INFO, "gpu", "GPU hashing is off");
        }
        return finish_lines(lines, len, 0);
    }
    if (!list_gpus()) {
        return finish_lines(lines, len, 0);
    }
    uint32_t wanted_buf[kMaxSlots];
    uint32_t wanted_n = 0;
    if (!indexes || count == 0) {
        const uint32_t listed = static_cast<uint32_t>(g_listed_count);
        const uint32_t limit = static_cast<uint32_t>(kMaxSlots);
        wanted_n = listed < limit ? listed : limit;
        for (uint32_t i = 0; i < wanted_n; ++i) {
            wanted_buf[i] = i;
        }
    } else {
        for (uint32_t i = 0; i < count && wanted_n < kMaxSlots; ++i) {
            const uint32_t index = indexes[i];
            bool seen = false;
            for (uint32_t j = 0; j < wanted_n; ++j) {
                if (wanted_buf[j] == index) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                wanted_buf[wanted_n++] = index;
            }
        }
    }
    bool saw_failure = false;
    for (uint32_t i = 0; i < wanted_n && g_nslots < kMaxSlots; ++i) {
        const uint32_t index = wanted_buf[i];
        if (index >= static_cast<uint32_t>(g_listed_count)) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "OpenCL device index=%u is not in the list", index);
            set_fail_if_empty(buf);
            vaim_logf(VAIM_LOG_WARN, "gpu", "%s; skipping it", buf);
            saw_failure = true;
            continue;
        }
        Slot& slot = g_slots[g_nslots];
        if (!open_device(slot, g_listed[index], static_cast<int>(index))) {
            saw_failure = true;
            continue;
        }
        if (!select_kernel(slot, device_modes, device_mode_count)) {
            saw_failure = true;
            release_slot(slot);
            continue;
        }
        // Automatic selection already timed the kernels. An explicit mode keeps the bench.
        if (slot.tune_set != 1) {
            bench_kernels(slot);
        }
        slot.ready = 1;
        g_nslots += 1;
    }
    if (g_nslots == 0 && (saw_failure || g_listed_count > 0)) {
        set_fail_if_empty("no device passed the limb check");
    }
    return finish_lines(lines, len, g_nslots);
}

int vaim_gpu_set_job(int slot, const uint8_t block[64], const uint8_t key[VAIM_KEY_BYTES], uint32_t counter_at,
                     uint64_t target_limb) {
    Slot* s = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        s = slot_at(slot);
    }
    if (!s || !block || !key) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(s->mu);
    if (s->ready != 1) {
        return 0;
    }
    return upload_job(*s, block, key, counter_at, target_limb) ? 1 : 0;
}

uint32_t vaim_gpu_step(int slot) {
    Slot* s = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        s = slot_at(slot);
    }
    if (!s) {
        return 0;
    }
    std::lock_guard<std::mutex> slot_lock(s->mu);
    if (s->ready != 1) {
        return 0;
    }
    return s->step;
}

int vaim_gpu_batch(int slot, uint64_t start_nonce, uint32_t count, void (*on_share)(uint32_t, void*), void* share_user,
                   int (*stop)(void*), void* stop_user, uint32_t* done_out, uint32_t* shares_out) {
    if (done_out) {
        *done_out = 0;
    }
    if (shares_out) {
        *shares_out = 0;
    }
    Slot* s = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        s = slot_at(slot);
    }
    if (!s) {
        return 0;
    }
    uint32_t nonces[kHitCap];
    uint32_t shares = 0;
    {
        std::unique_lock<std::mutex> lock(s->mu);
        if (s->ready != 1 || !s->have_job) {
            return 0;
        }
        if (stop) {
            lock.unlock();
            const int halted = stop(stop_user);
            lock.lock();
            if (s->ready != 1 || !s->have_job) {
                return 0;
            }
            if (halted) {
                return 1;
            }
        }
        if (count == 0) {
            return 1;
        }
        if (count > s->scratch_n) {
            count = s->scratch_n;
        }
        const auto started = std::chrono::steady_clock::now();
        if (!launch(*s, start_nonce, count, 0)) {
            s->ready = -1;
            return 0;
        }
        uint32_t header[2] = {};
        if (g.clEnqueueReadBuffer(s->queue, s->hits, CL_TRUE, 0, sizeof(header), header, 0, nullptr, nullptr) !=
            CL_SUCCESS) {
            set_fail("OpenCL hit read failed");
            s->ready = -1;
            return 0;
        }
        uint32_t n = header[0];
        if (n > kHitCap) {
            n = kHitCap;
        }
        if (n > 0) {
            if (g.clEnqueueReadBuffer(s->queue, s->hits, CL_TRUE, 2u * sizeof(uint32_t), n * sizeof(uint32_t), nonces,
                                      0, nullptr, nullptr) != CL_SUCCESS) {
                set_fail("OpenCL hit read failed");
                s->ready = -1;
                return 0;
            }
            if (header[1]) {
                vaim_logf(VAIM_LOG_WARN, "gpu", "GPU hit buffer filled; some matching nonces were not recorded");
            }
            shares = n;
        }
        const auto elapsed = std::chrono::steady_clock::now() - started;
        const double launch_ms = std::chrono::duration<double, std::milli>(elapsed).count();
        const uint32_t launched = s->step;
        tune(*s, count, launch_ms);
        note_hash_step(*s, launched, count, launch_ms);
        if (done_out) {
            *done_out = count;
        }
        if (shares_out) {
            *shares_out = shares;
        }
    }
    if (on_share) {
        for (uint32_t i = 0; i < shares; ++i) {
            on_share(nonces[i], share_user);
        }
    }
    return 1;
}

}  // extern "C"
