// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
// Thin C interface around the VerusHash hasher.
// Every nonce runs VerusHash 2.3: carryless multiply with the four-lane mix,
// then the keyed Haraka. This path does not launch OpenCL. The GPU hash
// uploads the prepared buffer and key from here and runs the same steps
// on the device.

#include "hash_abi.h"
#include "verus_hash.h"
#include "cpu_stock.h"
#include "cpu_lanes.h"
#include "vaim_lanes_tune.h"
#include "vaim_log.h"
#if VAIM_HAS_AES
#include "cpu_single.h"
#if defined(__aarch64__)
#include "cpu_single_a53.h"
#include "cpu_single_a72.h"
#endif
using VaimSingleBatchFn = uint32_t (*)(const VaimSingleJob*);
using VaimSingleAcceptFn = int (*)(const VaimSingleJob*);
#else
using VaimSingleBatchFn = uint32_t (*)(const void*);
using VaimSingleAcceptFn = int (*)(const void*);
#endif

// Rust Shape in src/hash.rs uses these values.
enum VaimCpuShape {
    VAIM_CPU_STOCK = 0,
    VAIM_CPU_LANES = 1,
    VAIM_CPU_SINGLE = 2
};

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <cstring>
#include <mutex>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

// Wall-clock stamp for the first log line. Elapsed time stays in Rust.
extern "C" int vaim_local_stamp(char* buf, size_t len) {
    if (!buf || len < 20) {
        return 0;
    }
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    if (localtime_s(&tm, &now) != 0) {
        return 0;
    }
#else
    if (localtime_r(&now, &tm) == nullptr) {
        return 0;
    }
#endif
    const size_t n = std::strftime(buf, len, "%Y-%m-%d %H:%M:%S %Z", &tm);
    return n == 0 ? 0 : 1;
}

// The spec header maps posix_memalign to _aligned_malloc on Windows.
// That memory has to be released with _aligned_free.
static void aligned_free(void* ptr) {
    if (!ptr) {
        return;
    }
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

// Set on the constructing thread before vaim_hasher_new. The clhash function
// pointer is chosen in the constructor, so this has to be visible then.
static thread_local int g_construct_portable = 0;
// ForceCPUVerusOptimized is process-wide. Construction takes this lock so one
// thread's portable hasher does not flip the flag under another constructor.
static std::mutex g_construct_mu;

// CVerusHashV2 contains an alignas(32) buffer. C++14 `new` only aligns to
// 16 bytes, and the hasher stores that buffer with aligned AVX moves.
static CVerusHashV2* create_hasher() {
    std::lock_guard<std::mutex> lock(g_construct_mu);
    // Restores the AES clhash choice after a portable constructor. Destroyed
    // before the lock, so the flag is back before another thread enters.
    struct RestoreOpt {
        bool armed;
        ~RestoreOpt() {
            if (armed) {
                ForceCPUVerusOptimized(true);
            }
        }
    } restore{false};
#if VAIM_HAS_AES
    if (g_construct_portable && IsCPUVerusOptimized()) {
        ForceCPUVerusOptimized(false);
        restore.armed = true;
    }
#else
    (void)restore;
#endif
    void* mem = nullptr;
    if (posix_memalign(&mem, alignof(CVerusHashV2), sizeof(CVerusHashV2)) != 0) {
        return nullptr;
    }
    try {
        CVerusHashV2* hasher = new (mem) CVerusHashV2(SOLUTION_VERUSHHASH_V2_3);
        // The spec constructor allocates the descriptor with posix_memalign and
        // does not run its constructor. A garbage seed can skip the first keygen.
        if (verusclhash_descr* desc = hasher->vclh.gethasherdescription()) {
            desc->seed.SetNull();
        }
        return hasher;
    } catch (...) {
        vaim_logf(VAIM_LOG_WARN, "hash", "Hasher construction failed");
        aligned_free(mem);
        return nullptr;
    }
}

static void destroy_hasher(CVerusHashV2* hasher) {
    if (!hasher) {
        return;
    }
    hasher->~CVerusHashV2();
    aligned_free(hasher);
}

struct VaimHasher {
    CVerusHashV2* vh;
    __m128i fill1;
    __m128i shuf2;
    unsigned char ch;
    u128* hashKey;
    __m128i** pMoveScratch;
    // CurBuffer as prepare left it, before any nonce is written.
    unsigned char base[64];
    uint32_t ofs;
    uint32_t counter_at;
    // Several nonces at once on the AES path. Null until the first batch
    // that can use it. lanes_off sticks after an allocation failure.
    VaimLanes* lanes;
    int lanes_off;
    // 1 when every lane slot holds a clean copy of hashKey. A new job, a new
    // lanes object, or a mode change clears it. One-nonce hashing restores
    // hashKey and leaves the slots clean, so it does not clear this.
    int lanes_key_loaded;
    // 0 asks for the process-wide width. 8..VAIM_LANES_MAX is this worker's
    // share of the cache it is pinned to.
    int lanes_width;
    // Which walk the next batch runs. Lanes is the default. Stock runs the
    // vendored groups. Single runs one nonce through single_batch.
    int shape;
    // Lane state for stock groups. Null until the first stock batch that can
    // use it. stock_lanes_off sticks after an allocation failure.
    verus_mine_lanes* stock_lanes;
    int stock_lanes_off;
    // 1 selects the portable clhash and the portable keyed Haraka. The final
    // digest still keeps only bytes 24..31, matching the AES share limb.
    int portable;
#if VAIM_HAS_AES
    // Batch for the single shape. Null until that mode is set. The batch
    // calls it. It does not pick a kernel.
    VaimSingleBatchFn single_batch;
#endif
    std::atomic<int32_t> stop;

    VaimHasher()
        : vh(nullptr),
          fill1(_mm_setzero_si128()),
          shuf2(_mm_setzero_si128()),
          ch(0),
          hashKey(nullptr),
          pMoveScratch(nullptr),
          base{},
          ofs(0),
          counter_at(36),
          lanes(nullptr),
          lanes_off(0),
          lanes_key_loaded(0),
          lanes_width(0),
          shape(VAIM_CPU_LANES),
          stock_lanes(nullptr),
          stock_lanes_off(0),
          portable(0),
#if VAIM_HAS_AES
          single_batch(nullptr),
#endif
          stop(0) {}
};

static void refresh_key(VaimHasher* h) {
    for (int i = 0; i < 64; ++i) {
        _mm_store_si128(h->pMoveScratch[i], *(h->pMoveScratch[i] + h->ofs));
    }
}

static void write_counter(VaimHasher* h, uint32_t counter) {
    unsigned char* cur = h->vh->CurBuffer();
    std::memcpy(cur + h->counter_at, &counter, sizeof(counter));
}

// Carryless multiply for one nonce. The key is left mutated; the caller
// runs the keyed Haraka and then refresh_key, or refreshes immediately
// when only the intermediate is needed.
static uint64_t clhash_nonce(VaimHasher* h, uint32_t counter) {
    unsigned char* cur = h->vh->CurBuffer();
    write_counter(h, counter);
    _mm_store_si128(reinterpret_cast<u128*>(cur + 48), h->fill1);
    cur[47] = h->ch;
    return h->vh->vclh.verusclhashfunction(
        h->hashKey, cur, h->vh->vclh.keyMask, h->pMoveScratch);
}

#if !VAIM_HAS_AES
// Low 8 bytes rotated left by one, then duplicated. That is the SSSE3
// shuffle used when the AES objects are compiled.
static void store_intermediate(unsigned char* dest, uint64_t intermediate) {
    unsigned char raw[8];
    std::memcpy(raw, &intermediate, sizeof(raw));
    unsigned char rot[8];
    for (int i = 0; i < 7; ++i) {
        rot[i] = raw[i + 1];
    }
    rot[7] = raw[0];
    std::memcpy(dest, rot, sizeof(rot));
    std::memcpy(dest + 8, rot, sizeof(rot));
}
#endif

static void full_hash(VaimHasher* h, uint32_t counter, unsigned char out[32]) {
    // Full carryless multiply, then the keyed Haraka. The share test reads
    // bytes 24..31. The AES final stores only that limb. The portable final
    // writes all four truncated lanes, and the extra lanes are dropped.
    unsigned char* cur = h->vh->CurBuffer();
    std::memset(out, 0, 32);
    const uint64_t intermediate = clhash_nonce(h, counter);
#if VAIM_HAS_AES
    _mm_store_si128(
        reinterpret_cast<u128*>(cur + 48),
        _mm_shuffle_epi8(_mm_loadl_epi64(reinterpret_cast<const u128*>(&intermediate)), h->shuf2));
#else
    store_intermediate(cur + 48, intermediate);
#endif
    cur[47] = static_cast<unsigned char>(intermediate);
    const u128* rc = h->hashKey + (intermediate & 511u);
#if VAIM_HAS_AES
    if (!h->portable) {
        (*CVerusHashV2::haraka512KeyedFunction)(out, cur, rc);
        refresh_key(h);
        return;
    }
#endif
    alignas(16) unsigned char wide[32];
    haraka512_port_keyed(wide, cur, rc);
    std::memcpy(out + 24, wide + 24, 8);
    refresh_key(h);
}

#if !VAIM_HAS_LANES
int vaim_lanes_width(void) {
    return 0;
}
VaimLanes* vaim_lanes_create(int) {
    return nullptr;
}
void vaim_lanes_destroy(VaimLanes*) {}
int vaim_lanes_capacity(const VaimLanes*) {
    return 0;
}
void vaim_lanes_load(VaimLanes*, const void*) {}
int vaim_lanes_run(VaimLanes*, const VaimLanesIn*) { return 0; }
#endif

#if VAIM_HAS_AES
extern "C" void haraka512_keyed_hi64(unsigned char* out, const unsigned char* in, const u128* rc);

static void fill_single_job(VaimHasher* h, VaimSingleJob* job, uint64_t first, uint32_t count,
                            uint64_t target_limb, vaim_single_share_fn on_share, void* user,
                            uint32_t* shares) {
    job->base = h->base;
    job->fill1 = reinterpret_cast<const unsigned char*>(&h->fill1);
    job->shuf2 = reinterpret_cast<const unsigned char*>(&h->shuf2);
    job->ch = h->ch;
    job->counter_at = h->counter_at;
    job->hash_key = h->hashKey;
    job->move_scratch = h->pMoveScratch;
    job->ofs = h->ofs;
    job->key_mask = h->vh->vclh.keyMask;
    job->first = first;
    job->count = count;
    job->target_limb = target_limb;
    job->stop = &h->stop;
    job->on_share = on_share;
    job->user = user;
    job->shares = shares;
}
#endif

extern "C" {

void vaim_hash_init(void) {
#if VAIM_HAS_AES
    load_constants();
    CVerusHashV2::init();
    // Same keyed final as haraka512_keyed. Skip the lanes the share test ignores.
    if (IsCPUVerusOptimized()) {
        CVerusHashV2::haraka512KeyedFunction = haraka512_keyed_hi64;
    }
#else
    // Portable constants only. The AES load and the hi64 final are not linked.
    CVerusHashV2::init();
#endif
}

void vaim_hash_set_portable(int on) {
    g_construct_portable = on ? 1 : 0;
}

int vaim_cpu_optimized(void) {
    return IsCPUVerusOptimized() ? 1 : 0;
}

VaimHasher* vaim_hasher_new(void) {
    VaimHasher* h = new (std::nothrow) VaimHasher();
    if (!h) {
        return nullptr;
    }
    h->portable = g_construct_portable ? 1 : 0;
    h->vh = create_hasher();
    if (!h->vh) {
        delete h;
        return nullptr;
    }
    return h;
}

void vaim_hasher_set_counter_at(VaimHasher* h, uint32_t offset) {
    if (h && offset + sizeof(uint32_t) <= 48) {
        h->counter_at = offset;
        // A nonce left at the previous offset would still be in CurBuffer.
        // The GPU hashes the prepared template, so put that template back.
        // prepare() replaces both on the next job.
        if (h->vh) {
            std::memcpy(h->vh->CurBuffer(), h->base, 64);
        }
    }
}

void vaim_hasher_free(VaimHasher* h) {
    if (!h) {
        return;
    }
    vaim_lanes_destroy(h->lanes);
#if VAIM_HAS_AES
    vaim_stock_lanes_free(h->stock_lanes);
#endif
    destroy_hasher(h->vh);
    delete h;
}

void vaim_hasher_set_stop(VaimHasher* h, int32_t stop) {
    if (h) {
        h->stop.store(stop, std::memory_order_relaxed);
    }
}

int vaim_hasher_prepare(VaimHasher* h, const uint8_t* block, size_t len) {
    if (!h) {
        return 0;
    }
    // A failed prepare can still replace hashKey. Drop the loaded mark
    // before any of those paths return.
    h->lanes_key_loaded = 0;
    if (!h->vh || !block) {
        return 0;
    }
    try {
        h->vh->Reset();
        h->vh->Write(block, len);

        unsigned char* cur = h->vh->CurBuffer();
#if VAIM_HAS_AES
        const __m128i shuf1 = _mm_setr_epi8(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0);
        h->fill1 = _mm_shuffle_epi8(_mm_load_si128(reinterpret_cast<const u128*>(cur)), shuf1);
        h->shuf2 = _mm_setr_epi8(1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0);
#else
        unsigned char* fill = reinterpret_cast<unsigned char*>(&h->fill1);
        std::memcpy(fill, cur + 1, 15);
        fill[15] = cur[0];
        static const unsigned char shuf2_bytes[16] = {1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0};
        std::memcpy(&h->shuf2, shuf2_bytes, sizeof(shuf2_bytes));
#endif
        h->ch = cur[0];
        h->hashKey = reinterpret_cast<u128*>(h->vh->GenNewCLKey(cur));
        if (!h->hashKey) {
            return 0;
        }

        verusclhash_descr* desc = reinterpret_cast<verusclhash_descr*>(h->vh->vclh.gethasherdescription());
        const uint32_t keysize = desc->keySizeInBytes;
        unsigned char* refresh = reinterpret_cast<unsigned char*>(h->hashKey) + keysize;
        h->pMoveScratch = h->vh->vclh.getpmovescratch(refresh);
        h->ofs = keysize >> 4;
        std::memcpy(h->base, cur, 64);
        return 1;
    } catch (...) {
        vaim_logf(VAIM_LOG_WARN, "hash", "Hash prepare failed");
        return 0;
    }
}

void vaim_hasher_hash_one(VaimHasher* h, uint32_t nonce, uint8_t out[32]) {
    if (!out) {
        return;
    }
    if (!h || !h->vh || !h->hashKey) {
        std::memset(out, 0, 32);
        return;
    }
    alignas(16) unsigned char result[32];
    full_hash(h, nonce, result);
    std::memcpy(out, result, 32);
}

// The 64-bit value the keyed Haraka is mixed from. Restores the key.
uint64_t vaim_hasher_intermediate(VaimHasher* h, uint32_t nonce) {
    if (!h || !h->vh || !h->hashKey) {
        return 0;
    }
    const uint64_t intermediate = clhash_nonce(h, nonce);
    refresh_key(h);
    return intermediate;
}

// Pristine key and the 64-byte clhash template (fill bytes already applied).
// The GPU writes each nonce into this template. VAIM_KEY_BYTES is VERUSKEYSIZE
// after the hasher's alignment rounding.
int vaim_hasher_export_job(const VaimHasher* h, uint8_t block[64], uint8_t key[VAIM_KEY_BYTES],
                           uint32_t* counter_at) {
    if (!h || !h->vh || !h->hashKey || !block || !key) {
        return 0;
    }
    std::memcpy(block, h->base, 64);
    std::memcpy(block + 48, &h->fill1, 16);
    block[47] = h->ch;
    std::memcpy(key, h->hashKey, VAIM_KEY_BYTES);
    if (counter_at) {
        *counter_at = h->counter_at;
    }
    return 1;
}

// `hash` is the 32-byte digest just written, in hasher order. The callback
// must copy it before it returns. Do not hash again from inside the callback.
typedef void (*vaim_share_fn)(uint32_t nonce, const uint8_t hash[32], void* user);

static void note_share(uint64_t target_limb, uint32_t nonce, const unsigned char result[32],
                       vaim_share_fn on_share, void* user, uint32_t* shares) {
    uint64_t limb = 0;
    std::memcpy(&limb, result + 24, sizeof(limb));
    if (target_limb > limb) {
        (*shares)++;
        if (on_share) {
            on_share(nonce, result, user);
        }
    }
}

#if VAIM_HAS_AES
// The lanes scan and the single path match the one-nonce loop only for the
// standard key (VAIM_KEY_BYTES).
static bool standard_lanes_key(const VaimHasher* h) {
    if (!h->vh || !h->hashKey) {
        return false;
    }
    const verusclhash_descr* desc = h->vh->vclh.gethasherdescription();
    if (!desc || desc->keySizeInBytes != static_cast<uint32_t>(VERUSKEYSIZE)) {
        return false;
    }
    if ((h->vh->vclh.keyMask >> 4) != 511u || h->ofs != (static_cast<uint32_t>(VERUSKEYSIZE) >> 4)) {
        return false;
    }
    return true;
}
#endif

static VaimLanes* ensure_lanes(VaimHasher* h) {
    if (h->shape != VAIM_CPU_LANES || h->portable) {
        return nullptr;
    }
#if !VAIM_HAS_LANES
    return nullptr;
#else
    if (h->lanes) {
        return h->lanes;
    }
    if (h->lanes_off || !IsCPUVerusOptimized() || !standard_lanes_key(h)) {
        return nullptr;
    }
    const int width = h->lanes_width > 0 ? h->lanes_width : vaim_lanes_width();
    h->lanes = vaim_lanes_create(width);
    if (!h->lanes) {
        h->lanes_off = 1;
        return nullptr;
    }
    h->lanes_key_loaded = 0;
    // Rust already logged a per-worker width. The process-wide line stays
    // for the solver and a worker whose cache size was unknown.
    if (h->lanes_width <= 0) {
        static std::atomic<int> logged{0};
        if (logged.exchange(1, std::memory_order_relaxed) == 0) {
            vaim_logf(
                VAIM_LOG_INFO, "hash", "CPU lanes width %d", vaim_lanes_capacity(h->lanes));
        }
    }
    return h->lanes;
#endif
}

// Stock groups on the AES path. Null for portable, without the AES clhasher,
// and after an allocation failure.
static verus_mine_lanes* ensure_stock_lanes(VaimHasher* h) {
    if (h->shape != VAIM_CPU_STOCK || h->portable) {
        return nullptr;
    }
#if !VAIM_HAS_AES
    return nullptr;
#else
    if (h->stock_lanes) {
        return h->stock_lanes;
    }
    if (h->stock_lanes_off || !IsCPUVerusOptimized()) {
        return nullptr;
    }
    const verusclhash_descr* desc = h->vh->vclh.gethasherdescription();
    if (!desc) {
        return nullptr;
    }
    h->stock_lanes = vaim_stock_lanes_new(desc->keySizeInBytes);
    if (!h->stock_lanes) {
        h->stock_lanes_off = 1;
    }
    return h->stock_lanes;
#endif
}

// Ignored when the lanes batch already exists, or when width is outside 8..64.
// Zero leaves detection to vaim_lanes_width.
void vaim_hasher_set_lanes_width(VaimHasher* h, int width) {
    if (!h || h->lanes) {
        return;
    }
    if (width < 8 || width > VAIM_LANES_MAX) {
        return;
    }
    h->lanes_width = width;
}

// Names the walk for the next batch. Call this before the first batch.
// A lanes batch already built stays allocated until the hasher is freed,
// and later batches skip it while another shape is set. A null single
// function is the shared walk. Single without the AES objects runs stock.
void vaim_hasher_set_mode(VaimHasher* h, int shape, VaimSingleBatchFn batch) {
    if (!h) {
        return;
    }
    if (shape != VAIM_CPU_STOCK && shape != VAIM_CPU_LANES && shape != VAIM_CPU_SINGLE) {
        shape = VAIM_CPU_LANES;
    }
#if !VAIM_HAS_AES
    if (shape == VAIM_CPU_SINGLE) {
        shape = VAIM_CPU_STOCK;
    }
    (void)batch;
#endif
    h->shape = shape;
#if VAIM_HAS_AES
    if (shape == VAIM_CPU_SINGLE) {
        h->single_batch = batch ? batch : vaim_single_batch;
    } else {
        h->single_batch = nullptr;
    }
#endif
    // Stock groups and the single path use hashKey too. The next lanes
    // batch copies it again.
    h->lanes_key_loaded = 0;
}

// 1 when the prepared key matches the shared walk through `accept`.
// 0 when the kernel is absent or the check fails. The mismatch line is
// logged by the kernel.
int vaim_hasher_check_single(VaimHasher* h, VaimSingleAcceptFn accept) {
#if VAIM_HAS_AES
    if (!accept || !h || !h->vh || !h->hashKey || h->portable || !IsCPUVerusOptimized() || !standard_lanes_key(h)) {
        return 0;
    }
    VaimSingleJob job{};
    fill_single_job(h, &job, 0, 2, 0, nullptr, nullptr, nullptr);
    return accept(&job);
#else
    (void)h;
    (void)accept;
    return 0;
#endif
}

// 1 when the next single batch can use the AES path. Does not change mode.
int vaim_hasher_single_ready(VaimHasher* h) {
    if (!h || h->portable) {
        return 0;
    }
#if !VAIM_HAS_AES
    return 0;
#else
    if (!IsCPUVerusOptimized() || !standard_lanes_key(h)) {
        return 0;
    }
    return 1;
#endif
}

// 1 when this hasher will run a lanes batch. 0 when the next batch is the
// one-nonce path.
int vaim_hasher_lanes_ready(VaimHasher* h) {
    if (!h) {
        return 0;
    }
    return ensure_lanes(h) ? 1 : 0;
}

// One stock group: the stock lanes width, or fewer at the end of the range.
// Returns how many nonces it hashed. 0 sends the caller to the one-nonce path.
static uint32_t stock_group(VaimHasher* h, verus_mine_lanes* stock_lanes, uint64_t first, uint32_t left,
                        uint64_t target_limb, vaim_share_fn on_share, void* user, uint32_t* shares) {
#if !VAIM_HAS_AES
    (void)h;
    (void)stock_lanes;
    (void)first;
    (void)left;
    (void)target_limb;
    (void)on_share;
    (void)user;
    (void)shares;
    return 0;
#else
    alignas(16) unsigned char group[64][32];
    const uint32_t width = vaim_stock_lanes_width();
    if (width > 64) {
        return 0;
    }
    const uint32_t n = width < left ? width : left;
    vaim_stock_job job;
    job.base = h->base;
    job.fill1 = reinterpret_cast<const unsigned char*>(&h->fill1);
    job.seed = h->vh->vclh.gethasherdescription()->seed.begin();
    job.keyed = CVerusHashV2::haraka512KeyedFunction;
    job.counterAt = h->counter_at;
    job.ch = h->ch;
    if (!vaim_stock_lanes_hash(stock_lanes, h->vh->vclh, h->hashKey, job, static_cast<uint32_t>(first), n, group)) {
        return 0;
    }
    for (uint32_t j = 0; j < n; ++j) {
        note_share(target_limb, static_cast<uint32_t>(first + j), group[j], on_share, user, shares);
    }
    return n;
#endif
}

// Hash `count` nonces starting at `start_nonce`. Returns how many hashes ran.
// A share is reported when the top 64-bit limb of the target is greater than
// the top limb of the digest, which is the miner's partial difficulty check.
uint32_t vaim_hasher_batch(VaimHasher* h, uint64_t start_nonce, uint32_t count,
                             const uint8_t target[32], vaim_share_fn on_share, void* user,
                             uint32_t* shares_out) {
    if (shares_out) {
        *shares_out = 0;
    }
    if (!h || !h->vh || !h->hashKey || !target) {
        return 0;
    }
    alignas(8) uint64_t target_limbs[4];
    std::memcpy(target_limbs, target, 32);

#if VAIM_HAS_AES
    if (h->shape == VAIM_CPU_SINGLE && !h->portable && IsCPUVerusOptimized() && standard_lanes_key(h)) {
        if (h->stop.load(std::memory_order_relaxed)) {
            return 0;
        }
        uint32_t shares = 0;
        VaimSingleJob job{};
        fill_single_job(h, &job, start_nonce, count, target_limbs[3], on_share, user, &shares);
        VaimSingleBatchFn batch = h->single_batch ? h->single_batch : vaim_single_batch;
        const uint32_t ran = batch(&job);
        if (shares_out) {
            *shares_out = shares;
        }
        return ran;
    }
#endif

    VaimLanes* lanes = ensure_lanes(h);
    if (lanes && !h->lanes_key_loaded) {
        vaim_lanes_load(lanes, h->hashKey);
        h->lanes_key_loaded = 1;
    }
    verus_mine_lanes* stock_lanes = lanes ? nullptr : ensure_stock_lanes(h);

    uint32_t shares = 0;
    uint32_t i = 0;
    alignas(16) unsigned char group[VAIM_LANES_MAX][32];
    while (i < count) {
        if (lanes) {
            uint32_t n = static_cast<uint32_t>(vaim_lanes_capacity(lanes));
            if (n > count - i) {
                n = count - i;
            }
            if (n > VAIM_LANES_MAX) {
                n = VAIM_LANES_MAX;
            }
            if (n == 0) {
                break;
            }
            VaimLanesIn in;
            in.pristine = h->hashKey + h->ofs;
            in.base = h->base;
            in.fill1 = reinterpret_cast<const unsigned char*>(&h->fill1);
            in.shuf2 = reinterpret_cast<const unsigned char*>(&h->shuf2);
            in.ch = h->ch;
            in.counter_at = h->counter_at;
            in.first = static_cast<uint32_t>(start_nonce + i);
            in.count = static_cast<int>(n);
            in.out = group;
            if (vaim_lanes_run(lanes, &in) == 0) {
                // The group was not written. Do not read it.
                const uint32_t nonce = static_cast<uint32_t>(start_nonce + i);
                alignas(16) unsigned char result[32];
                full_hash(h, nonce, result);
                note_share(target_limbs[3], nonce, result, on_share, user, &shares);
                i++;
            } else {
                for (uint32_t j = 0; j < n; ++j) {
                    const uint32_t nonce = static_cast<uint32_t>(start_nonce + i + j);
                    note_share(target_limbs[3], nonce, group[j], on_share, user, &shares);
                }
                i += n;
            }
        } else {
            const uint32_t ran =
                stock_lanes ? stock_group(h, stock_lanes, start_nonce + i, count - i, target_limbs[3], on_share, user, &shares)
                            : 0;
            if (ran) {
                i += ran;
            } else {
                const uint32_t nonce = static_cast<uint32_t>(start_nonce + i);
                alignas(16) unsigned char result[32];
                full_hash(h, nonce, result);
                note_share(target_limbs[3], nonce, result, on_share, user, &shares);
                i++;
            }
        }
        if (h->stop.load(std::memory_order_relaxed)) {
            break;
        }
    }

    if (shares_out) {
        *shares_out = shares;
    }
    return i;
}

}  // extern "C"
