// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 hellcatz
//
// Derived from the lane setup and group walk of mine_verus_v2_lanes in
// VerusCoin verus_clhash.cpp, dev commit
// 09f8bfa13d9ecc22133b29537c576e8c30af8a18. The original file remains
// under native/crypto/ and keeps its own copyright notice.
//
// Changes from that walk: the job template is vaim's, the lane storage is
// owned by the caller, and every digest is returned.

#include "cpu_stock.h"
#include "crypto/verus_clhash.cpp"

#if defined(__linux__) && defined(__x86_64__)
#include <sys/mman.h>
#endif

uint32_t vaim_stock_lanes_width()
{
    return VERUS_MINE_LANES;
}

verus_mine_lanes *vaim_stock_lanes_new(uint64_t keySize)
{
    void *buffer = nullptr;
    const size_t bytes = sizeof(verus_mine_lanes) + VERUS_MINE_LANES * lanekeybytes(keySize);
#if defined(__linux__) && defined(__x86_64__)
    if (posix_memalign(&buffer, 2u * 1024u * 1024u, bytes) != 0)
    {
        buffer = nullptr;
        if (posix_memalign(&buffer, 64, bytes) != 0)
        {
            return nullptr;
        }
    }
    else
    {
        // Transparent hugepages are optional. Keep the aligned buffer either way.
        (void)madvise(buffer, bytes, MADV_HUGEPAGE);
    }
#else
    if (posix_memalign(&buffer, 64, bytes))
    {
        return nullptr;
    }
#endif
    verus_mine_lanes *lanes = static_cast<verus_mine_lanes *>(buffer);
    lanes->keySize = keySize;
    lanes->keyedLanes = 0;
    return lanes;
}

void vaim_stock_lanes_free(verus_mine_lanes *lanes)
{
    if (!lanes)
    {
        return;
    }
#if defined(_WIN32)
    _aligned_free(lanes);
#else
    std::free(lanes);
#endif
}

static inline __attribute__((always_inline)) void stocklanegroup(const verusclhasher &vclh, verus_mine_lanes *lanes, const u128 *hashKey, const vaim_stock_job &job, uint32_t first, uint32_t groupLanes, unsigned char (*out)[32], bool v2_3)
{
    const uint64_t keySize = lanes->keySize;
    const uint64_t keyMask = vclh.keyMask >> 4;
    const uint64_t laneKeyBytes = lanekeybytes(keySize);
    unsigned char *laneKeys = reinterpret_cast<unsigned char *>(lanes) + sizeof(verus_mine_lanes);

    if (!lanes->keyedLanes || memcmp(lanes->seed, job.seed, sizeof(lanes->seed)) != 0)
    {
        memcpy(lanes->seed, job.seed, sizeof(lanes->seed));
        lanes->keyedLanes = 0;
    }

    const __m128i fill1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(job.fill1));
    const __m128i shuf2 = _mm_setr_epi8(1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0);
    const __m128i firstAcc = _mm_load_si128(hashKey + (keyMask + 2));
    const unsigned char firstClass = mineclass(_mm_cvtsi128_si64(firstAcc));

    for (; lanes->keyedLanes < groupLanes; lanes->keyedLanes++)
    {
        memcpy(laneKeys + lanes->keyedLanes * laneKeyBytes, hashKey, keySize);
    }

    for (uint32_t lane = 0; lane < VERUS_MINE_LANES; lane++)
    {
        lanes->nextClass[lane] = lane < groupLanes ? firstClass : static_cast<unsigned char>(VERUS_MINE_IDLE);
        lanes->laneKey[lane] = laneKeys + lane * laneKeyBytes;
    }

    for (uint32_t lane = 0; lane < groupLanes; lane++)
    {
        unsigned char *buf = lanes->buf[lane];
        const uint32_t counter = first + lane;
        memcpy(buf, job.base, 64);
        memcpy(buf + job.counterAt, &counter, sizeof(counter));
        buf[32 + 15] = job.ch;
        _mm_store_si128(reinterpret_cast<__m128i *>(buf + 32 + 16), fill1);

        const __m128i *block = reinterpret_cast<const __m128i *>(buf);
        const __m128i pbuf[4] = {_mm_xor_si128(block[0], block[2]), _mm_xor_si128(block[1], block[3]), block[2], block[3]};
        for (int i = 0; i < 4; i++)
        {
            verus_lane_operands &operands = lanes->operands[lane][i];
            operands.buf = pbuf[i];
            operands.pairBuf = pbuf[i ^ 1];
            operands.mixFirst = _mm_xor_si128(pbuf[i], pbuf[i ^ 3]);
            operands.mixSecond = _mm_xor_si128(_mm_xor_si128(pbuf[i ^ 1], pbuf[i ^ 2]), pbuf[i]);
        }
        _mm_store_si128(lanes->acc + lane, firstAcc);
    }

    for (uint32_t round = 0; round < VERUS_MINE_ROUNDS; round++)
    {
        uint64_t pending[VERUS_MINE_CLASSES];
#if defined(__aarch64__)
        laneclasses(lanes->nextClass, pending);
#else
        for (int i = 0; i < VERUS_MINE_CLASSES; i++)
        {
            pending[i] = classlanes(lanes->nextClass, i);
        }
#endif
        minelaneclass<minecase00>(lanes, pending[0], round, keyMask, v2_3);
        minelaneclass<minecase04>(lanes, pending[1], round, keyMask, v2_3);
        minelaneclass<minecase08>(lanes, pending[2], round, keyMask, v2_3);
        minelaneclass<minecase0c>(lanes, pending[3], round, keyMask, v2_3);
        minelaneclass<minecase10>(lanes, pending[4], round, keyMask, v2_3);
        minelaneclass<minecase14few>(lanes, pending[5], round, keyMask, v2_3);
        minelaneclass<minecase18few>(lanes, pending[6], round, keyMask, v2_3);
        minelaneclass<minecase1c>(lanes, pending[7], round, keyMask, v2_3);
        minelaneclass<minecase14many>(lanes, pending[8], round, keyMask, v2_3);
        minelaneclass<minecase18many>(lanes, pending[9], round, keyMask, v2_3);
    }

    for (uint32_t lane = 0; lane < groupLanes; lane++)
    {
        unsigned char *buf = lanes->buf[lane];
        __m128i *laneKey = reinterpret_cast<__m128i *>(laneKeys + lane * laneKeyBytes);

        const __m128i acc = _mm_xor_si128(_mm_load_si128(lanes->acc + lane), lazyLengthHash(1024, 64));
        const uint64_t intermediate = precompReduction64(acc);

        const __m128i fill2 = _mm_shuffle_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(&intermediate)), shuf2);
        _mm_store_si128(reinterpret_cast<__m128i *>(buf + 32 + 16), fill2);
        memcpy(buf + 32 + 15, &intermediate, 1);

        memset(out[lane], 0, 32);
        job.keyed(out[lane], buf, laneKey + (intermediate & keyMask));

        for (int i = 0; i < 2 * VERUS_MINE_ROUNDS; i++)
        {
            const uint32_t offset = lanes->touched[lane][i];
            _mm_store_si128(reinterpret_cast<__m128i *>(reinterpret_cast<unsigned char *>(laneKey) + offset), _mm_load_si128(reinterpret_cast<const __m128i *>(reinterpret_cast<const unsigned char *>(hashKey) + offset)));
        }
    }
}

bool vaim_stock_lanes_hash(verus_mine_lanes *lanes, const verusclhasher &vclh, const u128 *hashKey, const vaim_stock_job &job, uint32_t first, uint32_t count, unsigned char (*out)[32])
{
    const bool v2_3 = vclh.verusinternalclhashfunction == &__verusclmulwithoutreduction64alignedrepeat_sv2_3;
    const bool v2_2 = vclh.verusinternalclhashfunction == &__verusclmulwithoutreduction64alignedrepeat_sv2_2;
    if (!lanes || !hashKey || !job.keyed || (!v2_2 && !v2_3) || lanes->keySize != static_cast<const verusclhash_descr *>(verusclhasher_descr.get())->keySizeInBytes || count == 0 || count > VERUS_MINE_LANES ||
        job.counterAt + sizeof(uint32_t) > 48)
    {
        return false;
    }
    if (v2_3)
    {
        stocklanegroup(vclh, lanes, hashKey, job, first, count, out, true);
    }
    else
    {
        stocklanegroup(vclh, lanes, hashKey, job, first, count, out, false);
    }
    return true;
}
