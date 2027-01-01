// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 hellcatz
//
// Helpers shared by the single-nonce walks. Include this inside the
// anonymous namespace, after VAIM_INLINE is defined and after the
// architecture headers. cpu_single.cpp leaves refresh_slots out of line.
// The a53 and a72 files define VAIM_REFRESH_ATTR as VAIM_INLINE first.

#ifndef VAIM_CPU_SINGLE_HELPERS_H
#define VAIM_CPU_SINGLE_HELPERS_H

#ifndef VAIM_REFRESH_ATTR
#define VAIM_REFRESH_ATTR
#endif

struct MulHrs {
#if defined(__aarch64__)
    int16x8_t minu;
#endif
};

VAIM_INLINE MulHrs mulhrs_state() {
#if defined(__aarch64__)
    MulHrs state;
    state.minu = vdupq_n_s16(INT16_MIN);
    return state;
#else
    return MulHrs{};
#endif
}

VAIM_INLINE __m128i mulhrs(__m128i a, __m128i b, const MulHrs& state) {
#if defined(__aarch64__)
    const int16x8_t x = vreinterpretq_s16_s64(a);
    const int16x8_t y = vreinterpretq_s16_s64(b);
    const uint16x8_t wraps = vceqq_s16(vmaxq_s16(x, y), state.minu);
    return vreinterpretq_s64_s16(vsubq_s16(vqrdmulhq_s16(x, y), vreinterpretq_s16_u16(wraps)));
#else
    (void)state;
    return _mm_mulhrs_epi16(a, b);
#endif
}

VAIM_INLINE __m128i clmul_lo_hi(__m128i a) {
#if defined(__aarch64__)
    const uint64x2_t v = vreinterpretq_u64_s64(a);
    const poly64_t lo = vget_lane_p64(vreinterpret_p64_u64(vget_low_u64(v)), 0);
    const poly64_t hi = vget_lane_p64(vreinterpret_p64_u64(vget_high_u64(v)), 0);
    return vreinterpretq_s64_u64(vreinterpretq_u64_p128(vmull_p64(lo, hi)));
#else
    return _mm_clmulepi64_si128(a, a, 0x10);
#endif
}

// p^qx and (q^px)^p for the four header lanes. The header does not change
// inside the 32 rounds, so the tail reuses these instead of rebuilding them.
// The a72 kernel does not call these.
__attribute__((unused)) VAIM_INLINE void mix_v23_prepare(
    const __m128i pbuf[4], __m128i mix_first[4], __m128i mix_second[4]) {
    for (int i = 0; i < 4; ++i) {
        mix_first[i] = _mm_xor_si128(pbuf[i], pbuf[i ^ 3]);
        mix_second[i] = _mm_xor_si128(_mm_xor_si128(pbuf[i ^ 1], pbuf[i ^ 2]), pbuf[i]);
    }
}

// Same mix as reloading the two key slots. Equal pointers store twice into
// one slot, so the reloaded xor is zero even when the two written values differ.
__attribute__((unused)) VAIM_INLINE void mix_v23_tail(
    __m128i& acc, const __m128i* prand, const __m128i* prandex, __m128i wrote_rand, __m128i wrote_randex,
    __m128i mix_first, __m128i mix_second, int64_t round) {
    __m128i written = _mm_setzero_si128();
    if (__builtin_expect(prand != prandex, 1)) {
        written = _mm_xor_si128(wrote_rand, wrote_randex);
    }
    const __m128i stamp = _mm_set_epi64x(-1, round + 1);
    const __m128i clp = _mm_xor_si128(clmul_lo_hi(_mm_xor_si128(mix_first, written)), stamp);
    const __m128i clq = clmul_lo_hi(_mm_xor_si128(mix_second, clp));
    acc = _mm_xor_si128(acc, _mm_xor_si128(clp, clq));
}

VAIM_INLINE __m128i clmul_hi_lo(__m128i a, __m128i b) {
#if defined(__aarch64__)
    const uint64x2_t av = vreinterpretq_u64_s64(a);
    const uint64x2_t bv = vreinterpretq_u64_s64(b);
    const poly64_t hi = vget_lane_p64(vreinterpret_p64_u64(vget_high_u64(av)), 0);
    const poly64_t lo = vget_lane_p64(vreinterpret_p64_u64(vget_low_u64(bv)), 0);
    return vreinterpretq_s64_u64(vreinterpretq_u64_p128(vmull_p64(hi, lo)));
#else
    return _mm_clmulepi64_si128(a, b, 0x01);
#endif
}

VAIM_INLINE __m128i aes2_fused(__m128i s, __m128i rk0, __m128i rk1) {
#if defined(__aarch64__)
    uint8x16_t v = vreinterpretq_u8_s64(s);
    v = vaeseq_u8(v, vdupq_n_u8(0));
    v = vaesmcq_u8(v);
    v = vaeseq_u8(v, vreinterpretq_u8_s64(rk0));
    v = vaesmcq_u8(v);
    return vreinterpretq_s64_u8(veorq_u8(v, vreinterpretq_u8_s64(rk1)));
#else
    s = _mm_aesenc_si128(s, rk0);
    return _mm_aesenc_si128(s, rk1);
#endif
}

VAIM_INLINE void aes2(__m128i& s0, __m128i& s1, const __m128i* keys, uint64_t index) {
    s0 = aes2_fused(s0, keys[index], keys[index + 2]);
    s1 = aes2_fused(s1, keys[index + 1], keys[index + 3]);
}

VAIM_INLINE void mix2(__m128i& s0, __m128i& s1) {
#if defined(__aarch64__)
    const uint32x4_t a = vreinterpretq_u32_s64(s0);
    const uint32x4_t b = vreinterpretq_u32_s64(s1);
    s0 = vreinterpretq_s64_u32(vzip1q_u32(a, b));
    s1 = vreinterpretq_s64_u32(vzip2q_u32(a, b));
#else
    const __m128i tmp = _mm_unpacklo_epi32(s0, s1);
    s1 = _mm_unpackhi_epi32(s0, s1);
    s0 = tmp;
#endif
}

VAIM_INLINE int64_t low_i64(__m128i v) {
    return static_cast<int64_t>(_mm_cvtsi128_si64(v));
}

VAIM_INLINE __m128i from_i32(int32_t v) {
    return _mm_cvtsi32_si128(v);
}

VAIM_INLINE __m128i reduce64(__m128i a) {
    const __m128i poly = _mm_cvtsi64_si128((1 << 4) + (1 << 3) + (1 << 1) + (1 << 0));
    const __m128i q2 = clmul_hi_lo(a, poly);
    const __m128i table = _mm_setr_epi8(
        0,
        27,
        54,
        45,
        108,
        119,
        90,
        65,
        static_cast<char>(216),
        static_cast<char>(195),
        static_cast<char>(238),
        static_cast<char>(245),
        static_cast<char>(180),
        static_cast<char>(175),
        static_cast<char>(130),
        static_cast<char>(153));
    const __m128i q3 = _mm_shuffle_epi8(table, _mm_srli_si128(q2, 8));
    return _mm_xor_si128(q3, _mm_xor_si128(q2, a));
}

VAIM_INLINE __m128i shuffle_low(uint64_t value, __m128i index) {
#if defined(__aarch64__)
    uint64x2_t data = vdupq_n_u64(0);
    data = vsetq_lane_u64(value, data, 0);
    const uint8x16_t out = vqtbl1q_u8(vreinterpretq_u8_u64(data), vreinterpretq_u8_s64(index));
    return vreinterpretq_s64_u8(out);
#else
    alignas(16) uint64_t raw = value;
    return _mm_shuffle_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(&raw)), index);
#endif
}

VAIM_INLINE __m128i set_last_byte(__m128i v, unsigned char byte) {
    const __m128i mask = _mm_slli_si128(_mm_cvtsi32_si128(0xff), 15);
    const __m128i placed = _mm_slli_si128(_mm_cvtsi32_si128(byte), 15);
    return _mm_or_si128(_mm_andnot_si128(mask, v), placed);
}

// The base stays in registers. The stack image exists only so a runtime
// counter offset can be written without a 64-byte copy from the job.
VAIM_INLINE void place_nonce(__m128i& w0, __m128i& w1, __m128i& w2, uint32_t at, uint32_t nonce) {
    // Four nonce bytes have to fit. A later offset is the caller's reject.
    if (at > 44u) {
        return;
    }
    alignas(16) unsigned char raw[48];
    _mm_store_si128(reinterpret_cast<__m128i*>(raw), w0);
    _mm_store_si128(reinterpret_cast<__m128i*>(raw + 16), w1);
    _mm_store_si128(reinterpret_cast<__m128i*>(raw + 32), w2);
    std::memcpy(raw + at, &nonce, sizeof(nonce));
    w0 = _mm_load_si128(reinterpret_cast<const __m128i*>(raw));
    w1 = _mm_load_si128(reinterpret_cast<const __m128i*>(raw + 16));
    w2 = _mm_load_si128(reinterpret_cast<const __m128i*>(raw + 32));
}

VAIM_INLINE const __m128i* other_buf(const __m128i* pbuf, uint64_t selector) {
    return pbuf - (((selector & 1) << 1) - 1);
}

VAIM_REFRESH_ATTR
void refresh_slots(__m128i** slots, uint32_t ofs) {
    for (int i = 0; i < 64; ++i) {
        _mm_store_si128(slots[i], *(slots[i] + ofs));
    }
}

#undef VAIM_REFRESH_ATTR

#endif
