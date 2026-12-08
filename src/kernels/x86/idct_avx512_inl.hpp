// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "entropy/fast_huffman_types.hpp"
#include "entropy/unstuff_inl.hpp"
#include "kernels/x86/idct_256_impl.hpp"

#include <immintrin.h>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace litejpeg::kernels::x86 {

namespace {

// -----------------------------------------------------------------------------
// 1. AVX-512 VBMI2 vpcompressb Unstuffer
// -----------------------------------------------------------------------------
inline void unstuff_chunk_avx512(UnstuffState& st, uint8_t* dst, size_t dst_cap,
                                 size_t& out_written) noexcept {
    size_t w = 0;
    const uint8_t* s = st.src_base;

    // Handle cross-chunk pending 0xFF if any
    if (st.prev_was_ff && st.src_pos < st.src_end && w < dst_cap) {
        size_t p_rem = 0;
        unstuff_chunk_scalar(st, dst, dst_cap, p_rem);
        out_written = p_rem;
        return;
    }

    size_t p = st.src_pos;
    const size_t n = st.src_end;
    const __m512i v_ff = _mm512_set1_epi8(static_cast<char>(0xFF));

    while (p + 64 <= n && w + 64 <= dst_cap) {
        const __m512i v = _mm512_loadu_si512(s + p);
        const __mmask64 ff = _mm512_cmpeq_epi8_mask(v, v_ff);
        if (ff == 0) {
            _mm512_storeu_si512(dst + w, v);
            w += 64;
            p += 64;
            continue;
        }

        const __mmask64 zero_mask = _mm512_testn_epi8_mask(v, v);
        const __mmask64 after_ff  = (ff << 1);
        const __mmask64 bad_after = after_ff & ~zero_mask;

        if (bad_after != 0) {
            // A real marker starts inside this 64-byte chunk!
            const uint32_t marker_byte_pos = static_cast<uint32_t>(std::countr_zero(bad_after));
            const uint32_t ff_idx = marker_byte_pos - 1u;
            if (ff_idx > 0) {
                const __mmask64 prefix_mask = (1ULL << ff_idx) - 1ULL;
                const __mmask64 keep = prefix_mask & ~after_ff;
                _mm512_storeu_si512(dst + w, _mm512_maskz_compress_epi8(keep, v));
                w += static_cast<size_t>(std::popcount(keep));
            }
            st.src_pos = p + ff_idx;
            size_t tail_written = 0;
            unstuff_chunk_scalar(st, dst + w, dst_cap - w, tail_written);
            out_written = w + tail_written;
            return;
        }

        // Every 0xFF in positions 0..62 is followed by 0x00.
        // If byte 63 is also 0xFF, stop at byte 63 so the next step checks s[p+64] cleanly.
        if ((ff >> 63) != 0) {
            const __mmask64 keep = (~after_ff) & ~(1ULL << 63);
            _mm512_storeu_si512(dst + w, _mm512_maskz_compress_epi8(keep, v));
            w += static_cast<size_t>(std::popcount(keep));
            p += 63;
        } else {
            const __mmask64 keep = ~after_ff;
            _mm512_storeu_si512(dst + w, _mm512_maskz_compress_epi8(keep, v));
            w += static_cast<size_t>(std::popcount(keep));
            p += 64;
        }
    }

    st.src_pos = p;
    size_t tail_written = 0;
    if (!st.hit_marker && p < n && w < dst_cap) {
        unstuff_chunk_scalar(st, dst + w, dst_cap - w, tail_written);
    }
    out_written = w + tail_written;
}

LJ_FORCE_INLINE void zero_block64_avx512(int16_t* p) noexcept {
    const __m512i z = _mm512_setzero_si512();
    _mm512_storeu_si512(p, z);
    _mm512_storeu_si512(p + 32, z);
}

LJ_FORCE_INLINE void init_block64_dc_avx512(int16_t* p, int16_t dc) noexcept {
    const __m512i z  = _mm512_setzero_si512();
    const __m512i v0 = _mm512_zextsi128_si512(_mm_cvtsi32_si128(static_cast<int32_t>(static_cast<uint16_t>(dc))));
    _mm512_storeu_si512(p, v0);
    _mm512_storeu_si512(p + 32, z);
}

// -----------------------------------------------------------------------------
// 2. Exact 0-LSB 2-Block Batched AVX-512 16-bit vpmaddwd ISLOW 8x8 IDCT (4 ZMMs)
//    Layout: low 256b = Block A, high 256b = Block B
// -----------------------------------------------------------------------------
LJ_FORCE_INLINE __m512i load_2x2rows(const void* a, const void* b) noexcept {
    const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
    const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
    return _mm512_inserti64x4(_mm512_castsi256_si512(va), vb, 1);
}

LJ_FORCE_INLINE __m512i swap128_zmm(__m512i x) noexcept {
    return _mm512_shuffle_i64x2(x, x, 0xB1);
}

LJ_FORCE_INLINE __m512i perm2x128_20(__m512i a, __m512i b) noexcept {
    return _mm512_permutex2var_epi64(a, _mm512_set_epi64(13, 12, 5, 4, 9, 8, 1, 0), b);
}

LJ_FORCE_INLINE __m512i perm2x128_31(__m512i a, __m512i b) noexcept {
    return _mm512_permutex2var_epi64(a, _mm512_set_epi64(15, 14, 7, 6, 11, 10, 3, 2), b);
}

LJ_FORCE_INLINE __m512i check_range_16k_i16_zmm(__m512i v) noexcept {
    return _mm512_xor_si512(_mm512_srai_epi16(v, 14), _mm512_srai_epi16(v, 15));
}

LJ_FORCE_INLINE void transpose_4zmms_i16(__m512i out0_1, __m512i out3_2,
                                         __m512i out4_5, __m512i out7_6,
                                         __m512i& r0_4, __m512i& r1_5,
                                         __m512i& r2_6, __m512i& r3_7) noexcept {
    const __m512i t0 = _mm512_permutex_epi64(out0_1, 0xD8);
    const __m512i t1 = _mm512_permutex_epi64(out3_2, 0x72);
    const __m512i t2 = _mm512_permutex_epi64(out4_5, 0xD8);
    const __m512i t3 = _mm512_permutex_epi64(out7_6, 0x72);

    const __m512i p0 = _mm512_unpacklo_epi16(t0, t1);
    const __m512i p1 = _mm512_unpackhi_epi16(t0, t1);
    const __m512i p2 = _mm512_unpacklo_epi16(t2, t3);
    const __m512i p3 = _mm512_unpackhi_epi16(t2, t3);

    const __m512i q0 = _mm512_unpacklo_epi16(p0, p1);
    const __m512i q2 = _mm512_unpackhi_epi16(p0, p1);
    const __m512i q1 = _mm512_unpacklo_epi16(p2, p3);
    const __m512i q3 = _mm512_unpackhi_epi16(p2, p3);

    r0_4 = _mm512_unpacklo_epi64(q0, q1);
    r1_5 = _mm512_unpackhi_epi64(q0, q1);
    r2_6 = _mm512_unpacklo_epi64(q2, q3);
    r3_7 = _mm512_unpackhi_epi64(q2, q3);
}

LJ_FORCE_INLINE void dodct_pass_avx512(__m512i m0, __m512i m1, __m512i m2, __m512i m3,
                                       unsigned int round_shift, int32_t round_bias,
                                       __m512i& out0_1, __m512i& out3_2,
                                       __m512i& out4_5, __m512i& out7_6) noexcept {
    const __m512i pw_even = _mm512_broadcast_i64x4(_mm256_setr_epi16(
         10703, 4433,  10703, 4433,  10703, 4433,  10703, 4433,
        -10704, 4433, -10704, 4433, -10704, 4433, -10704, 4433));
    const __m512i pw_z34 = _mm512_broadcast_i64x4(_mm256_setr_epi16(
        -6436, 9633, -6436, 9633, -6436, 9633, -6436, 9633,
         6437, 9633,  6437, 9633,  6437, 9633,  6437, 9633));
    const __m512i pw_odd_01 = _mm512_broadcast_i64x4(_mm256_setr_epi16(
        -4927,  -7373, -4927,  -7373, -4927,  -7373, -4927,  -7373,
        -4176, -20995, -4176, -20995, -4176, -20995, -4176, -20995));
    const __m512i pw_odd_32 = _mm512_broadcast_i64x4(_mm256_setr_epi16(
         -7373, 4926,  -7373, 4926,  -7373, 4926,  -7373, 4926,
        -20995, 4177, -20995, 4177, -20995, 4177, -20995, 4177));

    const __m512i vbias = _mm512_set1_epi32(round_bias);
    const __m512i zero  = _mm512_setzero_si512();

    // Even part
    const __m512i m2_swap = swap128_zmm(m2);
    const __m512i tmp3_2L = _mm512_madd_epi16(_mm512_unpacklo_epi16(m2, m2_swap), pw_even);
    const __m512i tmp3_2H = _mm512_madd_epi16(_mm512_unpackhi_epi16(m2, m2_swap), pw_even);

    const __m512i m0_swap = swap128_zmm(m0);
    const __m512i s04     = _mm512_mask_sub_epi16(_mm512_add_epi16(m0_swap, m0), 0xFF00FF00u, m0_swap, m0);
    const __m512i tmp0_1L = _mm512_srai_epi32(_mm512_unpacklo_epi16(zero, s04), 3);
    const __m512i tmp0_1H = _mm512_srai_epi32(_mm512_unpackhi_epi16(zero, s04), 3);

    const __m512i tmp10_11L = _mm512_add_epi32(tmp0_1L, tmp3_2L);
    const __m512i tmp10_11H = _mm512_add_epi32(tmp0_1H, tmp3_2H);
    const __m512i tmp13_12L = _mm512_sub_epi32(tmp0_1L, tmp3_2L);
    const __m512i tmp13_12H = _mm512_sub_epi32(tmp0_1H, tmp3_2H);

    // Odd part
    const __m512i z34   = _mm512_add_epi16(m3, m1);
    const __m512i z43   = swap128_zmm(z34);
    const __m512i z3_4L = _mm512_madd_epi16(_mm512_unpacklo_epi16(z34, z43), pw_z34);
    const __m512i z3_4H = _mm512_madd_epi16(_mm512_unpackhi_epi16(z34, z43), pw_z34);

    const __m512i m1_swap  = swap128_zmm(m1);
    const __m512i in71_53L = _mm512_unpacklo_epi16(m3, m1_swap);
    const __m512i in71_53H = _mm512_unpackhi_epi16(m3, m1_swap);

    const __m512i o0_1L = _mm512_add_epi32(_mm512_madd_epi16(in71_53L, pw_odd_01), z3_4L);
    const __m512i o0_1H = _mm512_add_epi32(_mm512_madd_epi16(in71_53H, pw_odd_01), z3_4H);

    const __m512i z4_3L = swap128_zmm(z3_4L);
    const __m512i z4_3H = swap128_zmm(z3_4H);
    const __m512i o3_2L = _mm512_add_epi32(_mm512_madd_epi16(in71_53L, pw_odd_32), z4_3L);
    const __m512i o3_2H = _mm512_add_epi32(_mm512_madd_epi16(in71_53H, pw_odd_32), z4_3H);

    out0_1 = _mm512_packs_epi32(
        _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32(tmp10_11L, o3_2L), vbias), round_shift),
        _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32(tmp10_11H, o3_2H), vbias), round_shift));
    out7_6 = _mm512_packs_epi32(
        _mm512_srai_epi32(_mm512_add_epi32(_mm512_sub_epi32(tmp10_11L, o3_2L), vbias), round_shift),
        _mm512_srai_epi32(_mm512_add_epi32(_mm512_sub_epi32(tmp10_11H, o3_2H), vbias), round_shift));
    out3_2 = _mm512_packs_epi32(
        _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32(tmp13_12L, o0_1L), vbias), round_shift),
        _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32(tmp13_12H, o0_1H), vbias), round_shift));
    out4_5 = _mm512_packs_epi32(
        _mm512_srai_epi32(_mm512_add_epi32(_mm512_sub_epi32(tmp13_12L, o0_1L), vbias), round_shift),
        _mm512_srai_epi32(_mm512_add_epi32(_mm512_sub_epi32(tmp13_12H, o0_1H), vbias), round_shift));
}

// Sparse 4x4 Pass 1 (vertical) for 2 blocks in parallel: output H half (cols 4..7) is identically 0!
LJ_FORCE_INLINE void dodct_pass1_sparse4x4_avx512(__m512i m0, __m512i m1, __m512i m2,
                                                  __m512i& out0_1, __m512i& out3_2,
                                                  __m512i& out4_5, __m512i& out7_6) noexcept {
    const __m512i pw_even = _mm512_broadcast_i64x4(_mm256_setr_epi16(
         10703, 4433,  10703, 4433,  10703, 4433,  10703, 4433,
        -10704, 4433, -10704, 4433, -10704, 4433, -10704, 4433));
    const __m512i pw_z34 = _mm512_broadcast_i64x4(_mm256_setr_epi16(
        -6436, 9633, -6436, 9633, -6436, 9633, -6436, 9633,
         6437, 9633,  6437, 9633,  6437, 9633,  6437, 9633));
    const __m512i pw_odd_01 = _mm512_broadcast_i64x4(_mm256_setr_epi16(
        -4927,  -7373, -4927,  -7373, -4927,  -7373, -4927,  -7373,
        -4176, -20995, -4176, -20995, -4176, -20995, -4176, -20995));
    const __m512i pw_odd_32 = _mm512_broadcast_i64x4(_mm256_setr_epi16(
         -7373, 4926,  -7373, 4926,  -7373, 4926,  -7373, 4926,
        -20995, 4177, -20995, 4177, -20995, 4177, -20995, 4177));

    const __m512i vbias = _mm512_set1_epi32(1024);
    const __m512i zero  = _mm512_setzero_si512();

    const __m512i m2_swap   = swap128_zmm(m2);
    const __m512i tmp3_2L   = _mm512_madd_epi16(_mm512_unpacklo_epi16(m2, m2_swap), pw_even);
    const __m512i s04       = _mm512_shuffle_i64x2(m0, m0, 0xA0);
    const __m512i tmp0_1L   = _mm512_srai_epi32(_mm512_unpacklo_epi16(zero, s04), 3);
    const __m512i tmp10_11L = _mm512_add_epi32(tmp0_1L, tmp3_2L);
    const __m512i tmp13_12L = _mm512_sub_epi32(tmp0_1L, tmp3_2L);

    const __m512i z43      = swap128_zmm(m1);
    const __m512i z3_4L    = _mm512_madd_epi16(_mm512_unpacklo_epi16(m1, z43), pw_z34);
    const __m512i in71_53L = _mm512_unpacklo_epi16(zero, z43);
    const __m512i o0_1L    = _mm512_add_epi32(_mm512_madd_epi16(in71_53L, pw_odd_01), z3_4L);
    const __m512i z4_3L    = swap128_zmm(z3_4L);
    const __m512i o3_2L    = _mm512_add_epi32(_mm512_madd_epi16(in71_53L, pw_odd_32), z4_3L);

    out0_1 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32(tmp10_11L, o3_2L), vbias), 11), zero);
    out7_6 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(_mm512_sub_epi32(tmp10_11L, o3_2L), vbias), 11), zero);
    out3_2 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32(tmp13_12L, o0_1L), vbias), 11), zero);
    out4_5 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(_mm512_sub_epi32(tmp13_12L, o0_1L), vbias), 11), zero);
}

// Sparse 4x4 Pass 2 (horizontal): m3 == 0 and cols 4..7 of m0, m2 are 0; both L and H rows computed.
LJ_FORCE_INLINE void dodct_pass2_sparse4x4_avx512(__m512i m0, __m512i m1, __m512i m2,
                                                  __m512i& out0_1, __m512i& out3_2,
                                                  __m512i& out4_5, __m512i& out7_6) noexcept {
    const __m512i pw_even = _mm512_broadcast_i64x4(_mm256_setr_epi16(
         10703, 4433,  10703, 4433,  10703, 4433,  10703, 4433,
        -10704, 4433, -10704, 4433, -10704, 4433, -10704, 4433));
    const __m512i pw_z34 = _mm512_broadcast_i64x4(_mm256_setr_epi16(
        -6436, 9633, -6436, 9633, -6436, 9633, -6436, 9633,
         6437, 9633,  6437, 9633,  6437, 9633,  6437, 9633));
    const __m512i pw_odd_01 = _mm512_broadcast_i64x4(_mm256_setr_epi16(
        -4927,  -7373, -4927,  -7373, -4927,  -7373, -4927,  -7373,
        -4176, -20995, -4176, -20995, -4176, -20995, -4176, -20995));
    const __m512i pw_odd_32 = _mm512_broadcast_i64x4(_mm256_setr_epi16(
         -7373, 4926,  -7373, 4926,  -7373, 4926,  -7373, 4926,
        -20995, 4177, -20995, 4177, -20995, 4177, -20995, 4177));

    const __m512i vbias = _mm512_set1_epi32(131072);
    const __m512i zero  = _mm512_setzero_si512();

    const __m512i m2_swap = swap128_zmm(m2);
    const __m512i tmp3_2L = _mm512_madd_epi16(_mm512_unpacklo_epi16(m2, m2_swap), pw_even);
    const __m512i tmp3_2H = _mm512_madd_epi16(_mm512_unpackhi_epi16(m2, m2_swap), pw_even);

    const __m512i s04     = _mm512_shuffle_i64x2(m0, m0, 0xA0);
    const __m512i tmp0_1L = _mm512_srai_epi32(_mm512_unpacklo_epi16(zero, s04), 3);
    const __m512i tmp0_1H = _mm512_srai_epi32(_mm512_unpackhi_epi16(zero, s04), 3);

    const __m512i tmp10_11L = _mm512_add_epi32(tmp0_1L, tmp3_2L);
    const __m512i tmp10_11H = _mm512_add_epi32(tmp0_1H, tmp3_2H);
    const __m512i tmp13_12L = _mm512_sub_epi32(tmp0_1L, tmp3_2L);
    const __m512i tmp13_12H = _mm512_sub_epi32(tmp0_1H, tmp3_2H);

    const __m512i z43      = swap128_zmm(m1);
    const __m512i z3_4L    = _mm512_madd_epi16(_mm512_unpacklo_epi16(m1, z43), pw_z34);
    const __m512i z3_4H    = _mm512_madd_epi16(_mm512_unpackhi_epi16(m1, z43), pw_z34);
    const __m512i in71_53L = _mm512_unpacklo_epi16(zero, z43);
    const __m512i in71_53H = _mm512_unpackhi_epi16(zero, z43);

    const __m512i o0_1L = _mm512_add_epi32(_mm512_madd_epi16(in71_53L, pw_odd_01), z3_4L);
    const __m512i o0_1H = _mm512_add_epi32(_mm512_madd_epi16(in71_53H, pw_odd_01), z3_4H);

    const __m512i z4_3L = swap128_zmm(z3_4L);
    const __m512i z4_3H = swap128_zmm(z3_4H);
    const __m512i o3_2L = _mm512_add_epi32(_mm512_madd_epi16(in71_53L, pw_odd_32), z4_3L);
    const __m512i o3_2H = _mm512_add_epi32(_mm512_madd_epi16(in71_53H, pw_odd_32), z4_3H);

    out0_1 = _mm512_packs_epi32(
        _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32(tmp10_11L, o3_2L), vbias), 18),
        _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32(tmp10_11H, o3_2H), vbias), 18));
    out7_6 = _mm512_packs_epi32(
        _mm512_srai_epi32(_mm512_add_epi32(_mm512_sub_epi32(tmp10_11L, o3_2L), vbias), 18),
        _mm512_srai_epi32(_mm512_add_epi32(_mm512_sub_epi32(tmp10_11H, o3_2H), vbias), 18));
    out3_2 = _mm512_packs_epi32(
        _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32(tmp13_12L, o0_1L), vbias), 18),
        _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32(tmp13_12H, o0_1H), vbias), 18));
    out4_5 = _mm512_packs_epi32(
        _mm512_srai_epi32(_mm512_add_epi32(_mm512_sub_epi32(tmp13_12L, o0_1L), vbias), 18),
        _mm512_srai_epi32(_mm512_add_epi32(_mm512_sub_epi32(tmp13_12H, o0_1H), vbias), 18));
}

template <typename SampleT, bool SignedCentered>
LJ_NOINLINE void idct_1block_avx2_outline(const int16_t* c, const uint16_t* q,
                                          SampleT* out, size_t stride, BlockSparsity sp,
                                          uint16_t safe_c_limit, uint16_t dc_lim, bool ac_i8_safe) noexcept {
    detail::idct_1block_avx2_impl<SampleT, SignedCentered>(
        c, q, out, stride, sp, safe_c_limit, dc_lim, ac_i8_safe);
}

template <typename SampleT, bool SignedCentered>
LJ_FORCE_INLINE void idct_1block_avx512_fast(const int16_t* c, const QuantTableData& q,
                                             SampleT* out, size_t stride, BlockSparsity sp) noexcept {
    if (sp == BlockSparsity::DcOnly) {
        const int32_t s = static_cast<int32_t>((static_cast<int64_t>(c[0]) * q.values[0] + 4) >> 3);
        uint64_t fill = 0;
        if constexpr (SignedCentered) {
            fill = static_cast<uint64_t>(static_cast<uint8_t>(::litejpeg::detail::clamp_i8(s))) * 0x0101010101010101ULL;
        } else {
            fill = static_cast<uint64_t>(::litejpeg::detail::clamp_u8(s + 128)) * 0x0101010101010101ULL;
        }
        for (size_t r = 0; r < 8; ++r) {
            std::memcpy(out + r * stride, &fill, 8);
        }
        return;
    }
    idct_1block_avx2_outline<SampleT, SignedCentered>(
        c, q.values, out, stride, sp, q.safe_c_limit, q.dc_safe_limit, q.ac_i8_safe);
}

template <typename SampleT, bool SignedCentered>
LJ_NOINLINE void idct_2blocks_core(const int16_t* cA, const int16_t* cB,
                                   const uint16_t* qA, const uint16_t* qB,
                                   SampleT* outA, SampleT* outB, size_t stride,
                                   BlockSparsity spA, BlockSparsity spB,
                                   uint16_t safe_c_limit_min,
                                   uint16_t dc_lim_A,
                                   uint16_t dc_lim_B,
                                   bool ac_i8_safe_both) noexcept {
    if (spA == BlockSparsity::DcOnly) {
        const int32_t sA = static_cast<int32_t>((static_cast<int64_t>(cA[0]) * qA[0] + 4) >> 3);
        uint64_t fillA = 0;
        if constexpr (SignedCentered) {
            fillA = static_cast<uint64_t>(static_cast<uint8_t>(::litejpeg::detail::clamp_i8(sA))) * 0x0101010101010101ULL;
        } else {
            fillA = static_cast<uint64_t>(::litejpeg::detail::clamp_u8(sA + 128)) * 0x0101010101010101ULL;
        }
        for (size_t r = 0; r < 8; ++r) std::memcpy(outA + r * stride, &fillA, 8);
        idct_1block_avx2_outline<SampleT, SignedCentered>(cB, qB, outB, stride, spB, safe_c_limit_min, dc_lim_B, ac_i8_safe_both);
        return;
    }
    if (spB == BlockSparsity::DcOnly) {
        idct_1block_avx2_outline<SampleT, SignedCentered>(cA, qA, outA, stride, spA, safe_c_limit_min, dc_lim_A, ac_i8_safe_both);
        const int32_t sB = static_cast<int32_t>((static_cast<int64_t>(cB[0]) * qB[0] + 4) >> 3);
        uint64_t fillB = 0;
        if constexpr (SignedCentered) {
            fillB = static_cast<uint64_t>(static_cast<uint8_t>(::litejpeg::detail::clamp_i8(sB))) * 0x0101010101010101ULL;
        } else {
            fillB = static_cast<uint64_t>(::litejpeg::detail::clamp_u8(sB + 128)) * 0x0101010101010101ULL;
        }
        for (size_t r = 0; r < 8; ++r) std::memcpy(outB + r * stride, &fillB, 8);
        return;
    }

    __m512i out0_1, out3_2, out4_5, out7_6;
    __m512i r0_4, r1_5, r2_6, r3_7;

    if (is_sparse_4x4(spA) && is_sparse_4x4(spB)) {
        const __m512i c01 = load_2x2rows(cA + 0,  cB + 0);
        const __m512i c23 = load_2x2rows(cA + 16, cB + 16);
        const __m512i q01 = load_2x2rows(qA + 0,  qB + 0);
        const __m512i q23 = load_2x2rows(qA + 16, qB + 16);

        const __m512i d01 = _mm512_mullo_epi16(c01, q01);
        const __m512i d23 = _mm512_mullo_epi16(c23, q23);

        bool need_slow_in = true;
        if (ac_i8_safe_both && is_ac_i8_bounded(spA) && is_ac_i8_bounded(spB)) {
            const bool okA = static_cast<uint32_t>(static_cast<int32_t>(cA[0]) + static_cast<int32_t>(dc_lim_A)) <=
                             static_cast<uint32_t>(dc_lim_A) * 2u;
            const bool okB = static_cast<uint32_t>(static_cast<int32_t>(cB[0]) + static_cast<int32_t>(dc_lim_B)) <=
                             static_cast<uint32_t>(dc_lim_B) * 2u;
            need_slow_in = !(okA && okB);
        } else if (safe_c_limit_min > 0) {
            const __m512i max_abs = _mm512_max_epu16(_mm512_abs_epi16(c01), _mm512_abs_epi16(c23));
            need_slow_in = (_mm512_cmpgt_epu16_mask(max_abs, _mm512_set1_epi16(static_cast<int16_t>(safe_c_limit_min))) != 0);
        }
        if (need_slow_in) [[unlikely]] {
            const __m512i q_hi = _mm512_or_si512(q01, q23);
            const __m512i h01  = _mm512_xor_si512(_mm512_mulhi_epi16(c01, q01), _mm512_srai_epi16(d01, 15));
            const __m512i h23  = _mm512_xor_si512(_mm512_mulhi_epi16(c23, q23), _mm512_srai_epi16(d23, 15));
            const __m512i bad_in = _mm512_or_si512(
                _mm512_srai_epi16(q_hi, 15),
                _mm512_or_si512(
                    _mm512_or_si512(h01, h23),
                    _mm512_or_si512(check_range_16k_i16_zmm(d01), check_range_16k_i16_zmm(d23))));
            if (_mm512_test_epi16_mask(bad_in, bad_in) != 0) [[unlikely]] {
                if constexpr (SignedCentered) {
                    scalar::idct_8x8_islow_i8(cA, qA, outA, stride);
                    scalar::idct_8x8_islow_i8(cB, qB, outB, stride);
                } else {
                    scalar::idct_8x8_islow_u8(cA, qA, outA, stride);
                    scalar::idct_8x8_islow_u8(cB, qB, outB, stride);
                }
                return;
            }
        }

        const __m512i zero = _mm512_setzero_si512();
        const __m512i m0   = perm2x128_20(d01, zero);
        const __m512i m2   = perm2x128_20(d23, zero);
        const __m512i m1   = perm2x128_31(d23, d01);

        dodct_pass1_sparse4x4_avx512(m0, m1, m2, out0_1, out3_2, out4_5, out7_6);
        transpose_4zmms_i16(out0_1, out3_2, out4_5, out7_6, r0_4, r1_5, r2_6, r3_7);

        const __m512i bias_16k = _mm512_set1_epi16(16384);
        const __m512i b0 = _mm512_add_epi16(r0_4, bias_16k);
        const __m512i b1 = _mm512_add_epi16(r1_5, bias_16k);
        const __m512i b2 = _mm512_add_epi16(r2_6, bias_16k);
        const __m512i b3 = _mm512_add_epi16(r3_7, bias_16k);
        const __m512i any_bad = _mm512_or_si512(_mm512_ternarylogic_epi32(b0, b1, b2, 0xFE), b3);
        if (_mm512_movepi16_mask(any_bad) != 0) [[unlikely]] {
            if constexpr (SignedCentered) {
                if (spA == BlockSparsity::DcOnly) {
                    const int32_t sA = static_cast<int32_t>((static_cast<int64_t>(cA[0]) * qA[0] + 4) >> 3);
                    const uint64_t fA = static_cast<uint64_t>(static_cast<uint8_t>(::litejpeg::detail::clamp_i8(sA))) * 0x0101010101010101ULL;
                    for (size_t r = 0; r < 8; ++r) std::memcpy(outA + r * stride, &fA, 8);
                } else {
                    scalar::idct_8x8_islow_i8(cA, qA, outA, stride);
                }
                if (spB == BlockSparsity::DcOnly) {
                    const int32_t sB = static_cast<int32_t>((static_cast<int64_t>(cB[0]) * qB[0] + 4) >> 3);
                    const uint64_t fB = static_cast<uint64_t>(static_cast<uint8_t>(::litejpeg::detail::clamp_i8(sB))) * 0x0101010101010101ULL;
                    for (size_t r = 0; r < 8; ++r) std::memcpy(outB + r * stride, &fB, 8);
                } else {
                    scalar::idct_8x8_islow_i8(cB, qB, outB, stride);
                }
            } else {
                if (spA == BlockSparsity::DcOnly) {
                    const int32_t sA = static_cast<int32_t>((static_cast<int64_t>(cA[0]) * qA[0] + 4) >> 3);
                    const uint64_t fA = static_cast<uint64_t>(::litejpeg::detail::clamp_u8(sA + 128)) * 0x0101010101010101ULL;
                    for (size_t r = 0; r < 8; ++r) std::memcpy(outA + r * stride, &fA, 8);
                } else {
                    scalar::idct_8x8_islow_u8(cA, qA, outA, stride);
                }
                if (spB == BlockSparsity::DcOnly) {
                    const int32_t sB = static_cast<int32_t>((static_cast<int64_t>(cB[0]) * qB[0] + 4) >> 3);
                    const uint64_t fB = static_cast<uint64_t>(::litejpeg::detail::clamp_u8(sB + 128)) * 0x0101010101010101ULL;
                    for (size_t r = 0; r < 8; ++r) std::memcpy(outB + r * stride, &fB, 8);
                } else {
                    scalar::idct_8x8_islow_u8(cB, qB, outB, stride);
                }
            }
            return;
        }

        const __m512i p2_m1 = perm2x128_20(r3_7, r1_5);
        dodct_pass2_sparse4x4_avx512(r0_4, p2_m1, r2_6, out0_1, out3_2, out4_5, out7_6);
        transpose_4zmms_i16(out0_1, out3_2, out4_5, out7_6, r0_4, r1_5, r2_6, r3_7);
    } else {
        const __m512i c01 = load_2x2rows(cA + 0,  cB + 0);
        const __m512i c23 = load_2x2rows(cA + 16, cB + 16);
        const __m512i c45 = load_2x2rows(cA + 32, cB + 32);
        const __m512i c67 = load_2x2rows(cA + 48, cB + 48);

        const __m512i q01 = load_2x2rows(qA + 0,  qB + 0);
        const __m512i q23 = load_2x2rows(qA + 16, qB + 16);
        const __m512i q45 = load_2x2rows(qA + 32, qB + 32);
        const __m512i q67 = load_2x2rows(qA + 48, qB + 48);

        const __m512i d01 = _mm512_mullo_epi16(c01, q01);
        const __m512i d23 = _mm512_mullo_epi16(c23, q23);
        const __m512i d45 = _mm512_mullo_epi16(c45, q45);
        const __m512i d67 = _mm512_mullo_epi16(c67, q67);

        bool need_slow_in = true;
        if (ac_i8_safe_both && is_ac_i8_bounded(spA) && is_ac_i8_bounded(spB)) {
            const bool okA = static_cast<uint32_t>(static_cast<int32_t>(cA[0]) + static_cast<int32_t>(dc_lim_A)) <=
                             static_cast<uint32_t>(dc_lim_A) * 2u;
            const bool okB = static_cast<uint32_t>(static_cast<int32_t>(cB[0]) + static_cast<int32_t>(dc_lim_B)) <=
                             static_cast<uint32_t>(dc_lim_B) * 2u;
            need_slow_in = !(okA && okB);
        } else if (safe_c_limit_min > 0) {
            const __m512i max_abs = _mm512_max_epu16(
                _mm512_max_epu16(_mm512_abs_epi16(c01), _mm512_abs_epi16(c23)),
                _mm512_max_epu16(_mm512_abs_epi16(c45), _mm512_abs_epi16(c67)));
            need_slow_in = (_mm512_cmpgt_epu16_mask(max_abs, _mm512_set1_epi16(static_cast<int16_t>(safe_c_limit_min))) != 0);
        }
        if (need_slow_in) [[unlikely]] {
            const __m512i q_hi_bit = _mm512_or_si512(_mm512_or_si512(q01, q23), _mm512_or_si512(q45, q67));
            const __m512i h01 = _mm512_xor_si512(_mm512_mulhi_epi16(c01, q01), _mm512_srai_epi16(d01, 15));
            const __m512i h23 = _mm512_xor_si512(_mm512_mulhi_epi16(c23, q23), _mm512_srai_epi16(d23, 15));
            const __m512i h45 = _mm512_xor_si512(_mm512_mulhi_epi16(c45, q45), _mm512_srai_epi16(d45, 15));
            const __m512i h67 = _mm512_xor_si512(_mm512_mulhi_epi16(c67, q67), _mm512_srai_epi16(d67, 15));

            const __m512i bad_in = _mm512_or_si512(
                _mm512_srai_epi16(q_hi_bit, 15),
                _mm512_or_si512(
                    _mm512_or_si512(h01, h23),
                    _mm512_or_si512(
                        _mm512_or_si512(h45, h67),
                        _mm512_or_si512(
                            _mm512_or_si512(check_range_16k_i16_zmm(d01), check_range_16k_i16_zmm(d23)),
                            _mm512_or_si512(check_range_16k_i16_zmm(d45), check_range_16k_i16_zmm(d67))))));

            if (_mm512_test_epi16_mask(bad_in, bad_in) != 0) [[unlikely]] {
                if constexpr (SignedCentered) {
                    scalar::idct_8x8_islow_i8(cA, qA, outA, stride);
                    scalar::idct_8x8_islow_i8(cB, qB, outB, stride);
                } else {
                    scalar::idct_8x8_islow_u8(cA, qA, outA, stride);
                    scalar::idct_8x8_islow_u8(cB, qB, outB, stride);
                }
                return;
            }
        }

        __m512i m0 = perm2x128_20(d01, d45);
        __m512i m1 = perm2x128_31(d23, d01);
        __m512i m2 = perm2x128_20(d23, d67);
        __m512i m3 = perm2x128_31(d67, d45);

        dodct_pass_avx512(m0, m1, m2, m3, 11, 1024, out0_1, out3_2, out4_5, out7_6);
        transpose_4zmms_i16(out0_1, out3_2, out4_5, out7_6, r0_4, r1_5, r2_6, r3_7);

        const __m512i bias_16k = _mm512_set1_epi16(16384);
        const __m512i b0 = _mm512_add_epi16(r0_4, bias_16k);
        const __m512i b1 = _mm512_add_epi16(r1_5, bias_16k);
        const __m512i b2 = _mm512_add_epi16(r2_6, bias_16k);
        const __m512i b3 = _mm512_add_epi16(r3_7, bias_16k);
        const __m512i any_bad = _mm512_or_si512(_mm512_ternarylogic_epi32(b0, b1, b2, 0xFE), b3);
        if (_mm512_movepi16_mask(any_bad) != 0) [[unlikely]] {
            if constexpr (SignedCentered) {
                scalar::idct_8x8_islow_i8(cA, qA, outA, stride);
                scalar::idct_8x8_islow_i8(cB, qB, outB, stride);
            } else {
                scalar::idct_8x8_islow_u8(cA, qA, outA, stride);
                scalar::idct_8x8_islow_u8(cB, qB, outB, stride);
            }
            return;
        }

        m0 = r0_4;
        m2 = r2_6;
        m1 = perm2x128_20(r3_7, r1_5);
        m3 = perm2x128_31(r3_7, r1_5);

        dodct_pass_avx512(m0, m1, m2, m3, 18, 131072, out0_1, out3_2, out4_5, out7_6);
        transpose_4zmms_i16(out0_1, out3_2, out4_5, out7_6, r0_4, r1_5, r2_6, r3_7);
    }

    __m512i p01_45 = _mm512_packs_epi16(r0_4, r1_5);
    __m512i p23_67 = _mm512_packs_epi16(r2_6, r3_7);
    if constexpr (!SignedCentered) {
        const __m512i center = _mm512_set1_epi8(-128);
        p01_45 = _mm512_add_epi8(p01_45, center);
        p23_67 = _mm512_add_epi8(p23_67, center);
    }

    const __m128i a0_1 = _mm512_castsi512_si128(p01_45);
    const __m128i a4_5 = _mm512_extracti32x4_epi32(p01_45, 1);
    const __m128i b0_1 = _mm512_extracti32x4_epi32(p01_45, 2);
    const __m128i b4_5 = _mm512_extracti32x4_epi32(p01_45, 3);

    const __m128i a2_3 = _mm512_castsi512_si128(p23_67);
    const __m128i a6_7 = _mm512_extracti32x4_epi32(p23_67, 1);
    const __m128i b2_3 = _mm512_extracti32x4_epi32(p23_67, 2);
    const __m128i b6_7 = _mm512_extracti32x4_epi32(p23_67, 3);

    auto store_pair = [](__m128i v, SampleT* d0, SampleT* d1) noexcept {
        _mm_storel_epi64(reinterpret_cast<__m128i*>(d0), v);
        _mm_storeh_pi(reinterpret_cast<__m64*>(d1), _mm_castsi128_ps(v));
    };
    store_pair(a0_1, outA + 0 * stride, outA + 1 * stride);
    store_pair(a2_3, outA + 2 * stride, outA + 3 * stride);
    store_pair(a4_5, outA + 4 * stride, outA + 5 * stride);
    store_pair(a6_7, outA + 6 * stride, outA + 7 * stride);
    store_pair(b0_1, outB + 0 * stride, outB + 1 * stride);
    store_pair(b2_3, outB + 2 * stride, outB + 3 * stride);
    store_pair(b4_5, outB + 4 * stride, outB + 5 * stride);
    store_pair(b6_7, outB + 6 * stride, outB + 7 * stride);
}

template <typename SampleT, bool SignedCentered>
LJ_FORCE_INLINE void idct_2blocks_impl(const int16_t* cA, const int16_t* cB,
                                       const uint16_t* qA, const uint16_t* qB,
                                       SampleT* outA, SampleT* outB, size_t stride,
                                       BlockSparsity spA, BlockSparsity spB,
                                       uint16_t safe_c_limit_min = 0,
                                       uint16_t dc_lim_A = 0,
                                       uint16_t dc_lim_B = 0,
                                       bool ac_i8_safe_both = false) noexcept {
    if (spA == BlockSparsity::DcOnly || spB == BlockSparsity::DcOnly) {
        auto emit_one = [&](const int16_t* cp, const uint16_t* qp, SampleT* dst, BlockSparsity sp, uint16_t dc_lim) noexcept {
            if (sp == BlockSparsity::DcOnly) {
                const int32_t s = static_cast<int32_t>((static_cast<int64_t>(cp[0]) * qp[0] + 4) >> 3);
                uint64_t fill = 0;
                if constexpr (SignedCentered) {
                    fill = static_cast<uint64_t>(static_cast<uint8_t>(::litejpeg::detail::clamp_i8(s))) * 0x0101010101010101ULL;
                } else {
                    fill = static_cast<uint64_t>(::litejpeg::detail::clamp_u8(s + 128)) * 0x0101010101010101ULL;
                }
                for (size_t r = 0; r < 8; ++r) std::memcpy(dst + r * stride, &fill, 8);
            } else {
                idct_1block_avx2_outline<SampleT, SignedCentered>(cp, qp, dst, stride, sp, safe_c_limit_min, dc_lim, ac_i8_safe_both);
            }
        };
        emit_one(cA, qA, outA, spA, dc_lim_A);
        emit_one(cB, qB, outB, spB, dc_lim_B);
        return;
    }
    idct_2blocks_core<SampleT, SignedCentered>(
        cA, cB, qA, qB, outA, outB, stride, spA, spB,
        safe_c_limit_min, dc_lim_A, dc_lim_B, ac_i8_safe_both);
}

// -----------------------------------------------------------------------------
// 2b. Exact 0-LSB 4-Block Planar SoA AVX-512 ISLOW 8x8 IDCT
//     Each 128-bit lane i in {0..3} of r0..r7 holds 1 row (8 x int16_t) of block i.
//     Zero cross-lane permutes during Pass 1, Transpose, or Pass 2!
// -----------------------------------------------------------------------------
template <typename SampleT, bool SignedCentered>
LJ_FORCE_INLINE uint64_t dc_fill_qword(int16_t c0, uint16_t q0) noexcept {
    const int32_t s = static_cast<int32_t>((static_cast<int64_t>(c0) * q0 + 4) >> 3);
    if constexpr (SignedCentered) {
        return static_cast<uint64_t>(static_cast<uint8_t>(::litejpeg::detail::clamp_i8(s))) * 0x0101010101010101ULL;
    } else {
        return static_cast<uint64_t>(::litejpeg::detail::clamp_u8(s + 128)) * 0x0101010101010101ULL;
    }
}

LJ_FORCE_INLINE __m512i pack16_zmm(int16_t a, int16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(static_cast<uint16_t>(a)) |
                       (static_cast<uint32_t>(static_cast<uint16_t>(b)) << 16);
    return _mm512_set1_epi32(static_cast<int32_t>(u));
}

template <typename SampleT, bool SignedCentered>
LJ_NOINLINE void idct_1block_exact_fallback(const int16_t* c, const QuantTableData& q,
                                            SampleT* out, size_t stride, BlockSparsity sp) noexcept {
    if (sp == BlockSparsity::DcOnly) {
        const int32_t s = static_cast<int32_t>((static_cast<int64_t>(c[0]) * q.values[0] + 4) >> 3);
        uint64_t fill = 0;
        if constexpr (SignedCentered) {
            fill = static_cast<uint64_t>(static_cast<uint8_t>(::litejpeg::detail::clamp_i8(s))) * 0x0101010101010101ULL;
        } else {
            fill = static_cast<uint64_t>(::litejpeg::detail::clamp_u8(s + 128)) * 0x0101010101010101ULL;
        }
        for (size_t r = 0; r < 8; ++r) {
            std::memcpy(out + r * stride, &fill, 8);
        }
        return;
    }
    if constexpr (SignedCentered) {
        scalar::idct_8x8_islow_i8(c, q.values, out, stride);
    } else {
        scalar::idct_8x8_islow_u8(c, q.values, out, stride);
    }
}

LJ_FORCE_INLINE void transpose_8x8_4blocks_i16(__m512i out0, __m512i out1, __m512i out2, __m512i out3,
                                               __m512i out4, __m512i out5, __m512i out6, __m512i out7,
                                               __m512i& c0, __m512i& c1, __m512i& c2, __m512i& c3,
                                               __m512i& c4, __m512i& c5, __m512i& c6, __m512i& c7) noexcept {
    const __m512i a0 = _mm512_unpacklo_epi16(out0, out1);
    const __m512i a1 = _mm512_unpackhi_epi16(out0, out1);
    const __m512i a2 = _mm512_unpacklo_epi16(out2, out3);
    const __m512i a3 = _mm512_unpackhi_epi16(out2, out3);
    const __m512i a4 = _mm512_unpacklo_epi16(out4, out5);
    const __m512i a5 = _mm512_unpackhi_epi16(out4, out5);
    const __m512i a6 = _mm512_unpacklo_epi16(out6, out7);
    const __m512i a7 = _mm512_unpackhi_epi16(out6, out7);

    const __m512i b0 = _mm512_unpacklo_epi32(a0, a2);
    const __m512i b1 = _mm512_unpackhi_epi32(a0, a2);
    const __m512i b2 = _mm512_unpacklo_epi32(a1, a3);
    const __m512i b3 = _mm512_unpackhi_epi32(a1, a3);
    const __m512i b4 = _mm512_unpacklo_epi32(a4, a6);
    const __m512i b5 = _mm512_unpackhi_epi32(a4, a6);
    const __m512i b6 = _mm512_unpacklo_epi32(a5, a7);
    const __m512i b7 = _mm512_unpackhi_epi32(a5, a7);

    c0 = _mm512_unpacklo_epi64(b0, b4);
    c1 = _mm512_unpackhi_epi64(b0, b4);
    c2 = _mm512_unpacklo_epi64(b1, b5);
    c3 = _mm512_unpackhi_epi64(b1, b5);
    c4 = _mm512_unpacklo_epi64(b2, b6);
    c5 = _mm512_unpackhi_epi64(b2, b6);
    c6 = _mm512_unpacklo_epi64(b3, b7);
    c7 = _mm512_unpackhi_epi64(b3, b7);
}

LJ_FORCE_INLINE void transpose_4x8_half_4blocks_i16(__m512i out0, __m512i out1, __m512i out2, __m512i out3,
                                                    __m512i out4, __m512i out5, __m512i out6, __m512i out7,
                                                    __m512i& c0, __m512i& c1, __m512i& c2, __m512i& c3) noexcept {
    const __m512i a0 = _mm512_unpacklo_epi16(out0, out1);
    const __m512i a2 = _mm512_unpacklo_epi16(out2, out3);
    const __m512i a4 = _mm512_unpacklo_epi16(out4, out5);
    const __m512i a6 = _mm512_unpacklo_epi16(out6, out7);

    const __m512i b0 = _mm512_unpacklo_epi32(a0, a2);
    const __m512i b1 = _mm512_unpackhi_epi32(a0, a2);
    const __m512i b4 = _mm512_unpacklo_epi32(a4, a6);
    const __m512i b5 = _mm512_unpackhi_epi32(a4, a6);

    c0 = _mm512_unpacklo_epi64(b0, b4);
    c1 = _mm512_unpackhi_epi64(b0, b4);
    c2 = _mm512_unpacklo_epi64(b1, b5);
    c3 = _mm512_unpackhi_epi64(b1, b5);
}

LJ_FORCE_INLINE void dodct_pass_4blocks_soa(__m512i in0, __m512i in1, __m512i in2, __m512i in3,
                                            __m512i in4, __m512i in5, __m512i in6, __m512i in7,
                                            unsigned int rs, int32_t round_bias,
                                            __m512i& out0, __m512i& out1, __m512i& out2, __m512i& out3,
                                            __m512i& out4, __m512i& out5, __m512i& out6, __m512i& out7) noexcept {
    // Overflow-free direct 4x4 vpmaddwd ISLOW pass for full int16 inputs in [-32767, +32767].
    const __m512i vbias = _mm512_set1_epi32(round_bias);

    const __m512i p04_lo  = _mm512_unpacklo_epi16(in0, in4);
    const __m512i p04_hi  = _mm512_unpackhi_epi16(in0, in4);
    const __m512i tmp0_lo = _mm512_add_epi32(_mm512_madd_epi16(p04_lo, pack16_zmm(8192,  8192)), vbias);
    const __m512i tmp0_hi = _mm512_add_epi32(_mm512_madd_epi16(p04_hi, pack16_zmm(8192,  8192)), vbias);
    const __m512i tmp1_lo = _mm512_add_epi32(_mm512_madd_epi16(p04_lo, pack16_zmm(8192, -8192)), vbias);
    const __m512i tmp1_hi = _mm512_add_epi32(_mm512_madd_epi16(p04_hi, pack16_zmm(8192, -8192)), vbias);

    const __m512i p26_lo  = _mm512_unpacklo_epi16(in2, in6);
    const __m512i p26_hi  = _mm512_unpackhi_epi16(in2, in6);
    const __m512i w_e2    = pack16_zmm( 4433, -10704);
    const __m512i w_e3    = pack16_zmm(10703,   4433);
    const __m512i tmp2_lo = _mm512_madd_epi16(p26_lo, w_e2);
    const __m512i tmp2_hi = _mm512_madd_epi16(p26_hi, w_e2);
    const __m512i tmp3_lo = _mm512_madd_epi16(p26_lo, w_e3);
    const __m512i tmp3_hi = _mm512_madd_epi16(p26_hi, w_e3);

    const __m512i tmp10_lo = _mm512_add_epi32(tmp0_lo, tmp3_lo);
    const __m512i tmp10_hi = _mm512_add_epi32(tmp0_hi, tmp3_hi);
    const __m512i tmp13_lo = _mm512_sub_epi32(tmp0_lo, tmp3_lo);
    const __m512i tmp13_hi = _mm512_sub_epi32(tmp0_hi, tmp3_hi);
    const __m512i tmp11_lo = _mm512_add_epi32(tmp1_lo, tmp2_lo);
    const __m512i tmp11_hi = _mm512_add_epi32(tmp1_hi, tmp2_hi);
    const __m512i tmp12_lo = _mm512_sub_epi32(tmp1_lo, tmp2_lo);
    const __m512i tmp12_hi = _mm512_sub_epi32(tmp1_hi, tmp2_hi);

    const __m512i p13_lo = _mm512_unpacklo_epi16(in1, in3);
    const __m512i p13_hi = _mm512_unpackhi_epi16(in1, in3);
    const __m512i p57_lo = _mm512_unpacklo_epi16(in5, in7);
    const __m512i p57_hi = _mm512_unpackhi_epi16(in5, in7);

    const __m512i o0_lo = _mm512_add_epi32(_mm512_madd_epi16(p13_lo, pack16_zmm(2260, -6436)),
                                           _mm512_madd_epi16(p57_lo, pack16_zmm(9633, -11363)));
    const __m512i o0_hi = _mm512_add_epi32(_mm512_madd_epi16(p13_hi, pack16_zmm(2260, -6436)),
                                           _mm512_madd_epi16(p57_hi, pack16_zmm(9633, -11363)));
    const __m512i o1_lo = _mm512_add_epi32(_mm512_madd_epi16(p13_lo, pack16_zmm(6437, -11362)),
                                           _mm512_madd_epi16(p57_lo, pack16_zmm(2261,   9633)));
    const __m512i o1_hi = _mm512_add_epi32(_mm512_madd_epi16(p13_hi, pack16_zmm(6437, -11362)),
                                           _mm512_madd_epi16(p57_hi, pack16_zmm(2261,   9633)));
    const __m512i o2_lo = _mm512_add_epi32(_mm512_madd_epi16(p13_lo, pack16_zmm(  9633, -2259)),
                                           _mm512_madd_epi16(p57_lo, pack16_zmm(-11362, -6436)));
    const __m512i o2_hi = _mm512_add_epi32(_mm512_madd_epi16(p13_hi, pack16_zmm(  9633, -2259)),
                                           _mm512_madd_epi16(p57_hi, pack16_zmm(-11362, -6436)));
    const __m512i o3_lo = _mm512_add_epi32(_mm512_madd_epi16(p13_lo, pack16_zmm(11363, 9633)),
                                           _mm512_madd_epi16(p57_lo, pack16_zmm( 6437, 2260)));
    const __m512i o3_hi = _mm512_add_epi32(_mm512_madd_epi16(p13_hi, pack16_zmm(11363, 9633)),
                                           _mm512_madd_epi16(p57_hi, pack16_zmm( 6437, 2260)));

    out0 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(tmp10_lo, o3_lo), rs),
                              _mm512_srai_epi32(_mm512_add_epi32(tmp10_hi, o3_hi), rs));
    out7 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_sub_epi32(tmp10_lo, o3_lo), rs),
                              _mm512_srai_epi32(_mm512_sub_epi32(tmp10_hi, o3_hi), rs));
    out1 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(tmp11_lo, o2_lo), rs),
                              _mm512_srai_epi32(_mm512_add_epi32(tmp11_hi, o2_hi), rs));
    out6 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_sub_epi32(tmp11_lo, o2_lo), rs),
                              _mm512_srai_epi32(_mm512_sub_epi32(tmp11_hi, o2_hi), rs));
    out2 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(tmp12_lo, o1_lo), rs),
                              _mm512_srai_epi32(_mm512_add_epi32(tmp12_hi, o1_hi), rs));
    out5 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_sub_epi32(tmp12_lo, o1_lo), rs),
                              _mm512_srai_epi32(_mm512_sub_epi32(tmp12_hi, o1_hi), rs));
    out3 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(tmp13_lo, o0_lo), rs),
                              _mm512_srai_epi32(_mm512_add_epi32(tmp13_hi, o0_hi), rs));
    out4 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_sub_epi32(tmp13_lo, o0_lo), rs),
                              _mm512_srai_epi32(_mm512_sub_epi32(tmp13_hi, o0_hi), rs));
}

// Algebraically fused Sparse 4x4 Pass 1 (in4..in7 == 0 and cols 4..7 == 0; outputs cols 4..7 are 0).
LJ_FORCE_INLINE void dodct_pass1_sparse4x4_4blocks_soa(__m512i in0, __m512i in1, __m512i in2, __m512i in3,
                                                       __m512i& out0, __m512i& out1, __m512i& out2, __m512i& out3,
                                                       __m512i& out4, __m512i& out5, __m512i& out6, __m512i& out7) noexcept {
    const __m512i vbias = _mm512_set1_epi32(1024);
    const __m512i zero  = _mm512_setzero_si512();

    const __m512i p02_lo   = _mm512_unpacklo_epi16(in0, in2);
    const __m512i tmp10_lo = _mm512_add_epi32(_mm512_madd_epi16(p02_lo, pack16_zmm(8192,  10703)), vbias);
    const __m512i tmp13_lo = _mm512_add_epi32(_mm512_madd_epi16(p02_lo, pack16_zmm(8192, -10703)), vbias);
    const __m512i tmp11_lo = _mm512_add_epi32(_mm512_madd_epi16(p02_lo, pack16_zmm(8192,   4433)), vbias);
    const __m512i tmp12_lo = _mm512_add_epi32(_mm512_madd_epi16(p02_lo, pack16_zmm(8192,  -4433)), vbias);

    const __m512i p31_lo = _mm512_unpacklo_epi16(in3, in1);
    const __m512i o0_lo  = _mm512_madd_epi16(p31_lo, pack16_zmm( -6436,  2260));
    const __m512i o1_lo  = _mm512_madd_epi16(p31_lo, pack16_zmm(-11362,  6437));
    const __m512i o2_lo  = _mm512_madd_epi16(p31_lo, pack16_zmm( -2259,  9633));
    const __m512i o3_lo  = _mm512_madd_epi16(p31_lo, pack16_zmm(  9633, 11363));

    out0 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(tmp10_lo, o3_lo), 11), zero);
    out7 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_sub_epi32(tmp10_lo, o3_lo), 11), zero);
    out1 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(tmp11_lo, o2_lo), 11), zero);
    out6 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_sub_epi32(tmp11_lo, o2_lo), 11), zero);
    out2 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(tmp12_lo, o1_lo), 11), zero);
    out5 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_sub_epi32(tmp12_lo, o1_lo), 11), zero);
    out3 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(tmp13_lo, o0_lo), 11), zero);
    out4 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_sub_epi32(tmp13_lo, o0_lo), 11), zero);
}

// Algebraically fused Sparse 4x4 Pass 2 (cols 4..7 are 0; both _lo and _hi rows computed).
LJ_FORCE_INLINE void dodct_pass2_sparse4x4_4blocks_soa(__m512i in0, __m512i in1, __m512i in2, __m512i in3,
                                                       __m512i& out0, __m512i& out1, __m512i& out2, __m512i& out3,
                                                       __m512i& out4, __m512i& out5, __m512i& out6, __m512i& out7) noexcept {
    const __m512i vbias = _mm512_set1_epi32(131072);

    const __m512i p02_lo   = _mm512_unpacklo_epi16(in0, in2);
    const __m512i p02_hi   = _mm512_unpackhi_epi16(in0, in2);
    const __m512i tmp10_lo = _mm512_add_epi32(_mm512_madd_epi16(p02_lo, pack16_zmm(8192,  10703)), vbias);
    const __m512i tmp10_hi = _mm512_add_epi32(_mm512_madd_epi16(p02_hi, pack16_zmm(8192,  10703)), vbias);
    const __m512i tmp13_lo = _mm512_add_epi32(_mm512_madd_epi16(p02_lo, pack16_zmm(8192, -10703)), vbias);
    const __m512i tmp13_hi = _mm512_add_epi32(_mm512_madd_epi16(p02_hi, pack16_zmm(8192, -10703)), vbias);
    const __m512i tmp11_lo = _mm512_add_epi32(_mm512_madd_epi16(p02_lo, pack16_zmm(8192,   4433)), vbias);
    const __m512i tmp11_hi = _mm512_add_epi32(_mm512_madd_epi16(p02_hi, pack16_zmm(8192,   4433)), vbias);
    const __m512i tmp12_lo = _mm512_add_epi32(_mm512_madd_epi16(p02_lo, pack16_zmm(8192,  -4433)), vbias);
    const __m512i tmp12_hi = _mm512_add_epi32(_mm512_madd_epi16(p02_hi, pack16_zmm(8192,  -4433)), vbias);

    const __m512i p31_lo = _mm512_unpacklo_epi16(in3, in1);
    const __m512i p31_hi = _mm512_unpackhi_epi16(in3, in1);
    const __m512i o0_lo  = _mm512_madd_epi16(p31_lo, pack16_zmm( -6436,  2260));
    const __m512i o0_hi  = _mm512_madd_epi16(p31_hi, pack16_zmm( -6436,  2260));
    const __m512i o1_lo  = _mm512_madd_epi16(p31_lo, pack16_zmm(-11362,  6437));
    const __m512i o1_hi  = _mm512_madd_epi16(p31_hi, pack16_zmm(-11362,  6437));
    const __m512i o2_lo  = _mm512_madd_epi16(p31_lo, pack16_zmm( -2259,  9633));
    const __m512i o2_hi  = _mm512_madd_epi16(p31_hi, pack16_zmm( -2259,  9633));
    const __m512i o3_lo  = _mm512_madd_epi16(p31_lo, pack16_zmm(  9633, 11363));
    const __m512i o3_hi  = _mm512_madd_epi16(p31_hi, pack16_zmm(  9633, 11363));

    out0 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(tmp10_lo, o3_lo), 18),
                              _mm512_srai_epi32(_mm512_add_epi32(tmp10_hi, o3_hi), 18));
    out7 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_sub_epi32(tmp10_lo, o3_lo), 18),
                              _mm512_srai_epi32(_mm512_sub_epi32(tmp10_hi, o3_hi), 18));
    out1 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(tmp11_lo, o2_lo), 18),
                              _mm512_srai_epi32(_mm512_add_epi32(tmp11_hi, o2_hi), 18));
    out6 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_sub_epi32(tmp11_lo, o2_lo), 18),
                              _mm512_srai_epi32(_mm512_sub_epi32(tmp11_hi, o2_hi), 18));
    out2 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(tmp12_lo, o1_lo), 18),
                              _mm512_srai_epi32(_mm512_add_epi32(tmp12_hi, o1_hi), 18));
    out5 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_sub_epi32(tmp12_lo, o1_lo), 18),
                              _mm512_srai_epi32(_mm512_sub_epi32(tmp12_hi, o1_hi), 18));
    out3 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(tmp13_lo, o0_lo), 18),
                              _mm512_srai_epi32(_mm512_add_epi32(tmp13_hi, o0_hi), 18));
    out4 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_sub_epi32(tmp13_lo, o0_lo), 18),
                              _mm512_srai_epi32(_mm512_sub_epi32(tmp13_hi, o0_hi), 18));
}

// Algebraically fused Sparse 2x2 Pass 1 + in-lane transpose into (t0=col0, t1=col1).
LJ_FORCE_INLINE void dodct_pass1_sparse2x2_4blocks_soa(__m512i d0, __m512i d1,
                                                       __m512i& t0, __m512i& t1) noexcept {
    const __m512i p01  = _mm512_unpacklo_epi16(d0, d1);
    const __m512i tmp0 = _mm512_add_epi32(_mm512_madd_epi16(p01, pack16_zmm(8192, 0)), _mm512_set1_epi32(1024));

    const __m512i o0 = _mm512_madd_epi16(p01, pack16_zmm(0,  2260));
    const __m512i o1 = _mm512_madd_epi16(p01, pack16_zmm(0,  6437));
    const __m512i o2 = _mm512_madd_epi16(p01, pack16_zmm(0,  9633));
    const __m512i o3 = _mm512_madd_epi16(p01, pack16_zmm(0, 11363));

    const __m512i y0 = _mm512_srai_epi32(_mm512_add_epi32(tmp0, o3), 11);
    const __m512i y1 = _mm512_srai_epi32(_mm512_add_epi32(tmp0, o2), 11);
    const __m512i y2 = _mm512_srai_epi32(_mm512_add_epi32(tmp0, o1), 11);
    const __m512i y3 = _mm512_srai_epi32(_mm512_add_epi32(tmp0, o0), 11);
    const __m512i y4 = _mm512_srai_epi32(_mm512_sub_epi32(tmp0, o0), 11);
    const __m512i y5 = _mm512_srai_epi32(_mm512_sub_epi32(tmp0, o1), 11);
    const __m512i y6 = _mm512_srai_epi32(_mm512_sub_epi32(tmp0, o2), 11);
    const __m512i y7 = _mm512_srai_epi32(_mm512_sub_epi32(tmp0, o3), 11);

    const __m512i p0 = _mm512_unpacklo_epi32(y0, y1);
    const __m512i p1 = _mm512_unpacklo_epi32(y2, y3);
    const __m512i p2 = _mm512_unpacklo_epi32(y4, y5);
    const __m512i p3 = _mm512_unpacklo_epi32(y6, y7);

    t0 = _mm512_packs_epi32(_mm512_unpacklo_epi64(p0, p1), _mm512_unpacklo_epi64(p2, p3));
    t1 = _mm512_packs_epi32(_mm512_unpackhi_epi64(p0, p1), _mm512_unpackhi_epi64(p2, p3));
}

// Algebraically fused Sparse 2x2 Pass 2 (cols 2..7 are 0; both _lo and _hi rows computed).
LJ_FORCE_INLINE void dodct_pass2_sparse2x2_4blocks_soa(__m512i t0, __m512i t1,
                                                       __m512i& out0, __m512i& out1, __m512i& out2, __m512i& out3,
                                                       __m512i& out4, __m512i& out5, __m512i& out6, __m512i& out7) noexcept {
    const __m512i vbias  = _mm512_set1_epi32(131072);
    const __m512i p01_lo = _mm512_unpacklo_epi16(t0, t1);
    const __m512i p01_hi = _mm512_unpackhi_epi16(t0, t1);

    const __m512i w_dc    = pack16_zmm(8192, 0);
    const __m512i tmp0_lo = _mm512_add_epi32(_mm512_madd_epi16(p01_lo, w_dc), vbias);
    const __m512i tmp0_hi = _mm512_add_epi32(_mm512_madd_epi16(p01_hi, w_dc), vbias);

    const __m512i w_o0  = pack16_zmm(0,  2260);
    const __m512i w_o1  = pack16_zmm(0,  6437);
    const __m512i w_o2  = pack16_zmm(0,  9633);
    const __m512i w_o3  = pack16_zmm(0, 11363);
    const __m512i o0_lo = _mm512_madd_epi16(p01_lo, w_o0);
    const __m512i o0_hi = _mm512_madd_epi16(p01_hi, w_o0);
    const __m512i o1_lo = _mm512_madd_epi16(p01_lo, w_o1);
    const __m512i o1_hi = _mm512_madd_epi16(p01_hi, w_o1);
    const __m512i o2_lo = _mm512_madd_epi16(p01_lo, w_o2);
    const __m512i o2_hi = _mm512_madd_epi16(p01_hi, w_o2);
    const __m512i o3_lo = _mm512_madd_epi16(p01_lo, w_o3);
    const __m512i o3_hi = _mm512_madd_epi16(p01_hi, w_o3);

    out0 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(tmp0_lo, o3_lo), 18),
                              _mm512_srai_epi32(_mm512_add_epi32(tmp0_hi, o3_hi), 18));
    out7 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_sub_epi32(tmp0_lo, o3_lo), 18),
                              _mm512_srai_epi32(_mm512_sub_epi32(tmp0_hi, o3_hi), 18));
    out1 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(tmp0_lo, o2_lo), 18),
                              _mm512_srai_epi32(_mm512_add_epi32(tmp0_hi, o2_hi), 18));
    out6 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_sub_epi32(tmp0_lo, o2_lo), 18),
                              _mm512_srai_epi32(_mm512_sub_epi32(tmp0_hi, o2_hi), 18));
    out2 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(tmp0_lo, o1_lo), 18),
                              _mm512_srai_epi32(_mm512_add_epi32(tmp0_hi, o1_hi), 18));
    out5 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_sub_epi32(tmp0_lo, o1_lo), 18),
                              _mm512_srai_epi32(_mm512_sub_epi32(tmp0_hi, o1_hi), 18));
    out3 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_add_epi32(tmp0_lo, o0_lo), 18),
                              _mm512_srai_epi32(_mm512_add_epi32(tmp0_hi, o0_hi), 18));
    out4 = _mm512_packs_epi32(_mm512_srai_epi32(_mm512_sub_epi32(tmp0_lo, o0_lo), 18),
                              _mm512_srai_epi32(_mm512_sub_epi32(tmp0_hi, o0_hi), 18));
}

LJ_NOINLINE bool check_input_slow_4blocks_avx512(const int16_t* c0p, const int16_t* c1p,
                                               const int16_t* c2p, const int16_t* c3p,
                                               const QuantTableData& q,
                                               uint32_t active_mask, uint32_t rows) noexcept {
    const uint32_t r0_mask = active_mask | 0x01010101u;
    auto load_row = [&](size_t r_off, uint32_t lane_mask) noexcept -> __m512i {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c0p + r_off));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c1p + r_off));
        const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c2p + r_off));
        const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c3p + r_off));
        const __m256i v01 = _mm256_inserti128_si256(_mm256_castsi128_si256(v0), v1, 1);
        const __m256i v23 = _mm256_inserti128_si256(_mm256_castsi128_si256(v2), v3, 1);
        const __m512i v   = _mm512_inserti64x4(_mm512_castsi256_si512(v01), v23, 1);
        return (active_mask == 0xFFFFFFFFu) ? v : _mm512_maskz_mov_epi16(static_cast<__mmask32>(lane_mask), v);
    };
    if (q.safe_c_limit_32k > 0) {
        __m512i max_abs = _mm512_setzero_si512();
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t mask = (r == 0u) ? r0_mask : active_mask;
            max_abs = _mm512_max_epu16(max_abs, _mm512_abs_epi16(load_row(r * 8u, mask)));
        }
        if (_mm512_cmpgt_epu16_mask(max_abs, _mm512_set1_epi16(static_cast<int16_t>(q.safe_c_limit_32k))) == 0) {
            return true;
        }
    }
    __m512i bad_in = _mm512_setzero_si512();
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t mask = (r == 0u) ? r0_mask : active_mask;
        const __m512i cr = load_row(r * 8u, mask);
        const __m512i qr = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q.values + r * 8u)));
        const __m512i dr = _mm512_mullo_epi16(cr, qr);
        const __m512i hr = _mm512_xor_si512(_mm512_mulhi_epi16(cr, qr), _mm512_srai_epi16(dr, 15));
        bad_in = _mm512_or_si512(bad_in, _mm512_or_si512(_mm512_srai_epi16(qr, 15), hr));
    }
    return _mm512_test_epi16_mask(bad_in, bad_in) == 0;
}

LJ_FORCE_INLINE bool compute_4blocks_soa_outputs(const int16_t* c0p, const int16_t* c1p,
                                                const int16_t* c2p, const int16_t* c3p,
                                                const QuantTableData& q,
                                                BlockSparsity sp0, BlockSparsity sp1,
                                                BlockSparsity sp2, BlockSparsity sp3,
                                                __m512i& out0, __m512i& out1, __m512i& out2, __m512i& out3,
                                                __m512i& out4, __m512i& out5, __m512i& out6, __m512i& out7) noexcept {
    // DcOnly blocks have unzeroed c[1..63]; mask off AC lanes whenever a block is DcOnly.
    const uint32_t active_mask =
        (sp0 != BlockSparsity::DcOnly ? 0x000000FFu : 0u) |
        (sp1 != BlockSparsity::DcOnly ? 0x0000FF00u : 0u) |
        (sp2 != BlockSparsity::DcOnly ? 0x00FF0000u : 0u) |
        (sp3 != BlockSparsity::DcOnly ? 0xFF000000u : 0u);
    const uint32_t r0_mask = active_mask | 0x01010101u;

    auto dequant_row_4blks = [&](size_t r_off, uint32_t lane_mask) noexcept -> __m512i {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c0p + r_off));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c1p + r_off));
        const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c2p + r_off));
        const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c3p + r_off));
        const __m256i v01 = _mm256_inserti128_si256(_mm256_castsi128_si256(v0), v1, 1);
        const __m256i v23 = _mm256_inserti128_si256(_mm256_castsi128_si256(v2), v3, 1);
        const __m512i v   = _mm512_inserti64x4(_mm512_castsi256_si512(v01), v23, 1);
        const __m512i qv  = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q.values + r_off)));
        return _mm512_maskz_mullo_epi16(static_cast<__mmask32>(lane_mask), v, qv);
    };

    const bool all_2x2 = (sp0 == BlockSparsity::DcOnly || is_sparse_2x2(sp0)) &&
                         (sp1 == BlockSparsity::DcOnly || is_sparse_2x2(sp1)) &&
                         (sp2 == BlockSparsity::DcOnly || is_sparse_2x2(sp2)) &&
                         (sp3 == BlockSparsity::DcOnly || is_sparse_2x2(sp3));
    const bool all_4x4 = all_2x2 ||
                         ((sp0 == BlockSparsity::DcOnly || is_sparse_4x4(sp0)) &&
                          (sp1 == BlockSparsity::DcOnly || is_sparse_4x4(sp1)) &&
                          (sp2 == BlockSparsity::DcOnly || is_sparse_4x4(sp2)) &&
                          (sp3 == BlockSparsity::DcOnly || is_sparse_4x4(sp3)));
    const bool all_i8  = q.ac_i8_safe_32k &&
                         (sp0 == BlockSparsity::DcOnly || is_ac_i8_bounded(sp0)) &&
                         (sp1 == BlockSparsity::DcOnly || is_ac_i8_bounded(sp1)) &&
                         (sp2 == BlockSparsity::DcOnly || is_ac_i8_bounded(sp2)) &&
                         (sp3 == BlockSparsity::DcOnly || is_ac_i8_bounded(sp3));

    bool need_slow_in = true;
    if (all_i8) {
        const uint32_t lim2 = static_cast<uint32_t>(q.dc_safe_limit_32k) * 2u;
        const bool ok0 = static_cast<uint32_t>(static_cast<int32_t>(c0p[0]) + q.dc_safe_limit_32k) <= lim2;
        const bool ok1 = static_cast<uint32_t>(static_cast<int32_t>(c1p[0]) + q.dc_safe_limit_32k) <= lim2;
        const bool ok2 = static_cast<uint32_t>(static_cast<int32_t>(c2p[0]) + q.dc_safe_limit_32k) <= lim2;
        const bool ok3 = static_cast<uint32_t>(static_cast<int32_t>(c3p[0]) + q.dc_safe_limit_32k) <= lim2;
        need_slow_in = !(ok0 && ok1 && ok2 && ok3);
    }
    if (need_slow_in) [[unlikely]] {
        const uint32_t rows = all_2x2 ? 2u : (all_4x4 ? 4u : 8u);
        if (!check_input_slow_4blocks_avx512(c0p, c1p, c2p, c3p, q, active_mask, rows)) [[unlikely]] {
            return false;
        }
    }

    const __m512i bias_32k  = _mm512_set1_epi16(32767);
    const __m512i limit_32k = _mm512_set1_epi16(static_cast<int16_t>(65533u));

    if (all_2x2) {
        const __m512i d0 = dequant_row_4blks(0, r0_mask);
        const __m512i d1 = dequant_row_4blks(8, active_mask);

        __m512i t0, t1;
        dodct_pass1_sparse2x2_4blocks_soa(d0, d1, t0, t1);

        const __m512i umax = _mm512_max_epu16(_mm512_add_epi16(t0, bias_32k), _mm512_add_epi16(t1, bias_32k));
        if (_mm512_cmpgt_epu16_mask(umax, limit_32k) != 0) [[unlikely]] {
            return false;
        }
        dodct_pass2_sparse2x2_4blocks_soa(t0, t1, out0, out1, out2, out3, out4, out5, out6, out7);
    } else if (all_4x4) {
        const __m512i d0 = dequant_row_4blks( 0, r0_mask);
        const __m512i d1 = dequant_row_4blks( 8, active_mask);
        const __m512i d2 = dequant_row_4blks(16, active_mask);
        const __m512i d3 = dequant_row_4blks(24, active_mask);

        __m512i o0, o1, o2, o3, o4, o5, o6, o7;
        dodct_pass1_sparse4x4_4blocks_soa(d0, d1, d2, d3, o0, o1, o2, o3, o4, o5, o6, o7);

        __m512i t0, t1, t2, t3;
        transpose_4x8_half_4blocks_i16(o0, o1, o2, o3, o4, o5, o6, o7, t0, t1, t2, t3);

        const __m512i umax = _mm512_max_epu16(
            _mm512_max_epu16(_mm512_add_epi16(t0, bias_32k), _mm512_add_epi16(t1, bias_32k)),
            _mm512_max_epu16(_mm512_add_epi16(t2, bias_32k), _mm512_add_epi16(t3, bias_32k)));
        if (_mm512_cmpgt_epu16_mask(umax, limit_32k) != 0) [[unlikely]] {
            return false;
        }
        dodct_pass2_sparse4x4_4blocks_soa(t0, t1, t2, t3, out0, out1, out2, out3, out4, out5, out6, out7);
    } else {
        const __m512i d0 = dequant_row_4blks( 0, r0_mask);
        const __m512i d1 = dequant_row_4blks( 8, active_mask);
        const __m512i d2 = dequant_row_4blks(16, active_mask);
        const __m512i d3 = dequant_row_4blks(24, active_mask);
        const __m512i d4 = dequant_row_4blks(32, active_mask);
        const __m512i d5 = dequant_row_4blks(40, active_mask);
        const __m512i d6 = dequant_row_4blks(48, active_mask);
        const __m512i d7 = dequant_row_4blks(56, active_mask);

        __m512i o0, o1, o2, o3, o4, o5, o6, o7;
        dodct_pass_4blocks_soa(d0, d1, d2, d3, d4, d5, d6, d7, 11, 1024, o0, o1, o2, o3, o4, o5, o6, o7);

        __m512i t0, t1, t2, t3, t4, t5, t6, t7;
        transpose_8x8_4blocks_i16(o0, o1, o2, o3, o4, o5, o6, o7, t0, t1, t2, t3, t4, t5, t6, t7);

        const __m512i u01  = _mm512_max_epu16(_mm512_add_epi16(t0, bias_32k), _mm512_add_epi16(t1, bias_32k));
        const __m512i u23  = _mm512_max_epu16(_mm512_add_epi16(t2, bias_32k), _mm512_add_epi16(t3, bias_32k));
        const __m512i u45  = _mm512_max_epu16(_mm512_add_epi16(t4, bias_32k), _mm512_add_epi16(t5, bias_32k));
        const __m512i u67  = _mm512_max_epu16(_mm512_add_epi16(t6, bias_32k), _mm512_add_epi16(t7, bias_32k));
        const __m512i umax = _mm512_max_epu16(_mm512_max_epu16(u01, u23), _mm512_max_epu16(u45, u67));
        if (_mm512_cmpgt_epu16_mask(umax, limit_32k) != 0) [[unlikely]] {
            return false;
        }
        dodct_pass_4blocks_soa(t0, t1, t2, t3, t4, t5, t6, t7, 18, 131072, out0, out1, out2, out3, out4, out5, out6, out7);
    }
    return true;
}

template <typename SampleT, bool SignedCentered>
LJ_NOINLINE void idct_4blocks_soa_core(const int16_t* c0p, const int16_t* c1p,
                                       const int16_t* c2p, const int16_t* c3p,
                                       const QuantTableData& q,
                                       SampleT* out, size_t stride,
                                       BlockSparsity sp0, BlockSparsity sp1,
                                       BlockSparsity sp2, BlockSparsity sp3) noexcept {
    const uint32_t dc_mask =
        (sp0 == BlockSparsity::DcOnly ? 1u : 0u) |
        (sp1 == BlockSparsity::DcOnly ? 2u : 0u) |
        (sp2 == BlockSparsity::DcOnly ? 4u : 0u) |
        (sp3 == BlockSparsity::DcOnly ? 8u : 0u);
    const uint32_t dc_cnt = static_cast<uint32_t>(std::popcount(dc_mask));

    if (dc_mask == 15u) {
        const uint16_t q0 = q.values[0];
        const uint64_t f0 = dc_fill_qword<SampleT, SignedCentered>(c0p[0], q0);
        const uint64_t f1 = dc_fill_qword<SampleT, SignedCentered>(c1p[0], q0);
        const uint64_t f2 = dc_fill_qword<SampleT, SignedCentered>(c2p[0], q0);
        const uint64_t f3 = dc_fill_qword<SampleT, SignedCentered>(c3p[0], q0);
        const __m128i lo = _mm_set_epi64x(static_cast<int64_t>(f1), static_cast<int64_t>(f0));
        const __m128i hi = _mm_set_epi64x(static_cast<int64_t>(f3), static_cast<int64_t>(f2));
        const __m256i row = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        for (size_t r = 0; r < 8; ++r) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + r * stride), row);
        }
        return;
    }

    if (dc_cnt >= 2u) {
        const int16_t* const c_ptrs[4]{ c0p, c1p, c2p, c3p };
        const BlockSparsity sps[4]{ sp0, sp1, sp2, sp3 };
        SampleT* const d_ptrs[4]{ out + 0, out + 8, out + 16, out + 24 };
        uint32_t act[2]{};
        uint32_t n_act = 0;
        const uint16_t q0 = q.values[0];
        for (uint32_t i = 0; i < 4u; ++i) {
            if ((dc_mask & (1u << i)) != 0u) {
                const uint64_t f = dc_fill_qword<SampleT, SignedCentered>(c_ptrs[i][0], q0);
                for (size_t r = 0; r < 8; ++r) std::memcpy(d_ptrs[i] + r * stride, &f, 8);
            } else {
                act[n_act++] = i;
            }
        }
        if (n_act == 1u) {
            const uint32_t a = act[0];
            idct_1block_avx2_outline<SampleT, SignedCentered>(
                c_ptrs[a], q.values, d_ptrs[a], stride, sps[a],
                q.safe_c_limit, q.dc_safe_limit, q.ac_i8_safe);
        } else if (n_act == 2u) {
            const uint32_t a = act[0], b = act[1];
            idct_2blocks_impl<SampleT, SignedCentered>(
                c_ptrs[a], c_ptrs[b], q.values, q.values, d_ptrs[a], d_ptrs[b], stride,
                sps[a], sps[b], q.safe_c_limit, q.dc_safe_limit, q.dc_safe_limit, q.ac_i8_safe);
        }
        return;
    }

    __m512i out0, out1, out2, out3, out4, out5, out6, out7;
    if (!compute_4blocks_soa_outputs(c0p, c1p, c2p, c3p, q, sp0, sp1, sp2, sp3,
                                     out0, out1, out2, out3, out4, out5, out6, out7)) [[unlikely]] {
        idct_1block_exact_fallback<SampleT, SignedCentered>(c0p, q, out +  0, stride, sp0);
        idct_1block_exact_fallback<SampleT, SignedCentered>(c1p, q, out +  8, stride, sp1);
        idct_1block_exact_fallback<SampleT, SignedCentered>(c2p, q, out + 16, stride, sp2);
        idct_1block_exact_fallback<SampleT, SignedCentered>(c3p, q, out + 24, stride, sp3);
        return;
    }

    // 12-op in-lane byte transpose + 8 x 32-byte coalesced stores across all 4 blocks
    __m512i q04 = _mm512_packs_epi16(out0, out4);
    __m512i q15 = _mm512_packs_epi16(out1, out5);
    __m512i q26 = _mm512_packs_epi16(out2, out6);
    __m512i q37 = _mm512_packs_epi16(out3, out7);
    if constexpr (!SignedCentered) {
        const __m512i center = _mm512_set1_epi8(-128);
        q04 = _mm512_add_epi8(q04, center);
        q15 = _mm512_add_epi8(q15, center);
        q26 = _mm512_add_epi8(q26, center);
        q37 = _mm512_add_epi8(q37, center);
    }

    const __m512i u0 = _mm512_unpacklo_epi8(q04, q15);
    const __m512i u1 = _mm512_unpackhi_epi8(q04, q15);
    const __m512i u2 = _mm512_unpacklo_epi8(q26, q37);
    const __m512i u3 = _mm512_unpackhi_epi8(q26, q37);

    const __m512i v0 = _mm512_unpacklo_epi16(u0, u2);
    const __m512i v1 = _mm512_unpackhi_epi16(u0, u2);
    const __m512i v2 = _mm512_unpacklo_epi16(u1, u3);
    const __m512i v3 = _mm512_unpackhi_epi16(u1, u3);

    const __m512i row01 = _mm512_unpacklo_epi32(v0, v2);
    const __m512i row23 = _mm512_unpackhi_epi32(v0, v2);
    const __m512i row45 = _mm512_unpacklo_epi32(v1, v3);
    const __m512i row67 = _mm512_unpackhi_epi32(v1, v3);

    const __m512i perm_q = _mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0);
    const __m512i p01 = _mm512_permutexvar_epi64(perm_q, row01);
    const __m512i p23 = _mm512_permutexvar_epi64(perm_q, row23);
    const __m512i p45 = _mm512_permutexvar_epi64(perm_q, row45);
    const __m512i p67 = _mm512_permutexvar_epi64(perm_q, row67);

    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 0 * stride), _mm512_castsi512_si256(p01));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 1 * stride), _mm512_extracti64x4_epi64(p01, 1));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 2 * stride), _mm512_castsi512_si256(p23));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 3 * stride), _mm512_extracti64x4_epi64(p23, 1));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 4 * stride), _mm512_castsi512_si256(p45));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 5 * stride), _mm512_extracti64x4_epi64(p45, 1));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 6 * stride), _mm512_castsi512_si256(p67));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 7 * stride), _mm512_extracti64x4_epi64(p67, 1));
}

LJ_NOINLINE void idct_4blocks_soa_to_i16_rows_i8(const int16_t* c0p, const int16_t* c1p,
                                                 const int16_t* c2p, const int16_t* c3p,
                                                 const QuantTableData& q,
                                                 BlockSparsity sp0, BlockSparsity sp1,
                                                 BlockSparsity sp2, BlockSparsity sp3,
                                                 __m512i rows[8]) noexcept {
    if (sp0 == BlockSparsity::DcOnly && sp1 == BlockSparsity::DcOnly &&
        sp2 == BlockSparsity::DcOnly && sp3 == BlockSparsity::DcOnly) {
        const uint16_t q0 = q.values[0];
        auto dc_clamp_i16 = [q0](int16_t c0) noexcept -> int16_t {
            const int32_t s = static_cast<int32_t>((static_cast<int64_t>(c0) * q0 + 4) >> 3);
            return static_cast<int16_t>(::litejpeg::detail::clamp_i8(s));
        };
        const __m256i m01 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_set1_epi16(dc_clamp_i16(c0p[0]))),
            _mm_set1_epi16(dc_clamp_i16(c1p[0])), 1);
        const __m256i m23 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_set1_epi16(dc_clamp_i16(c2p[0]))),
            _mm_set1_epi16(dc_clamp_i16(c3p[0])), 1);
        const __m512i row_dc = _mm512_inserti64x4(_mm512_castsi256_si512(m01), m23, 1);
        for (uint32_t r = 0; r < 8u; ++r) rows[r] = row_dc;
        return;
    }

    __m512i out0, out1, out2, out3, out4, out5, out6, out7;
    if (!compute_4blocks_soa_outputs(c0p, c1p, c2p, c3p, q, sp0, sp1, sp2, sp3,
                                     out0, out1, out2, out3, out4, out5, out6, out7)) [[unlikely]] {
        alignas(64) int8_t tmp[8 * 32];
        idct_1block_exact_fallback<int8_t, true>(c0p, q, tmp +  0, 32u, sp0);
        idct_1block_exact_fallback<int8_t, true>(c1p, q, tmp +  8, 32u, sp1);
        idct_1block_exact_fallback<int8_t, true>(c2p, q, tmp + 16, 32u, sp2);
        idct_1block_exact_fallback<int8_t, true>(c3p, q, tmp + 24, 32u, sp3);
        for (uint32_t r = 0; r < 8u; ++r) {
            rows[r] = _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(tmp + r * 32u)));
        }
        return;
    }

    transpose_8x8_4blocks_i16(out0, out1, out2, out3, out4, out5, out6, out7,
                              rows[0], rows[1], rows[2], rows[3], rows[4], rows[5], rows[6], rows[7]);
    const __m512i c_min = _mm512_set1_epi16(-128);
    const __m512i c_max = _mm512_set1_epi16(127);
    for (uint32_t r = 0; r < 8u; ++r) {
        rows[r] = _mm512_max_epi16(_mm512_min_epi16(rows[r], c_max), c_min);
    }
}

// -----------------------------------------------------------------------------
// 2c. Exact 0-LSB 4-Block AVX-512 Reduced 4x4 & 2x2 ISLOW IDCT
// -----------------------------------------------------------------------------
LJ_FORCE_INLINE __m512i pair_words_512(__m512i a, __m512i b) noexcept {
    return _mm512_mask_blend_epi16(0xAAAAAAAAu, a, _mm512_slli_epi32(b, 16));
}

template <int Shift>
LJ_FORCE_INLINE void reduced_4x4_pass_512(__m512i dc, __m512i f1, __m512i f2, __m512i f3,
                                          __m512i f5, __m512i f6, __m512i f7,
                                          __m512i (&out)[4]) noexcept {
    const __m512i base  = _mm512_add_epi32(_mm512_slli_epi32(dc, 14), _mm512_set1_epi32(1 << (Shift - 1)));
    const __m512i even  = _mm512_madd_epi16(pair_words_512(f2, f6), pack16_zmm(15137, -6270));
    const __m512i f13   = pair_words_512(f1, f3);
    const __m512i f57   = pair_words_512(f5, f7);
    const __m512i outer = _mm512_add_epi32(_mm512_madd_epi16(f13, pack16_zmm(20995, 7373)),
                                           _mm512_madd_epi16(f57, pack16_zmm(-4926, -4176)));
    const __m512i inner = _mm512_add_epi32(_mm512_madd_epi16(f13, pack16_zmm(8697, -17799)),
                                           _mm512_madd_epi16(f57, pack16_zmm(11893, -1730)));
    const __m512i plus  = _mm512_add_epi32(base, even);
    const __m512i minus = _mm512_sub_epi32(base, even);
    out[0] = _mm512_srai_epi32(_mm512_add_epi32(plus, outer), Shift);
    out[3] = _mm512_srai_epi32(_mm512_sub_epi32(plus, outer), Shift);
    out[1] = _mm512_srai_epi32(_mm512_add_epi32(minus, inner), Shift);
    out[2] = _mm512_srai_epi32(_mm512_sub_epi32(minus, inner), Shift);
}

LJ_FORCE_INLINE __m512i dequant_row_pair_32(const int16_t* cA, const int16_t* cB, const uint16_t* q_row,
                                            uint16_t mask, __m512i& magnitudes) noexcept {
    const __m128i vA  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cA));
    const __m128i vB  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cB));
    const __m256i vAB = _mm256_inserti128_si256(_mm256_castsi128_si256(vA), vB, 1);
    const __m512i c32 = _mm512_maskz_cvtepi16_epi32(static_cast<__mmask16>(mask), vAB);
    const __m128i qr  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_row));
    const __m512i q32 = _mm512_cvtepu16_epi32(_mm256_inserti128_si256(_mm256_castsi128_si256(qr), qr, 1));
    const __m512i dq  = _mm512_mullo_epi32(c32, q32);
    magnitudes = _mm512_or_si512(magnitudes, _mm512_abs_epi32(dq));
    return dq;
}

LJ_FORCE_INLINE bool pass1_pair_4x4_avx512(const int16_t* cA, const int16_t* cB, const QuantTableData& q,
                                           BlockSparsity spA, BlockSparsity spB,
                                           __m512i& c04, __m512i& c15, __m512i& c26, __m512i& c37) noexcept {
    const uint16_t active_mask = static_cast<uint16_t>(
        (spA != BlockSparsity::DcOnly ? 0x00FFu : 0u) |
        (spB != BlockSparsity::DcOnly ? 0xFF00u : 0u));
    const uint16_t r0_mask = static_cast<uint16_t>(active_mask | 0x0101u);

    __m512i magnitudes = _mm512_setzero_si512();
    auto dq = [&](unsigned r, uint16_t mask) noexcept {
        return dequant_row_pair_32(cA + 8u * r, cB + 8u * r, q.values + 8u * r, mask, magnitudes);
    };
    const __m512i f0 = dq(0, r0_mask),     f1 = dq(1, active_mask),
                  f2 = dq(2, active_mask), f3 = dq(3, active_mask),
                  f5 = dq(5, active_mask), f6 = dq(6, active_mask),
                  f7 = dq(7, active_mask);
    const __m512i high_bits = _mm512_set1_epi32(~16383);
    if (_mm512_test_epi32_mask(magnitudes, high_bits) != 0u) [[unlikely]] return false;

    __m512i w[4];
    reduced_4x4_pass_512<12>(f0, f1, f2, f3, f5, f6, f7, w);
    const __m512i mag01 = _mm512_or_si512(_mm512_abs_epi32(w[0]), _mm512_abs_epi32(w[1]));
    const __m512i mag23 = _mm512_or_si512(_mm512_abs_epi32(w[2]), _mm512_abs_epi32(w[3]));
    if (_mm512_test_epi32_mask(_mm512_or_si512(mag01, mag23), high_bits) != 0u) [[unlikely]] return false;

    const __m512i a = _mm512_unpacklo_epi32(w[0], w[1]), b = _mm512_unpacklo_epi32(w[2], w[3]);
    const __m512i d = _mm512_unpackhi_epi32(w[0], w[1]), e = _mm512_unpackhi_epi32(w[2], w[3]);
    c04 = _mm512_unpacklo_epi64(a, b);
    c15 = _mm512_unpackhi_epi64(a, b);
    c26 = _mm512_unpacklo_epi64(d, e);
    c37 = _mm512_unpackhi_epi64(d, e);
    return true;
}

template <typename T>
LJ_NOINLINE void idct_4x4_4blocks_avx512(const int16_t* c0, const int16_t* c1,
                                         const int16_t* c2, const int16_t* c3,
                                         const QuantTableData& q, T* out, size_t stride,
                                         BlockSparsity sp0, BlockSparsity sp1,
                                         BlockSparsity sp2, BlockSparsity sp3) noexcept {
    if (sp0 == BlockSparsity::DcOnly && sp1 == BlockSparsity::DcOnly &&
        sp2 == BlockSparsity::DcOnly && sp3 == BlockSparsity::DcOnly) {
        const uint16_t q0 = q.values[0];
        auto d32 = [q0](int16_t v) noexcept -> int32_t {
            return static_cast<int32_t>(static_cast<uint32_t>(detail::dc_reduced_byte<T>(v, q0)) * 0x01010101u);
        };
        const __m128i row = _mm_set_epi32(d32(c3[0]), d32(c2[0]), d32(c1[0]), d32(c0[0]));
        for (size_t r = 0; r < 4u; ++r) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r * stride), row);
        }
        return;
    }

    __m512i c04A, c15A, c26A, c37A, c04B, c15B, c26B, c37B;
    if (!pass1_pair_4x4_avx512(c0, c1, q, sp0, sp1, c04A, c15A, c26A, c37A) ||
        !pass1_pair_4x4_avx512(c2, c3, q, sp2, sp3, c04B, c15B, c26B, c37B)) [[unlikely]] {
        detail::idct_4x4_1block_avx2<T>(c0, q, out +  0, stride, sp0);
        detail::idct_4x4_1block_avx2<T>(c1, q, out +  4, stride, sp1);
        detail::idct_4x4_1block_avx2<T>(c2, q, out +  8, stride, sp2);
        detail::idct_4x4_1block_avx2<T>(c3, q, out + 12, stride, sp3);
        return;
    }

    const __m512i f0 = _mm512_shuffle_i32x4(c04A, c04B, 0x88);
    const __m512i f1 = _mm512_shuffle_i32x4(c15A, c15B, 0x88);
    const __m512i f2 = _mm512_shuffle_i32x4(c26A, c26B, 0x88);
    const __m512i f3 = _mm512_shuffle_i32x4(c37A, c37B, 0x88);
    const __m512i f5 = _mm512_shuffle_i32x4(c15A, c15B, 0xDD);
    const __m512i f6 = _mm512_shuffle_i32x4(c26A, c26B, 0xDD);
    const __m512i f7 = _mm512_shuffle_i32x4(c37A, c37B, 0xDD);

    __m512i out_w[4];
    reduced_4x4_pass_512<19>(f0, f1, f2, f3, f5, f6, f7, out_w);
    const __m512i p01 = _mm512_packs_epi32(out_w[0], out_w[1]);
    const __m512i p23 = _mm512_packs_epi32(out_w[2], out_w[3]);
    __m512i bytes = _mm512_packs_epi16(p01, p23);
    if constexpr (!std::is_signed_v<T>) {
        bytes = _mm512_xor_si512(bytes, _mm512_set1_epi8(static_cast<char>(0x80)));
    }
    alignas(64) static constexpr uint8_t kPerm4x4[64] = {
        0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60,
        1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61,
        2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62,
        3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63
    };
    const __m512i rows = _mm512_permutexvar_epi8(_mm512_load_si512(kPerm4x4), bytes);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 0u * stride), _mm512_castsi512_si128(rows));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 1u * stride), _mm512_extracti32x4_epi32(rows, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2u * stride), _mm512_extracti32x4_epi32(rows, 2));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 3u * stride), _mm512_extracti32x4_epi32(rows, 3));
}

LJ_FORCE_INLINE bool pass1_pair_2x2_avx512(const int16_t* cA, const int16_t* cB, const QuantTableData& q,
                                           BlockSparsity spA, BlockSparsity spB,
                                           __m512i& w0, __m512i& w1) noexcept {
    const uint16_t active_mask = static_cast<uint16_t>(
        (spA != BlockSparsity::DcOnly ? 0x00FFu : 0u) |
        (spB != BlockSparsity::DcOnly ? 0xFF00u : 0u));
    const uint16_t r0_mask = static_cast<uint16_t>(active_mask | 0x0101u);

    __m512i magnitudes = _mm512_setzero_si512();
    auto dq = [&](unsigned r, uint16_t mask) noexcept {
        return dequant_row_pair_32(cA + 8u * r, cB + 8u * r, q.values + 8u * r, mask, magnitudes);
    };
    const __m512i f0 = dq(0, r0_mask),     f1 = dq(1, active_mask),
                  f3 = dq(3, active_mask), f5 = dq(5, active_mask),
                  f7 = dq(7, active_mask);
    const __m512i high_bits = _mm512_set1_epi32(~16383);
    if (_mm512_test_epi32_mask(magnitudes, high_bits) != 0u) [[unlikely]] return false;

    const __m512i base = _mm512_add_epi32(_mm512_slli_epi32(f0, 15), _mm512_set1_epi32(1 << 12));
    const __m512i odd  = _mm512_add_epi32(
        _mm512_madd_epi16(pair_words_512(f1, f3), pack16_zmm(29692, -10426)),
        _mm512_madd_epi16(pair_words_512(f5, f7), pack16_zmm(6967, -5906)));
    w0 = _mm512_srai_epi32(_mm512_add_epi32(base, odd), 13);
    w1 = _mm512_srai_epi32(_mm512_sub_epi32(base, odd), 13);
    return _mm512_test_epi32_mask(_mm512_or_si512(_mm512_abs_epi32(w0), _mm512_abs_epi32(w1)), high_bits) == 0u;
}

template <typename T>
LJ_NOINLINE void idct_2x2_4blocks_avx512(const int16_t* c0, const int16_t* c1,
                                         const int16_t* c2, const int16_t* c3,
                                         const QuantTableData& q, T* out, size_t stride,
                                         BlockSparsity sp0, BlockSparsity sp1,
                                         BlockSparsity sp2, BlockSparsity sp3) noexcept {
    if (sp0 == BlockSparsity::DcOnly && sp1 == BlockSparsity::DcOnly &&
        sp2 == BlockSparsity::DcOnly && sp3 == BlockSparsity::DcOnly) {
        const uint16_t q0 = q.values[0];
        auto d16 = [q0](int16_t v) noexcept -> uint64_t {
            return static_cast<uint64_t>(detail::dc_reduced_byte<T>(v, q0)) * 0x0101ULL;
        };
        const uint64_t fill = d16(c0[0]) | (d16(c1[0]) << 16) | (d16(c2[0]) << 32) | (d16(c3[0]) << 48);
        std::memcpy(out + 0u * stride, &fill, 8u);
        std::memcpy(out + 1u * stride, &fill, 8u);
        return;
    }

    __m512i w0A, w1A, w0B, w1B;
    if (!pass1_pair_2x2_avx512(c0, c1, q, sp0, sp1, w0A, w1A) ||
        !pass1_pair_2x2_avx512(c2, c3, q, sp2, sp3, w0B, w1B)) [[unlikely]] {
        detail::idct_2x2_1block_avx2<T>(c0, q, out + 0, stride, sp0);
        detail::idct_2x2_1block_avx2<T>(c1, q, out + 2, stride, sp1);
        detail::idct_2x2_1block_avx2<T>(c2, q, out + 4, stride, sp2);
        detail::idct_2x2_1block_avx2<T>(c3, q, out + 6, stride, sp3);
        return;
    }

    const __m512i u0A = _mm512_unpacklo_epi32(w0A, w1A);
    const __m512i u1A = _mm512_unpackhi_epi32(w0A, w1A);
    const __m512i u0B = _mm512_unpacklo_epi32(w0B, w1B);
    const __m512i u1B = _mm512_unpackhi_epi32(w0B, w1B);

    const __m512i idx0 = _mm512_set_epi64(0, 0, 0, 0, 12,  8, 4, 0);
    const __m512i idx1 = _mm512_set_epi64(0, 0, 0, 0, 13,  9, 5, 1);
    const __m512i idx3 = _mm512_set_epi64(0, 0, 0, 0, 15, 11, 7, 3);

    const __m256i f0 = _mm512_castsi512_si256(_mm512_permutex2var_epi64(u0A, idx0, u0B));
    const __m256i f1 = _mm512_castsi512_si256(_mm512_permutex2var_epi64(u0A, idx1, u0B));
    const __m256i f3 = _mm512_castsi512_si256(_mm512_permutex2var_epi64(u1A, idx1, u1B));
    const __m256i f5 = _mm512_castsi512_si256(_mm512_permutex2var_epi64(u0A, idx3, u0B));
    const __m256i f7 = _mm512_castsi512_si256(_mm512_permutex2var_epi64(u1A, idx3, u1B));

    __m256i out0, out1;
    detail::reduced_2x2_pass_256<20>(f0, f1, f3, f5, f7, out0, out1);
    const __m256i p32 = _mm256_packs_epi32(out0, out1);
    __m128i bytes = _mm_packs_epi16(_mm256_castsi256_si128(p32), _mm256_extracti128_si256(p32, 1));
    if constexpr (!std::is_signed_v<T>) {
        bytes = _mm_xor_si128(bytes, _mm_set1_epi8(static_cast<char>(0x80)));
    }
    const __m128i rows = _mm_shuffle_epi8(
        bytes, _mm_setr_epi8(0, 4, 2, 6, 8, 12, 10, 14, 1, 5, 3, 7, 9, 13, 11, 15));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 0u * stride), rows);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 1u * stride), _mm_unpackhi_epi64(rows, rows));
}

} // namespace

} // namespace litejpeg::kernels::x86
