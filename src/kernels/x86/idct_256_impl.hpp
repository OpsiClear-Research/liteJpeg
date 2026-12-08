// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "platform/compiler.hpp"
#include "entropy/fast_huffman_types.hpp"
#include "entropy/block_sparsity.hpp"
#include "kernels/scalar/scalar_kernels.hpp"

#include <immintrin.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace litejpeg::kernels::x86::detail {

// Exact 0-LSB 1-Block AVX2 16-bit vpmaddwd ISLOW 8x8 IDCT (4 YMMs)
// Shared between AVX2 and AVX-512 backends for 1-block paths.

LJ_FORCE_INLINE void transpose_4ymms_i16(__m256i out0_1, __m256i out3_2,
                                         __m256i out4_5, __m256i out7_6,
                                         __m256i& r0_4, __m256i& r1_5,
                                         __m256i& r2_6, __m256i& r3_7) noexcept {
    const __m256i t0 = _mm256_permute4x64_epi64(out0_1, 0xD8);
    const __m256i t1 = _mm256_permute4x64_epi64(out3_2, 0x72);
    const __m256i t2 = _mm256_permute4x64_epi64(out4_5, 0xD8);
    const __m256i t3 = _mm256_permute4x64_epi64(out7_6, 0x72);

    const __m256i p0 = _mm256_unpacklo_epi16(t0, t1);
    const __m256i p1 = _mm256_unpackhi_epi16(t0, t1);
    const __m256i p2 = _mm256_unpacklo_epi16(t2, t3);
    const __m256i p3 = _mm256_unpackhi_epi16(t2, t3);

    const __m256i q0 = _mm256_unpacklo_epi16(p0, p1);
    const __m256i q2 = _mm256_unpackhi_epi16(p0, p1);
    const __m256i q1 = _mm256_unpacklo_epi16(p2, p3);
    const __m256i q3 = _mm256_unpackhi_epi16(p2, p3);

    r0_4 = _mm256_unpacklo_epi64(q0, q1);
    r1_5 = _mm256_unpackhi_epi64(q0, q1);
    r2_6 = _mm256_unpacklo_epi64(q2, q3);
    r3_7 = _mm256_unpackhi_epi64(q2, q3);
}

LJ_FORCE_INLINE void dodct_pass_avx2(__m256i m0, __m256i m1, __m256i m2, __m256i m3,
                                     unsigned int round_shift, int32_t round_bias,
                                     __m256i& out0_1, __m256i& out3_2,
                                     __m256i& out4_5, __m256i& out7_6) noexcept {
    // [lo128=(10703,4433) | hi128=(-10704,4433)]
    const __m256i pw_even = _mm256_setr_epi16(
         10703, 4433,  10703, 4433,  10703, 4433,  10703, 4433,
        -10704, 4433, -10704, 4433, -10704, 4433, -10704, 4433);
    const __m256i pw_1_neg1 = _mm256_setr_epi16(
        1, 1, 1, 1, 1, 1, 1, 1,
       -1,-1,-1,-1,-1,-1,-1,-1);
    // [lo128=(-6436,9633) | hi128=(6437,9633)]
    const __m256i pw_z34 = _mm256_setr_epi16(
        -6436, 9633, -6436, 9633, -6436, 9633, -6436, 9633,
         6437, 9633,  6437, 9633,  6437, 9633,  6437, 9633);
    // [lo128=(-4927,-7373) | hi128=(-4176,-20995)]
    const __m256i pw_odd_01 = _mm256_setr_epi16(
        -4927,  -7373, -4927,  -7373, -4927,  -7373, -4927,  -7373,
        -4176, -20995, -4176, -20995, -4176, -20995, -4176, -20995);
    // [lo128=(-7373,4926) | hi128=(-20995,4177)]
    const __m256i pw_odd_32 = _mm256_setr_epi16(
         -7373, 4926,  -7373, 4926,  -7373, 4926,  -7373, 4926,
        -20995, 4177, -20995, 4177, -20995, 4177, -20995, 4177);

    const __m256i vbias = _mm256_set1_epi32(round_bias);
    const __m256i zero  = _mm256_setzero_si256();
    const int rs = static_cast<int>(round_shift);

    // Even part
    const __m256i m2_swap = _mm256_permute2x128_si256(m2, m2, 0x01);
    const __m256i tmp3_2L = _mm256_madd_epi16(_mm256_unpacklo_epi16(m2, m2_swap), pw_even);
    const __m256i tmp3_2H = _mm256_madd_epi16(_mm256_unpackhi_epi16(m2, m2_swap), pw_even);

    const __m256i m0_swap = _mm256_permute2x128_si256(m0, m0, 0x01);
    const __m256i s04     = _mm256_add_epi16(m0_swap, _mm256_sign_epi16(m0, pw_1_neg1));
    const __m256i tmp0_1L = _mm256_srai_epi32(_mm256_unpacklo_epi16(zero, s04), 3);
    const __m256i tmp0_1H = _mm256_srai_epi32(_mm256_unpackhi_epi16(zero, s04), 3);

    const __m256i tmp10_11L = _mm256_add_epi32(tmp0_1L, tmp3_2L);
    const __m256i tmp10_11H = _mm256_add_epi32(tmp0_1H, tmp3_2H);
    const __m256i tmp13_12L = _mm256_sub_epi32(tmp0_1L, tmp3_2L);
    const __m256i tmp13_12H = _mm256_sub_epi32(tmp0_1H, tmp3_2H);

    // Odd part
    const __m256i z34   = _mm256_add_epi16(m3, m1);
    const __m256i z43   = _mm256_permute2x128_si256(z34, z34, 0x01);
    const __m256i z3_4L = _mm256_madd_epi16(_mm256_unpacklo_epi16(z34, z43), pw_z34);
    const __m256i z3_4H = _mm256_madd_epi16(_mm256_unpackhi_epi16(z34, z43), pw_z34);

    const __m256i m1_swap  = _mm256_permute2x128_si256(m1, m1, 0x01);
    const __m256i in71_53L = _mm256_unpacklo_epi16(m3, m1_swap);
    const __m256i in71_53H = _mm256_unpackhi_epi16(m3, m1_swap);

    const __m256i o0_1L = _mm256_add_epi32(_mm256_madd_epi16(in71_53L, pw_odd_01), z3_4L);
    const __m256i o0_1H = _mm256_add_epi32(_mm256_madd_epi16(in71_53H, pw_odd_01), z3_4H);

    const __m256i z4_3L = _mm256_permute2x128_si256(z3_4L, z3_4L, 0x01);
    const __m256i z4_3H = _mm256_permute2x128_si256(z3_4H, z3_4H, 0x01);
    const __m256i o3_2L = _mm256_add_epi32(_mm256_madd_epi16(in71_53L, pw_odd_32), z4_3L);
    const __m256i o3_2H = _mm256_add_epi32(_mm256_madd_epi16(in71_53H, pw_odd_32), z4_3H);

    out0_1 = _mm256_packs_epi32(
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(tmp10_11L, o3_2L), vbias), rs),
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(tmp10_11H, o3_2H), vbias), rs));
    out7_6 = _mm256_packs_epi32(
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(tmp10_11L, o3_2L), vbias), rs),
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(tmp10_11H, o3_2H), vbias), rs));
    out3_2 = _mm256_packs_epi32(
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(tmp13_12L, o0_1L), vbias), rs),
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(tmp13_12H, o0_1H), vbias), rs));
    out4_5 = _mm256_packs_epi32(
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(tmp13_12L, o0_1L), vbias), rs),
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(tmp13_12H, o0_1H), vbias), rs));
}

LJ_FORCE_INLINE __m256i check_range_16k_i16_avx2(__m256i v) noexcept {
    return _mm256_xor_si256(_mm256_srai_epi16(v, 14), _mm256_srai_epi16(v, 15));
}

// Sparse 4x4 Pass 1 (vertical): input cols 4..7 and rows 4..7 are all 0,
// so output H half (cols 4..7) is identically 0!
LJ_FORCE_INLINE void dodct_pass1_sparse4x4_avx2(__m256i m0, __m256i m1, __m256i m2,
                                                __m256i& out0_1, __m256i& out3_2,
                                                __m256i& out4_5, __m256i& out7_6) noexcept {
    const __m256i pw_even = _mm256_setr_epi16(
         10703, 4433,  10703, 4433,  10703, 4433,  10703, 4433,
        -10704, 4433, -10704, 4433, -10704, 4433, -10704, 4433);
    const __m256i pw_z34 = _mm256_setr_epi16(
        -6436, 9633, -6436, 9633, -6436, 9633, -6436, 9633,
         6437, 9633,  6437, 9633,  6437, 9633,  6437, 9633);
    const __m256i pw_odd_01 = _mm256_setr_epi16(
        -4927,  -7373, -4927,  -7373, -4927,  -7373, -4927,  -7373,
        -4176, -20995, -4176, -20995, -4176, -20995, -4176, -20995);
    const __m256i pw_odd_32 = _mm256_setr_epi16(
         -7373, 4926,  -7373, 4926,  -7373, 4926,  -7373, 4926,
        -20995, 4177, -20995, 4177, -20995, 4177, -20995, 4177);

    const __m256i vbias = _mm256_set1_epi32(1024);
    const __m256i zero  = _mm256_setzero_si256();

    const __m256i m2_swap   = _mm256_permute2x128_si256(zero, m2, 0x20);
    const __m256i tmp3_2L   = _mm256_madd_epi16(_mm256_unpacklo_epi16(m2, m2_swap), pw_even);
    const __m256i s04       = _mm256_permute2x128_si256(m0, m0, 0x00);
    const __m256i tmp0_1L   = _mm256_srai_epi32(_mm256_unpacklo_epi16(zero, s04), 3);
    const __m256i tmp10_11L = _mm256_add_epi32(tmp0_1L, tmp3_2L);
    const __m256i tmp13_12L = _mm256_sub_epi32(tmp0_1L, tmp3_2L);

    const __m256i m1_swap  = _mm256_permute2x128_si256(m1, m1, 0x01);
    const __m256i z3_4L    = _mm256_madd_epi16(_mm256_unpacklo_epi16(m1, m1_swap), pw_z34);
    const __m256i in71_53L = _mm256_unpacklo_epi16(zero, m1_swap);
    const __m256i o0_1L    = _mm256_add_epi32(_mm256_madd_epi16(in71_53L, pw_odd_01), z3_4L);
    const __m256i z4_3L    = _mm256_permute2x128_si256(z3_4L, z3_4L, 0x01);
    const __m256i o3_2L    = _mm256_add_epi32(_mm256_madd_epi16(in71_53L, pw_odd_32), z4_3L);

    out0_1 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(tmp10_11L, o3_2L), vbias), 11), zero);
    out7_6 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(tmp10_11L, o3_2L), vbias), 11), zero);
    out3_2 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(tmp13_12L, o0_1L), vbias), 11), zero);
    out4_5 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(tmp13_12L, o0_1L), vbias), 11), zero);
}

// Sparse 4x4 Pass 2 (horizontal): cols 4..7 (m3 and hi128 of m0, m2) are 0; both L and H rows computed.
LJ_FORCE_INLINE void dodct_pass2_sparse4x4_avx2(__m256i m0, __m256i m1, __m256i m2,
                                                __m256i& out0_1, __m256i& out3_2,
                                                __m256i& out4_5, __m256i& out7_6) noexcept {
    const __m256i pw_even = _mm256_setr_epi16(
         10703, 4433,  10703, 4433,  10703, 4433,  10703, 4433,
        -10704, 4433, -10704, 4433, -10704, 4433, -10704, 4433);
    const __m256i pw_z34 = _mm256_setr_epi16(
        -6436, 9633, -6436, 9633, -6436, 9633, -6436, 9633,
         6437, 9633,  6437, 9633,  6437, 9633,  6437, 9633);
    const __m256i pw_odd_01 = _mm256_setr_epi16(
        -4927,  -7373, -4927,  -7373, -4927,  -7373, -4927,  -7373,
        -4176, -20995, -4176, -20995, -4176, -20995, -4176, -20995);
    const __m256i pw_odd_32 = _mm256_setr_epi16(
         -7373, 4926,  -7373, 4926,  -7373, 4926,  -7373, 4926,
        -20995, 4177, -20995, 4177, -20995, 4177, -20995, 4177);

    const __m256i vbias = _mm256_set1_epi32(131072);
    const __m256i zero  = _mm256_setzero_si256();

    const __m256i m2_swap = _mm256_permute2x128_si256(zero, m2, 0x20);
    const __m256i tmp3_2L = _mm256_madd_epi16(_mm256_unpacklo_epi16(m2, m2_swap), pw_even);
    const __m256i tmp3_2H = _mm256_madd_epi16(_mm256_unpackhi_epi16(m2, m2_swap), pw_even);

    const __m256i s04     = _mm256_permute2x128_si256(m0, m0, 0x00);
    const __m256i tmp0_1L = _mm256_srai_epi32(_mm256_unpacklo_epi16(zero, s04), 3);
    const __m256i tmp0_1H = _mm256_srai_epi32(_mm256_unpackhi_epi16(zero, s04), 3);

    const __m256i tmp10_11L = _mm256_add_epi32(tmp0_1L, tmp3_2L);
    const __m256i tmp10_11H = _mm256_add_epi32(tmp0_1H, tmp3_2H);
    const __m256i tmp13_12L = _mm256_sub_epi32(tmp0_1L, tmp3_2L);
    const __m256i tmp13_12H = _mm256_sub_epi32(tmp0_1H, tmp3_2H);

    const __m256i z43   = _mm256_permute2x128_si256(m1, m1, 0x01);
    const __m256i z3_4L = _mm256_madd_epi16(_mm256_unpacklo_epi16(m1, z43), pw_z34);
    const __m256i z3_4H = _mm256_madd_epi16(_mm256_unpackhi_epi16(m1, z43), pw_z34);

    const __m256i in71_53L = _mm256_unpacklo_epi16(zero, z43);
    const __m256i in71_53H = _mm256_unpackhi_epi16(zero, z43);

    const __m256i o0_1L = _mm256_add_epi32(_mm256_madd_epi16(in71_53L, pw_odd_01), z3_4L);
    const __m256i o0_1H = _mm256_add_epi32(_mm256_madd_epi16(in71_53H, pw_odd_01), z3_4H);

    const __m256i z4_3L = _mm256_permute2x128_si256(z3_4L, z3_4L, 0x01);
    const __m256i z4_3H = _mm256_permute2x128_si256(z3_4H, z3_4H, 0x01);
    const __m256i o3_2L = _mm256_add_epi32(_mm256_madd_epi16(in71_53L, pw_odd_32), z4_3L);
    const __m256i o3_2H = _mm256_add_epi32(_mm256_madd_epi16(in71_53H, pw_odd_32), z4_3H);

    out0_1 = _mm256_packs_epi32(
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(tmp10_11L, o3_2L), vbias), 18),
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(tmp10_11H, o3_2H), vbias), 18));
    out7_6 = _mm256_packs_epi32(
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(tmp10_11L, o3_2L), vbias), 18),
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(tmp10_11H, o3_2H), vbias), 18));
    out3_2 = _mm256_packs_epi32(
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(tmp13_12L, o0_1L), vbias), 18),
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(tmp13_12H, o0_1H), vbias), 18));
    out4_5 = _mm256_packs_epi32(
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(tmp13_12L, o0_1L), vbias), 18),
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(tmp13_12H, o0_1H), vbias), 18));
}

template <typename SampleT, bool SignedCentered>
static LJ_FORCE_INLINE void idct_1block_avx2_impl(const int16_t* c, const uint16_t* q,
                                           SampleT* out, size_t stride, BlockSparsity sp,
                                           uint16_t safe_c_limit = 0,
                                           uint16_t dc_safe_limit = 0,
                                           bool ac_i8_safe = false) noexcept {
    if (sp == BlockSparsity::DcOnly) {
        const int32_t s = static_cast<int32_t>((static_cast<int64_t>(c[0]) * q[0] + 4) >> 3);
        uint64_t fill = 0;
        if constexpr (SignedCentered) {
            fill = static_cast<uint64_t>(static_cast<uint8_t>(::litejpeg::detail::clamp_i8(s))) * 0x0101010101010101ULL;
        } else {
            fill = static_cast<uint64_t>(::litejpeg::detail::clamp_u8(s + 128)) * 0x0101010101010101ULL;
        }
        for (size_t r = 0; r < 8; ++r) std::memcpy(out + r * stride, &fill, 8);
        return;
    }

    __m256i out0_1, out3_2, out4_5, out7_6;
    __m256i r0_4, r1_5, r2_6, r3_7;

    if (is_sparse_4x4(sp)) {
        const __m256i c01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + 0));
        const __m256i c23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + 16));
        const __m256i q01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 0));
        const __m256i q23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 16));

        const __m256i d01 = _mm256_mullo_epi16(c01, q01);
        const __m256i d23 = _mm256_mullo_epi16(c23, q23);

        bool need_slow_in = true;
        if (ac_i8_safe && is_ac_i8_bounded(sp)) {
            need_slow_in = (static_cast<uint32_t>(static_cast<int32_t>(c[0]) + static_cast<int32_t>(dc_safe_limit)) >
                            static_cast<uint32_t>(dc_safe_limit) * 2u);
        } else if (safe_c_limit > 0) {
            const __m256i max_abs = _mm256_max_epu16(_mm256_abs_epi16(c01), _mm256_abs_epi16(c23));
            const __m256i over = _mm256_subs_epu16(max_abs, _mm256_set1_epi16(static_cast<int16_t>(safe_c_limit)));
            need_slow_in = (_mm256_testz_si256(over, over) == 0);
        }
        if (need_slow_in) [[unlikely]] {
            const __m256i q_hi = _mm256_or_si256(q01, q23);
            const __m256i h01  = _mm256_xor_si256(_mm256_mulhi_epi16(c01, q01), _mm256_srai_epi16(d01, 15));
            const __m256i h23  = _mm256_xor_si256(_mm256_mulhi_epi16(c23, q23), _mm256_srai_epi16(d23, 15));
            const __m256i bad_in = _mm256_or_si256(
                _mm256_srai_epi16(q_hi, 15),
                _mm256_or_si256(
                    _mm256_or_si256(h01, h23),
                    _mm256_or_si256(check_range_16k_i16_avx2(d01), check_range_16k_i16_avx2(d23))));
            if (!_mm256_testz_si256(bad_in, bad_in)) [[unlikely]] {
                if constexpr (SignedCentered) scalar::idct_8x8_islow_i8(c, q, out, stride);
                else scalar::idct_8x8_islow_u8(c, q, out, stride);
                return;
            }
        }

        const __m256i m0 = _mm256_zextsi128_si256(_mm256_castsi256_si128(d01));
        const __m256i m2 = _mm256_zextsi128_si256(_mm256_castsi256_si128(d23));
        const __m256i m1 = _mm256_permute2x128_si256(d23, d01, 0x31);
        dodct_pass1_sparse4x4_avx2(m0, m1, m2, out0_1, out3_2, out4_5, out7_6);
        transpose_4ymms_i16(out0_1, out3_2, out4_5, out7_6, r0_4, r1_5, r2_6, r3_7);

        const __m256i bias_16k = _mm256_set1_epi16(16384);
        const __m256i any_bad = _mm256_or_si256(
            _mm256_or_si256(_mm256_add_epi16(r0_4, bias_16k), _mm256_add_epi16(r1_5, bias_16k)),
            _mm256_or_si256(_mm256_add_epi16(r2_6, bias_16k), _mm256_add_epi16(r3_7, bias_16k)));
        if ((static_cast<uint32_t>(_mm256_movemask_epi8(any_bad)) & 0xAAAAAAAAu) != 0u) [[unlikely]] {
            if constexpr (SignedCentered) scalar::idct_8x8_islow_i8(c, q, out, stride);
            else scalar::idct_8x8_islow_u8(c, q, out, stride);
            return;
        }

        const __m256i p2_m1 = _mm256_permute2x128_si256(r3_7, r1_5, 0x20);
        dodct_pass2_sparse4x4_avx2(r0_4, p2_m1, r2_6, out0_1, out3_2, out4_5, out7_6);
        transpose_4ymms_i16(out0_1, out3_2, out4_5, out7_6, r0_4, r1_5, r2_6, r3_7);
    } else {
        const __m256i c01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + 0));
        const __m256i c23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + 16));
        const __m256i c45 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + 32));
        const __m256i c67 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + 48));

        const __m256i q01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 0));
        const __m256i q23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 16));
        const __m256i q45 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32));
        const __m256i q67 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 48));

        const __m256i d01 = _mm256_mullo_epi16(c01, q01);
        const __m256i d23 = _mm256_mullo_epi16(c23, q23);
        const __m256i d45 = _mm256_mullo_epi16(c45, q45);
        const __m256i d67 = _mm256_mullo_epi16(c67, q67);

        bool need_slow_in = true;
        if (ac_i8_safe && is_ac_i8_bounded(sp)) {
            need_slow_in = (static_cast<uint32_t>(static_cast<int32_t>(c[0]) + static_cast<int32_t>(dc_safe_limit)) >
                            static_cast<uint32_t>(dc_safe_limit) * 2u);
        } else if (safe_c_limit > 0) {
            const __m256i max_abs = _mm256_max_epu16(
                _mm256_max_epu16(_mm256_abs_epi16(c01), _mm256_abs_epi16(c23)),
                _mm256_max_epu16(_mm256_abs_epi16(c45), _mm256_abs_epi16(c67)));
            const __m256i over = _mm256_subs_epu16(max_abs, _mm256_set1_epi16(static_cast<int16_t>(safe_c_limit)));
            need_slow_in = (_mm256_testz_si256(over, over) == 0);
        }
        if (need_slow_in) [[unlikely]] {
            const __m256i q_hi_bit = _mm256_or_si256(_mm256_or_si256(q01, q23), _mm256_or_si256(q45, q67));
            const __m256i h01 = _mm256_xor_si256(_mm256_mulhi_epi16(c01, q01), _mm256_srai_epi16(d01, 15));
            const __m256i h23 = _mm256_xor_si256(_mm256_mulhi_epi16(c23, q23), _mm256_srai_epi16(d23, 15));
            const __m256i h45 = _mm256_xor_si256(_mm256_mulhi_epi16(c45, q45), _mm256_srai_epi16(d45, 15));
            const __m256i h67 = _mm256_xor_si256(_mm256_mulhi_epi16(c67, q67), _mm256_srai_epi16(d67, 15));

            const __m256i bad_in = _mm256_or_si256(
                _mm256_srai_epi16(q_hi_bit, 15),
                _mm256_or_si256(
                    _mm256_or_si256(h01, h23),
                    _mm256_or_si256(
                        _mm256_or_si256(h45, h67),
                        _mm256_or_si256(
                            _mm256_or_si256(check_range_16k_i16_avx2(d01), check_range_16k_i16_avx2(d23)),
                            _mm256_or_si256(check_range_16k_i16_avx2(d45), check_range_16k_i16_avx2(d67))))));

            if (!_mm256_testz_si256(bad_in, bad_in)) [[unlikely]] {
                if constexpr (SignedCentered) scalar::idct_8x8_islow_i8(c, q, out, stride);
                else scalar::idct_8x8_islow_u8(c, q, out, stride);
                return;
            }
        }

        __m256i m0 = _mm256_permute2x128_si256(d01, d45, 0x20);
        __m256i m1 = _mm256_permute2x128_si256(d23, d01, 0x31);
        __m256i m2 = _mm256_permute2x128_si256(d23, d67, 0x20);
        __m256i m3 = _mm256_permute2x128_si256(d67, d45, 0x31);

        dodct_pass_avx2(m0, m1, m2, m3, 11, 1024, out0_1, out3_2, out4_5, out7_6);
        transpose_4ymms_i16(out0_1, out3_2, out4_5, out7_6, r0_4, r1_5, r2_6, r3_7);

        const __m256i bias_16k = _mm256_set1_epi16(16384);
        const __m256i any_bad = _mm256_or_si256(
            _mm256_or_si256(_mm256_add_epi16(r0_4, bias_16k), _mm256_add_epi16(r1_5, bias_16k)),
            _mm256_or_si256(_mm256_add_epi16(r2_6, bias_16k), _mm256_add_epi16(r3_7, bias_16k)));
        if ((static_cast<uint32_t>(_mm256_movemask_epi8(any_bad)) & 0xAAAAAAAAu) != 0u) [[unlikely]] {
            if constexpr (SignedCentered) scalar::idct_8x8_islow_i8(c, q, out, stride);
            else scalar::idct_8x8_islow_u8(c, q, out, stride);
            return;
        }

        m0 = r0_4;
        m2 = r2_6;
        m1 = _mm256_permute2x128_si256(r3_7, r1_5, 0x20);
        m3 = _mm256_permute2x128_si256(r3_7, r1_5, 0x31);

        dodct_pass_avx2(m0, m1, m2, m3, 18, 131072, out0_1, out3_2, out4_5, out7_6);
        transpose_4ymms_i16(out0_1, out3_2, out4_5, out7_6, r0_4, r1_5, r2_6, r3_7);
    }

    __m256i p01_45 = _mm256_packs_epi16(r0_4, r1_5);
    __m256i p23_67 = _mm256_packs_epi16(r2_6, r3_7);
    if constexpr (!SignedCentered) {
        const __m256i center = _mm256_set1_epi8(-128);
        p01_45 = _mm256_add_epi8(p01_45, center);
        p23_67 = _mm256_add_epi8(p23_67, center);
    }

    const __m128i d0_1 = _mm256_castsi256_si128(p01_45);
    const __m128i d4_5 = _mm256_extracti128_si256(p01_45, 1);
    const __m128i d2_3 = _mm256_castsi256_si128(p23_67);
    const __m128i d6_7 = _mm256_extracti128_si256(p23_67, 1);

    _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 0 * stride), d0_1);
    _mm_storeh_pi(reinterpret_cast<__m64*>(out + 1 * stride), _mm_castsi128_ps(d0_1));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 2 * stride), d2_3);
    _mm_storeh_pi(reinterpret_cast<__m64*>(out + 3 * stride), _mm_castsi128_ps(d2_3));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 4 * stride), d4_5);
    _mm_storeh_pi(reinterpret_cast<__m64*>(out + 5 * stride), _mm_castsi128_ps(d4_5));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 6 * stride), d6_7);
    _mm_storeh_pi(reinterpret_cast<__m64*>(out + 7 * stride), _mm_castsi128_ps(d6_7));
}

// -----------------------------------------------------------------------------
// Exact 0-LSB 2-Block Planar SoA AVX2 ISLOW 8x8 IDCT (Zero vperm2i128 in Passes!)
// Layout: lo128 = Block A, hi128 = Block B, shared quant q broadcast via 128b
// -----------------------------------------------------------------------------
LJ_FORCE_INLINE __m256i pack16_ymm(int16_t a, int16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(static_cast<uint16_t>(a)) |
                       (static_cast<uint32_t>(static_cast<uint16_t>(b)) << 16);
    return _mm256_set1_epi32(static_cast<int32_t>(u));
}

LJ_FORCE_INLINE void transpose_8x8_2blocks_i16(__m256i out0, __m256i out1, __m256i out2, __m256i out3,
                                               __m256i out4, __m256i out5, __m256i out6, __m256i out7,
                                               __m256i& c0, __m256i& c1, __m256i& c2, __m256i& c3,
                                               __m256i& c4, __m256i& c5, __m256i& c6, __m256i& c7) noexcept {
    const __m256i a0 = _mm256_unpacklo_epi16(out0, out1);
    const __m256i a1 = _mm256_unpackhi_epi16(out0, out1);
    const __m256i a2 = _mm256_unpacklo_epi16(out2, out3);
    const __m256i a3 = _mm256_unpackhi_epi16(out2, out3);
    const __m256i a4 = _mm256_unpacklo_epi16(out4, out5);
    const __m256i a5 = _mm256_unpackhi_epi16(out4, out5);
    const __m256i a6 = _mm256_unpacklo_epi16(out6, out7);
    const __m256i a7 = _mm256_unpackhi_epi16(out6, out7);

    const __m256i b0 = _mm256_unpacklo_epi32(a0, a2);
    const __m256i b1 = _mm256_unpackhi_epi32(a0, a2);
    const __m256i b2 = _mm256_unpacklo_epi32(a1, a3);
    const __m256i b3 = _mm256_unpackhi_epi32(a1, a3);
    const __m256i b4 = _mm256_unpacklo_epi32(a4, a6);
    const __m256i b5 = _mm256_unpackhi_epi32(a4, a6);
    const __m256i b6 = _mm256_unpacklo_epi32(a5, a7);
    const __m256i b7 = _mm256_unpackhi_epi32(a5, a7);

    c0 = _mm256_unpacklo_epi64(b0, b4);
    c1 = _mm256_unpackhi_epi64(b0, b4);
    c2 = _mm256_unpacklo_epi64(b1, b5);
    c3 = _mm256_unpackhi_epi64(b1, b5);
    c4 = _mm256_unpacklo_epi64(b2, b6);
    c5 = _mm256_unpackhi_epi64(b2, b6);
    c6 = _mm256_unpacklo_epi64(b3, b7);
    c7 = _mm256_unpackhi_epi64(b3, b7);
}

LJ_FORCE_INLINE void transpose_4x8_half_2blocks_i16(__m256i out0, __m256i out1, __m256i out2, __m256i out3,
                                                    __m256i out4, __m256i out5, __m256i out6, __m256i out7,
                                                    __m256i& c0, __m256i& c1, __m256i& c2, __m256i& c3) noexcept {
    const __m256i a0 = _mm256_unpacklo_epi16(out0, out1);
    const __m256i a2 = _mm256_unpacklo_epi16(out2, out3);
    const __m256i a4 = _mm256_unpacklo_epi16(out4, out5);
    const __m256i a6 = _mm256_unpacklo_epi16(out6, out7);

    const __m256i b0 = _mm256_unpacklo_epi32(a0, a2);
    const __m256i b1 = _mm256_unpackhi_epi32(a0, a2);
    const __m256i b4 = _mm256_unpacklo_epi32(a4, a6);
    const __m256i b5 = _mm256_unpackhi_epi32(a4, a6);

    c0 = _mm256_unpacklo_epi64(b0, b4);
    c1 = _mm256_unpackhi_epi64(b0, b4);
    c2 = _mm256_unpacklo_epi64(b1, b5);
    c3 = _mm256_unpackhi_epi64(b1, b5);
}

LJ_FORCE_INLINE void dodct_pass_2blocks_soa_avx2(__m256i in0, __m256i in1, __m256i in2, __m256i in3,
                                                 __m256i in4, __m256i in5, __m256i in6, __m256i in7,
                                                 int rs, int32_t round_bias,
                                                 __m256i& out0, __m256i& out1, __m256i& out2, __m256i& out3,
                                                 __m256i& out4, __m256i& out5, __m256i& out6, __m256i& out7) noexcept {
    // Overflow-free direct 4x4 vpmaddwd ISLOW pass for full int16 inputs in [-32767, +32767].
    const __m256i vbias = _mm256_set1_epi32(round_bias);

    const __m256i p04_lo  = _mm256_unpacklo_epi16(in0, in4);
    const __m256i p04_hi  = _mm256_unpackhi_epi16(in0, in4);
    const __m256i tmp0_lo = _mm256_add_epi32(_mm256_madd_epi16(p04_lo, pack16_ymm(8192,  8192)), vbias);
    const __m256i tmp0_hi = _mm256_add_epi32(_mm256_madd_epi16(p04_hi, pack16_ymm(8192,  8192)), vbias);
    const __m256i tmp1_lo = _mm256_add_epi32(_mm256_madd_epi16(p04_lo, pack16_ymm(8192, -8192)), vbias);
    const __m256i tmp1_hi = _mm256_add_epi32(_mm256_madd_epi16(p04_hi, pack16_ymm(8192, -8192)), vbias);

    const __m256i p26_lo  = _mm256_unpacklo_epi16(in2, in6);
    const __m256i p26_hi  = _mm256_unpackhi_epi16(in2, in6);
    const __m256i tmp2_lo = _mm256_madd_epi16(p26_lo, pack16_ymm( 4433, -10704));
    const __m256i tmp2_hi = _mm256_madd_epi16(p26_hi, pack16_ymm( 4433, -10704));
    const __m256i tmp3_lo = _mm256_madd_epi16(p26_lo, pack16_ymm(10703,   4433));
    const __m256i tmp3_hi = _mm256_madd_epi16(p26_hi, pack16_ymm(10703,   4433));

    const __m256i tmp10_lo = _mm256_add_epi32(tmp0_lo, tmp3_lo);
    const __m256i tmp10_hi = _mm256_add_epi32(tmp0_hi, tmp3_hi);
    const __m256i tmp13_lo = _mm256_sub_epi32(tmp0_lo, tmp3_lo);
    const __m256i tmp13_hi = _mm256_sub_epi32(tmp0_hi, tmp3_hi);
    const __m256i tmp11_lo = _mm256_add_epi32(tmp1_lo, tmp2_lo);
    const __m256i tmp11_hi = _mm256_add_epi32(tmp1_hi, tmp2_hi);
    const __m256i tmp12_lo = _mm256_sub_epi32(tmp1_lo, tmp2_lo);
    const __m256i tmp12_hi = _mm256_sub_epi32(tmp1_hi, tmp2_hi);

    const __m256i p13_lo = _mm256_unpacklo_epi16(in1, in3);
    const __m256i p13_hi = _mm256_unpackhi_epi16(in1, in3);
    const __m256i p57_lo = _mm256_unpacklo_epi16(in5, in7);
    const __m256i p57_hi = _mm256_unpackhi_epi16(in5, in7);

    const __m256i o0_lo = _mm256_add_epi32(_mm256_madd_epi16(p13_lo, pack16_ymm(2260, -6436)),
                                           _mm256_madd_epi16(p57_lo, pack16_ymm(9633, -11363)));
    const __m256i o0_hi = _mm256_add_epi32(_mm256_madd_epi16(p13_hi, pack16_ymm(2260, -6436)),
                                           _mm256_madd_epi16(p57_hi, pack16_ymm(9633, -11363)));
    out3 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_add_epi32(tmp13_lo, o0_lo), rs),
                              _mm256_srai_epi32(_mm256_add_epi32(tmp13_hi, o0_hi), rs));
    out4 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_sub_epi32(tmp13_lo, o0_lo), rs),
                              _mm256_srai_epi32(_mm256_sub_epi32(tmp13_hi, o0_hi), rs));

    const __m256i o1_lo = _mm256_add_epi32(_mm256_madd_epi16(p13_lo, pack16_ymm(6437, -11362)),
                                           _mm256_madd_epi16(p57_lo, pack16_ymm(2261,   9633)));
    const __m256i o1_hi = _mm256_add_epi32(_mm256_madd_epi16(p13_hi, pack16_ymm(6437, -11362)),
                                           _mm256_madd_epi16(p57_hi, pack16_ymm(2261,   9633)));
    out2 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_add_epi32(tmp12_lo, o1_lo), rs),
                              _mm256_srai_epi32(_mm256_add_epi32(tmp12_hi, o1_hi), rs));
    out5 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_sub_epi32(tmp12_lo, o1_lo), rs),
                              _mm256_srai_epi32(_mm256_sub_epi32(tmp12_hi, o1_hi), rs));

    const __m256i o2_lo = _mm256_add_epi32(_mm256_madd_epi16(p13_lo, pack16_ymm(  9633, -2259)),
                                           _mm256_madd_epi16(p57_lo, pack16_ymm(-11362, -6436)));
    const __m256i o2_hi = _mm256_add_epi32(_mm256_madd_epi16(p13_hi, pack16_ymm(  9633, -2259)),
                                           _mm256_madd_epi16(p57_hi, pack16_ymm(-11362, -6436)));
    out1 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_add_epi32(tmp11_lo, o2_lo), rs),
                              _mm256_srai_epi32(_mm256_add_epi32(tmp11_hi, o2_hi), rs));
    out6 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_sub_epi32(tmp11_lo, o2_lo), rs),
                              _mm256_srai_epi32(_mm256_sub_epi32(tmp11_hi, o2_hi), rs));

    const __m256i o3_lo = _mm256_add_epi32(_mm256_madd_epi16(p13_lo, pack16_ymm(11363, 9633)),
                                           _mm256_madd_epi16(p57_lo, pack16_ymm( 6437, 2260)));
    const __m256i o3_hi = _mm256_add_epi32(_mm256_madd_epi16(p13_hi, pack16_ymm(11363, 9633)),
                                           _mm256_madd_epi16(p57_hi, pack16_ymm( 6437, 2260)));
    out0 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_add_epi32(tmp10_lo, o3_lo), rs),
                              _mm256_srai_epi32(_mm256_add_epi32(tmp10_hi, o3_hi), rs));
    out7 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_sub_epi32(tmp10_lo, o3_lo), rs),
                              _mm256_srai_epi32(_mm256_sub_epi32(tmp10_hi, o3_hi), rs));
}

LJ_FORCE_INLINE void dodct_pass1_sparse4x4_2blocks_soa_avx2(__m256i in0, __m256i in1, __m256i in2, __m256i in3,
                                                            __m256i& out0, __m256i& out1, __m256i& out2, __m256i& out3,
                                                            __m256i& out4, __m256i& out5, __m256i& out6, __m256i& out7) noexcept {
    const __m256i vbias = _mm256_set1_epi32(1024);
    const __m256i zero  = _mm256_setzero_si256();

    const __m256i p02_lo   = _mm256_unpacklo_epi16(in0, in2);
    const __m256i tmp10_lo = _mm256_add_epi32(_mm256_madd_epi16(p02_lo, pack16_ymm(8192,  10703)), vbias);
    const __m256i tmp13_lo = _mm256_add_epi32(_mm256_madd_epi16(p02_lo, pack16_ymm(8192, -10703)), vbias);
    const __m256i tmp11_lo = _mm256_add_epi32(_mm256_madd_epi16(p02_lo, pack16_ymm(8192,   4433)), vbias);
    const __m256i tmp12_lo = _mm256_add_epi32(_mm256_madd_epi16(p02_lo, pack16_ymm(8192,  -4433)), vbias);

    const __m256i p31_lo = _mm256_unpacklo_epi16(in3, in1);
    const __m256i o0_lo  = _mm256_madd_epi16(p31_lo, pack16_ymm( -6436,  2260));
    const __m256i o1_lo  = _mm256_madd_epi16(p31_lo, pack16_ymm(-11362,  6437));
    const __m256i o2_lo  = _mm256_madd_epi16(p31_lo, pack16_ymm( -2259,  9633));
    const __m256i o3_lo  = _mm256_madd_epi16(p31_lo, pack16_ymm(  9633, 11363));

    out0 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_add_epi32(tmp10_lo, o3_lo), 11), zero);
    out7 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_sub_epi32(tmp10_lo, o3_lo), 11), zero);
    out1 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_add_epi32(tmp11_lo, o2_lo), 11), zero);
    out6 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_sub_epi32(tmp11_lo, o2_lo), 11), zero);
    out2 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_add_epi32(tmp12_lo, o1_lo), 11), zero);
    out5 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_sub_epi32(tmp12_lo, o1_lo), 11), zero);
    out3 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_add_epi32(tmp13_lo, o0_lo), 11), zero);
    out4 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_sub_epi32(tmp13_lo, o0_lo), 11), zero);
}

LJ_FORCE_INLINE void dodct_pass2_sparse4x4_2blocks_soa_avx2(__m256i in0, __m256i in1, __m256i in2, __m256i in3,
                                                            __m256i& out0, __m256i& out1, __m256i& out2, __m256i& out3,
                                                            __m256i& out4, __m256i& out5, __m256i& out6, __m256i& out7) noexcept {
    const __m256i vbias = _mm256_set1_epi32(131072);

    const __m256i p02_lo   = _mm256_unpacklo_epi16(in0, in2);
    const __m256i p02_hi   = _mm256_unpackhi_epi16(in0, in2);
    const __m256i tmp10_lo = _mm256_add_epi32(_mm256_madd_epi16(p02_lo, pack16_ymm(8192,  10703)), vbias);
    const __m256i tmp10_hi = _mm256_add_epi32(_mm256_madd_epi16(p02_hi, pack16_ymm(8192,  10703)), vbias);
    const __m256i tmp13_lo = _mm256_add_epi32(_mm256_madd_epi16(p02_lo, pack16_ymm(8192, -10703)), vbias);
    const __m256i tmp13_hi = _mm256_add_epi32(_mm256_madd_epi16(p02_hi, pack16_ymm(8192, -10703)), vbias);
    const __m256i tmp11_lo = _mm256_add_epi32(_mm256_madd_epi16(p02_lo, pack16_ymm(8192,   4433)), vbias);
    const __m256i tmp11_hi = _mm256_add_epi32(_mm256_madd_epi16(p02_hi, pack16_ymm(8192,   4433)), vbias);
    const __m256i tmp12_lo = _mm256_add_epi32(_mm256_madd_epi16(p02_lo, pack16_ymm(8192,  -4433)), vbias);
    const __m256i tmp12_hi = _mm256_add_epi32(_mm256_madd_epi16(p02_hi, pack16_ymm(8192,  -4433)), vbias);

    const __m256i p31_lo = _mm256_unpacklo_epi16(in3, in1);
    const __m256i p31_hi = _mm256_unpackhi_epi16(in3, in1);
    const __m256i o0_lo  = _mm256_madd_epi16(p31_lo, pack16_ymm( -6436,  2260));
    const __m256i o0_hi  = _mm256_madd_epi16(p31_hi, pack16_ymm( -6436,  2260));
    const __m256i o1_lo  = _mm256_madd_epi16(p31_lo, pack16_ymm(-11362,  6437));
    const __m256i o1_hi  = _mm256_madd_epi16(p31_hi, pack16_ymm(-11362,  6437));
    const __m256i o2_lo  = _mm256_madd_epi16(p31_lo, pack16_ymm( -2259,  9633));
    const __m256i o2_hi  = _mm256_madd_epi16(p31_hi, pack16_ymm( -2259,  9633));
    const __m256i o3_lo  = _mm256_madd_epi16(p31_lo, pack16_ymm(  9633, 11363));
    const __m256i o3_hi  = _mm256_madd_epi16(p31_hi, pack16_ymm(  9633, 11363));

    out0 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_add_epi32(tmp10_lo, o3_lo), 18),
                              _mm256_srai_epi32(_mm256_add_epi32(tmp10_hi, o3_hi), 18));
    out7 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_sub_epi32(tmp10_lo, o3_lo), 18),
                              _mm256_srai_epi32(_mm256_sub_epi32(tmp10_hi, o3_hi), 18));
    out1 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_add_epi32(tmp11_lo, o2_lo), 18),
                              _mm256_srai_epi32(_mm256_add_epi32(tmp11_hi, o2_hi), 18));
    out6 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_sub_epi32(tmp11_lo, o2_lo), 18),
                              _mm256_srai_epi32(_mm256_sub_epi32(tmp11_hi, o2_hi), 18));
    out2 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_add_epi32(tmp12_lo, o1_lo), 18),
                              _mm256_srai_epi32(_mm256_add_epi32(tmp12_hi, o1_hi), 18));
    out5 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_sub_epi32(tmp12_lo, o1_lo), 18),
                              _mm256_srai_epi32(_mm256_sub_epi32(tmp12_hi, o1_hi), 18));
    out3 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_add_epi32(tmp13_lo, o0_lo), 18),
                              _mm256_srai_epi32(_mm256_add_epi32(tmp13_hi, o0_hi), 18));
    out4 = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_sub_epi32(tmp13_lo, o0_lo), 18),
                              _mm256_srai_epi32(_mm256_sub_epi32(tmp13_hi, o0_hi), 18));
}

static LJ_NOINLINE inline bool check_input_slow_2blocks_avx2(const int16_t* cA, const int16_t* cB,
                                                        const QuantTableData& q, bool is_4x4) noexcept {
    auto load_row = [&](size_t r_off) noexcept -> __m256i {
        const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cA + r_off));
        const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cB + r_off));
        return _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1);
    };
    auto bcast_q = [&](size_t r_off) noexcept -> __m256i {
        return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q.values + r_off)));
    };
    const uint32_t rows = is_4x4 ? 4u : 8u;
    if (q.safe_c_limit_32k > 0) {
        __m256i max_abs = _mm256_setzero_si256();
        for (uint32_t r = 0; r < rows; ++r) {
            max_abs = _mm256_max_epu16(max_abs, _mm256_abs_epi16(load_row(r * 8u)));
        }
        const __m256i over = _mm256_subs_epu16(max_abs, _mm256_set1_epi16(static_cast<int16_t>(q.safe_c_limit_32k)));
        if (_mm256_testz_si256(over, over) != 0) return true;
    }
    __m256i bad_in = _mm256_setzero_si256();
    for (uint32_t r = 0; r < rows; ++r) {
        const __m256i cr = load_row(r * 8u);
        const __m256i qr = bcast_q(r * 8u);
        const __m256i dr = _mm256_mullo_epi16(cr, qr);
        const __m256i hr = _mm256_xor_si256(_mm256_mulhi_epi16(cr, qr), _mm256_srai_epi16(dr, 15));
        bad_in = _mm256_or_si256(bad_in, _mm256_or_si256(_mm256_srai_epi16(qr, 15), hr));
    }
    return _mm256_testz_si256(bad_in, bad_in) != 0;
}

LJ_FORCE_INLINE bool compute_2blocks_soa_outputs_avx2(
    const int16_t* cA, const int16_t* cB, const QuantTableData& q,
    BlockSparsity spA, BlockSparsity spB,
    __m256i& out0, __m256i& out1, __m256i& out2, __m256i& out3,
    __m256i& out4, __m256i& out5, __m256i& out6, __m256i& out7) noexcept {
    auto load_row_2blks = [&](size_t r_off) noexcept -> __m256i {
        const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cA + r_off));
        const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cB + r_off));
        return _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1);
    };
    auto bcast_q_row = [&](size_t r_off) noexcept -> __m256i {
        return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q.values + r_off)));
    };

    const bool both_4x4 = is_sparse_4x4(spA) && is_sparse_4x4(spB);
    const bool both_i8  = q.ac_i8_safe_32k && is_ac_i8_bounded(spA) && is_ac_i8_bounded(spB);
    bool need_slow_in = true;
    if (both_i8) {
        const uint32_t lim2 = static_cast<uint32_t>(q.dc_safe_limit_32k) * 2u;
        const bool okA = static_cast<uint32_t>(static_cast<int32_t>(cA[0]) + q.dc_safe_limit_32k) <= lim2;
        const bool okB = static_cast<uint32_t>(static_cast<int32_t>(cB[0]) + q.dc_safe_limit_32k) <= lim2;
        need_slow_in = !(okA && okB);
    }
    if (need_slow_in) [[unlikely]] {
        if (!check_input_slow_2blocks_avx2(cA, cB, q, both_4x4)) [[unlikely]] {
            return false;
        }
    }

    if (both_4x4) {
        const __m256i d0 = _mm256_mullo_epi16(load_row_2blks( 0), bcast_q_row( 0));
        const __m256i d1 = _mm256_mullo_epi16(load_row_2blks( 8), bcast_q_row( 8));
        const __m256i d2 = _mm256_mullo_epi16(load_row_2blks(16), bcast_q_row(16));
        const __m256i d3 = _mm256_mullo_epi16(load_row_2blks(24), bcast_q_row(24));

        __m256i o0, o1, o2, o3, o4, o5, o6, o7;
        dodct_pass1_sparse4x4_2blocks_soa_avx2(d0, d1, d2, d3, o0, o1, o2, o3, o4, o5, o6, o7);
        __m256i t0, t1, t2, t3;
        transpose_4x8_half_2blocks_i16(o0, o1, o2, o3, o4, o5, o6, o7, t0, t1, t2, t3);

        const __m256i bias_32k = _mm256_set1_epi16(32767);
        const __m256i umax = _mm256_max_epu16(
            _mm256_max_epu16(_mm256_add_epi16(t0, bias_32k), _mm256_add_epi16(t1, bias_32k)),
            _mm256_max_epu16(_mm256_add_epi16(t2, bias_32k), _mm256_add_epi16(t3, bias_32k)));
        const __m256i over = _mm256_subs_epu16(umax, _mm256_set1_epi16(static_cast<int16_t>(65533u)));
        if (_mm256_testz_si256(over, over) == 0) [[unlikely]] {
            return false;
        }
        dodct_pass2_sparse4x4_2blocks_soa_avx2(t0, t1, t2, t3, out0, out1, out2, out3, out4, out5, out6, out7);
    } else {
        const __m256i d0 = _mm256_mullo_epi16(load_row_2blks( 0), bcast_q_row( 0));
        const __m256i d1 = _mm256_mullo_epi16(load_row_2blks( 8), bcast_q_row( 8));
        const __m256i d2 = _mm256_mullo_epi16(load_row_2blks(16), bcast_q_row(16));
        const __m256i d3 = _mm256_mullo_epi16(load_row_2blks(24), bcast_q_row(24));
        const __m256i d4 = _mm256_mullo_epi16(load_row_2blks(32), bcast_q_row(32));
        const __m256i d5 = _mm256_mullo_epi16(load_row_2blks(40), bcast_q_row(40));
        const __m256i d6 = _mm256_mullo_epi16(load_row_2blks(48), bcast_q_row(48));
        const __m256i d7 = _mm256_mullo_epi16(load_row_2blks(56), bcast_q_row(56));

        __m256i o0, o1, o2, o3, o4, o5, o6, o7;
        dodct_pass_2blocks_soa_avx2(d0, d1, d2, d3, d4, d5, d6, d7, 11, 1024, o0, o1, o2, o3, o4, o5, o6, o7);
        __m256i t0, t1, t2, t3, t4, t5, t6, t7;
        transpose_8x8_2blocks_i16(o0, o1, o2, o3, o4, o5, o6, o7, t0, t1, t2, t3, t4, t5, t6, t7);

        const __m256i bias_32k = _mm256_set1_epi16(32767);
        const __m256i u01 = _mm256_max_epu16(_mm256_add_epi16(t0, bias_32k), _mm256_add_epi16(t1, bias_32k));
        const __m256i u23 = _mm256_max_epu16(_mm256_add_epi16(t2, bias_32k), _mm256_add_epi16(t3, bias_32k));
        const __m256i u45 = _mm256_max_epu16(_mm256_add_epi16(t4, bias_32k), _mm256_add_epi16(t5, bias_32k));
        const __m256i u67 = _mm256_max_epu16(_mm256_add_epi16(t6, bias_32k), _mm256_add_epi16(t7, bias_32k));
        const __m256i umax = _mm256_max_epu16(_mm256_max_epu16(u01, u23), _mm256_max_epu16(u45, u67));
        const __m256i over = _mm256_subs_epu16(umax, _mm256_set1_epi16(static_cast<int16_t>(65533u)));
        if (_mm256_testz_si256(over, over) == 0) [[unlikely]] {
            return false;
        }
        dodct_pass_2blocks_soa_avx2(t0, t1, t2, t3, t4, t5, t6, t7, 18, 131072, out0, out1, out2, out3, out4, out5, out6, out7);
    }
    return true;
}

template <typename SampleT, bool SignedCentered, bool ContiguousPair>
[[maybe_unused]] static LJ_NOINLINE void idct_2blocks_soa_avx2_core(const int16_t* cA, const int16_t* cB,
                                            const QuantTableData& q,
                                            SampleT* outA, SampleT* outB, size_t stride,
                                            BlockSparsity spA, BlockSparsity spB) noexcept {
    auto fallback_both = [&]() noexcept {
        SampleT* dB = ContiguousPair ? (outA + 8) : outB;
        if constexpr (SignedCentered) {
            scalar::idct_8x8_islow_i8(cA, q.values, outA, stride);
            scalar::idct_8x8_islow_i8(cB, q.values, dB,   stride);
        } else {
            scalar::idct_8x8_islow_u8(cA, q.values, outA, stride);
            scalar::idct_8x8_islow_u8(cB, q.values, dB,   stride);
        }
    };

    __m256i out0, out1, out2, out3, out4, out5, out6, out7;
    if (!compute_2blocks_soa_outputs_avx2(cA, cB, q, spA, spB, out0, out1, out2, out3, out4, out5, out6, out7)) [[unlikely]] {
        fallback_both();
        return;
    }

    __m256i q04 = _mm256_packs_epi16(out0, out4);
    __m256i q15 = _mm256_packs_epi16(out1, out5);
    __m256i q26 = _mm256_packs_epi16(out2, out6);
    __m256i q37 = _mm256_packs_epi16(out3, out7);
    if constexpr (!SignedCentered) {
        const __m256i center = _mm256_set1_epi8(-128);
        q04 = _mm256_add_epi8(q04, center);
        q15 = _mm256_add_epi8(q15, center);
        q26 = _mm256_add_epi8(q26, center);
        q37 = _mm256_add_epi8(q37, center);
    }

    const __m256i u0 = _mm256_unpacklo_epi8(q04, q15);
    const __m256i u1 = _mm256_unpackhi_epi8(q04, q15);
    const __m256i u2 = _mm256_unpacklo_epi8(q26, q37);
    const __m256i u3 = _mm256_unpackhi_epi8(q26, q37);

    const __m256i v0 = _mm256_unpacklo_epi16(u0, u2);
    const __m256i v1 = _mm256_unpackhi_epi16(u0, u2);
    const __m256i v2 = _mm256_unpacklo_epi16(u1, u3);
    const __m256i v3 = _mm256_unpackhi_epi16(u1, u3);

    const __m256i row01 = _mm256_unpacklo_epi32(v0, v2);
    const __m256i row23 = _mm256_unpackhi_epi32(v0, v2);
    const __m256i row45 = _mm256_unpacklo_epi32(v1, v3);
    const __m256i row67 = _mm256_unpackhi_epi32(v1, v3);

    if constexpr (ContiguousPair) {
        auto store16_pair = [&](__m256i rab, size_t r0) noexcept {
            const __m256i p = _mm256_permute4x64_epi64(rab, 0xD8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(outA + (r0 + 0) * stride), _mm256_castsi256_si128(p));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(outA + (r0 + 1) * stride), _mm256_extracti128_si256(p, 1));
        };
        store16_pair(row01, 0);
        store16_pair(row23, 2);
        store16_pair(row45, 4);
        store16_pair(row67, 6);
    } else {
        auto store_sep_pair = [&](__m256i rab, size_t r0) noexcept {
            const __m128i a = _mm256_castsi256_si128(rab);
            const __m128i b = _mm256_extracti128_si256(rab, 1);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(outA + (r0 + 0) * stride), a);
            _mm_storeh_pi(reinterpret_cast<__m64*>(outA + (r0 + 1) * stride), _mm_castsi128_ps(a));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(outB + (r0 + 0) * stride), b);
            _mm_storeh_pi(reinterpret_cast<__m64*>(outB + (r0 + 1) * stride), _mm_castsi128_ps(b));
        };
        store_sep_pair(row01, 0);
        store_sep_pair(row23, 2);
        store_sep_pair(row45, 4);
        store_sep_pair(row67, 6);
    }
}

template <bool SignedCentered>
[[maybe_unused]] static LJ_NOINLINE void idct_2blocks_soa_to_i16_rows_avx2(const int16_t* cA, const int16_t* cB,
                                                   const QuantTableData& q,
                                                   BlockSparsity spA, BlockSparsity spB,
                                                   __m256i rows[8]) noexcept {
    auto dc_clamp_i16 = [&q](int16_t c0) noexcept -> int16_t {
        const int32_t s = static_cast<int32_t>((static_cast<int64_t>(c0) * q.values[0] + 4) >> 3);
        if constexpr (SignedCentered) {
            return static_cast<int16_t>(::litejpeg::detail::clamp_i8(s));
        } else {
            return static_cast<int16_t>(::litejpeg::detail::clamp_u8(s + 128));
        }
    };
    if (spA == BlockSparsity::DcOnly && spB == BlockSparsity::DcOnly) {
        const __m256i row_dc = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_set1_epi16(dc_clamp_i16(cA[0]))),
            _mm_set1_epi16(dc_clamp_i16(cB[0])), 1);
        for (uint32_t r = 0; r < 8u; ++r) rows[r] = row_dc;
        return;
    }

    __m256i out0, out1, out2, out3, out4, out5, out6, out7;
    if (spA != BlockSparsity::DcOnly && spB != BlockSparsity::DcOnly &&
        compute_2blocks_soa_outputs_avx2(cA, cB, q, spA, spB, out0, out1, out2, out3, out4, out5, out6, out7)) {
        transpose_8x8_2blocks_i16(out0, out1, out2, out3, out4, out5, out6, out7,
                                  rows[0], rows[1], rows[2], rows[3], rows[4], rows[5], rows[6], rows[7]);
        const __m256i c_min = _mm256_set1_epi16(-128);
        const __m256i c_max = _mm256_set1_epi16(127);
        const __m256i c_128 = _mm256_set1_epi16(128);
        for (uint32_t r = 0; r < 8u; ++r) {
            __m256i clamped = _mm256_max_epi16(_mm256_min_epi16(rows[r], c_max), c_min);
            if constexpr (!SignedCentered) {
                clamped = _mm256_add_epi16(clamped, c_128);
            }
            rows[r] = clamped;
        }
        return;
    }

    using SampleT = std::conditional_t<SignedCentered, int8_t, uint8_t>;
    alignas(16) SampleT tmp[8 * 16];
    auto emit_one = [&](const int16_t* cp, BlockSparsity sp, size_t col_off) noexcept {
        if (sp == BlockSparsity::DcOnly) {
            const uint8_t b = static_cast<uint8_t>(dc_clamp_i16(cp[0]));
            const uint64_t fill = static_cast<uint64_t>(b) * 0x0101010101010101ULL;
            for (size_t r = 0; r < 8u; ++r) {
                std::memcpy(tmp + r * 16u + col_off, &fill, 8u);
            }
        } else {
            idct_1block_avx2_impl<SampleT, SignedCentered>(
                cp, q.values, tmp + col_off, 16u, sp, q.safe_c_limit, q.dc_safe_limit, q.ac_i8_safe);
        }
    };
    emit_one(cA, spA, 0u);
    emit_one(cB, spB, 8u);
    for (uint32_t r = 0; r < 8u; ++r) {
        const __m128i v16 = _mm_load_si128(reinterpret_cast<const __m128i*>(tmp + r * 16u));
        rows[r] = SignedCentered ? _mm256_cvtepi8_epi16(v16) : _mm256_cvtepu8_epi16(v16);
    }
}

// -----------------------------------------------------------------------------
// Reduced 4x4 & 2x2 ISLOW IDCT (1-block & 2-block AVX2)
// -----------------------------------------------------------------------------
LJ_FORCE_INLINE __m256i pair_words_256(__m256i a, __m256i b) noexcept {
    return _mm256_blend_epi16(a, _mm256_slli_epi32(b, 16), 0xaa);
}

LJ_FORCE_INLINE __m128i pair_words_128(__m128i a, __m128i b) noexcept {
    return _mm_blend_epi16(a, _mm_slli_epi32(b, 16), 0xaa);
}

LJ_FORCE_INLINE __m128i pack16_xmm(int16_t a, int16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(static_cast<uint16_t>(a)) |
                       (static_cast<uint32_t>(static_cast<uint16_t>(b)) << 16);
    return _mm_set1_epi32(static_cast<int32_t>(u));
}

template <typename T>
LJ_FORCE_INLINE uint8_t dc_reduced_byte(int16_t dc, uint16_t q0) noexcept {
    const int32_t s = static_cast<int32_t>((static_cast<int64_t>(dc) * q0 + 4) >> 3);
    if constexpr (std::is_signed_v<T>) {
        return static_cast<uint8_t>(::litejpeg::detail::clamp_i8(s));
    } else {
        return ::litejpeg::detail::clamp_u8(s + 128);
    }
}

template <int Shift>
LJ_FORCE_INLINE void reduced_4x4_pass_256(__m256i dc, __m256i f1, __m256i f2, __m256i f3,
                                          __m256i f5, __m256i f6, __m256i f7,
                                          __m256i (&out)[4]) noexcept {
    const __m256i base  = _mm256_add_epi32(_mm256_slli_epi32(dc, 14), _mm256_set1_epi32(1 << (Shift - 1)));
    const __m256i even  = _mm256_madd_epi16(pair_words_256(f2, f6), pack16_ymm(15137, -6270));
    const __m256i f13   = pair_words_256(f1, f3);
    const __m256i f57   = pair_words_256(f5, f7);
    const __m256i outer = _mm256_add_epi32(_mm256_madd_epi16(f13, pack16_ymm(20995, 7373)),
                                           _mm256_madd_epi16(f57, pack16_ymm(-4926, -4176)));
    const __m256i inner = _mm256_add_epi32(_mm256_madd_epi16(f13, pack16_ymm(8697, -17799)),
                                           _mm256_madd_epi16(f57, pack16_ymm(11893, -1730)));
    const __m256i plus  = _mm256_add_epi32(base, even);
    const __m256i minus = _mm256_sub_epi32(base, even);
    out[0] = _mm256_srai_epi32(_mm256_add_epi32(plus, outer), Shift);
    out[3] = _mm256_srai_epi32(_mm256_sub_epi32(plus, outer), Shift);
    out[1] = _mm256_srai_epi32(_mm256_add_epi32(minus, inner), Shift);
    out[2] = _mm256_srai_epi32(_mm256_sub_epi32(minus, inner), Shift);
}

LJ_FORCE_INLINE bool reduced_4x4_pass1_1block_avx2(const int16_t* c, const QuantTableData& q,
                                                   __m256i& c04, __m256i& c15,
                                                   __m256i& c26, __m256i& c37) noexcept {
    __m256i magnitudes = _mm256_setzero_si256();
    auto dequant_row = [&](unsigned row) noexcept {
        const __m128i coeff = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 8u * row));
        const __m128i quant = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q.values + 8u * row));
        const __m256i dq = _mm256_mullo_epi32(_mm256_cvtepi16_epi32(coeff), _mm256_cvtepu16_epi32(quant));
        magnitudes = _mm256_or_si256(magnitudes, _mm256_abs_epi32(dq));
        return dq;
    };
    const __m256i f0 = dequant_row(0), f1 = dequant_row(1), f2 = dequant_row(2), f3 = dequant_row(3);
    const __m256i f5 = dequant_row(5), f6 = dequant_row(6), f7 = dequant_row(7);
    const __m256i high_bits = _mm256_set1_epi32(~16383);
    if (!_mm256_testz_si256(magnitudes, high_bits)) return false;

    __m256i w[4];
    reduced_4x4_pass_256<12>(f0, f1, f2, f3, f5, f6, f7, w);
    const __m256i mag01 = _mm256_or_si256(_mm256_abs_epi32(w[0]), _mm256_abs_epi32(w[1]));
    const __m256i mag23 = _mm256_or_si256(_mm256_abs_epi32(w[2]), _mm256_abs_epi32(w[3]));
    if (!_mm256_testz_si256(_mm256_or_si256(mag01, mag23), high_bits)) return false;

    const __m256i a = _mm256_unpacklo_epi32(w[0], w[1]), b = _mm256_unpacklo_epi32(w[2], w[3]);
    const __m256i d = _mm256_unpackhi_epi32(w[0], w[1]), e = _mm256_unpackhi_epi32(w[2], w[3]);
    c04 = _mm256_unpacklo_epi64(a, b);
    c15 = _mm256_unpackhi_epi64(a, b);
    c26 = _mm256_unpacklo_epi64(d, e);
    c37 = _mm256_unpackhi_epi64(d, e);
    return true;
}

template <typename T>
static LJ_NOINLINE void idct_4x4_1block_avx2(const int16_t* c, const QuantTableData& q,
                                      T* out, size_t stride, BlockSparsity sp) noexcept {
    if (sp == BlockSparsity::DcOnly) {
        const uint32_t fill = static_cast<uint32_t>(dc_reduced_byte<T>(c[0], q.values[0])) * 0x01010101u;
        for (size_t r = 0; r < 4u; ++r) std::memcpy(out + r * stride, &fill, 4u);
        return;
    }
    __m256i c04, c15, c26, c37;
    if (!reduced_4x4_pass1_1block_avx2(c, q, c04, c15, c26, c37)) [[unlikely]] {
        if constexpr (std::is_same_v<T, uint8_t>) scalar::idct_4x4_islow_u8(c, q.values, out, stride);
        else scalar::idct_4x4_islow_i8(c, q.values, out, stride);
        return;
    }
    __m256i w[4];
    reduced_4x4_pass_256<19>(
        c04, c15, c26, c37,
        _mm256_permute2x128_si256(c15, c15, 0x11),
        _mm256_permute2x128_si256(c26, c26, 0x11),
        _mm256_permute2x128_si256(c37, c37, 0x11), w);
    const __m128i left  = _mm_packs_epi32(_mm256_castsi256_si128(w[0]), _mm256_castsi256_si128(w[1]));
    const __m128i right = _mm_packs_epi32(_mm256_castsi256_si128(w[2]), _mm256_castsi256_si128(w[3]));
    __m128i samples = _mm_shuffle_epi8(
        _mm_packs_epi16(left, right),
        _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
    if constexpr (!std::is_signed_v<T>) {
        samples = _mm_xor_si128(samples, _mm_set1_epi8(static_cast<char>(0x80)));
    }
    _mm_storeu_si32(out + 0u * stride, samples);
    _mm_storeu_si32(out + 1u * stride, _mm_srli_si128(samples, 4));
    _mm_storeu_si32(out + 2u * stride, _mm_srli_si128(samples, 8));
    _mm_storeu_si32(out + 3u * stride, _mm_srli_si128(samples, 12));
}

template <typename T>
static LJ_NOINLINE void idct_4x4_2blocks_avx2(const int16_t* cA, const int16_t* cB, const QuantTableData& q,
                                       T* out, size_t stride, BlockSparsity spA, BlockSparsity spB) noexcept {
    if (spA == BlockSparsity::DcOnly && spB == BlockSparsity::DcOnly) {
        const uint32_t fA = static_cast<uint32_t>(dc_reduced_byte<T>(cA[0], q.values[0])) * 0x01010101u;
        const uint32_t fB = static_cast<uint32_t>(dc_reduced_byte<T>(cB[0], q.values[0])) * 0x01010101u;
        const uint64_t fAB = static_cast<uint64_t>(fA) | (static_cast<uint64_t>(fB) << 32);
        for (size_t r = 0; r < 4u; ++r) std::memcpy(out + r * stride, &fAB, 8u);
        return;
    }
    if (spA == BlockSparsity::DcOnly || spB == BlockSparsity::DcOnly) {
        idct_4x4_1block_avx2<T>(cA, q, out + 0, stride, spA);
        idct_4x4_1block_avx2<T>(cB, q, out + 4, stride, spB);
        return;
    }
    __m256i c04A, c15A, c26A, c37A, c04B, c15B, c26B, c37B;
    if (!reduced_4x4_pass1_1block_avx2(cA, q, c04A, c15A, c26A, c37A) ||
        !reduced_4x4_pass1_1block_avx2(cB, q, c04B, c15B, c26B, c37B)) [[unlikely]] {
        idct_4x4_1block_avx2<T>(cA, q, out + 0, stride, spA);
        idct_4x4_1block_avx2<T>(cB, q, out + 4, stride, spB);
        return;
    }
    const __m256i f0 = _mm256_permute2x128_si256(c04A, c04B, 0x20);
    const __m256i f1 = _mm256_permute2x128_si256(c15A, c15B, 0x20);
    const __m256i f2 = _mm256_permute2x128_si256(c26A, c26B, 0x20);
    const __m256i f3 = _mm256_permute2x128_si256(c37A, c37B, 0x20);
    const __m256i f5 = _mm256_permute2x128_si256(c15A, c15B, 0x31);
    const __m256i f6 = _mm256_permute2x128_si256(c26A, c26B, 0x31);
    const __m256i f7 = _mm256_permute2x128_si256(c37A, c37B, 0x31);

    __m256i w[4];
    reduced_4x4_pass_256<19>(f0, f1, f2, f3, f5, f6, f7, w);
    const __m256i p01 = _mm256_packs_epi32(w[0], w[1]);
    const __m256i p23 = _mm256_packs_epi32(w[2], w[3]);
    __m256i bytes = _mm256_packs_epi16(p01, p23);
    if constexpr (!std::is_signed_v<T>) {
        bytes = _mm256_xor_si256(bytes, _mm256_set1_epi8(static_cast<char>(0x80)));
    }
    const __m128i shuf16 = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m256i shuf  = _mm256_inserti128_si256(_mm256_castsi128_si256(shuf16), shuf16, 1);
    const __m256i tr  = _mm256_shuffle_epi8(bytes, shuf);
    const __m128i a   = _mm256_castsi256_si128(tr);
    const __m128i b   = _mm256_extracti128_si256(tr, 1);
    const __m128i r01 = _mm_unpacklo_epi32(a, b);
    const __m128i r23 = _mm_unpackhi_epi32(a, b);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 0u * stride), r01);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 1u * stride), _mm_unpackhi_epi64(r01, r01));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 2u * stride), r23);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 3u * stride), _mm_unpackhi_epi64(r23, r23));
}

template <int Shift>
LJ_FORCE_INLINE void reduced_2x2_pass_256(__m256i f0, __m256i f1, __m256i f3, __m256i f5, __m256i f7,
                                          __m256i& w0, __m256i& w1) noexcept {
    const __m256i base = _mm256_add_epi32(_mm256_slli_epi32(f0, 15), _mm256_set1_epi32(1 << (Shift - 1)));
    const __m256i odd  = _mm256_add_epi32(
        _mm256_madd_epi16(pair_words_256(f1, f3), pack16_ymm(29692, -10426)),
        _mm256_madd_epi16(pair_words_256(f5, f7), pack16_ymm(6967, -5906)));
    w0 = _mm256_srai_epi32(_mm256_add_epi32(base, odd), Shift);
    w1 = _mm256_srai_epi32(_mm256_sub_epi32(base, odd), Shift);
}

template <int Shift>
LJ_FORCE_INLINE void reduced_2x2_pass_128(__m128i f0, __m128i f1, __m128i f3, __m128i f5, __m128i f7,
                                          __m128i& w0, __m128i& w1) noexcept {
    const __m128i base = _mm_add_epi32(_mm_slli_epi32(f0, 15), _mm_set1_epi32(1 << (Shift - 1)));
    const __m128i odd  = _mm_add_epi32(
        _mm_madd_epi16(pair_words_128(f1, f3), pack16_xmm(29692, -10426)),
        _mm_madd_epi16(pair_words_128(f5, f7), pack16_xmm(6967, -5906)));
    w0 = _mm_srai_epi32(_mm_add_epi32(base, odd), Shift);
    w1 = _mm_srai_epi32(_mm_sub_epi32(base, odd), Shift);
}

LJ_FORCE_INLINE bool reduced_2x2_pass1_1block_avx2(const int16_t* c, const QuantTableData& q,
                                                   __m256i& w0, __m256i& w1) noexcept {
    __m256i magnitudes = _mm256_setzero_si256();
    auto dequant_row = [&](unsigned row) noexcept {
        const __m128i coeff = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 8u * row));
        const __m128i quant = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q.values + 8u * row));
        const __m256i dq = _mm256_mullo_epi32(_mm256_cvtepi16_epi32(coeff), _mm256_cvtepu16_epi32(quant));
        magnitudes = _mm256_or_si256(magnitudes, _mm256_abs_epi32(dq));
        return dq;
    };
    const __m256i f0 = dequant_row(0), f1 = dequant_row(1), f3 = dequant_row(3);
    const __m256i f5 = dequant_row(5), f7 = dequant_row(7);
    const __m256i high_bits = _mm256_set1_epi32(~16383);
    if (!_mm256_testz_si256(magnitudes, high_bits)) return false;

    reduced_2x2_pass_256<13>(f0, f1, f3, f5, f7, w0, w1);
    const __m256i mag_w = _mm256_or_si256(_mm256_abs_epi32(w0), _mm256_abs_epi32(w1));
    return _mm256_testz_si256(mag_w, high_bits) != 0;
}

template <typename T>
static LJ_NOINLINE void idct_2x2_1block_avx2(const int16_t* c, const QuantTableData& q,
                                      T* out, size_t stride, BlockSparsity sp) noexcept {
    if (sp == BlockSparsity::DcOnly) {
        const uint8_t b = dc_reduced_byte<T>(c[0], q.values[0]);
        const uint16_t fill = static_cast<uint16_t>(static_cast<uint32_t>(b) * 0x0101u);
        std::memcpy(out + 0u * stride, &fill, 2u);
        std::memcpy(out + 1u * stride, &fill, 2u);
        return;
    }
    __m256i w0, w1;
    if (!reduced_2x2_pass1_1block_avx2(c, q, w0, w1)) [[unlikely]] {
        if constexpr (std::is_same_v<T, uint8_t>) scalar::idct_2x2_islow_u8(c, q.values, out, stride);
        else scalar::idct_2x2_islow_i8(c, q.values, out, stride);
        return;
    }
    const __m256i u0    = _mm256_unpacklo_epi32(w0, w1);
    const __m256i u1    = _mm256_unpackhi_epi32(w0, w1);
    const __m128i lo_u0 = _mm256_castsi256_si128(u0);
    const __m128i hi_u0 = _mm256_extracti128_si256(u0, 1);
    const __m128i lo_u1 = _mm256_castsi256_si128(u1);
    const __m128i hi_u1 = _mm256_extracti128_si256(u1, 1);

    const __m128i f0 = _mm_unpacklo_epi64(lo_u0, lo_u0);
    const __m128i f1 = _mm_unpackhi_epi64(lo_u0, lo_u0);
    const __m128i f3 = _mm_unpackhi_epi64(lo_u1, lo_u1);
    const __m128i f5 = _mm_unpackhi_epi64(hi_u0, hi_u0);
    const __m128i f7 = _mm_unpackhi_epi64(hi_u1, hi_u1);

    __m128i out0, out1;
    reduced_2x2_pass_128<20>(f0, f1, f3, f5, f7, out0, out1);
    __m128i bytes = _mm_packs_epi16(_mm_packs_epi32(out0, out1), _mm_setzero_si128());
    if constexpr (!std::is_signed_v<T>) {
        bytes = _mm_xor_si128(bytes, _mm_set1_epi8(static_cast<char>(0x80)));
    }
    bytes = _mm_shuffle_epi8(bytes, _mm_setr_epi8(0, 4, 1, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1));
    const uint32_t packed = static_cast<uint32_t>(_mm_cvtsi128_si32(bytes));
    const uint16_t row0   = static_cast<uint16_t>(packed & 0xFFFFu);
    const uint16_t row1   = static_cast<uint16_t>(packed >> 16);
    std::memcpy(out + 0u * stride, &row0, 2u);
    std::memcpy(out + 1u * stride, &row1, 2u);
}

template <typename T>
static LJ_NOINLINE void idct_2x2_2blocks_avx2(const int16_t* cA, const int16_t* cB, const QuantTableData& q,
                                       T* out, size_t stride, BlockSparsity spA, BlockSparsity spB) noexcept {
    if (spA == BlockSparsity::DcOnly && spB == BlockSparsity::DcOnly) {
        const uint16_t fA = static_cast<uint16_t>(static_cast<uint32_t>(dc_reduced_byte<T>(cA[0], q.values[0])) * 0x0101u);
        const uint16_t fB = static_cast<uint16_t>(static_cast<uint32_t>(dc_reduced_byte<T>(cB[0], q.values[0])) * 0x0101u);
        const uint32_t fAB = static_cast<uint32_t>(fA) | (static_cast<uint32_t>(fB) << 16);
        std::memcpy(out + 0u * stride, &fAB, 4u);
        std::memcpy(out + 1u * stride, &fAB, 4u);
        return;
    }
    if (spA == BlockSparsity::DcOnly || spB == BlockSparsity::DcOnly) {
        idct_2x2_1block_avx2<T>(cA, q, out + 0, stride, spA);
        idct_2x2_1block_avx2<T>(cB, q, out + 2, stride, spB);
        return;
    }
    __m256i w0A, w1A, w0B, w1B;
    if (!reduced_2x2_pass1_1block_avx2(cA, q, w0A, w1A) ||
        !reduced_2x2_pass1_1block_avx2(cB, q, w0B, w1B)) [[unlikely]] {
        idct_2x2_1block_avx2<T>(cA, q, out + 0, stride, spA);
        idct_2x2_1block_avx2<T>(cB, q, out + 2, stride, spB);
        return;
    }
    const __m256i u0A   = _mm256_unpacklo_epi32(w0A, w1A);
    const __m256i u1A   = _mm256_unpackhi_epi32(w0A, w1A);
    const __m256i u0B   = _mm256_unpacklo_epi32(w0B, w1B);
    const __m256i u1B   = _mm256_unpackhi_epi32(w0B, w1B);
    const __m128i f0    = _mm_unpacklo_epi64(_mm256_castsi256_si128(u0A), _mm256_castsi256_si128(u0B));
    const __m128i f1    = _mm_unpackhi_epi64(_mm256_castsi256_si128(u0A), _mm256_castsi256_si128(u0B));
    const __m128i f3    = _mm_unpackhi_epi64(_mm256_castsi256_si128(u1A), _mm256_castsi256_si128(u1B));
    const __m128i f5    = _mm_unpackhi_epi64(_mm256_extracti128_si256(u0A, 1), _mm256_extracti128_si256(u0B, 1));
    const __m128i f7    = _mm_unpackhi_epi64(_mm256_extracti128_si256(u1A, 1), _mm256_extracti128_si256(u1B, 1));

    __m128i out0, out1;
    reduced_2x2_pass_128<20>(f0, f1, f3, f5, f7, out0, out1);
    __m128i bytes = _mm_packs_epi16(_mm_packs_epi32(out0, out1), _mm_setzero_si128());
    if constexpr (!std::is_signed_v<T>) {
        bytes = _mm_xor_si128(bytes, _mm_set1_epi8(static_cast<char>(0x80)));
    }
    bytes = _mm_shuffle_epi8(bytes, _mm_setr_epi8(0, 4, 2, 6, 1, 5, 3, 7, -1, -1, -1, -1, -1, -1, -1, -1));
    _mm_storeu_si32(out + 0u * stride, bytes);
    _mm_storeu_si32(out + 1u * stride, _mm_bsrli_si128(bytes, 4));
}

} // namespace litejpeg::kernels::x86::detail
