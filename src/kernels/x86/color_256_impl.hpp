// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "kernels/scalar/scalar_kernels.hpp"
#include "litejpeg/types.hpp"
#include "platform/compiler.hpp"

#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace litejpeg::kernels::x86::detail {
namespace {

// Exact 0-LSB 16-channel AVX2 BT.601 YCbCr->RGB and SIMD RGB24/RGBA32 pack
// Shared between AVX2 main loops and AVX-512 16-chroma tail paths.

LJ_FORCE_INLINE void ycbcr16_chroma_deltas_avx2(__m256i cb, __m256i cr,
                                                __m256i& out_dr, __m256i& out_dg, __m256i& out_db) noexcept {
    const __m256i c_13172 = _mm256_set1_epi16(13172);
    const __m256i c_25297 = _mm256_set1_epi16(25297);
    const __m256i c_gpair = _mm256_set1_epi32(static_cast<int32_t>((static_cast<uint32_t>(static_cast<uint16_t>(-22554)) << 16) | 18734u));
    const __m256i c_half  = _mm256_set1_epi32(32768);

    out_dr = _mm256_add_epi16(cr, _mm256_mulhrs_epi16(cr, c_13172));
    out_db = _mm256_add_epi16(cb, _mm256_mulhrs_epi16(cb, c_25297));

    const __m256i p_lo = _mm256_unpacklo_epi16(cr, cb);
    const __m256i p_hi = _mm256_unpackhi_epi16(cr, cb);
    const __m256i m_lo = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(p_lo, c_gpair), c_half), 16);
    const __m256i m_hi = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(p_hi, c_gpair), c_half), 16);
    out_dg = _mm256_sub_epi16(_mm256_packs_epi32(m_lo, m_hi), cr);
}

LJ_FORCE_INLINE void ycbcr16_i16_to_rgb16_i16_avx2(__m256i y, __m256i cb, __m256i cr,
                                                    __m256i& out_r, __m256i& out_g, __m256i& out_b) noexcept {
    __m256i dr, dg, db;
    ycbcr16_chroma_deltas_avx2(cb, cr, dr, dg, db);
    out_r = _mm256_add_epi16(y, dr);
    out_g = _mm256_add_epi16(y, dg);
    out_b = _mm256_add_epi16(y, db);
}

struct DirectStoreWriter256 {
    uint8_t* ptr;
    LJ_FORCE_INLINE void append_ymm(__m256i v) noexcept {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr), v);
        ptr += 32u;
    }
};

template <typename Writer>
LJ_FORCE_INLINE void emit_32px_bytes_packed_avx2(__m256i r, __m256i g, __m256i b,
                                                 Writer& writer, PixelFormat fmt) noexcept {
    if (fmt == PixelFormat::RGBA32 || fmt == PixelFormat::BGRA32) {
        if (fmt == PixelFormat::BGRA32) {
            const __m256i t = r; r = b; b = t;
        }
        const __m256i a = _mm256_set1_epi8(-1);
        const __m256i rg_lo = _mm256_unpacklo_epi8(r, g);
        const __m256i rg_hi = _mm256_unpackhi_epi8(r, g);
        const __m256i ba_lo = _mm256_unpacklo_epi8(b, a);
        const __m256i ba_hi = _mm256_unpackhi_epi8(b, a);

        const __m256i p0 = _mm256_unpacklo_epi16(rg_lo, ba_lo);
        const __m256i p1 = _mm256_unpackhi_epi16(rg_lo, ba_lo);
        const __m256i p2 = _mm256_unpacklo_epi16(rg_hi, ba_hi);
        const __m256i p3 = _mm256_unpackhi_epi16(rg_hi, ba_hi);

        writer.append_ymm(_mm256_permute2x128_si256(p0, p1, 0x20));
        writer.append_ymm(_mm256_permute2x128_si256(p2, p3, 0x20));
        writer.append_ymm(_mm256_permute2x128_si256(p0, p1, 0x31));
        writer.append_ymm(_mm256_permute2x128_si256(p2, p3, 0x31));
        return;
    }

    if (fmt == PixelFormat::BGR24) {
        const __m256i t = r; r = b; b = t;
    }
    const __m128i m_r0 = _mm_setr_epi8( 0,-1,-1, 1,-1,-1, 2,-1,-1, 3,-1,-1, 4,-1,-1, 5);
    const __m128i m_g0 = _mm_setr_epi8(-1, 0,-1,-1, 1,-1,-1, 2,-1,-1, 3,-1,-1, 4,-1,-1);
    const __m128i m_b0 = _mm_setr_epi8(-1,-1, 0,-1,-1, 1,-1,-1, 2,-1,-1, 3,-1,-1, 4,-1);

    const __m128i m_r1 = _mm_setr_epi8(-1,-1, 6,-1,-1, 7,-1,-1, 8,-1,-1, 9,-1,-1,10,-1);
    const __m128i m_g1 = _mm_setr_epi8( 5,-1,-1, 6,-1,-1, 7,-1,-1, 8,-1,-1, 9,-1,-1,10);
    const __m128i m_b1 = _mm_setr_epi8(-1, 5,-1,-1, 6,-1,-1, 7,-1,-1, 8,-1,-1, 9,-1,-1);

    const __m128i m_r2 = _mm_setr_epi8(-1,11,-1,-1,12,-1,-1,13,-1,-1,14,-1,-1,15,-1,-1);
    const __m128i m_g2 = _mm_setr_epi8(-1,-1,11,-1,-1,12,-1,-1,13,-1,-1,14,-1,-1,15,-1);
    const __m128i m_b2 = _mm_setr_epi8(10,-1,-1,11,-1,-1,12,-1,-1,13,-1,-1,14,-1,-1,15);

    const __m256i shuf_r0 = _mm256_set_m128i(m_r0, m_r0);
    const __m256i shuf_g0 = _mm256_set_m128i(m_g0, m_g0);
    const __m256i shuf_b0 = _mm256_set_m128i(m_b0, m_b0);
    const __m256i shuf_r1 = _mm256_set_m128i(m_r1, m_r1);
    const __m256i shuf_g1 = _mm256_set_m128i(m_g1, m_g1);
    const __m256i shuf_b1 = _mm256_set_m128i(m_b1, m_b1);
    const __m256i shuf_r2 = _mm256_set_m128i(m_r2, m_r2);
    const __m256i shuf_g2 = _mm256_set_m128i(m_g2, m_g2);
    const __m256i shuf_b2 = _mm256_set_m128i(m_b2, m_b2);

    const __m256i out0 = _mm256_or_si256(_mm256_or_si256(_mm256_shuffle_epi8(r, shuf_r0),
                                                         _mm256_shuffle_epi8(g, shuf_g0)),
                                         _mm256_shuffle_epi8(b, shuf_b0));
    const __m256i out1 = _mm256_or_si256(_mm256_or_si256(_mm256_shuffle_epi8(r, shuf_r1),
                                                         _mm256_shuffle_epi8(g, shuf_g1)),
                                         _mm256_shuffle_epi8(b, shuf_b1));
    const __m256i out2 = _mm256_or_si256(_mm256_or_si256(_mm256_shuffle_epi8(r, shuf_r2),
                                                         _mm256_shuffle_epi8(g, shuf_g2)),
                                         _mm256_shuffle_epi8(b, shuf_b2));

    writer.append_ymm(_mm256_permute2x128_si256(out0, out1, 0x20));
    writer.append_ymm(_mm256_permute2x128_si256(out2, out0, 0x30));
    writer.append_ymm(_mm256_permute2x128_si256(out1, out2, 0x31));
}

template <typename Writer>
LJ_FORCE_INLINE void emit_32px_packed_avx2(__m256i r_lo, __m256i r_hi,
                                           __m256i g_lo, __m256i g_hi,
                                           __m256i b_lo, __m256i b_hi,
                                           Writer& writer, PixelFormat fmt) noexcept {
    const __m256i r = _mm256_permute4x64_epi64(_mm256_packus_epi16(r_lo, r_hi), 0xD8);
    const __m256i g = _mm256_permute4x64_epi64(_mm256_packus_epi16(g_lo, g_hi), 0xD8);
    const __m256i b = _mm256_permute4x64_epi64(_mm256_packus_epi16(b_lo, b_hi), 0xD8);
    emit_32px_bytes_packed_avx2(r, g, b, writer, fmt);
}

LJ_FORCE_INLINE void h_fancy_16_shift_avx2(__m256i s0, int16_t s_left, int16_t s_right,
                                           __m256i& out_lo, __m256i& out_hi) noexcept {
    const __m256i c8 = _mm256_set1_epi16(8);
    const __m256i c7 = _mm256_set1_epi16(7);
    const __m256i v_left  = _mm256_set1_epi16(s_left);
    const __m256i v_right = _mm256_set1_epi16(s_right);

    const __m256i hi_from = _mm256_permute2x128_si256(v_left, s0, 0x20);
    const __m256i sm1     = _mm256_alignr_epi8(s0, hi_from, 14);
    const __m256i lo_from = _mm256_permute2x128_si256(s0, v_right, 0x21);
    const __m256i sp1     = _mm256_alignr_epi8(lo_from, s0, 2);

    const __m256i s3   = _mm256_add_epi16(s0, _mm256_slli_epi16(s0, 1));
    const __m256i even = _mm256_srai_epi16(_mm256_add_epi16(_mm256_add_epi16(s3, sm1), c8), 4);
    const __m256i odd  = _mm256_srai_epi16(_mm256_add_epi16(_mm256_add_epi16(s3, sp1), c7), 4);
    const __m256i ilo  = _mm256_unpacklo_epi16(even, odd);
    const __m256i ihi  = _mm256_unpackhi_epi16(even, odd);
    out_lo = _mm256_permute2x128_si256(ilo, ihi, 0x20);
    out_hi = _mm256_permute2x128_si256(ilo, ihi, 0x31);
}

template <typename Writer>
LJ_FORCE_INLINE void emit_step_h2v2_fancy_16_avx2(const uint8_t* y, uint32_t x,
                                                  const int8_t* cb_cur, const int8_t* cb_nbr,
                                                  const int8_t* cr_cur, const int8_t* cr_nbr,
                                                  Writer& writer, PixelFormat fmt) noexcept {
    auto up16 = [&](const int8_t* cur_p, const int8_t* nbr_p, __m256i& out_lo, __m256i& out_hi) {
        const __m256i c0  = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cur_p + x)));
        const __m256i n0  = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(nbr_p + x)));
        const __m256i s0  = _mm256_add_epi16(_mm256_add_epi16(c0, _mm256_slli_epi16(c0, 1)), n0);
        const int16_t s_l = static_cast<int16_t>(3 * cur_p[x - 1]  + nbr_p[x - 1]);
        const int16_t s_r = static_cast<int16_t>(3 * cur_p[x + 16] + nbr_p[x + 16]);
        h_fancy_16_shift_avx2(s0, s_l, s_r, out_lo, out_hi);
    };
    __m256i cb_lo, cb_hi, cr_lo, cr_hi;
    up16(cb_cur, cb_nbr, cb_lo, cb_hi);
    up16(cr_cur, cr_nbr, cr_lo, cr_hi);
    const uint32_t ox = x * 2;
    const __m256i y_lo = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y + ox)));
    const __m256i y_hi = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y + ox + 16)));
    __m256i r_lo, g_lo, b_lo, r_hi, g_hi, b_hi;
    ycbcr16_i16_to_rgb16_i16_avx2(y_lo, cb_lo, cr_lo, r_lo, g_lo, b_lo);
    ycbcr16_i16_to_rgb16_i16_avx2(y_hi, cb_hi, cr_hi, r_hi, g_hi, b_hi);
    emit_32px_packed_avx2(r_lo, r_hi, g_lo, g_hi, b_lo, b_hi, writer, fmt);
}

LJ_FORCE_INLINE void step_h2v2_fancy_16_avx2(const uint8_t* y, uint32_t x,
                                             const int8_t* cb_cur, const int8_t* cb_nbr,
                                             const int8_t* cr_cur, const int8_t* cr_nbr,
                                             uint8_t* dst, uint32_t bpp, PixelFormat fmt) noexcept {
    DirectStoreWriter256 writer{dst + static_cast<size_t>(x * 2u) * bpp};
    emit_step_h2v2_fancy_16_avx2(y, x, cb_cur, cb_nbr, cr_cur, cr_nbr, writer, fmt);
}

// 2-row paired H2V2 fancy upsample + YCbCr->RGB: loads chroma cur/up/dn ONCE and computes 3*cur ONCE for both rows.
template <typename Writer>
LJ_FORCE_INLINE void emit_step_h2v2_fancy_pair_16_avx2(const uint8_t* y0, const uint8_t* y1, uint32_t x,
                                                       const int8_t* cb_up, const int8_t* cb_cur, const int8_t* cb_dn,
                                                       const int8_t* cr_up, const int8_t* cr_cur, const int8_t* cr_dn,
                                                       Writer& w0, Writer& w1, PixelFormat fmt) noexcept {
    auto up16_pair = [&](const int8_t* up_p, const int8_t* cur_p, const int8_t* dn_p,
                         __m256i& t_lo, __m256i& t_hi, __m256i& b_lo, __m256i& b_hi) {
        const __m256i cur = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cur_p + x)));
        const __m256i up  = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(up_p + x)));
        const __m256i dn  = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dn_p + x)));
        const __m256i c3  = _mm256_add_epi16(cur, _mm256_slli_epi16(cur, 1));
        const int32_t c_l3 = 3 * cur_p[x - 1];
        const int32_t c_r3 = 3 * cur_p[x + 16];
        h_fancy_16_shift_avx2(_mm256_add_epi16(c3, up),
                              static_cast<int16_t>(c_l3 + up_p[x - 1]),
                              static_cast<int16_t>(c_r3 + up_p[x + 16]), t_lo, t_hi);
        h_fancy_16_shift_avx2(_mm256_add_epi16(c3, dn),
                              static_cast<int16_t>(c_l3 + dn_p[x - 1]),
                              static_cast<int16_t>(c_r3 + dn_p[x + 16]), b_lo, b_hi);
    };
    __m256i cb0_lo, cb0_hi, cb1_lo, cb1_hi;
    __m256i cr0_lo, cr0_hi, cr1_lo, cr1_hi;
    up16_pair(cb_up, cb_cur, cb_dn, cb0_lo, cb0_hi, cb1_lo, cb1_hi);
    up16_pair(cr_up, cr_cur, cr_dn, cr0_lo, cr0_hi, cr1_lo, cr1_hi);

    const uint32_t ox = x * 2;
    const __m256i y0_lo = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y0 + ox)));
    const __m256i y0_hi = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y0 + ox + 16)));
    __m256i r_lo, g_lo, b_lo, r_hi, g_hi, b_hi;
    ycbcr16_i16_to_rgb16_i16_avx2(y0_lo, cb0_lo, cr0_lo, r_lo, g_lo, b_lo);
    ycbcr16_i16_to_rgb16_i16_avx2(y0_hi, cb0_hi, cr0_hi, r_hi, g_hi, b_hi);
    emit_32px_packed_avx2(r_lo, r_hi, g_lo, g_hi, b_lo, b_hi, w0, fmt);

    const __m256i y1_lo = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y1 + ox)));
    const __m256i y1_hi = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y1 + ox + 16)));
    ycbcr16_i16_to_rgb16_i16_avx2(y1_lo, cb1_lo, cr1_lo, r_lo, g_lo, b_lo);
    ycbcr16_i16_to_rgb16_i16_avx2(y1_hi, cb1_hi, cr1_hi, r_hi, g_hi, b_hi);
    emit_32px_packed_avx2(r_lo, r_hi, g_lo, g_hi, b_lo, b_hi, w1, fmt);
}

LJ_FORCE_INLINE void step_h2v2_fancy_pair_16_avx2(const uint8_t* y0, const uint8_t* y1, uint32_t x,
                                                  const int8_t* cb_up, const int8_t* cb_cur, const int8_t* cb_dn,
                                                  const int8_t* cr_up, const int8_t* cr_cur, const int8_t* cr_dn,
                                                  uint8_t* dst0, uint8_t* dst1, uint32_t bpp, PixelFormat fmt) noexcept {
    const size_t dst_off = static_cast<size_t>(x * 2u) * bpp;
    DirectStoreWriter256 w0{dst0 + dst_off};
    DirectStoreWriter256 w1{dst1 + dst_off};
    emit_step_h2v2_fancy_pair_16_avx2(y0, y1, x, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, w0, w1, fmt);
}

template <typename Writer>
LJ_FORCE_INLINE void emit_step_h2v1_fancy_16_avx2(const uint8_t* y, uint32_t x,
                                                  const int8_t* cb_cur, const int8_t* cr_cur,
                                                  Writer& writer, PixelFormat fmt) noexcept {
    const __m256i c3 = _mm256_set1_epi16(3);
    const __m256i c1 = _mm256_set1_epi16(1);
    const __m256i c2 = _mm256_set1_epi16(2);
    auto up16 = [&](const int8_t* p, __m256i& out_lo, __m256i& out_hi) {
        const __m256i m1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + x - 1)));
        const __m256i c0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + x)));
        const __m256i p1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + x + 1)));
        const __m256i c0x3 = _mm256_mullo_epi16(c0, c3);
        const __m256i even = _mm256_srai_epi16(_mm256_add_epi16(_mm256_add_epi16(c0x3, m1), c1), 2);
        const __m256i odd  = _mm256_srai_epi16(_mm256_add_epi16(_mm256_add_epi16(c0x3, p1), c2), 2);
        const __m256i ilo = _mm256_unpacklo_epi16(even, odd);
        const __m256i ihi = _mm256_unpackhi_epi16(even, odd);
        out_lo = _mm256_permute2x128_si256(ilo, ihi, 0x20);
        out_hi = _mm256_permute2x128_si256(ilo, ihi, 0x31);
    };
    __m256i cb_lo, cb_hi, cr_lo, cr_hi;
    up16(cb_cur, cb_lo, cb_hi);
    up16(cr_cur, cr_lo, cr_hi);
    const uint32_t ox = x * 2;
    const __m256i y_lo = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y + ox)));
    const __m256i y_hi = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y + ox + 16)));
    __m256i r_lo, g_lo, b_lo, r_hi, g_hi, b_hi;
    ycbcr16_i16_to_rgb16_i16_avx2(y_lo, cb_lo, cr_lo, r_lo, g_lo, b_lo);
    ycbcr16_i16_to_rgb16_i16_avx2(y_hi, cb_hi, cr_hi, r_hi, g_hi, b_hi);
    emit_32px_packed_avx2(r_lo, r_hi, g_lo, g_hi, b_lo, b_hi, writer, fmt);
}

LJ_FORCE_INLINE void step_h2v1_fancy_16_avx2(const uint8_t* y, uint32_t x,
                                             const int8_t* cb_cur, const int8_t* cr_cur,
                                             uint8_t* dst, uint32_t bpp, PixelFormat fmt) noexcept {
    DirectStoreWriter256 writer{dst + static_cast<size_t>(x * 2u) * bpp};
    emit_step_h2v1_fancy_16_avx2(y, x, cb_cur, cr_cur, writer, fmt);
}

template <typename Writer>
LJ_FORCE_INLINE void emit_step_h2_box_16_avx2(const uint8_t* y, uint32_t x,
                                              const int8_t* cb_cur, const int8_t* cr_cur,
                                              Writer& writer, PixelFormat fmt) noexcept {
    const __m256i cb = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb_cur + x)));
    const __m256i cr = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cr_cur + x)));
    __m256i dr, dg, db;
    ycbcr16_chroma_deltas_avx2(cb, cr, dr, dg, db);

    auto expand_dup = [](__m256i v, __m256i& lo, __m256i& hi) noexcept {
        const __m256i ilo = _mm256_unpacklo_epi16(v, v);
        const __m256i ihi = _mm256_unpackhi_epi16(v, v);
        lo = _mm256_permute2x128_si256(ilo, ihi, 0x20);
        hi = _mm256_permute2x128_si256(ilo, ihi, 0x31);
    };
    __m256i dr_lo, dr_hi, dg_lo, dg_hi, db_lo, db_hi;
    expand_dup(dr, dr_lo, dr_hi);
    expand_dup(dg, dg_lo, dg_hi);
    expand_dup(db, db_lo, db_hi);

    const uint32_t ox = x * 2;
    const __m256i y_lo = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y + ox)));
    const __m256i y_hi = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y + ox + 16)));
    emit_32px_packed_avx2(_mm256_add_epi16(y_lo, dr_lo), _mm256_add_epi16(y_hi, dr_hi),
                          _mm256_add_epi16(y_lo, dg_lo), _mm256_add_epi16(y_hi, dg_hi),
                          _mm256_add_epi16(y_lo, db_lo), _mm256_add_epi16(y_hi, db_hi), writer, fmt);
}

template <typename Writer>
LJ_FORCE_INLINE void emit_step_h2_box_pair_16_avx2(const uint8_t* y0, const uint8_t* y1, uint32_t x,
                                                   const int8_t* cb_cur, const int8_t* cr_cur,
                                                   Writer& w0, Writer& w1, PixelFormat fmt) noexcept {
    const __m256i cb = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb_cur + x)));
    const __m256i cr = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cr_cur + x)));
    __m256i dr, dg, db;
    ycbcr16_chroma_deltas_avx2(cb, cr, dr, dg, db);

    auto expand_dup = [](__m256i v, __m256i& lo, __m256i& hi) noexcept {
        const __m256i ilo = _mm256_unpacklo_epi16(v, v);
        const __m256i ihi = _mm256_unpackhi_epi16(v, v);
        lo = _mm256_permute2x128_si256(ilo, ihi, 0x20);
        hi = _mm256_permute2x128_si256(ilo, ihi, 0x31);
    };
    __m256i dr_lo, dr_hi, dg_lo, dg_hi, db_lo, db_hi;
    expand_dup(dr, dr_lo, dr_hi);
    expand_dup(dg, dg_lo, dg_hi);
    expand_dup(db, db_lo, db_hi);

    const uint32_t ox = x * 2;
    const __m256i y0_lo = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y0 + ox)));
    const __m256i y0_hi = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y0 + ox + 16)));
    emit_32px_packed_avx2(_mm256_add_epi16(y0_lo, dr_lo), _mm256_add_epi16(y0_hi, dr_hi),
                          _mm256_add_epi16(y0_lo, dg_lo), _mm256_add_epi16(y0_hi, dg_hi),
                          _mm256_add_epi16(y0_lo, db_lo), _mm256_add_epi16(y0_hi, db_hi), w0, fmt);

    const __m256i y1_lo = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y1 + ox)));
    const __m256i y1_hi = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y1 + ox + 16)));
    emit_32px_packed_avx2(_mm256_add_epi16(y1_lo, dr_lo), _mm256_add_epi16(y1_hi, dr_hi),
                          _mm256_add_epi16(y1_lo, dg_lo), _mm256_add_epi16(y1_hi, dg_hi),
                          _mm256_add_epi16(y1_lo, db_lo), _mm256_add_epi16(y1_hi, db_hi), w1, fmt);
}

LJ_FORCE_INLINE void step_h2_box_16_avx2(const uint8_t* y, uint32_t x,
                                          const int8_t* cb_cur, const int8_t* cr_cur,
                                          uint8_t* dst, uint32_t bpp, PixelFormat fmt) noexcept {
    DirectStoreWriter256 writer{dst + static_cast<size_t>(x * 2u) * bpp};
    emit_step_h2_box_16_avx2(y, x, cb_cur, cr_cur, writer, fmt);
}

} // anonymous namespace
} // namespace litejpeg::kernels::x86::detail
