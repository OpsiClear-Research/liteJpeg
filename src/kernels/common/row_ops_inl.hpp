// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "kernels/scalar/scalar_kernels.hpp"
#include "litejpeg/types.hpp"
#include "platform/compiler.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#elif defined(LITEJPEG_HAS_X86_SIMD)
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#else
#include <smmintrin.h>
#endif
#endif

namespace litejpeg::kernels::common {
namespace {

// -----------------------------------------------------------------------------
// ISA-local Byte Packing & Color Helpers
// -----------------------------------------------------------------------------

#if defined(LITEJPEG_HAS_X86_SIMD)

LJ_FORCE_INLINE void store_16px_rgb_bytes_sse41(__m128i r, __m128i g, __m128i b,
                                                uint8_t* dst, PixelFormat fmt) noexcept {
    if (fmt == PixelFormat::RGBA32 || fmt == PixelFormat::BGRA32) {
        if (fmt == PixelFormat::BGRA32) {
            const __m128i t = r; r = b; b = t;
        }
        const __m128i a     = _mm_set1_epi8(-1);
        const __m128i rg_lo = _mm_unpacklo_epi8(r, g);
        const __m128i rg_hi = _mm_unpackhi_epi8(r, g);
        const __m128i ba_lo = _mm_unpacklo_epi8(b, a);
        const __m128i ba_hi = _mm_unpackhi_epi8(b, a);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst +  0), _mm_unpacklo_epi16(rg_lo, ba_lo));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), _mm_unpackhi_epi16(rg_lo, ba_lo));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32), _mm_unpacklo_epi16(rg_hi, ba_hi));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 48), _mm_unpackhi_epi16(rg_hi, ba_hi));
        return;
    }
    if (fmt == PixelFormat::BGR24) {
        const __m128i t = r; r = b; b = t;
    }
    const __m128i m_r0 = _mm_setr_epi8( 0,-1,-1,  1,-1,-1,  2,-1,-1,  3,-1,-1,  4,-1,-1,  5);
    const __m128i m_g0 = _mm_setr_epi8(-1, 0,-1, -1, 1,-1, -1, 2,-1, -1, 3,-1, -1, 4,-1, -1);
    const __m128i m_b0 = _mm_setr_epi8(-1,-1, 0, -1,-1, 1, -1,-1, 2, -1,-1, 3, -1,-1, 4, -1);
    const __m128i m_r1 = _mm_setr_epi8(-1,-1, 6, -1,-1, 7, -1,-1, 8, -1,-1, 9, -1,-1,10, -1);
    const __m128i m_g1 = _mm_setr_epi8( 5,-1,-1,  6,-1,-1,  7,-1,-1,  8,-1,-1,  9,-1,-1, 10);
    const __m128i m_b1 = _mm_setr_epi8(-1, 5,-1, -1, 6,-1, -1, 7,-1, -1, 8,-1, -1, 9,-1, -1);
    const __m128i m_r2 = _mm_setr_epi8(-1,11,-1, -1,12,-1, -1,13,-1, -1,14,-1, -1,15,-1, -1);
    const __m128i m_g2 = _mm_setr_epi8(-1,-1,11, -1,-1,12, -1,-1,13, -1,-1,14, -1,-1,15, -1);
    const __m128i m_b2 = _mm_setr_epi8(10,-1,-1, 11,-1,-1, 12,-1,-1, 13,-1,-1, 14,-1,-1, 15);

    const __m128i o0 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r, m_r0), _mm_shuffle_epi8(g, m_g0)),
                                    _mm_shuffle_epi8(b, m_b0));
    const __m128i o1 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r, m_r1), _mm_shuffle_epi8(g, m_g1)),
                                    _mm_shuffle_epi8(b, m_b1));
    const __m128i o2 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r, m_r2), _mm_shuffle_epi8(g, m_g2)),
                                    _mm_shuffle_epi8(b, m_b2));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst +  0), o0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), o1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32), o2);
}

#endif

#if defined(LITEJPEG_HAS_X86_SIMD) && !defined(__AVX2__)

LJ_FORCE_INLINE void store_16px_cmyk_bytes_sse41(__m128i c, __m128i m, __m128i y, __m128i k,
                                                 uint8_t* dst) noexcept {
    const __m128i cm_lo = _mm_unpacklo_epi8(c, m);
    const __m128i cm_hi = _mm_unpackhi_epi8(c, m);
    const __m128i yk_lo = _mm_unpacklo_epi8(y, k);
    const __m128i yk_hi = _mm_unpackhi_epi8(y, k);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst +  0), _mm_unpacklo_epi16(cm_lo, yk_lo));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), _mm_unpackhi_epi16(cm_lo, yk_lo));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32), _mm_unpacklo_epi16(cm_hi, yk_hi));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 48), _mm_unpackhi_epi16(cm_hi, yk_hi));
}

LJ_FORCE_INLINE __m128i rgb16_to_gray8_sse41(__m128i r_lo, __m128i r_hi,
                                             __m128i g_lo, __m128i g_hi,
                                             __m128i b_lo, __m128i b_hi) noexcept {
    const __m128i c_rg = _mm_set1_epi32(static_cast<int32_t>((19235u << 16) | 19595u));
    const __m128i c_bg = _mm_set1_epi32(static_cast<int32_t>((19235u << 16) | 7471u));
    const __m128i c_h  = _mm_set1_epi32(32768);
    auto gray4 = [&](__m128i rg, __m128i bg) {
        return _mm_srli_epi32(_mm_add_epi32(_mm_add_epi32(_mm_madd_epi16(rg, c_rg), _mm_madd_epi16(bg, c_bg)), c_h), 16);
    };
    const __m128i y0 = gray4(_mm_unpacklo_epi16(r_lo, g_lo), _mm_unpacklo_epi16(b_lo, g_lo));
    const __m128i y1 = gray4(_mm_unpackhi_epi16(r_lo, g_lo), _mm_unpackhi_epi16(b_lo, g_lo));
    const __m128i y2 = gray4(_mm_unpacklo_epi16(r_hi, g_hi), _mm_unpacklo_epi16(b_hi, g_hi));
    const __m128i y3 = gray4(_mm_unpackhi_epi16(r_hi, g_hi), _mm_unpackhi_epi16(b_hi, g_hi));
    return _mm_packus_epi16(_mm_packs_epi32(y0, y1), _mm_packs_epi32(y2, y3));
}

LJ_FORCE_INLINE void ycbcr8_chroma_deltas_sse41(__m128i cb, __m128i cr,
                                                __m128i& out_dr, __m128i& out_dg, __m128i& out_db) noexcept {
    out_dr = _mm_add_epi16(cr, _mm_mulhrs_epi16(cr, _mm_set1_epi16(13172)));
    out_db = _mm_add_epi16(cb, _mm_mulhrs_epi16(cb, _mm_set1_epi16(25297)));
    const __m128i c_gp = _mm_set1_epi32(static_cast<int32_t>((static_cast<uint32_t>(static_cast<uint16_t>(-22554)) << 16) | 18734u));
    const __m128i c_h  = _mm_set1_epi32(32768);
    const __m128i m_lo = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(cr, cb), c_gp), c_h), 16);
    const __m128i m_hi = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(cr, cb), c_gp), c_h), 16);
    out_dg = _mm_sub_epi16(_mm_packs_epi32(m_lo, m_hi), cr);
}

LJ_FORCE_INLINE void ycbcr8_i16_to_rgb8_i16_sse41(__m128i y, __m128i cb, __m128i cr,
                                                  __m128i& r, __m128i& g, __m128i& b) noexcept {
    __m128i dr, dg, db;
    ycbcr8_chroma_deltas_sse41(cb, cr, dr, dg, db);
    r = _mm_add_epi16(y, dr);
    g = _mm_add_epi16(y, dg);
    b = _mm_add_epi16(y, db);
}

#elif defined(__AVX2__)

LJ_FORCE_INLINE void store_32px_cmyk_bytes_avx2(__m256i c, __m256i m, __m256i y, __m256i k,
                                                uint8_t* dst) noexcept {
    const __m256i cm_lo = _mm256_unpacklo_epi8(c, m);
    const __m256i cm_hi = _mm256_unpackhi_epi8(c, m);
    const __m256i yk_lo = _mm256_unpacklo_epi8(y, k);
    const __m256i yk_hi = _mm256_unpackhi_epi8(y, k);
    const __m256i o0 = _mm256_unpacklo_epi16(cm_lo, yk_lo);
    const __m256i o1 = _mm256_unpackhi_epi16(cm_lo, yk_lo);
    const __m256i o2 = _mm256_unpacklo_epi16(cm_hi, yk_hi);
    const __m256i o3 = _mm256_unpackhi_epi16(cm_hi, yk_hi);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst +   0), _mm256_castsi256_si128(o0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst +  16), _mm256_castsi256_si128(o1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst +  32), _mm256_castsi256_si128(o2));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst +  48), _mm256_castsi256_si128(o3));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst +  64), _mm256_extracti128_si256(o0, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst +  80), _mm256_extracti128_si256(o1, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst +  96), _mm256_extracti128_si256(o2, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 112), _mm256_extracti128_si256(o3, 1));
}

LJ_FORCE_INLINE void store_32px_rgb_bytes_avx2(__m256i r, __m256i g, __m256i b,
                                               uint8_t* dst, PixelFormat fmt) noexcept {
    if (fmt == PixelFormat::RGBA32 || fmt == PixelFormat::BGRA32) {
        if (fmt == PixelFormat::BGRA32) {
            const __m256i t = r; r = b; b = t;
        }
        store_32px_cmyk_bytes_avx2(r, g, b, _mm256_set1_epi8(-1), dst);
        return;
    }
    if (fmt == PixelFormat::BGR24) {
        const __m256i t = r; r = b; b = t;
    }
    // RGB24 expects bytes 0..15 in lo128 and 16..31 in hi128 without crossing lanes.
    const __m128i m_r0 = _mm_setr_epi8( 0,-1,-1,  1,-1,-1,  2,-1,-1,  3,-1,-1,  4,-1,-1,  5);
    const __m128i m_g0 = _mm_setr_epi8(-1, 0,-1, -1, 1,-1, -1, 2,-1, -1, 3,-1, -1, 4,-1, -1);
    const __m128i m_b0 = _mm_setr_epi8(-1,-1, 0, -1,-1, 1, -1,-1, 2, -1,-1, 3, -1,-1, 4, -1);
    const __m128i m_r1 = _mm_setr_epi8(-1,-1, 6, -1,-1, 7, -1,-1, 8, -1,-1, 9, -1,-1,10, -1);
    const __m128i m_g1 = _mm_setr_epi8( 5,-1,-1,  6,-1,-1,  7,-1,-1,  8,-1,-1,  9,-1,-1, 10);
    const __m128i m_b1 = _mm_setr_epi8(-1, 5,-1, -1, 6,-1, -1, 7,-1, -1, 8,-1, -1, 9,-1, -1);
    const __m128i m_r2 = _mm_setr_epi8(-1,11,-1, -1,12,-1, -1,13,-1, -1,14,-1, -1,15,-1, -1);
    const __m128i m_g2 = _mm_setr_epi8(-1,-1,11, -1,-1,12, -1,-1,13, -1,-1,14, -1,-1,15, -1);
    const __m128i m_b2 = _mm_setr_epi8(10,-1,-1, 11,-1,-1, 12,-1,-1, 13,-1,-1, 14,-1,-1, 15);
    auto bcast = [](__m128i m) { return _mm256_set_m128i(m, m); };

    const __m256i out0 = _mm256_or_si256(_mm256_or_si256(_mm256_shuffle_epi8(r, bcast(m_r0)),
                                                         _mm256_shuffle_epi8(g, bcast(m_g0))),
                                         _mm256_shuffle_epi8(b, bcast(m_b0)));
    const __m256i out1 = _mm256_or_si256(_mm256_or_si256(_mm256_shuffle_epi8(r, bcast(m_r1)),
                                                         _mm256_shuffle_epi8(g, bcast(m_g1))),
                                         _mm256_shuffle_epi8(b, bcast(m_b1)));
    const __m256i out2 = _mm256_or_si256(_mm256_or_si256(_mm256_shuffle_epi8(r, bcast(m_r2)),
                                                         _mm256_shuffle_epi8(g, bcast(m_g2))),
                                         _mm256_shuffle_epi8(b, bcast(m_b2)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst +  0), _mm256_castsi256_si128(out0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), _mm256_castsi256_si128(out1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32), _mm256_castsi256_si128(out2));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 48), _mm256_extracti128_si256(out0, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 64), _mm256_extracti128_si256(out1, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 80), _mm256_extracti128_si256(out2, 1));
}

LJ_FORCE_INLINE __m256i rgb16_to_gray8_avx2(__m256i r_lo, __m256i r_hi,
                                            __m256i g_lo, __m256i g_hi,
                                            __m256i b_lo, __m256i b_hi) noexcept {
    const __m256i c_rg = _mm256_set1_epi32(static_cast<int32_t>((19235u << 16) | 19595u));
    const __m256i c_bg = _mm256_set1_epi32(static_cast<int32_t>((19235u << 16) | 7471u));
    const __m256i c_h  = _mm256_set1_epi32(32768);
    auto gray8 = [&](__m256i rg, __m256i bg) {
        return _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(rg, c_rg), _mm256_madd_epi16(bg, c_bg)), c_h), 16);
    };
    const __m256i y0 = gray8(_mm256_unpacklo_epi16(r_lo, g_lo), _mm256_unpacklo_epi16(b_lo, g_lo));
    const __m256i y1 = gray8(_mm256_unpackhi_epi16(r_lo, g_lo), _mm256_unpackhi_epi16(b_lo, g_lo));
    const __m256i y2 = gray8(_mm256_unpacklo_epi16(r_hi, g_hi), _mm256_unpacklo_epi16(b_hi, g_hi));
    const __m256i y3 = gray8(_mm256_unpackhi_epi16(r_hi, g_hi), _mm256_unpackhi_epi16(b_hi, g_hi));
    return _mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_packs_epi32(y0, y1), _mm256_packs_epi32(y2, y3)), 0xD8);
}

LJ_FORCE_INLINE void ycbcr16_i16_to_rgb16_avx2(__m256i y, __m256i cb, __m256i cr,
                                               __m256i& out_r, __m256i& out_g, __m256i& out_b) noexcept {
    const __m256i dr = _mm256_add_epi16(cr, _mm256_mulhrs_epi16(cr, _mm256_set1_epi16(13172)));
    const __m256i db = _mm256_add_epi16(cb, _mm256_mulhrs_epi16(cb, _mm256_set1_epi16(25297)));
    const __m256i c_gp = _mm256_set1_epi32(static_cast<int32_t>((static_cast<uint32_t>(static_cast<uint16_t>(-22554)) << 16) | 18734u));
    const __m256i c_h  = _mm256_set1_epi32(32768);
    const __m256i m_lo = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(cr, cb), c_gp), c_h), 16);
    const __m256i m_hi = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(cr, cb), c_gp), c_h), 16);
    const __m256i dg   = _mm256_sub_epi16(_mm256_packs_epi32(m_lo, m_hi), cr);
    out_r = _mm256_add_epi16(y, dr);
    out_g = _mm256_add_epi16(y, dg);
    out_b = _mm256_add_epi16(y, db);
}

#elif defined(__aarch64__) || defined(_M_ARM64)

LJ_FORCE_INLINE void store_16px_rgb_bytes_neon(uint8x16_t r, uint8x16_t g, uint8x16_t b,
                                               uint8_t* dst, PixelFormat fmt) noexcept {
    switch (fmt) {
        case PixelFormat::RGB24: { uint8x16x3_t p{{r, g, b}}; vst3q_u8(dst, p); break; }
        case PixelFormat::BGR24: { uint8x16x3_t p{{b, g, r}}; vst3q_u8(dst, p); break; }
        case PixelFormat::RGBA32: { uint8x16x4_t p{{r, g, b, vdupq_n_u8(0xFFu)}}; vst4q_u8(dst, p); break; }
        case PixelFormat::BGRA32: { uint8x16x4_t p{{b, g, r, vdupq_n_u8(0xFFu)}}; vst4q_u8(dst, p); break; }
        default: break;
    }
}

LJ_FORCE_INLINE void ycbcr8_s16_to_rgb8_neon(int16x8_t y, int16x8_t cb, int16x8_t cr,
                                             int16x8_t& out_r, int16x8_t& out_g, int16x8_t& out_b) noexcept {
    const int16x8_t dr = vaddq_s16(cr, vqrdmulhq_n_s16(cr, 13172));
    const int16x8_t db = vaddq_s16(cb, vqrdmulhq_n_s16(cb, 25297));
    const int32x4_t half = vdupq_n_s32(32768);
    const int32x4_t g_lo = vmlal_n_s16(vmlal_n_s16(half, vget_low_s16(cr), 18734), vget_low_s16(cb), -22554);
    const int32x4_t g_hi = vmlal_n_s16(vmlal_n_s16(half, vget_high_s16(cr), 18734), vget_high_s16(cb), -22554);
    const int16x8_t dg = vsubq_s16(vcombine_s16(vshrn_n_s32(g_lo, 16), vshrn_n_s32(g_hi, 16)), cr);
    out_r = vaddq_s16(y, dr);
    out_g = vaddq_s16(y, dg);
    out_b = vaddq_s16(y, db);
}

LJ_FORCE_INLINE uint8x16_t rgb16_to_gray8_neon(uint16x8_t r_lo, uint16x8_t r_hi,
                                               uint16x8_t g_lo, uint16x8_t g_hi,
                                               uint16x8_t b_lo, uint16x8_t b_hi) noexcept {
    auto gray4 = [](uint16x4_t r, uint16x4_t g, uint16x4_t b) {
        uint32x4_t s = vdupq_n_u32(32768u);
        s = vmlal_n_u16(s, r, 19595u);
        s = vmlal_n_u16(s, g, 38470u);
        s = vmlal_n_u16(s, b, 7471u);
        return vshrn_n_u32(s, 16);
    };
    const uint16x8_t y_lo = vcombine_u16(gray4(vget_low_u16(r_lo), vget_low_u16(g_lo), vget_low_u16(b_lo)),
                                         gray4(vget_high_u16(r_lo), vget_high_u16(g_lo), vget_high_u16(b_lo)));
    const uint16x8_t y_hi = vcombine_u16(gray4(vget_low_u16(r_hi), vget_low_u16(g_hi), vget_low_u16(b_hi)),
                                         gray4(vget_high_u16(r_hi), vget_high_u16(g_hi), vget_high_u16(b_hi)));
    return vcombine_u8(vmovn_u16(y_lo), vmovn_u16(y_hi));
}

#endif

// -----------------------------------------------------------------------------
// 1. H1V2 Fancy Upsample Row (4:4:0)
// -----------------------------------------------------------------------------
inline void upsample_h1v2_fancy_row_u8_simd(const uint8_t* LJ_RESTRICT cur, const uint8_t* LJ_RESTRICT nbr,
                                            uint8_t* LJ_RESTRICT out, uint32_t w, bool lower_phase) noexcept {
    uint32_t x = 0u;
    const uint16_t bias16 = lower_phase ? 2u : 1u;
#if defined(__AVX512BW__)
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i vbias512 = _mm512_set1_epi16(static_cast<int16_t>(bias16));
    for (; x + 64u <= w; x += 64u) {
        const __m512i c = _mm512_loadu_si512(cur + x);
        const __m512i n = _mm512_loadu_si512(nbr + x);
        auto step32 = [&](__m512i c16, __m512i n16) {
            const __m512i c3 = _mm512_add_epi16(c16, _mm512_slli_epi16(c16, 1));
            return _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(c3, n16), vbias512), 2);
        };
        const __m512i lo = step32(_mm512_unpacklo_epi8(c, zero512), _mm512_unpacklo_epi8(n, zero512));
        const __m512i hi = step32(_mm512_unpackhi_epi8(c, zero512), _mm512_unpackhi_epi8(n, zero512));
        _mm512_storeu_si512(out + x, _mm512_packus_epi16(lo, hi));
    }
#endif
#if defined(__AVX2__)
    const __m256i zero256 = _mm256_setzero_si256();
    const __m256i vbias256 = _mm256_set1_epi16(static_cast<int16_t>(bias16));
    for (; x + 32u <= w; x += 32u) {
        const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur + x));
        const __m256i n = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(nbr + x));
        auto step16 = [&](__m256i c16, __m256i n16) {
            const __m256i c3 = _mm256_add_epi16(c16, _mm256_slli_epi16(c16, 1));
            return _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(c3, n16), vbias256), 2);
        };
        const __m256i lo = step16(_mm256_unpacklo_epi8(c, zero256), _mm256_unpacklo_epi8(n, zero256));
        const __m256i hi = step16(_mm256_unpackhi_epi8(c, zero256), _mm256_unpackhi_epi8(n, zero256));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + x), _mm256_packus_epi16(lo, hi));
    }
#elif defined(LITEJPEG_HAS_X86_SIMD)
    const __m128i zero128 = _mm_setzero_si128();
    const __m128i vbias128 = _mm_set1_epi16(static_cast<int16_t>(bias16));
    for (; x + 16u <= w; x += 16u) {
        const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur + x));
        const __m128i n = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nbr + x));
        auto step8 = [&](__m128i c16, __m128i n16) {
            const __m128i c3 = _mm_add_epi16(c16, _mm_slli_epi16(c16, 1));
            return _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(c3, n16), vbias128), 2);
        };
        const __m128i lo = step8(_mm_unpacklo_epi8(c, zero128), _mm_unpacklo_epi8(n, zero128));
        const __m128i hi = step8(_mm_unpackhi_epi8(c, zero128), _mm_unpackhi_epi8(n, zero128));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + x), _mm_packus_epi16(lo, hi));
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    const uint16x8_t vbias = vdupq_n_u16(bias16);
    const uint8x8_t v3 = vdup_n_u8(3u);
    for (; x + 16u <= w; x += 16u) {
        const uint8x16_t c = vld1q_u8(cur + x);
        const uint8x16_t n = vld1q_u8(nbr + x);
        const uint16x8_t lo = vaddq_u16(vmlal_u8(vmovl_u8(vget_low_u8(n)),  vget_low_u8(c),  v3), vbias);
        const uint16x8_t hi = vaddq_u16(vmlal_u8(vmovl_u8(vget_high_u8(n)), vget_high_u8(c), v3), vbias);
        vst1q_u8(out + x, vcombine_u8(vshrn_n_u16(lo, 2), vshrn_n_u16(hi, 2)));
    }
#endif
    if (x < w) {
        scalar::upsample_h1v2_fancy_row_u8(cur + x, nbr + x, out + x, w - x, lower_phase);
    }
}

// -----------------------------------------------------------------------------
// 2. H2V1 Fancy Upsample Row (4:2:2)
// -----------------------------------------------------------------------------
inline void upsample_h2v1_fancy_row_u8_simd(const uint8_t* LJ_RESTRICT cur, uint8_t* LJ_RESTRICT out,
                                            uint32_t in_w, uint32_t out_w) noexcept {
    if (in_w <= 2u || out_w < 4u) {
        scalar::upsample_h2v1_fancy_row_u8(cur, out, in_w, out_w);
        return;
    }
    out[0] = cur[0];
    out[1] = static_cast<uint8_t>((3u * cur[0] + cur[1] + 2u) >> 2);

    uint32_t x = 1u;
    const uint32_t lim = (std::min)(in_w - 1u, out_w / 2u);
#if defined(__AVX512BW__)
    const __m512i c1_512 = _mm512_set1_epi16(1);
    const __m512i c2_512 = _mm512_set1_epi16(2);
    for (; x + 32u <= lim; x += 32u) {
        const __m512i m1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur + x - 1u)));
        const __m512i c0 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur + x)));
        const __m512i p1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur + x + 1u)));
        const __m512i c3 = _mm512_add_epi16(c0, _mm512_slli_epi16(c0, 1));
        const __m512i ev = _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(c3, m1), c1_512), 2);
        const __m512i od = _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(c3, p1), c2_512), 2);
        _mm512_storeu_si512(out + 2u * x, _mm512_or_si512(ev, _mm512_slli_epi16(od, 8)));
    }
#endif
#if defined(__AVX2__)
    const __m256i c1_256 = _mm256_set1_epi16(1);
    const __m256i c2_256 = _mm256_set1_epi16(2);
    for (; x + 16u <= lim; x += 16u) {
        const __m256i m1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cur + x - 1u)));
        const __m256i c0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cur + x)));
        const __m256i p1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cur + x + 1u)));
        const __m256i c3 = _mm256_add_epi16(c0, _mm256_slli_epi16(c0, 1));
        const __m256i ev = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(c3, m1), c1_256), 2);
        const __m256i od = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(c3, p1), c2_256), 2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 2u * x), _mm256_or_si256(ev, _mm256_slli_epi16(od, 8)));
    }
#elif defined(LITEJPEG_HAS_X86_SIMD)
    const __m128i c1_128 = _mm_set1_epi16(1);
    const __m128i c2_128 = _mm_set1_epi16(2);
    for (; x + 8u <= lim; x += 8u) {
        const __m128i m1 = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cur + x - 1u)));
        const __m128i c0 = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cur + x)));
        const __m128i p1 = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cur + x + 1u)));
        const __m128i c3 = _mm_add_epi16(c0, _mm_slli_epi16(c0, 1));
        const __m128i ev = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(c3, m1), c1_128), 2);
        const __m128i od = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(c3, p1), c2_128), 2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2u * x), _mm_or_si128(ev, _mm_slli_epi16(od, 8)));
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    const uint16x8_t v1 = vdupq_n_u16(1u);
    const uint16x8_t v2 = vdupq_n_u16(2u);
    const uint8x8_t v3  = vdup_n_u8(3u);
    for (; x + 8u <= lim; x += 8u) {
        const uint8x8_t m1 = vld1_u8(cur + x - 1u);
        const uint8x8_t c0 = vld1_u8(cur + x);
        const uint8x8_t p1 = vld1_u8(cur + x + 1u);
        const uint16x8_t ev = vshrq_n_u16(vaddq_u16(vmlal_u8(vmovl_u8(m1), c0, v3), v1), 2);
        const uint16x8_t od = vshrq_n_u16(vaddq_u16(vmlal_u8(vmovl_u8(p1), c0, v3), v2), 2);
        vst1q_u8(out + 2u * x, vreinterpretq_u8_u16(vorrq_u16(ev, vshlq_n_u16(od, 8))));
    }
#endif
    for (; x + 1u < in_w; ++x) {
        const uint32_t c = cur[x];
        const uint32_t ox = x * 2u;
        if (ox < out_w) out[ox] = static_cast<uint8_t>((3u * c + cur[x - 1u] + 1u) >> 2);
        if (ox + 1u < out_w) out[ox + 1u] = static_cast<uint8_t>((3u * c + cur[x + 1u] + 2u) >> 2);
    }
    const uint32_t last = in_w - 1u;
    const uint32_t ox = last * 2u;
    if (ox < out_w) out[ox] = static_cast<uint8_t>((3u * cur[last] + cur[last - 1u] + 1u) >> 2);
    if (ox + 1u < out_w) out[ox + 1u] = cur[last];
}

// -----------------------------------------------------------------------------
// 3. H2V2 Fancy Upsample Row (4:2:0)
// -----------------------------------------------------------------------------
inline void upsample_h2v2_fancy_row_u8_simd(const uint8_t* LJ_RESTRICT cur, const uint8_t* LJ_RESTRICT nbr,
                                            uint8_t* LJ_RESTRICT out, uint32_t in_w, uint32_t out_w) noexcept {
    if (in_w <= 2u || out_w < 4u) {
        scalar::upsample_h2v2_fancy_row_u8(cur, nbr, out, in_w, out_w);
        return;
    }
    const uint32_t s0_edge = 3u * cur[0] + nbr[0];
    const uint32_t s1_edge = 3u * cur[1] + nbr[1];
    out[0] = static_cast<uint8_t>((4u * s0_edge + 8u) >> 4);
    out[1] = static_cast<uint8_t>((3u * s0_edge + s1_edge + 7u) >> 4);

    uint32_t x = 1u;
    const uint32_t lim = (std::min)(in_w - 1u, out_w / 2u);
#if defined(__AVX512BW__)
    if (x + 32u <= lim) {
        const __m512i c8_512 = _mm512_set1_epi16(8);
        const __m512i c7_512 = _mm512_set1_epi16(7);
        alignas(64) static constexpr uint16_t kShL1_u8[32]{
            31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62
        };
        alignas(64) static constexpr uint16_t kShR1_u8[32]{
            1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32
        };
        const __m512i shl1 = _mm512_load_si512(kShL1_u8);
        const __m512i shr1 = _mm512_load_si512(kShR1_u8);
        auto vsum32 = [&](uint32_t pos) noexcept {
            const __m512i c = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur + pos)));
            const __m512i n = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(nbr + pos)));
            return _mm512_add_epi16(_mm512_add_epi16(c, _mm512_slli_epi16(c, 1)), n);
        };
        __m512i s_prev = _mm512_set1_epi16(static_cast<int16_t>(s0_edge));
        __m512i s_cur = vsum32(x);
        for (; x + 32u <= lim; x += 32u) {
            const __m512i s_next = (x + 64u <= lim)
                ? vsum32(x + 32u)
                : _mm512_set1_epi16(static_cast<int16_t>(3u * cur[x + 32u] + nbr[x + 32u]));
            const __m512i sm1 = _mm512_permutex2var_epi16(s_prev, shl1, s_cur);
            const __m512i sp1 = _mm512_permutex2var_epi16(s_cur, shr1, s_next);
            const __m512i s3  = _mm512_add_epi16(s_cur, _mm512_slli_epi16(s_cur, 1));
            const __m512i ev  = _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(s3, sm1), c8_512), 4);
            const __m512i od  = _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(s3, sp1), c7_512), 4);
            _mm512_storeu_si512(out + 2u * x, _mm512_or_si512(ev, _mm512_slli_epi16(od, 8)));
            s_prev = s_cur;
            s_cur = s_next;
        }
    }
#endif
#if defined(__AVX2__)
    if (x + 16u <= lim) {
        const __m256i c8_256 = _mm256_set1_epi16(8);
        const __m256i c7_256 = _mm256_set1_epi16(7);
        auto vsum16 = [&](uint32_t pos) noexcept {
            const __m256i c = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cur + pos)));
            const __m256i n = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(nbr + pos)));
            return _mm256_add_epi16(_mm256_add_epi16(c, _mm256_slli_epi16(c, 1)), n);
        };
        __m256i s_prev = _mm256_set1_epi16(static_cast<int16_t>(3u * cur[x - 1u] + nbr[x - 1u]));
        __m256i s_cur = vsum16(x);
        for (; x + 16u <= lim; x += 16u) {
            const __m256i s_next = (x + 32u <= lim)
                ? vsum16(x + 16u)
                : _mm256_set1_epi16(static_cast<int16_t>(3u * cur[x + 16u] + nbr[x + 16u]));
            const __m256i sm1 = _mm256_alignr_epi8(s_cur, _mm256_permute2x128_si256(s_prev, s_cur, 0x21), 14);
            const __m256i sp1 = _mm256_alignr_epi8(_mm256_permute2x128_si256(s_cur, s_next, 0x21), s_cur, 2);
            const __m256i s3  = _mm256_add_epi16(s_cur, _mm256_slli_epi16(s_cur, 1));
            const __m256i ev  = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(s3, sm1), c8_256), 4);
            const __m256i od  = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(s3, sp1), c7_256), 4);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 2u * x), _mm256_or_si256(ev, _mm256_slli_epi16(od, 8)));
            s_prev = s_cur;
            s_cur = s_next;
        }
    }
#elif defined(LITEJPEG_HAS_X86_SIMD)
    if (x + 8u <= lim) {
        const __m128i c8_128 = _mm_set1_epi16(8);
        const __m128i c7_128 = _mm_set1_epi16(7);
        auto vsum8 = [&](uint32_t pos) noexcept {
            const __m128i c = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cur + pos)));
            const __m128i n = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(nbr + pos)));
            return _mm_add_epi16(_mm_add_epi16(c, _mm_slli_epi16(c, 1)), n);
        };
        __m128i s_prev = _mm_set1_epi16(static_cast<int16_t>(3u * cur[x - 1u] + nbr[x - 1u]));
        __m128i s_cur = vsum8(x);
        for (; x + 8u <= lim; x += 8u) {
            const __m128i s_next = (x + 16u <= lim)
                ? vsum8(x + 8u)
                : _mm_set1_epi16(static_cast<int16_t>(3u * cur[x + 8u] + nbr[x + 8u]));
            const __m128i sm1 = _mm_alignr_epi8(s_cur, s_prev, 14);
            const __m128i sp1 = _mm_alignr_epi8(s_next, s_cur, 2);
            const __m128i s3  = _mm_add_epi16(s_cur, _mm_slli_epi16(s_cur, 1));
            const __m128i ev  = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(s3, sm1), c8_128), 4);
            const __m128i od  = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(s3, sp1), c7_128), 4);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2u * x), _mm_or_si128(ev, _mm_slli_epi16(od, 8)));
            s_prev = s_cur;
            s_cur = s_next;
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    if (x + 8u <= lim) {
        const uint16x8_t v8 = vdupq_n_u16(8u);
        const uint16x8_t v7 = vdupq_n_u16(7u);
        const uint8x8_t v3  = vdup_n_u8(3u);
        auto vsum8 = [&](uint32_t pos) noexcept {
            return vmlal_u8(vmovl_u8(vld1_u8(nbr + pos)), vld1_u8(cur + pos), v3);
        };
        uint16x8_t s_prev = vdupq_n_u16(static_cast<uint16_t>(3u * cur[x - 1u] + nbr[x - 1u]));
        uint16x8_t s_cur = vsum8(x);
        for (; x + 8u <= lim; x += 8u) {
            const uint16x8_t s_next = (x + 16u <= lim)
                ? vsum8(x + 8u)
                : vdupq_n_u16(static_cast<uint16_t>(3u * cur[x + 8u] + nbr[x + 8u]));
            const uint16x8_t sm1 = vextq_u16(s_prev, s_cur, 7);
            const uint16x8_t sp1 = vextq_u16(s_cur, s_next, 1);
            const uint16x8_t s3  = vaddq_u16(s_cur, vshlq_n_u16(s_cur, 1));
            const uint16x8_t ev  = vshrq_n_u16(vaddq_u16(vaddq_u16(s3, sm1), v8), 4);
            const uint16x8_t od  = vshrq_n_u16(vaddq_u16(vaddq_u16(s3, sp1), v7), 4);
            vst1q_u8(out + 2u * x, vreinterpretq_u8_u16(vorrq_u16(ev, vshlq_n_u16(od, 8))));
            s_prev = s_cur;
            s_cur = s_next;
        }
    }
#endif
    uint32_t s_cur = 3u * cur[x - 1u] + nbr[x - 1u];
    uint32_t s_next = 3u * cur[x] + nbr[x];
    for (; x + 1u < in_w; ++x) {
        const uint32_t s_prev = s_cur;
        s_cur = s_next;
        s_next = 3u * cur[x + 1u] + nbr[x + 1u];
        const uint32_t ox = x * 2u;
        if (ox < out_w) out[ox] = static_cast<uint8_t>((3u * s_cur + s_prev + 8u) >> 4);
        if (ox + 1u < out_w) out[ox + 1u] = static_cast<uint8_t>((3u * s_cur + s_next + 7u) >> 4);
    }
    const uint32_t s_prev = s_cur;
    s_cur = s_next;
    const uint32_t ox = (in_w - 1u) * 2u;
    if (ox < out_w) out[ox] = static_cast<uint8_t>((3u * s_cur + s_prev + 8u) >> 4);
    if (ox + 1u < out_w) out[ox + 1u] = static_cast<uint8_t>((4u * s_cur + 7u) >> 4);
}

// -----------------------------------------------------------------------------
// 4. Box Upsample Row
// -----------------------------------------------------------------------------
inline void upsample_box_row_u8_simd(const uint8_t* LJ_RESTRICT cur, uint8_t* LJ_RESTRICT out,
                                     uint32_t in_w, uint32_t out_w, uint8_t h_ratio) noexcept {
    if (in_w == 0u || out_w == 0u) return;
    if (h_ratio == 1u) {
        const uint32_t copy_w = (std::min)(in_w, out_w);
        std::memcpy(out, cur, copy_w);
        if (out_w > in_w) std::memset(out + in_w, cur[in_w - 1u], out_w - in_w);
        return;
    }
    if (h_ratio != 2u) {
        scalar::upsample_box_row_u8(cur, out, in_w, out_w, h_ratio);
        return;
    }
    uint32_t x = 0u;
    const uint32_t pairs = (std::min)(in_w, out_w / 2u);
#if defined(__AVX512BW__)
    const __m512i rep512 = _mm512_set1_epi16(0x0101);
    for (; x + 32u <= pairs; x += 32u) {
        const __m512i v = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur + x)));
        _mm512_storeu_si512(out + 2u * x, _mm512_mullo_epi16(v, rep512));
    }
#endif
#if defined(__AVX2__)
    const __m256i rep256 = _mm256_set1_epi16(0x0101);
    for (; x + 16u <= pairs; x += 16u) {
        const __m256i v = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cur + x)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 2u * x), _mm256_mullo_epi16(v, rep256));
    }
#elif defined(LITEJPEG_HAS_X86_SIMD)
    for (; x + 16u <= pairs; x += 16u) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur + x));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2u * x),      _mm_unpacklo_epi8(v, v));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2u * x + 16), _mm_unpackhi_epi8(v, v));
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    for (; x + 16u <= pairs; x += 16u) {
        const uint8x16_t v = vld1q_u8(cur + x);
        const uint8x16x2_t p{{v, v}};
        vst2q_u8(out + 2u * x, p);
    }
#endif
    for (; x < pairs; ++x) {
        out[2u * x] = cur[x];
        out[2u * x + 1u] = cur[x];
    }
    for (uint32_t ox = x * 2u; ox < out_w; ++ox) {
        out[ox] = cur[(std::min)(ox / 2u, in_w - 1u)];
    }
}

// -----------------------------------------------------------------------------
// 5. RGB -> Packed Row
// -----------------------------------------------------------------------------
inline void rgb_to_packed_row_simd(const uint8_t* LJ_RESTRICT r, const uint8_t* LJ_RESTRICT g,
                                   const uint8_t* LJ_RESTRICT b, uint8_t* LJ_RESTRICT dst,
                                   uint32_t width, PixelFormat fmt) noexcept {
    if (width == 0u) return;
    uint32_t x = 0u;
    if (fmt == PixelFormat::Gray8) {
#if defined(__AVX512BW__)
        const __m512i z512 = _mm512_setzero_si512();
        const __m512i c_rg = _mm512_set1_epi32(static_cast<int32_t>((19235u << 16) | 19595u));
        const __m512i c_bg = _mm512_set1_epi32(static_cast<int32_t>((19235u << 16) | 7471u));
        const __m512i c_h  = _mm512_set1_epi32(32768);
        auto gray16 = [&](__m512i rg, __m512i bg) {
            return _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(_mm512_madd_epi16(rg, c_rg), _mm512_madd_epi16(bg, c_bg)), c_h), 16);
        };
        for (; x + 64u <= width; x += 64u) {
            const __m512i rv = _mm512_loadu_si512(r + x);
            const __m512i gv = _mm512_loadu_si512(g + x);
            const __m512i bv = _mm512_loadu_si512(b + x);
            const __m512i rl = _mm512_unpacklo_epi8(rv, z512), rh = _mm512_unpackhi_epi8(rv, z512);
            const __m512i gl = _mm512_unpacklo_epi8(gv, z512), gh = _mm512_unpackhi_epi8(gv, z512);
            const __m512i bl = _mm512_unpacklo_epi8(bv, z512), bh = _mm512_unpackhi_epi8(bv, z512);
            const __m512i lo16 = _mm512_packs_epi32(gray16(_mm512_unpacklo_epi16(rl, gl), _mm512_unpacklo_epi16(bl, gl)),
                                                    gray16(_mm512_unpackhi_epi16(rl, gl), _mm512_unpackhi_epi16(bl, gl)));
            const __m512i hi16 = _mm512_packs_epi32(gray16(_mm512_unpacklo_epi16(rh, gh), _mm512_unpacklo_epi16(bh, gh)),
                                                    gray16(_mm512_unpackhi_epi16(rh, gh), _mm512_unpackhi_epi16(bh, gh)));
            _mm512_storeu_si512(dst + x, _mm512_packus_epi16(lo16, hi16));
        }
#endif
#if defined(__AVX2__)
        const __m256i z256 = _mm256_setzero_si256();
        for (; x + 32u <= width; x += 32u) {
            const __m256i rv = _mm256_permute4x64_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + x)), 0xD8);
            const __m256i gv = _mm256_permute4x64_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g + x)), 0xD8);
            const __m256i bv = _mm256_permute4x64_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + x)), 0xD8);
            const __m256i y8 = rgb16_to_gray8_avx2(_mm256_unpacklo_epi8(rv, z256), _mm256_unpackhi_epi8(rv, z256),
                                                   _mm256_unpacklo_epi8(gv, z256), _mm256_unpackhi_epi8(gv, z256),
                                                   _mm256_unpacklo_epi8(bv, z256), _mm256_unpackhi_epi8(bv, z256));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + x), y8);
        }
#elif defined(LITEJPEG_HAS_X86_SIMD)
        const __m128i z = _mm_setzero_si128();
        for (; x + 16u <= width; x += 16u) {
            const __m128i rv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r + x));
            const __m128i gv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g + x));
            const __m128i bv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + x));
            const __m128i y8 = rgb16_to_gray8_sse41(_mm_unpacklo_epi8(rv, z), _mm_unpackhi_epi8(rv, z),
                                                    _mm_unpacklo_epi8(gv, z), _mm_unpackhi_epi8(gv, z),
                                                    _mm_unpacklo_epi8(bv, z), _mm_unpackhi_epi8(bv, z));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x), y8);
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        for (; x + 16u <= width; x += 16u) {
            const uint8x16_t rv = vld1q_u8(r + x);
            const uint8x16_t gv = vld1q_u8(g + x);
            const uint8x16_t bv = vld1q_u8(b + x);
            vst1q_u8(dst + x, rgb16_to_gray8_neon(vmovl_u8(vget_low_u8(rv)), vmovl_u8(vget_high_u8(rv)),
                                                  vmovl_u8(vget_low_u8(gv)), vmovl_u8(vget_high_u8(gv)),
                                                  vmovl_u8(vget_low_u8(bv)), vmovl_u8(vget_high_u8(bv))));
        }
#endif
        if (x < width) scalar::rgb_to_packed_row(r + x, g + x, b + x, dst + x, width - x, fmt);
        return;
    }

    const uint32_t bpp = (fmt == PixelFormat::RGB24 || fmt == PixelFormat::BGR24) ? 3u : 4u;
#if defined(__AVX2__)
    for (; x + 32u <= width; x += 32u) {
        const __m256i rv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + x));
        const __m256i gv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g + x));
        const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + x));
        store_32px_rgb_bytes_avx2(rv, gv, bv, dst + static_cast<size_t>(x) * bpp, fmt);
    }
#elif defined(LITEJPEG_HAS_X86_SIMD)
    for (; x + 16u <= width; x += 16u) {
        const __m128i rv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r + x));
        const __m128i gv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g + x));
        const __m128i bv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + x));
        store_16px_rgb_bytes_sse41(rv, gv, bv, dst + static_cast<size_t>(x) * bpp, fmt);
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    for (; x + 16u <= width; x += 16u) {
        store_16px_rgb_bytes_neon(vld1q_u8(r + x), vld1q_u8(g + x), vld1q_u8(b + x),
                                  dst + static_cast<size_t>(x) * bpp, fmt);
    }
#endif
    if (x < width) {
        scalar::rgb_to_packed_row(r + x, g + x, b + x, dst + static_cast<size_t>(x) * bpp, width - x, fmt);
    }
}

// -----------------------------------------------------------------------------
// 6. Unsigned YCbCr -> Packed Row (for upsampled ComponentRows)
// -----------------------------------------------------------------------------
inline void ycbcr_u8_to_packed_row_simd(const uint8_t* LJ_RESTRICT y, const uint8_t* LJ_RESTRICT cb_u8,
                                        const uint8_t* LJ_RESTRICT cr_u8, uint8_t* LJ_RESTRICT dst,
                                        uint32_t width, PixelFormat fmt) noexcept {
    if (width == 0u) return;
    if (fmt == PixelFormat::Gray8) {
        std::memcpy(dst, y, width);
        return;
    }
    const uint32_t bpp = (fmt == PixelFormat::RGB24 || fmt == PixelFormat::BGR24) ? 3u : 4u;
    uint32_t x = 0u;
#if defined(__AVX2__)
    const __m256i v_128 = _mm256_set1_epi16(128);
    for (; x + 32u <= width; x += 32u) {
        const __m256i y_lo  = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y + x)));
        const __m256i y_hi  = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y + x + 16u)));
        const __m256i cb_lo = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb_u8 + x))), v_128);
        const __m256i cb_hi = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb_u8 + x + 16u))), v_128);
        const __m256i cr_lo = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cr_u8 + x))), v_128);
        const __m256i cr_hi = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cr_u8 + x + 16u))), v_128);
        __m256i r0, g0, b0, r1, g1, b1;
        ycbcr16_i16_to_rgb16_avx2(y_lo, cb_lo, cr_lo, r0, g0, b0);
        ycbcr16_i16_to_rgb16_avx2(y_hi, cb_hi, cr_hi, r1, g1, b1);
        const __m256i r8 = _mm256_permute4x64_epi64(_mm256_packus_epi16(r0, r1), 0xD8);
        const __m256i g8 = _mm256_permute4x64_epi64(_mm256_packus_epi16(g0, g1), 0xD8);
        const __m256i b8 = _mm256_permute4x64_epi64(_mm256_packus_epi16(b0, b1), 0xD8);
        store_32px_rgb_bytes_avx2(r8, g8, b8, dst + static_cast<size_t>(x) * bpp, fmt);
    }
#elif defined(LITEJPEG_HAS_X86_SIMD)
    const __m128i v_128 = _mm_set1_epi16(128);
    for (; x + 16u <= width; x += 16u) {
        const __m128i y_lo  = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(y + x)));
        const __m128i y_hi  = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(y + x + 8u)));
        const __m128i cb_lo = _mm_sub_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cb_u8 + x))), v_128);
        const __m128i cb_hi = _mm_sub_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cb_u8 + x + 8u))), v_128);
        const __m128i cr_lo = _mm_sub_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cr_u8 + x))), v_128);
        const __m128i cr_hi = _mm_sub_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cr_u8 + x + 8u))), v_128);
        __m128i r0, g0, b0, r1, g1, b1;
        ycbcr8_i16_to_rgb8_i16_sse41(y_lo, cb_lo, cr_lo, r0, g0, b0);
        ycbcr8_i16_to_rgb8_i16_sse41(y_hi, cb_hi, cr_hi, r1, g1, b1);
        store_16px_rgb_bytes_sse41(_mm_packus_epi16(r0, r1), _mm_packus_epi16(g0, g1), _mm_packus_epi16(b0, b1),
                                   dst + static_cast<size_t>(x) * bpp, fmt);
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t xor80 = vdupq_n_u8(0x80u);
    for (; x + 16u <= width; x += 16u) {
        const uint8x16_t y8  = vld1q_u8(y + x);
        const int8x16_t  cb8 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(cb_u8 + x), xor80));
        const int8x16_t  cr8 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(cr_u8 + x), xor80));
        int16x8_t r0, g0, b0, r1, g1, b1;
        ycbcr8_s16_to_rgb8_neon(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(y8))),
                                vmovl_s8(vget_low_s8(cb8)), vmovl_s8(vget_low_s8(cr8)), r0, g0, b0);
        ycbcr8_s16_to_rgb8_neon(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(y8))),
                                vmovl_s8(vget_high_s8(cb8)), vmovl_s8(vget_high_s8(cr8)), r1, g1, b1);
        store_16px_rgb_bytes_neon(vcombine_u8(vqmovun_s16(r0), vqmovun_s16(r1)),
                                  vcombine_u8(vqmovun_s16(g0), vqmovun_s16(g1)),
                                  vcombine_u8(vqmovun_s16(b0), vqmovun_s16(b1)),
                                  dst + static_cast<size_t>(x) * bpp, fmt);
    }
#endif
    while (x < width) {
        int8_t cb_i8[64], cr_i8[64];
        const uint32_t cnt = (std::min)(width - x, 64u);
        for (uint32_t i = 0; i < cnt; ++i) {
            cb_i8[i] = static_cast<int8_t>(static_cast<int>(cb_u8[x + i]) - 128);
            cr_i8[i] = static_cast<int8_t>(static_cast<int>(cr_u8[x + i]) - 128);
        }
        scalar::ycbcr_to_packed_row(y + x, cb_i8, cr_i8, dst + static_cast<size_t>(x) * bpp, cnt, fmt);
        x += cnt;
    }
}

// -----------------------------------------------------------------------------
// 7. CMYK / YCCK -> Packed Row
// -----------------------------------------------------------------------------
inline void cmyk_to_packed_row_simd(const uint8_t* LJ_RESTRICT c0, const uint8_t* LJ_RESTRICT c1,
                                    const uint8_t* LJ_RESTRICT c2, const uint8_t* LJ_RESTRICT c3,
                                    uint8_t* LJ_RESTRICT dst, uint32_t width, PixelFormat fmt,
                                    bool is_ycck, bool adobe_app14) noexcept {
    if (width == 0u) return;
    const uint32_t bpp = fmt == PixelFormat::Gray8 ? 1u :
                         (fmt == PixelFormat::RGB24 || fmt == PixelFormat::BGR24) ? 3u : 4u;
    uint32_t x = 0u;

#if defined(__AVX2__)
    const __m256i v_128 = _mm256_set1_epi16(128);
    const __m256i v_ff  = _mm256_set1_epi8(-1);
    const __m256i v_127 = _mm256_set1_epi16(127);
    const __m256i v_1   = _mm256_set1_epi16(1);
    auto div255 = [&](__m256i ink, __m256i blk) {
        const __m256i p = _mm256_add_epi16(_mm256_mullo_epi16(ink, blk), v_127);
        return _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(p, _mm256_srli_epi16(p, 8)), v_1), 8);
    };
    for (; x + 32u <= width; x += 32u) {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c0 + x));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c1 + x));
        __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c2 + x));
        __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c3 + x));
        if (is_ycck) {
            const __m256i y0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v0));
            const __m256i y1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v0, 1));
            const __m256i cb0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(v1)), v_128);
            const __m256i cb1 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(v1, 1)), v_128);
            const __m256i cr0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(v2)), v_128);
            const __m256i cr1 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(v2, 1)), v_128);
            __m256i r0, g0, b0, r1, g1, b1;
            ycbcr16_i16_to_rgb16_avx2(y0, cb0, cr0, r0, g0, b0);
            ycbcr16_i16_to_rgb16_avx2(y1, cb1, cr1, r1, g1, b1);
            v0 = _mm256_xor_si256(_mm256_permute4x64_epi64(_mm256_packus_epi16(r0, r1), 0xD8), v_ff);
            v1 = _mm256_xor_si256(_mm256_permute4x64_epi64(_mm256_packus_epi16(g0, g1), 0xD8), v_ff);
            v2 = _mm256_xor_si256(_mm256_permute4x64_epi64(_mm256_packus_epi16(b0, b1), 0xD8), v_ff);
        }
        if (fmt == PixelFormat::CMYK32) {
            store_32px_cmyk_bytes_avx2(v0, v1, v2, v3, dst + static_cast<size_t>(x) * 4u);
            continue;
        }
        if (!adobe_app14) {
            v0 = _mm256_xor_si256(v0, v_ff);
            v1 = _mm256_xor_si256(v1, v_ff);
            v2 = _mm256_xor_si256(v2, v_ff);
            v3 = _mm256_xor_si256(v3, v_ff);
        }
        const __m256i kl = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v3));
        const __m256i kh = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v3, 1));
        const __m256i rl = div255(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(v0)), kl);
        const __m256i rh = div255(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(v0, 1)), kh);
        const __m256i gl = div255(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(v1)), kl);
        const __m256i gh = div255(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(v1, 1)), kh);
        const __m256i bl = div255(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(v2)), kl);
        const __m256i bh = div255(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(v2, 1)), kh);
        if (fmt == PixelFormat::Gray8) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + x), rgb16_to_gray8_avx2(rl, rh, gl, gh, bl, bh));
        } else {
            store_32px_rgb_bytes_avx2(
                _mm256_permute4x64_epi64(_mm256_packus_epi16(rl, rh), 0xD8),
                _mm256_permute4x64_epi64(_mm256_packus_epi16(gl, gh), 0xD8),
                _mm256_permute4x64_epi64(_mm256_packus_epi16(bl, bh), 0xD8),
                dst + static_cast<size_t>(x) * bpp, fmt);
        }
    }
#elif defined(LITEJPEG_HAS_X86_SIMD)
    const __m128i v_128 = _mm_set1_epi16(128);
    const __m128i v_ff  = _mm_set1_epi8(-1);
    const __m128i v_127 = _mm_set1_epi16(127);
    const __m128i v_1   = _mm_set1_epi16(1);
    auto div255 = [&](__m128i ink, __m128i blk) {
        const __m128i p = _mm_add_epi16(_mm_mullo_epi16(ink, blk), v_127);
        return _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(p, _mm_srli_epi16(p, 8)), v_1), 8);
    };
    for (; x + 16u <= width; x += 16u) {
        __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c0 + x));
        __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c1 + x));
        __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c2 + x));
        __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c3 + x));
        if (is_ycck) {
            const __m128i z = _mm_setzero_si128();
            const __m128i y0 = _mm_unpacklo_epi8(v0, z), y1 = _mm_unpackhi_epi8(v0, z);
            const __m128i cb0 = _mm_sub_epi16(_mm_unpacklo_epi8(v1, z), v_128);
            const __m128i cb1 = _mm_sub_epi16(_mm_unpackhi_epi8(v1, z), v_128);
            const __m128i cr0 = _mm_sub_epi16(_mm_unpacklo_epi8(v2, z), v_128);
            const __m128i cr1 = _mm_sub_epi16(_mm_unpackhi_epi8(v2, z), v_128);
            __m128i r0, g0, b0, r1, g1, b1;
            ycbcr8_i16_to_rgb8_i16_sse41(y0, cb0, cr0, r0, g0, b0);
            ycbcr8_i16_to_rgb8_i16_sse41(y1, cb1, cr1, r1, g1, b1);
            v0 = _mm_xor_si128(_mm_packus_epi16(r0, r1), v_ff);
            v1 = _mm_xor_si128(_mm_packus_epi16(g0, g1), v_ff);
            v2 = _mm_xor_si128(_mm_packus_epi16(b0, b1), v_ff);
        }
        if (fmt == PixelFormat::CMYK32) {
            store_16px_cmyk_bytes_sse41(v0, v1, v2, v3, dst + static_cast<size_t>(x) * 4u);
            continue;
        }
        if (!adobe_app14) {
            v0 = _mm_xor_si128(v0, v_ff); v1 = _mm_xor_si128(v1, v_ff);
            v2 = _mm_xor_si128(v2, v_ff); v3 = _mm_xor_si128(v3, v_ff);
        }
        const __m128i z = _mm_setzero_si128();
        const __m128i kl = _mm_unpacklo_epi8(v3, z), kh = _mm_unpackhi_epi8(v3, z);
        const __m128i rl = div255(_mm_unpacklo_epi8(v0, z), kl), rh = div255(_mm_unpackhi_epi8(v0, z), kh);
        const __m128i gl = div255(_mm_unpacklo_epi8(v1, z), kl), gh = div255(_mm_unpackhi_epi8(v1, z), kh);
        const __m128i bl = div255(_mm_unpacklo_epi8(v2, z), kl), bh = div255(_mm_unpackhi_epi8(v2, z), kh);
        if (fmt == PixelFormat::Gray8) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x), rgb16_to_gray8_sse41(rl, rh, gl, gh, bl, bh));
        } else {
            store_16px_rgb_bytes_sse41(_mm_packus_epi16(rl, rh), _mm_packus_epi16(gl, gh),
                                       _mm_packus_epi16(bl, bh), dst + static_cast<size_t>(x) * bpp, fmt);
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t xor80 = vdupq_n_u8(0x80u);
    const uint8x16_t v_ff  = vdupq_n_u8(0xFFu);
    const uint16x8_t v_127 = vdupq_n_u16(127u);
    const uint16x8_t v_1   = vdupq_n_u16(1u);
    auto div255_8 = [&](uint8x8_t ink, uint8x8_t blk) {
        const uint16x8_t p = vmlal_u8(v_127, ink, blk);
        return vshrn_n_u16(vaddq_u16(vaddq_u16(p, vshrq_n_u16(p, 8)), v_1), 8);
    };
    auto div255_16 = [&](uint16x8_t ink, uint16x8_t blk) {
        const uint16x8_t p = vaddq_u16(vmulq_u16(ink, blk), v_127);
        return vshrq_n_u16(vaddq_u16(vaddq_u16(p, vshrq_n_u16(p, 8)), v_1), 8);
    };
    for (; x + 16u <= width; x += 16u) {
        uint8x16_t v0 = vld1q_u8(c0 + x);
        uint8x16_t v1 = vld1q_u8(c1 + x);
        uint8x16_t v2 = vld1q_u8(c2 + x);
        uint8x16_t v3 = vld1q_u8(c3 + x);
        if (is_ycck) {
            const int8x16_t cb8 = vreinterpretq_s8_u8(veorq_u8(v1, xor80));
            const int8x16_t cr8 = vreinterpretq_s8_u8(veorq_u8(v2, xor80));
            int16x8_t r0, g0, b0, r1, g1, b1;
            ycbcr8_s16_to_rgb8_neon(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v0))),
                                    vmovl_s8(vget_low_s8(cb8)), vmovl_s8(vget_low_s8(cr8)), r0, g0, b0);
            ycbcr8_s16_to_rgb8_neon(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(v0))),
                                    vmovl_s8(vget_high_s8(cb8)), vmovl_s8(vget_high_s8(cr8)), r1, g1, b1);
            v0 = veorq_u8(vcombine_u8(vqmovun_s16(r0), vqmovun_s16(r1)), v_ff);
            v1 = veorq_u8(vcombine_u8(vqmovun_s16(g0), vqmovun_s16(g1)), v_ff);
            v2 = veorq_u8(vcombine_u8(vqmovun_s16(b0), vqmovun_s16(b1)), v_ff);
        }
        if (fmt == PixelFormat::CMYK32) {
            uint8x16x4_t p{{v0, v1, v2, v3}};
            vst4q_u8(dst + static_cast<size_t>(x) * 4u, p);
            continue;
        }
        if (!adobe_app14) {
            v0 = veorq_u8(v0, v_ff); v1 = veorq_u8(v1, v_ff);
            v2 = veorq_u8(v2, v_ff); v3 = veorq_u8(v3, v_ff);
        }
        if (fmt == PixelFormat::Gray8) {
            const uint16x8_t kl = vmovl_u8(vget_low_u8(v3)), kh = vmovl_u8(vget_high_u8(v3));
            const uint16x8_t rl = div255_16(vmovl_u8(vget_low_u8(v0)), kl), rh = div255_16(vmovl_u8(vget_high_u8(v0)), kh);
            const uint16x8_t gl = div255_16(vmovl_u8(vget_low_u8(v1)), kl), gh = div255_16(vmovl_u8(vget_high_u8(v1)), kh);
            const uint16x8_t bl = div255_16(vmovl_u8(vget_low_u8(v2)), kl), bh = div255_16(vmovl_u8(vget_high_u8(v2)), kh);
            vst1q_u8(dst + x, rgb16_to_gray8_neon(rl, rh, gl, gh, bl, bh));
        } else {
            const uint8x16_t r8 = vcombine_u8(div255_8(vget_low_u8(v0), vget_low_u8(v3)), div255_8(vget_high_u8(v0), vget_high_u8(v3)));
            const uint8x16_t g8 = vcombine_u8(div255_8(vget_low_u8(v1), vget_low_u8(v3)), div255_8(vget_high_u8(v1), vget_high_u8(v3)));
            const uint8x16_t b8 = vcombine_u8(div255_8(vget_low_u8(v2), vget_low_u8(v3)), div255_8(vget_high_u8(v2), vget_high_u8(v3)));
            store_16px_rgb_bytes_neon(r8, g8, b8, dst + static_cast<size_t>(x) * bpp, fmt);
        }
    }
#endif
    if (x < width) {
        scalar::cmyk_to_packed_row(c0 + x, c1 + x, c2 + x, c3 + x,
                                   dst + static_cast<size_t>(x) * bpp, width - x,
                                   fmt, is_ycck, adobe_app14);
    }
}

// -----------------------------------------------------------------------------
// 8. NV12 / NV21 Chroma Row (h_ratio in {1, 2}, v_ratio in {1, 2})
// -----------------------------------------------------------------------------
template <typename SampleT>
inline void nv12_chroma_row_simd_impl(const SampleT* LJ_RESTRICT cb0, const SampleT* LJ_RESTRICT cb1,
                                      const SampleT* LJ_RESTRICT cr0, const SampleT* LJ_RESTRICT cr1,
                                      uint8_t* LJ_RESTRICT dst, uint32_t pairs, uint32_t rem_w,
                                      uint8_t h_ratio, bool is_nv21) noexcept {
    if (pairs == 0u) return;
    constexpr bool kSigned = std::is_same_v<SampleT, int8_t>;
    const SampleT* a0 = is_nv21 ? cr0 : cb0;
    const SampleT* a1 = is_nv21 ? cr1 : cb1;
    const SampleT* b0 = is_nv21 ? cb0 : cr0;
    const SampleT* b1 = is_nv21 ? cb1 : cr1;
    uint32_t k = 0u;
    auto u8_at = [](const SampleT* p, uint32_t idx) noexcept -> uint8_t {
        if constexpr (kSigned) return static_cast<uint8_t>(static_cast<uint8_t>(p[idx]) ^ 0x80u);
        else return p[idx];
    };

    if (h_ratio == 2u) {
        const bool same_rows = (a0 == a1) && (b0 == b1);
#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
        alignas(64) static constexpr uint8_t kPermLo[64]{
            0,64,1,65,2,66,3,67,4,68,5,69,6,70,7,71,8,72,9,73,10,74,11,75,12,76,13,77,14,78,15,79,
            16,80,17,81,18,82,19,83,20,84,21,85,22,86,23,87,24,88,25,89,26,90,27,91,28,92,29,93,30,94,31,95
        };
        alignas(64) static constexpr uint8_t kPermHi[64]{
            32,96,33,97,34,98,35,99,36,100,37,101,38,102,39,103,40,104,41,105,42,106,43,107,44,108,45,109,46,110,47,111,
            48,112,49,113,50,114,51,115,52,116,53,117,54,118,55,119,56,120,57,121,58,122,59,123,60,124,61,125,62,126,63,127
        };
        const __m512i idx_lo = _mm512_load_si512(kPermLo);
        const __m512i idx_hi = _mm512_load_si512(kPermHi);
        const __m512i s512 = _mm512_set1_epi8(static_cast<char>(0x80));
        auto load64 = [&](const SampleT* p) noexcept {
            __m512i v = _mm512_loadu_si512(p);
            if constexpr (kSigned) v = _mm512_xor_si512(v, s512);
            return v;
        };
        for (; k + 64u <= pairs; k += 64u) {
            __m512i ca = load64(a0 + k);
            __m512i cb = load64(b0 + k);
            if (!same_rows) {
                ca = _mm512_avg_epu8(ca, load64(a1 + k));
                cb = _mm512_avg_epu8(cb, load64(b1 + k));
            }
            _mm512_storeu_si512(dst + 2u * k,        _mm512_permutex2var_epi8(ca, idx_lo, cb));
            _mm512_storeu_si512(dst + 2u * k + 64u,  _mm512_permutex2var_epi8(ca, idx_hi, cb));
        }
#endif
#if defined(__AVX2__)
        const __m256i s256 = _mm256_set1_epi8(static_cast<char>(0x80));
        auto load32 = [&](const SampleT* p) noexcept {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
            if constexpr (kSigned) v = _mm256_xor_si256(v, s256);
            return v;
        };
        for (; k + 32u <= pairs; k += 32u) {
            __m256i ca = load32(a0 + k);
            __m256i cb = load32(b0 + k);
            if (!same_rows) {
                ca = _mm256_avg_epu8(ca, load32(a1 + k));
                cb = _mm256_avg_epu8(cb, load32(b1 + k));
            }
            const __m256i lo = _mm256_unpacklo_epi8(ca, cb);
            const __m256i hi = _mm256_unpackhi_epi8(ca, cb);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2u * k),       _mm256_permute2x128_si256(lo, hi, 0x20));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2u * k + 32u), _mm256_permute2x128_si256(lo, hi, 0x31));
        }
#endif
#if defined(LITEJPEG_HAS_X86_SIMD)
        const __m128i s128 = _mm_set1_epi8(static_cast<char>(0x80));
        auto load16 = [&](const SampleT* p) noexcept {
            __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            if constexpr (kSigned) v = _mm_xor_si128(v, s128);
            return v;
        };
        for (; k + 16u <= pairs; k += 16u) {
            __m128i ca = load16(a0 + k);
            __m128i cb = load16(b0 + k);
            if (!same_rows) {
                ca = _mm_avg_epu8(ca, load16(a1 + k));
                cb = _mm_avg_epu8(cb, load16(b1 + k));
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 2u * k),      _mm_unpacklo_epi8(ca, cb));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 2u * k + 16), _mm_unpackhi_epi8(ca, cb));
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        const uint8x16_t s128 = vdupq_n_u8(0x80u);
        auto load16 = [&](const SampleT* p) noexcept {
            uint8x16_t v = vld1q_u8(reinterpret_cast<const uint8_t*>(p));
            if constexpr (kSigned) v = veorq_u8(v, s128);
            return v;
        };
        for (; k + 16u <= pairs; k += 16u) {
            uint8x16_t ca = load16(a0 + k);
            uint8x16_t cb = load16(b0 + k);
            if (!same_rows) {
                ca = vrhaddq_u8(ca, load16(a1 + k));
                cb = vrhaddq_u8(cb, load16(b1 + k));
            }
            const uint8x16x2_t p{{ca, cb}};
            vst2q_u8(dst + 2u * k, p);
        }
#endif
        for (; k < pairs; ++k) {
            const uint8_t va0 = u8_at(a0, k);
            const uint8_t vb0 = u8_at(b0, k);
            dst[2u * k]      = same_rows ? va0 : static_cast<uint8_t>((uint32_t{va0} + u8_at(a1, k) + 1u) >> 1);
            dst[2u * k + 1u] = same_rows ? vb0 : static_cast<uint8_t>((uint32_t{vb0} + u8_at(b1, k) + 1u) >> 1);
        }
        return;
    }

    // h_ratio == 1: average horizontal pairs (2*k, 2*k+1) and vertical rows (0, 1).
    const uint32_t safe_pairs = (std::min)(pairs, rem_w / 2u);
#if defined(__AVX512BW__)
    const __m512i ones512 = _mm512_set1_epi8(1);
    const __m512i two512  = _mm512_set1_epi16(2);
    const __m512i sx512   = _mm512_set1_epi8(static_cast<char>(0x80));
    auto pair_sum32 = [&](const SampleT* p0, const SampleT* p1) {
        __m512i v0 = _mm512_loadu_si512(p0);
        __m512i v1 = _mm512_loadu_si512(p1);
        if constexpr (kSigned) {
            v0 = _mm512_xor_si512(v0, sx512);
            v1 = _mm512_xor_si512(v1, sx512);
        }
        const __m512i s0 = _mm512_maddubs_epi16(v0, ones512);
        const __m512i s1 = _mm512_maddubs_epi16(v1, ones512);
        return _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(s0, s1), two512), 2);
    };
    for (; k + 32u <= safe_pairs; k += 32u) {
        const __m512i va = pair_sum32(a0 + 2u * k, a1 + 2u * k);
        const __m512i vb = pair_sum32(b0 + 2u * k, b1 + 2u * k);
        _mm512_storeu_si512(dst + 2u * k, _mm512_or_si512(va, _mm512_slli_epi16(vb, 8)));
    }
#endif
#if defined(__AVX2__)
    const __m256i ones256 = _mm256_set1_epi8(1);
    const __m256i two256  = _mm256_set1_epi16(2);
    const __m256i sx256   = _mm256_set1_epi8(static_cast<char>(0x80));
    auto pair_sum16 = [&](const SampleT* p0, const SampleT* p1) {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1));
        if constexpr (kSigned) {
            v0 = _mm256_xor_si256(v0, sx256);
            v1 = _mm256_xor_si256(v1, sx256);
        }
        const __m256i s0 = _mm256_maddubs_epi16(v0, ones256);
        const __m256i s1 = _mm256_maddubs_epi16(v1, ones256);
        return _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(s0, s1), two256), 2);
    };
    for (; k + 16u <= safe_pairs; k += 16u) {
        const __m256i va = pair_sum16(a0 + 2u * k, a1 + 2u * k);
        const __m256i vb = pair_sum16(b0 + 2u * k, b1 + 2u * k);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2u * k),
                            _mm256_or_si256(va, _mm256_slli_epi16(vb, 8)));
    }
#endif
#if defined(LITEJPEG_HAS_X86_SIMD)
    const __m128i ones = _mm_set1_epi8(1);
    const __m128i two  = _mm_set1_epi16(2);
    const __m128i sx128 = _mm_set1_epi8(static_cast<char>(0x80));
    auto pair_sum8 = [&](const SampleT* p0, const SampleT* p1) {
        __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0));
        __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1));
        if constexpr (kSigned) {
            v0 = _mm_xor_si128(v0, sx128);
            v1 = _mm_xor_si128(v1, sx128);
        }
        const __m128i s0 = _mm_maddubs_epi16(v0, ones);
        const __m128i s1 = _mm_maddubs_epi16(v1, ones);
        return _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(s0, s1), two), 2);
    };
    for (; k + 8u <= safe_pairs; k += 8u) {
        const __m128i va = pair_sum8(a0 + 2u * k, a1 + 2u * k);
        const __m128i vb = pair_sum8(b0 + 2u * k, b1 + 2u * k);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 2u * k), _mm_or_si128(va, _mm_slli_epi16(vb, 8)));
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t sx128 = vdupq_n_u8(0x80u);
    auto pair_sum8 = [&](const SampleT* p0, const SampleT* p1) {
        uint8x16_t v0 = vld1q_u8(reinterpret_cast<const uint8_t*>(p0));
        uint8x16_t v1 = vld1q_u8(reinterpret_cast<const uint8_t*>(p1));
        if constexpr (kSigned) {
            v0 = veorq_u8(v0, sx128);
            v1 = veorq_u8(v1, sx128);
        }
        const uint16x8_t s0 = vpaddlq_u8(v0);
        const uint16x8_t s1 = vpaddlq_u8(v1);
        return vrshrn_n_u16(vaddq_u16(s0, s1), 2);
    };
    for (; k + 8u <= safe_pairs; k += 8u) {
        const uint8x8x2_t p{{pair_sum8(a0 + 2u * k, a1 + 2u * k), pair_sum8(b0 + 2u * k, b1 + 2u * k)}};
        vst2_u8(dst + 2u * k, p);
    }
#endif
    for (; k < pairs; ++k) {
        const uint32_t x0 = 2u * k;
        const uint32_t x1 = (x0 + 1u < rem_w) ? (x0 + 1u) : x0;
        dst[2u * k]      = static_cast<uint8_t>((uint32_t{u8_at(a0, x0)} + u8_at(a0, x1) + u8_at(a1, x0) + u8_at(a1, x1) + 2u) >> 2);
        dst[2u * k + 1u] = static_cast<uint8_t>((uint32_t{u8_at(b0, x0)} + u8_at(b0, x1) + u8_at(b1, x0) + u8_at(b1, x1) + 2u) >> 2);
    }
}

inline void nv12_chroma_row_simd(const uint8_t* LJ_RESTRICT cb0, const uint8_t* LJ_RESTRICT cb1,
                                 const uint8_t* LJ_RESTRICT cr0, const uint8_t* LJ_RESTRICT cr1,
                                 uint8_t* LJ_RESTRICT dst, uint32_t pairs, uint32_t rem_w,
                                 uint8_t h_ratio, bool is_nv21) noexcept {
    nv12_chroma_row_simd_impl(cb0, cb1, cr0, cr1, dst, pairs, rem_w, h_ratio, is_nv21);
}

inline void nv12_chroma_i8_row_simd(const int8_t* LJ_RESTRICT cb0, const int8_t* LJ_RESTRICT cb1,
                                    const int8_t* LJ_RESTRICT cr0, const int8_t* LJ_RESTRICT cr1,
                                    uint8_t* LJ_RESTRICT dst, uint32_t pairs, uint32_t rem_w,
                                    uint8_t h_ratio, bool is_nv21) noexcept {
    nv12_chroma_row_simd_impl(cb0, cb1, cr0, cr1, dst, pairs, rem_w, h_ratio, is_nv21);
}

// -----------------------------------------------------------------------------
// 9. 8-bit -> 16-bit Expansion (v * 257 == (v << 8) | v on little-endian)
// -----------------------------------------------------------------------------
inline void expand_u8_to_u16_simd(const uint8_t* LJ_RESTRICT src, uint8_t* LJ_RESTRICT dst,
                                  uint32_t count) noexcept {
    uint32_t i = 0u;
#if defined(__AVX512BW__)
    for (; i + 32u <= count; i += 32u) {
        const __m512i v16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
        _mm512_storeu_si512(dst + static_cast<size_t>(i) * 2u, _mm512_or_si512(v16, _mm512_slli_epi16(v16, 8)));
    }
#endif
#if defined(__AVX2__)
    for (; i + 16u <= count; i += 16u) {
        const __m256i v16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + static_cast<size_t>(i) * 2u),
                            _mm256_or_si256(v16, _mm256_slli_epi16(v16, 8)));
    }
#elif defined(LITEJPEG_HAS_X86_SIMD)
    for (; i + 16u <= count; i += 16u) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(i) * 2u), _mm_unpacklo_epi8(v, v));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(i) * 2u + 16u), _mm_unpackhi_epi8(v, v));
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    for (; i + 16u <= count; i += 16u) {
        const uint8x16_t v = vld1q_u8(src + i);
        const uint8x16x2_t p{{v, v}};
        vst2q_u8(dst + static_cast<size_t>(i) * 2u, p);
    }
#endif
    for (; i < count; ++i) {
        const uint16_t v16 = static_cast<uint16_t>(src[i]) * 257u;
        std::memcpy(dst + static_cast<size_t>(i) * 2u, &v16, 2u);
    }
}

// -----------------------------------------------------------------------------
// 10. 12-bit ISLOW IDCT Row Kernels (Exact Int64 Loeffler -> uint16_t [0..4095])
// -----------------------------------------------------------------------------
inline bool coeffs_ac_all_zero_64(const int16_t* c) noexcept {
#if defined(__AVX512BW__)
    const __m512i z = _mm512_setzero_si512();
    const __m512i v0 = _mm512_loadu_si512(c + 1);
    const __m512i v1 = _mm512_loadu_si512(c + 32);
    return _mm512_cmpneq_epi16_mask(_mm512_or_si512(v0, v1), z) == 0u;
#elif defined(__AVX2__)
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + 1));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + 17));
    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + 33));
    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + 48));
    const __m256i o = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
    return _mm256_testz_si256(o, o) != 0;
#elif defined(LITEJPEG_HAS_X86_SIMD)
    __m128i o = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 1));
    for (int k = 9; k <= 49; k += 8) {
        o = _mm_or_si128(o, _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + k)));
    }
    o = _mm_or_si128(o, _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 56)));
    return _mm_testz_si128(o, o) != 0;
#elif defined(__aarch64__) || defined(_M_ARM64)
    uint16x8_t o = vreinterpretq_u16_s16(vld1q_s16(c + 1));
    for (int k = 9; k <= 49; k += 8) {
        o = vorrq_u16(o, vreinterpretq_u16_s16(vld1q_s16(c + k)));
    }
    o = vorrq_u16(o, vreinterpretq_u16_s16(vld1q_s16(c + 56)));
    return vmaxvq_u16(o) == 0u;
#else
    uint16_t o = 0u;
    for (int k = 1; k < 64; ++k) o |= static_cast<uint16_t>(c[k]);
    return o == 0u;
#endif
}

template <size_t Dct>
LJ_FORCE_INLINE void store_12bit_dc_block(int64_t c0, uint16_t q0, uint16_t* out, size_t stride) noexcept {
    const int64_t raw = (c0 * static_cast<int64_t>(q0) + 4) >> 3;
    const int32_t clamped = static_cast<int32_t>(raw < -2048 ? -2048 : (raw > 2047 ? 2047 : raw));
    const uint16_t v = static_cast<uint16_t>(clamped + 2048);
    if constexpr (Dct == 1u) {
        out[0] = v;
    } else if constexpr (Dct == 2u) {
        out[0] = out[1] = v;
        out[stride] = out[stride + 1] = v;
    } else if constexpr (Dct == 4u) {
        const uint64_t v4 = static_cast<uint64_t>(v) * 0x0001000100010001ULL;
        for (size_t r = 0; r < 4u; ++r) {
            std::memcpy(out + r * stride, &v4, 8u);
        }
    } else {
        for (size_t r = 0; r < 8u; ++r) {
            uint16_t* dst = out + r * stride;
            for (size_t x = 0; x < 8u; ++x) dst[x] = v;
        }
    }
}

#if defined(__AVX512BW__) && defined(__AVX512DQ__)
struct Vec64Avx512 {
    using Vec = __m512i;
    LJ_FORCE_INLINE static Vec splat(int64_t v) noexcept { return _mm512_set1_epi64(v); }
    LJ_FORCE_INLINE static Vec add(Vec a, Vec b) noexcept { return _mm512_add_epi64(a, b); }
    LJ_FORCE_INLINE static Vec sub(Vec a, Vec b) noexcept { return _mm512_sub_epi64(a, b); }
    template <int N>
    LJ_FORCE_INLINE static Vec shl(Vec a) noexcept { return _mm512_slli_epi64(a, N); }
    LJ_FORCE_INLINE static Vec mul_pos(Vec a, int64_t k) noexcept { return _mm512_mullo_epi64(a, splat(k)); }
    LJ_FORCE_INLINE static Vec mul_neg(Vec a, int64_t abs_k) noexcept { return _mm512_mullo_epi64(a, splat(-abs_k)); }
    template <int N>
    LJ_FORCE_INLINE static Vec descale(Vec a) noexcept {
        return _mm512_srai_epi64(_mm512_add_epi64(a, splat(1LL << (N - 1))), N);
    }
};
#endif

#if defined(__AVX2__)
struct Vec64Avx2 {
    using Vec = __m256i;
    LJ_FORCE_INLINE static Vec zero() noexcept { return _mm256_setzero_si256(); }
    LJ_FORCE_INLINE static Vec splat(int64_t v) noexcept { return _mm256_set1_epi64x(v); }
    LJ_FORCE_INLINE static Vec add(Vec a, Vec b) noexcept { return _mm256_add_epi64(a, b); }
    LJ_FORCE_INLINE static Vec sub(Vec a, Vec b) noexcept { return _mm256_sub_epi64(a, b); }
    template <int N>
    LJ_FORCE_INLINE static Vec shl(Vec a) noexcept { return _mm256_slli_epi64(a, N); }
    LJ_FORCE_INLINE static Vec mul_pos(Vec a, int64_t k) noexcept {
        const Vec kv = splat(k);
        const Vec lo = _mm256_mul_epu32(a, kv);
        const Vec hi = _mm256_slli_epi64(_mm256_mul_epu32(_mm256_srli_epi64(a, 32), kv), 32);
        return _mm256_add_epi64(lo, hi);
    }
    LJ_FORCE_INLINE static Vec mul_neg(Vec a, int64_t abs_k) noexcept { return sub(zero(), mul_pos(a, abs_k)); }
    template <int N>
    LJ_FORCE_INLINE static Vec descale(Vec a) noexcept {
        const Vec bias = splat(static_cast<int64_t>((1ULL << 62) + (1ULL << (N - 1))));
        const Vec unbias = splat(1LL << (62 - N));
        return _mm256_sub_epi64(_mm256_srli_epi64(_mm256_add_epi64(a, bias), N), unbias);
    }
};
#endif

#if defined(LITEJPEG_HAS_X86_SIMD)
struct Vec64Sse41 {
    using Vec = __m128i;
    LJ_FORCE_INLINE static Vec zero() noexcept { return _mm_setzero_si128(); }
    LJ_FORCE_INLINE static Vec splat(int64_t v) noexcept { return _mm_set1_epi64x(v); }
    LJ_FORCE_INLINE static Vec add(Vec a, Vec b) noexcept { return _mm_add_epi64(a, b); }
    LJ_FORCE_INLINE static Vec sub(Vec a, Vec b) noexcept { return _mm_sub_epi64(a, b); }
    template <int N>
    LJ_FORCE_INLINE static Vec shl(Vec a) noexcept { return _mm_slli_epi64(a, N); }
    LJ_FORCE_INLINE static Vec mul_pos(Vec a, int64_t k) noexcept {
        const Vec kv = splat(k);
        const Vec lo = _mm_mul_epu32(a, kv);
        const Vec hi = _mm_slli_epi64(_mm_mul_epu32(_mm_srli_epi64(a, 32), kv), 32);
        return _mm_add_epi64(lo, hi);
    }
    LJ_FORCE_INLINE static Vec mul_neg(Vec a, int64_t abs_k) noexcept { return sub(zero(), mul_pos(a, abs_k)); }
    template <int N>
    LJ_FORCE_INLINE static Vec descale(Vec a) noexcept {
        const Vec bias = splat(static_cast<int64_t>((1ULL << 62) + (1ULL << (N - 1))));
        const Vec unbias = splat(1LL << (62 - N));
        return _mm_sub_epi64(_mm_srli_epi64(_mm_add_epi64(a, bias), N), unbias);
    }
};
#elif defined(__aarch64__) || defined(_M_ARM64)
struct Vec64Neon {
    using Vec = int64x2_t;
    LJ_FORCE_INLINE static Vec zero() noexcept { return vdupq_n_s64(0); }
    LJ_FORCE_INLINE static Vec splat(int64_t v) noexcept { return vdupq_n_s64(v); }
    LJ_FORCE_INLINE static Vec add(Vec a, Vec b) noexcept { return vaddq_s64(a, b); }
    LJ_FORCE_INLINE static Vec sub(Vec a, Vec b) noexcept { return vsubq_s64(a, b); }
    template <int N>
    LJ_FORCE_INLINE static Vec shl(Vec a) noexcept { return vshlq_n_s64(a, N); }
    LJ_FORCE_INLINE static Vec mul_pos(Vec a, int64_t k) noexcept {
        const uint32x2_t kv = vdup_n_u32(static_cast<uint32_t>(k));
        const uint64x2_t u = vreinterpretq_u64_s64(a);
        const uint32x2_t u_lo = vmovn_u64(u);
        const uint32x2_t u_hi = vshrn_n_u64(u, 32);
        const uint64x2_t p_lo = vmull_u32(u_lo, kv);
        const uint64x2_t p_hi = vshlq_n_u64(vmull_u32(u_hi, kv), 32);
        return vreinterpretq_s64_u64(vaddq_u64(p_lo, p_hi));
    }
    LJ_FORCE_INLINE static Vec mul_neg(Vec a, int64_t abs_k) noexcept { return vnegq_s64(mul_pos(a, abs_k)); }
    template <int N>
    LJ_FORCE_INLINE static Vec descale(Vec a) noexcept {
        return vshrq_n_s64(vaddq_s64(a, vdupq_n_s64(1LL << (N - 1))), N);
    }
};
#endif

template <typename Ops, int Shift>
LJ_FORCE_INLINE void idct8_1d_vec64(const typename Ops::Vec in[8], typename Ops::Vec out[8]) noexcept {
    using Vec = typename Ops::Vec;
    const Vec z1e = Ops::mul_pos(Ops::add(in[2], in[6]), 4433);
    const Vec tmp2e = Ops::add(z1e, Ops::mul_neg(in[6], 15137));
    const Vec tmp3e = Ops::add(z1e, Ops::mul_pos(in[2], 6270));
    const Vec tmp0e = Ops::template shl<13>(Ops::add(in[0], in[4]));
    const Vec tmp1e = Ops::template shl<13>(Ops::sub(in[0], in[4]));

    const Vec tmp10 = Ops::add(tmp0e, tmp3e);
    const Vec tmp13 = Ops::sub(tmp0e, tmp3e);
    const Vec tmp11 = Ops::add(tmp1e, tmp2e);
    const Vec tmp12 = Ops::sub(tmp1e, tmp2e);

    Vec tmp0 = in[7], tmp1 = in[5], tmp2 = in[3], tmp3 = in[1];
    Vec z1 = Ops::add(tmp0, tmp3);
    Vec z2 = Ops::add(tmp1, tmp2);
    Vec z3 = Ops::add(tmp0, tmp2);
    Vec z4 = Ops::add(tmp1, tmp3);
    const Vec z5 = Ops::mul_pos(Ops::add(z3, z4), 9633);

    tmp0 = Ops::mul_pos(tmp0, 2446);
    tmp1 = Ops::mul_pos(tmp1, 16819);
    tmp2 = Ops::mul_pos(tmp2, 25172);
    tmp3 = Ops::mul_pos(tmp3, 12299);
    z1 = Ops::mul_neg(z1, 7373);
    z2 = Ops::mul_neg(z2, 20995);
    z3 = Ops::add(Ops::mul_neg(z3, 16069), z5);
    z4 = Ops::add(Ops::mul_neg(z4, 3196), z5);

    tmp0 = Ops::add(tmp0, Ops::add(z1, z3));
    tmp1 = Ops::add(tmp1, Ops::add(z2, z4));
    tmp2 = Ops::add(tmp2, Ops::add(z2, z3));
    tmp3 = Ops::add(tmp3, Ops::add(z1, z4));

    out[0] = Ops::template descale<Shift>(Ops::add(tmp10, tmp3));
    out[7] = Ops::template descale<Shift>(Ops::sub(tmp10, tmp3));
    out[1] = Ops::template descale<Shift>(Ops::add(tmp11, tmp2));
    out[6] = Ops::template descale<Shift>(Ops::sub(tmp11, tmp2));
    out[2] = Ops::template descale<Shift>(Ops::add(tmp12, tmp1));
    out[5] = Ops::template descale<Shift>(Ops::sub(tmp12, tmp1));
    out[3] = Ops::template descale<Shift>(Ops::add(tmp13, tmp0));
    out[4] = Ops::template descale<Shift>(Ops::sub(tmp13, tmp0));
}

template <typename Ops, int Shift>
LJ_FORCE_INLINE void idct4_1d_vec64(typename Ops::Vec in0, typename Ops::Vec in1, typename Ops::Vec in2,
                                    typename Ops::Vec in3, typename Ops::Vec in5, typename Ops::Vec in6,
                                    typename Ops::Vec in7, typename Ops::Vec out[4]) noexcept {
    using Vec = typename Ops::Vec;
    const Vec tmp0e = Ops::template shl<14>(in0);
    const Vec tmp2e = Ops::add(Ops::mul_pos(in2, 15137), Ops::mul_neg(in6, 6270));
    const Vec tmp10 = Ops::add(tmp0e, tmp2e);
    const Vec tmp12 = Ops::sub(tmp0e, tmp2e);

    const Vec tmp0 = Ops::add(
        Ops::add(Ops::mul_neg(in7, 1730), Ops::mul_pos(in5, 11893)),
        Ops::add(Ops::mul_neg(in3, 17799), Ops::mul_pos(in1, 8697)));
    const Vec tmp2 = Ops::add(
        Ops::add(Ops::mul_neg(in7, 4176), Ops::mul_neg(in5, 4926)),
        Ops::add(Ops::mul_pos(in3, 7373), Ops::mul_pos(in1, 20995)));

    out[0] = Ops::template descale<Shift>(Ops::add(tmp10, tmp2));
    out[3] = Ops::template descale<Shift>(Ops::sub(tmp10, tmp2));
    out[1] = Ops::template descale<Shift>(Ops::add(tmp12, tmp0));
    out[2] = Ops::template descale<Shift>(Ops::sub(tmp12, tmp0));
}

template <typename Ops, int Shift>
LJ_FORCE_INLINE void idct2_1d_vec64(typename Ops::Vec in0, typename Ops::Vec in1, typename Ops::Vec in3,
                                    typename Ops::Vec in5, typename Ops::Vec in7,
                                    typename Ops::Vec& out0, typename Ops::Vec& out1) noexcept {
    using Vec = typename Ops::Vec;
    const Vec tmp10 = Ops::template shl<15>(in0);
    const Vec tmp0 = Ops::add(
        Ops::add(Ops::mul_neg(in7, 5906), Ops::mul_pos(in5, 6967)),
        Ops::add(Ops::mul_neg(in3, 10426), Ops::mul_pos(in1, 29692)));
    out0 = Ops::template descale<Shift>(Ops::add(tmp10, tmp0));
    out1 = Ops::template descale<Shift>(Ops::sub(tmp10, tmp0));
}

#if defined(__AVX2__)
LJ_FORCE_INLINE void transpose_4x4_i64_avx2(__m256i& r0, __m256i& r1, __m256i& r2, __m256i& r3) noexcept {
    const __m256i t0 = _mm256_unpacklo_epi64(r0, r1);
    const __m256i t1 = _mm256_unpackhi_epi64(r0, r1);
    const __m256i t2 = _mm256_unpacklo_epi64(r2, r3);
    const __m256i t3 = _mm256_unpackhi_epi64(r2, r3);
    r0 = _mm256_permute2x128_si256(t0, t2, 0x20);
    r1 = _mm256_permute2x128_si256(t1, t3, 0x20);
    r2 = _mm256_permute2x128_si256(t0, t2, 0x31);
    r3 = _mm256_permute2x128_si256(t1, t3, 0x31);
}

LJ_FORCE_INLINE void load_dequant_4cols_avx2(const int16_t* c, const uint16_t* q, __m256i& out) noexcept {
    const __m128i cv = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c));
    const __m128i qv = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q));
    out = _mm256_mul_epi32(_mm256_cvtepi16_epi64(cv), _mm256_cvtepu16_epi64(qv));
}
#endif

#if defined(LITEJPEG_HAS_X86_SIMD) && !defined(__AVX2__)
LJ_FORCE_INLINE void transpose_2x2_i64_sse(__m128i& r0, __m128i& r1) noexcept {
    const __m128i t0 = _mm_unpacklo_epi64(r0, r1);
    const __m128i t1 = _mm_unpackhi_epi64(r0, r1);
    r0 = t0;
    r1 = t1;
}

LJ_FORCE_INLINE void load_dequant_2cols_sse(const int16_t* c, const uint16_t* q, __m128i& out) noexcept {
    const int32_t c0 = c[0], c1 = c[1];
    const int32_t q0 = q[0], q1 = q[1];
    out = _mm_mul_epi32(_mm_set_epi64x(c1, c0), _mm_set_epi64x(q1, q0));
}
#elif defined(__aarch64__) || defined(_M_ARM64)
LJ_FORCE_INLINE int64x2_t load_dequant_2cols_neon(const int16_t* c, const uint16_t* q) noexcept {
    const int32x2_t cv{static_cast<int32_t>(c[0]), static_cast<int32_t>(c[1])};
    const int32x2_t qv{static_cast<int32_t>(q[0]), static_cast<int32_t>(q[1])};
    return vmull_s32(cv, qv);
}

LJ_FORCE_INLINE void transpose_2x2_i64_neon(int64x2_t& r0, int64x2_t& r1) noexcept {
    const int64x2_t t0 = vtrn1q_s64(r0, r1);
    const int64x2_t t1 = vtrn2q_s64(r0, r1);
    r0 = t0;
    r1 = t1;
}
#endif

#if defined(__AVX2__)
LJ_FORCE_INLINE __m256i clamp12_i64_avx2(__m256i x) noexcept {
    const __m256i vmin = _mm256_set1_epi64x(-2048);
    const __m256i vmax = _mm256_set1_epi64x(2047);
    const __m256i lo_m = _mm256_cmpgt_epi64(vmin, x);
    const __m256i hi_m = _mm256_cmpgt_epi64(x, vmax);
    x = _mm256_blendv_epi8(x, vmin, lo_m);
    x = _mm256_blendv_epi8(x, vmax, hi_m);
    return _mm256_add_epi64(x, _mm256_set1_epi64x(2048));
}
#endif

#if defined(LITEJPEG_HAS_X86_SIMD) && !defined(__AVX2__)
LJ_FORCE_INLINE __m128i clamp12_pair_i64_sse41(__m128i x0, __m128i x1) noexcept {
    const __m128i lo32 = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(x0), _mm_castsi128_ps(x1), 0x88));
    const __m128i hi32 = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(x0), _mm_castsi128_ps(x1), 0xDD));
    const __m128i fits = _mm_cmpeq_epi32(hi32, _mm_srai_epi32(lo32, 31));
    const __m128i vmin = _mm_set1_epi32(-2048);
    const __m128i vmax = _mm_set1_epi32(2047);
    const __m128i neg  = _mm_srai_epi32(hi32, 31);
    const __m128i sat  = _mm_blendv_epi8(vmax, vmin, neg);
    const __m128i cl32 = _mm_max_epi32(_mm_min_epi32(lo32, vmax), vmin);
    return _mm_add_epi32(_mm_blendv_epi8(sat, cl32, fits), _mm_set1_epi32(2048));
}
#endif

inline void idct_8x8_u12_block_simd(const int16_t* c, const uint16_t* q,
                                    uint16_t* out, size_t stride) noexcept {
    if (coeffs_ac_all_zero_64(c)) {
        store_12bit_dc_block<8u>(c[0], q[0], out, stride);
        return;
    }
#if defined(__AVX512BW__) && defined(__AVX512DQ__)
    __m512i in[8];
    for (int r = 0; r < 8; ++r) {
        const __m512i c64 = _mm512_cvtepi16_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + r * 8)));
        const __m512i q64 = _mm512_cvtepu16_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + r * 8)));
        in[r] = _mm512_mullo_epi64(c64, q64);
    }
    __m512i ws[8];
    idct8_1d_vec64<Vec64Avx512, 11>(in, ws);

    auto transpose_8x8_512 = [](__m512i v[8]) noexcept {
        const __m512i a0 = _mm512_unpacklo_epi64(v[0], v[1]), a1 = _mm512_unpackhi_epi64(v[0], v[1]);
        const __m512i a2 = _mm512_unpacklo_epi64(v[2], v[3]), a3 = _mm512_unpackhi_epi64(v[2], v[3]);
        const __m512i a4 = _mm512_unpacklo_epi64(v[4], v[5]), a5 = _mm512_unpackhi_epi64(v[4], v[5]);
        const __m512i a6 = _mm512_unpacklo_epi64(v[6], v[7]), a7 = _mm512_unpackhi_epi64(v[6], v[7]);
        const __m512i b0 = _mm512_shuffle_i64x2(a0, a2, 0x44), b2 = _mm512_shuffle_i64x2(a0, a2, 0xEE);
        const __m512i b1 = _mm512_shuffle_i64x2(a1, a3, 0x44), b3 = _mm512_shuffle_i64x2(a1, a3, 0xEE);
        const __m512i b4 = _mm512_shuffle_i64x2(a4, a6, 0x44), b6 = _mm512_shuffle_i64x2(a4, a6, 0xEE);
        const __m512i b5 = _mm512_shuffle_i64x2(a5, a7, 0x44), b7 = _mm512_shuffle_i64x2(a5, a7, 0xEE);
        v[0] = _mm512_shuffle_i64x2(b0, b4, 0x88); v[2] = _mm512_shuffle_i64x2(b0, b4, 0xDD);
        v[1] = _mm512_shuffle_i64x2(b1, b5, 0x88); v[3] = _mm512_shuffle_i64x2(b1, b5, 0xDD);
        v[4] = _mm512_shuffle_i64x2(b2, b6, 0x88); v[6] = _mm512_shuffle_i64x2(b2, b6, 0xDD);
        v[5] = _mm512_shuffle_i64x2(b3, b7, 0x88); v[7] = _mm512_shuffle_i64x2(b3, b7, 0xDD);
    };
    transpose_8x8_512(ws);

    __m512i fin[8];
    idct8_1d_vec64<Vec64Avx512, 18>(ws, fin);
    transpose_8x8_512(fin);

    const __m512i vmin = _mm512_set1_epi64(-2048);
    const __m512i vmax = _mm512_set1_epi64(2047);
    const __m512i vbias = _mm512_set1_epi64(2048);
    for (int r = 0; r < 8; ++r) {
        const __m512i s = _mm512_add_epi64(_mm512_max_epi64(_mm512_min_epi64(fin[r], vmax), vmin), vbias);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + static_cast<size_t>(r) * stride), _mm512_cvtepi64_epi16(s));
    }
#elif defined(__AVX2__)
    __m256i ws_l[8], ws_r[8];
    {
        __m256i in_l[8], in_r[8];
        for (int r = 0; r < 8; ++r) {
            load_dequant_4cols_avx2(c + r * 8 + 0, q + r * 8 + 0, in_l[r]);
            load_dequant_4cols_avx2(c + r * 8 + 4, q + r * 8 + 4, in_r[r]);
        }
        idct8_1d_vec64<Vec64Avx2, 11>(in_l, ws_l);
        idct8_1d_vec64<Vec64Avx2, 11>(in_r, ws_r);
    }
    transpose_4x4_i64_avx2(ws_l[0], ws_l[1], ws_l[2], ws_l[3]);
    transpose_4x4_i64_avx2(ws_l[4], ws_l[5], ws_l[6], ws_l[7]);
    transpose_4x4_i64_avx2(ws_r[0], ws_r[1], ws_r[2], ws_r[3]);
    transpose_4x4_i64_avx2(ws_r[4], ws_r[5], ws_r[6], ws_r[7]);

    auto finish_4rows = [&](const __m256i lo4[4], const __m256i hi4[4], uint16_t* dst) noexcept {
        const __m256i w[8]{lo4[0], lo4[1], lo4[2], lo4[3], hi4[0], hi4[1], hi4[2], hi4[3]};
        __m256i f[8];
        idct8_1d_vec64<Vec64Avx2, 18>(w, f);
        transpose_4x4_i64_avx2(f[0], f[1], f[2], f[3]);
        transpose_4x4_i64_avx2(f[4], f[5], f[6], f[7]);
        for (int r = 0; r < 4; ++r) {
            const __m256i c_lo = clamp12_i64_avx2(f[r]);
            const __m256i c_hi = clamp12_i64_avx2(f[4 + r]);
            const __m256i p32 = _mm256_permute4x64_epi64(_mm256_castps_si256(
                _mm256_shuffle_ps(_mm256_castsi256_ps(c_lo), _mm256_castsi256_ps(c_hi), 0x88)), 0xD8);
            const __m128i lo16 = _mm256_castsi256_si128(p32);
            const __m128i hi16 = _mm256_extracti128_si256(p32, 1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(r) * stride),
                             _mm_packus_epi32(lo16, hi16));
        }
    };
    finish_4rows(&ws_l[0], &ws_r[0], out);
    finish_4rows(&ws_l[4], &ws_r[4], out + 4u * stride);
#elif defined(LITEJPEG_HAS_X86_SIMD)
    int64_t ws[8][8];
    for (int col = 0; col < 8; col += 2) {
        __m128i in[8], cw[8];
        for (int r = 0; r < 8; ++r) load_dequant_2cols_sse(c + r * 8 + col, q + r * 8 + col, in[r]);
        idct8_1d_vec64<Vec64Sse41, 11>(in, cw);
        for (int r = 0; r < 8; ++r) _mm_storeu_si128(reinterpret_cast<__m128i*>(&ws[r][col]), cw[r]);
    }
    for (int row = 0; row < 8; row += 2) {
        __m128i w[8], fin[8];
        for (int k = 0; k < 8; ++k) {
            w[k] = _mm_set_epi64x(ws[row + 1][k], ws[row][k]);
        }
        idct8_1d_vec64<Vec64Sse41, 18>(w, fin);
        for (int g = 0; g < 2; ++g) {
            transpose_2x2_i64_sse(fin[0 + g * 4], fin[1 + g * 4]);
            transpose_2x2_i64_sse(fin[2 + g * 4], fin[3 + g * 4]);
        }
        for (int r = 0; r < 2; ++r) {
            const __m128i ca = clamp12_pair_i64_sse41(fin[r], fin[2 + r]);
            const __m128i cb = clamp12_pair_i64_sse41(fin[4 + r], fin[6 + r]);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + static_cast<size_t>(row + r) * stride),
                             _mm_packus_epi32(ca, cb));
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    int64_t ws[8][8];
    for (int col = 0; col < 8; col += 2) {
        int64x2_t in[8], cw[8];
        for (int r = 0; r < 8; ++r) in[r] = load_dequant_2cols_neon(c + r * 8 + col, q + r * 8 + col);
        idct8_1d_vec64<Vec64Neon, 11>(in, cw);
        for (int r = 0; r < 8; ++r) vst1q_s64(&ws[r][col], cw[r]);
    }
    const int32x4_t vmin = vdupq_n_s32(-2048);
    const int32x4_t vmax = vdupq_n_s32(2047);
    const int32x4_t vbias = vdupq_n_s32(2048);
    for (int row = 0; row < 8; row += 2) {
        int64x2_t w[8], fin[8];
        for (int k = 0; k < 8; ++k) {
            w[k] = vcombine_s64(vdup_n_s64(ws[row][k]), vdup_n_s64(ws[row + 1][k]));
        }
        idct8_1d_vec64<Vec64Neon, 18>(w, fin);
        transpose_2x2_i64_neon(fin[0], fin[1]);
        transpose_2x2_i64_neon(fin[2], fin[3]);
        transpose_2x2_i64_neon(fin[4], fin[5]);
        transpose_2x2_i64_neon(fin[6], fin[7]);
        for (int r = 0; r < 2; ++r) {
            const int32x4_t a = vcombine_s32(vqmovn_s64(fin[r]), vqmovn_s64(fin[2 + r]));
            const int32x4_t b = vcombine_s32(vqmovn_s64(fin[4 + r]), vqmovn_s64(fin[6 + r]));
            const uint16x4_t u0 = vmovn_u32(vreinterpretq_u32_s32(vaddq_s32(vmaxq_s32(vminq_s32(a, vmax), vmin), vbias)));
            const uint16x4_t u1 = vmovn_u32(vreinterpretq_u32_s32(vaddq_s32(vmaxq_s32(vminq_s32(b, vmax), vmin), vbias)));
            vst1q_u16(out + static_cast<size_t>(row + r) * stride, vcombine_u16(u0, u1));
        }
    }
#else
    scalar::idct_block_islow_12bit_u16(c, q, out, stride, 8u);
#endif
}

inline void idct_4x4_u12_block_simd(const int16_t* c, const uint16_t* q,
                                    uint16_t* out, size_t stride) noexcept {
    if (coeffs_ac_all_zero_64(c)) {
        store_12bit_dc_block<4u>(c[0], q[0], out, stride);
        return;
    }
#if defined(__AVX512BW__) && defined(__AVX512DQ__)
    auto ld = [&](int r) noexcept {
        return _mm512_mullo_epi64(
            _mm512_cvtepi16_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + r * 8))),
            _mm512_cvtepu16_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + r * 8))));
    };
    __m512i ws512[4];
    idct4_1d_vec64<Vec64Avx512, 12>(ld(0), ld(1), ld(2), ld(3), ld(5), ld(6), ld(7), ws512);
    __m256i w[8];
    {
        __m256i lo[4]{_mm512_castsi512_si256(ws512[0]), _mm512_castsi512_si256(ws512[1]),
                      _mm512_castsi512_si256(ws512[2]), _mm512_castsi512_si256(ws512[3])};
        __m256i hi[4]{_mm512_extracti64x4_epi64(ws512[0], 1), _mm512_extracti64x4_epi64(ws512[1], 1),
                      _mm512_extracti64x4_epi64(ws512[2], 1), _mm512_extracti64x4_epi64(ws512[3], 1)};
        transpose_4x4_i64_avx2(lo[0], lo[1], lo[2], lo[3]);
        transpose_4x4_i64_avx2(hi[0], hi[1], hi[2], hi[3]);
        for (int k = 0; k < 4; ++k) { w[k] = lo[k]; w[4 + k] = hi[k]; }
    }
    __m256i fin[4];
    idct4_1d_vec64<Vec64Avx2, 19>(w[0], w[1], w[2], w[3], w[5], w[6], w[7], fin);
    transpose_4x4_i64_avx2(fin[0], fin[1], fin[2], fin[3]);
    for (int r = 0; r < 4; ++r) {
        const __m256i cl = clamp12_i64_avx2(fin[r]);
        const __m128i lo = _mm256_castsi256_si128(cl);
        const __m128i hi = _mm256_extracti128_si256(cl, 1);
        const __m128i u32 = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(lo), _mm_castsi128_ps(hi), 0x88));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out + static_cast<size_t>(r) * stride), _mm_packus_epi32(u32, u32));
    }
#elif defined(__AVX2__)
    auto ld = [&](int r, int col) noexcept {
        __m256i outv;
        load_dequant_4cols_avx2(c + r * 8 + col, q + r * 8 + col, outv);
        return outv;
    };
    __m256i lo[4], hi[4];
    idct4_1d_vec64<Vec64Avx2, 12>(ld(0, 0), ld(1, 0), ld(2, 0), ld(3, 0), ld(5, 0), ld(6, 0), ld(7, 0), lo);
    idct4_1d_vec64<Vec64Avx2, 12>(ld(0, 4), ld(1, 4), ld(2, 4), ld(3, 4), ld(5, 4), ld(6, 4), ld(7, 4), hi);
    transpose_4x4_i64_avx2(lo[0], lo[1], lo[2], lo[3]);
    transpose_4x4_i64_avx2(hi[0], hi[1], hi[2], hi[3]);
    __m256i fin[4];
    idct4_1d_vec64<Vec64Avx2, 19>(lo[0], lo[1], lo[2], lo[3], hi[1], hi[2], hi[3], fin);
    transpose_4x4_i64_avx2(fin[0], fin[1], fin[2], fin[3]);
    for (int r = 0; r < 4; ++r) {
        const __m256i cl = clamp12_i64_avx2(fin[r]);
        const __m128i lo1 = _mm256_castsi256_si128(cl);
        const __m128i hi1 = _mm256_extracti128_si256(cl, 1);
        const __m128i u32 = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(lo1), _mm_castsi128_ps(hi1), 0x88));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out + static_cast<size_t>(r) * stride), _mm_packus_epi32(u32, u32));
    }
#else
    scalar::idct_block_islow_12bit_u16(c, q, out, stride, 4u);
#endif
}

inline void idct_2x2_u12_block_simd(const int16_t* c, const uint16_t* q,
                                    uint16_t* out, size_t stride) noexcept {
    if (coeffs_ac_all_zero_64(c)) {
        store_12bit_dc_block<2u>(c[0], q[0], out, stride);
        return;
    }
#if defined(__AVX512BW__) && defined(__AVX512DQ__)
    auto ld = [&](int r) noexcept {
        return _mm512_mullo_epi64(
            _mm512_cvtepi16_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + r * 8))),
            _mm512_cvtepu16_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + r * 8))));
    };
    __m512i r0, r1;
    idct2_1d_vec64<Vec64Avx512, 13>(ld(0), ld(1), ld(3), ld(5), ld(7), r0, r1);
    alignas(64) int64_t ws[2][8];
    _mm512_storeu_si512(ws[0], r0);
    _mm512_storeu_si512(ws[1], r1);
    __m128i out0, out1;
    auto col2 = [&](int k) noexcept { return _mm_set_epi64x(ws[1][k], ws[0][k]); };
    idct2_1d_vec64<Vec64Sse41, 20>(col2(0), col2(1), col2(3), col2(5), col2(7), out0, out1);
    const int64_t s00 = _mm_cvtsi128_si64(out0);
    const int64_t s10 = _mm_extract_epi64(out0, 1);
    const int64_t s01 = _mm_cvtsi128_si64(out1);
    const int64_t s11 = _mm_extract_epi64(out1, 1);
    auto pack12 = [](int64_t s) noexcept -> uint16_t {
        return static_cast<uint16_t>(std::clamp<int64_t>(s, -2048, 2047) + 2048);
    };
    out[0] = pack12(s00); out[1] = pack12(s01);
    out[stride] = pack12(s10); out[stride + 1] = pack12(s11);
#elif defined(__AVX2__)
    auto ld = [&](int r, int col) noexcept {
        __m256i outv;
        load_dequant_4cols_avx2(c + r * 8 + col, q + r * 8 + col, outv);
        return outv;
    };
    __m256i r0l, r1l, r0h, r1h;
    idct2_1d_vec64<Vec64Avx2, 13>(ld(0, 0), ld(1, 0), ld(3, 0), ld(5, 0), ld(7, 0), r0l, r1l);
    idct2_1d_vec64<Vec64Avx2, 13>(ld(0, 4), ld(1, 4), ld(3, 4), ld(5, 4), ld(7, 4), r0h, r1h);
    alignas(32) int64_t ws[2][8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(&ws[0][0]), r0l);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(&ws[0][4]), r0h);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(&ws[1][0]), r1l);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(&ws[1][4]), r1h);
    __m128i out0, out1;
    auto col2 = [&](int k) noexcept { return _mm_set_epi64x(ws[1][k], ws[0][k]); };
    idct2_1d_vec64<Vec64Sse41, 20>(col2(0), col2(1), col2(3), col2(5), col2(7), out0, out1);
    const int64_t s00 = _mm_cvtsi128_si64(out0);
    const int64_t s10 = _mm_extract_epi64(out0, 1);
    const int64_t s01 = _mm_cvtsi128_si64(out1);
    const int64_t s11 = _mm_extract_epi64(out1, 1);
    auto pack12 = [](int64_t s) noexcept -> uint16_t {
        return static_cast<uint16_t>(std::clamp<int64_t>(s, -2048, 2047) + 2048);
    };
    out[0] = pack12(s00); out[1] = pack12(s01);
    out[stride] = pack12(s10); out[stride + 1] = pack12(s11);
#else
    scalar::idct_block_islow_12bit_u16(c, q, out, stride, 2u);
#endif
}

template <size_t Dct>
inline void idct_u12_row_simd(const int16_t* blocks, uint32_t count, const QuantTableData& quant,
                              uint16_t* out, size_t stride) noexcept {
    for (uint32_t i = 0; i < count; ++i) {
        const int16_t* c = blocks + static_cast<size_t>(i) * 64u;
        uint16_t* dst = out + static_cast<size_t>(i) * Dct;
        if constexpr (Dct == 8u) {
            idct_8x8_u12_block_simd(c, quant.values, dst, stride);
        } else if constexpr (Dct == 4u) {
            idct_4x4_u12_block_simd(c, quant.values, dst, stride);
        } else if constexpr (Dct == 2u) {
            idct_2x2_u12_block_simd(c, quant.values, dst, stride);
        } else {
            store_12bit_dc_block<1u>(c[0], quant.values[0], dst, stride);
        }
    }
}

// -----------------------------------------------------------------------------
// 11. 12-bit (uint16_t) Upsample & Color/Pack SIMD Kernels
// -----------------------------------------------------------------------------
inline void upsample_h1v2_fancy_row_u16_simd(const uint16_t* LJ_RESTRICT cur, const uint16_t* LJ_RESTRICT nbr,
                                             uint16_t* LJ_RESTRICT out, uint32_t w, bool lower_phase) noexcept {
    uint32_t x = 0u;
    const uint16_t bias = lower_phase ? 2u : 1u;
#if defined(__AVX512BW__)
    const __m512i vb512 = _mm512_set1_epi16(static_cast<int16_t>(bias));
    for (; x + 32u <= w; x += 32u) {
        const __m512i c = _mm512_loadu_si512(cur + x);
        const __m512i n = _mm512_loadu_si512(nbr + x);
        const __m512i c3 = _mm512_add_epi16(c, _mm512_slli_epi16(c, 1));
        _mm512_storeu_si512(out + x, _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(c3, n), vb512), 2));
    }
#endif
#if defined(__AVX2__)
    const __m256i vb256 = _mm256_set1_epi16(static_cast<int16_t>(bias));
    for (; x + 16u <= w; x += 16u) {
        const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur + x));
        const __m256i n = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(nbr + x));
        const __m256i c3 = _mm256_add_epi16(c, _mm256_slli_epi16(c, 1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + x),
                            _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(c3, n), vb256), 2));
    }
#elif defined(LITEJPEG_HAS_X86_SIMD)
    const __m128i vb128 = _mm_set1_epi16(static_cast<int16_t>(bias));
    for (; x + 8u <= w; x += 8u) {
        const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur + x));
        const __m128i n = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nbr + x));
        const __m128i c3 = _mm_add_epi16(c, _mm_slli_epi16(c, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + x),
                         _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(c3, n), vb128), 2));
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    const uint16x8_t vbias = vdupq_n_u16(bias);
    for (; x + 8u <= w; x += 8u) {
        const uint16x8_t c = vld1q_u16(cur + x);
        const uint16x8_t n = vld1q_u16(nbr + x);
        const uint16x8_t c3 = vaddq_u16(c, vshlq_n_u16(c, 1));
        vst1q_u16(out + x, vshrq_n_u16(vaddq_u16(vaddq_u16(c3, n), vbias), 2));
    }
#endif
    for (; x < w; ++x) {
        out[x] = static_cast<uint16_t>((3u * cur[x] + nbr[x] + bias) >> 2);
    }
}

inline void upsample_h2v1_fancy_row_u16_simd(const uint16_t* LJ_RESTRICT cur, uint16_t* LJ_RESTRICT out,
                                             uint32_t in_w, uint32_t out_w) noexcept {
    if (in_w <= 2u || out_w < 4u) {
        if (in_w == 0u || out_w == 0u) return;
        if (in_w == 1u) {
            out[0] = cur[0];
            if (out_w > 1u) out[1] = cur[0];
            return;
        }
        out[0] = cur[0];
        if (out_w > 1u) out[1] = static_cast<uint16_t>((3u * cur[0] + cur[1] + 2u) >> 2);
        for (uint32_t x = 1u; x + 1u < in_w; ++x) {
            const uint32_t c = cur[x];
            const uint32_t ox = x * 2u;
            if (ox < out_w) out[ox] = static_cast<uint16_t>((3u * c + cur[x - 1u] + 1u) >> 2);
            if (ox + 1u < out_w) out[ox + 1u] = static_cast<uint16_t>((3u * c + cur[x + 1u] + 2u) >> 2);
        }
        const uint32_t lx = in_w - 1u;
        const uint32_t lox = lx * 2u;
        if (lox < out_w) out[lox] = static_cast<uint16_t>((3u * cur[lx] + cur[lx - 1u] + 1u) >> 2);
        if (lox + 1u < out_w) out[lox + 1u] = cur[lx];
        return;
    }
    out[0] = cur[0];
    out[1] = static_cast<uint16_t>((3u * cur[0] + cur[1] + 2u) >> 2);
    uint32_t x = 1u;
    const uint32_t lim = (std::min)(in_w - 1u, out_w / 2u);
#if defined(__AVX512BW__)
    const __m512i c1_512 = _mm512_set1_epi16(1);
    const __m512i c2_512 = _mm512_set1_epi16(2);
    alignas(64) static constexpr uint16_t kUnpackLo16[32]{
        0,32,1,33,2,34,3,35,4,36,5,37,6,38,7,39,8,40,9,41,10,42,11,43,12,44,13,45,14,46,15,47
    };
    alignas(64) static constexpr uint16_t kUnpackHi16[32]{
        16,48,17,49,18,50,19,51,20,52,21,53,22,54,23,55,24,56,25,57,26,58,27,59,28,60,29,61,30,62,31,63
    };
    const __m512i ulo512 = _mm512_load_si512(kUnpackLo16);
    const __m512i uhi512 = _mm512_load_si512(kUnpackHi16);
    for (; x + 32u <= lim; x += 32u) {
        const __m512i m1 = _mm512_loadu_si512(cur + x - 1u);
        const __m512i c0 = _mm512_loadu_si512(cur + x);
        const __m512i p1 = _mm512_loadu_si512(cur + x + 1u);
        const __m512i c3 = _mm512_add_epi16(c0, _mm512_slli_epi16(c0, 1));
        const __m512i ev = _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(c3, m1), c1_512), 2);
        const __m512i od = _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(c3, p1), c2_512), 2);
        _mm512_storeu_si512(out + 2u * x,       _mm512_permutex2var_epi16(ev, ulo512, od));
        _mm512_storeu_si512(out + 2u * x + 32u, _mm512_permutex2var_epi16(ev, uhi512, od));
    }
#endif
#if defined(__AVX2__)
    const __m256i c1_256 = _mm256_set1_epi16(1);
    const __m256i c2_256 = _mm256_set1_epi16(2);
    for (; x + 16u <= lim; x += 16u) {
        const __m256i m1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur + x - 1u));
        const __m256i c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur + x));
        const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur + x + 1u));
        const __m256i c3 = _mm256_add_epi16(c0, _mm256_slli_epi16(c0, 1));
        const __m256i ev = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(c3, m1), c1_256), 2);
        const __m256i od = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(c3, p1), c2_256), 2);
        const __m256i u0 = _mm256_unpacklo_epi16(ev, od);
        const __m256i u1 = _mm256_unpackhi_epi16(ev, od);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 2u * x),       _mm256_permute2x128_si256(u0, u1, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 2u * x + 16u), _mm256_permute2x128_si256(u0, u1, 0x31));
    }
#elif defined(LITEJPEG_HAS_X86_SIMD)
    const __m128i c1_128 = _mm_set1_epi16(1);
    const __m128i c2_128 = _mm_set1_epi16(2);
    for (; x + 8u <= lim; x += 8u) {
        const __m128i m1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur + x - 1u));
        const __m128i c0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur + x));
        const __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur + x + 1u));
        const __m128i c3 = _mm_add_epi16(c0, _mm_slli_epi16(c0, 1));
        const __m128i ev = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(c3, m1), c1_128), 2);
        const __m128i od = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(c3, p1), c2_128), 2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2u * x),      _mm_unpacklo_epi16(ev, od));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2u * x + 8u), _mm_unpackhi_epi16(ev, od));
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    const uint16x8_t v1 = vdupq_n_u16(1u);
    const uint16x8_t v2 = vdupq_n_u16(2u);
    for (; x + 8u <= lim; x += 8u) {
        const uint16x8_t m1 = vld1q_u16(cur + x - 1u);
        const uint16x8_t c0 = vld1q_u16(cur + x);
        const uint16x8_t p1 = vld1q_u16(cur + x + 1u);
        const uint16x8_t c3 = vaddq_u16(c0, vshlq_n_u16(c0, 1));
        const uint16x8_t ev = vshrq_n_u16(vaddq_u16(vaddq_u16(c3, m1), v1), 2);
        const uint16x8_t od = vshrq_n_u16(vaddq_u16(vaddq_u16(c3, p1), v2), 2);
        const uint16x8x2_t p{{ev, od}};
        vst2q_u16(out + 2u * x, p);
    }
#endif
    for (; x + 1u < in_w; ++x) {
        const uint32_t c = cur[x];
        const uint32_t ox = x * 2u;
        if (ox < out_w) out[ox] = static_cast<uint16_t>((3u * c + cur[x - 1u] + 1u) >> 2);
        if (ox + 1u < out_w) out[ox + 1u] = static_cast<uint16_t>((3u * c + cur[x + 1u] + 2u) >> 2);
    }
    const uint32_t last = in_w - 1u;
    const uint32_t ox = last * 2u;
    if (ox < out_w) out[ox] = static_cast<uint16_t>((3u * cur[last] + cur[last - 1u] + 1u) >> 2);
    if (ox + 1u < out_w) out[ox + 1u] = cur[last];
}

inline void upsample_h2v2_fancy_row_u16_simd(const uint16_t* LJ_RESTRICT cur, const uint16_t* LJ_RESTRICT nbr,
                                             uint16_t* LJ_RESTRICT out, uint32_t in_w, uint32_t out_w) noexcept {
    if (in_w <= 2u || out_w < 4u) {
        if (in_w == 0u || out_w == 0u) return;
        if (in_w == 1u) {
            const uint32_t s = 3u * cur[0] + nbr[0];
            out[0] = static_cast<uint16_t>((4u * s + 8u) >> 4);
            if (out_w > 1u) out[1] = static_cast<uint16_t>((4u * s + 7u) >> 4);
            return;
        }
        uint32_t s_prev = 3u * cur[0] + nbr[0], s_cur = s_prev, s_next = 3u * cur[1] + nbr[1];
        out[0] = static_cast<uint16_t>((4u * s_cur + 8u) >> 4);
        if (out_w > 1u) out[1] = static_cast<uint16_t>((3u * s_cur + s_next + 7u) >> 4);
        if (out_w > 2u) out[2] = static_cast<uint16_t>((3u * s_next + s_cur + 8u) >> 4);
        if (out_w > 3u) out[3] = static_cast<uint16_t>((4u * s_next + 7u) >> 4);
        return;
    }
    const uint32_t s0_edge = 3u * cur[0] + nbr[0];
    const uint32_t s1_edge = 3u * cur[1] + nbr[1];
    out[0] = static_cast<uint16_t>((4u * s0_edge + 8u) >> 4);
    out[1] = static_cast<uint16_t>((3u * s0_edge + s1_edge + 7u) >> 4);

    uint32_t x = 1u;
    const uint32_t lim = (std::min)(in_w - 1u, out_w / 2u);
#if defined(__AVX512BW__)
    if (x + 32u <= lim) {
        const __m512i c8_512 = _mm512_set1_epi16(8);
        const __m512i c7_512 = _mm512_set1_epi16(7);
        alignas(64) static constexpr uint16_t kShL1[32]{
            31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62
        };
        alignas(64) static constexpr uint16_t kShR1[32]{
            1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32
        };
        alignas(64) static constexpr uint16_t kUlo[32]{
            0,32,1,33,2,34,3,35,4,36,5,37,6,38,7,39,8,40,9,41,10,42,11,43,12,44,13,45,14,46,15,47
        };
        alignas(64) static constexpr uint16_t kUhi[32]{
            16,48,17,49,18,50,19,51,20,52,21,53,22,54,23,55,24,56,25,57,26,58,27,59,28,60,29,61,30,62,31,63
        };
        const __m512i shl1 = _mm512_load_si512(kShL1), shr1 = _mm512_load_si512(kShR1);
        const __m512i ulo = _mm512_load_si512(kUlo), uhi = _mm512_load_si512(kUhi);
        auto vsum32 = [&](uint32_t pos) noexcept {
            const __m512i c = _mm512_loadu_si512(cur + pos);
            const __m512i n = _mm512_loadu_si512(nbr + pos);
            return _mm512_add_epi16(_mm512_add_epi16(c, _mm512_slli_epi16(c, 1)), n);
        };
        __m512i s_prev = _mm512_set1_epi16(static_cast<int16_t>(s0_edge));
        __m512i s_cur = vsum32(x);
        for (; x + 32u <= lim; x += 32u) {
            const __m512i s_next = (x + 64u <= lim)
                ? vsum32(x + 32u)
                : _mm512_set1_epi16(static_cast<int16_t>(3u * cur[x + 32u] + nbr[x + 32u]));
            const __m512i sm1 = _mm512_permutex2var_epi16(s_prev, shl1, s_cur);
            const __m512i sp1 = _mm512_permutex2var_epi16(s_cur, shr1, s_next);
            const __m512i s3  = _mm512_add_epi16(s_cur, _mm512_slli_epi16(s_cur, 1));
            const __m512i ev  = _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(s3, sm1), c8_512), 4);
            const __m512i od  = _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(s3, sp1), c7_512), 4);
            _mm512_storeu_si512(out + 2u * x,       _mm512_permutex2var_epi16(ev, ulo, od));
            _mm512_storeu_si512(out + 2u * x + 32u, _mm512_permutex2var_epi16(ev, uhi, od));
            s_prev = s_cur;
            s_cur = s_next;
        }
    }
#endif
#if defined(__AVX2__)
    if (x + 16u <= lim) {
        const __m256i c8_256 = _mm256_set1_epi16(8);
        const __m256i c7_256 = _mm256_set1_epi16(7);
        auto vsum16 = [&](uint32_t pos) noexcept {
            const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur + pos));
            const __m256i n = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(nbr + pos));
            return _mm256_add_epi16(_mm256_add_epi16(c, _mm256_slli_epi16(c, 1)), n);
        };
        __m256i s_prev = _mm256_set1_epi16(static_cast<int16_t>(3u * cur[x - 1u] + nbr[x - 1u]));
        __m256i s_cur = vsum16(x);
        for (; x + 16u <= lim; x += 16u) {
            const __m256i s_next = (x + 32u <= lim)
                ? vsum16(x + 16u)
                : _mm256_set1_epi16(static_cast<int16_t>(3u * cur[x + 16u] + nbr[x + 16u]));
            const __m256i sm1 = _mm256_alignr_epi8(s_cur, _mm256_permute2x128_si256(s_prev, s_cur, 0x21), 14);
            const __m256i sp1 = _mm256_alignr_epi8(_mm256_permute2x128_si256(s_cur, s_next, 0x21), s_cur, 2);
            const __m256i s3  = _mm256_add_epi16(s_cur, _mm256_slli_epi16(s_cur, 1));
            const __m256i ev  = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(s3, sm1), c8_256), 4);
            const __m256i od  = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(s3, sp1), c7_256), 4);
            const __m256i u0  = _mm256_unpacklo_epi16(ev, od);
            const __m256i u1  = _mm256_unpackhi_epi16(ev, od);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 2u * x),       _mm256_permute2x128_si256(u0, u1, 0x20));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 2u * x + 16u), _mm256_permute2x128_si256(u0, u1, 0x31));
            s_prev = s_cur;
            s_cur = s_next;
        }
    }
#elif defined(LITEJPEG_HAS_X86_SIMD)
    if (x + 8u <= lim) {
        const __m128i c8_128 = _mm_set1_epi16(8);
        const __m128i c7_128 = _mm_set1_epi16(7);
        auto vsum8 = [&](uint32_t pos) noexcept {
            const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur + pos));
            const __m128i n = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nbr + pos));
            return _mm_add_epi16(_mm_add_epi16(c, _mm_slli_epi16(c, 1)), n);
        };
        __m128i s_prev = _mm_set1_epi16(static_cast<int16_t>(3u * cur[x - 1u] + nbr[x - 1u]));
        __m128i s_cur = vsum8(x);
        for (; x + 8u <= lim; x += 8u) {
            const __m128i s_next = (x + 16u <= lim)
                ? vsum8(x + 8u)
                : _mm_set1_epi16(static_cast<int16_t>(3u * cur[x + 8u] + nbr[x + 8u]));
            const __m128i sm1 = _mm_alignr_epi8(s_cur, s_prev, 14);
            const __m128i sp1 = _mm_alignr_epi8(s_next, s_cur, 2);
            const __m128i s3  = _mm_add_epi16(s_cur, _mm_slli_epi16(s_cur, 1));
            const __m128i ev  = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(s3, sm1), c8_128), 4);
            const __m128i od  = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(s3, sp1), c7_128), 4);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2u * x),      _mm_unpacklo_epi16(ev, od));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2u * x + 8u), _mm_unpackhi_epi16(ev, od));
            s_prev = s_cur;
            s_cur = s_next;
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    if (x + 8u <= lim) {
        const uint16x8_t v8 = vdupq_n_u16(8u);
        const uint16x8_t v7 = vdupq_n_u16(7u);
        auto vsum8 = [&](uint32_t pos) noexcept {
            const uint16x8_t c = vld1q_u16(cur + pos);
            const uint16x8_t n = vld1q_u16(nbr + pos);
            return vaddq_u16(vaddq_u16(c, vshlq_n_u16(c, 1)), n);
        };
        uint16x8_t s_prev = vdupq_n_u16(static_cast<uint16_t>(3u * cur[x - 1u] + nbr[x - 1u]));
        uint16x8_t s_cur = vsum8(x);
        for (; x + 8u <= lim; x += 8u) {
            const uint16x8_t s_next = (x + 16u <= lim)
                ? vsum8(x + 8u)
                : vdupq_n_u16(static_cast<uint16_t>(3u * cur[x + 8u] + nbr[x + 8u]));
            const uint16x8_t sm1 = vextq_u16(s_prev, s_cur, 7);
            const uint16x8_t sp1 = vextq_u16(s_cur, s_next, 1);
            const uint16x8_t s3  = vaddq_u16(s_cur, vshlq_n_u16(s_cur, 1));
            const uint16x8_t ev  = vshrq_n_u16(vaddq_u16(vaddq_u16(s3, sm1), v8), 4);
            const uint16x8_t od  = vshrq_n_u16(vaddq_u16(vaddq_u16(s3, sp1), v7), 4);
            const uint16x8x2_t p{{ev, od}};
            vst2q_u16(out + 2u * x, p);
            s_prev = s_cur;
            s_cur = s_next;
        }
    }
#endif
    uint32_t s_cur = 3u * cur[x - 1u] + nbr[x - 1u];
    uint32_t s_next = 3u * cur[x] + nbr[x];
    for (; x + 1u < in_w; ++x) {
        const uint32_t s_prev = s_cur;
        s_cur = s_next;
        s_next = 3u * cur[x + 1u] + nbr[x + 1u];
        const uint32_t ox = x * 2u;
        if (ox < out_w) out[ox] = static_cast<uint16_t>((3u * s_cur + s_prev + 8u) >> 4);
        if (ox + 1u < out_w) out[ox + 1u] = static_cast<uint16_t>((3u * s_cur + s_next + 7u) >> 4);
    }
    const uint32_t s_prev = s_cur;
    s_cur = s_next;
    const uint32_t ox = (in_w - 1u) * 2u;
    if (ox < out_w) out[ox] = static_cast<uint16_t>((3u * s_cur + s_prev + 8u) >> 4);
    if (ox + 1u < out_w) out[ox + 1u] = static_cast<uint16_t>((4u * s_cur + 7u) >> 4);
}

inline void upsample_box_row_u16_simd(const uint16_t* LJ_RESTRICT cur, uint16_t* LJ_RESTRICT out,
                                      uint32_t in_w, uint32_t out_w, uint8_t h_ratio) noexcept {
    if (in_w == 0u || out_w == 0u) return;
    if (h_ratio == 1u) {
        const uint32_t copy_w = (std::min)(in_w, out_w);
        std::memcpy(out, cur, static_cast<size_t>(copy_w) * 2u);
        for (uint32_t x = copy_w; x < out_w; ++x) out[x] = cur[in_w - 1u];
        return;
    }
    if (h_ratio != 2u) {
        uint32_t ox = 0u;
        for (uint32_t x = 0u; x < in_w && ox < out_w; ++x) {
            const uint16_t v = cur[x];
            for (uint8_t r = 0u; r < h_ratio && ox < out_w; ++r) out[ox++] = v;
        }
        return;
    }
    uint32_t x = 0u;
    const uint32_t pairs = (std::min)(in_w, out_w / 2u);
#if defined(__AVX512BW__)
    alignas(64) static constexpr uint16_t kDupLo[32]{
        0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14,15,15
    };
    alignas(64) static constexpr uint16_t kDupHi[32]{
        16,16,17,17,18,18,19,19,20,20,21,21,22,22,23,23,24,24,25,25,26,26,27,27,28,28,29,29,30,30,31,31
    };
    const __m512i dlo = _mm512_load_si512(kDupLo), dhi = _mm512_load_si512(kDupHi);
    for (; x + 32u <= pairs; x += 32u) {
        const __m512i v = _mm512_loadu_si512(cur + x);
        _mm512_storeu_si512(out + 2u * x,       _mm512_permutexvar_epi16(dlo, v));
        _mm512_storeu_si512(out + 2u * x + 32u, _mm512_permutexvar_epi16(dhi, v));
    }
#endif
#if defined(__AVX2__)
    for (; x + 16u <= pairs; x += 16u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur + x));
        const __m256i u0 = _mm256_unpacklo_epi16(v, v);
        const __m256i u1 = _mm256_unpackhi_epi16(v, v);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 2u * x),       _mm256_permute2x128_si256(u0, u1, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 2u * x + 16u), _mm256_permute2x128_si256(u0, u1, 0x31));
    }
#elif defined(LITEJPEG_HAS_X86_SIMD)
    for (; x + 8u <= pairs; x += 8u) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur + x));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2u * x),      _mm_unpacklo_epi16(v, v));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2u * x + 8u), _mm_unpackhi_epi16(v, v));
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    for (; x + 8u <= pairs; x += 8u) {
        const uint16x8_t v = vld1q_u16(cur + x);
        const uint16x8x2_t p{{v, v}};
        vst2q_u16(out + 2u * x, p);
    }
#endif
    for (; x < pairs; ++x) {
        out[2u * x] = cur[x];
        out[2u * x + 1u] = cur[x];
    }
    for (uint32_t ox = x * 2u; ox < out_w; ++ox) {
        out[ox] = cur[(std::min)(ox / 2u, in_w - 1u)];
    }
}

#if defined(LITEJPEG_HAS_X86_SIMD)
LJ_FORCE_INLINE void store_8px_rgb48_sse(__m128i r16, __m128i g16, __m128i b16, uint8_t* dst) noexcept {
    // 8 RGB48 pixels = 48 bytes = 3 x 128-bit stores via intra-lane byte shuffle + OR.
    const __m128i mr0 = _mm_setr_epi8( 0, 1,-1,-1,-1,-1,  2, 3,-1,-1,-1,-1,  4, 5,-1,-1);
    const __m128i mg0 = _mm_setr_epi8(-1,-1, 0, 1,-1,-1, -1,-1, 2, 3,-1,-1, -1,-1, 4, 5);
    const __m128i mb0 = _mm_setr_epi8(-1,-1,-1,-1, 0, 1, -1,-1,-1,-1, 2, 3, -1,-1,-1,-1);
    const __m128i mr1 = _mm_setr_epi8(-1,-1, 6, 7,-1,-1, -1,-1, 8, 9,-1,-1, -1,-1,10,11);
    const __m128i mg1 = _mm_setr_epi8(-1,-1,-1,-1, 6, 7, -1,-1,-1,-1, 8, 9, -1,-1,-1,-1);
    const __m128i mb1 = _mm_setr_epi8( 4, 5,-1,-1,-1,-1,  6, 7,-1,-1,-1,-1,  8, 9,-1,-1);
    const __m128i mr2 = _mm_setr_epi8(-1,-1,-1,-1,12,13, -1,-1,-1,-1,14,15, -1,-1,-1,-1);
    const __m128i mg2 = _mm_setr_epi8(10,11,-1,-1,-1,-1, 12,13,-1,-1,-1,-1, 14,15,-1,-1);
    const __m128i mb2 = _mm_setr_epi8(-1,-1,10,11,-1,-1, -1,-1,12,13,-1,-1, -1,-1,14,15);
    const __m128i o0 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r16, mr0), _mm_shuffle_epi8(g16, mg0)),
                                    _mm_shuffle_epi8(b16, mb0));
    const __m128i o1 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r16, mr1), _mm_shuffle_epi8(g16, mg1)),
                                    _mm_shuffle_epi8(b16, mb1));
    const __m128i o2 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r16, mr2), _mm_shuffle_epi8(g16, mg2)),
                                    _mm_shuffle_epi8(b16, mb2));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst +  0), o0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), o1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32), o2);
}
#endif

#if defined(__AVX512BW__)
LJ_FORCE_INLINE void store_16px_rgb48_avx512(__m256i r16, __m256i g16, __m256i b16, uint8_t* dst) noexcept {
    alignas(64) static constexpr uint16_t kIdx0[32]{
        0,16,32, 1,17,33, 2,18,34, 3,19,35, 4,20,36, 5,21,37, 6,22,38, 7,23,39, 8,24,40, 9,25,41, 10,26
    };
    alignas(64) static constexpr uint16_t kIdx1[32]{
        42, 11,27,43, 12,28,44, 13,29,45, 14,30,46, 15,31,47, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
    };
    const __m512i rg = _mm512_inserti64x4(_mm512_castsi256_si512(r16), g16, 1);
    const __m512i bb = _mm512_castsi256_si512(b16);
    const __m512i o0 = _mm512_permutex2var_epi16(rg, _mm512_load_si512(kIdx0), bb);
    const __m512i o1 = _mm512_permutex2var_epi16(rg, _mm512_load_si512(kIdx1), bb);
    _mm512_storeu_si512(dst, o0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 64), _mm512_castsi512_si256(o1));
}
#endif

inline void expand_u12_to_u16_row_simd(const uint16_t* LJ_RESTRICT src, uint8_t* LJ_RESTRICT dst,
                                       uint32_t count) noexcept {
    uint32_t x = 0u;
#if defined(__AVX512BW__)
    const __m512i vmax = _mm512_set1_epi16(4095);
    for (; x + 32u <= count; x += 32u) {
        const __m512i v = _mm512_min_epu16(_mm512_loadu_si512(src + x), vmax);
        _mm512_storeu_si512(dst + static_cast<size_t>(x) * 2u,
                            _mm512_or_si512(_mm512_slli_epi16(v, 4), _mm512_srli_epi16(v, 8)));
    }
#endif
#if defined(__AVX2__)
    const __m256i vmax256 = _mm256_set1_epi16(4095);
    for (; x + 16u <= count; x += 16u) {
        const __m256i v = _mm256_min_epu16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + x)), vmax256);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + static_cast<size_t>(x) * 2u),
                            _mm256_or_si256(_mm256_slli_epi16(v, 4), _mm256_srli_epi16(v, 8)));
    }
#elif defined(LITEJPEG_HAS_X86_SIMD)
    const __m128i vmax128 = _mm_set1_epi16(4095);
    for (; x + 8u <= count; x += 8u) {
        const __m128i v = _mm_min_epu16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + x)), vmax128);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(x) * 2u),
                         _mm_or_si128(_mm_slli_epi16(v, 4), _mm_srli_epi16(v, 8)));
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    const uint16x8_t vmax128 = vdupq_n_u16(4095u);
    for (; x + 8u <= count; x += 8u) {
        const uint16x8_t v = vminq_u16(vld1q_u16(src + x), vmax128);
        vst1q_u16(reinterpret_cast<uint16_t*>(dst) + x, vorrq_u16(vshlq_n_u16(v, 4), vshrq_n_u16(v, 8)));
    }
#endif
    for (; x < count; ++x) {
        const uint16_t c = src[x] > 4095u ? 4095u : src[x];
        const uint16_t v16 = static_cast<uint16_t>((c << 4) | (c >> 8));
        std::memcpy(dst + static_cast<size_t>(x) * 2u, &v16, 2u);
    }
}

inline void shrink_u12_to_u8_row_simd(const uint16_t* LJ_RESTRICT src, uint8_t* LJ_RESTRICT dst,
                                      uint32_t count) noexcept {
    uint32_t x = 0u;
#if defined(__AVX512BW__)
    const __m512i vmax512 = _mm512_set1_epi16(4095);
    for (; x + 32u <= count; x += 32u) {
        const __m512i v = _mm512_srli_epi16(_mm512_min_epu16(_mm512_loadu_si512(src + x), vmax512), 4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + x), _mm512_cvtepi16_epi8(v));
    }
#endif
#if defined(__AVX2__)
    const __m256i vmax256 = _mm256_set1_epi16(4095);
    for (; x + 16u <= count; x += 16u) {
        const __m256i v = _mm256_srli_epi16(_mm256_min_epu16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + x)), vmax256), 4);
        const __m128i lo = _mm256_castsi256_si128(v);
        const __m128i hi = _mm256_extracti128_si256(v, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x), _mm_packus_epi16(lo, hi));
    }
#elif defined(LITEJPEG_HAS_X86_SIMD)
    const __m128i vmax128 = _mm_set1_epi16(4095);
    for (; x + 16u <= count; x += 16u) {
        const __m128i v0 = _mm_srli_epi16(_mm_min_epu16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + x)), vmax128), 4);
        const __m128i v1 = _mm_srli_epi16(_mm_min_epu16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + x + 8u)), vmax128), 4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x), _mm_packus_epi16(v0, v1));
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    const uint16x8_t vmax128 = vdupq_n_u16(4095u);
    for (; x + 16u <= count; x += 16u) {
        const uint8x8_t u0 = vmovn_u16(vshrq_n_u16(vminq_u16(vld1q_u16(src + x), vmax128), 4));
        const uint8x8_t u1 = vmovn_u16(vshrq_n_u16(vminq_u16(vld1q_u16(src + x + 8u), vmax128), 4));
        vst1q_u8(dst + x, vcombine_u8(u0, u1));
    }
#endif
    for (; x < count; ++x) {
        const uint16_t c = src[x] > 4095u ? 4095u : src[x];
        dst[x] = static_cast<uint8_t>(c >> 4);
    }
}

LJ_FORCE_INLINE uint32_t packed_fmt_bpp(PixelFormat fmt) noexcept {
    switch (fmt) {
        case PixelFormat::RGB48:        return 6u;
        case PixelFormat::Gray16:       return 2u;
        case PixelFormat::Gray8:        return 1u;
        case PixelFormat::RGB24:
        case PixelFormat::BGR24:        return 3u;
        case PixelFormat::RGBA32:
        case PixelFormat::BGRA32:
        case PixelFormat::CMYK32:       return 4u;
        case PixelFormat::PlanarYCbCr8:
        case PixelFormat::NV12:
        case PixelFormat::NV21:         return 1u;
    }
    return 4u;
}

template <bool IsRgbInput>
inline void color12_to_packed_row_simd_impl(const uint16_t* LJ_RESTRICT c0, const uint16_t* LJ_RESTRICT c1,
                                            const uint16_t* LJ_RESTRICT c2, uint8_t* LJ_RESTRICT dst,
                                            uint32_t width, PixelFormat fmt) noexcept {
    if (width == 0u) return;
    if (fmt != PixelFormat::RGB48 && fmt != PixelFormat::Gray16 && fmt != PixelFormat::Gray8 &&
        fmt != PixelFormat::RGB24 && fmt != PixelFormat::BGR24 &&
        fmt != PixelFormat::RGBA32 && fmt != PixelFormat::BGRA32) {
        return;
    }
    const uint32_t bpp = packed_fmt_bpp(fmt);
    uint32_t x = 0u;

#if defined(__AVX512BW__)
    {
        const __m512i v_2048 = _mm512_set1_epi32(2048);
        const __m512i v_half = _mm512_set1_epi32(32768);
        const __m512i v_91881 = _mm512_set1_epi32(91881);
        const __m512i v_m22554 = _mm512_set1_epi32(-22554);
        const __m512i v_m46802 = _mm512_set1_epi32(-46802);
        const __m512i v_116130 = _mm512_set1_epi32(116130);
        const __m512i v_z = _mm512_setzero_si512();
        const __m512i v_max12 = _mm512_set1_epi32(4095);
        for (; x + 16u <= width; x += 16u) {
            const __m512i y32 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c0 + x)));
            const __m512i u32 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c1 + x)));
            const __m512i v32 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c2 + x)));
            __m512i r32, g32, b32;
            if constexpr (IsRgbInput) {
                r32 = _mm512_min_epi32(y32, v_max12);
                g32 = _mm512_min_epi32(u32, v_max12);
                b32 = _mm512_min_epi32(v32, v_max12);
            } else {
                const __m512i cbb = _mm512_sub_epi32(u32, v_2048);
                const __m512i crr = _mm512_sub_epi32(v32, v_2048);
                r32 = _mm512_add_epi32(y32, _mm512_srai_epi32(_mm512_add_epi32(_mm512_mullo_epi32(crr, v_91881), v_half), 16));
                g32 = _mm512_add_epi32(y32, _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32(
                    _mm512_mullo_epi32(cbb, v_m22554), _mm512_mullo_epi32(crr, v_m46802)), v_half), 16));
                b32 = _mm512_add_epi32(y32, _mm512_srai_epi32(_mm512_add_epi32(_mm512_mullo_epi32(cbb, v_116130), v_half), 16));
                r32 = _mm512_min_epi32(_mm512_max_epi32(r32, v_z), v_max12);
                g32 = _mm512_min_epi32(_mm512_max_epi32(g32, v_z), v_max12);
                b32 = _mm512_min_epi32(_mm512_max_epi32(b32, v_z), v_max12);
            }
            if (fmt == PixelFormat::RGB48) {
                const __m256i r16 = _mm512_cvtepi32_epi16(r32);
                const __m256i g16 = _mm512_cvtepi32_epi16(g32);
                const __m256i b16 = _mm512_cvtepi32_epi16(b32);
                auto exp16 = [](__m256i v) noexcept {
                    return _mm256_or_si256(_mm256_slli_epi16(v, 4), _mm256_srli_epi16(v, 8));
                };
                store_16px_rgb48_avx512(exp16(r16), exp16(g16), exp16(b16), dst + static_cast<size_t>(x) * 6u);
            } else if (fmt == PixelFormat::Gray8 || fmt == PixelFormat::Gray16) {
                const __m512i lum = IsRgbInput
                    ? _mm512_min_epi32(_mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(
                        _mm512_add_epi32(_mm512_mullo_epi32(r32, _mm512_set1_epi32(19595)),
                                         _mm512_mullo_epi32(g32, _mm512_set1_epi32(38470))),
                        _mm512_mullo_epi32(b32, _mm512_set1_epi32(7471))), v_half), 16), v_max12)
                    : _mm512_min_epi32(y32, v_max12);
                if (fmt == PixelFormat::Gray8) {
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x), _mm512_cvtepi32_epi8(_mm512_srli_epi32(lum, 4)));
                } else {
                    const __m256i l16 = _mm512_cvtepi32_epi16(lum);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + static_cast<size_t>(x) * 2u),
                                        _mm256_or_si256(_mm256_slli_epi16(l16, 4), _mm256_srli_epi16(l16, 8)));
                }
            } else {
                const __m128i r8 = _mm512_cvtepi32_epi8(_mm512_srli_epi32(r32, 4));
                const __m128i g8 = _mm512_cvtepi32_epi8(_mm512_srli_epi32(g32, 4));
                const __m128i b8 = _mm512_cvtepi32_epi8(_mm512_srli_epi32(b32, 4));
                store_16px_rgb_bytes_sse41(r8, g8, b8, dst + static_cast<size_t>(x) * bpp, fmt);
            }
        }
    }
#endif
#if defined(__AVX2__)
    {
        const __m256i v_2048 = _mm256_set1_epi32(2048);
        const __m256i v_half = _mm256_set1_epi32(32768);
        const __m256i v_91881 = _mm256_set1_epi32(91881);
        const __m256i v_m22554 = _mm256_set1_epi32(-22554);
        const __m256i v_m46802 = _mm256_set1_epi32(-46802);
        const __m256i v_116130 = _mm256_set1_epi32(116130);
        const __m256i v_z = _mm256_setzero_si256();
        const __m256i v_max12 = _mm256_set1_epi32(4095);
        auto step8 = [&](uint32_t pos, __m256i& r32, __m256i& g32, __m256i& b32, __m256i& y32_out) noexcept {
            const __m256i y32 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c0 + pos)));
            const __m256i u32 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c1 + pos)));
            const __m256i v32 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c2 + pos)));
            y32_out = y32;
            if constexpr (IsRgbInput) {
                r32 = _mm256_min_epi32(y32, v_max12);
                g32 = _mm256_min_epi32(u32, v_max12);
                b32 = _mm256_min_epi32(v32, v_max12);
            } else {
                const __m256i cbb = _mm256_sub_epi32(u32, v_2048);
                const __m256i crr = _mm256_sub_epi32(v32, v_2048);
                r32 = _mm256_add_epi32(y32, _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(crr, v_91881), v_half), 16));
                g32 = _mm256_add_epi32(y32, _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(
                    _mm256_mullo_epi32(cbb, v_m22554), _mm256_mullo_epi32(crr, v_m46802)), v_half), 16));
                b32 = _mm256_add_epi32(y32, _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(cbb, v_116130), v_half), 16));
                r32 = _mm256_min_epi32(_mm256_max_epi32(r32, v_z), v_max12);
                g32 = _mm256_min_epi32(_mm256_max_epi32(g32, v_z), v_max12);
                b32 = _mm256_min_epi32(_mm256_max_epi32(b32, v_z), v_max12);
            }
        };
        auto pack8_to_i16 = [](__m256i v32) noexcept {
            const __m128i lo = _mm256_castsi256_si128(v32);
            const __m128i hi = _mm256_extracti128_si256(v32, 1);
            return _mm_packus_epi32(lo, hi);
        };
        if (fmt == PixelFormat::RGB24 || fmt == PixelFormat::BGR24 ||
            fmt == PixelFormat::RGBA32 || fmt == PixelFormat::BGRA32) {
            for (; x + 16u <= width; x += 16u) {
                __m256i r0, g0, b0, y0, r1, g1, b1, y1;
                step8(x, r0, g0, b0, y0);
                step8(x + 8u, r1, g1, b1, y1);
                const __m128i r8 = _mm_packus_epi16(pack8_to_i16(_mm256_srli_epi32(r0, 4)), pack8_to_i16(_mm256_srli_epi32(r1, 4)));
                const __m128i g8 = _mm_packus_epi16(pack8_to_i16(_mm256_srli_epi32(g0, 4)), pack8_to_i16(_mm256_srli_epi32(g1, 4)));
                const __m128i b8 = _mm_packus_epi16(pack8_to_i16(_mm256_srli_epi32(b0, 4)), pack8_to_i16(_mm256_srli_epi32(b1, 4)));
                store_16px_rgb_bytes_sse41(r8, g8, b8, dst + static_cast<size_t>(x) * bpp, fmt);
            }
        } else {
            for (; x + 8u <= width; x += 8u) {
                __m256i r32, g32, b32, y32;
                step8(x, r32, g32, b32, y32);
                if (fmt == PixelFormat::RGB48) {
                    auto exp16 = [&](__m256i v32) noexcept {
                        const __m128i v16 = pack8_to_i16(v32);
                        return _mm_or_si128(_mm_slli_epi16(v16, 4), _mm_srli_epi16(v16, 8));
                    };
                    store_8px_rgb48_sse(exp16(r32), exp16(g32), exp16(b32), dst + static_cast<size_t>(x) * 6u);
                } else {
                    const __m256i lum = IsRgbInput
                        ? _mm256_min_epi32(_mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(
                            _mm256_add_epi32(_mm256_mullo_epi32(r32, _mm256_set1_epi32(19595)),
                                             _mm256_mullo_epi32(g32, _mm256_set1_epi32(38470))),
                            _mm256_mullo_epi32(b32, _mm256_set1_epi32(7471))), v_half), 16), v_max12)
                        : _mm256_min_epi32(y32, v_max12);
                    if (fmt == PixelFormat::Gray8) {
                        const __m128i l16 = pack8_to_i16(_mm256_srli_epi32(lum, 4));
                        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + x), _mm_packus_epi16(l16, l16));
                    } else {
                        const __m128i l16 = pack8_to_i16(lum);
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(x) * 2u),
                                         _mm_or_si128(_mm_slli_epi16(l16, 4), _mm_srli_epi16(l16, 8)));
                    }
                }
            }
        }
    }
#elif defined(LITEJPEG_HAS_X86_SIMD)
    {
        const __m128i v_2048 = _mm_set1_epi32(2048);
        const __m128i v_half = _mm_set1_epi32(32768);
        const __m128i v_91881 = _mm_set1_epi32(91881);
        const __m128i v_m22554 = _mm_set1_epi32(-22554);
        const __m128i v_m46802 = _mm_set1_epi32(-46802);
        const __m128i v_116130 = _mm_set1_epi32(116130);
        const __m128i v_z = _mm_setzero_si128();
        const __m128i v_max12 = _mm_set1_epi32(4095);
        auto step4 = [&](uint32_t pos, __m128i& r32, __m128i& g32, __m128i& b32, __m128i& y32_out) noexcept {
            const __m128i y32 = _mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c0 + pos)));
            const __m128i u32 = _mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c1 + pos)));
            const __m128i v32 = _mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c2 + pos)));
            y32_out = y32;
            if constexpr (IsRgbInput) {
                r32 = _mm_min_epi32(y32, v_max12);
                g32 = _mm_min_epi32(u32, v_max12);
                b32 = _mm_min_epi32(v32, v_max12);
            } else {
                const __m128i cbb = _mm_sub_epi32(u32, v_2048);
                const __m128i crr = _mm_sub_epi32(v32, v_2048);
                r32 = _mm_add_epi32(y32, _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(crr, v_91881), v_half), 16));
                g32 = _mm_add_epi32(y32, _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(
                    _mm_mullo_epi32(cbb, v_m22554), _mm_mullo_epi32(crr, v_m46802)), v_half), 16));
                b32 = _mm_add_epi32(y32, _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(cbb, v_116130), v_half), 16));
                r32 = _mm_min_epi32(_mm_max_epi32(r32, v_z), v_max12);
                g32 = _mm_min_epi32(_mm_max_epi32(g32, v_z), v_max12);
                b32 = _mm_min_epi32(_mm_max_epi32(b32, v_z), v_max12);
            }
        };
        if (fmt == PixelFormat::RGB24 || fmt == PixelFormat::BGR24 ||
            fmt == PixelFormat::RGBA32 || fmt == PixelFormat::BGRA32) {
            for (; x + 16u <= width; x += 16u) {
                __m128i r[4], g[4], b[4], y0;
                for (uint32_t k = 0; k < 4u; ++k) step4(x + k * 4u, r[k], g[k], b[k], y0);
                const __m128i r8 = _mm_packus_epi16(_mm_packus_epi32(_mm_srli_epi32(r[0], 4), _mm_srli_epi32(r[1], 4)),
                                                    _mm_packus_epi32(_mm_srli_epi32(r[2], 4), _mm_srli_epi32(r[3], 4)));
                const __m128i g8 = _mm_packus_epi16(_mm_packus_epi32(_mm_srli_epi32(g[0], 4), _mm_srli_epi32(g[1], 4)),
                                                    _mm_packus_epi32(_mm_srli_epi32(g[2], 4), _mm_srli_epi32(g[3], 4)));
                const __m128i b8 = _mm_packus_epi16(_mm_packus_epi32(_mm_srli_epi32(b[0], 4), _mm_srli_epi32(b[1], 4)),
                                                    _mm_packus_epi32(_mm_srli_epi32(b[2], 4), _mm_srli_epi32(b[3], 4)));
                store_16px_rgb_bytes_sse41(r8, g8, b8, dst + static_cast<size_t>(x) * bpp, fmt);
            }
        } else {
            for (; x + 8u <= width; x += 8u) {
                __m128i r0, g0, b0, y0, r1, g1, b1, y1;
                step4(x, r0, g0, b0, y0);
                step4(x + 4u, r1, g1, b1, y1);
                if (fmt == PixelFormat::RGB48) {
                    auto exp16 = [](__m128i a, __m128i b) noexcept {
                        const __m128i v16 = _mm_packus_epi32(a, b);
                        return _mm_or_si128(_mm_slli_epi16(v16, 4), _mm_srli_epi16(v16, 8));
                    };
                    store_8px_rgb48_sse(exp16(r0, r1), exp16(g0, g1), exp16(b0, b1), dst + static_cast<size_t>(x) * 6u);
                } else {
                    auto lum4 = [&](__m128i rr, __m128i gg, __m128i bb, __m128i yy) noexcept {
                        return IsRgbInput
                            ? _mm_min_epi32(_mm_srli_epi32(_mm_add_epi32(_mm_add_epi32(
                                _mm_add_epi32(_mm_mullo_epi32(rr, _mm_set1_epi32(19595)),
                                              _mm_mullo_epi32(gg, _mm_set1_epi32(38470))),
                                _mm_mullo_epi32(bb, _mm_set1_epi32(7471))), v_half), 16), v_max12)
                            : _mm_min_epi32(yy, v_max12);
                    };
                    const __m128i l0 = lum4(r0, g0, b0, y0), l1 = lum4(r1, g1, b1, y1);
                    if (fmt == PixelFormat::Gray8) {
                        const __m128i u16 = _mm_packus_epi32(_mm_srli_epi32(l0, 4), _mm_srli_epi32(l1, 4));
                        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + x), _mm_packus_epi16(u16, u16));
                    } else {
                        const __m128i u16 = _mm_packus_epi32(l0, l1);
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(x) * 2u),
                                         _mm_or_si128(_mm_slli_epi16(u16, 4), _mm_srli_epi16(u16, 8)));
                    }
                }
            }
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    {
        const int32x4_t v_2048 = vdupq_n_s32(2048);
        const int32x4_t v_half = vdupq_n_s32(32768);
        const int32x4_t v_z = vdupq_n_s32(0);
        const int32x4_t v_max12 = vdupq_n_s32(4095);
        auto step4 = [&](uint32_t pos, int32x4_t& r32, int32x4_t& g32, int32x4_t& b32, int32x4_t& y32_out) noexcept {
            const int32x4_t y32 = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(c0 + pos)));
            const int32x4_t u32 = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(c1 + pos)));
            const int32x4_t v32 = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(c2 + pos)));
            y32_out = y32;
            if constexpr (IsRgbInput) {
                r32 = vminq_s32(y32, v_max12);
                g32 = vminq_s32(u32, v_max12);
                b32 = vminq_s32(v32, v_max12);
            } else {
                const int32x4_t cbb = vsubq_s32(u32, v_2048);
                const int32x4_t crr = vsubq_s32(v32, v_2048);
                r32 = vaddq_s32(y32, vshrq_n_s32(vmlaq_n_s32(v_half, crr, 91881), 16));
                int32x4_t gs = vmlaq_n_s32(v_half, cbb, -22554);
                gs = vmlaq_n_s32(gs, crr, -46802);
                g32 = vaddq_s32(y32, vshrq_n_s32(gs, 16));
                b32 = vaddq_s32(y32, vshrq_n_s32(vmlaq_n_s32(v_half, cbb, 116130), 16));
                r32 = vminq_s32(vmaxq_s32(r32, v_z), v_max12);
                g32 = vminq_s32(vmaxq_s32(g32, v_z), v_max12);
                b32 = vminq_s32(vmaxq_s32(b32, v_z), v_max12);
            }
        };
        for (; x + 8u <= width; x += 8u) {
            int32x4_t r0, g0, b0, y0, r1, g1, b1, y1;
            step4(x, r0, g0, b0, y0);
            step4(x + 4u, r1, g1, b1, y1);
            const uint16x8_t r16 = vcombine_u16(vqmovun_s32(r0), vqmovun_s32(r1));
            const uint16x8_t g16 = vcombine_u16(vqmovun_s32(g0), vqmovun_s32(g1));
            const uint16x8_t b16 = vcombine_u16(vqmovun_s32(b0), vqmovun_s32(b1));
            if (fmt == PixelFormat::RGB48) {
                auto exp16 = [](uint16x8_t v) noexcept { return vorrq_u16(vshlq_n_u16(v, 4), vshrq_n_u16(v, 8)); };
                const uint16x8x3_t p{{exp16(r16), exp16(g16), exp16(b16)}};
                vst3q_u16(reinterpret_cast<uint16_t*>(dst + static_cast<size_t>(x) * 6u), p);
            } else if (fmt == PixelFormat::Gray8 || fmt == PixelFormat::Gray16) {
                auto lum4 = [&](int32x4_t rr, int32x4_t gg, int32x4_t bb, int32x4_t yy) noexcept {
                    if constexpr (IsRgbInput) {
                        int32x4_t s = vmlaq_n_s32(v_half, rr, 19595);
                        s = vmlaq_n_s32(s, gg, 38470);
                        s = vmlaq_n_s32(s, bb, 7471);
                        return vminq_s32(vshrq_n_s32(s, 16), v_max12);
                    } else {
                        return vminq_s32(yy, v_max12);
                    }
                };
                const uint16x8_t l16 = vcombine_u16(vqmovun_s32(lum4(r0, g0, b0, y0)), vqmovun_s32(lum4(r1, g1, b1, y1)));
                if (fmt == PixelFormat::Gray8) {
                    vst1_u8(dst + x, vmovn_u16(vshrq_n_u16(l16, 4)));
                } else {
                    vst1q_u16(reinterpret_cast<uint16_t*>(dst + static_cast<size_t>(x) * 2u),
                              vorrq_u16(vshlq_n_u16(l16, 4), vshrq_n_u16(l16, 8)));
                }
            } else {
                const uint8x8_t r8 = vmovn_u16(vshrq_n_u16(r16, 4));
                const uint8x8_t g8 = vmovn_u16(vshrq_n_u16(g16, 4));
                const uint8x8_t b8 = vmovn_u16(vshrq_n_u16(b16, 4));
                if (fmt == PixelFormat::RGB24) {
                    const uint8x8x3_t p{{r8, g8, b8}};
                    vst3_u8(dst + static_cast<size_t>(x) * 3u, p);
                } else if (fmt == PixelFormat::BGR24) {
                    const uint8x8x3_t p{{b8, g8, r8}};
                    vst3_u8(dst + static_cast<size_t>(x) * 3u, p);
                } else if (fmt == PixelFormat::RGBA32) {
                    const uint8x8x4_t p{{r8, g8, b8, vdup_n_u8(0xFFu)}};
                    vst4_u8(dst + static_cast<size_t>(x) * 4u, p);
                } else {
                    const uint8x8x4_t p{{b8, g8, r8, vdup_n_u8(0xFFu)}};
                    vst4_u8(dst + static_cast<size_t>(x) * 4u, p);
                }
            }
        }
    }
#endif

    for (; x < width; ++x) {
        int32_t r = 0, g = 0, b = 0;
        if constexpr (IsRgbInput) {
            r = (std::min<int32_t>)(c0[x], 4095);
            g = (std::min<int32_t>)(c1[x], 4095);
            b = (std::min<int32_t>)(c2[x], 4095);
        } else {
            const int32_t yy = static_cast<int32_t>(c0[x]);
            const int32_t cbb = static_cast<int32_t>(c1[x]) - 2048;
            const int32_t crr = static_cast<int32_t>(c2[x]) - 2048;
            r = std::clamp<int32_t>(yy + ((91881 * crr + 32768) >> 16), 0, 4095);
            g = std::clamp<int32_t>(yy + ((-22554 * cbb - 46802 * crr + 32768) >> 16), 0, 4095);
            b = std::clamp<int32_t>(yy + ((116130 * cbb + 32768) >> 16), 0, 4095);
        }
        auto ex = [](int32_t v) noexcept -> uint16_t { return static_cast<uint16_t>((v << 4) | (v >> 8)); };
        uint8_t* dp = dst + static_cast<size_t>(x) * bpp;
        switch (fmt) {
            case PixelFormat::RGB48: {
                const uint16_t out16[3]{ex(r), ex(g), ex(b)};
                std::memcpy(dp, out16, 6u);
                break;
            }
            case PixelFormat::Gray16: {
                const int32_t luma = IsRgbInput
                    ? (std::min<int32_t>)((19595 * r + 38470 * g + 7471 * b + 32768) >> 16, 4095)
                    : (std::min<int32_t>)(c0[x], 4095);
                const uint16_t v16 = ex(luma);
                std::memcpy(dp, &v16, 2u);
                break;
            }
            case PixelFormat::Gray8: {
                const int32_t luma = IsRgbInput
                    ? (std::min<int32_t>)((19595 * r + 38470 * g + 7471 * b + 32768) >> 16, 4095)
                    : (std::min<int32_t>)(c0[x], 4095);
                dp[0] = static_cast<uint8_t>(luma >> 4);
                break;
            }
            case PixelFormat::RGB24:
                dp[0] = static_cast<uint8_t>(r >> 4); dp[1] = static_cast<uint8_t>(g >> 4); dp[2] = static_cast<uint8_t>(b >> 4);
                break;
            case PixelFormat::BGR24:
                dp[0] = static_cast<uint8_t>(b >> 4); dp[1] = static_cast<uint8_t>(g >> 4); dp[2] = static_cast<uint8_t>(r >> 4);
                break;
            case PixelFormat::RGBA32:
                dp[0] = static_cast<uint8_t>(r >> 4); dp[1] = static_cast<uint8_t>(g >> 4); dp[2] = static_cast<uint8_t>(b >> 4); dp[3] = 255u;
                break;
            case PixelFormat::BGRA32:
                dp[0] = static_cast<uint8_t>(b >> 4); dp[1] = static_cast<uint8_t>(g >> 4); dp[2] = static_cast<uint8_t>(r >> 4); dp[3] = 255u;
                break;
            case PixelFormat::CMYK32:
            case PixelFormat::PlanarYCbCr8:
            case PixelFormat::NV12:
            case PixelFormat::NV21:
                break;
        }
    }
}

inline void ycbcr12_to_packed_row_simd(const uint16_t* LJ_RESTRICT y, const uint16_t* LJ_RESTRICT cb,
                                       const uint16_t* LJ_RESTRICT cr, uint8_t* LJ_RESTRICT dst,
                                       uint32_t width, PixelFormat fmt) noexcept {
    color12_to_packed_row_simd_impl<false>(y, cb, cr, dst, width, fmt);
}

inline void rgb12_to_packed_row_simd(const uint16_t* LJ_RESTRICT r, const uint16_t* LJ_RESTRICT g,
                                     const uint16_t* LJ_RESTRICT b, uint8_t* LJ_RESTRICT dst,
                                     uint32_t width, PixelFormat fmt) noexcept {
    color12_to_packed_row_simd_impl<true>(r, g, b, dst, width, fmt);
}

// -----------------------------------------------------------------------------
// 12. EXIF Orientation Row-Reverse & N x N Block Transpose Kernels
// -----------------------------------------------------------------------------
#if defined(LITEJPEG_HAS_X86_SIMD)
LJ_FORCE_INLINE void store_rev48_3b_sse(const uint8_t* s, uint8_t* d,
                                        __m128i m2_0, __m128i m1_0,
                                        __m128i m2_1, __m128i m1_1, __m128i m0_1,
                                        __m128i m0_2, __m128i m1_2) noexcept {
    const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
    const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16));
    const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32));
    const __m128i o0 = _mm_or_si128(_mm_shuffle_epi8(v2, m2_0), _mm_shuffle_epi8(v1, m1_0));
    const __m128i o1 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(v2, m2_1), _mm_shuffle_epi8(v1, m1_1)),
                                    _mm_shuffle_epi8(v0, m0_1));
    const __m128i o2 = _mm_or_si128(_mm_shuffle_epi8(v0, m0_2), _mm_shuffle_epi8(v1, m1_2));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d),      o0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 16), o1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 32), o2);
}

LJ_FORCE_INLINE void transpose_4x4_u32_sse(__m128i& r0, __m128i& r1, __m128i& r2, __m128i& r3) noexcept {
    const __m128i t0 = _mm_unpacklo_epi32(r0, r1);
    const __m128i t1 = _mm_unpackhi_epi32(r0, r1);
    const __m128i t2 = _mm_unpacklo_epi32(r2, r3);
    const __m128i t3 = _mm_unpackhi_epi32(r2, r3);
    r0 = _mm_unpacklo_epi64(t0, t2);
    r1 = _mm_unpackhi_epi64(t0, t2);
    r2 = _mm_unpacklo_epi64(t1, t3);
    r3 = _mm_unpackhi_epi64(t1, t3);
}
#endif

#if defined(__AVX2__)
LJ_FORCE_INLINE void transpose_8x8_u32_avx2(__m256i r[8]) noexcept {
    __m256i t[8];
    for (int g = 0; g < 4; ++g) {
        t[2 * g + 0] = _mm256_unpacklo_epi32(r[2 * g], r[2 * g + 1]);
        t[2 * g + 1] = _mm256_unpackhi_epi32(r[2 * g], r[2 * g + 1]);
    }
    __m256i u[8];
    for (int h = 0; h < 2; ++h) {
        const int b = 4 * h;
        u[b + 0] = _mm256_unpacklo_epi64(t[b + 0], t[b + 2]);
        u[b + 1] = _mm256_unpackhi_epi64(t[b + 0], t[b + 2]);
        u[b + 2] = _mm256_unpacklo_epi64(t[b + 1], t[b + 3]);
        u[b + 3] = _mm256_unpackhi_epi64(t[b + 1], t[b + 3]);
    }
    for (int k = 0; k < 4; ++k) {
        r[k]     = _mm256_permute2x128_si256(u[k], u[4 + k], 0x20);
        r[4 + k] = _mm256_permute2x128_si256(u[k], u[4 + k], 0x31);
    }
}
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
LJ_FORCE_INLINE void transpose_8x8_u8_neon(uint8x8_t v[8]) noexcept {
    uint8x8_t a[8];
    for (int k = 0; k < 4; ++k) {
        a[2 * k + 0] = vzip1_u8(v[2 * k], v[2 * k + 1]);
        a[2 * k + 1] = vzip2_u8(v[2 * k], v[2 * k + 1]);
    }
    uint16x4_t b[8];
    for (int h = 0; h < 2; ++h) {
        const int o = 4 * h;
        const uint16x4_t a0 = vreinterpret_u16_u8(a[o + 0]), a1 = vreinterpret_u16_u8(a[o + 1]);
        const uint16x4_t a2 = vreinterpret_u16_u8(a[o + 2]), a3 = vreinterpret_u16_u8(a[o + 3]);
        b[o + 0] = vzip1_u16(a0, a2); b[o + 1] = vzip2_u16(a0, a2);
        b[o + 2] = vzip1_u16(a1, a3); b[o + 3] = vzip2_u16(a1, a3);
    }
    for (int q = 0; q < 4; ++q) {
        const uint32x2_t b0 = vreinterpret_u32_u16(b[q]), b1 = vreinterpret_u32_u16(b[4 + q]);
        v[2 * q + 0] = vreinterpret_u8_u32(vzip1_u32(b0, b1));
        v[2 * q + 1] = vreinterpret_u8_u32(vzip2_u32(b0, b1));
    }
}

LJ_FORCE_INLINE void transpose_8x8_u16_neon(uint16x8_t v[8]) noexcept {
    uint16x8_t a[8];
    for (int k = 0; k < 4; ++k) {
        a[2 * k + 0] = vzip1q_u16(v[2 * k], v[2 * k + 1]);
        a[2 * k + 1] = vzip2q_u16(v[2 * k], v[2 * k + 1]);
    }
    uint32x4_t b[8];
    for (int h = 0; h < 2; ++h) {
        const int o = 4 * h;
        const uint32x4_t a0 = vreinterpretq_u32_u16(a[o + 0]), a1 = vreinterpretq_u32_u16(a[o + 1]);
        const uint32x4_t a2 = vreinterpretq_u32_u16(a[o + 2]), a3 = vreinterpretq_u32_u16(a[o + 3]);
        b[o + 0] = vzip1q_u32(a0, a2); b[o + 1] = vzip2q_u32(a0, a2);
        b[o + 2] = vzip1q_u32(a1, a3); b[o + 3] = vzip2q_u32(a1, a3);
    }
    for (int q = 0; q < 4; ++q) {
        const uint64x2_t b0 = vreinterpretq_u64_u32(b[q]), b1 = vreinterpretq_u64_u32(b[4 + q]);
        v[2 * q + 0] = vreinterpretq_u16_u64(vzip1q_u64(b0, b1));
        v[2 * q + 1] = vreinterpretq_u16_u64(vzip2q_u64(b0, b1));
    }
}

LJ_FORCE_INLINE void transpose_4x4_u32_neon(uint32x4_t& r0, uint32x4_t& r1,
                                            uint32x4_t& r2, uint32x4_t& r3) noexcept {
    const uint32x4_t t0 = vzip1q_u32(r0, r1), t1 = vzip2q_u32(r0, r1);
    const uint32x4_t t2 = vzip1q_u32(r2, r3), t3 = vzip2q_u32(r2, r3);
    r0 = vreinterpretq_u32_u64(vzip1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    r1 = vreinterpretq_u32_u64(vzip2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    r2 = vreinterpretq_u32_u64(vzip1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
    r3 = vreinterpretq_u32_u64(vzip2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
}
#endif

inline void orient_reverse_row_simd(const uint8_t* LJ_RESTRICT src, uint8_t* LJ_RESTRICT dst,
                                    uint32_t count, size_t bpp) noexcept {
    if (count == 0u || bpp == 0u) return;
    uint32_t x = 0u;
    if (bpp == 1u) {
#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
        if (x + 64u <= count) {
            alignas(64) static constexpr uint8_t kRev64[64]{
                63,62,61,60,59,58,57,56,55,54,53,52,51,50,49,48,
                47,46,45,44,43,42,41,40,39,38,37,36,35,34,33,32,
                31,30,29,28,27,26,25,24,23,22,21,20,19,18,17,16,
                15,14,13,12,11,10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
            };
            const __m512i idx = _mm512_load_si512(kRev64);
            for (; x + 64u <= count; x += 64u) {
                const __m512i v = _mm512_loadu_si512(src + count - x - 64u);
                _mm512_storeu_si512(dst + x, _mm512_permutexvar_epi8(idx, v));
            }
        }
#endif
#if defined(__AVX2__)
        if (x + 32u <= count) {
            const __m128i r16 = _mm_setr_epi8(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
            const __m256i idx256 = _mm256_inserti128_si256(_mm256_castsi128_si256(r16), r16, 1);
            for (; x + 32u <= count; x += 32u) {
                const __m256i v = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + count - x - 32u)), idx256);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + x), _mm256_permute2x128_si256(v, v, 0x01));
            }
        }
#endif
#if defined(LITEJPEG_HAS_X86_SIMD) && !defined(__AVX2__)
        if (x + 16u <= count) {
            const __m128i r16 = _mm_setr_epi8(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
            for (; x + 16u <= count; x += 16u) {
                const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + count - x - 16u));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x), _mm_shuffle_epi8(v, r16));
            }
        }
#elif defined(LITEJPEG_HAS_X86_SIMD)
        if (x + 16u <= count) {
            const __m128i r16 = _mm_setr_epi8(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + count - x - 16u));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x), _mm_shuffle_epi8(v, r16));
            x += 16u;
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        for (; x + 16u <= count; x += 16u) {
            const uint8x16_t r = vrev64q_u8(vld1q_u8(src + count - x - 16u));
            vst1q_u8(dst + x, vextq_u8(r, r, 8));
        }
#endif
        for (; x < count; ++x) dst[x] = src[count - 1u - x];
        return;
    }

    if (bpp == 2u) {
#if defined(__AVX512BW__)
        if (x + 32u <= count) {
            alignas(64) static constexpr uint16_t kRev32[32]{
                31,30,29,28,27,26,25,24,23,22,21,20,19,18,17,16,
                15,14,13,12,11,10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
            };
            const __m512i idx = _mm512_load_si512(kRev32);
            for (; x + 32u <= count; x += 32u) {
                const __m512i v = _mm512_loadu_si512(src + static_cast<size_t>(count - x - 32u) * 2u);
                _mm512_storeu_si512(dst + static_cast<size_t>(x) * 2u, _mm512_permutexvar_epi16(idx, v));
            }
        }
#endif
#if defined(__AVX2__)
        if (x + 16u <= count) {
            const __m128i r16 = _mm_setr_epi8(14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1);
            const __m256i idx256 = _mm256_inserti128_si256(_mm256_castsi128_si256(r16), r16, 1);
            for (; x + 16u <= count; x += 16u) {
                const __m256i v = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + static_cast<size_t>(count - x - 16u) * 2u)),
                    idx256);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + static_cast<size_t>(x) * 2u),
                                    _mm256_permute2x128_si256(v, v, 0x01));
            }
        }
#endif
#if defined(LITEJPEG_HAS_X86_SIMD) && !defined(__AVX2__)
        if (x + 8u <= count) {
            const __m128i r16 = _mm_setr_epi8(14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1);
            for (; x + 8u <= count; x += 8u) {
                const __m128i v = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(src + static_cast<size_t>(count - x - 8u) * 2u));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(x) * 2u),
                                 _mm_shuffle_epi8(v, r16));
            }
        }
#elif defined(LITEJPEG_HAS_X86_SIMD)
        if (x + 8u <= count) {
            const __m128i r16 = _mm_setr_epi8(14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1);
            const __m128i v = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(src + static_cast<size_t>(count - x - 8u) * 2u));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(x) * 2u),
                             _mm_shuffle_epi8(v, r16));
            x += 8u;
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        for (; x + 8u <= count; x += 8u) {
            const uint16x8_t r = vrev64q_u16(
                vld1q_u16(reinterpret_cast<const uint16_t*>(src + static_cast<size_t>(count - x - 8u) * 2u)));
            vst1q_u16(reinterpret_cast<uint16_t*>(dst + static_cast<size_t>(x) * 2u), vextq_u16(r, r, 4));
        }
#endif
    } else if (bpp == 4u) {
#if defined(__AVX512F__)
        if (x + 16u <= count) {
            alignas(64) static constexpr uint32_t kRev16[16]{
                15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0
            };
            const __m512i idx = _mm512_load_si512(kRev16);
            for (; x + 16u <= count; x += 16u) {
                const __m512i v = _mm512_loadu_si512(src + static_cast<size_t>(count - x - 16u) * 4u);
                _mm512_storeu_si512(dst + static_cast<size_t>(x) * 4u, _mm512_permutexvar_epi32(idx, v));
            }
        }
#endif
#if defined(__AVX2__)
        if (x + 8u <= count) {
            const __m256i idx256 = _mm256_setr_epi32(7,6,5,4,3,2,1,0);
            for (; x + 8u <= count; x += 8u) {
                const __m256i v = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(src + static_cast<size_t>(count - x - 8u) * 4u));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + static_cast<size_t>(x) * 4u),
                                    _mm256_permutevar8x32_epi32(v, idx256));
            }
        }
#endif
#if defined(LITEJPEG_HAS_X86_SIMD) && !defined(__AVX2__)
        for (; x + 4u <= count; x += 4u) {
            const __m128i v = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(src + static_cast<size_t>(count - x - 4u) * 4u));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(x) * 4u),
                             _mm_shuffle_epi32(v, 0x1B));
        }
#elif defined(LITEJPEG_HAS_X86_SIMD)
        if (x + 4u <= count) {
            const __m128i v = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(src + static_cast<size_t>(count - x - 4u) * 4u));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(x) * 4u),
                             _mm_shuffle_epi32(v, 0x1B));
            x += 4u;
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        for (; x + 4u <= count; x += 4u) {
            const uint32x4_t r = vrev64q_u32(
                vld1q_u32(reinterpret_cast<const uint32_t*>(src + static_cast<size_t>(count - x - 4u) * 4u)));
            vst1q_u32(reinterpret_cast<uint32_t*>(dst + static_cast<size_t>(x) * 4u), vextq_u32(r, r, 2));
        }
#endif
    } else if (bpp == 3u) {
#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
        if (x + 16u <= count) {
            alignas(64) static constexpr uint8_t kRev3_48[64]{
                45,46,47, 42,43,44, 39,40,41, 36,37,38, 33,34,35, 30,
                31,32,    27,28,29, 24,25,26, 21,22,23, 18,19,20, 15,16,
                17,       12,13,14,  9,10,11,  6, 7, 8,  3, 4, 5,  0, 1, 2,
                 0, 0, 0,  0, 0, 0,  0, 0, 0,  0, 0, 0,  0, 0, 0,  0
            };
            const __m512i idx = _mm512_load_si512(kRev3_48);
            for (; x + 16u <= count; x += 16u) {
                const uint8_t* s = src + static_cast<size_t>(count - x - 16u) * 3u;
                uint8_t* d = dst + static_cast<size_t>(x) * 3u;
                const __m256i lo32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
                const __m128i hi16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32));
                const __m512i v = _mm512_inserti32x4(_mm512_castsi256_si512(lo32), hi16, 2);
                const __m512i res = _mm512_permutexvar_epi8(idx, v);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), _mm512_castsi512_si256(res));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 32), _mm512_extracti32x4_epi32(res, 2));
            }
        }
#elif defined(LITEJPEG_HAS_X86_SIMD)
        if (x + 16u <= count) {
            const __m128i m2_0 = _mm_setr_epi8(13,14,15, 10,11,12,  7, 8, 9,  4, 5, 6,  1, 2, 3, -1);
            const __m128i m1_0 = _mm_setr_epi8(-1,-1,-1, -1,-1,-1, -1,-1,-1, -1,-1,-1, -1,-1,-1, 14);
            const __m128i m2_1 = _mm_setr_epi8(-1, 0,-1, -1,-1,-1, -1,-1,-1, -1,-1,-1, -1,-1,-1, -1);
            const __m128i m1_1 = _mm_setr_epi8(15,-1,11, 12,13, 8,  9,10, 5,  6, 7, 2,  3, 4,-1,  0);
            const __m128i m0_1 = _mm_setr_epi8(-1,-1,-1, -1,-1,-1, -1,-1,-1, -1,-1,-1, -1,-1,15, -1);
            const __m128i m0_2 = _mm_setr_epi8(-1,12,13, 14, 9,10, 11, 6, 7,  8, 3, 4,  5, 0, 1,  2);
            const __m128i m1_2 = _mm_setr_epi8( 1,-1,-1, -1,-1,-1, -1,-1,-1, -1,-1,-1, -1,-1,-1, -1);
            for (; x + 16u <= count; x += 16u) {
                store_rev48_3b_sse(src + static_cast<size_t>(count - x - 16u) * 3u,
                                   dst + static_cast<size_t>(x) * 3u,
                                   m2_0, m1_0, m2_1, m1_1, m0_1, m0_2, m1_2);
            }
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        for (; x + 16u <= count; x += 16u) {
            uint8x16x3_t p = vld3q_u8(src + static_cast<size_t>(count - x - 16u) * 3u);
            for (int c = 0; c < 3; ++c) {
                const uint8x16_t r = vrev64q_u8(p.val[c]);
                p.val[c] = vextq_u8(r, r, 8);
            }
            vst3q_u8(dst + static_cast<size_t>(x) * 3u, p);
        }
#endif
    } else if (bpp == 6u) {
#if defined(__AVX512BW__)
        if (x + 8u <= count) {
            alignas(64) static constexpr uint16_t kRev6_24[32]{
                21,22,23, 18,19,20, 15,16,17, 12,13,14, 9,10,11, 6,7,8, 3,4,5, 0,1,2,
                 0, 0, 0,  0, 0, 0,  0, 0
            };
            const __m512i idx = _mm512_load_si512(kRev6_24);
            for (; x + 8u <= count; x += 8u) {
                const uint8_t* s = src + static_cast<size_t>(count - x - 8u) * 6u;
                uint8_t* d = dst + static_cast<size_t>(x) * 6u;
                const __m256i lo32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
                const __m128i hi16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32));
                const __m512i v = _mm512_inserti32x4(_mm512_castsi256_si512(lo32), hi16, 2);
                const __m512i res = _mm512_permutexvar_epi16(idx, v);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), _mm512_castsi512_si256(res));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 32), _mm512_extracti32x4_epi32(res, 2));
            }
        }
#elif defined(LITEJPEG_HAS_X86_SIMD)
        if (x + 8u <= count) {
            const __m128i m2_0 = _mm_setr_epi8(10,11,12,13,14,15, 4, 5, 6, 7, 8, 9, -1,-1,  0, 1);
            const __m128i m1_0 = _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 14,15, -1,-1);
            const __m128i m2_1 = _mm_setr_epi8( 2, 3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1, -1,-1);
            const __m128i m1_1 = _mm_setr_epi8(-1,-1, 8, 9,10,11,12,13, 2, 3, 4, 5,  6, 7, -1,-1);
            const __m128i m0_1 = _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1, 12,13);
            const __m128i m0_2 = _mm_setr_epi8(14,15,-1,-1, 6, 7, 8, 9,10,11, 0, 1,  2, 3,  4, 5);
            const __m128i m1_2 = _mm_setr_epi8(-1,-1, 0, 1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1, -1,-1);
            for (; x + 8u <= count; x += 8u) {
                store_rev48_3b_sse(src + static_cast<size_t>(count - x - 8u) * 6u,
                                   dst + static_cast<size_t>(x) * 6u,
                                   m2_0, m1_0, m2_1, m1_1, m0_1, m0_2, m1_2);
            }
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        for (; x + 8u <= count; x += 8u) {
            uint16x8x3_t p = vld3q_u16(
                reinterpret_cast<const uint16_t*>(src + static_cast<size_t>(count - x - 8u) * 6u));
            for (int c = 0; c < 3; ++c) {
                const uint16x8_t r = vrev64q_u16(p.val[c]);
                p.val[c] = vextq_u16(r, r, 4);
            }
            vst3q_u16(reinterpret_cast<uint16_t*>(dst + static_cast<size_t>(x) * 6u), p);
        }
#endif
    }
    for (; x < count; ++x) {
        std::memcpy(dst + static_cast<size_t>(x) * bpp,
                    src + static_cast<size_t>(count - 1u - x) * bpp, bpp);
    }
}

inline void orient_transpose_8x8_simd(const uint8_t* LJ_RESTRICT src, ptrdiff_t src_row_step,
                                      uint8_t* LJ_RESTRICT dst, ptrdiff_t dst_row_step, size_t bpp) noexcept {
    if (bpp == 2u) {
#if defined(LITEJPEG_HAS_X86_SIMD)
        __m128i a[8];
        for (int k = 0; k < 4; ++k) {
            const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + static_cast<ptrdiff_t>(2 * k) * src_row_step));
            const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + static_cast<ptrdiff_t>(2 * k + 1) * src_row_step));
            a[2 * k + 0] = _mm_unpacklo_epi16(r0, r1);
            a[2 * k + 1] = _mm_unpackhi_epi16(r0, r1);
        }
        __m128i b[8];
        for (int h = 0; h < 2; ++h) {
            const int o = 4 * h;
            b[o + 0] = _mm_unpacklo_epi32(a[o + 0], a[o + 2]);
            b[o + 1] = _mm_unpackhi_epi32(a[o + 0], a[o + 2]);
            b[o + 2] = _mm_unpacklo_epi32(a[o + 1], a[o + 3]);
            b[o + 3] = _mm_unpackhi_epi32(a[o + 1], a[o + 3]);
        }
        for (int q = 0; q < 4; ++q) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<ptrdiff_t>(2 * q + 0) * dst_row_step),
                             _mm_unpacklo_epi64(b[q], b[4 + q]));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<ptrdiff_t>(2 * q + 1) * dst_row_step),
                             _mm_unpackhi_epi64(b[q], b[4 + q]));
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        uint16x8_t v[8];
        for (int r = 0; r < 8; ++r) {
            v[r] = vld1q_u16(reinterpret_cast<const uint16_t*>(src + static_cast<ptrdiff_t>(r) * src_row_step));
        }
        transpose_8x8_u16_neon(v);
        for (int r = 0; r < 8; ++r) {
            vst1q_u16(reinterpret_cast<uint16_t*>(dst + static_cast<ptrdiff_t>(r) * dst_row_step), v[r]);
        }
#endif
        return;
    }

    if (bpp == 4u) {
#if defined(__AVX2__)
        __m256i r[8];
        for (int i = 0; i < 8; ++i) {
            r[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + static_cast<ptrdiff_t>(i) * src_row_step));
        }
        transpose_8x8_u32_avx2(r);
        for (int i = 0; i < 8; ++i) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + static_cast<ptrdiff_t>(i) * dst_row_step), r[i]);
        }
#elif defined(LITEJPEG_HAS_X86_SIMD)
        for (int qy = 0; qy < 2; ++qy) {
            for (int qx = 0; qx < 2; ++qx) {
                __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + static_cast<ptrdiff_t>(qy * 4 + 0) * src_row_step + qx * 16));
                __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + static_cast<ptrdiff_t>(qy * 4 + 1) * src_row_step + qx * 16));
                __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + static_cast<ptrdiff_t>(qy * 4 + 2) * src_row_step + qx * 16));
                __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + static_cast<ptrdiff_t>(qy * 4 + 3) * src_row_step + qx * 16));
                transpose_4x4_u32_sse(r0, r1, r2, r3);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<ptrdiff_t>(qx * 4 + 0) * dst_row_step + qy * 16), r0);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<ptrdiff_t>(qx * 4 + 1) * dst_row_step + qy * 16), r1);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<ptrdiff_t>(qx * 4 + 2) * dst_row_step + qy * 16), r2);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<ptrdiff_t>(qx * 4 + 3) * dst_row_step + qy * 16), r3);
            }
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        for (int qy = 0; qy < 2; ++qy) {
            for (int qx = 0; qx < 2; ++qx) {
                uint32x4_t r0 = vld1q_u32(reinterpret_cast<const uint32_t*>(src + static_cast<ptrdiff_t>(qy * 4 + 0) * src_row_step + qx * 16));
                uint32x4_t r1 = vld1q_u32(reinterpret_cast<const uint32_t*>(src + static_cast<ptrdiff_t>(qy * 4 + 1) * src_row_step + qx * 16));
                uint32x4_t r2 = vld1q_u32(reinterpret_cast<const uint32_t*>(src + static_cast<ptrdiff_t>(qy * 4 + 2) * src_row_step + qx * 16));
                uint32x4_t r3 = vld1q_u32(reinterpret_cast<const uint32_t*>(src + static_cast<ptrdiff_t>(qy * 4 + 3) * src_row_step + qx * 16));
                transpose_4x4_u32_neon(r0, r1, r2, r3);
                vst1q_u32(reinterpret_cast<uint32_t*>(dst + static_cast<ptrdiff_t>(qx * 4 + 0) * dst_row_step + qy * 16), r0);
                vst1q_u32(reinterpret_cast<uint32_t*>(dst + static_cast<ptrdiff_t>(qx * 4 + 1) * dst_row_step + qy * 16), r1);
                vst1q_u32(reinterpret_cast<uint32_t*>(dst + static_cast<ptrdiff_t>(qx * 4 + 2) * dst_row_step + qy * 16), r2);
                vst1q_u32(reinterpret_cast<uint32_t*>(dst + static_cast<ptrdiff_t>(qx * 4 + 3) * dst_row_step + qy * 16), r3);
            }
        }
#endif
        return;
    }

    if (bpp == 3u) {
#if defined(LITEJPEG_HAS_X86_SIMD)
        const __m128i m_unp = _mm_setr_epi8(0,1,2,-1, 3,4,5,-1, 6,7,8,-1, 9,10,11,-1);
        const __m128i m_p0  = _mm_setr_epi8(0,1,2, 4,5,6, 8,9,10, 12,13,14, -1,-1,-1,-1);
        const __m128i m_p1a = _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 0,1,2, 4);
        const __m128i m_p1b = _mm_setr_epi8(5,6, 8,9,10, 12,13,14, -1,-1,-1,-1,-1,-1,-1,-1);
        auto pack24 = [&](__m128i rlo, __m128i rhi, uint8_t* d) noexcept {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d),
                             _mm_or_si128(_mm_shuffle_epi8(rlo, m_p0), _mm_shuffle_epi8(rhi, m_p1a)));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(d + 16), _mm_shuffle_epi8(rhi, m_p1b));
        };
#if defined(__AVX2__)
        __m256i mat[8];
        for (int i = 0; i < 8; ++i) {
            const uint8_t* s = src + static_cast<ptrdiff_t>(i) * src_row_step;
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
            const __m128i v1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 16));
            const __m128i p03 = _mm_shuffle_epi8(v0, m_unp);
            const __m128i p47 = _mm_shuffle_epi8(_mm_alignr_epi8(v1, v0, 12), m_unp);
            mat[i] = _mm256_inserti128_si256(_mm256_castsi128_si256(p03), p47, 1);
        }
        transpose_8x8_u32_avx2(mat);
        for (int i = 0; i < 8; ++i) {
            pack24(_mm256_castsi256_si128(mat[i]), _mm256_extracti128_si256(mat[i], 1),
                   dst + static_cast<ptrdiff_t>(i) * dst_row_step);
        }
#else
        __m128i lo[8], hi[8];
        for (int i = 0; i < 8; ++i) {
            const uint8_t* s = src + static_cast<ptrdiff_t>(i) * src_row_step;
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
            const __m128i v1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 16));
            lo[i] = _mm_shuffle_epi8(v0, m_unp);
            hi[i] = _mm_shuffle_epi8(_mm_alignr_epi8(v1, v0, 12), m_unp);
        }
        transpose_4x4_u32_sse(lo[0], lo[1], lo[2], lo[3]);
        transpose_4x4_u32_sse(hi[0], hi[1], hi[2], hi[3]);
        transpose_4x4_u32_sse(lo[4], lo[5], lo[6], lo[7]);
        transpose_4x4_u32_sse(hi[4], hi[5], hi[6], hi[7]);
        for (int i = 0; i < 4; ++i) {
            pack24(lo[i],     lo[4 + i], dst + static_cast<ptrdiff_t>(i) * dst_row_step);
            pack24(hi[i],     hi[4 + i], dst + static_cast<ptrdiff_t>(4 + i) * dst_row_step);
        }
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
        uint8x8_t ch0[8], ch1[8], ch2[8];
        for (int r = 0; r < 8; ++r) {
            const uint8x8x3_t p = vld3_u8(src + static_cast<ptrdiff_t>(r) * src_row_step);
            ch0[r] = p.val[0]; ch1[r] = p.val[1]; ch2[r] = p.val[2];
        }
        transpose_8x8_u8_neon(ch0);
        transpose_8x8_u8_neon(ch1);
        transpose_8x8_u8_neon(ch2);
        for (int r = 0; r < 8; ++r) {
            const uint8x8x3_t p{{ch0[r], ch1[r], ch2[r]}};
            vst3_u8(dst + static_cast<ptrdiff_t>(r) * dst_row_step, p);
        }
#endif
        return;
    }

    if (bpp == 6u) {
#if defined(LITEJPEG_HAS_X86_SIMD)
        const __m128i m_unp = _mm_setr_epi8(0,1,2,3,4,5,-1,-1, 6,7,8,9,10,11,-1,-1);
        const __m128i m_p0a = _mm_setr_epi8(0,1,2,3,4,5, 8,9,10,11,12,13, -1,-1,-1,-1);
        const __m128i m_p0b = _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 0,1,2,3);
        const __m128i m_p1a = _mm_setr_epi8(4,5, 8,9,10,11,12,13, -1,-1,-1,-1,-1,-1,-1,-1);
        const __m128i m_p1b = _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1, 0,1,2,3,4,5, 8,9);
        const __m128i m_p2a = _mm_setr_epi8(10,11,12,13, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
        const __m128i m_p2b = _mm_setr_epi8(-1,-1,-1,-1, 0,1,2,3,4,5, 8,9,10,11,12,13);
        __m128i q[4][8];
        for (int r = 0; r < 8; ++r) {
            const uint8_t* s = src + static_cast<ptrdiff_t>(r) * src_row_step;
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16));
            const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32));
            q[0][r] = _mm_shuffle_epi8(v0, m_unp);
            q[1][r] = _mm_shuffle_epi8(_mm_alignr_epi8(v1, v0, 12), m_unp);
            q[2][r] = _mm_shuffle_epi8(_mm_alignr_epi8(v2, v1, 8), m_unp);
            q[3][r] = _mm_shuffle_epi8(_mm_srli_si128(v2, 4), m_unp);
        }
        for (int k = 0; k < 4; ++k) {
            __m128i ev[4], od[4];
            for (int g = 0; g < 4; ++g) {
                ev[g] = _mm_unpacklo_epi64(q[k][2 * g], q[k][2 * g + 1]);
                od[g] = _mm_unpackhi_epi64(q[k][2 * g], q[k][2 * g + 1]);
            }
            auto store48 = [&](const __m128i p[4], uint8_t* d) noexcept {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d),
                                 _mm_or_si128(_mm_shuffle_epi8(p[0], m_p0a), _mm_shuffle_epi8(p[1], m_p0b)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 16),
                                 _mm_or_si128(_mm_shuffle_epi8(p[1], m_p1a), _mm_shuffle_epi8(p[2], m_p1b)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 32),
                                 _mm_or_si128(_mm_shuffle_epi8(p[2], m_p2a), _mm_shuffle_epi8(p[3], m_p2b)));
            };
            store48(ev, dst + static_cast<ptrdiff_t>(2 * k + 0) * dst_row_step);
            store48(od, dst + static_cast<ptrdiff_t>(2 * k + 1) * dst_row_step);
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        uint16x8_t ch0[8], ch1[8], ch2[8];
        for (int r = 0; r < 8; ++r) {
            const uint16x8x3_t p = vld3q_u16(
                reinterpret_cast<const uint16_t*>(src + static_cast<ptrdiff_t>(r) * src_row_step));
            ch0[r] = p.val[0]; ch1[r] = p.val[1]; ch2[r] = p.val[2];
        }
        transpose_8x8_u16_neon(ch0);
        transpose_8x8_u16_neon(ch1);
        transpose_8x8_u16_neon(ch2);
        for (int r = 0; r < 8; ++r) {
            const uint16x8x3_t p{{ch0[r], ch1[r], ch2[r]}};
            vst3q_u16(reinterpret_cast<uint16_t*>(dst + static_cast<ptrdiff_t>(r) * dst_row_step), p);
        }
#endif
    }
}

inline void orient_transpose_16x16_u8_simd(const uint8_t* LJ_RESTRICT src, ptrdiff_t src_row_step,
                                           uint8_t* LJ_RESTRICT dst, ptrdiff_t dst_row_step) noexcept {
#if defined(LITEJPEG_HAS_X86_SIMD)
    __m128i a[16];
    for (int k = 0; k < 8; ++k) {
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + static_cast<ptrdiff_t>(2 * k) * src_row_step));
        const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + static_cast<ptrdiff_t>(2 * k + 1) * src_row_step));
        a[2 * k + 0] = _mm_unpacklo_epi8(r0, r1);
        a[2 * k + 1] = _mm_unpackhi_epi8(r0, r1);
    }
    __m128i b[16];
    for (int g = 0; g < 4; ++g) {
        const int o = 4 * g;
        b[o + 0] = _mm_unpacklo_epi16(a[o + 0], a[o + 2]);
        b[o + 1] = _mm_unpackhi_epi16(a[o + 0], a[o + 2]);
        b[o + 2] = _mm_unpacklo_epi16(a[o + 1], a[o + 3]);
        b[o + 3] = _mm_unpackhi_epi16(a[o + 1], a[o + 3]);
    }
    __m128i c[16];
    for (int h = 0; h < 2; ++h) {
        const int o = 8 * h;
        for (int q = 0; q < 4; ++q) {
            c[o + 2 * q + 0] = _mm_unpacklo_epi32(b[o + q], b[o + 4 + q]);
            c[o + 2 * q + 1] = _mm_unpackhi_epi32(b[o + q], b[o + 4 + q]);
        }
    }
    for (int p = 0; p < 8; ++p) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<ptrdiff_t>(2 * p + 0) * dst_row_step),
                         _mm_unpacklo_epi64(c[p], c[8 + p]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<ptrdiff_t>(2 * p + 1) * dst_row_step),
                         _mm_unpackhi_epi64(c[p], c[8 + p]));
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    uint8x16_t a[16];
    for (int k = 0; k < 8; ++k) {
        const uint8x16_t r0 = vld1q_u8(src + static_cast<ptrdiff_t>(2 * k) * src_row_step);
        const uint8x16_t r1 = vld1q_u8(src + static_cast<ptrdiff_t>(2 * k + 1) * src_row_step);
        a[2 * k + 0] = vzip1q_u8(r0, r1);
        a[2 * k + 1] = vzip2q_u8(r0, r1);
    }
    uint16x8_t b[16];
    for (int g = 0; g < 4; ++g) {
        const int o = 4 * g;
        const uint16x8_t a0 = vreinterpretq_u16_u8(a[o + 0]), a1 = vreinterpretq_u16_u8(a[o + 1]);
        const uint16x8_t a2 = vreinterpretq_u16_u8(a[o + 2]), a3 = vreinterpretq_u16_u8(a[o + 3]);
        b[o + 0] = vzip1q_u16(a0, a2); b[o + 1] = vzip2q_u16(a0, a2);
        b[o + 2] = vzip1q_u16(a1, a3); b[o + 3] = vzip2q_u16(a1, a3);
    }
    uint32x4_t c[16];
    for (int h = 0; h < 2; ++h) {
        const int o = 8 * h;
        for (int q = 0; q < 4; ++q) {
            const uint32x4_t b0 = vreinterpretq_u32_u16(b[o + q]), b1 = vreinterpretq_u32_u16(b[o + 4 + q]);
            c[o + 2 * q + 0] = vzip1q_u32(b0, b1);
            c[o + 2 * q + 1] = vzip2q_u32(b0, b1);
        }
    }
    for (int p = 0; p < 8; ++p) {
        const uint64x2_t c0 = vreinterpretq_u64_u32(c[p]), c1 = vreinterpretq_u64_u32(c[8 + p]);
        vst1q_u8(dst + static_cast<ptrdiff_t>(2 * p + 0) * dst_row_step, vreinterpretq_u8_u64(vzip1q_u64(c0, c1)));
        vst1q_u8(dst + static_cast<ptrdiff_t>(2 * p + 1) * dst_row_step, vreinterpretq_u8_u64(vzip2q_u64(c0, c1)));
    }
#else
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; ++c) {
            dst[static_cast<ptrdiff_t>(c) * dst_row_step + r] =
                src[static_cast<ptrdiff_t>(r) * src_row_step + c];
        }
    }
#endif
}

// -----------------------------------------------------------------------------
// 13. Lossless (SOF3) Precision-Scaled RGB / Gray Row Packing
// -----------------------------------------------------------------------------
inline void lossless_pack_gray_u16_simd(const uint16_t* LJ_RESTRICT src, uint8_t* LJ_RESTRICT dst,
                                        uint32_t width, uint8_t precision, bool out16) noexcept {
    if (width == 0u) return;
    if (precision != 8u && precision != 12u && precision != 16u) {
        const uint32_t max_val = (1u << precision) - 1u;
        for (uint32_t x = 0u; x < width; ++x) {
            const uint32_t v = src[x];
            if (out16) {
                const uint16_t v16 = static_cast<uint16_t>((uint64_t{v} * 65535u + max_val / 2u) / max_val);
                std::memcpy(dst + static_cast<size_t>(x) * 2u, &v16, 2u);
            } else {
                dst[x] = (precision > 8u) ? static_cast<uint8_t>(v >> (precision - 8u))
                                          : static_cast<uint8_t>((v * 255u + max_val / 2u) / max_val);
            }
        }
        return;
    }

    if (out16 && precision == 16u) {
        std::memcpy(dst, src, static_cast<size_t>(width) * 2u);
        return;
    }

    uint32_t x = 0u;
    if (out16) {
#if defined(__AVX512BW__)
        if (precision == 12u) {
            for (; x + 32u <= width; x += 32u) {
                const __m512i v = _mm512_loadu_si512(src + x);
                _mm512_storeu_si512(dst + static_cast<size_t>(x) * 2u,
                                    _mm512_or_si512(_mm512_slli_epi16(v, 4), _mm512_srli_epi16(v, 8)));
            }
        } else {
            const __m512i v257 = _mm512_set1_epi16(257);
            for (; x + 32u <= width; x += 32u) {
                _mm512_storeu_si512(dst + static_cast<size_t>(x) * 2u,
                                    _mm512_mullo_epi16(_mm512_loadu_si512(src + x), v257));
            }
        }
#endif
#if defined(__AVX2__)
        if (precision == 12u) {
            for (; x + 16u <= width; x += 16u) {
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + x));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + static_cast<size_t>(x) * 2u),
                                    _mm256_or_si256(_mm256_slli_epi16(v, 4), _mm256_srli_epi16(v, 8)));
            }
        } else {
            const __m256i v257 = _mm256_set1_epi16(257);
            for (; x + 16u <= width; x += 16u) {
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + x));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + static_cast<size_t>(x) * 2u),
                                    _mm256_mullo_epi16(v, v257));
            }
        }
#elif defined(LITEJPEG_HAS_X86_SIMD)
        const __m128i v257 = _mm_set1_epi16(257);
        for (; x + 8u <= width; x += 8u) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + x));
            const __m128i res = (precision == 12u)
                ? _mm_or_si128(_mm_slli_epi16(v, 4), _mm_srli_epi16(v, 8))
                : _mm_mullo_epi16(v, v257);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(x) * 2u), res);
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        for (; x + 8u <= width; x += 8u) {
            const uint16x8_t v = vld1q_u16(src + x);
            const uint16x8_t res = (precision == 12u)
                ? vorrq_u16(vshlq_n_u16(v, 4), vshrq_n_u16(v, 8))
                : vmulq_n_u16(v, 257u);
            vst1q_u16(reinterpret_cast<uint16_t*>(dst + static_cast<size_t>(x) * 2u), res);
        }
#endif
        for (; x < width; ++x) {
            const uint32_t v = src[x];
            const uint16_t v16 = (precision == 12u)
                ? static_cast<uint16_t>((v << 4) | (v >> 8))
                : static_cast<uint16_t>(v * 257u);
            std::memcpy(dst + static_cast<size_t>(x) * 2u, &v16, 2u);
        }
        return;
    }

    // out16 == false (Gray8)
#if defined(__AVX512BW__)
    for (; x + 32u <= width; x += 32u) {
        const __m512i v = _mm512_loadu_si512(src + x);
        const __m512i s = (precision == 8u) ? v : _mm512_srli_epi16(v, precision == 12u ? 4 : 8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + x), _mm512_cvtepi16_epi8(s));
    }
#endif
#if defined(__AVX2__)
    {
        const __m256i mask255 = _mm256_set1_epi16(0x00FF);
        auto prep256 = [&](__m256i v) noexcept {
            if (precision == 8u)  return _mm256_and_si256(v, mask255);
            if (precision == 12u) return _mm256_and_si256(_mm256_srli_epi16(v, 4), mask255);
            return _mm256_srli_epi16(v, 8);
        };
        for (; x + 32u <= width; x += 32u) {
            const __m256i lo = prep256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + x)));
            const __m256i hi = prep256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + x + 16u)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + x),
                                _mm256_permute4x64_epi64(_mm256_packus_epi16(lo, hi), 0xD8));
        }
    }
#elif defined(LITEJPEG_HAS_X86_SIMD)
    {
        const __m128i mask255 = _mm_set1_epi16(0x00FF);
        auto prep128 = [&](__m128i v) noexcept {
            if (precision == 8u)  return _mm_and_si128(v, mask255);
            if (precision == 12u) return _mm_and_si128(_mm_srli_epi16(v, 4), mask255);
            return _mm_srli_epi16(v, 8);
        };
        for (; x + 16u <= width; x += 16u) {
            const __m128i lo = prep128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + x)));
            const __m128i hi = prep128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + x + 8u)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x), _mm_packus_epi16(lo, hi));
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    for (; x + 16u <= width; x += 16u) {
        const uint16x8_t v0 = vld1q_u16(src + x);
        const uint16x8_t v1 = vld1q_u16(src + x + 8u);
        uint8x8_t u0, u1;
        if (precision == 8u) {
            u0 = vmovn_u16(v0); u1 = vmovn_u16(v1);
        } else if (precision == 12u) {
            u0 = vmovn_u16(vshrq_n_u16(v0, 4)); u1 = vmovn_u16(vshrq_n_u16(v1, 4));
        } else {
            u0 = vshrn_n_u16(v0, 8); u1 = vshrn_n_u16(v1, 8);
        }
        vst1q_u8(dst + x, vcombine_u8(u0, u1));
    }
#endif
    const uint8_t shift = static_cast<uint8_t>(precision - 8u);
    for (; x < width; ++x) {
        dst[x] = static_cast<uint8_t>(src[x] >> shift);
    }
}

inline void lossless_pack_rgb_u16_simd(const uint16_t* LJ_RESTRICT r, const uint16_t* LJ_RESTRICT g,
                                       const uint16_t* LJ_RESTRICT b, uint8_t* LJ_RESTRICT dst,
                                       uint32_t width, uint8_t precision, PixelFormat fmt) noexcept {
    if (width == 0u) return;
    if (fmt != PixelFormat::RGB48 && fmt != PixelFormat::RGB24 && fmt != PixelFormat::BGR24 &&
        fmt != PixelFormat::RGBA32 && fmt != PixelFormat::BGRA32) {
        return;
    }
    const uint32_t bpp = packed_fmt_bpp(fmt);
    uint32_t x = 0u;

    if (precision == 8u || precision == 12u || precision == 16u) {
        if (fmt == PixelFormat::RGB48) {
#if defined(__AVX512BW__)
            {
                const __m256i v257 = _mm256_set1_epi16(257);
                auto sc16_256 = [&](const uint16_t* p, uint32_t off) noexcept {
                    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + off));
                    if (precision == 16u) return v;
                    if (precision == 12u) return _mm256_or_si256(_mm256_slli_epi16(v, 4), _mm256_srli_epi16(v, 8));
                    return _mm256_mullo_epi16(v, v257);
                };
                for (; x + 16u <= width; x += 16u) {
                    store_16px_rgb48_avx512(sc16_256(r, x), sc16_256(g, x), sc16_256(b, x),
                                            dst + static_cast<size_t>(x) * 6u);
                }
            }
#endif
#if defined(LITEJPEG_HAS_X86_SIMD)
            {
                const __m128i v257 = _mm_set1_epi16(257);
                auto sc16_128 = [&](const uint16_t* p, uint32_t off) noexcept {
                    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + off));
                    if (precision == 16u) return v;
                    if (precision == 12u) return _mm_or_si128(_mm_slli_epi16(v, 4), _mm_srli_epi16(v, 8));
                    return _mm_mullo_epi16(v, v257);
                };
                for (; x + 8u <= width; x += 8u) {
                    store_8px_rgb48_sse(sc16_128(r, x), sc16_128(g, x), sc16_128(b, x),
                                        dst + static_cast<size_t>(x) * 6u);
                }
            }
#elif defined(__aarch64__) || defined(_M_ARM64)
            auto sc16_neon = [&](const uint16_t* p, uint32_t off) noexcept {
                const uint16x8_t v = vld1q_u16(p + off);
                if (precision == 16u) return v;
                if (precision == 12u) return vorrq_u16(vshlq_n_u16(v, 4), vshrq_n_u16(v, 8));
                return vmulq_n_u16(v, 257u);
            };
            for (; x + 8u <= width; x += 8u) {
                const uint16x8x3_t p{{sc16_neon(r, x), sc16_neon(g, x), sc16_neon(b, x)}};
                vst3q_u16(reinterpret_cast<uint16_t*>(dst + static_cast<size_t>(x) * 6u), p);
            }
#endif
        } else {
#if defined(__AVX2__)
            {
                const __m256i mask255 = _mm256_set1_epi16(0x00FF);
                auto ld32_u8 = [&](const uint16_t* p, uint32_t off) noexcept {
                    auto prep = [&](__m256i v) noexcept {
                        if (precision == 8u)  return _mm256_and_si256(v, mask255);
                        if (precision == 12u) return _mm256_and_si256(_mm256_srli_epi16(v, 4), mask255);
                        return _mm256_srli_epi16(v, 8);
                    };
                    const __m256i lo = prep(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + off)));
                    const __m256i hi = prep(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + off + 16u)));
                    return _mm256_permute4x64_epi64(_mm256_packus_epi16(lo, hi), 0xD8);
                };
                for (; x + 32u <= width; x += 32u) {
                    store_32px_rgb_bytes_avx2(ld32_u8(r, x), ld32_u8(g, x), ld32_u8(b, x),
                                              dst + static_cast<size_t>(x) * bpp, fmt);
                }
            }
#endif
#if defined(LITEJPEG_HAS_X86_SIMD)
            {
                const __m128i mask255 = _mm_set1_epi16(0x00FF);
                auto ld16_u8 = [&](const uint16_t* p, uint32_t off) noexcept {
                    auto prep = [&](__m128i v) noexcept {
                        if (precision == 8u)  return _mm_and_si128(v, mask255);
                        if (precision == 12u) return _mm_and_si128(_mm_srli_epi16(v, 4), mask255);
                        return _mm_srli_epi16(v, 8);
                    };
                    const __m128i lo = prep(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + off)));
                    const __m128i hi = prep(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + off + 8u)));
                    return _mm_packus_epi16(lo, hi);
                };
                for (; x + 16u <= width; x += 16u) {
                    store_16px_rgb_bytes_sse41(ld16_u8(r, x), ld16_u8(g, x), ld16_u8(b, x),
                                               dst + static_cast<size_t>(x) * bpp, fmt);
                }
            }
#elif defined(__aarch64__) || defined(_M_ARM64)
            auto ld16_u8 = [&](const uint16_t* p, uint32_t off) noexcept {
                const uint16x8_t v0 = vld1q_u16(p + off);
                const uint16x8_t v1 = vld1q_u16(p + off + 8u);
                if (precision == 8u) return vcombine_u8(vmovn_u16(v0), vmovn_u16(v1));
                if (precision == 12u) return vcombine_u8(vmovn_u16(vshrq_n_u16(v0, 4)), vmovn_u16(vshrq_n_u16(v1, 4)));
                return vcombine_u8(vshrn_n_u16(v0, 8), vshrn_n_u16(v1, 8));
            };
            for (; x + 16u <= width; x += 16u) {
                store_16px_rgb_bytes_neon(ld16_u8(r, x), ld16_u8(g, x), ld16_u8(b, x),
                                          dst + static_cast<size_t>(x) * bpp, fmt);
            }
#endif
        }
    }

    const uint32_t max_val = (1u << precision) - 1u;
    auto to_u16 = [&](uint32_t v) noexcept -> uint16_t {
        if (precision == 16u) return static_cast<uint16_t>(v);
        if (precision == 12u) return static_cast<uint16_t>((v << 4) | (v >> 8));
        if (precision == 8u)  return static_cast<uint16_t>(v * 257u);
        return static_cast<uint16_t>((uint64_t{v} * 65535u + max_val / 2u) / max_val);
    };
    auto to_u8 = [&](uint32_t v) noexcept -> uint8_t {
        if (precision == 8u) return static_cast<uint8_t>(v);
        if (precision > 8u)  return static_cast<uint8_t>(v >> (precision - 8u));
        return static_cast<uint8_t>((v * 255u + max_val / 2u) / max_val);
    };
    for (; x < width; ++x) {
        uint8_t* dp = dst + static_cast<size_t>(x) * bpp;
        const uint32_t rv = r[x], gv = g[x], bv = b[x];
        switch (fmt) {
            case PixelFormat::RGB48: {
                const uint16_t out16[3]{to_u16(rv), to_u16(gv), to_u16(bv)};
                std::memcpy(dp, out16, 6u);
                break;
            }
            case PixelFormat::RGB24:
                dp[0] = to_u8(rv); dp[1] = to_u8(gv); dp[2] = to_u8(bv);
                break;
            case PixelFormat::BGR24:
                dp[0] = to_u8(bv); dp[1] = to_u8(gv); dp[2] = to_u8(rv);
                break;
            case PixelFormat::RGBA32:
                dp[0] = to_u8(rv); dp[1] = to_u8(gv); dp[2] = to_u8(bv); dp[3] = 255u;
                break;
            case PixelFormat::BGRA32:
                dp[0] = to_u8(bv); dp[1] = to_u8(gv); dp[2] = to_u8(rv); dp[3] = 255u;
                break;
            case PixelFormat::Gray8:
            case PixelFormat::Gray16:
            case PixelFormat::CMYK32:
            case PixelFormat::PlanarYCbCr8:
            case PixelFormat::NV12:
            case PixelFormat::NV21:
                break;
        }
    }
}

struct SimdRowOps {
    static constexpr auto upsample_h1v2_fancy_u8 = upsample_h1v2_fancy_row_u8_simd;
    static constexpr auto upsample_h2v1_fancy_u8 = upsample_h2v1_fancy_row_u8_simd;
    static constexpr auto upsample_h2v2_fancy_u8 = upsample_h2v2_fancy_row_u8_simd;
    static constexpr auto upsample_box_u8        = upsample_box_row_u8_simd;
    static constexpr auto ycbcr_u8_to_packed     = ycbcr_u8_to_packed_row_simd;
    static constexpr auto rgb_to_packed          = rgb_to_packed_row_simd;
    static constexpr auto cmyk_to_packed         = cmyk_to_packed_row_simd;
    static constexpr auto nv12_chroma            = nv12_chroma_row_simd;
    static constexpr auto nv12_chroma_i8         = nv12_chroma_i8_row_simd;
    static constexpr auto expand_u8_to_u16       = expand_u8_to_u16_simd;
    static constexpr auto idct_1x1_u12_row       = idct_u12_row_simd<1u>;
    static constexpr auto idct_2x2_u12_row       = idct_u12_row_simd<2u>;
    static constexpr auto idct_4x4_u12_row       = idct_u12_row_simd<4u>;
    static constexpr auto idct_8x8_u12_row       = idct_u12_row_simd<8u>;
    static constexpr auto upsample_h1v2_fancy_u16 = upsample_h1v2_fancy_row_u16_simd;
    static constexpr auto upsample_h2v1_fancy_u16 = upsample_h2v1_fancy_row_u16_simd;
    static constexpr auto upsample_h2v2_fancy_u16 = upsample_h2v2_fancy_row_u16_simd;
    static constexpr auto upsample_box_u16       = upsample_box_row_u16_simd;
    static constexpr auto ycbcr12_to_packed      = ycbcr12_to_packed_row_simd;
    static constexpr auto rgb12_to_packed        = rgb12_to_packed_row_simd;
    static constexpr auto expand_u12_to_u16_row  = expand_u12_to_u16_row_simd;
    static constexpr auto shrink_u12_to_u8_row   = shrink_u12_to_u8_row_simd;
    static constexpr auto orient_reverse_row     = orient_reverse_row_simd;
    static constexpr auto orient_transpose_8x8   = orient_transpose_8x8_simd;
    static constexpr auto orient_transpose_16x16_u8 = orient_transpose_16x16_u8_simd;
    static constexpr auto lossless_pack_rgb_u16  = lossless_pack_rgb_u16_simd;
    static constexpr auto lossless_pack_gray_u16 = lossless_pack_gray_u16_simd;
};

} // namespace
} // namespace litejpeg::kernels::common
