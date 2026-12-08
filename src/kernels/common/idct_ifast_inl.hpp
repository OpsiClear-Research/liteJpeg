// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "entropy/fast_huffman_types.hpp"
#include "kernels/scalar/scalar_kernels.hpp"
#include "platform/compiler.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#elif defined(LITEJPEG_HAS_X86_SIMD)
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#else
#include <smmintrin.h>
#endif
#endif

namespace litejpeg::kernels::common {
namespace {

inline constexpr uint16_t kAanWeights[64] = {
    16384, 22725, 21407, 19266, 16384, 12873, 8867, 4520,
    22725, 31521, 29692, 26722, 22725, 17855, 12299, 6270,
    21407, 29692, 27969, 25172, 21407, 16819, 11585, 5906,
    19266, 26722, 25172, 22654, 19266, 15137, 10426, 5315,
    16384, 22725, 21407, 19266, 16384, 12873, 8867, 4520,
    12873, 17855, 16819, 15137, 12873, 10114, 6967, 3552,
    8867, 12299, 11585, 10426, 8867, 6967, 4799, 2446,
    4520, 6270, 5906, 5315, 4520, 3552, 2446, 1247
};

// Keep intermediate products (max coeff magnitude <= 1,000,000 * 1892 < 2^31) strictly within int32_t.
inline constexpr int32_t kAanSafeLimit = 1000000;

inline bool precompute_aan_multipliers(const uint16_t* quant, int32_t out_mult[64]) noexcept {
    for (unsigned i = 0; i < 64u; ++i) {
        const uint32_t m = (uint32_t{quant[i]} * kAanWeights[i] + 2048u) >> 12;
        if (m > 16384u) return false;
        out_mult[i] = static_cast<int32_t>(m);
    }
    return true;
}

inline bool is_ifast_dc_only(const int16_t* coeff) noexcept {
    uint16_t ac = 0;
    for (unsigned i = 0; i < 32u; ++i) {
        ac |= static_cast<uint16_t>(coeff[1u + i] | coeff[32u + i]);
    }
    return ac == 0;
}

template <typename SampleT>
inline void fill_ifast_dc_block(int16_t dc_coeff, int32_t dc_mult, SampleT* out, size_t stride) noexcept {
    int32_t val = (static_cast<int32_t>(dc_coeff) * dc_mult) >> 5;
    if (val < -128) val = -128;
    else if (val > 127) val = 127;
    const uint8_t byte_val = static_cast<uint8_t>(val + (std::is_unsigned_v<SampleT> ? 128 : 0));
    for (unsigned r = 0; r < 8u; ++r) {
        std::memset(out + static_cast<size_t>(r) * stride, byte_val, 8u);
    }
}

template <typename SampleT>
inline void call_scalar_ifast(const int16_t* coeffs, const uint16_t* quant, SampleT* out, size_t stride) noexcept {
    if constexpr (std::is_unsigned_v<SampleT>) {
        scalar::idct_block_ifast_u8(coeffs, quant, out, stride, 8u);
    } else {
        scalar::idct_block_ifast_i8(coeffs, quant, out, stride, 8u);
    }
}

template <typename Ops, typename Vec>
LJ_FORCE_INLINE void aan_inverse_vec(const Vec (&f)[8], Vec (&o)[8]) noexcept {
    const Vec dc_sum   = Ops::add(f[0], f[4]);
    const Vec dc_diff  = Ops::sub(f[0], f[4]);
    const Vec even_sum = Ops::add(f[2], f[6]);
    const Vec even_rot = Ops::sub(Ops::srai8(Ops::mul_c(Ops::sub(f[2], f[6]), 362)), even_sum);
    const Vec e0 = Ops::add(dc_sum, even_sum);
    const Vec e1 = Ops::add(dc_diff, even_rot);
    const Vec e2 = Ops::sub(dc_diff, even_rot);
    const Vec e3 = Ops::sub(dc_sum, even_sum);

    const Vec inner = Ops::add(f[3], f[5]);
    const Vec outer = Ops::add(f[1], f[7]);
    const Vec delta = Ops::sub(f[5], f[3]);
    const Vec edge  = Ops::sub(f[1], f[7]);
    const Vec rotation = Ops::srai8(Ops::mul_c(Ops::add(delta, edge), 473));
    const Vec odd0 = Ops::add(inner, outer);
    const Vec odd1 = Ops::sub(Ops::add(rotation, Ops::srai8(Ops::mul_c(delta, -669))), odd0);
    const Vec odd2 = Ops::sub(Ops::srai8(Ops::mul_c(Ops::sub(outer, inner), 362)), odd1);
    const Vec odd3 = Ops::add(Ops::sub(Ops::srai8(Ops::mul_c(edge, 277)), rotation), odd2);

    o[0] = Ops::add(e0, odd0);
    o[7] = Ops::sub(e0, odd0);
    o[1] = Ops::add(e1, odd1);
    o[6] = Ops::sub(e1, odd1);
    o[2] = Ops::add(e2, odd2);
    o[5] = Ops::sub(e2, odd2);
    o[3] = Ops::sub(e3, odd3);
    o[4] = Ops::add(e3, odd3);
}

#if (defined(LITEJPEG_HAS_X86_SIMD) && !defined(__AVX2__)) || defined(__aarch64__) || defined(_M_ARM64) || defined(__wasm_simd128__)

struct AanFourLaneOps {
#if defined(__aarch64__) || defined(_M_ARM64)
    using Vec = int32x4_t;
    static LJ_FORCE_INLINE Vec zero() noexcept { return vdupq_n_s32(0); }
    static LJ_FORCE_INLINE Vec add(Vec a, Vec b) noexcept { return vaddq_s32(a, b); }
    static LJ_FORCE_INLINE Vec sub(Vec a, Vec b) noexcept { return vsubq_s32(a, b); }
    static LJ_FORCE_INLINE Vec mul_c(Vec a, int32_t k) noexcept { return vmulq_n_s32(a, k); }
    static LJ_FORCE_INLINE Vec srai8(Vec a) noexcept { return vshrq_n_s32(a, 8); }
    static LJ_FORCE_INLINE Vec srai5(Vec a) noexcept { return vshrq_n_s32(a, 5); }
    static LJ_FORCE_INLINE Vec max_abs(Vec acc, Vec v) noexcept { return vmaxq_s32(acc, vabsq_s32(v)); }
    static LJ_FORCE_INLINE bool exceeds_limit(Vec acc) noexcept { return vmaxvq_s32(acc) > kAanSafeLimit; }
    static LJ_FORCE_INLINE Vec load_mul(const int16_t* c, const int32_t* m) noexcept {
        return vmulq_s32(vmovl_s16(vld1_s16(c)), vld1q_s32(m));
    }
    static LJ_FORCE_INLINE void transpose4x4(Vec* v) noexcept {
        const auto ab = vtrnq_s32(v[0], v[1]);
        const auto cd = vtrnq_s32(v[2], v[3]);
        v[0] = vcombine_s32(vget_low_s32(ab.val[0]), vget_low_s32(cd.val[0]));
        v[1] = vcombine_s32(vget_low_s32(ab.val[1]), vget_low_s32(cd.val[1]));
        v[2] = vcombine_s32(vget_high_s32(ab.val[0]), vget_high_s32(cd.val[0]));
        v[3] = vcombine_s32(vget_high_s32(ab.val[1]), vget_high_s32(cd.val[1]));
    }
    template <typename SampleT>
    static LJ_FORCE_INLINE uint32_t pack4(Vec a) noexcept {
        if constexpr (std::is_unsigned_v<SampleT>) {
            const int16x4_t s16 = vqmovn_s32(vaddq_s32(a, vdupq_n_s32(128)));
            const uint8x8_t u8  = vqmovun_s16(vcombine_s16(s16, vdup_n_s16(0)));
            return vget_lane_u32(vreinterpret_u32_u8(u8), 0);
        } else {
            const int16x4_t s16 = vqmovn_s32(a);
            const int8x8_t  i8  = vqmovn_s16(vcombine_s16(s16, vdup_n_s16(0)));
            return vget_lane_u32(vreinterpret_u32_s8(i8), 0);
        }
    }
#elif defined(__wasm_simd128__)
    using Vec = v128_t;
    static LJ_FORCE_INLINE Vec zero() noexcept { return wasm_i32x4_splat(0); }
    static LJ_FORCE_INLINE Vec add(Vec a, Vec b) noexcept { return wasm_i32x4_add(a, b); }
    static LJ_FORCE_INLINE Vec sub(Vec a, Vec b) noexcept { return wasm_i32x4_sub(a, b); }
    static LJ_FORCE_INLINE Vec mul_c(Vec a, int32_t k) noexcept { return wasm_i32x4_mul(a, wasm_i32x4_splat(k)); }
    static LJ_FORCE_INLINE Vec srai8(Vec a) noexcept { return wasm_i32x4_shr(a, 8); }
    static LJ_FORCE_INLINE Vec srai5(Vec a) noexcept { return wasm_i32x4_shr(a, 5); }
    static LJ_FORCE_INLINE Vec max_abs(Vec acc, Vec v) noexcept { return wasm_i32x4_max(acc, wasm_i32x4_abs(v)); }
    static LJ_FORCE_INLINE bool exceeds_limit(Vec acc) noexcept {
        return wasm_v128_any_true(wasm_i32x4_gt(acc, wasm_i32x4_splat(kAanSafeLimit)));
    }
    static LJ_FORCE_INLINE Vec load_mul(const int16_t* c, const int32_t* m) noexcept {
        return wasm_i32x4_mul(wasm_i32x4_load16x4(c), wasm_v128_load(m));
    }
    static LJ_FORCE_INLINE void transpose4x4(Vec* v) noexcept {
        const Vec ab = wasm_i32x4_shuffle(v[0], v[1], 0, 4, 1, 5);
        const Vec cd = wasm_i32x4_shuffle(v[2], v[3], 0, 4, 1, 5);
        const Vec ef = wasm_i32x4_shuffle(v[0], v[1], 2, 6, 3, 7);
        const Vec gh = wasm_i32x4_shuffle(v[2], v[3], 2, 6, 3, 7);
        v[0] = wasm_i64x2_shuffle(ab, cd, 0, 2);
        v[1] = wasm_i64x2_shuffle(ab, cd, 1, 3);
        v[2] = wasm_i64x2_shuffle(ef, gh, 0, 2);
        v[3] = wasm_i64x2_shuffle(ef, gh, 1, 3);
    }
    template <typename SampleT>
    static LJ_FORCE_INLINE uint32_t pack4(Vec a) noexcept {
        if constexpr (std::is_unsigned_v<SampleT>) {
            const Vec s16 = wasm_i16x8_narrow_i32x4(wasm_i32x4_add(a, wasm_i32x4_splat(128)), zero());
            return wasm_u32x4_extract_lane(wasm_u8x16_narrow_i16x8(s16, s16), 0);
        } else {
            const Vec s16 = wasm_i16x8_narrow_i32x4(a, a);
            return wasm_u32x4_extract_lane(wasm_i8x16_narrow_i16x8(s16, s16), 0);
        }
    }
#else
    using Vec = __m128i;
    static LJ_FORCE_INLINE Vec zero() noexcept { return _mm_setzero_si128(); }
    static LJ_FORCE_INLINE Vec add(Vec a, Vec b) noexcept { return _mm_add_epi32(a, b); }
    static LJ_FORCE_INLINE Vec sub(Vec a, Vec b) noexcept { return _mm_sub_epi32(a, b); }
    static LJ_FORCE_INLINE Vec mul_c(Vec a, int32_t k) noexcept { return _mm_mullo_epi32(a, _mm_set1_epi32(k)); }
    static LJ_FORCE_INLINE Vec srai8(Vec a) noexcept { return _mm_srai_epi32(a, 8); }
    static LJ_FORCE_INLINE Vec srai5(Vec a) noexcept { return _mm_srai_epi32(a, 5); }
    static LJ_FORCE_INLINE Vec max_abs(Vec acc, Vec v) noexcept { return _mm_max_epi32(acc, _mm_abs_epi32(v)); }
    static LJ_FORCE_INLINE bool exceeds_limit(Vec acc) noexcept {
        return _mm_movemask_epi8(_mm_cmpgt_epi32(acc, _mm_set1_epi32(kAanSafeLimit))) != 0;
    }
    static LJ_FORCE_INLINE Vec load_mul(const int16_t* c, const int32_t* m) noexcept {
        const __m128i ci = _mm_cvtepi16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c)));
        const __m128i mi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(m));
        return _mm_mullo_epi32(ci, mi);
    }
    static LJ_FORCE_INLINE void transpose4x4(Vec* v) noexcept {
        const Vec ab = _mm_unpacklo_epi32(v[0], v[1]);
        const Vec cd = _mm_unpacklo_epi32(v[2], v[3]);
        const Vec ef = _mm_unpackhi_epi32(v[0], v[1]);
        const Vec gh = _mm_unpackhi_epi32(v[2], v[3]);
        v[0] = _mm_unpacklo_epi64(ab, cd);
        v[1] = _mm_unpackhi_epi64(ab, cd);
        v[2] = _mm_unpacklo_epi64(ef, gh);
        v[3] = _mm_unpackhi_epi64(ef, gh);
    }
    template <typename SampleT>
    static LJ_FORCE_INLINE uint32_t pack4(Vec a) noexcept {
        if constexpr (std::is_unsigned_v<SampleT>) {
            const __m128i s16 = _mm_packs_epi32(_mm_add_epi32(a, _mm_set1_epi32(128)), _mm_setzero_si128());
            return static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_packus_epi16(s16, s16)));
        } else {
            const __m128i s16 = _mm_packs_epi32(a, a);
            return static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_packs_epi16(s16, s16)));
        }
    }
#endif
};

template <typename SampleT>
inline void idct_ifast_block_four_lane(const int16_t* coeffs, const int32_t mult[64],
                                       const uint16_t* raw_quant, SampleT* out, size_t stride) noexcept {
    if (is_ifast_dc_only(coeffs)) {
        fill_ifast_dc_block(coeffs[0], mult[0], out, stride);
        return;
    }
    using Vec = AanFourLaneOps::Vec;
    Vec cols[2][8]{};
    Vec max_in  = AanFourLaneOps::zero();
    Vec max_mid = AanFourLaneOps::zero();

    for (unsigned half = 0; half < 2u; ++half) {
        Vec freq[8]{};
        for (unsigned k = 0; k < 8u; ++k) {
            const unsigned off = 8u * k + 4u * half;
            freq[k] = AanFourLaneOps::load_mul(coeffs + off, mult + off);
            max_in = AanFourLaneOps::max_abs(max_in, freq[k]);
        }
        if (AanFourLaneOps::exceeds_limit(max_in)) {
            call_scalar_ifast(coeffs, raw_quant, out, stride);
            return;
        }
        aan_inverse_vec<AanFourLaneOps>(freq, cols[half]);
        for (unsigned k = 0; k < 8u; ++k) {
            max_mid = AanFourLaneOps::max_abs(max_mid, cols[half][k]);
        }
    }
    if (AanFourLaneOps::exceeds_limit(max_mid)) {
        call_scalar_ifast(coeffs, raw_quant, out, stride);
        return;
    }

    for (unsigned r = 0; r < 8u; r += 4u) {
        Vec freq[8]{};
        for (unsigned half = 0; half < 2u; ++half) {
            for (unsigned i = 0; i < 4u; ++i) freq[4u * half + i] = cols[half][r + i];
            AanFourLaneOps::transpose4x4(freq + 4u * half);
        }
        Vec samples[8]{};
        aan_inverse_vec<AanFourLaneOps>(freq, samples);
        for (unsigned k = 0; k < 8u; ++k) samples[k] = AanFourLaneOps::srai5(samples[k]);
        AanFourLaneOps::transpose4x4(samples);
        AanFourLaneOps::transpose4x4(samples + 4);
        for (unsigned lane = 0; lane < 4u; ++lane) {
            const uint32_t lo = AanFourLaneOps::pack4<SampleT>(samples[lane]);
            const uint32_t hi = AanFourLaneOps::pack4<SampleT>(samples[4u + lane]);
            SampleT* row = out + static_cast<size_t>(r + lane) * stride;
            std::memcpy(row, &lo, 4u);
            std::memcpy(row + 4u, &hi, 4u);
        }
    }
}

template <typename SampleT>
inline void idct_ifast_row_four_lane(const int16_t* blocks, uint32_t count,
                                     const QuantTableData& quant, SampleT* out, size_t stride) noexcept {
    int32_t mult[64];
    if (!precompute_aan_multipliers(quant.values, mult)) {
        for (uint32_t i = 0; i < count; ++i) {
            call_scalar_ifast(blocks + 64u * i, quant.values, out + 8u * i, stride);
        }
        return;
    }
    for (uint32_t i = 0; i < count; ++i) {
        idct_ifast_block_four_lane(blocks + 64u * i, mult, quant.values, out + 8u * i, stride);
    }
}

#endif // four-lane

#if defined(__AVX2__)

struct AanAvx2Ops {
    using Vec = __m256i;
    static LJ_FORCE_INLINE Vec add(Vec a, Vec b) noexcept { return _mm256_add_epi32(a, b); }
    static LJ_FORCE_INLINE Vec sub(Vec a, Vec b) noexcept { return _mm256_sub_epi32(a, b); }
    static LJ_FORCE_INLINE Vec mul_c(Vec a, int32_t k) noexcept { return _mm256_mullo_epi32(a, _mm256_set1_epi32(k)); }
    static LJ_FORCE_INLINE Vec srai8(Vec a) noexcept { return _mm256_srai_epi32(a, 8); }
    static LJ_FORCE_INLINE Vec max_abs(Vec acc, Vec v) noexcept { return _mm256_max_epi32(acc, _mm256_abs_epi32(v)); }
    static LJ_FORCE_INLINE bool exceeds_limit(Vec acc) noexcept {
        return _mm256_movemask_epi8(_mm256_cmpgt_epi32(acc, _mm256_set1_epi32(kAanSafeLimit))) != 0;
    }
};

LJ_FORCE_INLINE void transpose_8x8_i32_avx2(__m256i (&r)[8]) noexcept {
    const __m256i t0 = _mm256_unpacklo_epi32(r[0], r[1]);
    const __m256i t1 = _mm256_unpackhi_epi32(r[0], r[1]);
    const __m256i t2 = _mm256_unpacklo_epi32(r[2], r[3]);
    const __m256i t3 = _mm256_unpackhi_epi32(r[2], r[3]);
    const __m256i t4 = _mm256_unpacklo_epi32(r[4], r[5]);
    const __m256i t5 = _mm256_unpackhi_epi32(r[4], r[5]);
    const __m256i t6 = _mm256_unpacklo_epi32(r[6], r[7]);
    const __m256i t7 = _mm256_unpackhi_epi32(r[6], r[7]);

    const __m256i u0 = _mm256_unpacklo_epi64(t0, t2);
    const __m256i u1 = _mm256_unpackhi_epi64(t0, t2);
    const __m256i u2 = _mm256_unpacklo_epi64(t1, t3);
    const __m256i u3 = _mm256_unpackhi_epi64(t1, t3);
    const __m256i u4 = _mm256_unpacklo_epi64(t4, t6);
    const __m256i u5 = _mm256_unpackhi_epi64(t4, t6);
    const __m256i u6 = _mm256_unpacklo_epi64(t5, t7);
    const __m256i u7 = _mm256_unpackhi_epi64(t5, t7);

    r[0] = _mm256_permute2x128_si256(u0, u4, 0x20);
    r[1] = _mm256_permute2x128_si256(u1, u5, 0x20);
    r[2] = _mm256_permute2x128_si256(u2, u6, 0x20);
    r[3] = _mm256_permute2x128_si256(u3, u7, 0x20);
    r[4] = _mm256_permute2x128_si256(u0, u4, 0x31);
    r[5] = _mm256_permute2x128_si256(u1, u5, 0x31);
    r[6] = _mm256_permute2x128_si256(u2, u6, 0x31);
    r[7] = _mm256_permute2x128_si256(u3, u7, 0x31);
}

template <typename SampleT>
LJ_FORCE_INLINE void store_4rows_avx2(__m256i r0, __m256i r1, __m256i r2, __m256i r3,
                                      SampleT* out, size_t stride) noexcept {
    __m256i p01, p23, b;
    if constexpr (std::is_unsigned_v<SampleT>) {
        const __m256i bias = _mm256_set1_epi32(128);
        p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_add_epi32(r0, bias), _mm256_add_epi32(r1, bias)), 0xD8);
        p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_add_epi32(r2, bias), _mm256_add_epi32(r3, bias)), 0xD8);
        b   = _mm256_packus_epi16(p01, p23);
    } else {
        p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(r0, r1), 0xD8);
        p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(r2, r3), 0xD8);
        b   = _mm256_packs_epi16(p01, p23);
    }
    const __m128i lo = _mm256_castsi256_si128(b);
    const __m128i hi = _mm256_extracti128_si256(b, 1);
    const int64_t q0 = _mm_cvtsi128_si64(lo);
    const int64_t q2 = _mm_cvtsi128_si64(_mm_srli_si128(lo, 8));
    const int64_t q1 = _mm_cvtsi128_si64(hi);
    const int64_t q3 = _mm_cvtsi128_si64(_mm_srli_si128(hi, 8));
    std::memcpy(out + 0 * stride, &q0, 8u);
    std::memcpy(out + 1 * stride, &q1, 8u);
    std::memcpy(out + 2 * stride, &q2, 8u);
    std::memcpy(out + 3 * stride, &q3, 8u);
}

template <typename SampleT>
inline void idct_ifast_block_avx2(const int16_t* coeffs, const int32_t mult[64],
                                  const uint16_t* raw_quant, SampleT* out, size_t stride) noexcept {
    if (is_ifast_dc_only(coeffs)) {
        fill_ifast_dc_block(coeffs[0], mult[0], out, stride);
        return;
    }
    __m256i freq[8], cols[8], rows[8];
    __m256i max_in = _mm256_setzero_si256();
    for (unsigned k = 0; k < 8u; ++k) {
        const __m256i c32 = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(coeffs + 8u * k)));
        const __m256i m32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mult + 8u * k));
        freq[k] = _mm256_mullo_epi32(c32, m32);
        max_in  = AanAvx2Ops::max_abs(max_in, freq[k]);
    }
    if (AanAvx2Ops::exceeds_limit(max_in)) {
        call_scalar_ifast(coeffs, raw_quant, out, stride);
        return;
    }
    aan_inverse_vec<AanAvx2Ops>(freq, cols);
    __m256i max_mid = _mm256_setzero_si256();
    for (unsigned k = 0; k < 8u; ++k) max_mid = AanAvx2Ops::max_abs(max_mid, cols[k]);
    if (AanAvx2Ops::exceeds_limit(max_mid)) {
        call_scalar_ifast(coeffs, raw_quant, out, stride);
        return;
    }
    transpose_8x8_i32_avx2(cols);
    aan_inverse_vec<AanAvx2Ops>(cols, rows);
    transpose_8x8_i32_avx2(rows);
    for (unsigned k = 0; k < 8u; ++k) rows[k] = _mm256_srai_epi32(rows[k], 5);
    store_4rows_avx2(rows[0], rows[1], rows[2], rows[3], out, stride);
    store_4rows_avx2(rows[4], rows[5], rows[6], rows[7], out + 4u * stride, stride);
}

template <typename SampleT>
inline void idct_ifast_row_avx2(const int16_t* blocks, uint32_t count,
                                const QuantTableData& quant, SampleT* out, size_t stride) noexcept {
    int32_t mult[64];
    if (!precompute_aan_multipliers(quant.values, mult)) {
        for (uint32_t i = 0; i < count; ++i) {
            call_scalar_ifast(blocks + 64u * i, quant.values, out + 8u * i, stride);
        }
        return;
    }
    for (uint32_t i = 0; i < count; ++i) {
        idct_ifast_block_avx2(blocks + 64u * i, mult, quant.values, out + 8u * i, stride);
    }
}

#endif // __AVX2__

#if defined(__AVX512F__) && defined(__AVX512BW__)

struct AanAvx512Ops {
    using Vec = __m512i;
    static LJ_FORCE_INLINE Vec add(Vec a, Vec b) noexcept { return _mm512_add_epi32(a, b); }
    static LJ_FORCE_INLINE Vec sub(Vec a, Vec b) noexcept { return _mm512_sub_epi32(a, b); }
    static LJ_FORCE_INLINE Vec mul_c(Vec a, int32_t k) noexcept { return _mm512_mullo_epi32(a, _mm512_set1_epi32(k)); }
    static LJ_FORCE_INLINE Vec srai8(Vec a) noexcept { return _mm512_srai_epi32(a, 8); }
    static LJ_FORCE_INLINE Vec max_abs(Vec acc, Vec v) noexcept { return _mm512_max_epi32(acc, _mm512_abs_epi32(v)); }
    static LJ_FORCE_INLINE bool exceeds_limit(Vec acc) noexcept {
        return _mm512_cmpgt_epi32_mask(acc, _mm512_set1_epi32(kAanSafeLimit)) != 0;
    }
};

LJ_FORCE_INLINE void transpose_2x8x8_i32_avx512(__m512i (&r)[8]) noexcept {
    const __m512i t0 = _mm512_unpacklo_epi32(r[0], r[1]);
    const __m512i t1 = _mm512_unpackhi_epi32(r[0], r[1]);
    const __m512i t2 = _mm512_unpacklo_epi32(r[2], r[3]);
    const __m512i t3 = _mm512_unpackhi_epi32(r[2], r[3]);
    const __m512i t4 = _mm512_unpacklo_epi32(r[4], r[5]);
    const __m512i t5 = _mm512_unpackhi_epi32(r[4], r[5]);
    const __m512i t6 = _mm512_unpacklo_epi32(r[6], r[7]);
    const __m512i t7 = _mm512_unpackhi_epi32(r[6], r[7]);

    const __m512i u0 = _mm512_unpacklo_epi64(t0, t2);
    const __m512i u1 = _mm512_unpackhi_epi64(t0, t2);
    const __m512i u2 = _mm512_unpacklo_epi64(t1, t3);
    const __m512i u3 = _mm512_unpackhi_epi64(t1, t3);
    const __m512i u4 = _mm512_unpacklo_epi64(t4, t6);
    const __m512i u5 = _mm512_unpackhi_epi64(t4, t6);
    const __m512i u6 = _mm512_unpacklo_epi64(t5, t7);
    const __m512i u7 = _mm512_unpackhi_epi64(t5, t7);

    const __m512i p_lo = _mm512_set_epi64(13, 12, 5, 4, 9, 8, 1, 0);
    const __m512i p_hi = _mm512_set_epi64(15, 14, 7, 6, 11, 10, 3, 2);
    r[0] = _mm512_permutex2var_epi64(u0, p_lo, u4);
    r[1] = _mm512_permutex2var_epi64(u1, p_lo, u5);
    r[2] = _mm512_permutex2var_epi64(u2, p_lo, u6);
    r[3] = _mm512_permutex2var_epi64(u3, p_lo, u7);
    r[4] = _mm512_permutex2var_epi64(u0, p_hi, u4);
    r[5] = _mm512_permutex2var_epi64(u1, p_hi, u5);
    r[6] = _mm512_permutex2var_epi64(u2, p_hi, u6);
    r[7] = _mm512_permutex2var_epi64(u3, p_hi, u7);
}

template <typename SampleT>
inline void idct_ifast_pair_avx512(const int16_t* bA, const int16_t* bB, const int32_t mult[64],
                                   const uint16_t* raw_quant, SampleT* outA, SampleT* outB, size_t stride) noexcept {
    if (is_ifast_dc_only(bA) && is_ifast_dc_only(bB)) {
        fill_ifast_dc_block(bA[0], mult[0], outA, stride);
        fill_ifast_dc_block(bB[0], mult[0], outB, stride);
        return;
    }
    __m512i freq[8], cols[8], rows[8];
    __m512i max_in = _mm512_setzero_si512();
    for (unsigned k = 0; k < 8u; ++k) {
        const __m256i ca = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bA + 8u * k)));
        const __m256i cb = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bB + 8u * k)));
        const __m512i c32 = _mm512_inserti64x4(_mm512_castsi256_si512(ca), cb, 1);
        const __m256i m8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mult + 8u * k));
        const __m512i m32 = _mm512_broadcast_i64x4(m8);
        freq[k] = _mm512_mullo_epi32(c32, m32);
        max_in  = AanAvx512Ops::max_abs(max_in, freq[k]);
    }
    if (AanAvx512Ops::exceeds_limit(max_in)) {
        idct_ifast_block_avx2(bA, mult, raw_quant, outA, stride);
        idct_ifast_block_avx2(bB, mult, raw_quant, outB, stride);
        return;
    }
    aan_inverse_vec<AanAvx512Ops>(freq, cols);
    __m512i max_mid = _mm512_setzero_si512();
    for (unsigned k = 0; k < 8u; ++k) max_mid = AanAvx512Ops::max_abs(max_mid, cols[k]);
    if (AanAvx512Ops::exceeds_limit(max_mid)) {
        idct_ifast_block_avx2(bA, mult, raw_quant, outA, stride);
        idct_ifast_block_avx2(bB, mult, raw_quant, outB, stride);
        return;
    }
    transpose_2x8x8_i32_avx512(cols);
    aan_inverse_vec<AanAvx512Ops>(cols, rows);
    transpose_2x8x8_i32_avx512(rows);
    const __m128i xor_u8 = _mm_set1_epi8(-128);
    const bool adjacent = (outB == outA + 8);
    for (unsigned k = 0; k < 8u; ++k) {
        __m128i p16 = _mm512_cvtsepi32_epi8(_mm512_srai_epi32(rows[k], 5));
        if constexpr (std::is_unsigned_v<SampleT>) p16 = _mm_xor_si128(p16, xor_u8);
        const size_t roff = static_cast<size_t>(k) * stride;
        if (adjacent) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(outA + roff), p16);
        } else {
            const int64_t q0 = _mm_cvtsi128_si64(p16);
            const int64_t q1 = _mm_cvtsi128_si64(_mm_srli_si128(p16, 8));
            std::memcpy(outA + roff, &q0, 8u);
            std::memcpy(outB + roff, &q1, 8u);
        }
    }
}

template <typename SampleT>
inline void idct_ifast_row_avx512(const int16_t* blocks, uint32_t count,
                                  const QuantTableData& quant, SampleT* out, size_t stride) noexcept {
    int32_t mult[64];
    if (!precompute_aan_multipliers(quant.values, mult)) {
        for (uint32_t i = 0; i < count; ++i) {
            call_scalar_ifast(blocks + 64u * i, quant.values, out + 8u * i, stride);
        }
        return;
    }
    uint32_t i = 0;
    for (; i + 2u <= count; i += 2u) {
        idct_ifast_pair_avx512(blocks + 64u * i, blocks + 64u * (i + 1u),
                               mult, quant.values, out + 8u * i, out + 8u * (i + 1u), stride);
    }
    if (i < count) {
        idct_ifast_block_avx2(blocks + 64u * i, mult, quant.values, out + 8u * i, stride);
    }
}

#endif // __AVX512F__ && __AVX512BW__

#if defined(__AVX512F__) && defined(__AVX512BW__)
struct IfastAvx512Ops {
    static constexpr auto idct_ifast_u8 = idct_ifast_row_avx512<uint8_t>;
    static constexpr auto idct_ifast_i8 = idct_ifast_row_avx512<int8_t>;
};
#endif

#if defined(__AVX2__)
struct IfastAvx2Ops {
    static constexpr auto idct_ifast_u8 = idct_ifast_row_avx2<uint8_t>;
    static constexpr auto idct_ifast_i8 = idct_ifast_row_avx2<int8_t>;
};
#endif

#if (defined(LITEJPEG_HAS_X86_SIMD) && !defined(__AVX2__)) || defined(__aarch64__) || defined(_M_ARM64) || defined(__wasm_simd128__)
struct IfastFourLaneOps {
    static constexpr auto idct_ifast_u8 = idct_ifast_row_four_lane<uint8_t>;
    static constexpr auto idct_ifast_i8 = idct_ifast_row_four_lane<int8_t>;
};
#endif

template <typename SampleT>
inline void idct_ifast_row_scalar(const int16_t* blocks, uint32_t count,
                                  const QuantTableData& quant, SampleT* out, size_t stride) noexcept {
    for (uint32_t i = 0; i < count; ++i) {
        call_scalar_ifast(blocks + 64u * i, quant.values, out + 8u * i, stride);
    }
}

struct IfastScalarOps {
    static constexpr auto idct_ifast_u8 = idct_ifast_row_scalar<uint8_t>;
    static constexpr auto idct_ifast_i8 = idct_ifast_row_scalar<int8_t>;
};

} // namespace
} // namespace litejpeg::kernels::common
