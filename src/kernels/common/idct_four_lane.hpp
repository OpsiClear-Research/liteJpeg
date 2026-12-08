// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "core/scan_description.hpp"
#include "entropy/block_sparsity.hpp"
#include "kernels/scalar/scalar_kernels.hpp"

#include <algorithm>
#include <cstring>
#include <type_traits>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#elif defined(__riscv) && defined(__riscv_vector)
#include <riscv_vector.h>
#elif defined(LITEJPEG_HAS_X86_SIMD)
#include <smmintrin.h>
#endif

namespace litejpeg::kernels::common {
namespace {
// Keep target-specific inline definitions local to their ISA translation unit.
namespace four_lane {
#if defined(__aarch64__) || defined(_M_ARM64)
using Vec = int32x4_t;
inline Vec dequant(const int16_t* f, const uint16_t* q) noexcept {
    return vmulq_s32(vmovl_s16(vld1_s16(f)), vreinterpretq_s32_u32(vmovl_u16(vld1_u16(q))));
}
inline Vec load_dc(const int32_t (&dc)[4]) noexcept { return vld1q_s32(dc); }
inline Vec constant(int k) noexcept { return vdupq_n_s32(k); }
inline Vec add(Vec a, Vec b) noexcept { return vaddq_s32(a, b); }
inline Vec sub(Vec a, Vec b) noexcept { return vsubq_s32(a, b); }
inline Vec mul(Vec a, int k) noexcept { return vmulq_n_s32(a, k); }
inline Vec dot(Vec a, int k, Vec b, int l) noexcept { return vmlaq_n_s32(mul(a, k), b, l); }
template <int Shift> inline Vec shift(Vec a) noexcept { return vshrq_n_s32(a, Shift); }
inline bool fits(Vec a) noexcept { return vmaxvq_s32(vabsq_s32(a)) <= 16383; }
inline void transpose(Vec* v) noexcept {
    const auto ab = vtrnq_s32(v[0], v[1]), cd = vtrnq_s32(v[2], v[3]);
    v[0] = vcombine_s32(vget_low_s32(ab.val[0]), vget_low_s32(cd.val[0]));
    v[1] = vcombine_s32(vget_low_s32(ab.val[1]), vget_low_s32(cd.val[1]));
    v[2] = vcombine_s32(vget_high_s32(ab.val[0]), vget_high_s32(cd.val[0]));
    v[3] = vcombine_s32(vget_high_s32(ab.val[1]), vget_high_s32(cd.val[1]));
}
inline uint32_t pack(Vec a) noexcept {
    const auto bytes = vqmovn_s16(vcombine_s16(vqmovn_s32(a), vdup_n_s16(0)));
    return vget_lane_u32(vreinterpret_u32_s8(bytes), 0);
}
#elif defined(__wasm_simd128__)
using Vec = v128_t;
inline Vec dequant(const int16_t* f, const uint16_t* q) noexcept {
    return wasm_i32x4_mul(wasm_i32x4_load16x4(f), wasm_u32x4_load16x4(q));
}
inline Vec load_dc(const int32_t (&dc)[4]) noexcept { return wasm_v128_load(dc); }
inline Vec constant(int k) noexcept { return wasm_i32x4_splat(k); }
inline Vec add(Vec a, Vec b) noexcept { return wasm_i32x4_add(a, b); }
inline Vec sub(Vec a, Vec b) noexcept { return wasm_i32x4_sub(a, b); }
inline Vec mul(Vec a, int k) noexcept { return wasm_i32x4_mul(a, constant(k)); }
inline Vec dot(Vec a, int k, Vec b, int l) noexcept { return add(mul(a, k), mul(b, l)); }
template <int Shift> inline Vec shift(Vec a) noexcept { return wasm_i32x4_shr(a, Shift); }
inline bool fits(Vec a) noexcept {
    return !wasm_v128_any_true(wasm_v128_and(wasm_i32x4_abs(a), constant(~16383)));
}
inline void transpose(Vec* v) noexcept {
    const Vec ab = wasm_i32x4_shuffle(v[0], v[1], 0, 4, 1, 5);
    const Vec cd = wasm_i32x4_shuffle(v[2], v[3], 0, 4, 1, 5);
    const Vec ef = wasm_i32x4_shuffle(v[0], v[1], 2, 6, 3, 7);
    const Vec gh = wasm_i32x4_shuffle(v[2], v[3], 2, 6, 3, 7);
    v[0] = wasm_i64x2_shuffle(ab, cd, 0, 2);
    v[1] = wasm_i64x2_shuffle(ab, cd, 1, 3);
    v[2] = wasm_i64x2_shuffle(ef, gh, 0, 2);
    v[3] = wasm_i64x2_shuffle(ef, gh, 1, 3);
}
inline uint32_t pack(Vec a) noexcept {
    const Vec words = wasm_i16x8_narrow_i32x4(a, a);
    return wasm_u32x4_extract_lane(wasm_i8x16_narrow_i16x8(words, words), 0);
}
#elif defined(__riscv) && defined(__riscv_vector)
struct Vec {
    int32_t v[4];
};
inline Vec dequant(const int16_t* f, const uint16_t* q) noexcept {
    return {{int32_t{f[0]} * q[0], int32_t{f[1]} * q[1], int32_t{f[2]} * q[2], int32_t{f[3]} * q[3]}};
}
inline Vec load_dc(const int32_t (&dc)[4]) noexcept { return {{dc[0], dc[1], dc[2], dc[3]}}; }
inline Vec constant(int k) noexcept { return {{k, k, k, k}}; }
inline Vec add(Vec a, Vec b) noexcept {
    return {{a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2], a.v[3] + b.v[3]}};
}
inline Vec sub(Vec a, Vec b) noexcept {
    return {{a.v[0] - b.v[0], a.v[1] - b.v[1], a.v[2] - b.v[2], a.v[3] - b.v[3]}};
}
inline Vec mul(Vec a, int k) noexcept {
    return {{a.v[0] * k, a.v[1] * k, a.v[2] * k, a.v[3] * k}};
}
inline Vec dot(Vec a, int k, Vec b, int l) noexcept { return add(mul(a, k), mul(b, l)); }
template <int Shift> inline Vec shift(Vec a) noexcept {
    return {{a.v[0] >> Shift, a.v[1] >> Shift, a.v[2] >> Shift, a.v[3] >> Shift}};
}
inline bool fits(Vec a) noexcept {
    for (int i = 0; i < 4; ++i) {
        if (a.v[i] < -16383 || a.v[i] > 16383) return false;
    }
    return true;
}
inline void transpose(Vec* v) noexcept {
    for (int r = 0; r < 4; ++r) {
        for (int c = r + 1; c < 4; ++c) {
            std::swap(v[r].v[c], v[c].v[r]);
        }
    }
}
inline uint32_t pack(Vec a) noexcept {
    uint32_t out = 0;
    for (unsigned i = 0; i < 4u; ++i) {
        const int32_t clamped = a.v[i] < -128 ? -128 : (a.v[i] > 127 ? 127 : a.v[i]);
        out |= static_cast<uint32_t>(static_cast<uint8_t>(clamped)) << (i * 8u);
    }
    return out;
}
#else
using Vec = __m128i;
inline Vec dequant(const int16_t* f, const uint16_t* q) noexcept {
    return _mm_mullo_epi32(_mm_cvtepi16_epi32(_mm_loadu_si64(f)), _mm_cvtepu16_epi32(_mm_loadu_si64(q)));
}
inline Vec load_dc(const int32_t (&dc)[4]) noexcept { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(dc)); }
inline Vec constant(int k) noexcept { return _mm_set1_epi32(k); }
inline Vec add(Vec a, Vec b) noexcept { return _mm_add_epi32(a, b); }
inline Vec sub(Vec a, Vec b) noexcept { return _mm_sub_epi32(a, b); }
inline Vec mul(Vec a, int k) noexcept { return _mm_mullo_epi32(a, constant(k)); }
inline Vec dot(Vec a, int k, Vec b, int l) noexcept {
    const Vec words = _mm_blend_epi16(a, _mm_slli_epi32(b, 16), 0xaa);
    const Vec weights = _mm_unpacklo_epi16(_mm_set1_epi16(static_cast<short>(k)),
                                           _mm_set1_epi16(static_cast<short>(l)));
    return _mm_madd_epi16(words, weights);
}
template <int Shift> inline Vec shift(Vec a) noexcept { return _mm_srai_epi32(a, Shift); }
inline bool fits(Vec a) noexcept { return _mm_testz_si128(_mm_abs_epi32(a), constant(~16383)) != 0; }
inline void transpose(Vec* v) noexcept {
    const Vec ab = _mm_unpacklo_epi32(v[0], v[1]), cd = _mm_unpacklo_epi32(v[2], v[3]);
    const Vec ef = _mm_unpackhi_epi32(v[0], v[1]), gh = _mm_unpackhi_epi32(v[2], v[3]);
    v[0] = _mm_unpacklo_epi64(ab, cd);
    v[1] = _mm_unpackhi_epi64(ab, cd);
    v[2] = _mm_unpacklo_epi64(ef, gh);
    v[3] = _mm_unpackhi_epi64(ef, gh);
}
inline uint32_t pack(Vec a) noexcept {
    const Vec words = _mm_packs_epi32(a, a);
    return static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_packs_epi16(words, words)));
}
#endif

// The mirror outputs share the even-frequency sum and have opposite odd sums.
// The full-size weights expand the Q13 Loeffler rotations before rounding.
// Reduced transforms average adjacent pairs or quartets before the pass shift.
template <unsigned Size, int Shift>
inline void pass(const Vec* f, Vec* y) noexcept {
    auto mirror = [&](unsigned r, Vec even, Vec odd) {
        even = add(even, constant(1 << (Shift - 1)));
        y[r] = shift<Shift>(add(even, odd));
        y[Size - 1 - r] = shift<Shift>(sub(even, odd));
    };
    auto odd = [&](int a, int b, int c, int d) {
        return add(dot(f[1], a, f[3], b), dot(f[5], c, f[7], d));
    };
    if constexpr (Size == 2) {
        mirror(0, mul(f[0], 32768), odd(29692, -10426, 6967, -5906));
    } else if constexpr (Size == 4) {
        const Vec dc = mul(f[0], 16384), ac = dot(f[2], 15137, f[6], -6270);
        mirror(0, add(dc, ac), odd(20995, 7373, -4926, -4176));
        mirror(1, sub(dc, ac), odd(8697, -17799, 11893, -1730));
    } else {
        const Vec p = dot(f[0], 8192, f[4], 8192), m = dot(f[0], 8192, f[4], -8192);
        const Vec a = dot(f[2], 10703, f[6], 4433), b = dot(f[2], 4433, f[6], -10704);
        mirror(0, add(p, a), odd(11363, 9633, 6437, 2260));
        mirror(1, add(m, b), odd(9633, -2259, -11362, -6436));
        mirror(2, sub(m, b), odd(6437, -11362, 2261, 9633));
        mirror(3, sub(p, a), odd(2260, -6436, 9633, -11363));
    }
}

template <unsigned Size, typename T>
inline void transform(const int16_t* f, const QuantTableData& q, T* out, size_t stride, BlockSparsity sp) noexcept {
    constexpr uint32_t bias = std::is_unsigned_v<T> ? 0x80808080u : 0u;
    const auto fill_dc = [&] {
        const auto dc = shift<3>(add(mul(constant(f[0]), q.values[0]), constant(4)));
        const auto sample = static_cast<uint8_t>(pack(dc) ^ bias);
        for (unsigned r = 0; r < Size; ++r) std::memset(out + r * stride, sample, Size);
    };
    if constexpr (Size == 1) {
        fill_dc();
    } else {
        if (sp == BlockSparsity::DcOnly) { fill_dc(); return; }
        constexpr int adjustment = Size == 2 ? 2 : Size == 4 ? 1 : 0;
        const auto wide = [&] {
            if constexpr (std::is_unsigned_v<T>) scalar::idct_block_islow_u8(f, q.values, out, stride, Size);
            else scalar::idct_block_islow_i8(f, q.values, out, stride, Size);
        };
        // The absolute weight sum of every output is below 90000. Checking
        // both pass inputs bounds every partial dot and its rounding bias.
        Vec columns[2][8]{};
        for (unsigned half = 0; half < 2; ++half) {
            Vec freq[8]{};
            for (unsigned k = 0; k < 8; ++k) {
                if constexpr (Size == 2) { if (k && !(k & 1u)) continue; }
                if constexpr (Size == 4) { if (k == 4) continue; }
                const unsigned pos = 8 * k + 4 * half;
                freq[k] = dequant(f + pos, q.values + pos);
                if (!fits(freq[k])) { wide(); return; }
            }
            pass<Size, 11 + adjustment>(freq, columns[half]);
            for (unsigned r = 0; r < Size; ++r)
                if (!fits(columns[half][r])) { wide(); return; }
        }
        for (unsigned r = 0; r < Size; r += 4) {
            Vec freq[8], pixels[8]{};
            for (unsigned half = 0; half < 2; ++half) {
                std::memcpy(freq + 4 * half, columns[half] + r, 4 * sizeof(Vec));
                transpose(freq + 4 * half);
            }
            pass<Size, 18 + adjustment>(freq, pixels);
            for (unsigned x = 0; x < Size; x += 4) {
                transpose(pixels + x);
                constexpr unsigned n = Size < 4 ? Size : 4;
                for (unsigned lane = 0; lane < n; ++lane) {
                    const uint32_t bytes = pack(pixels[x + lane]) ^ bias;
                    std::memcpy(out + (r + lane) * stride + x, &bytes, n);
                }
            }
        }
    }
}
// In an entropy batch the DC coefficients for one MCU position are strided.
// Four blocks share a quantizer and produce four independent output pixels.
struct DcRows {
    static constexpr bool kHasReduced4Blocks = false;
    static constexpr bool kHasReduced2Blocks = false;

    template <typename T>
    static void dc_line(const int16_t* blocks, size_t step, const QuantTableData& q,
                        T* out, unsigned pitch, uint32_t count) noexcept {
        constexpr uint32_t bias = std::is_unsigned_v<T> ? 0x80808080u : 0u;
        uint32_t i = 0;
        for (; count - i >= 4; i += 4) {
            const int16_t* p = blocks + i * step;
            const int32_t values[]{p[0], p[step], p[2 * step], p[3 * step]};
            const auto pixels = shift<3>(add(mul(load_dc(values), q.values[0]), constant(4)));
            const uint32_t bytes = pack(pixels) ^ bias;
            if (pitch == 1) {
                std::memcpy(out + i, &bytes, 4);
            } else {
                const auto* samples = reinterpret_cast<const uint8_t*>(&bytes);
                for (unsigned k = 0; k < 4; ++k) std::memcpy(out + (i + k) * pitch, samples + k, 1);
            }
        }
        for (; i < count; ++i)
            transform<1>(blocks + i * step, q, out + i * pitch, 1, BlockSparsity::DcOnly);
    }

    template <typename T>
    static void dc_row(const int16_t* blocks, uint32_t count, const QuantTableData& q, T* out, size_t) noexcept {
        dc_line(blocks, 64, q, out, 1, count);
    }
};
} // namespace four_lane
} // namespace
} // namespace litejpeg::kernels::common
