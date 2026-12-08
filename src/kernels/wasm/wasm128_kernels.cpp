// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "kernels/wasm/wasm128_kernels.hpp"
#include "kernels/x86/avx2_kernels.hpp"
#include "kernels/common/idct_four_lane.hpp"
#include "kernels/common/idct_ifast_inl.hpp"
#include "kernels/common/row_ops_inl.hpp"
#include "kernels/common/streaming_driver.hpp"

#if defined(__wasm_simd128__)

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <wasm_simd128.h>

namespace litejpeg::kernels::wasm {
namespace {

constexpr auto byte_trailing_zeros = [] {
    std::array<uint8_t, 256> counts{};
    for (unsigned i = 0; i < counts.size(); ++i)
        counts[i] = static_cast<uint8_t>(std::countr_zero(static_cast<uint8_t>(i)));
    return counts;
}();

void unstuff_chunk_wasm128(UnstuffState& st, uint8_t* dst, size_t capacity, size_t& written) noexcept {
    written = 0;
    if (st.hit_marker) return;
    const v128_t vff = wasm_i8x16_splat(-1);
    while (!st.prev_was_ff) {
        while (st.src_end - st.src_pos >= 32u && capacity - written >= 32u) {
            const auto* p = st.src_base + st.src_pos;
            const v128_t v0 = wasm_v128_load(p);
            const v128_t v1 = wasm_v128_load(p + 16);
            const v128_t f0 = wasm_i8x16_eq(v0, vff);
            const v128_t f1 = wasm_i8x16_eq(v1, vff);
            if (wasm_i8x16_bitmask(wasm_v128_or(f0, f1)) != 0u) break;
            wasm_v128_store(dst + written, v0);
            wasm_v128_store(dst + written + 16, v1);
            st.src_pos += 32u;
            written += 32u;
        }
        if (st.src_end - st.src_pos < 16u || capacity - written < 16u) break;
        const auto* p = st.src_base + st.src_pos;
        const v128_t bytes = wasm_v128_load(p);
        const v128_t flags = wasm_i8x16_eq(bytes, vff);
        const unsigned mask = static_cast<unsigned>(wasm_i8x16_bitmask(flags));
        wasm_v128_store(dst + written, bytes);
        if (mask == 0u) {
            st.src_pos += 16u;
            written += 16u;
            continue;
        }
        const unsigned count = (mask & 255u) ? byte_trailing_zeros[mask & 255u] : 8u + byte_trailing_zeros[mask >> 8];
        st.src_pos += count;
        written += count;
        if (st.src_end - st.src_pos < 2u || st.src_base[st.src_pos + 1] != 0u) break;
        ++written;
        st.src_pos += 2u;
    }
    size_t tail = 0;
    unstuff_chunk_scalar(st, dst + written, capacity - written, tail);
    written += tail;
}

inline void zero_block64_wasm128(int16_t* block) noexcept {
    const v128_t z = wasm_i64x2_splat(0);
    for (unsigned i = 0; i < 64u; i += 8u) {
        wasm_v128_store(block + i, z);
    }
}

inline void init_block64_dc_wasm128(int16_t* block, int16_t dc) noexcept {
    zero_block64_wasm128(block);
    block[0] = dc;
}

LJ_FORCE_INLINE v128_t pack16_v128(int16_t a, int16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(static_cast<uint16_t>(a)) |
                       (static_cast<uint32_t>(static_cast<uint16_t>(b)) << 16);
    return wasm_u32x4_splat(u);
}

LJ_FORCE_INLINE v128_t unpacklo16(v128_t a, v128_t b) noexcept {
    return wasm_i16x8_shuffle(a, b, 0, 8, 1, 9, 2, 10, 3, 11);
}
LJ_FORCE_INLINE v128_t unpackhi16(v128_t a, v128_t b) noexcept {
    return wasm_i16x8_shuffle(a, b, 4, 12, 5, 13, 6, 14, 7, 15);
}
LJ_FORCE_INLINE v128_t unpacklo32(v128_t a, v128_t b) noexcept {
    return wasm_i32x4_shuffle(a, b, 0, 4, 1, 5);
}
LJ_FORCE_INLINE v128_t unpackhi32(v128_t a, v128_t b) noexcept {
    return wasm_i32x4_shuffle(a, b, 2, 6, 3, 7);
}
LJ_FORCE_INLINE v128_t unpacklo64(v128_t a, v128_t b) noexcept {
    return wasm_i64x2_shuffle(a, b, 0, 2);
}
LJ_FORCE_INLINE v128_t unpackhi64(v128_t a, v128_t b) noexcept {
    return wasm_i64x2_shuffle(a, b, 1, 3);
}
LJ_FORCE_INLINE v128_t unpacklo8(v128_t a, v128_t b) noexcept {
    return wasm_i8x16_shuffle(a, b, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
}
LJ_FORCE_INLINE v128_t unpackhi8(v128_t a, v128_t b) noexcept {
    return wasm_i8x16_shuffle(a, b, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
}

LJ_FORCE_INLINE void transpose_8x8_1block_i16_wasm128(v128_t out0, v128_t out1, v128_t out2, v128_t out3,
                                                      v128_t out4, v128_t out5, v128_t out6, v128_t out7,
                                                      v128_t& c0, v128_t& c1, v128_t& c2, v128_t& c3,
                                                      v128_t& c4, v128_t& c5, v128_t& c6, v128_t& c7) noexcept {
    const v128_t a0 = unpacklo16(out0, out1), a1 = unpackhi16(out0, out1);
    const v128_t a2 = unpacklo16(out2, out3), a3 = unpackhi16(out2, out3);
    const v128_t a4 = unpacklo16(out4, out5), a5 = unpackhi16(out4, out5);
    const v128_t a6 = unpacklo16(out6, out7), a7 = unpackhi16(out6, out7);

    const v128_t b0 = unpacklo32(a0, a2), b1 = unpackhi32(a0, a2);
    const v128_t b2 = unpacklo32(a1, a3), b3 = unpackhi32(a1, a3);
    const v128_t b4 = unpacklo32(a4, a6), b5 = unpackhi32(a4, a6);
    const v128_t b6 = unpacklo32(a5, a7), b7 = unpackhi32(a5, a7);

    c0 = unpacklo64(b0, b4); c1 = unpackhi64(b0, b4);
    c2 = unpacklo64(b1, b5); c3 = unpackhi64(b1, b5);
    c4 = unpacklo64(b2, b6); c5 = unpackhi64(b2, b6);
    c6 = unpacklo64(b3, b7); c7 = unpackhi64(b3, b7);
}

LJ_FORCE_INLINE void transpose_4x8_half_1block_i16_wasm128(v128_t out0, v128_t out1, v128_t out2, v128_t out3,
                                                           v128_t out4, v128_t out5, v128_t out6, v128_t out7,
                                                           v128_t& c0, v128_t& c1, v128_t& c2, v128_t& c3) noexcept {
    const v128_t a0 = unpacklo16(out0, out1), a2 = unpacklo16(out2, out3);
    const v128_t a4 = unpacklo16(out4, out5), a6 = unpacklo16(out6, out7);
    const v128_t b0 = unpacklo32(a0, a2), b1 = unpackhi32(a0, a2);
    const v128_t b4 = unpacklo32(a4, a6), b5 = unpackhi32(a4, a6);
    c0 = unpacklo64(b0, b4); c1 = unpackhi64(b0, b4);
    c2 = unpacklo64(b1, b5); c3 = unpackhi64(b1, b5);
}

LJ_FORCE_INLINE void dodct_pass_1block_wasm128(v128_t in0, v128_t in1, v128_t in2, v128_t in3,
                                               v128_t in4, v128_t in5, v128_t in6, v128_t in7,
                                               int rs, int32_t round_bias,
                                               v128_t& out0, v128_t& out1, v128_t& out2, v128_t& out3,
                                               v128_t& out4, v128_t& out5, v128_t& out6, v128_t& out7) noexcept {
    const v128_t vbias = wasm_i32x4_splat(round_bias);
    const v128_t p04_lo  = unpacklo16(in0, in4), p04_hi = unpackhi16(in0, in4);
    const v128_t tmp0_lo = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p04_lo, pack16_v128(8192,  8192)), vbias);
    const v128_t tmp0_hi = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p04_hi, pack16_v128(8192,  8192)), vbias);
    const v128_t tmp1_lo = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p04_lo, pack16_v128(8192, -8192)), vbias);
    const v128_t tmp1_hi = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p04_hi, pack16_v128(8192, -8192)), vbias);

    const v128_t p26_lo  = unpacklo16(in2, in6), p26_hi = unpackhi16(in2, in6);
    const v128_t tmp2_lo = wasm_i32x4_dot_i16x8(p26_lo, pack16_v128( 4433, -10704));
    const v128_t tmp2_hi = wasm_i32x4_dot_i16x8(p26_hi, pack16_v128( 4433, -10704));
    const v128_t tmp3_lo = wasm_i32x4_dot_i16x8(p26_lo, pack16_v128(10703,   4433));
    const v128_t tmp3_hi = wasm_i32x4_dot_i16x8(p26_hi, pack16_v128(10703,   4433));

    const v128_t tmp10_lo = wasm_i32x4_add(tmp0_lo, tmp3_lo), tmp10_hi = wasm_i32x4_add(tmp0_hi, tmp3_hi);
    const v128_t tmp13_lo = wasm_i32x4_sub(tmp0_lo, tmp3_lo), tmp13_hi = wasm_i32x4_sub(tmp0_hi, tmp3_hi);
    const v128_t tmp11_lo = wasm_i32x4_add(tmp1_lo, tmp2_lo), tmp11_hi = wasm_i32x4_add(tmp1_hi, tmp2_hi);
    const v128_t tmp12_lo = wasm_i32x4_sub(tmp1_lo, tmp2_lo), tmp12_hi = wasm_i32x4_sub(tmp1_hi, tmp2_hi);

    const v128_t p13_lo = unpacklo16(in1, in3), p13_hi = unpackhi16(in1, in3);
    const v128_t p57_lo = unpacklo16(in5, in7), p57_hi = unpackhi16(in5, in7);

    auto finish_pair = [&](v128_t even_lo, v128_t even_hi, v128_t odd_lo, v128_t odd_hi,
                           v128_t& plus_out, v128_t& minus_out) noexcept {
        plus_out = wasm_i16x8_narrow_i32x4(
            wasm_i32x4_shr(wasm_i32x4_add(even_lo, odd_lo), rs),
            wasm_i32x4_shr(wasm_i32x4_add(even_hi, odd_hi), rs));
        minus_out = wasm_i16x8_narrow_i32x4(
            wasm_i32x4_shr(wasm_i32x4_sub(even_lo, odd_lo), rs),
            wasm_i32x4_shr(wasm_i32x4_sub(even_hi, odd_hi), rs));
    };

    const v128_t o0_lo = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p13_lo, pack16_v128(2260, -6436)),
                                        wasm_i32x4_dot_i16x8(p57_lo, pack16_v128(9633, -11363)));
    const v128_t o0_hi = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p13_hi, pack16_v128(2260, -6436)),
                                        wasm_i32x4_dot_i16x8(p57_hi, pack16_v128(9633, -11363)));
    finish_pair(tmp13_lo, tmp13_hi, o0_lo, o0_hi, out3, out4);

    const v128_t o1_lo = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p13_lo, pack16_v128(6437, -11362)),
                                        wasm_i32x4_dot_i16x8(p57_lo, pack16_v128(2261,   9633)));
    const v128_t o1_hi = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p13_hi, pack16_v128(6437, -11362)),
                                        wasm_i32x4_dot_i16x8(p57_hi, pack16_v128(2261,   9633)));
    finish_pair(tmp12_lo, tmp12_hi, o1_lo, o1_hi, out2, out5);

    const v128_t o2_lo = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p13_lo, pack16_v128(  9633, -2259)),
                                        wasm_i32x4_dot_i16x8(p57_lo, pack16_v128(-11362, -6436)));
    const v128_t o2_hi = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p13_hi, pack16_v128(  9633, -2259)),
                                        wasm_i32x4_dot_i16x8(p57_hi, pack16_v128(-11362, -6436)));
    finish_pair(tmp11_lo, tmp11_hi, o2_lo, o2_hi, out1, out6);

    const v128_t o3_lo = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p13_lo, pack16_v128(11363, 9633)),
                                        wasm_i32x4_dot_i16x8(p57_lo, pack16_v128( 6437, 2260)));
    const v128_t o3_hi = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p13_hi, pack16_v128(11363, 9633)),
                                        wasm_i32x4_dot_i16x8(p57_hi, pack16_v128( 6437, 2260)));
    finish_pair(tmp10_lo, tmp10_hi, o3_lo, o3_hi, out0, out7);
}

LJ_FORCE_INLINE void dodct_pass1_sparse4x4_wasm128(v128_t in0, v128_t in1, v128_t in2, v128_t in3,
                                                   v128_t& out0, v128_t& out1, v128_t& out2, v128_t& out3,
                                                   v128_t& out4, v128_t& out5, v128_t& out6, v128_t& out7) noexcept {
    const v128_t vbias = wasm_i32x4_splat(1024);
    const v128_t zero  = wasm_i64x2_splat(0);
    const v128_t p02_lo   = unpacklo16(in0, in2);
    const v128_t tmp10_lo = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p02_lo, pack16_v128(8192,  10703)), vbias);
    const v128_t tmp13_lo = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p02_lo, pack16_v128(8192, -10703)), vbias);
    const v128_t tmp11_lo = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p02_lo, pack16_v128(8192,   4433)), vbias);
    const v128_t tmp12_lo = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p02_lo, pack16_v128(8192,  -4433)), vbias);

    const v128_t p31_lo = unpacklo16(in3, in1);
    const v128_t o0_lo  = wasm_i32x4_dot_i16x8(p31_lo, pack16_v128( -6436,  2260));
    const v128_t o1_lo  = wasm_i32x4_dot_i16x8(p31_lo, pack16_v128(-11362,  6437));
    const v128_t o2_lo  = wasm_i32x4_dot_i16x8(p31_lo, pack16_v128( -2259,  9633));
    const v128_t o3_lo  = wasm_i32x4_dot_i16x8(p31_lo, pack16_v128(  9633, 11363));

    out0 = wasm_i16x8_narrow_i32x4(wasm_i32x4_shr(wasm_i32x4_add(tmp10_lo, o3_lo), 11), zero);
    out7 = wasm_i16x8_narrow_i32x4(wasm_i32x4_shr(wasm_i32x4_sub(tmp10_lo, o3_lo), 11), zero);
    out1 = wasm_i16x8_narrow_i32x4(wasm_i32x4_shr(wasm_i32x4_add(tmp11_lo, o2_lo), 11), zero);
    out6 = wasm_i16x8_narrow_i32x4(wasm_i32x4_shr(wasm_i32x4_sub(tmp11_lo, o2_lo), 11), zero);
    out2 = wasm_i16x8_narrow_i32x4(wasm_i32x4_shr(wasm_i32x4_add(tmp12_lo, o1_lo), 11), zero);
    out5 = wasm_i16x8_narrow_i32x4(wasm_i32x4_shr(wasm_i32x4_sub(tmp12_lo, o1_lo), 11), zero);
    out3 = wasm_i16x8_narrow_i32x4(wasm_i32x4_shr(wasm_i32x4_add(tmp13_lo, o0_lo), 11), zero);
    out4 = wasm_i16x8_narrow_i32x4(wasm_i32x4_shr(wasm_i32x4_sub(tmp13_lo, o0_lo), 11), zero);
}

LJ_FORCE_INLINE void dodct_pass2_sparse4x4_wasm128(v128_t in0, v128_t in1, v128_t in2, v128_t in3,
                                                   v128_t& out0, v128_t& out1, v128_t& out2, v128_t& out3,
                                                   v128_t& out4, v128_t& out5, v128_t& out6, v128_t& out7) noexcept {
    const v128_t vbias = wasm_i32x4_splat(131072);
    const v128_t p02_lo   = unpacklo16(in0, in2), p02_hi = unpackhi16(in0, in2);
    const v128_t tmp10_lo = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p02_lo, pack16_v128(8192,  10703)), vbias);
    const v128_t tmp10_hi = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p02_hi, pack16_v128(8192,  10703)), vbias);
    const v128_t tmp13_lo = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p02_lo, pack16_v128(8192, -10703)), vbias);
    const v128_t tmp13_hi = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p02_hi, pack16_v128(8192, -10703)), vbias);
    const v128_t tmp11_lo = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p02_lo, pack16_v128(8192,   4433)), vbias);
    const v128_t tmp11_hi = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p02_hi, pack16_v128(8192,   4433)), vbias);
    const v128_t tmp12_lo = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p02_lo, pack16_v128(8192,  -4433)), vbias);
    const v128_t tmp12_hi = wasm_i32x4_add(wasm_i32x4_dot_i16x8(p02_hi, pack16_v128(8192,  -4433)), vbias);

    const v128_t p31_lo = unpacklo16(in3, in1), p31_hi = unpackhi16(in3, in1);
    const v128_t o0_lo  = wasm_i32x4_dot_i16x8(p31_lo, pack16_v128( -6436,  2260));
    const v128_t o0_hi  = wasm_i32x4_dot_i16x8(p31_hi, pack16_v128( -6436,  2260));
    const v128_t o1_lo  = wasm_i32x4_dot_i16x8(p31_lo, pack16_v128(-11362,  6437));
    const v128_t o1_hi  = wasm_i32x4_dot_i16x8(p31_hi, pack16_v128(-11362,  6437));
    const v128_t o2_lo  = wasm_i32x4_dot_i16x8(p31_lo, pack16_v128( -2259,  9633));
    const v128_t o2_hi  = wasm_i32x4_dot_i16x8(p31_hi, pack16_v128( -2259,  9633));
    const v128_t o3_lo  = wasm_i32x4_dot_i16x8(p31_lo, pack16_v128(  9633, 11363));
    const v128_t o3_hi  = wasm_i32x4_dot_i16x8(p31_hi, pack16_v128(  9633, 11363));

    auto finish_pair = [&](v128_t even_lo, v128_t even_hi, v128_t odd_lo, v128_t odd_hi,
                           v128_t& plus_out, v128_t& minus_out) noexcept {
        plus_out = wasm_i16x8_narrow_i32x4(
            wasm_i32x4_shr(wasm_i32x4_add(even_lo, odd_lo), 18),
            wasm_i32x4_shr(wasm_i32x4_add(even_hi, odd_hi), 18));
        minus_out = wasm_i16x8_narrow_i32x4(
            wasm_i32x4_shr(wasm_i32x4_sub(even_lo, odd_lo), 18),
            wasm_i32x4_shr(wasm_i32x4_sub(even_hi, odd_hi), 18));
    };
    finish_pair(tmp10_lo, tmp10_hi, o3_lo, o3_hi, out0, out7);
    finish_pair(tmp11_lo, tmp11_hi, o2_lo, o2_hi, out1, out6);
    finish_pair(tmp12_lo, tmp12_hi, o1_lo, o1_hi, out2, out5);
    finish_pair(tmp13_lo, tmp13_hi, o0_lo, o0_hi, out3, out4);
}

LJ_FORCE_INLINE bool i16_all_within_32766(v128_t umax) noexcept {
    const v128_t over = wasm_u16x8_sub_sat(umax, wasm_u16x8_splat(65533u));
    return !wasm_v128_any_true(over);
}

LJ_FORCE_INLINE bool dodct_sparse2x2_wasm128(v128_t d0, v128_t d1,
                                             v128_t& out0, v128_t& out1, v128_t& out2, v128_t& out3,
                                             v128_t& out4, v128_t& out5, v128_t& out6, v128_t& out7) noexcept {
    const v128_t p01 = unpacklo16(d0, d1);
    const v128_t b11 = wasm_i32x4_splat(1024);
    auto p1_step = [&](int16_t w) noexcept {
        return wasm_i32x4_shr(wasm_i32x4_add(wasm_i32x4_dot_i16x8(p01, pack16_v128(8192, w)), b11), 11);
    };
    const v128_t o0 = p1_step( 11363), o1 = p1_step( 9633), o2 = p1_step( 6437), o3 = p1_step( 2260);
    const v128_t o4 = p1_step( -2260), o5 = p1_step(-6437), o6 = p1_step(-9633), o7 = p1_step(-11363);

    const v128_t u01 = unpacklo32(o0, o1), u23 = unpacklo32(o2, o3);
    const v128_t u45 = unpacklo32(o4, o5), u67 = unpacklo32(o6, o7);
    const v128_t t0 = wasm_i16x8_narrow_i32x4(unpacklo64(u01, u23), unpacklo64(u45, u67));
    const v128_t t1 = wasm_i16x8_narrow_i32x4(unpackhi64(u01, u23), unpackhi64(u45, u67));

    const v128_t bias_32k = wasm_i16x8_splat(32767);
    const v128_t umax = wasm_u16x8_max(wasm_i16x8_add(t0, bias_32k), wasm_i16x8_add(t1, bias_32k));
    if (!i16_all_within_32766(umax)) [[unlikely]] return false;

    const v128_t t01_lo = unpacklo16(t0, t1);
    const v128_t t01_hi = unpackhi16(t0, t1);
    const v128_t b18    = wasm_i32x4_splat(131072);
    auto p2_step = [&](int16_t w) noexcept {
        const v128_t kw = pack16_v128(8192, w);
        return wasm_i16x8_narrow_i32x4(
            wasm_i32x4_shr(wasm_i32x4_add(wasm_i32x4_dot_i16x8(t01_lo, kw), b18), 18),
            wasm_i32x4_shr(wasm_i32x4_add(wasm_i32x4_dot_i16x8(t01_hi, kw), b18), 18));
    };
    out0 = p2_step( 11363); out1 = p2_step(  9633); out2 = p2_step(  6437); out3 = p2_step(  2260);
    out4 = p2_step( -2260); out5 = p2_step( -6437); out6 = p2_step( -9633); out7 = p2_step(-11363);
    return true;
}

inline bool check_input_slow_1block_wasm128(const int16_t* c, const QuantTableData& q, uint32_t rows) noexcept {
    if (q.safe_c_limit_32k > 0) {
        v128_t max_abs = wasm_i64x2_splat(0);
        for (uint32_t r = 0; r < rows; ++r) {
            max_abs = wasm_u16x8_max(max_abs, wasm_i16x8_abs(wasm_v128_load(c + r * 8u)));
        }
        const v128_t over = wasm_u16x8_sub_sat(max_abs, wasm_u16x8_splat(static_cast<uint16_t>(q.safe_c_limit_32k)));
        if (!wasm_v128_any_true(over)) return true;
    }
    const v128_t lim32 = wasm_i32x4_splat(32767);
    v128_t max32 = wasm_i64x2_splat(0);
    for (uint32_t r = 0; r < rows; ++r) {
        const v128_t cr = wasm_v128_load(c + r * 8u);
        const v128_t qr = wasm_v128_load(q.values + r * 8u);
        const v128_t p_lo = wasm_i32x4_mul(wasm_i32x4_extend_low_i16x8(cr), wasm_u32x4_extend_low_u16x8(qr));
        const v128_t p_hi = wasm_i32x4_mul(wasm_i32x4_extend_high_i16x8(cr), wasm_u32x4_extend_high_u16x8(qr));
        max32 = wasm_i32x4_max(max32, wasm_i32x4_max(wasm_i32x4_abs(p_lo), wasm_i32x4_abs(p_hi)));
    }
    return !wasm_v128_any_true(wasm_i32x4_gt(max32, lim32));
}

LJ_FORCE_INLINE bool compute_1block_outputs_wasm128(const int16_t* c, const QuantTableData& q, BlockSparsity sp,
                                                    v128_t& out0, v128_t& out1, v128_t& out2, v128_t& out3,
                                                    v128_t& out4, v128_t& out5, v128_t& out6, v128_t& out7) noexcept {
    const uint32_t rows = is_sparse_2x2(sp) ? 2u : (is_sparse_4x4(sp) ? 4u : 8u);
    bool need_slow_in = true;
    if (q.ac_i8_safe_32k && is_ac_i8_bounded(sp)) {
        const uint32_t lim2 = static_cast<uint32_t>(q.dc_safe_limit_32k) * 2u;
        need_slow_in = (static_cast<uint32_t>(static_cast<int32_t>(c[0]) + q.dc_safe_limit_32k) > lim2);
    }
    if (need_slow_in) [[unlikely]] {
        if (!check_input_slow_1block_wasm128(c, q, rows)) [[unlikely]] return false;
    }

    auto dq_row = [&](size_t off) noexcept {
        return wasm_i16x8_mul(wasm_v128_load(c + off), wasm_v128_load(q.values + off));
    };
    const v128_t bias_32k = wasm_i16x8_splat(32767);
    if (rows == 2u) {
        return dodct_sparse2x2_wasm128(dq_row(0), dq_row(8), out0, out1, out2, out3, out4, out5, out6, out7);
    }
    if (rows == 4u) {
        v128_t o0, o1, o2, o3, o4, o5, o6, o7;
        dodct_pass1_sparse4x4_wasm128(dq_row(0), dq_row(8), dq_row(16), dq_row(24), o0, o1, o2, o3, o4, o5, o6, o7);
        v128_t t0, t1, t2, t3;
        transpose_4x8_half_1block_i16_wasm128(o0, o1, o2, o3, o4, o5, o6, o7, t0, t1, t2, t3);
        const v128_t umax = wasm_u16x8_max(
            wasm_u16x8_max(wasm_i16x8_add(t0, bias_32k), wasm_i16x8_add(t1, bias_32k)),
            wasm_u16x8_max(wasm_i16x8_add(t2, bias_32k), wasm_i16x8_add(t3, bias_32k)));
        if (!i16_all_within_32766(umax)) [[unlikely]] return false;
        dodct_pass2_sparse4x4_wasm128(t0, t1, t2, t3, out0, out1, out2, out3, out4, out5, out6, out7);
        return true;
    }
    v128_t o0, o1, o2, o3, o4, o5, o6, o7;
    dodct_pass_1block_wasm128(dq_row(0), dq_row(8), dq_row(16), dq_row(24),
                              dq_row(32), dq_row(40), dq_row(48), dq_row(56),
                              11, 1024, o0, o1, o2, o3, o4, o5, o6, o7);
    v128_t t0, t1, t2, t3, t4, t5, t6, t7;
    transpose_8x8_1block_i16_wasm128(o0, o1, o2, o3, o4, o5, o6, o7, t0, t1, t2, t3, t4, t5, t6, t7);
    const v128_t u01 = wasm_u16x8_max(wasm_i16x8_add(t0, bias_32k), wasm_i16x8_add(t1, bias_32k));
    const v128_t u23 = wasm_u16x8_max(wasm_i16x8_add(t2, bias_32k), wasm_i16x8_add(t3, bias_32k));
    const v128_t u45 = wasm_u16x8_max(wasm_i16x8_add(t4, bias_32k), wasm_i16x8_add(t5, bias_32k));
    const v128_t u67 = wasm_u16x8_max(wasm_i16x8_add(t6, bias_32k), wasm_i16x8_add(t7, bias_32k));
    const v128_t umax = wasm_u16x8_max(wasm_u16x8_max(u01, u23), wasm_u16x8_max(u45, u67));
    if (!i16_all_within_32766(umax)) [[unlikely]] return false;
    dodct_pass_1block_wasm128(t0, t1, t2, t3, t4, t5, t6, t7, 18, 131072,
                              out0, out1, out2, out3, out4, out5, out6, out7);
    return true;
}

template <typename SampleT, bool SignedCentered>
LJ_NOINLINE void idct_1block_wasm128_core(const int16_t* c, const QuantTableData& q,
                                          SampleT* out, size_t stride, BlockSparsity sp) noexcept {
    v128_t out0, out1, out2, out3, out4, out5, out6, out7;
    if (!compute_1block_outputs_wasm128(c, q, sp, out0, out1, out2, out3, out4, out5, out6, out7)) [[unlikely]] {
        if constexpr (SignedCentered) scalar::idct_8x8_islow_i8(c, q.values, out, stride);
        else scalar::idct_8x8_islow_u8(c, q.values, out, stride);
        return;
    }
    v128_t q04 = wasm_i8x16_narrow_i16x8(out0, out4);
    v128_t q15 = wasm_i8x16_narrow_i16x8(out1, out5);
    v128_t q26 = wasm_i8x16_narrow_i16x8(out2, out6);
    v128_t q37 = wasm_i8x16_narrow_i16x8(out3, out7);
    if constexpr (!SignedCentered) {
        const v128_t center = wasm_i8x16_splat(-128);
        q04 = wasm_i8x16_add(q04, center);
        q15 = wasm_i8x16_add(q15, center);
        q26 = wasm_i8x16_add(q26, center);
        q37 = wasm_i8x16_add(q37, center);
    }
    const v128_t u0 = unpacklo8(q04, q15), u1 = unpackhi8(q04, q15);
    const v128_t u2 = unpacklo8(q26, q37), u3 = unpackhi8(q26, q37);
    const v128_t v0 = unpacklo16(u0, u2), v1 = unpackhi16(u0, u2);
    const v128_t v2 = unpacklo16(u1, u3), v3 = unpackhi16(u1, u3);
    const v128_t row01 = unpacklo32(v0, v2), row23 = unpackhi32(v0, v2);
    const v128_t row45 = unpacklo32(v1, v3), row67 = unpackhi32(v1, v3);

    auto store_pair = [&](v128_t r, size_t r0) noexcept {
        wasm_v128_store64_lane(out + (r0 + 0u) * stride, r, 0);
        wasm_v128_store64_lane(out + (r0 + 1u) * stride, r, 1);
    };
    store_pair(row01, 0u);
    store_pair(row23, 2u);
    store_pair(row45, 4u);
    store_pair(row67, 6u);
}

template <typename SampleT>
LJ_FORCE_INLINE uint64_t dc_only_fill_u64(int16_t dc, uint16_t q0) noexcept {
    const int32_t s = static_cast<int32_t>((static_cast<int64_t>(dc) * q0 + 4) >> 3);
    if constexpr (std::is_signed_v<SampleT>) {
        return static_cast<uint64_t>(static_cast<uint8_t>(::litejpeg::detail::clamp_i8(s))) * 0x0101010101010101ULL;
    } else {
        return static_cast<uint64_t>(::litejpeg::detail::clamp_u8(s + 128)) * 0x0101010101010101ULL;
    }
}

template <typename SampleT>
LJ_FORCE_INLINE void idct_1block_wasm128(const int16_t* c, const QuantTableData& q,
                                         SampleT* out, size_t stride, BlockSparsity sp) noexcept {
    if (sp == BlockSparsity::DcOnly) {
        const uint64_t fill = dc_only_fill_u64<SampleT>(c[0], q.values[0]);
        for (size_t r = 0; r < 8u; ++r) std::memcpy(out + r * stride, &fill, 8u);
        return;
    }
    idct_1block_wasm128_core<SampleT, std::is_signed_v<SampleT>>(c, q, out, stride, sp);
}

LJ_FORCE_INLINE BlockSparsity classify_block_wasm128(const int16_t* c) noexcept {
    const v128_t r0 = wasm_v128_load(c + 0),  r1 = wasm_v128_load(c + 8);
    const v128_t r2 = wasm_v128_load(c + 16), r3 = wasm_v128_load(c + 24);
    const v128_t r4 = wasm_v128_load(c + 32), r5 = wasm_v128_load(c + 40);
    const v128_t r6 = wasm_v128_load(c + 48), r7 = wasm_v128_load(c + 56);

    const v128_t r0_ac = wasm_i16x8_replace_lane(r0, 0, 0);
    const v128_t lo_or = wasm_v128_or(wasm_v128_or(r0_ac, r1), wasm_v128_or(r2, r3));
    const v128_t hi_or = wasm_v128_or(wasm_v128_or(r4, r5), wasm_v128_or(r6, r7));
    const bool hi_zero = !wasm_v128_any_true(hi_or);
    if (hi_zero && !wasm_v128_any_true(lo_or)) return BlockSparsity::DcOnly;

    v128_t max_abs = wasm_u16x8_max(
        wasm_u16x8_max(wasm_i16x8_abs(r0_ac), wasm_i16x8_abs(r1)),
        wasm_u16x8_max(wasm_i16x8_abs(r2),    wasm_i16x8_abs(r3)));
    if (!hi_zero) {
        const v128_t m45 = wasm_u16x8_max(wasm_i16x8_abs(r4), wasm_i16x8_abs(r5));
        const v128_t m67 = wasm_u16x8_max(wasm_i16x8_abs(r6), wasm_i16x8_abs(r7));
        max_abs = wasm_u16x8_max(max_abs, wasm_u16x8_max(m45, m67));
    }
    const bool ac_i8 = !wasm_v128_any_true(wasm_u16x8_sub_sat(max_abs, wasm_u16x8_splat(127)));
    if (hi_zero) {
        if (ac_i8) {
            const v128_t r23 = wasm_v128_or(r2, r3);
            const v128_t mask27 = wasm_i16x8_const(0, 0, -1, -1, -1, -1, -1, -1);
            if (!wasm_v128_any_true(r23) && !wasm_v128_any_true(wasm_v128_and(wasm_v128_or(r0, r1), mask27))) {
                return BlockSparsity::Sparse2x2;
            }
        }
        const v128_t mask47 = wasm_i16x8_const(0, 0, 0, 0, -1, -1, -1, -1);
        const v128_t lo_all = wasm_v128_or(wasm_v128_or(r0, r1), wasm_v128_or(r2, r3));
        if (!wasm_v128_any_true(wasm_v128_and(lo_all, mask47))) {
            return ac_i8 ? BlockSparsity::Sparse4x4 : BlockSparsity::Sparse4x4Wide;
        }
    }
    return ac_i8 ? BlockSparsity::Full8x8 : BlockSparsity::Full8x8Wide;
}

template <bool SignedCentered>
LJ_NOINLINE void idct_1block_to_i16_wasm128(const int16_t* c, const QuantTableData& q,
                                            BlockSparsity sp, v128_t rows[8]) noexcept {
    auto dc_i16 = [&q](int16_t c0) noexcept -> int16_t {
        const int32_t s = static_cast<int32_t>((static_cast<int64_t>(c0) * q.values[0] + 4) >> 3);
        if constexpr (SignedCentered) return static_cast<int16_t>(::litejpeg::detail::clamp_i8(s));
        else return static_cast<int16_t>(::litejpeg::detail::clamp_u8(s + 128));
    };
    if (sp == BlockSparsity::DcOnly) {
        const v128_t row = wasm_i16x8_splat(dc_i16(c[0]));
        for (uint32_t r = 0; r < 8u; ++r) rows[r] = row;
        return;
    }
    v128_t out0, out1, out2, out3, out4, out5, out6, out7;
    if (compute_1block_outputs_wasm128(c, q, sp, out0, out1, out2, out3, out4, out5, out6, out7)) {
        transpose_8x8_1block_i16_wasm128(out0, out1, out2, out3, out4, out5, out6, out7,
                                         rows[0], rows[1], rows[2], rows[3], rows[4], rows[5], rows[6], rows[7]);
        const v128_t c_min = wasm_i16x8_splat(-128), c_max = wasm_i16x8_splat(127), c_128 = wasm_i16x8_splat(128);
        for (uint32_t r = 0; r < 8u; ++r) {
            v128_t clamped = wasm_i16x8_max(wasm_i16x8_min(rows[r], c_max), c_min);
            if constexpr (!SignedCentered) clamped = wasm_i16x8_add(clamped, c_128);
            rows[r] = clamped;
        }
        return;
    }
    using SampleT = std::conditional_t<SignedCentered, int8_t, uint8_t>;
    alignas(16) SampleT tmp[64];
    if constexpr (SignedCentered) scalar::idct_8x8_islow_i8(c, q.values, tmp, 8u);
    else scalar::idct_8x8_islow_u8(c, q.values, tmp, 8u);
    for (uint32_t r = 0; r < 8u; ++r) {
        rows[r] = SignedCentered ? wasm_i16x8_load8x8(tmp + r * 8u) : wasm_u16x8_load8x8(tmp + r * 8u);
    }
}

template <typename T>
LJ_FORCE_INLINE uint8_t dc_reduced_byte_wasm128(int16_t dc, uint16_t q0) noexcept {
    const int32_t s = static_cast<int32_t>((static_cast<int64_t>(dc) * q0 + 4) >> 3);
    if constexpr (std::is_signed_v<T>) return static_cast<uint8_t>(::litejpeg::detail::clamp_i8(s));
    else return ::litejpeg::detail::clamp_u8(s + 128);
}

LJ_FORCE_INLINE v128_t pair_words_128(v128_t a, v128_t b) noexcept {
    return wasm_i16x8_shuffle(a, b, 0, 8, 2, 10, 4, 12, 6, 14);
}

template <int Shift>
LJ_FORCE_INLINE void reduced_4x4_pass_128(v128_t dc, v128_t f1, v128_t f2, v128_t f3,
                                          v128_t f5, v128_t f6, v128_t f7, v128_t (&out)[4]) noexcept {
    const v128_t base  = wasm_i32x4_add(wasm_i32x4_shl(dc, 14), wasm_i32x4_splat(1 << (Shift - 1)));
    const v128_t even  = wasm_i32x4_dot_i16x8(pair_words_128(f2, f6), pack16_v128(15137, -6270));
    const v128_t f13   = pair_words_128(f1, f3);
    const v128_t f57   = pair_words_128(f5, f7);
    const v128_t outer = wasm_i32x4_add(wasm_i32x4_dot_i16x8(f13, pack16_v128(20995, 7373)),
                                        wasm_i32x4_dot_i16x8(f57, pack16_v128(-4926, -4176)));
    const v128_t inner = wasm_i32x4_add(wasm_i32x4_dot_i16x8(f13, pack16_v128(8697, -17799)),
                                        wasm_i32x4_dot_i16x8(f57, pack16_v128(11893, -1730)));
    const v128_t plus  = wasm_i32x4_add(base, even);
    const v128_t minus = wasm_i32x4_sub(base, even);
    out[0] = wasm_i32x4_shr(wasm_i32x4_add(plus, outer), Shift);
    out[3] = wasm_i32x4_shr(wasm_i32x4_sub(plus, outer), Shift);
    out[1] = wasm_i32x4_shr(wasm_i32x4_add(minus, inner), Shift);
    out[2] = wasm_i32x4_shr(wasm_i32x4_sub(minus, inner), Shift);
}

LJ_FORCE_INLINE void transpose_4x4_s32_wasm128(const v128_t in[4], v128_t out[4]) noexcept {
    const v128_t a = unpacklo32(in[0], in[1]), b = unpacklo32(in[2], in[3]);
    const v128_t d = unpackhi32(in[0], in[1]), e = unpackhi32(in[2], in[3]);
    out[0] = unpacklo64(a, b); out[1] = unpackhi64(a, b);
    out[2] = unpacklo64(d, e); out[3] = unpackhi64(d, e);
}

LJ_FORCE_INLINE bool any_s32_over_16383(v128_t mag) noexcept {
    return wasm_v128_any_true(wasm_i32x4_gt(mag, wasm_i32x4_splat(16383)));
}

LJ_FORCE_INLINE bool reduced_4x4_pass1_1block_wasm128(const int16_t* c, const QuantTableData& q,
                                                      BlockSparsity sp, v128_t (&cols)[8]) noexcept {
    const v128_t zero = wasm_i64x2_splat(0);
    const bool fast_16k = q.ac_i8_safe && is_ac_i8_bounded(sp) &&
        static_cast<uint32_t>(static_cast<int32_t>(c[0]) + q.dc_safe_limit) <=
        static_cast<uint32_t>(q.dc_safe_limit) * 2u;

    if (is_sparse_4x4(sp)) {
        v128_t lo[4];
        if (fast_16k) {
            for (unsigned r = 0; r < 4u; ++r) {
                lo[r] = wasm_i32x4_extend_low_i16x8(wasm_i16x8_mul(wasm_v128_load64_zero(c + 8u * r),
                                                                    wasm_v128_load64_zero(q.values + 8u * r)));
            }
        } else {
            v128_t mag = zero;
            for (unsigned r = 0; r < 4u; ++r) {
                lo[r] = wasm_i32x4_mul(wasm_i32x4_load16x4(c + 8u * r), wasm_u32x4_load16x4(q.values + 8u * r));
                mag = wasm_i32x4_max(mag, wasm_i32x4_abs(lo[r]));
            }
            if (any_s32_over_16383(mag)) return false;
        }
        v128_t w[4];
        reduced_4x4_pass_128<12>(lo[0], lo[1], lo[2], lo[3], zero, zero, zero, w);
        const v128_t mag01 = wasm_i32x4_max(wasm_i32x4_abs(w[0]), wasm_i32x4_abs(w[1]));
        const v128_t mag23 = wasm_i32x4_max(wasm_i32x4_abs(w[2]), wasm_i32x4_abs(w[3]));
        if (any_s32_over_16383(wasm_i32x4_max(mag01, mag23))) return false;
        transpose_4x4_s32_wasm128(w, cols);
        cols[4] = cols[5] = cols[6] = cols[7] = zero;
        return true;
    }

    v128_t lo[8]{}, hi[8]{};
    static constexpr unsigned kRows[7]{0, 1, 2, 3, 5, 6, 7};
    if (fast_16k) {
        for (unsigned r : kRows) {
            const v128_t pv = wasm_i16x8_mul(wasm_v128_load(c + 8u * r), wasm_v128_load(q.values + 8u * r));
            lo[r] = wasm_i32x4_extend_low_i16x8(pv);
            hi[r] = wasm_i32x4_extend_high_i16x8(pv);
        }
    } else {
        v128_t mag = zero;
        for (unsigned r : kRows) {
            const v128_t c8 = wasm_v128_load(c + 8u * r), q8 = wasm_v128_load(q.values + 8u * r);
            lo[r] = wasm_i32x4_mul(wasm_i32x4_extend_low_i16x8(c8), wasm_u32x4_extend_low_u16x8(q8));
            hi[r] = wasm_i32x4_mul(wasm_i32x4_extend_high_i16x8(c8), wasm_u32x4_extend_high_u16x8(q8));
            mag = wasm_i32x4_max(mag, wasm_i32x4_max(wasm_i32x4_abs(lo[r]), wasm_i32x4_abs(hi[r])));
        }
        if (any_s32_over_16383(mag)) return false;
    }
    v128_t wlo[4], whi[4];
    reduced_4x4_pass_128<12>(lo[0], lo[1], lo[2], lo[3], lo[5], lo[6], lo[7], wlo);
    reduced_4x4_pass_128<12>(hi[0], hi[1], hi[2], hi[3], hi[5], hi[6], hi[7], whi);
    const v128_t mag_lo = wasm_i32x4_max(wasm_i32x4_max(wasm_i32x4_abs(wlo[0]), wasm_i32x4_abs(wlo[1])),
                                         wasm_i32x4_max(wasm_i32x4_abs(wlo[2]), wasm_i32x4_abs(wlo[3])));
    const v128_t mag_hi = wasm_i32x4_max(wasm_i32x4_max(wasm_i32x4_abs(whi[0]), wasm_i32x4_abs(whi[1])),
                                         wasm_i32x4_max(wasm_i32x4_abs(whi[2]), wasm_i32x4_abs(whi[3])));
    if (any_s32_over_16383(wasm_i32x4_max(mag_lo, mag_hi))) return false;
    transpose_4x4_s32_wasm128(wlo, cols);
    transpose_4x4_s32_wasm128(whi, cols + 4);
    return true;
}

template <typename T>
LJ_FORCE_INLINE v128_t pack_4x4_bytes_wasm128(const v128_t cols[8]) noexcept {
    v128_t w[4];
    reduced_4x4_pass_128<19>(cols[0], cols[1], cols[2], cols[3], cols[5], cols[6], cols[7], w);
    v128_t bytes = wasm_i8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(w[0], w[1]),
                                           wasm_i16x8_narrow_i32x4(w[2], w[3]));
    if constexpr (!std::is_signed_v<T>) bytes = wasm_v128_xor(bytes, wasm_i8x16_splat(-128));
    return wasm_i8x16_swizzle(bytes, wasm_i8x16_const(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
}

template <typename T>
LJ_NOINLINE void idct_4x4_1block_wasm128(const int16_t* c, const QuantTableData& q,
                                         T* out, size_t stride, BlockSparsity sp) noexcept {
    if (sp == BlockSparsity::DcOnly) {
        const uint32_t fill = static_cast<uint32_t>(dc_reduced_byte_wasm128<T>(c[0], q.values[0])) * 0x01010101u;
        for (size_t r = 0; r < 4u; ++r) std::memcpy(out + r * stride, &fill, 4u);
        return;
    }
    v128_t cols[8];
    if (!reduced_4x4_pass1_1block_wasm128(c, q, sp, cols)) [[unlikely]] {
        if constexpr (std::is_signed_v<T>) scalar::idct_4x4_islow_i8(c, q.values, out, stride);
        else scalar::idct_4x4_islow_u8(c, q.values, out, stride);
        return;
    }
    const v128_t samples = pack_4x4_bytes_wasm128<T>(cols);
    wasm_v128_store32_lane(out + 0u * stride, samples, 0);
    wasm_v128_store32_lane(out + 1u * stride, samples, 1);
    wasm_v128_store32_lane(out + 2u * stride, samples, 2);
    wasm_v128_store32_lane(out + 3u * stride, samples, 3);
}

template <typename T>
LJ_NOINLINE void idct_4x4_2blocks_wasm128(const int16_t* cA, const int16_t* cB, const QuantTableData& q,
                                          T* out, size_t stride, BlockSparsity spA, BlockSparsity spB) noexcept {
    if (spA == BlockSparsity::DcOnly && spB == BlockSparsity::DcOnly) {
        const uint32_t fA = static_cast<uint32_t>(dc_reduced_byte_wasm128<T>(cA[0], q.values[0])) * 0x01010101u;
        const uint32_t fB = static_cast<uint32_t>(dc_reduced_byte_wasm128<T>(cB[0], q.values[0])) * 0x01010101u;
        const uint64_t fAB = static_cast<uint64_t>(fA) | (static_cast<uint64_t>(fB) << 32);
        for (size_t r = 0; r < 4u; ++r) std::memcpy(out + r * stride, &fAB, 8u);
        return;
    }
    if (spA == BlockSparsity::DcOnly || spB == BlockSparsity::DcOnly) {
        idct_4x4_1block_wasm128<T>(cA, q, out + 0, stride, spA);
        idct_4x4_1block_wasm128<T>(cB, q, out + 4, stride, spB);
        return;
    }
    v128_t colsA[8], colsB[8];
    if (!reduced_4x4_pass1_1block_wasm128(cA, q, spA, colsA) ||
        !reduced_4x4_pass1_1block_wasm128(cB, q, spB, colsB)) [[unlikely]] {
        idct_4x4_1block_wasm128<T>(cA, q, out + 0, stride, spA);
        idct_4x4_1block_wasm128<T>(cB, q, out + 4, stride, spB);
        return;
    }
    const v128_t sA  = pack_4x4_bytes_wasm128<T>(colsA);
    const v128_t sB  = pack_4x4_bytes_wasm128<T>(colsB);
    const v128_t r01 = unpacklo32(sA, sB);
    const v128_t r23 = unpackhi32(sA, sB);
    wasm_v128_store64_lane(out + 0u * stride, r01, 0);
    wasm_v128_store64_lane(out + 1u * stride, r01, 1);
    wasm_v128_store64_lane(out + 2u * stride, r23, 0);
    wasm_v128_store64_lane(out + 3u * stride, r23, 1);
}

template <int Shift>
LJ_FORCE_INLINE void reduced_2x2_pass_128(v128_t f0, v128_t f1, v128_t f3, v128_t f5, v128_t f7,
                                          v128_t& w0, v128_t& w1) noexcept {
    const v128_t base = wasm_i32x4_add(wasm_i32x4_shl(f0, 15), wasm_i32x4_splat(1 << (Shift - 1)));
    const v128_t odd  = wasm_i32x4_add(
        wasm_i32x4_dot_i16x8(pair_words_128(f1, f3), pack16_v128(29692, -10426)),
        wasm_i32x4_dot_i16x8(pair_words_128(f5, f7), pack16_v128(6967, -5906)));
    w0 = wasm_i32x4_shr(wasm_i32x4_add(base, odd), Shift);
    w1 = wasm_i32x4_shr(wasm_i32x4_sub(base, odd), Shift);
}

LJ_FORCE_INLINE bool reduced_2x2_pass1_1block_wasm128(const int16_t* c, const QuantTableData& q,
                                                      BlockSparsity sp,
                                                      v128_t& w0_lo, v128_t& w0_hi,
                                                      v128_t& w1_lo, v128_t& w1_hi) noexcept {
    const v128_t zero = wasm_i64x2_splat(0);
    const bool fast_16k = q.ac_i8_safe && is_ac_i8_bounded(sp) &&
        static_cast<uint32_t>(static_cast<int32_t>(c[0]) + q.dc_safe_limit) <=
        static_cast<uint32_t>(q.dc_safe_limit) * 2u;

    if (is_sparse_2x2(sp)) {
        v128_t f0, f1;
        if (fast_16k) {
            f0 = wasm_i32x4_extend_low_i16x8(wasm_i16x8_mul(wasm_v128_load64_zero(c + 0), wasm_v128_load64_zero(q.values + 0)));
            f1 = wasm_i32x4_extend_low_i16x8(wasm_i16x8_mul(wasm_v128_load64_zero(c + 8), wasm_v128_load64_zero(q.values + 8)));
        } else {
            f0 = wasm_i32x4_mul(wasm_i32x4_load16x4(c + 0), wasm_u32x4_load16x4(q.values + 0));
            f1 = wasm_i32x4_mul(wasm_i32x4_load16x4(c + 8), wasm_u32x4_load16x4(q.values + 8));
            if (any_s32_over_16383(wasm_i32x4_max(wasm_i32x4_abs(f0), wasm_i32x4_abs(f1)))) return false;
        }
        reduced_2x2_pass_128<13>(f0, f1, zero, zero, zero, w0_lo, w1_lo);
        if (any_s32_over_16383(wasm_i32x4_max(wasm_i32x4_abs(w0_lo), wasm_i32x4_abs(w1_lo)))) return false;
        w0_hi = w1_hi = zero;
        return true;
    }

    v128_t lo[8]{}, hi[8]{};
    static constexpr unsigned kRows[5]{0, 1, 3, 5, 7};
    if (fast_16k) {
        for (unsigned r : kRows) {
            const v128_t pv = wasm_i16x8_mul(wasm_v128_load(c + 8u * r), wasm_v128_load(q.values + 8u * r));
            lo[r] = wasm_i32x4_extend_low_i16x8(pv);
            hi[r] = wasm_i32x4_extend_high_i16x8(pv);
        }
    } else {
        v128_t mag = zero;
        for (unsigned r : kRows) {
            const v128_t c8 = wasm_v128_load(c + 8u * r), q8 = wasm_v128_load(q.values + 8u * r);
            lo[r] = wasm_i32x4_mul(wasm_i32x4_extend_low_i16x8(c8), wasm_u32x4_extend_low_u16x8(q8));
            hi[r] = wasm_i32x4_mul(wasm_i32x4_extend_high_i16x8(c8), wasm_u32x4_extend_high_u16x8(q8));
            mag = wasm_i32x4_max(mag, wasm_i32x4_max(wasm_i32x4_abs(lo[r]), wasm_i32x4_abs(hi[r])));
        }
        if (any_s32_over_16383(mag)) return false;
    }
    reduced_2x2_pass_128<13>(lo[0], lo[1], lo[3], lo[5], lo[7], w0_lo, w1_lo);
    reduced_2x2_pass_128<13>(hi[0], hi[1], hi[3], hi[5], hi[7], w0_hi, w1_hi);
    const v128_t mag_lo = wasm_i32x4_max(wasm_i32x4_abs(w0_lo), wasm_i32x4_abs(w1_lo));
    const v128_t mag_hi = wasm_i32x4_max(wasm_i32x4_abs(w0_hi), wasm_i32x4_abs(w1_hi));
    return !any_s32_over_16383(wasm_i32x4_max(mag_lo, mag_hi));
}

template <typename T>
LJ_NOINLINE void idct_2x2_1block_wasm128(const int16_t* c, const QuantTableData& q,
                                         T* out, size_t stride, BlockSparsity sp) noexcept {
    if (sp == BlockSparsity::DcOnly) {
        const uint8_t b = dc_reduced_byte_wasm128<T>(c[0], q.values[0]);
        const uint16_t fill = static_cast<uint16_t>(static_cast<uint32_t>(b) * 0x0101u);
        std::memcpy(out + 0u * stride, &fill, 2u);
        std::memcpy(out + 1u * stride, &fill, 2u);
        return;
    }
    v128_t w0_lo, w0_hi, w1_lo, w1_hi;
    if (!reduced_2x2_pass1_1block_wasm128(c, q, sp, w0_lo, w0_hi, w1_lo, w1_hi)) [[unlikely]] {
        if constexpr (std::is_signed_v<T>) scalar::idct_2x2_islow_i8(c, q.values, out, stride);
        else scalar::idct_2x2_islow_u8(c, q.values, out, stride);
        return;
    }
    const v128_t u0_lo = unpacklo32(w0_lo, w1_lo), u1_lo = unpackhi32(w0_lo, w1_lo);
    const v128_t u0_hi = unpacklo32(w0_hi, w1_hi), u1_hi = unpackhi32(w0_hi, w1_hi);
    v128_t out0, out1;
    reduced_2x2_pass_128<20>(unpacklo64(u0_lo, u0_lo), unpackhi64(u0_lo, u0_lo),
                             unpackhi64(u1_lo, u1_lo), unpackhi64(u0_hi, u0_hi),
                             unpackhi64(u1_hi, u1_hi), out0, out1);
    v128_t bytes = wasm_i8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(out0, out1), wasm_i64x2_splat(0));
    if constexpr (!std::is_signed_v<T>) bytes = wasm_v128_xor(bytes, wasm_i8x16_splat(-128));
    bytes = wasm_i8x16_swizzle(bytes, wasm_i8x16_const(0, 4, 1, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1));
    const uint32_t packed = wasm_u32x4_extract_lane(bytes, 0);
    const uint16_t row0   = static_cast<uint16_t>(packed & 0xFFFFu);
    const uint16_t row1   = static_cast<uint16_t>(packed >> 16);
    std::memcpy(out + 0u * stride, &row0, 2u);
    std::memcpy(out + 1u * stride, &row1, 2u);
}

template <typename T>
LJ_NOINLINE void idct_2x2_2blocks_wasm128(const int16_t* cA, const int16_t* cB, const QuantTableData& q,
                                          T* out, size_t stride, BlockSparsity spA, BlockSparsity spB) noexcept {
    if (spA == BlockSparsity::DcOnly && spB == BlockSparsity::DcOnly) {
        const uint16_t fA = static_cast<uint16_t>(static_cast<uint32_t>(dc_reduced_byte_wasm128<T>(cA[0], q.values[0])) * 0x0101u);
        const uint16_t fB = static_cast<uint16_t>(static_cast<uint32_t>(dc_reduced_byte_wasm128<T>(cB[0], q.values[0])) * 0x0101u);
        const uint32_t fAB = static_cast<uint32_t>(fA) | (static_cast<uint32_t>(fB) << 16);
        std::memcpy(out + 0u * stride, &fAB, 4u);
        std::memcpy(out + 1u * stride, &fAB, 4u);
        return;
    }
    if (spA == BlockSparsity::DcOnly || spB == BlockSparsity::DcOnly) {
        idct_2x2_1block_wasm128<T>(cA, q, out + 0, stride, spA);
        idct_2x2_1block_wasm128<T>(cB, q, out + 2, stride, spB);
        return;
    }
    v128_t w0A_lo, w0A_hi, w1A_lo, w1A_hi, w0B_lo, w0B_hi, w1B_lo, w1B_hi;
    if (!reduced_2x2_pass1_1block_wasm128(cA, q, spA, w0A_lo, w0A_hi, w1A_lo, w1A_hi) ||
        !reduced_2x2_pass1_1block_wasm128(cB, q, spB, w0B_lo, w0B_hi, w1B_lo, w1B_hi)) [[unlikely]] {
        idct_2x2_1block_wasm128<T>(cA, q, out + 0, stride, spA);
        idct_2x2_1block_wasm128<T>(cB, q, out + 2, stride, spB);
        return;
    }
    const v128_t u0A_lo = unpacklo32(w0A_lo, w1A_lo), u1A_lo = unpackhi32(w0A_lo, w1A_lo);
    const v128_t u0A_hi = unpacklo32(w0A_hi, w1A_hi), u1A_hi = unpackhi32(w0A_hi, w1A_hi);
    const v128_t u0B_lo = unpacklo32(w0B_lo, w1B_lo), u1B_lo = unpackhi32(w0B_lo, w1B_lo);
    const v128_t u0B_hi = unpacklo32(w0B_hi, w1B_hi), u1B_hi = unpackhi32(w0B_hi, w1B_hi);
    v128_t out0, out1;
    reduced_2x2_pass_128<20>(unpacklo64(u0A_lo, u0B_lo), unpackhi64(u0A_lo, u0B_lo),
                             unpackhi64(u1A_lo, u1B_lo), unpackhi64(u0A_hi, u0B_hi),
                             unpackhi64(u1A_hi, u1B_hi), out0, out1);
    v128_t bytes = wasm_i8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(out0, out1), wasm_i64x2_splat(0));
    if constexpr (!std::is_signed_v<T>) bytes = wasm_v128_xor(bytes, wasm_i8x16_splat(-128));
    bytes = wasm_i8x16_swizzle(bytes, wasm_i8x16_const(0, 4, 2, 6, 1, 5, 3, 7, -1, -1, -1, -1, -1, -1, -1, -1));
    wasm_v128_store32_lane(out + 0u * stride, bytes, 0);
    wasm_v128_store32_lane(out + 1u * stride, bytes, 1);
}

// Color & Upsampling
LJ_FORCE_INLINE void ycbcr8_chroma_deltas_wasm128(v128_t cb, v128_t cr,
                                                  v128_t& out_dr, v128_t& out_dg, v128_t& out_db) noexcept {
    out_dr = wasm_i16x8_add(cr, wasm_i16x8_q15mulr_sat(cr, wasm_i16x8_splat(13172)));
    out_db = wasm_i16x8_add(cb, wasm_i16x8_q15mulr_sat(cb, wasm_i16x8_splat(25297)));
    const v128_t c_gp = pack16_v128(18734, static_cast<int16_t>(-22554));
    const v128_t c_h  = wasm_i32x4_splat(32768);
    const v128_t m_lo = wasm_i32x4_shr(wasm_i32x4_add(wasm_i32x4_dot_i16x8(unpacklo16(cr, cb), c_gp), c_h), 16);
    const v128_t m_hi = wasm_i32x4_shr(wasm_i32x4_add(wasm_i32x4_dot_i16x8(unpackhi16(cr, cb), c_gp), c_h), 16);
    out_dg = wasm_i16x8_sub(wasm_i16x8_narrow_i32x4(m_lo, m_hi), cr);
}

LJ_FORCE_INLINE void ycbcr8_i16_to_rgb8_i16_wasm128(v128_t y, v128_t cb, v128_t cr,
                                                    v128_t& r, v128_t& g, v128_t& b) noexcept {
    v128_t dr, dg, db;
    ycbcr8_chroma_deltas_wasm128(cb, cr, dr, dg, db);
    r = wasm_i16x8_add(y, dr);
    g = wasm_i16x8_add(y, dg);
    b = wasm_i16x8_add(y, db);
}

template <PixelFormat Fmt>
LJ_FORCE_INLINE void store_16px_packed_wasm128(v128_t r, v128_t g, v128_t b, uint8_t* dst) noexcept {
    if constexpr (Fmt == PixelFormat::RGBA32 || Fmt == PixelFormat::BGRA32) {
        if constexpr (Fmt == PixelFormat::BGRA32) {
            const v128_t t = r; r = b; b = t;
        }
        const v128_t a = wasm_i8x16_splat(-1);
        const v128_t rg_lo = unpacklo8(r, g), rg_hi = unpackhi8(r, g);
        const v128_t ba_lo = unpacklo8(b, a), ba_hi = unpackhi8(b, a);
        wasm_v128_store(dst +  0, unpacklo16(rg_lo, ba_lo));
        wasm_v128_store(dst + 16, unpackhi16(rg_lo, ba_lo));
        wasm_v128_store(dst + 32, unpacklo16(rg_hi, ba_hi));
        wasm_v128_store(dst + 48, unpackhi16(rg_hi, ba_hi));
        return;
    } else {
        if constexpr (Fmt == PixelFormat::BGR24) {
            const v128_t t = r; r = b; b = t;
        }
        const v128_t m_r0 = wasm_i8x16_const( 0,-1,-1,  1,-1,-1,  2,-1,-1,  3,-1,-1,  4,-1,-1,  5);
        const v128_t m_g0 = wasm_i8x16_const(-1, 0,-1, -1, 1,-1, -1, 2,-1, -1, 3,-1, -1, 4,-1, -1);
        const v128_t m_b0 = wasm_i8x16_const(-1,-1, 0, -1,-1, 1, -1,-1, 2, -1,-1, 3, -1,-1, 4, -1);
        const v128_t m_r1 = wasm_i8x16_const(-1,-1, 6, -1,-1, 7, -1,-1, 8, -1,-1, 9, -1,-1,10, -1);
        const v128_t m_g1 = wasm_i8x16_const( 5,-1,-1,  6,-1,-1,  7,-1,-1,  8,-1,-1,  9,-1,-1, 10);
        const v128_t m_b1 = wasm_i8x16_const(-1, 5,-1, -1, 6,-1, -1, 7,-1, -1, 8,-1, -1, 9,-1, -1);
        const v128_t m_r2 = wasm_i8x16_const(-1,11,-1, -1,12,-1, -1,13,-1, -1,14,-1, -1,15,-1, -1);
        const v128_t m_g2 = wasm_i8x16_const(-1,-1,11, -1,-1,12, -1,-1,13, -1,-1,14, -1,-1,15, -1);
        const v128_t m_b2 = wasm_i8x16_const(10,-1,-1, 11,-1,-1, 12,-1,-1, 13,-1,-1, 14,-1,-1, 15);
        wasm_v128_store(dst +  0, wasm_v128_or(wasm_v128_or(wasm_i8x16_swizzle(r, m_r0), wasm_i8x16_swizzle(g, m_g0)), wasm_i8x16_swizzle(b, m_b0)));
        wasm_v128_store(dst + 16, wasm_v128_or(wasm_v128_or(wasm_i8x16_swizzle(r, m_r1), wasm_i8x16_swizzle(g, m_g1)), wasm_i8x16_swizzle(b, m_b1)));
        wasm_v128_store(dst + 32, wasm_v128_or(wasm_v128_or(wasm_i8x16_swizzle(r, m_r2), wasm_i8x16_swizzle(g, m_g2)), wasm_i8x16_swizzle(b, m_b2)));
    }
}

enum class Sampling { Gray, Direct, Box, FancyH, FancyHV };

template <Sampling Mode>
v128_t chroma_tail4(const int8_t* cur, const int8_t* adjacent, uint32_t x, uint32_t width, unsigned n) noexcept {
    if constexpr (Mode == Sampling::Direct) {
        int32_t vals[4]{};
        for (unsigned i = 0; i < n; ++i) vals[i] = cur[x + i];
        return wasm_v128_load(vals);
    } else {
        const unsigned a = x / 2u, b = std::min(a + 1u, width - 1u);
        const v128_t center = wasm_i32x4_make(cur[a], cur[a], cur[b], cur[b]);
        if constexpr (Mode == Sampling::Box) return center;
        const unsigned l = a ? a - 1u : 0u, r = std::min(b + 1u, width - 1u);
        const v128_t neighbor = wasm_i32x4_make(cur[l], cur[b], cur[a], cur[r]);
        auto triple = [](v128_t v) { return wasm_i32x4_add(v, wasm_i32x4_add(v, v)); };
        if constexpr (Mode == Sampling::FancyHV) {
            const v128_t v = wasm_i32x4_add(triple(center), wasm_i32x4_make(adjacent[a], adjacent[a], adjacent[b], adjacent[b]));
            const v128_t w = wasm_i32x4_add(triple(neighbor), wasm_i32x4_make(adjacent[l], adjacent[b], adjacent[a], adjacent[r]));
            return wasm_i32x4_shr(wasm_i32x4_add(wasm_i32x4_add(triple(v), w), wasm_i32x4_const(8, 7, 8, 7)), 4);
        } else {
            return wasm_i32x4_shr(wasm_i32x4_add(wasm_i32x4_add(triple(center), neighbor), wasm_i32x4_const(1, 2, 1, 2)), 2);
        }
    }
}

template <Sampling Mode, PixelFormat Fmt>
unsigned packed_tail4_wasm128(const uint8_t* y, const int8_t* cb, const int8_t* cb_adj,
                              const int8_t* cr, const int8_t* cr_adj, uint8_t* dst,
                              unsigned cw, unsigned x, unsigned stop) noexcept {
    constexpr bool bgr = (Fmt == PixelFormat::BGR24 || Fmt == PixelFormat::BGRA32);
    constexpr unsigned bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    for (; x < stop; x += 4u) {
        const unsigned n = std::min(4u, stop - x);
        uint32_t luma = 0;
        std::memcpy(&luma, y + x, n);
        const v128_t yy = wasm_u32x4_extend_low_u16x8(wasm_u16x8_extend_low_u8x16(wasm_u32x4_make(luma, 0, 0, 0)));
        v128_t red = yy, green = yy, blue = yy;
        if constexpr (Mode != Sampling::Gray) {
            const v128_t u = chroma_tail4<Mode>(cb, cb_adj, x, cw, n);
            const v128_t v = chroma_tail4<Mode>(cr, cr_adj, x, cw, n);
            auto channel = [yy](v128_t delta) noexcept {
                const v128_t val = wasm_i32x4_add(yy, wasm_i32x4_shr(wasm_i32x4_add(delta, wasm_i32x4_splat(32768)), 16));
                return wasm_i32x4_min(wasm_i32x4_max(val, wasm_i32x4_splat(0)), wasm_i32x4_splat(255));
            };
            red   = channel(wasm_i32x4_mul(v, wasm_i32x4_splat(91881)));
            blue  = channel(wasm_i32x4_mul(u, wasm_i32x4_splat(116130)));
            green = channel(wasm_i32x4_add(wasm_i32x4_mul(u, wasm_i32x4_splat(-22554)),
                                           wasm_i32x4_mul(v, wasm_i32x4_splat(-46802))));
        }
        if constexpr (bgr) {
            const v128_t tmp = red; red = blue; blue = tmp;
        }
        v128_t pixels = wasm_v128_or(wasm_v128_or(red, wasm_i32x4_shl(green, 8)),
                                     wasm_v128_or(wasm_i32x4_shl(blue, 16), wasm_i32x4_splat(-16777216)));
        if constexpr (bpp == 3u)
            pixels = wasm_i8x16_swizzle(pixels, wasm_i8x16_const(0,1,2,4,5,6,8,9,10,12,13,14,-1,-1,-1,-1));
        auto* out = dst + static_cast<size_t>(x) * bpp;
        if (n == 4u && bpp == 4u) wasm_v128_store(out, pixels);
        else if (n == 4u) {
            wasm_v128_store64_lane(out, pixels, 0);
            wasm_v128_store32_lane(out + 8, pixels, 2);
        } else {
            std::memcpy(out, &pixels, n * bpp);
        }
    }
    return x;
}

template <Sampling Mode>
LJ_FORCE_INLINE void h_fancy_8_shift_wasm128(v128_t s0, int16_t s_left, int16_t s_right,
                                             v128_t& out_lo, v128_t& out_hi) noexcept {
    constexpr int shift = (Mode == Sampling::FancyHV) ? 4 : 2;
    const v128_t c8 = wasm_i16x8_splat(Mode == Sampling::FancyHV ? 8 : 1);
    const v128_t c7 = wasm_i16x8_splat(Mode == Sampling::FancyHV ? 7 : 2);
    const v128_t sm1 = wasm_i16x8_shuffle(wasm_i16x8_splat(s_left), s0, 7, 8, 9, 10, 11, 12, 13, 14);
    const v128_t sp1 = wasm_i16x8_shuffle(s0, wasm_i16x8_splat(s_right), 1, 2, 3, 4, 5, 6, 7, 8);
    const v128_t s3  = wasm_i16x8_add(s0, wasm_i16x8_shl(s0, 1));
    const v128_t ev  = wasm_i16x8_shr(wasm_i16x8_add(wasm_i16x8_add(s3, sm1), c8), shift);
    const v128_t od  = wasm_i16x8_shr(wasm_i16x8_add(wasm_i16x8_add(s3, sp1), c7), shift);
    out_lo = unpacklo16(ev, od);
    out_hi = unpackhi16(ev, od);
}

template <Sampling Mode, PixelFormat Fmt>
LJ_NOINLINE void packed_range_wasm128_fmt(const uint8_t* LJ_RESTRICT y,
                                          const int8_t* LJ_RESTRICT cb, const int8_t* LJ_RESTRICT cb_adj,
                                          const int8_t* LJ_RESTRICT cr, const int8_t* LJ_RESTRICT cr_adj,
                                          uint8_t* LJ_RESTRICT dst, unsigned cw, unsigned width,
                                          unsigned begin, unsigned end) noexcept {
    constexpr unsigned ratio = (Mode == Sampling::Gray || Mode == Sampling::Direct) ? 1u : 2u;
    constexpr unsigned bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    unsigned x = ratio * begin;
    const unsigned limit = std::min(width, ratio * end);
    if (x >= limit) return;

    if constexpr (Mode == Sampling::Gray) {
        for (; x + 16u <= limit; x += 16u) {
            const v128_t yv = wasm_v128_load(y + x);
            store_16px_packed_wasm128<Fmt>(yv, yv, yv, dst + static_cast<size_t>(x) * bpp);
        }
    } else if constexpr (Mode == Sampling::Direct) {
        for (; x + 16u <= limit; x += 16u) {
            const v128_t yv  = wasm_v128_load(y + x);
            const v128_t cbv = wasm_v128_load(cb + x);
            const v128_t crv = wasm_v128_load(cr + x);
            v128_t r0, g0, b0, r1, g1, b1;
            ycbcr8_i16_to_rgb8_i16_wasm128(wasm_u16x8_extend_low_u8x16(yv), wasm_i16x8_extend_low_i8x16(cbv),
                                           wasm_i16x8_extend_low_i8x16(crv), r0, g0, b0);
            ycbcr8_i16_to_rgb8_i16_wasm128(wasm_u16x8_extend_high_u8x16(yv), wasm_i16x8_extend_high_i8x16(cbv),
                                           wasm_i16x8_extend_high_i8x16(crv), r1, g1, b1);
            store_16px_packed_wasm128<Fmt>(wasm_u8x16_narrow_i16x8(r0, r1), wasm_u8x16_narrow_i16x8(g0, g1),
                                           wasm_u8x16_narrow_i16x8(b0, b1), dst + static_cast<size_t>(x) * bpp);
        }
    } else if constexpr (Mode == Sampling::Box) {
        for (; x + 16u <= limit && (x / 2u) + 8u <= cw; x += 16u) {
            const unsigned a = x / 2u;
            const v128_t yv = wasm_v128_load(y + x);
            const v128_t u8 = wasm_i16x8_load8x8(cb + a);
            const v128_t v8 = wasm_i16x8_load8x8(cr + a);
            v128_t dr, dg, db;
            ycbcr8_chroma_deltas_wasm128(u8, v8, dr, dg, db);
            const v128_t y_lo = wasm_u16x8_extend_low_u8x16(yv);
            const v128_t y_hi = wasm_u16x8_extend_high_u8x16(yv);
            store_16px_packed_wasm128<Fmt>(
                wasm_u8x16_narrow_i16x8(wasm_i16x8_add(y_lo, unpacklo16(dr, dr)), wasm_i16x8_add(y_hi, unpackhi16(dr, dr))),
                wasm_u8x16_narrow_i16x8(wasm_i16x8_add(y_lo, unpacklo16(dg, dg)), wasm_i16x8_add(y_hi, unpackhi16(dg, dg))),
                wasm_u8x16_narrow_i16x8(wasm_i16x8_add(y_lo, unpacklo16(db, db)), wasm_i16x8_add(y_hi, unpackhi16(db, db))),
                dst + static_cast<size_t>(x) * bpp);
        }
    } else {
        unsigned c_x = begin;
        const unsigned c_end = std::min(end, cw);
        if (c_x < c_end && cw >= 2u && limit >= 2u) {
            if (c_x == 0u) {
                int8_t cb2[2], cr2[2];
                if constexpr (Mode == Sampling::FancyHV) {
                    const int32_t s_cb0 = 3 * cb[0] + cb_adj[0], s_cb1 = 3 * cb[1] + cb_adj[1];
                    const int32_t s_cr0 = 3 * cr[0] + cr_adj[0], s_cr1 = 3 * cr[1] + cr_adj[1];
                    cb2[0] = static_cast<int8_t>((4 * s_cb0 + 8) >> 4);
                    cb2[1] = static_cast<int8_t>((3 * s_cb0 + s_cb1 + 7) >> 4);
                    cr2[0] = static_cast<int8_t>((4 * s_cr0 + 8) >> 4);
                    cr2[1] = static_cast<int8_t>((3 * s_cr0 + s_cr1 + 7) >> 4);
                } else {
                    cb2[0] = cb[0]; cb2[1] = static_cast<int8_t>((3 * cb[0] + cb[1] + 2) >> 2);
                    cr2[0] = cr[0]; cr2[1] = static_cast<int8_t>((3 * cr[0] + cr[1] + 2) >> 2);
                }
                scalar::ycbcr_to_packed_row(y, cb2, cr2, dst, 2u, Fmt);
                c_x = 1u;
            }
            const unsigned max_simd_end = (c_end < cw) ? c_end : (cw - 1u);
            auto vsum8 = [&](const int8_t* p, const int8_t* adj, unsigned pos) noexcept {
                const v128_t c = wasm_i16x8_load8x8(p + pos);
                if constexpr (Mode == Sampling::FancyHV) {
                    const v128_t n = wasm_i16x8_load8x8(adj + pos);
                    return wasm_i16x8_add(wasm_i16x8_add(c, wasm_i16x8_shl(c, 1)), n);
                } else {
                    (void)adj;
                    return c;
                }
            };
            auto edge_val = [&](const int8_t* p, const int8_t* adj, unsigned pos) noexcept -> int16_t {
                if constexpr (Mode == Sampling::FancyHV) return static_cast<int16_t>(3 * p[pos] + adj[pos]);
                else { (void)adj; return p[pos]; }
            };
            constexpr int shift = (Mode == Sampling::FancyHV) ? 4 : 2;
            const v128_t c8 = wasm_i16x8_splat(Mode == Sampling::FancyHV ? 8 : 1);
            const v128_t c7 = wasm_i16x8_splat(Mode == Sampling::FancyHV ? 7 : 2);
            if (c_x + 8u <= max_simd_end && (c_x * 2u + 16u) <= limit) {
                v128_t s_prev_u = wasm_i16x8_splat(edge_val(cb, cb_adj, c_x - 1u));
                v128_t s_prev_v = wasm_i16x8_splat(edge_val(cr, cr_adj, c_x - 1u));
                v128_t s_cur_u  = vsum8(cb, cb_adj, c_x);
                v128_t s_cur_v  = vsum8(cr, cr_adj, c_x);
                for (; c_x + 8u <= max_simd_end && (c_x * 2u + 16u) <= limit; c_x += 8u) {
                    const bool has_next = (c_x + 16u <= max_simd_end && (c_x * 2u + 32u) <= limit);
                    const v128_t s_next_u = has_next ? vsum8(cb, cb_adj, c_x + 8u) : wasm_i16x8_splat(edge_val(cb, cb_adj, c_x + 8u));
                    const v128_t s_next_v = has_next ? vsum8(cr, cr_adj, c_x + 8u) : wasm_i16x8_splat(edge_val(cr, cr_adj, c_x + 8u));

                    auto hshift = [&](v128_t sp, v128_t sc, v128_t sn, v128_t& o0, v128_t& o1) noexcept {
                        const v128_t sm1 = wasm_i16x8_shuffle(sp, sc, 7, 8, 9, 10, 11, 12, 13, 14);
                        const v128_t sp1 = wasm_i16x8_shuffle(sc, sn, 1, 2, 3, 4, 5, 6, 7, 8);
                        const v128_t s3  = wasm_i16x8_add(sc, wasm_i16x8_shl(sc, 1));
                        const v128_t ev  = wasm_i16x8_shr(wasm_i16x8_add(wasm_i16x8_add(s3, sm1), c8), shift);
                        const v128_t od  = wasm_i16x8_shr(wasm_i16x8_add(wasm_i16x8_add(s3, sp1), c7), shift);
                        o0 = unpacklo16(ev, od);
                        o1 = unpackhi16(ev, od);
                    };
                    v128_t u0, u1, v0, v1;
                    hshift(s_prev_u, s_cur_u, s_next_u, u0, u1);
                    hshift(s_prev_v, s_cur_v, s_next_v, v0, v1);

                    const unsigned ox = c_x * 2u;
                    const v128_t yv = wasm_v128_load(y + ox);
                    v128_t r0, g0, b0, r1, g1, b1;
                    ycbcr8_i16_to_rgb8_i16_wasm128(wasm_u16x8_extend_low_u8x16(yv),  u0, v0, r0, g0, b0);
                    ycbcr8_i16_to_rgb8_i16_wasm128(wasm_u16x8_extend_high_u8x16(yv), u1, v1, r1, g1, b1);
                    store_16px_packed_wasm128<Fmt>(wasm_u8x16_narrow_i16x8(r0, r1), wasm_u8x16_narrow_i16x8(g0, g1),
                                                   wasm_u8x16_narrow_i16x8(b0, b1), dst + static_cast<size_t>(ox) * bpp);
                    s_prev_u = s_cur_u; s_cur_u = s_next_u;
                    s_prev_v = s_cur_v; s_cur_v = s_next_v;
                }
            }
            if (end >= cw && c_x < max_simd_end && cw >= 10u && begin <= cw - 9u && max_simd_end * 2u <= limit) {
                const unsigned sx = cw - 9u;
                v128_t u0, u1, v0, v1;
                h_fancy_8_shift_wasm128<Mode>(vsum8(cb, cb_adj, sx), edge_val(cb, cb_adj, sx - 1u), edge_val(cb, cb_adj, sx + 8u), u0, u1);
                h_fancy_8_shift_wasm128<Mode>(vsum8(cr, cr_adj, sx), edge_val(cr, cr_adj, sx - 1u), edge_val(cr, cr_adj, sx + 8u), v0, v1);
                const unsigned ox = sx * 2u;
                const v128_t yv = wasm_v128_load(y + ox);
                v128_t r0, g0, b0, r1, g1, b1;
                ycbcr8_i16_to_rgb8_i16_wasm128(wasm_u16x8_extend_low_u8x16(yv),  u0, v0, r0, g0, b0);
                ycbcr8_i16_to_rgb8_i16_wasm128(wasm_u16x8_extend_high_u8x16(yv), u1, v1, r1, g1, b1);
                store_16px_packed_wasm128<Fmt>(wasm_u8x16_narrow_i16x8(r0, r1), wasm_u8x16_narrow_i16x8(g0, g1),
                                               wasm_u8x16_narrow_i16x8(b0, b1), dst + static_cast<size_t>(ox) * bpp);
                c_x = max_simd_end;
            }
        }
        x = c_x * 2u;
    }
    packed_tail4_wasm128<Mode, Fmt>(y, cb, cb_adj, cr, cr_adj, dst, cw, x, limit);
}

template <Sampling Mode>
void packed_range_wasm128(const uint8_t* y, const int8_t* cb, const int8_t* cb_adj,
                          const int8_t* cr, const int8_t* cr_adj,
                          uint8_t* dst, unsigned cw, unsigned width, PixelFormat fmt, unsigned begin, unsigned end) noexcept {
    constexpr unsigned ratio = (Mode == Sampling::Gray || Mode == Sampling::Direct) ? 1u : 2u;
    const unsigned start = ratio * begin;
    const unsigned limit = std::min(width, ratio * end);
    if (start >= limit) return;
    if (fmt == PixelFormat::Gray8) {
        std::memcpy(dst + start, y + start, limit - start);
        return;
    }
    switch (fmt) {
        case PixelFormat::RGB24:  packed_range_wasm128_fmt<Mode, PixelFormat::RGB24> (y, cb, cb_adj, cr, cr_adj, dst, cw, width, begin, end); return;
        case PixelFormat::BGR24:  packed_range_wasm128_fmt<Mode, PixelFormat::BGR24> (y, cb, cb_adj, cr, cr_adj, dst, cw, width, begin, end); return;
        case PixelFormat::RGBA32: packed_range_wasm128_fmt<Mode, PixelFormat::RGBA32>(y, cb, cb_adj, cr, cr_adj, dst, cw, width, begin, end); return;
        case PixelFormat::BGRA32: packed_range_wasm128_fmt<Mode, PixelFormat::BGRA32>(y, cb, cb_adj, cr, cr_adj, dst, cw, width, begin, end); return;
        case PixelFormat::Gray8: case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
        case PixelFormat::NV21: case PixelFormat::CMYK32: case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <PixelFormat Fmt>
LJ_NOINLINE void packed_h2v2_fancy_pair_wasm128_fmt(const uint8_t* LJ_RESTRICT y0, const uint8_t* LJ_RESTRICT y1,
                                                     const int8_t* LJ_RESTRICT cu, const int8_t* LJ_RESTRICT cb, const int8_t* LJ_RESTRICT cd,
                                                     const int8_t* LJ_RESTRICT ru, const int8_t* LJ_RESTRICT cr, const int8_t* LJ_RESTRICT rd,
                                                     uint8_t* LJ_RESTRICT d0, uint8_t* LJ_RESTRICT d1,
                                                     unsigned cw, unsigned width, unsigned begin, unsigned end) noexcept {
    constexpr unsigned bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    const unsigned limit = std::min(width, 2u * end);
    const unsigned c_end = std::min(end, cw);
    unsigned c_x = begin;
    if (c_x * 2u >= limit) return;

    if (c_x < c_end && cw >= 2u && limit >= 2u) {
        if (c_x == 0u) {
            auto emit_left = [&](const int8_t* cb_adj, const int8_t* cr_adj, const uint8_t* yrow, uint8_t* dstrow) noexcept {
                const int32_t s_cb0 = 3 * cb[0] + cb_adj[0], s_cb1 = 3 * cb[1] + cb_adj[1];
                const int32_t s_cr0 = 3 * cr[0] + cr_adj[0], s_cr1 = 3 * cr[1] + cr_adj[1];
                int8_t cb2[2]{ static_cast<int8_t>((4 * s_cb0 + 8) >> 4), static_cast<int8_t>((3 * s_cb0 + s_cb1 + 7) >> 4) };
                int8_t cr2[2]{ static_cast<int8_t>((4 * s_cr0 + 8) >> 4), static_cast<int8_t>((3 * s_cr0 + s_cr1 + 7) >> 4) };
                scalar::ycbcr_to_packed_row(yrow, cb2, cr2, dstrow, 2u, Fmt);
            };
            emit_left(cu, ru, y0, d0);
            emit_left(cd, rd, y1, d1);
            c_x = 1u;
        }
        const unsigned max_simd_end = (c_end < cw) ? c_end : (cw - 1u);
        const v128_t bias_e = wasm_i16x8_splat(8), bias_o = wasm_i16x8_splat(7);
        auto vsum_pair = [&](const int8_t* up, const int8_t* cur_p, const int8_t* dn,
                             unsigned pos, v128_t& s_up, v128_t& s_dn) noexcept {
            const v128_t c  = wasm_i16x8_load8x8(cur_p + pos);
            const v128_t c3 = wasm_i16x8_add(c, wasm_i16x8_shl(c, 1));
            s_up = wasm_i16x8_add(c3, wasm_i16x8_load8x8(up + pos));
            s_dn = wasm_i16x8_add(c3, wasm_i16x8_load8x8(dn + pos));
        };
        auto shift_pair = [&](v128_t s_prev, v128_t s_cur, v128_t s_next, v128_t& out_lo, v128_t& out_hi) noexcept {
            const v128_t sm1 = wasm_i16x8_shuffle(s_prev, s_cur, 7, 8, 9, 10, 11, 12, 13, 14);
            const v128_t sp1 = wasm_i16x8_shuffle(s_cur, s_next, 1, 2, 3, 4, 5, 6, 7, 8);
            const v128_t s3  = wasm_i16x8_add(s_cur, wasm_i16x8_shl(s_cur, 1));
            const v128_t ev  = wasm_i16x8_shr(wasm_i16x8_add(wasm_i16x8_add(s3, sm1), bias_e), 4);
            const v128_t od  = wasm_i16x8_shr(wasm_i16x8_add(wasm_i16x8_add(s3, sp1), bias_o), 4);
            out_lo = unpacklo16(ev, od); out_hi = unpackhi16(ev, od);
        };
        auto emit_px16 = [&](unsigned ox, v128_t u0, v128_t u1, v128_t v0, v128_t v1,
                             const uint8_t* yrow, uint8_t* dstrow) noexcept {
            const v128_t yv = wasm_v128_load(yrow + ox);
            v128_t r0, g0, b0, r1, g1, b1;
            ycbcr8_i16_to_rgb8_i16_wasm128(wasm_u16x8_extend_low_u8x16(yv),  u0, v0, r0, g0, b0);
            ycbcr8_i16_to_rgb8_i16_wasm128(wasm_u16x8_extend_high_u8x16(yv), u1, v1, r1, g1, b1);
            store_16px_packed_wasm128<Fmt>(wasm_u8x16_narrow_i16x8(r0, r1), wasm_u8x16_narrow_i16x8(g0, g1),
                                           wasm_u8x16_narrow_i16x8(b0, b1), dstrow + static_cast<size_t>(ox) * bpp);
        };

        if (c_x + 8u <= max_simd_end && (c_x * 2u + 16u) <= limit) {
            const int32_t ucL3 = 3 * cb[c_x - 1u], vcL3 = 3 * cr[c_x - 1u];
            v128_t pu_u = wasm_i16x8_splat(static_cast<int16_t>(ucL3 + cu[c_x - 1u]));
            v128_t pu_d = wasm_i16x8_splat(static_cast<int16_t>(ucL3 + cd[c_x - 1u]));
            v128_t pv_u = wasm_i16x8_splat(static_cast<int16_t>(vcL3 + ru[c_x - 1u]));
            v128_t pv_d = wasm_i16x8_splat(static_cast<int16_t>(vcL3 + rd[c_x - 1u]));
            v128_t cu_u, cu_d, cv_u, cv_d;
            vsum_pair(cu, cb, cd, c_x, cu_u, cu_d);
            vsum_pair(ru, cr, rd, c_x, cv_u, cv_d);
            for (; c_x + 8u <= max_simd_end && (c_x * 2u + 16u) <= limit; c_x += 8u) {
                v128_t nu_u, nu_d, nv_u, nv_d;
                if (c_x + 16u <= max_simd_end && (c_x * 2u + 32u) <= limit) {
                    vsum_pair(cu, cb, cd, c_x + 8u, nu_u, nu_d);
                    vsum_pair(ru, cr, rd, c_x + 8u, nv_u, nv_d);
                } else {
                    const int32_t ucR3 = 3 * cb[c_x + 8u], vcR3 = 3 * cr[c_x + 8u];
                    nu_u = wasm_i16x8_splat(static_cast<int16_t>(ucR3 + cu[c_x + 8u]));
                    nu_d = wasm_i16x8_splat(static_cast<int16_t>(ucR3 + cd[c_x + 8u]));
                    nv_u = wasm_i16x8_splat(static_cast<int16_t>(vcR3 + ru[c_x + 8u]));
                    nv_d = wasm_i16x8_splat(static_cast<int16_t>(vcR3 + rd[c_x + 8u]));
                }
                v128_t u0a, u0b, u1a, u1b, v0a, v0b, v1a, v1b;
                shift_pair(pu_u, cu_u, nu_u, u0a, u0b);
                shift_pair(pu_d, cu_d, nu_d, u1a, u1b);
                shift_pair(pv_u, cv_u, nv_u, v0a, v0b);
                shift_pair(pv_d, cv_d, nv_d, v1a, v1b);
                const unsigned ox = c_x * 2u;
                emit_px16(ox, u0a, u0b, v0a, v0b, y0, d0);
                emit_px16(ox, u1a, u1b, v1a, v1b, y1, d1);
                pu_u = cu_u; cu_u = nu_u; pu_d = cu_d; cu_d = nu_d;
                pv_u = cv_u; cv_u = nv_u; pv_d = cv_d; cv_d = nv_d;
            }
        }
        if (end >= cw && c_x < max_simd_end && cw >= 10u && begin <= cw - 9u && max_simd_end * 2u <= limit) {
            const unsigned sx = cw - 9u;
            v128_t cu_u, cu_d, cv_u, cv_d;
            vsum_pair(cu, cb, cd, sx, cu_u, cu_d);
            vsum_pair(ru, cr, rd, sx, cv_u, cv_d);
            const int32_t ucL3 = 3 * cb[sx - 1u], ucR3 = 3 * cb[sx + 8u];
            const int32_t vcL3 = 3 * cr[sx - 1u], vcR3 = 3 * cr[sx + 8u];
            v128_t u0a, u0b, u1a, u1b, v0a, v0b, v1a, v1b;
            shift_pair(wasm_i16x8_splat(static_cast<int16_t>(ucL3 + cu[sx - 1u])), cu_u,
                       wasm_i16x8_splat(static_cast<int16_t>(ucR3 + cu[sx + 8u])), u0a, u0b);
            shift_pair(wasm_i16x8_splat(static_cast<int16_t>(ucL3 + cd[sx - 1u])), cu_d,
                       wasm_i16x8_splat(static_cast<int16_t>(ucR3 + cd[sx + 8u])), u1a, u1b);
            shift_pair(wasm_i16x8_splat(static_cast<int16_t>(vcL3 + ru[sx - 1u])), cv_u,
                       wasm_i16x8_splat(static_cast<int16_t>(vcR3 + ru[sx + 8u])), v0a, v0b);
            shift_pair(wasm_i16x8_splat(static_cast<int16_t>(vcL3 + rd[sx - 1u])), cv_d,
                       wasm_i16x8_splat(static_cast<int16_t>(vcR3 + rd[sx + 8u])), v1a, v1b);
            const unsigned ox = sx * 2u;
            emit_px16(ox, u0a, u0b, v0a, v0b, y0, d0);
            emit_px16(ox, u1a, u1b, v1a, v1b, y1, d1);
            c_x = max_simd_end;
        }
    }
    const unsigned x = c_x * 2u;
    packed_tail4_wasm128<Sampling::FancyHV, Fmt>(y0, cb, cu, cr, ru, d0, cw, x, limit);
    packed_tail4_wasm128<Sampling::FancyHV, Fmt>(y1, cb, cd, cr, rd, d1, cw, x, limit);
}

template <PixelFormat Fmt>
LJ_NOINLINE void packed_h2v2_box_pair_wasm128_fmt(const uint8_t* LJ_RESTRICT y0, const uint8_t* LJ_RESTRICT y1,
                                                  const int8_t* LJ_RESTRICT cb, const int8_t* LJ_RESTRICT cr,
                                                  uint8_t* LJ_RESTRICT d0, uint8_t* LJ_RESTRICT d1,
                                                  unsigned cw, unsigned width, unsigned begin, unsigned end) noexcept {
    constexpr unsigned bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    unsigned x = 2u * begin;
    const unsigned limit = std::min(width, 2u * end);
    if (x >= limit) return;
    for (; x + 16u <= limit && (x / 2u) + 8u <= cw; x += 16u) {
        const unsigned a = x / 2u;
        const v128_t u8 = wasm_i16x8_load8x8(cb + a), v8 = wasm_i16x8_load8x8(cr + a);
        v128_t dr, dg, db;
        ycbcr8_chroma_deltas_wasm128(u8, v8, dr, dg, db);
        const v128_t dr0 = unpacklo16(dr, dr), dr1 = unpackhi16(dr, dr);
        const v128_t dg0 = unpacklo16(dg, dg), dg1 = unpackhi16(dg, dg);
        const v128_t db0 = unpacklo16(db, db), db1 = unpackhi16(db, db);
        auto emit_row = [&](const uint8_t* yrow, uint8_t* dstrow) noexcept {
            const v128_t yv = wasm_v128_load(yrow + x);
            const v128_t yl = wasm_u16x8_extend_low_u8x16(yv), yh = wasm_u16x8_extend_high_u8x16(yv);
            store_16px_packed_wasm128<Fmt>(
                wasm_u8x16_narrow_i16x8(wasm_i16x8_add(yl, dr0), wasm_i16x8_add(yh, dr1)),
                wasm_u8x16_narrow_i16x8(wasm_i16x8_add(yl, dg0), wasm_i16x8_add(yh, dg1)),
                wasm_u8x16_narrow_i16x8(wasm_i16x8_add(yl, db0), wasm_i16x8_add(yh, db1)),
                dstrow + static_cast<size_t>(x) * bpp);
        };
        emit_row(y0, d0);
        emit_row(y1, d1);
    }
    packed_tail4_wasm128<Sampling::Box, Fmt>(y0, cb, nullptr, cr, nullptr, d0, cw, x, limit);
    packed_tail4_wasm128<Sampling::Box, Fmt>(y1, cb, nullptr, cr, nullptr, d1, cw, x, limit);
}

template <PixelFormat Fmt>
LJ_NOINLINE void idct_444_direct_packed_wasm128_fmt(const int16_t* LJ_RESTRICT blocks,
                                                     const BlockSparsity* LJ_RESTRICT sparsities,
                                                     const QuantTableData& qy, const QuantTableData& qcb, const QuantTableData& qcr,
                                                     uint8_t* LJ_RESTRICT dst, size_t dst_stride) noexcept {
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    for (uint32_t half = 0u; half < 2u; ++half) {
        const uint32_t m0 = half * 2u, m1 = m0 + 1u;
        v128_t y0[8], cb0[8], cr0[8], y1[8], cb1[8], cr1[8];
        idct_1block_to_i16_wasm128<false>(blocks + m0 * 192u + 0u * 64u, qy,  sparsities[m0 * 3u + 0u], y0);
        idct_1block_to_i16_wasm128<true> (blocks + m0 * 192u + 1u * 64u, qcb, sparsities[m0 * 3u + 1u], cb0);
        idct_1block_to_i16_wasm128<true> (blocks + m0 * 192u + 2u * 64u, qcr, sparsities[m0 * 3u + 2u], cr0);
        idct_1block_to_i16_wasm128<false>(blocks + m1 * 192u + 0u * 64u, qy,  sparsities[m1 * 3u + 0u], y1);
        idct_1block_to_i16_wasm128<true> (blocks + m1 * 192u + 1u * 64u, qcb, sparsities[m1 * 3u + 1u], cb1);
        idct_1block_to_i16_wasm128<true> (blocks + m1 * 192u + 2u * 64u, qcr, sparsities[m1 * 3u + 2u], cr1);

        uint8_t* row_dst = dst + static_cast<size_t>(half) * 16u * bpp;
        for (uint32_t r = 0u; r < 8u; ++r) {
            v128_t r0, g0, b0, r1, g1, b1;
            ycbcr8_i16_to_rgb8_i16_wasm128(y0[r], cb0[r], cr0[r], r0, g0, b0);
            ycbcr8_i16_to_rgb8_i16_wasm128(y1[r], cb1[r], cr1[r], r1, g1, b1);
            store_16px_packed_wasm128<Fmt>(
                wasm_u8x16_narrow_i16x8(r0, r1), wasm_u8x16_narrow_i16x8(g0, g1),
                wasm_u8x16_narrow_i16x8(b0, b1), row_dst + static_cast<size_t>(r) * dst_stride);
        }
    }
}

struct Wasm128Traits : common::four_lane::DcRows, common::SimdRowOps, common::IfastFourLaneOps {
    static constexpr auto kBackendId = BackendId::Wasm128;
    static constexpr bool kSupportsDirect444 = true;
    static constexpr bool kHasReduced2Blocks = true;
    static constexpr auto unstuff = unstuff_chunk_wasm128;
    static constexpr auto zero_block64 = zero_block64_wasm128;
    static constexpr auto init_block64_dc = init_block64_dc_wasm128;
    static void nt_fence() noexcept {}
    static void planar_fence() noexcept {}
    static void cpu_relax() noexcept {}
    static constexpr bool supports_direct_packed_fmt(PixelFormat fmt) noexcept {
        return fmt == PixelFormat::RGB24 || fmt == PixelFormat::BGR24 ||
               fmt == PixelFormat::RGBA32 || fmt == PixelFormat::BGRA32;
    }
    static void idct_444_direct_packed(const int16_t* LJ_RESTRICT blocks, const BlockSparsity* LJ_RESTRICT sparsities,
                                       const QuantTableData& qy, const QuantTableData& qcb, const QuantTableData& qcr,
                                       uint8_t* LJ_RESTRICT dst, size_t dst_stride, PixelFormat fmt, bool = false) noexcept {
        switch (fmt) {
            case PixelFormat::RGB24:  idct_444_direct_packed_wasm128_fmt<PixelFormat::RGB24> (blocks, sparsities, qy, qcb, qcr, dst, dst_stride); return;
            case PixelFormat::BGR24:  idct_444_direct_packed_wasm128_fmt<PixelFormat::BGR24> (blocks, sparsities, qy, qcb, qcr, dst, dst_stride); return;
            case PixelFormat::RGBA32: idct_444_direct_packed_wasm128_fmt<PixelFormat::RGBA32>(blocks, sparsities, qy, qcb, qcr, dst, dst_stride); return;
            case PixelFormat::BGRA32: idct_444_direct_packed_wasm128_fmt<PixelFormat::BGRA32>(blocks, sparsities, qy, qcb, qcr, dst, dst_stride); return;
            case PixelFormat::Gray8: case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32: case PixelFormat::RGB48: case PixelFormat::Gray16: return;
        }
    }
    static void planar_y_row(const uint8_t* src, uint8_t* dst, uint32_t n, bool) noexcept {
        std::memcpy(dst, src, n);
    }
    static void planar_c_row(const int8_t* src, uint8_t* dst, uint32_t n, bool) noexcept {
        uint32_t x = 0u;
        const v128_t sign = wasm_i8x16_splat(-128);
        for (; n - x >= 16u; x += 16u) {
            wasm_v128_store(dst + x, wasm_v128_xor(wasm_v128_load(src + x), sign));
        }
        for (; x < n; ++x) dst[x] = static_cast<uint8_t>(src[x] + 128);
    }
    template <unsigned Size, typename T>
    static void reduced(const int16_t* c, const QuantTableData& q, T* out, size_t stride, BlockSparsity sp) noexcept {
        if constexpr (Size == 8) idct_1block_wasm128<T>(c, q, out, stride, sp);
        else if constexpr (Size == 4) idct_4x4_1block_wasm128<T>(c, q, out, stride, sp);
        else if constexpr (Size == 2) idct_2x2_1block_wasm128<T>(c, q, out, stride, sp);
        else common::four_lane::transform<Size>(c, q, out, stride, sp);
    }
    template <unsigned Size, typename T>
    static void reduced_2blocks(const int16_t* c0, const int16_t* c1, const QuantTableData& q,
                                T* out, size_t stride, BlockSparsity sp0, BlockSparsity sp1) noexcept {
        if constexpr (Size == 8) pair<T>(c0, c1, q, q, out, out + 8, stride, sp0, sp1);
        else if constexpr (Size == 4) idct_4x4_2blocks_wasm128<T>(c0, c1, q, out, stride, sp0, sp1);
        else if constexpr (Size == 2) idct_2x2_2blocks_wasm128<T>(c0, c1, q, out, stride, sp0, sp1);
    }
    static constexpr auto idct_1block_u8 = idct_1block_wasm128<uint8_t>;
    static constexpr auto idct_1block_i8 = idct_1block_wasm128<int8_t>;
    template <typename T>
    static void pair(const int16_t* a, const int16_t* b, const QuantTableData& qa, const QuantTableData& qb,
                     T* pa, T* pb, size_t stride, BlockSparsity sa, BlockSparsity sb) noexcept {
        if (sa == BlockSparsity::DcOnly && sb == BlockSparsity::DcOnly && pb == pa + 8) {
            const v128_t row = wasm_u64x2_make(dc_only_fill_u64<T>(a[0], qa.values[0]),
                                              dc_only_fill_u64<T>(b[0], qb.values[0]));
            for (size_t r = 0; r < 8u; ++r) wasm_v128_store(pa + r * stride, row);
            return;
        }
        idct_1block_wasm128<T>(a, qa, pa, stride, sa);
        idct_1block_wasm128<T>(b, qb, pb, stride, sb);
    }
    static constexpr auto idct_2blocks_u8 = &pair<uint8_t>;
    static constexpr auto idct_2blocks_i8 = &pair<int8_t>;

    template <typename T>
    static void buffered_idct_row(const int16_t* block, uint32_t count, const QuantTableData& quant,
                                  T* out, size_t stride) noexcept {
        while (count >= 2u) {
            const BlockSparsity s0 = classify_block_wasm128(block);
            const BlockSparsity s1 = classify_block_wasm128(block + 64);
            pair<T>(block, block + 64, quant, quant, out, out + 8, stride, s0, s1);
            count -= 2u; block += 128; out += 16;
        }
        if (count) idct_1block_wasm128<T>(block, quant, out, stride, classify_block_wasm128(block));
    }
    static constexpr auto idct_row_u8 = buffered_idct_row<uint8_t>;
    static constexpr auto idct_row_i8 = buffered_idct_row<int8_t>;

    template <unsigned H, unsigned V>
    static void batch(const int16_t* blocks, const BlockSparsity* sp, const QuantTableData& qy,
                      const QuantTableData& qu, const QuantTableData& qv, uint8_t* y, int8_t* u, int8_t* v,
                      uint32_t ys, uint32_t cs, uint32_t count) noexcept {
        constexpr unsigned luma = H * V;
        for (uint32_t m = 0; m < count; ++m, blocks += 64 * (luma + 2), sp += luma + 2) {
            for (unsigned j = 0; j < luma; ++j)
                idct_1block_u8(blocks + 64 * j, qy, y + 8u * (m * H + j % H + size_t(j / H) * ys), ys, sp[j]);
            idct_2blocks_i8(blocks + 64 * luma, blocks + 64 * (luma + 1), qu, qv,
                            u + m * 8, v + m * 8, cs, sp[luma], sp[luma + 1]);
        }
    }
    static constexpr auto idct_420_batch = &batch<2, 2>;
    static constexpr auto idct_422_batch = &batch<2, 1>;
    static constexpr auto idct_444_batch = &batch<1, 1>;
    static void idct_gray_batch(const int16_t* blocks, const BlockSparsity* sp, const QuantTableData& q,
                                uint8_t* y, uint32_t stride, uint32_t count) noexcept {
        for (unsigned i = 0; i < count; ++i) idct_1block_u8(blocks + 64 * i, q, y + 8 * i, stride, sp[i]);
    }
    static void fused_h2v2_fancy_range(const uint8_t* y, const int8_t* cb, const int8_t* cb_adj,
                                       const int8_t* cr, const int8_t* cr_adj, uint8_t* dst, unsigned cw,
                                       unsigned width, PixelFormat fmt, unsigned first, unsigned end, bool = false) noexcept {
        packed_range_wasm128<Sampling::FancyHV>(y, cb, cb_adj, cr, cr_adj, dst, cw, width, fmt, first, end);
    }
    static void fused_h2v2_fancy_to_packed(const uint8_t* y, const int8_t* cb, const int8_t* cb_adj,
                                           const int8_t* cr, const int8_t* cr_adj, uint8_t* dst,
                                           unsigned cw, unsigned width, PixelFormat fmt, bool = false) noexcept {
        fused_h2v2_fancy_range(y, cb, cb_adj, cr, cr_adj, dst, cw, width, fmt, 0u, cw);
    }
    static void fused_h2v2_fancy_pair_range(const uint8_t* y0, const uint8_t* y1, const int8_t* cu,
                                            const int8_t* cb, const int8_t* cd, const int8_t* ru, const int8_t* cr,
                                            const int8_t* rd, uint8_t* d0, uint8_t* d1, unsigned cw, unsigned width,
                                            PixelFormat fmt, unsigned first, unsigned end, bool = false) noexcept {
        const unsigned x = 2u * first, limit = std::min(width, 2u * end);
        if (x >= limit) return;
        if (fmt == PixelFormat::Gray8) {
            std::memcpy(d0 + x, y0 + x, limit - x);
            std::memcpy(d1 + x, y1 + x, limit - x);
            return;
        }
        switch (fmt) {
            case PixelFormat::RGB24:  packed_h2v2_fancy_pair_wasm128_fmt<PixelFormat::RGB24> (y0, y1, cu, cb, cd, ru, cr, rd, d0, d1, cw, width, first, end); return;
            case PixelFormat::BGR24:  packed_h2v2_fancy_pair_wasm128_fmt<PixelFormat::BGR24> (y0, y1, cu, cb, cd, ru, cr, rd, d0, d1, cw, width, first, end); return;
            case PixelFormat::RGBA32: packed_h2v2_fancy_pair_wasm128_fmt<PixelFormat::RGBA32>(y0, y1, cu, cb, cd, ru, cr, rd, d0, d1, cw, width, first, end); return;
            case PixelFormat::BGRA32: packed_h2v2_fancy_pair_wasm128_fmt<PixelFormat::BGRA32>(y0, y1, cu, cb, cd, ru, cr, rd, d0, d1, cw, width, first, end); return;
            case PixelFormat::Gray8: case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32: case PixelFormat::RGB48: case PixelFormat::Gray16: return;
        }
    }
    static void fused_h2v1_fancy_range(const uint8_t* y, const int8_t* cb, const int8_t* cr, uint8_t* dst,
                                       unsigned cw, unsigned width, PixelFormat fmt, unsigned first, unsigned end, bool = false) noexcept {
        packed_range_wasm128<Sampling::FancyH>(y, cb, nullptr, cr, nullptr, dst, cw, width, fmt, first, end);
    }
    static void fused_h2_box_range(const uint8_t* y, const int8_t* cb, const int8_t* cr, uint8_t* dst,
                                   unsigned cw, unsigned width, PixelFormat fmt, unsigned first, unsigned end, bool = false) noexcept {
        packed_range_wasm128<Sampling::Box>(y, cb, nullptr, cr, nullptr, dst, cw, width, fmt, first, end);
    }
    static void fused_h2v2_box_pair_range(const uint8_t* y0, const uint8_t* y1, const int8_t* cb, const int8_t* cr,
                                          uint8_t* d0, uint8_t* d1, unsigned cw, unsigned width,
                                          PixelFormat fmt, unsigned first, unsigned end, bool = false) noexcept {
        const unsigned x = 2u * first, limit = std::min(width, 2u * end);
        if (x >= limit) return;
        if (fmt == PixelFormat::Gray8) {
            std::memcpy(d0 + x, y0 + x, limit - x);
            std::memcpy(d1 + x, y1 + x, limit - x);
            return;
        }
        switch (fmt) {
            case PixelFormat::RGB24:  packed_h2v2_box_pair_wasm128_fmt<PixelFormat::RGB24> (y0, y1, cb, cr, d0, d1, cw, width, first, end); return;
            case PixelFormat::BGR24:  packed_h2v2_box_pair_wasm128_fmt<PixelFormat::BGR24> (y0, y1, cb, cr, d0, d1, cw, width, first, end); return;
            case PixelFormat::RGBA32: packed_h2v2_box_pair_wasm128_fmt<PixelFormat::RGBA32>(y0, y1, cb, cr, d0, d1, cw, width, first, end); return;
            case PixelFormat::BGRA32: packed_h2v2_box_pair_wasm128_fmt<PixelFormat::BGRA32>(y0, y1, cb, cr, d0, d1, cw, width, first, end); return;
            case PixelFormat::Gray8: case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32: case PixelFormat::RGB48: case PixelFormat::Gray16: return;
        }
    }
    static void ycbcr_444_range(const uint8_t* y, const int8_t* cb, const int8_t* cr, uint8_t* dst, unsigned width,
                                PixelFormat fmt, unsigned first, unsigned end, bool = false) noexcept {
        packed_range_wasm128<Sampling::Direct>(y, cb, nullptr, cr, nullptr, dst, width, width, fmt, first, end);
    }
    static void gray_to_packed_range(const uint8_t* y, uint8_t* dst, unsigned width, PixelFormat fmt,
                                     unsigned first, unsigned end, bool = false) noexcept {
        packed_range_wasm128<Sampling::Gray>(y, nullptr, nullptr, nullptr, nullptr, dst, width, width, fmt, first, end);
    }
    static void gray_to_packed_row(const uint8_t* y, uint8_t* dst, unsigned width, PixelFormat fmt, bool = false) noexcept {
        gray_to_packed_range(y, dst, width, fmt, 0u, width);
    }
};

} // namespace

const common::BufferedKernels& buffered_kernels_wasm128() noexcept {
    static constexpr auto kernels = common::buffered_kernels<Wasm128Traits>(common::detail::emit_scanline_strip<Wasm128Traits>);
    return kernels;
}

ErrorCode reconstruct_buffered_wasm128(const ParsedFrame& frame, const ComponentCoeffs comp_coeffs[4],
                                       const DecodeOptions& opt, LeasedArena& arena,
                                       HostSurface& dst, IExecutor* exec) noexcept {
    return common::reconstruct_buffered(buffered_kernels_wasm128(), frame, comp_coeffs, opt, arena, dst, exec);
}

DecodeResult decode_single_scan_wasm128(std::span<const uint8_t> src, const ParsedFrame& frame, size_t entropy_start,
                                        const DecodeOptions& opt, LeasedArena& arena, HostSurface& dst,
                                        EntropyStats* stats, IExecutor* exec, CustomHuffCache* huff_cache) noexcept {
    return common::decode_single_scan_streaming<Wasm128Traits>(
        src, frame, entropy_start, opt, arena, dst, stats, exec, huff_cache);
}

} // namespace litejpeg::kernels::wasm

#else

namespace litejpeg::kernels::wasm {

const common::BufferedKernels& buffered_kernels_wasm128() noexcept {
    static const common::BufferedKernels empty{};
    return empty;
}

ErrorCode reconstruct_buffered_wasm128(const ParsedFrame&, const ComponentCoeffs[4],
                                       const DecodeOptions&, LeasedArena&, HostSurface&, IExecutor*) noexcept {
    return ErrorCode::UnsupportedFeature;
}

DecodeResult decode_single_scan_wasm128(std::span<const uint8_t>, const ParsedFrame&, size_t,
                                        const DecodeOptions&, LeasedArena&, HostSurface&,
                                        EntropyStats*, IExecutor*, CustomHuffCache*) noexcept {
    return {ErrorCode::UnsupportedFeature};
}

} // namespace litejpeg::kernels::wasm

#endif
