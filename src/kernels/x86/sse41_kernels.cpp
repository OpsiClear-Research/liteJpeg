// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "kernels/x86/sse41_kernels.hpp"
#include "kernels/x86/avx2_kernels.hpp"
#include "kernels/common/idct_four_lane.hpp"
#include "kernels/common/idct_ifast_inl.hpp"
#include "kernels/common/row_ops_inl.hpp"
#include "kernels/common/streaming_driver.hpp"

#include <array>
#include <bit>
#include <smmintrin.h>

namespace litejpeg::kernels::x86 {
namespace {

// Resolving countr_zero at compile time keeps both MSVC and Clang from
// introducing a BMI instruction in this translation unit.
constexpr auto byte_trailing_zeros = [] {
    std::array<uint8_t, 256> counts{};
    for (unsigned i = 0; i < counts.size(); ++i)
        counts[i] = static_cast<uint8_t>(std::countr_zero(static_cast<uint8_t>(i)));
    return counts;
}();

void unstuff_chunk_sse41(UnstuffState& st, uint8_t* dst, size_t capacity, size_t& written) noexcept {
    written = 0;
    if (st.hit_marker) return;
    const __m128i vff = _mm_set1_epi8(-1);
    while (!st.prev_was_ff) {
        while (st.src_end - st.src_pos >= 32u && capacity - written >= 32u) {
            const auto* p = st.src_base + st.src_pos;
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
            const __m128i f0 = _mm_cmpeq_epi8(v0, vff);
            const __m128i f1 = _mm_cmpeq_epi8(v1, vff);
            if (_mm_movemask_epi8(_mm_or_si128(f0, f1)) != 0) break;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + written), v0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + written + 16), v1);
            st.src_pos += 32u;
            written += 32u;
        }
        if (st.src_end - st.src_pos < 16u || capacity - written < 16u) break;
        const auto* p = st.src_base + st.src_pos;
        const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        const auto flags = _mm_cmpeq_epi8(bytes, vff);
        const unsigned mask = static_cast<unsigned>(_mm_movemask_epi8(flags));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + written), bytes);
        if (mask == 0u) {
            st.src_pos += 16u;
            written += 16u;
            continue;
        }
        const unsigned count = (mask & 255u) ? byte_trailing_zeros[mask & 255u] : 8u + byte_trailing_zeros[mask >> 8];
        st.src_pos += count;
        written += count;
        if (st.src_end - st.src_pos < 2 || st.src_base[st.src_pos + 1] != 0) break;
        ++written;
        st.src_pos += 2;
    }
    size_t tail = 0;
    unstuff_chunk_scalar(st, dst + written, capacity - written, tail);
    written += tail;
}

inline void zero_block64_sse41(int16_t* block) noexcept {
    for (unsigned i = 0; i < 64; i += 8)
        _mm_storeu_si128(reinterpret_cast<__m128i*>(block + i), _mm_setzero_si128());
}
inline void init_block64_dc_sse41(int16_t* block, int16_t dc) noexcept {
    zero_block64_sse41(block);
    block[0] = dc;
}

// -----------------------------------------------------------------------------
// Exact 0-LSB 1-Block SSE4.1 16-bit pmaddwd ISLOW 8x8 IDCT + SIMD Block Classify
// -----------------------------------------------------------------------------
LJ_FORCE_INLINE __m128i pack16_xmm(int16_t a, int16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(static_cast<uint16_t>(a)) |
                       (static_cast<uint32_t>(static_cast<uint16_t>(b)) << 16);
    return _mm_set1_epi32(static_cast<int32_t>(u));
}

LJ_FORCE_INLINE void transpose_8x8_1block_i16_sse41(__m128i out0, __m128i out1, __m128i out2, __m128i out3,
                                                    __m128i out4, __m128i out5, __m128i out6, __m128i out7,
                                                    __m128i& c0, __m128i& c1, __m128i& c2, __m128i& c3,
                                                    __m128i& c4, __m128i& c5, __m128i& c6, __m128i& c7) noexcept {
    const __m128i a0 = _mm_unpacklo_epi16(out0, out1);
    const __m128i a1 = _mm_unpackhi_epi16(out0, out1);
    const __m128i a2 = _mm_unpacklo_epi16(out2, out3);
    const __m128i a3 = _mm_unpackhi_epi16(out2, out3);
    const __m128i a4 = _mm_unpacklo_epi16(out4, out5);
    const __m128i a5 = _mm_unpackhi_epi16(out4, out5);
    const __m128i a6 = _mm_unpacklo_epi16(out6, out7);
    const __m128i a7 = _mm_unpackhi_epi16(out6, out7);

    const __m128i b0 = _mm_unpacklo_epi32(a0, a2);
    const __m128i b1 = _mm_unpackhi_epi32(a0, a2);
    const __m128i b2 = _mm_unpacklo_epi32(a1, a3);
    const __m128i b3 = _mm_unpackhi_epi32(a1, a3);
    const __m128i b4 = _mm_unpacklo_epi32(a4, a6);
    const __m128i b5 = _mm_unpackhi_epi32(a4, a6);
    const __m128i b6 = _mm_unpacklo_epi32(a5, a7);
    const __m128i b7 = _mm_unpackhi_epi32(a5, a7);

    c0 = _mm_unpacklo_epi64(b0, b4);
    c1 = _mm_unpackhi_epi64(b0, b4);
    c2 = _mm_unpacklo_epi64(b1, b5);
    c3 = _mm_unpackhi_epi64(b1, b5);
    c4 = _mm_unpacklo_epi64(b2, b6);
    c5 = _mm_unpackhi_epi64(b2, b6);
    c6 = _mm_unpacklo_epi64(b3, b7);
    c7 = _mm_unpackhi_epi64(b3, b7);
}

LJ_FORCE_INLINE void transpose_4x8_half_1block_i16_sse41(__m128i out0, __m128i out1, __m128i out2, __m128i out3,
                                                         __m128i out4, __m128i out5, __m128i out6, __m128i out7,
                                                         __m128i& c0, __m128i& c1, __m128i& c2, __m128i& c3) noexcept {
    const __m128i a0 = _mm_unpacklo_epi16(out0, out1);
    const __m128i a2 = _mm_unpacklo_epi16(out2, out3);
    const __m128i a4 = _mm_unpacklo_epi16(out4, out5);
    const __m128i a6 = _mm_unpacklo_epi16(out6, out7);

    const __m128i b0 = _mm_unpacklo_epi32(a0, a2);
    const __m128i b1 = _mm_unpackhi_epi32(a0, a2);
    const __m128i b4 = _mm_unpacklo_epi32(a4, a6);
    const __m128i b5 = _mm_unpackhi_epi32(a4, a6);

    c0 = _mm_unpacklo_epi64(b0, b4);
    c1 = _mm_unpackhi_epi64(b0, b4);
    c2 = _mm_unpacklo_epi64(b1, b5);
    c3 = _mm_unpackhi_epi64(b1, b5);
}

LJ_FORCE_INLINE void dodct_pass_1block_sse41(__m128i in0, __m128i in1, __m128i in2, __m128i in3,
                                             __m128i in4, __m128i in5, __m128i in6, __m128i in7,
                                             int rs, int32_t round_bias,
                                             __m128i& out0, __m128i& out1, __m128i& out2, __m128i& out3,
                                             __m128i& out4, __m128i& out5, __m128i& out6, __m128i& out7) noexcept {
    const __m128i vbias = _mm_set1_epi32(round_bias);

    const __m128i p04_lo  = _mm_unpacklo_epi16(in0, in4);
    const __m128i p04_hi  = _mm_unpackhi_epi16(in0, in4);
    const __m128i tmp0_lo = _mm_add_epi32(_mm_madd_epi16(p04_lo, pack16_xmm(8192,  8192)), vbias);
    const __m128i tmp0_hi = _mm_add_epi32(_mm_madd_epi16(p04_hi, pack16_xmm(8192,  8192)), vbias);
    const __m128i tmp1_lo = _mm_add_epi32(_mm_madd_epi16(p04_lo, pack16_xmm(8192, -8192)), vbias);
    const __m128i tmp1_hi = _mm_add_epi32(_mm_madd_epi16(p04_hi, pack16_xmm(8192, -8192)), vbias);

    const __m128i p26_lo  = _mm_unpacklo_epi16(in2, in6);
    const __m128i p26_hi  = _mm_unpackhi_epi16(in2, in6);
    const __m128i tmp2_lo = _mm_madd_epi16(p26_lo, pack16_xmm( 4433, -10704));
    const __m128i tmp2_hi = _mm_madd_epi16(p26_hi, pack16_xmm( 4433, -10704));
    const __m128i tmp3_lo = _mm_madd_epi16(p26_lo, pack16_xmm(10703,   4433));
    const __m128i tmp3_hi = _mm_madd_epi16(p26_hi, pack16_xmm(10703,   4433));

    const __m128i tmp10_lo = _mm_add_epi32(tmp0_lo, tmp3_lo);
    const __m128i tmp10_hi = _mm_add_epi32(tmp0_hi, tmp3_hi);
    const __m128i tmp13_lo = _mm_sub_epi32(tmp0_lo, tmp3_lo);
    const __m128i tmp13_hi = _mm_sub_epi32(tmp0_hi, tmp3_hi);
    const __m128i tmp11_lo = _mm_add_epi32(tmp1_lo, tmp2_lo);
    const __m128i tmp11_hi = _mm_add_epi32(tmp1_hi, tmp2_hi);
    const __m128i tmp12_lo = _mm_sub_epi32(tmp1_lo, tmp2_lo);
    const __m128i tmp12_hi = _mm_sub_epi32(tmp1_hi, tmp2_hi);

    const __m128i p13_lo = _mm_unpacklo_epi16(in1, in3);
    const __m128i p13_hi = _mm_unpackhi_epi16(in1, in3);
    const __m128i p57_lo = _mm_unpacklo_epi16(in5, in7);
    const __m128i p57_hi = _mm_unpackhi_epi16(in5, in7);

    const __m128i o0_lo = _mm_add_epi32(_mm_madd_epi16(p13_lo, pack16_xmm(2260, -6436)),
                                        _mm_madd_epi16(p57_lo, pack16_xmm(9633, -11363)));
    const __m128i o0_hi = _mm_add_epi32(_mm_madd_epi16(p13_hi, pack16_xmm(2260, -6436)),
                                        _mm_madd_epi16(p57_hi, pack16_xmm(9633, -11363)));
    out3 = _mm_packs_epi32(_mm_srai_epi32(_mm_add_epi32(tmp13_lo, o0_lo), rs),
                           _mm_srai_epi32(_mm_add_epi32(tmp13_hi, o0_hi), rs));
    out4 = _mm_packs_epi32(_mm_srai_epi32(_mm_sub_epi32(tmp13_lo, o0_lo), rs),
                           _mm_srai_epi32(_mm_sub_epi32(tmp13_hi, o0_hi), rs));

    const __m128i o1_lo = _mm_add_epi32(_mm_madd_epi16(p13_lo, pack16_xmm(6437, -11362)),
                                        _mm_madd_epi16(p57_lo, pack16_xmm(2261,   9633)));
    const __m128i o1_hi = _mm_add_epi32(_mm_madd_epi16(p13_hi, pack16_xmm(6437, -11362)),
                                        _mm_madd_epi16(p57_hi, pack16_xmm(2261,   9633)));
    out2 = _mm_packs_epi32(_mm_srai_epi32(_mm_add_epi32(tmp12_lo, o1_lo), rs),
                           _mm_srai_epi32(_mm_add_epi32(tmp12_hi, o1_hi), rs));
    out5 = _mm_packs_epi32(_mm_srai_epi32(_mm_sub_epi32(tmp12_lo, o1_lo), rs),
                           _mm_srai_epi32(_mm_sub_epi32(tmp12_hi, o1_hi), rs));

    const __m128i o2_lo = _mm_add_epi32(_mm_madd_epi16(p13_lo, pack16_xmm(  9633, -2259)),
                                        _mm_madd_epi16(p57_lo, pack16_xmm(-11362, -6436)));
    const __m128i o2_hi = _mm_add_epi32(_mm_madd_epi16(p13_hi, pack16_xmm(  9633, -2259)),
                                        _mm_madd_epi16(p57_hi, pack16_xmm(-11362, -6436)));
    out1 = _mm_packs_epi32(_mm_srai_epi32(_mm_add_epi32(tmp11_lo, o2_lo), rs),
                           _mm_srai_epi32(_mm_add_epi32(tmp11_hi, o2_hi), rs));
    out6 = _mm_packs_epi32(_mm_srai_epi32(_mm_sub_epi32(tmp11_lo, o2_lo), rs),
                           _mm_srai_epi32(_mm_sub_epi32(tmp11_hi, o2_hi), rs));

    const __m128i o3_lo = _mm_add_epi32(_mm_madd_epi16(p13_lo, pack16_xmm(11363, 9633)),
                                        _mm_madd_epi16(p57_lo, pack16_xmm( 6437, 2260)));
    const __m128i o3_hi = _mm_add_epi32(_mm_madd_epi16(p13_hi, pack16_xmm(11363, 9633)),
                                        _mm_madd_epi16(p57_hi, pack16_xmm( 6437, 2260)));
    out0 = _mm_packs_epi32(_mm_srai_epi32(_mm_add_epi32(tmp10_lo, o3_lo), rs),
                           _mm_srai_epi32(_mm_add_epi32(tmp10_hi, o3_hi), rs));
    out7 = _mm_packs_epi32(_mm_srai_epi32(_mm_sub_epi32(tmp10_lo, o3_lo), rs),
                           _mm_srai_epi32(_mm_sub_epi32(tmp10_hi, o3_hi), rs));
}

LJ_FORCE_INLINE void dodct_pass1_sparse4x4_sse41(__m128i in0, __m128i in1, __m128i in2, __m128i in3,
                                                 __m128i& out0, __m128i& out1, __m128i& out2, __m128i& out3,
                                                 __m128i& out4, __m128i& out5, __m128i& out6, __m128i& out7) noexcept {
    const __m128i vbias = _mm_set1_epi32(1024);
    const __m128i zero  = _mm_setzero_si128();

    const __m128i p02_lo   = _mm_unpacklo_epi16(in0, in2);
    const __m128i tmp10_lo = _mm_add_epi32(_mm_madd_epi16(p02_lo, pack16_xmm(8192,  10703)), vbias);
    const __m128i tmp13_lo = _mm_add_epi32(_mm_madd_epi16(p02_lo, pack16_xmm(8192, -10703)), vbias);
    const __m128i tmp11_lo = _mm_add_epi32(_mm_madd_epi16(p02_lo, pack16_xmm(8192,   4433)), vbias);
    const __m128i tmp12_lo = _mm_add_epi32(_mm_madd_epi16(p02_lo, pack16_xmm(8192,  -4433)), vbias);

    const __m128i p31_lo = _mm_unpacklo_epi16(in3, in1);
    const __m128i o0_lo  = _mm_madd_epi16(p31_lo, pack16_xmm( -6436,  2260));
    const __m128i o1_lo  = _mm_madd_epi16(p31_lo, pack16_xmm(-11362,  6437));
    const __m128i o2_lo  = _mm_madd_epi16(p31_lo, pack16_xmm( -2259,  9633));
    const __m128i o3_lo  = _mm_madd_epi16(p31_lo, pack16_xmm(  9633, 11363));

    out0 = _mm_packs_epi32(_mm_srai_epi32(_mm_add_epi32(tmp10_lo, o3_lo), 11), zero);
    out7 = _mm_packs_epi32(_mm_srai_epi32(_mm_sub_epi32(tmp10_lo, o3_lo), 11), zero);
    out1 = _mm_packs_epi32(_mm_srai_epi32(_mm_add_epi32(tmp11_lo, o2_lo), 11), zero);
    out6 = _mm_packs_epi32(_mm_srai_epi32(_mm_sub_epi32(tmp11_lo, o2_lo), 11), zero);
    out2 = _mm_packs_epi32(_mm_srai_epi32(_mm_add_epi32(tmp12_lo, o1_lo), 11), zero);
    out5 = _mm_packs_epi32(_mm_srai_epi32(_mm_sub_epi32(tmp12_lo, o1_lo), 11), zero);
    out3 = _mm_packs_epi32(_mm_srai_epi32(_mm_add_epi32(tmp13_lo, o0_lo), 11), zero);
    out4 = _mm_packs_epi32(_mm_srai_epi32(_mm_sub_epi32(tmp13_lo, o0_lo), 11), zero);
}

LJ_FORCE_INLINE void dodct_pass2_sparse4x4_sse41(__m128i in0, __m128i in1, __m128i in2, __m128i in3,
                                                 __m128i& out0, __m128i& out1, __m128i& out2, __m128i& out3,
                                                 __m128i& out4, __m128i& out5, __m128i& out6, __m128i& out7) noexcept {
    const __m128i vbias = _mm_set1_epi32(131072);

    const __m128i p02_lo   = _mm_unpacklo_epi16(in0, in2);
    const __m128i p02_hi   = _mm_unpackhi_epi16(in0, in2);
    const __m128i tmp10_lo = _mm_add_epi32(_mm_madd_epi16(p02_lo, pack16_xmm(8192,  10703)), vbias);
    const __m128i tmp10_hi = _mm_add_epi32(_mm_madd_epi16(p02_hi, pack16_xmm(8192,  10703)), vbias);
    const __m128i tmp13_lo = _mm_add_epi32(_mm_madd_epi16(p02_lo, pack16_xmm(8192, -10703)), vbias);
    const __m128i tmp13_hi = _mm_add_epi32(_mm_madd_epi16(p02_hi, pack16_xmm(8192, -10703)), vbias);
    const __m128i tmp11_lo = _mm_add_epi32(_mm_madd_epi16(p02_lo, pack16_xmm(8192,   4433)), vbias);
    const __m128i tmp11_hi = _mm_add_epi32(_mm_madd_epi16(p02_hi, pack16_xmm(8192,   4433)), vbias);
    const __m128i tmp12_lo = _mm_add_epi32(_mm_madd_epi16(p02_lo, pack16_xmm(8192,  -4433)), vbias);
    const __m128i tmp12_hi = _mm_add_epi32(_mm_madd_epi16(p02_hi, pack16_xmm(8192,  -4433)), vbias);

    const __m128i p31_lo = _mm_unpacklo_epi16(in3, in1);
    const __m128i p31_hi = _mm_unpackhi_epi16(in3, in1);
    const __m128i o0_lo  = _mm_madd_epi16(p31_lo, pack16_xmm( -6436,  2260));
    const __m128i o0_hi  = _mm_madd_epi16(p31_hi, pack16_xmm( -6436,  2260));
    const __m128i o1_lo  = _mm_madd_epi16(p31_lo, pack16_xmm(-11362,  6437));
    const __m128i o1_hi  = _mm_madd_epi16(p31_hi, pack16_xmm(-11362,  6437));
    const __m128i o2_lo  = _mm_madd_epi16(p31_lo, pack16_xmm( -2259,  9633));
    const __m128i o2_hi  = _mm_madd_epi16(p31_hi, pack16_xmm( -2259,  9633));
    const __m128i o3_lo  = _mm_madd_epi16(p31_lo, pack16_xmm(  9633, 11363));
    const __m128i o3_hi  = _mm_madd_epi16(p31_hi, pack16_xmm(  9633, 11363));

    out0 = _mm_packs_epi32(_mm_srai_epi32(_mm_add_epi32(tmp10_lo, o3_lo), 18),
                           _mm_srai_epi32(_mm_add_epi32(tmp10_hi, o3_hi), 18));
    out7 = _mm_packs_epi32(_mm_srai_epi32(_mm_sub_epi32(tmp10_lo, o3_lo), 18),
                           _mm_srai_epi32(_mm_sub_epi32(tmp10_hi, o3_hi), 18));
    out1 = _mm_packs_epi32(_mm_srai_epi32(_mm_add_epi32(tmp11_lo, o2_lo), 18),
                           _mm_srai_epi32(_mm_add_epi32(tmp11_hi, o2_hi), 18));
    out6 = _mm_packs_epi32(_mm_srai_epi32(_mm_sub_epi32(tmp11_lo, o2_lo), 18),
                           _mm_srai_epi32(_mm_sub_epi32(tmp11_hi, o2_hi), 18));
    out2 = _mm_packs_epi32(_mm_srai_epi32(_mm_add_epi32(tmp12_lo, o1_lo), 18),
                           _mm_srai_epi32(_mm_add_epi32(tmp12_hi, o1_hi), 18));
    out5 = _mm_packs_epi32(_mm_srai_epi32(_mm_sub_epi32(tmp12_lo, o1_lo), 18),
                           _mm_srai_epi32(_mm_sub_epi32(tmp12_hi, o1_hi), 18));
    out3 = _mm_packs_epi32(_mm_srai_epi32(_mm_add_epi32(tmp13_lo, o0_lo), 18),
                           _mm_srai_epi32(_mm_add_epi32(tmp13_hi, o0_hi), 18));
    out4 = _mm_packs_epi32(_mm_srai_epi32(_mm_sub_epi32(tmp13_lo, o0_lo), 18),
                           _mm_srai_epi32(_mm_sub_epi32(tmp13_hi, o0_hi), 18));
}

LJ_FORCE_INLINE bool dodct_sparse2x2_sse41(__m128i d0, __m128i d1,
                                           __m128i& out0, __m128i& out1, __m128i& out2, __m128i& out3,
                                           __m128i& out4, __m128i& out5, __m128i& out6, __m128i& out7) noexcept {
    const __m128i p01 = _mm_unpacklo_epi16(d0, d1);
    const __m128i b11 = _mm_set1_epi32(1024);
    auto p1_step = [&](int16_t w) noexcept {
        return _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(p01, pack16_xmm(8192, w)), b11), 11);
    };
    const __m128i o0 = p1_step( 11363), o1 = p1_step( 9633), o2 = p1_step( 6437), o3 = p1_step( 2260);
    const __m128i o4 = p1_step( -2260), o5 = p1_step(-6437), o6 = p1_step(-9633), o7 = p1_step(-11363);

    const __m128i u01 = _mm_unpacklo_epi32(o0, o1);
    const __m128i u23 = _mm_unpacklo_epi32(o2, o3);
    const __m128i u45 = _mm_unpacklo_epi32(o4, o5);
    const __m128i u67 = _mm_unpacklo_epi32(o6, o7);
    const __m128i t0  = _mm_packs_epi32(_mm_unpacklo_epi64(u01, u23), _mm_unpacklo_epi64(u45, u67));
    const __m128i t1  = _mm_packs_epi32(_mm_unpackhi_epi64(u01, u23), _mm_unpackhi_epi64(u45, u67));

    const __m128i bias_32k = _mm_set1_epi16(32767);
    const __m128i umax = _mm_max_epu16(_mm_add_epi16(t0, bias_32k), _mm_add_epi16(t1, bias_32k));
    const __m128i over = _mm_subs_epu16(umax, _mm_set1_epi16(static_cast<int16_t>(65533u)));
    if (_mm_testz_si128(over, over) == 0) [[unlikely]] {
        return false;
    }

    const __m128i t01_lo = _mm_unpacklo_epi16(t0, t1);
    const __m128i t01_hi = _mm_unpackhi_epi16(t0, t1);
    const __m128i b18    = _mm_set1_epi32(131072);
    auto p2_step = [&](int16_t w) noexcept {
        const __m128i kw = pack16_xmm(8192, w);
        return _mm_packs_epi32(
            _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(t01_lo, kw), b18), 18),
            _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(t01_hi, kw), b18), 18));
    };
    out0 = p2_step( 11363);
    out1 = p2_step(  9633);
    out2 = p2_step(  6437);
    out3 = p2_step(  2260);
    out4 = p2_step( -2260);
    out5 = p2_step( -6437);
    out6 = p2_step( -9633);
    out7 = p2_step(-11363);
    return true;
}

inline bool check_input_slow_1block_sse41(const int16_t* c, const QuantTableData& q, uint32_t rows) noexcept {
    if (q.safe_c_limit_32k > 0) {
        __m128i max_abs = _mm_setzero_si128();
        for (uint32_t r = 0; r < rows; ++r) {
            const __m128i cr = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + r * 8u));
            max_abs = _mm_max_epu16(max_abs, _mm_abs_epi16(cr));
        }
        const __m128i over = _mm_subs_epu16(max_abs, _mm_set1_epi16(static_cast<int16_t>(q.safe_c_limit_32k)));
        if (_mm_testz_si128(over, over) != 0) return true;
    }
    __m128i bad_in = _mm_setzero_si128();
    for (uint32_t r = 0; r < rows; ++r) {
        const __m128i cr = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + r * 8u));
        const __m128i qr = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q.values + r * 8u));
        const __m128i dr = _mm_mullo_epi16(cr, qr);
        const __m128i hr = _mm_xor_si128(_mm_mulhi_epi16(cr, qr), _mm_srai_epi16(dr, 15));
        bad_in = _mm_or_si128(bad_in, _mm_or_si128(_mm_srai_epi16(qr, 15), hr));
    }
    return _mm_testz_si128(bad_in, bad_in) != 0;
}

LJ_FORCE_INLINE bool compute_1block_outputs_sse41(const int16_t* c, const QuantTableData& q, BlockSparsity sp,
                                                  __m128i& out0, __m128i& out1, __m128i& out2, __m128i& out3,
                                                  __m128i& out4, __m128i& out5, __m128i& out6, __m128i& out7) noexcept {
    const uint32_t rows = is_sparse_2x2(sp) ? 2u : (is_sparse_4x4(sp) ? 4u : 8u);
    bool need_slow_in = true;
    if (q.ac_i8_safe_32k && is_ac_i8_bounded(sp)) {
        const uint32_t lim2 = static_cast<uint32_t>(q.dc_safe_limit_32k) * 2u;
        need_slow_in = (static_cast<uint32_t>(static_cast<int32_t>(c[0]) + q.dc_safe_limit_32k) > lim2);
    }
    if (need_slow_in) [[unlikely]] {
        if (!check_input_slow_1block_sse41(c, q, rows)) [[unlikely]] {
            return false;
        }
    }

    auto dq_row = [&](size_t off) noexcept {
        return _mm_mullo_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + off)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(q.values + off)));
    };
    if (rows == 2u) {
        return dodct_sparse2x2_sse41(dq_row(0), dq_row(8), out0, out1, out2, out3, out4, out5, out6, out7);
    }
    if (rows == 4u) {
        __m128i o0, o1, o2, o3, o4, o5, o6, o7;
        dodct_pass1_sparse4x4_sse41(dq_row(0), dq_row(8), dq_row(16), dq_row(24), o0, o1, o2, o3, o4, o5, o6, o7);
        __m128i t0, t1, t2, t3;
        transpose_4x8_half_1block_i16_sse41(o0, o1, o2, o3, o4, o5, o6, o7, t0, t1, t2, t3);
        const __m128i bias_32k = _mm_set1_epi16(32767);
        const __m128i umax = _mm_max_epu16(
            _mm_max_epu16(_mm_add_epi16(t0, bias_32k), _mm_add_epi16(t1, bias_32k)),
            _mm_max_epu16(_mm_add_epi16(t2, bias_32k), _mm_add_epi16(t3, bias_32k)));
        const __m128i over = _mm_subs_epu16(umax, _mm_set1_epi16(static_cast<int16_t>(65533u)));
        if (_mm_testz_si128(over, over) == 0) [[unlikely]] {
            return false;
        }
        dodct_pass2_sparse4x4_sse41(t0, t1, t2, t3, out0, out1, out2, out3, out4, out5, out6, out7);
        return true;
    }
    __m128i o0, o1, o2, o3, o4, o5, o6, o7;
    dodct_pass_1block_sse41(dq_row(0), dq_row(8), dq_row(16), dq_row(24),
                            dq_row(32), dq_row(40), dq_row(48), dq_row(56),
                            11, 1024, o0, o1, o2, o3, o4, o5, o6, o7);
    __m128i t0, t1, t2, t3, t4, t5, t6, t7;
    transpose_8x8_1block_i16_sse41(o0, o1, o2, o3, o4, o5, o6, o7, t0, t1, t2, t3, t4, t5, t6, t7);

    const __m128i bias_32k = _mm_set1_epi16(32767);
    const __m128i u01  = _mm_max_epu16(_mm_add_epi16(t0, bias_32k), _mm_add_epi16(t1, bias_32k));
    const __m128i u23  = _mm_max_epu16(_mm_add_epi16(t2, bias_32k), _mm_add_epi16(t3, bias_32k));
    const __m128i u45  = _mm_max_epu16(_mm_add_epi16(t4, bias_32k), _mm_add_epi16(t5, bias_32k));
    const __m128i u67  = _mm_max_epu16(_mm_add_epi16(t6, bias_32k), _mm_add_epi16(t7, bias_32k));
    const __m128i umax = _mm_max_epu16(_mm_max_epu16(u01, u23), _mm_max_epu16(u45, u67));
    const __m128i over = _mm_subs_epu16(umax, _mm_set1_epi16(static_cast<int16_t>(65533u)));
    if (_mm_testz_si128(over, over) == 0) [[unlikely]] {
        return false;
    }
    dodct_pass_1block_sse41(t0, t1, t2, t3, t4, t5, t6, t7, 18, 131072,
                            out0, out1, out2, out3, out4, out5, out6, out7);
    return true;
}

template <typename SampleT, bool SignedCentered>
LJ_NOINLINE void idct_1block_sse41_core(const int16_t* c, const QuantTableData& q,
                                        SampleT* out, size_t stride, BlockSparsity sp) noexcept {
    __m128i out0, out1, out2, out3, out4, out5, out6, out7;
    if (!compute_1block_outputs_sse41(c, q, sp, out0, out1, out2, out3, out4, out5, out6, out7)) [[unlikely]] {
        if constexpr (SignedCentered) scalar::idct_8x8_islow_i8(c, q.values, out, stride);
        else scalar::idct_8x8_islow_u8(c, q.values, out, stride);
        return;
    }

    __m128i q04 = _mm_packs_epi16(out0, out4);
    __m128i q15 = _mm_packs_epi16(out1, out5);
    __m128i q26 = _mm_packs_epi16(out2, out6);
    __m128i q37 = _mm_packs_epi16(out3, out7);
    if constexpr (!SignedCentered) {
        const __m128i center = _mm_set1_epi8(-128);
        q04 = _mm_add_epi8(q04, center);
        q15 = _mm_add_epi8(q15, center);
        q26 = _mm_add_epi8(q26, center);
        q37 = _mm_add_epi8(q37, center);
    }

    const __m128i u0 = _mm_unpacklo_epi8(q04, q15);
    const __m128i u1 = _mm_unpackhi_epi8(q04, q15);
    const __m128i u2 = _mm_unpacklo_epi8(q26, q37);
    const __m128i u3 = _mm_unpackhi_epi8(q26, q37);

    const __m128i v0 = _mm_unpacklo_epi16(u0, u2);
    const __m128i v1 = _mm_unpackhi_epi16(u0, u2);
    const __m128i v2 = _mm_unpacklo_epi16(u1, u3);
    const __m128i v3 = _mm_unpackhi_epi16(u1, u3);

    const __m128i row01 = _mm_unpacklo_epi32(v0, v2);
    const __m128i row23 = _mm_unpackhi_epi32(v0, v2);
    const __m128i row45 = _mm_unpacklo_epi32(v1, v3);
    const __m128i row67 = _mm_unpackhi_epi32(v1, v3);

    auto store_pair = [&](__m128i r, size_t r0) noexcept {
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out + (r0 + 0u) * stride), r);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out + (r0 + 1u) * stride), _mm_unpackhi_epi64(r, r));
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
LJ_FORCE_INLINE void idct_1block_sse41(const int16_t* c, const QuantTableData& q,
                                       SampleT* out, size_t stride, BlockSparsity sp) noexcept {
    if (sp == BlockSparsity::DcOnly) {
        const uint64_t fill = dc_only_fill_u64<SampleT>(c[0], q.values[0]);
        for (size_t r = 0; r < 8u; ++r) std::memcpy(out + r * stride, &fill, 8u);
        return;
    }
    idct_1block_sse41_core<SampleT, std::is_signed_v<SampleT>>(c, q, out, stride, sp);
}

LJ_FORCE_INLINE BlockSparsity classify_block_sse41(const int16_t* c) noexcept {
    const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 0));
    const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 8));
    const __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 16));
    const __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 24));
    const __m128i r4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 32));
    const __m128i r5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 40));
    const __m128i r6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 48));
    const __m128i r7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 56));

    const __m128i r0_ac = _mm_insert_epi16(r0, 0, 0);
    const __m128i lo_or = _mm_or_si128(_mm_or_si128(r0_ac, r1), _mm_or_si128(r2, r3));
    const __m128i hi_or = _mm_or_si128(_mm_or_si128(r4, r5), _mm_or_si128(r6, r7));
    const bool hi_zero  = (_mm_testz_si128(hi_or, hi_or) != 0);
    if (hi_zero && _mm_testz_si128(lo_or, lo_or) != 0) {
        return BlockSparsity::DcOnly;
    }

    __m128i max_abs = _mm_max_epu16(
        _mm_max_epu16(_mm_abs_epi16(r0_ac), _mm_abs_epi16(r1)),
        _mm_max_epu16(_mm_abs_epi16(r2),    _mm_abs_epi16(r3)));
    if (!hi_zero) {
        const __m128i m45 = _mm_max_epu16(_mm_abs_epi16(r4), _mm_abs_epi16(r5));
        const __m128i m67 = _mm_max_epu16(_mm_abs_epi16(r6), _mm_abs_epi16(r7));
        max_abs = _mm_max_epu16(max_abs, _mm_max_epu16(m45, m67));
    }
    const __m128i over127 = _mm_subs_epu16(max_abs, _mm_set1_epi16(127));
    const bool ac_i8 = (_mm_testz_si128(over127, over127) != 0);

    if (hi_zero) {
        if (ac_i8) {
            const __m128i r23 = _mm_or_si128(r2, r3);
            const __m128i mask27 = _mm_setr_epi16(0, 0, -1, -1, -1, -1, -1, -1);
            if (_mm_testz_si128(r23, r23) != 0 && _mm_testz_si128(_mm_or_si128(r0, r1), mask27) != 0) {
                return BlockSparsity::Sparse2x2;
            }
        }
        const __m128i mask47 = _mm_setr_epi16(0, 0, 0, 0, -1, -1, -1, -1);
        const __m128i lo_all = _mm_or_si128(_mm_or_si128(r0, r1), _mm_or_si128(r2, r3));
        if (_mm_testz_si128(lo_all, mask47) != 0) {
            return ac_i8 ? BlockSparsity::Sparse4x4 : BlockSparsity::Sparse4x4Wide;
        }
    }
    return ac_i8 ? BlockSparsity::Full8x8 : BlockSparsity::Full8x8Wide;
}

template <bool SignedCentered>
LJ_NOINLINE void idct_1block_to_i16_sse41(const int16_t* c, const QuantTableData& q,
                                          BlockSparsity sp, __m128i rows[8]) noexcept {
    auto dc_i16 = [&q](int16_t c0) noexcept -> int16_t {
        const int32_t s = static_cast<int32_t>((static_cast<int64_t>(c0) * q.values[0] + 4) >> 3);
        if constexpr (SignedCentered) {
            return static_cast<int16_t>(::litejpeg::detail::clamp_i8(s));
        } else {
            return static_cast<int16_t>(::litejpeg::detail::clamp_u8(s + 128));
        }
    };
    if (sp == BlockSparsity::DcOnly) {
        const __m128i row = _mm_set1_epi16(dc_i16(c[0]));
        for (uint32_t r = 0; r < 8u; ++r) rows[r] = row;
        return;
    }
    __m128i out0, out1, out2, out3, out4, out5, out6, out7;
    if (compute_1block_outputs_sse41(c, q, sp, out0, out1, out2, out3, out4, out5, out6, out7)) {
        transpose_8x8_1block_i16_sse41(out0, out1, out2, out3, out4, out5, out6, out7,
                                       rows[0], rows[1], rows[2], rows[3], rows[4], rows[5], rows[6], rows[7]);
        const __m128i c_min = _mm_set1_epi16(-128);
        const __m128i c_max = _mm_set1_epi16(127);
        const __m128i c_128 = _mm_set1_epi16(128);
        for (uint32_t r = 0; r < 8u; ++r) {
            __m128i clamped = _mm_max_epi16(_mm_min_epi16(rows[r], c_max), c_min);
            if constexpr (!SignedCentered) {
                clamped = _mm_add_epi16(clamped, c_128);
            }
            rows[r] = clamped;
        }
        return;
    }
    using SampleT = std::conditional_t<SignedCentered, int8_t, uint8_t>;
    alignas(16) SampleT tmp[64];
    if constexpr (SignedCentered) scalar::idct_8x8_islow_i8(c, q.values, tmp, 8u);
    else scalar::idct_8x8_islow_u8(c, q.values, tmp, 8u);
    for (uint32_t r = 0; r < 8u; ++r) {
        const __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(tmp + r * 8u));
        rows[r] = SignedCentered ? _mm_cvtepi8_epi16(v) : _mm_cvtepu8_epi16(v);
    }
}

template <PixelFormat Fmt>
LJ_NOINLINE void idct_444_direct_packed_sse41_fmt(const int16_t* LJ_RESTRICT blocks,
                                                   const BlockSparsity* LJ_RESTRICT sparsities,
                                                   const QuantTableData& qy,
                                                   const QuantTableData& qcb,
                                                   const QuantTableData& qcr,
                                                   uint8_t* LJ_RESTRICT dst,
                                                   size_t dst_stride) noexcept {
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    for (uint32_t half = 0u; half < 2u; ++half) {
        const uint32_t m0 = half * 2u;
        const uint32_t m1 = m0 + 1u;
        __m128i y0[8], cb0[8], cr0[8], y1[8], cb1[8], cr1[8];
        idct_1block_to_i16_sse41<false>(blocks + m0 * 192u + 0u * 64u, qy,  sparsities[m0 * 3u + 0u], y0);
        idct_1block_to_i16_sse41<true> (blocks + m0 * 192u + 1u * 64u, qcb, sparsities[m0 * 3u + 1u], cb0);
        idct_1block_to_i16_sse41<true> (blocks + m0 * 192u + 2u * 64u, qcr, sparsities[m0 * 3u + 2u], cr0);
        idct_1block_to_i16_sse41<false>(blocks + m1 * 192u + 0u * 64u, qy,  sparsities[m1 * 3u + 0u], y1);
        idct_1block_to_i16_sse41<true> (blocks + m1 * 192u + 1u * 64u, qcb, sparsities[m1 * 3u + 1u], cb1);
        idct_1block_to_i16_sse41<true> (blocks + m1 * 192u + 2u * 64u, qcr, sparsities[m1 * 3u + 2u], cr1);

        uint8_t* row_dst = dst + static_cast<size_t>(half) * 16u * bpp;
        for (uint32_t r = 0u; r < 8u; ++r) {
            __m128i r0, g0, b0, r1, g1, b1;
            common::ycbcr8_i16_to_rgb8_i16_sse41(y0[r], cb0[r], cr0[r], r0, g0, b0);
            common::ycbcr8_i16_to_rgb8_i16_sse41(y1[r], cb1[r], cr1[r], r1, g1, b1);
            common::store_16px_rgb_bytes_sse41(
                _mm_packus_epi16(r0, r1), _mm_packus_epi16(g0, g1), _mm_packus_epi16(b0, b1),
                row_dst + static_cast<size_t>(r) * dst_stride, Fmt);
        }
    }
}

// -----------------------------------------------------------------------------
// Native 128-bit Reduced 4x4 & 2x2 ISLOW IDCT (1-block & 2-block SSE4.1)
// -----------------------------------------------------------------------------
template <typename T>
LJ_FORCE_INLINE uint8_t dc_reduced_byte_sse41(int16_t dc, uint16_t q0) noexcept {
    const int32_t s = static_cast<int32_t>((static_cast<int64_t>(dc) * q0 + 4) >> 3);
    if constexpr (std::is_signed_v<T>) {
        return static_cast<uint8_t>(::litejpeg::detail::clamp_i8(s));
    } else {
        return ::litejpeg::detail::clamp_u8(s + 128);
    }
}

LJ_FORCE_INLINE __m128i pair_words_128(__m128i a, __m128i b) noexcept {
    return _mm_blend_epi16(a, _mm_slli_epi32(b, 16), 0xaa);
}

template <int Shift>
LJ_FORCE_INLINE void reduced_4x4_pass_128(__m128i dc, __m128i f1, __m128i f2, __m128i f3,
                                          __m128i f5, __m128i f6, __m128i f7,
                                          __m128i (&out)[4]) noexcept {
    const __m128i base  = _mm_add_epi32(_mm_slli_epi32(dc, 14), _mm_set1_epi32(1 << (Shift - 1)));
    const __m128i even  = _mm_madd_epi16(pair_words_128(f2, f6), pack16_xmm(15137, -6270));
    const __m128i f13   = pair_words_128(f1, f3);
    const __m128i f57   = pair_words_128(f5, f7);
    const __m128i outer = _mm_add_epi32(_mm_madd_epi16(f13, pack16_xmm(20995, 7373)),
                                        _mm_madd_epi16(f57, pack16_xmm(-4926, -4176)));
    const __m128i inner = _mm_add_epi32(_mm_madd_epi16(f13, pack16_xmm(8697, -17799)),
                                        _mm_madd_epi16(f57, pack16_xmm(11893, -1730)));
    const __m128i plus  = _mm_add_epi32(base, even);
    const __m128i minus = _mm_sub_epi32(base, even);
    out[0] = _mm_srai_epi32(_mm_add_epi32(plus, outer), Shift);
    out[3] = _mm_srai_epi32(_mm_sub_epi32(plus, outer), Shift);
    out[1] = _mm_srai_epi32(_mm_add_epi32(minus, inner), Shift);
    out[2] = _mm_srai_epi32(_mm_sub_epi32(minus, inner), Shift);
}

LJ_FORCE_INLINE void transpose_4x4_s32_sse41(const __m128i in[4], __m128i out[4]) noexcept {
    const __m128i a = _mm_unpacklo_epi32(in[0], in[1]);
    const __m128i b = _mm_unpacklo_epi32(in[2], in[3]);
    const __m128i d = _mm_unpackhi_epi32(in[0], in[1]);
    const __m128i e = _mm_unpackhi_epi32(in[2], in[3]);
    out[0] = _mm_unpacklo_epi64(a, b);
    out[1] = _mm_unpackhi_epi64(a, b);
    out[2] = _mm_unpacklo_epi64(d, e);
    out[3] = _mm_unpackhi_epi64(d, e);
}

LJ_FORCE_INLINE bool reduced_4x4_pass1_1block_sse41(const int16_t* c, const QuantTableData& q,
                                                    BlockSparsity sp, __m128i (&cols)[8]) noexcept {
    const __m128i high_bits = _mm_set1_epi32(~16383);
    const __m128i zero = _mm_setzero_si128();
    const bool fast_16k = q.ac_i8_safe && is_ac_i8_bounded(sp) &&
        static_cast<uint32_t>(static_cast<int32_t>(c[0]) + q.dc_safe_limit) <=
        static_cast<uint32_t>(q.dc_safe_limit) * 2u;

    if (is_sparse_4x4(sp)) {
        __m128i lo[4];
        if (fast_16k) {
            for (unsigned r = 0; r < 4u; ++r) {
                const __m128i cv = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c + 8u * r));
                const __m128i qv = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q.values + 8u * r));
                lo[r] = _mm_cvtepi16_epi32(_mm_mullo_epi16(cv, qv));
            }
        } else {
            __m128i mag = zero;
            for (unsigned r = 0; r < 4u; ++r) {
                const __m128i cv = _mm_cvtepi16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c + 8u * r)));
                const __m128i qv = _mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q.values + 8u * r)));
                lo[r] = _mm_mullo_epi32(cv, qv);
                mag = _mm_or_si128(mag, _mm_abs_epi32(lo[r]));
            }
            if (_mm_testz_si128(mag, high_bits) == 0) return false;
        }
        __m128i w[4];
        reduced_4x4_pass_128<12>(lo[0], lo[1], lo[2], lo[3], zero, zero, zero, w);
        const __m128i mag01 = _mm_or_si128(_mm_abs_epi32(w[0]), _mm_abs_epi32(w[1]));
        const __m128i mag23 = _mm_or_si128(_mm_abs_epi32(w[2]), _mm_abs_epi32(w[3]));
        if (_mm_testz_si128(_mm_or_si128(mag01, mag23), high_bits) == 0) return false;
        transpose_4x4_s32_sse41(w, cols);
        cols[4] = cols[5] = cols[6] = cols[7] = zero;
        return true;
    }

    __m128i lo[8]{}, hi[8]{};
    static constexpr unsigned kRows[7]{0, 1, 2, 3, 5, 6, 7};
    if (fast_16k) {
        for (unsigned r : kRows) {
            const __m128i cv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 8u * r));
            const __m128i qv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q.values + 8u * r));
            const __m128i pv = _mm_mullo_epi16(cv, qv);
            lo[r] = _mm_cvtepi16_epi32(pv);
            hi[r] = _mm_cvtepi16_epi32(_mm_srli_si128(pv, 8));
        }
    } else {
        __m128i mag = zero;
        for (unsigned r : kRows) {
            const __m128i c8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 8u * r));
            const __m128i q8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q.values + 8u * r));
            lo[r] = _mm_mullo_epi32(_mm_cvtepi16_epi32(c8), _mm_cvtepu16_epi32(q8));
            hi[r] = _mm_mullo_epi32(_mm_cvtepi16_epi32(_mm_srli_si128(c8, 8)), _mm_cvtepu16_epi32(_mm_srli_si128(q8, 8)));
            mag = _mm_or_si128(mag, _mm_or_si128(_mm_abs_epi32(lo[r]), _mm_abs_epi32(hi[r])));
        }
        if (_mm_testz_si128(mag, high_bits) == 0) return false;
    }
    __m128i wlo[4], whi[4];
    reduced_4x4_pass_128<12>(lo[0], lo[1], lo[2], lo[3], lo[5], lo[6], lo[7], wlo);
    reduced_4x4_pass_128<12>(hi[0], hi[1], hi[2], hi[3], hi[5], hi[6], hi[7], whi);
    const __m128i mag_lo = _mm_or_si128(_mm_or_si128(_mm_abs_epi32(wlo[0]), _mm_abs_epi32(wlo[1])),
                                        _mm_or_si128(_mm_abs_epi32(wlo[2]), _mm_abs_epi32(wlo[3])));
    const __m128i mag_hi = _mm_or_si128(_mm_or_si128(_mm_abs_epi32(whi[0]), _mm_abs_epi32(whi[1])),
                                        _mm_or_si128(_mm_abs_epi32(whi[2]), _mm_abs_epi32(whi[3])));
    if (_mm_testz_si128(_mm_or_si128(mag_lo, mag_hi), high_bits) == 0) return false;
    transpose_4x4_s32_sse41(wlo, cols);
    transpose_4x4_s32_sse41(whi, cols + 4);
    return true;
}

template <typename T>
LJ_FORCE_INLINE __m128i pack_4x4_bytes_sse41(const __m128i cols[8]) noexcept {
    __m128i w[4];
    reduced_4x4_pass_128<19>(cols[0], cols[1], cols[2], cols[3], cols[5], cols[6], cols[7], w);
    __m128i bytes = _mm_packs_epi16(_mm_packs_epi32(w[0], w[1]), _mm_packs_epi32(w[2], w[3]));
    if constexpr (!std::is_signed_v<T>) {
        bytes = _mm_xor_si128(bytes, _mm_set1_epi8(static_cast<char>(0x80)));
    }
    return _mm_shuffle_epi8(bytes, _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
}

template <typename T>
LJ_NOINLINE void idct_4x4_1block_sse41(const int16_t* c, const QuantTableData& q,
                                       T* out, size_t stride, BlockSparsity sp) noexcept {
    if (sp == BlockSparsity::DcOnly) {
        const uint32_t fill = static_cast<uint32_t>(dc_reduced_byte_sse41<T>(c[0], q.values[0])) * 0x01010101u;
        for (size_t r = 0; r < 4u; ++r) std::memcpy(out + r * stride, &fill, 4u);
        return;
    }
    __m128i cols[8];
    if (!reduced_4x4_pass1_1block_sse41(c, q, sp, cols)) [[unlikely]] {
        if constexpr (std::is_signed_v<T>) scalar::idct_4x4_islow_i8(c, q.values, out, stride);
        else scalar::idct_4x4_islow_u8(c, q.values, out, stride);
        return;
    }
    const __m128i samples = pack_4x4_bytes_sse41<T>(cols);
    _mm_storeu_si32(out + 0u * stride, samples);
    _mm_storeu_si32(out + 1u * stride, _mm_srli_si128(samples, 4));
    _mm_storeu_si32(out + 2u * stride, _mm_srli_si128(samples, 8));
    _mm_storeu_si32(out + 3u * stride, _mm_srli_si128(samples, 12));
}

template <typename T>
LJ_NOINLINE void idct_4x4_2blocks_sse41(const int16_t* cA, const int16_t* cB, const QuantTableData& q,
                                        T* out, size_t stride, BlockSparsity spA, BlockSparsity spB) noexcept {
    if (spA == BlockSparsity::DcOnly && spB == BlockSparsity::DcOnly) {
        const uint32_t fA = static_cast<uint32_t>(dc_reduced_byte_sse41<T>(cA[0], q.values[0])) * 0x01010101u;
        const uint32_t fB = static_cast<uint32_t>(dc_reduced_byte_sse41<T>(cB[0], q.values[0])) * 0x01010101u;
        const uint64_t fAB = static_cast<uint64_t>(fA) | (static_cast<uint64_t>(fB) << 32);
        for (size_t r = 0; r < 4u; ++r) std::memcpy(out + r * stride, &fAB, 8u);
        return;
    }
    if (spA == BlockSparsity::DcOnly || spB == BlockSparsity::DcOnly) {
        idct_4x4_1block_sse41<T>(cA, q, out + 0, stride, spA);
        idct_4x4_1block_sse41<T>(cB, q, out + 4, stride, spB);
        return;
    }
    __m128i colsA[8], colsB[8];
    if (!reduced_4x4_pass1_1block_sse41(cA, q, spA, colsA) ||
        !reduced_4x4_pass1_1block_sse41(cB, q, spB, colsB)) [[unlikely]] {
        idct_4x4_1block_sse41<T>(cA, q, out + 0, stride, spA);
        idct_4x4_1block_sse41<T>(cB, q, out + 4, stride, spB);
        return;
    }
    const __m128i sA  = pack_4x4_bytes_sse41<T>(colsA);
    const __m128i sB  = pack_4x4_bytes_sse41<T>(colsB);
    const __m128i r01 = _mm_unpacklo_epi32(sA, sB);
    const __m128i r23 = _mm_unpackhi_epi32(sA, sB);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 0u * stride), r01);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 1u * stride), _mm_unpackhi_epi64(r01, r01));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 2u * stride), r23);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 3u * stride), _mm_unpackhi_epi64(r23, r23));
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

LJ_FORCE_INLINE bool reduced_2x2_pass1_1block_sse41(const int16_t* c, const QuantTableData& q,
                                                    BlockSparsity sp,
                                                    __m128i& w0_lo, __m128i& w0_hi,
                                                    __m128i& w1_lo, __m128i& w1_hi) noexcept {
    const __m128i high_bits = _mm_set1_epi32(~16383);
    const __m128i zero = _mm_setzero_si128();
    const bool fast_16k = q.ac_i8_safe && is_ac_i8_bounded(sp) &&
        static_cast<uint32_t>(static_cast<int32_t>(c[0]) + q.dc_safe_limit) <=
        static_cast<uint32_t>(q.dc_safe_limit) * 2u;

    if (is_sparse_2x2(sp)) {
        __m128i f0, f1;
        if (fast_16k) {
            f0 = _mm_cvtepi16_epi32(_mm_mullo_epi16(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c + 0)),
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q.values + 0))));
            f1 = _mm_cvtepi16_epi32(_mm_mullo_epi16(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c + 8)),
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q.values + 8))));
        } else {
            f0 = _mm_mullo_epi32(_mm_cvtepi16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c + 0))),
                                 _mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q.values + 0))));
            f1 = _mm_mullo_epi32(_mm_cvtepi16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c + 8))),
                                 _mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q.values + 8))));
            if (_mm_testz_si128(_mm_or_si128(_mm_abs_epi32(f0), _mm_abs_epi32(f1)), high_bits) == 0) return false;
        }
        reduced_2x2_pass_128<13>(f0, f1, zero, zero, zero, w0_lo, w1_lo);
        if (_mm_testz_si128(_mm_or_si128(_mm_abs_epi32(w0_lo), _mm_abs_epi32(w1_lo)), high_bits) == 0) return false;
        w0_hi = zero;
        w1_hi = zero;
        return true;
    }

    __m128i lo[8]{}, hi[8]{};
    static constexpr unsigned kRows[5]{0, 1, 3, 5, 7};
    if (fast_16k) {
        for (unsigned r : kRows) {
            const __m128i cv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 8u * r));
            const __m128i qv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q.values + 8u * r));
            const __m128i pv = _mm_mullo_epi16(cv, qv);
            lo[r] = _mm_cvtepi16_epi32(pv);
            hi[r] = _mm_cvtepi16_epi32(_mm_srli_si128(pv, 8));
        }
    } else {
        __m128i mag = zero;
        for (unsigned r : kRows) {
            const __m128i c8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 8u * r));
            const __m128i q8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q.values + 8u * r));
            lo[r] = _mm_mullo_epi32(_mm_cvtepi16_epi32(c8), _mm_cvtepu16_epi32(q8));
            hi[r] = _mm_mullo_epi32(_mm_cvtepi16_epi32(_mm_srli_si128(c8, 8)), _mm_cvtepu16_epi32(_mm_srli_si128(q8, 8)));
            mag = _mm_or_si128(mag, _mm_or_si128(_mm_abs_epi32(lo[r]), _mm_abs_epi32(hi[r])));
        }
        if (_mm_testz_si128(mag, high_bits) == 0) return false;
    }
    reduced_2x2_pass_128<13>(lo[0], lo[1], lo[3], lo[5], lo[7], w0_lo, w1_lo);
    reduced_2x2_pass_128<13>(hi[0], hi[1], hi[3], hi[5], hi[7], w0_hi, w1_hi);
    const __m128i mag_lo = _mm_or_si128(_mm_abs_epi32(w0_lo), _mm_abs_epi32(w1_lo));
    const __m128i mag_hi = _mm_or_si128(_mm_abs_epi32(w0_hi), _mm_abs_epi32(w1_hi));
    return _mm_testz_si128(_mm_or_si128(mag_lo, mag_hi), high_bits) != 0;
}

template <typename T>
LJ_NOINLINE void idct_2x2_1block_sse41(const int16_t* c, const QuantTableData& q,
                                       T* out, size_t stride, BlockSparsity sp) noexcept {
    if (sp == BlockSparsity::DcOnly) {
        const uint8_t b = dc_reduced_byte_sse41<T>(c[0], q.values[0]);
        const uint16_t fill = static_cast<uint16_t>(static_cast<uint32_t>(b) * 0x0101u);
        std::memcpy(out + 0u * stride, &fill, 2u);
        std::memcpy(out + 1u * stride, &fill, 2u);
        return;
    }
    __m128i w0_lo, w0_hi, w1_lo, w1_hi;
    if (!reduced_2x2_pass1_1block_sse41(c, q, sp, w0_lo, w0_hi, w1_lo, w1_hi)) [[unlikely]] {
        if constexpr (std::is_signed_v<T>) scalar::idct_2x2_islow_i8(c, q.values, out, stride);
        else scalar::idct_2x2_islow_u8(c, q.values, out, stride);
        return;
    }
    const __m128i u0_lo = _mm_unpacklo_epi32(w0_lo, w1_lo);
    const __m128i u1_lo = _mm_unpackhi_epi32(w0_lo, w1_lo);
    const __m128i u0_hi = _mm_unpacklo_epi32(w0_hi, w1_hi);
    const __m128i u1_hi = _mm_unpackhi_epi32(w0_hi, w1_hi);

    __m128i out0, out1;
    reduced_2x2_pass_128<20>(
        _mm_unpacklo_epi64(u0_lo, u0_lo),
        _mm_unpackhi_epi64(u0_lo, u0_lo),
        _mm_unpackhi_epi64(u1_lo, u1_lo),
        _mm_unpackhi_epi64(u0_hi, u0_hi),
        _mm_unpackhi_epi64(u1_hi, u1_hi), out0, out1);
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
LJ_NOINLINE void idct_2x2_2blocks_sse41(const int16_t* cA, const int16_t* cB, const QuantTableData& q,
                                        T* out, size_t stride, BlockSparsity spA, BlockSparsity spB) noexcept {
    if (spA == BlockSparsity::DcOnly && spB == BlockSparsity::DcOnly) {
        const uint16_t fA = static_cast<uint16_t>(static_cast<uint32_t>(dc_reduced_byte_sse41<T>(cA[0], q.values[0])) * 0x0101u);
        const uint16_t fB = static_cast<uint16_t>(static_cast<uint32_t>(dc_reduced_byte_sse41<T>(cB[0], q.values[0])) * 0x0101u);
        const uint32_t fAB = static_cast<uint32_t>(fA) | (static_cast<uint32_t>(fB) << 16);
        std::memcpy(out + 0u * stride, &fAB, 4u);
        std::memcpy(out + 1u * stride, &fAB, 4u);
        return;
    }
    if (spA == BlockSparsity::DcOnly || spB == BlockSparsity::DcOnly) {
        idct_2x2_1block_sse41<T>(cA, q, out + 0, stride, spA);
        idct_2x2_1block_sse41<T>(cB, q, out + 2, stride, spB);
        return;
    }
    __m128i w0A_lo, w0A_hi, w1A_lo, w1A_hi, w0B_lo, w0B_hi, w1B_lo, w1B_hi;
    if (!reduced_2x2_pass1_1block_sse41(cA, q, spA, w0A_lo, w0A_hi, w1A_lo, w1A_hi) ||
        !reduced_2x2_pass1_1block_sse41(cB, q, spB, w0B_lo, w0B_hi, w1B_lo, w1B_hi)) [[unlikely]] {
        idct_2x2_1block_sse41<T>(cA, q, out + 0, stride, spA);
        idct_2x2_1block_sse41<T>(cB, q, out + 2, stride, spB);
        return;
    }
    const __m128i u0A_lo = _mm_unpacklo_epi32(w0A_lo, w1A_lo);
    const __m128i u1A_lo = _mm_unpackhi_epi32(w0A_lo, w1A_lo);
    const __m128i u0A_hi = _mm_unpacklo_epi32(w0A_hi, w1A_hi);
    const __m128i u1A_hi = _mm_unpackhi_epi32(w0A_hi, w1A_hi);

    const __m128i u0B_lo = _mm_unpacklo_epi32(w0B_lo, w1B_lo);
    const __m128i u1B_lo = _mm_unpackhi_epi32(w0B_lo, w1B_lo);
    const __m128i u0B_hi = _mm_unpacklo_epi32(w0B_hi, w1B_hi);
    const __m128i u1B_hi = _mm_unpackhi_epi32(w0B_hi, w1B_hi);

    __m128i out0, out1;
    reduced_2x2_pass_128<20>(
        _mm_unpacklo_epi64(u0A_lo, u0B_lo),
        _mm_unpackhi_epi64(u0A_lo, u0B_lo),
        _mm_unpackhi_epi64(u1A_lo, u1B_lo),
        _mm_unpackhi_epi64(u0A_hi, u0B_hi),
        _mm_unpackhi_epi64(u1A_hi, u1B_hi), out0, out1);
    __m128i bytes = _mm_packs_epi16(_mm_packs_epi32(out0, out1), _mm_setzero_si128());
    if constexpr (!std::is_signed_v<T>) {
        bytes = _mm_xor_si128(bytes, _mm_set1_epi8(static_cast<char>(0x80)));
    }
    bytes = _mm_shuffle_epi8(bytes, _mm_setr_epi8(0, 4, 2, 6, 1, 5, 3, 7, -1, -1, -1, -1, -1, -1, -1, -1));
    _mm_storeu_si32(out + 0u * stride, bytes);
    _mm_storeu_si32(out + 1u * stride, _mm_srli_si128(bytes, 4));
}

enum class Sampling { Gray, Direct, Box, FancyH, FancyHV };

template <Sampling Mode>
__m128i chroma(const int8_t* cur, const int8_t* adjacent, uint32_t x, uint32_t width, unsigned n) noexcept {
    if constexpr (Mode == Sampling::Direct) {
        uint32_t word = 0;
        std::memcpy(&word, cur + x, n);
        return _mm_cvtepi8_epi32(_mm_cvtsi32_si128(static_cast<int>(word)));
    } else {
        const unsigned a = x / 2, b = std::min(a + 1, width - 1);
        const __m128i center = _mm_setr_epi32(cur[a], cur[a], cur[b], cur[b]);
        if constexpr (Mode == Sampling::Box) return center;
        const unsigned l = a ? a - 1 : 0, r = std::min(b + 1, width - 1);
        const __m128i neighbor = _mm_setr_epi32(cur[l], cur[b], cur[a], cur[r]);
        const auto triple = [](__m128i v) { return _mm_add_epi32(v, _mm_add_epi32(v, v)); };
        if constexpr (Mode == Sampling::FancyHV) {
            const __m128i v = _mm_add_epi32(triple(center), _mm_setr_epi32(adjacent[a], adjacent[a], adjacent[b], adjacent[b]));
            const __m128i w = _mm_add_epi32(triple(neighbor), _mm_setr_epi32(adjacent[l], adjacent[b], adjacent[a], adjacent[r]));
            return _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(triple(v), w), _mm_setr_epi32(8, 7, 8, 7)), 4);
        } else {
            return _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(triple(center), neighbor), _mm_setr_epi32(1, 2, 1, 2)), 2);
        }
    }
}

template <Sampling Mode, PixelFormat Fmt>
unsigned packed_tail4_sse41(const uint8_t* y, const int8_t* cb, const int8_t* cb_adj,
                            const int8_t* cr, const int8_t* cr_adj, uint8_t* dst,
                            unsigned cw, unsigned x, unsigned stop) noexcept {
    constexpr bool bgr = (Fmt == PixelFormat::BGR24 || Fmt == PixelFormat::BGRA32);
    constexpr unsigned bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    for (; x < stop; x += 4) {
        const unsigned n = std::min(4u, stop - x);
        uint32_t luma = 0;
        std::memcpy(&luma, y + x, n);
        const __m128i yy = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(luma)));
        __m128i red = yy, green = yy, blue = yy;
        if constexpr (Mode != Sampling::Gray) {
            const __m128i u = chroma<Mode>(cb, cb_adj, x, cw, n), v = chroma<Mode>(cr, cr_adj, x, cw, n);
            const auto channel = [yy](__m128i delta) {
                const auto val = _mm_add_epi32(yy, _mm_srai_epi32(_mm_add_epi32(delta, _mm_set1_epi32(32768)), 16));
                return _mm_min_epi32(_mm_max_epi32(val, _mm_setzero_si128()), _mm_set1_epi32(255));
            };
            red = channel(_mm_mullo_epi32(v, _mm_set1_epi32(91881)));
            blue = channel(_mm_mullo_epi32(u, _mm_set1_epi32(116130)));
            green = channel(_mm_add_epi32(_mm_mullo_epi32(u, _mm_set1_epi32(-22554)),
                                          _mm_mullo_epi32(v, _mm_set1_epi32(-46802))));
        }
        if constexpr (bgr) {
            const __m128i tmp = red;
            red = blue;
            blue = tmp;
        }
        __m128i pixels = _mm_or_si128(_mm_or_si128(red, _mm_slli_epi32(green, 8)),
                                      _mm_or_si128(_mm_slli_epi32(blue, 16), _mm_set1_epi32(-16777216)));
        if constexpr (bpp == 3u)
            pixels = _mm_shuffle_epi8(pixels, _mm_setr_epi8(0,1,2,4,5,6,8,9,10,12,13,14,-1,-1,-1,-1));
        auto* out = dst + static_cast<size_t>(x) * bpp;
        if (n == 4 && bpp == 4) _mm_storeu_si128(reinterpret_cast<__m128i*>(out), pixels);
        else if (n == 4) {
            _mm_storeu_si64(out, pixels);
            _mm_storeu_si32(out + 8, _mm_srli_si128(pixels, 8));
        } else std::memcpy(out, &pixels, n * bpp);
    }
    return x;
}

template <Sampling Mode>
LJ_FORCE_INLINE void h_fancy_8_shift_sse41(__m128i s0, int16_t s_left, int16_t s_right,
                                           __m128i& out_lo, __m128i& out_hi) noexcept {
    constexpr int shift = (Mode == Sampling::FancyHV) ? 4 : 2;
    const __m128i c8 = _mm_set1_epi16(Mode == Sampling::FancyHV ? 8 : 1);
    const __m128i c7 = _mm_set1_epi16(Mode == Sampling::FancyHV ? 7 : 2);
    const __m128i sm1 = _mm_alignr_epi8(s0, _mm_set1_epi16(s_left), 14);
    const __m128i sp1 = _mm_alignr_epi8(_mm_set1_epi16(s_right), s0, 2);
    const __m128i s3  = _mm_add_epi16(s0, _mm_slli_epi16(s0, 1));
    const __m128i ev  = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(s3, sm1), c8), shift);
    const __m128i od  = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(s3, sp1), c7), shift);
    out_lo = _mm_unpacklo_epi16(ev, od);
    out_hi = _mm_unpackhi_epi16(ev, od);
}

template <Sampling Mode, PixelFormat Fmt>
LJ_NOINLINE void packed_range_sse41_fmt(const uint8_t* LJ_RESTRICT y,
                                        const int8_t* LJ_RESTRICT cb, const int8_t* LJ_RESTRICT cb_adj,
                                        const int8_t* LJ_RESTRICT cr, const int8_t* LJ_RESTRICT cr_adj,
                                        uint8_t* LJ_RESTRICT dst, unsigned cw, unsigned width,
                                        unsigned begin, unsigned end) noexcept {
    constexpr unsigned ratio = (Mode == Sampling::Gray || Mode == Sampling::Direct) ? 1u : 2u;
    constexpr unsigned bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    unsigned x = ratio * begin;
    const unsigned limit = std::min(width, ratio * end);
    if (x >= limit) return;

    const __m128i z = _mm_setzero_si128();
    if constexpr (Mode == Sampling::Gray) {
        for (; x + 16u <= limit; x += 16u) {
            const __m128i yv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + x));
            common::store_16px_rgb_bytes_sse41(yv, yv, yv, dst + static_cast<size_t>(x) * bpp, Fmt);
        }
    } else if constexpr (Mode == Sampling::Direct) {
        for (; x + 16u <= limit; x += 16u) {
            const __m128i yv  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + x));
            const __m128i cbv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cb + x));
            const __m128i crv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cr + x));
            __m128i r0, g0, b0, r1, g1, b1;
            common::ycbcr8_i16_to_rgb8_i16_sse41(_mm_unpacklo_epi8(yv, z), _mm_cvtepi8_epi16(cbv), _mm_cvtepi8_epi16(crv), r0, g0, b0);
            common::ycbcr8_i16_to_rgb8_i16_sse41(_mm_unpackhi_epi8(yv, z), _mm_cvtepi8_epi16(_mm_srli_si128(cbv, 8)),
                                                 _mm_cvtepi8_epi16(_mm_srli_si128(crv, 8)), r1, g1, b1);
            common::store_16px_rgb_bytes_sse41(_mm_packus_epi16(r0, r1), _mm_packus_epi16(g0, g1),
                                               _mm_packus_epi16(b0, b1), dst + static_cast<size_t>(x) * bpp, Fmt);
        }
    } else if constexpr (Mode == Sampling::Box) {
        for (; x + 16u <= limit && (x / 2u) + 8u <= cw; x += 16u) {
            const unsigned a = x / 2u;
            const __m128i yv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + x));
            const __m128i u8 = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cb + a)));
            const __m128i v8 = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cr + a)));
            __m128i dr, dg, db;
            common::ycbcr8_chroma_deltas_sse41(u8, v8, dr, dg, db);
            const __m128i y_lo = _mm_unpacklo_epi8(yv, z);
            const __m128i y_hi = _mm_unpackhi_epi8(yv, z);
            const __m128i r0 = _mm_add_epi16(y_lo, _mm_unpacklo_epi16(dr, dr));
            const __m128i r1 = _mm_add_epi16(y_hi, _mm_unpackhi_epi16(dr, dr));
            const __m128i g0 = _mm_add_epi16(y_lo, _mm_unpacklo_epi16(dg, dg));
            const __m128i g1 = _mm_add_epi16(y_hi, _mm_unpackhi_epi16(dg, dg));
            const __m128i b0 = _mm_add_epi16(y_lo, _mm_unpacklo_epi16(db, db));
            const __m128i b1 = _mm_add_epi16(y_hi, _mm_unpackhi_epi16(db, db));
            common::store_16px_rgb_bytes_sse41(_mm_packus_epi16(r0, r1), _mm_packus_epi16(g0, g1),
                                               _mm_packus_epi16(b0, b1), dst + static_cast<size_t>(x) * bpp, Fmt);
        }
    } else {
        unsigned c_x = begin;
        const unsigned c_end = std::min(end, cw);
        if (c_x < c_end && cw >= 2u && limit >= 2u) {
            if (c_x == 0u) {
                int8_t cb2[2], cr2[2];
                if constexpr (Mode == Sampling::FancyHV) {
                    const int32_t s_cb0 = 3 * cb[0] + cb_adj[0];
                    const int32_t s_cb1 = 3 * cb[1] + cb_adj[1];
                    const int32_t s_cr0 = 3 * cr[0] + cr_adj[0];
                    const int32_t s_cr1 = 3 * cr[1] + cr_adj[1];
                    cb2[0] = static_cast<int8_t>((4 * s_cb0 + 8) >> 4);
                    cb2[1] = static_cast<int8_t>((3 * s_cb0 + s_cb1 + 7) >> 4);
                    cr2[0] = static_cast<int8_t>((4 * s_cr0 + 8) >> 4);
                    cr2[1] = static_cast<int8_t>((3 * s_cr0 + s_cr1 + 7) >> 4);
                } else {
                    cb2[0] = cb[0];
                    cb2[1] = static_cast<int8_t>((3 * cb[0] + cb[1] + 2) >> 2);
                    cr2[0] = cr[0];
                    cr2[1] = static_cast<int8_t>((3 * cr[0] + cr[1] + 2) >> 2);
                }
                scalar::ycbcr_to_packed_row(y, cb2, cr2, dst, 2, Fmt);
                c_x = 1u;
            }
            const unsigned max_simd_end = (c_end < cw) ? c_end : (cw - 1u);
            auto vsum8 = [&](const int8_t* p, const int8_t* adj, unsigned pos) noexcept {
                const __m128i c = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + pos)));
                if constexpr (Mode == Sampling::FancyHV) {
                    const __m128i n = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(adj + pos)));
                    return _mm_add_epi16(_mm_add_epi16(c, _mm_slli_epi16(c, 1)), n);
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
            const __m128i c8 = _mm_set1_epi16(Mode == Sampling::FancyHV ? 8 : 1);
            const __m128i c7 = _mm_set1_epi16(Mode == Sampling::FancyHV ? 7 : 2);
            if (c_x + 8u <= max_simd_end && (c_x * 2u + 16u) <= limit) {
                __m128i s_prev_u = _mm_set1_epi16(edge_val(cb, cb_adj, c_x - 1u));
                __m128i s_prev_v = _mm_set1_epi16(edge_val(cr, cr_adj, c_x - 1u));
                __m128i s_cur_u  = vsum8(cb, cb_adj, c_x);
                __m128i s_cur_v  = vsum8(cr, cr_adj, c_x);
                for (; c_x + 8u <= max_simd_end && (c_x * 2u + 16u) <= limit; c_x += 8u) {
                    const bool has_next = (c_x + 16u <= max_simd_end && (c_x * 2u + 32u) <= limit);
                    const __m128i s_next_u = has_next ? vsum8(cb, cb_adj, c_x + 8u) : _mm_set1_epi16(edge_val(cb, cb_adj, c_x + 8u));
                    const __m128i s_next_v = has_next ? vsum8(cr, cr_adj, c_x + 8u) : _mm_set1_epi16(edge_val(cr, cr_adj, c_x + 8u));

                    const __m128i sm1_u = _mm_alignr_epi8(s_cur_u, s_prev_u, 14);
                    const __m128i sp1_u = _mm_alignr_epi8(s_next_u, s_cur_u, 2);
                    const __m128i s3_u  = _mm_add_epi16(s_cur_u, _mm_slli_epi16(s_cur_u, 1));
                    const __m128i eu    = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(s3_u, sm1_u), c8), shift);
                    const __m128i ou    = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(s3_u, sp1_u), c7), shift);
                    const __m128i u0    = _mm_unpacklo_epi16(eu, ou);
                    const __m128i u1    = _mm_unpackhi_epi16(eu, ou);

                    const __m128i sm1_v = _mm_alignr_epi8(s_cur_v, s_prev_v, 14);
                    const __m128i sp1_v = _mm_alignr_epi8(s_next_v, s_cur_v, 2);
                    const __m128i s3_v  = _mm_add_epi16(s_cur_v, _mm_slli_epi16(s_cur_v, 1));
                    const __m128i ev    = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(s3_v, sm1_v), c8), shift);
                    const __m128i ov    = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(s3_v, sp1_v), c7), shift);
                    const __m128i v0    = _mm_unpacklo_epi16(ev, ov);
                    const __m128i v1    = _mm_unpackhi_epi16(ev, ov);

                    const unsigned ox = c_x * 2u;
                    const __m128i yv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + ox));
                    __m128i r0, g0, b0, r1, g1, b1;
                    common::ycbcr8_i16_to_rgb8_i16_sse41(_mm_unpacklo_epi8(yv, z), u0, v0, r0, g0, b0);
                    common::ycbcr8_i16_to_rgb8_i16_sse41(_mm_unpackhi_epi8(yv, z), u1, v1, r1, g1, b1);
                    common::store_16px_rgb_bytes_sse41(_mm_packus_epi16(r0, r1), _mm_packus_epi16(g0, g1),
                                                       _mm_packus_epi16(b0, b1), dst + static_cast<size_t>(ox) * bpp, Fmt);
                    s_prev_u = s_cur_u; s_cur_u = s_next_u;
                    s_prev_v = s_cur_v; s_cur_v = s_next_v;
                }
            }
            if (end >= cw && c_x < max_simd_end && cw >= 10u && begin <= cw - 9u && max_simd_end * 2u <= limit) {
                const unsigned sx = cw - 9u;
                __m128i u0, u1, v0, v1;
                h_fancy_8_shift_sse41<Mode>(vsum8(cb, cb_adj, sx), edge_val(cb, cb_adj, sx - 1u), edge_val(cb, cb_adj, sx + 8u), u0, u1);
                h_fancy_8_shift_sse41<Mode>(vsum8(cr, cr_adj, sx), edge_val(cr, cr_adj, sx - 1u), edge_val(cr, cr_adj, sx + 8u), v0, v1);
                const unsigned ox = sx * 2u;
                const __m128i yv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + ox));
                __m128i r0, g0, b0, r1, g1, b1;
                common::ycbcr8_i16_to_rgb8_i16_sse41(_mm_unpacklo_epi8(yv, z), u0, v0, r0, g0, b0);
                common::ycbcr8_i16_to_rgb8_i16_sse41(_mm_unpackhi_epi8(yv, z), u1, v1, r1, g1, b1);
                common::store_16px_rgb_bytes_sse41(_mm_packus_epi16(r0, r1), _mm_packus_epi16(g0, g1),
                                                   _mm_packus_epi16(b0, b1), dst + static_cast<size_t>(ox) * bpp, Fmt);
                c_x = max_simd_end;
            }
        }
        x = c_x * 2u;
    }
    packed_tail4_sse41<Mode, Fmt>(y, cb, cb_adj, cr, cr_adj, dst, cw, x, limit);
}

template <Sampling Mode>
void packed_range(const uint8_t* y, const int8_t* cb, const int8_t* cb_adj, const int8_t* cr, const int8_t* cr_adj,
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
        case PixelFormat::RGB24:  packed_range_sse41_fmt<Mode, PixelFormat::RGB24>(y, cb, cb_adj, cr, cr_adj, dst, cw, width, begin, end);  return;
        case PixelFormat::BGR24:  packed_range_sse41_fmt<Mode, PixelFormat::BGR24>(y, cb, cb_adj, cr, cr_adj, dst, cw, width, begin, end);  return;
        case PixelFormat::RGBA32: packed_range_sse41_fmt<Mode, PixelFormat::RGBA32>(y, cb, cb_adj, cr, cr_adj, dst, cw, width, begin, end); return;
        case PixelFormat::BGRA32: packed_range_sse41_fmt<Mode, PixelFormat::BGRA32>(y, cb, cb_adj, cr, cr_adj, dst, cw, width, begin, end); return;
        case PixelFormat::Gray8:
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
        case PixelFormat::NV21: case PixelFormat::CMYK32:
        case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <PixelFormat Fmt>
LJ_NOINLINE void packed_h2v2_fancy_pair_sse41_fmt(const uint8_t* LJ_RESTRICT y0, const uint8_t* LJ_RESTRICT y1,
                                                  const int8_t* LJ_RESTRICT cu, const int8_t* LJ_RESTRICT cb, const int8_t* LJ_RESTRICT cd,
                                                  const int8_t* LJ_RESTRICT ru, const int8_t* LJ_RESTRICT cr, const int8_t* LJ_RESTRICT rd,
                                                  uint8_t* LJ_RESTRICT d0, uint8_t* LJ_RESTRICT d1,
                                                  unsigned cw, unsigned width, unsigned begin, unsigned end) noexcept {
    constexpr unsigned bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    const unsigned limit = std::min(width, 2u * end);
    const unsigned c_end = std::min(end, cw);
    unsigned c_x = begin;
    if (c_x * 2u >= limit) return;

    const __m128i z = _mm_setzero_si128();
    if (c_x < c_end && cw >= 2u && limit >= 2u) {
        if (c_x == 0u) {
            auto emit_left = [&](const int8_t* cb_adj, const int8_t* cr_adj, const uint8_t* yrow, uint8_t* dstrow) noexcept {
                const int32_t s_cb0 = 3 * cb[0] + cb_adj[0];
                const int32_t s_cb1 = 3 * cb[1] + cb_adj[1];
                const int32_t s_cr0 = 3 * cr[0] + cr_adj[0];
                const int32_t s_cr1 = 3 * cr[1] + cr_adj[1];
                int8_t cb2[2]{ static_cast<int8_t>((4 * s_cb0 + 8) >> 4), static_cast<int8_t>((3 * s_cb0 + s_cb1 + 7) >> 4) };
                int8_t cr2[2]{ static_cast<int8_t>((4 * s_cr0 + 8) >> 4), static_cast<int8_t>((3 * s_cr0 + s_cr1 + 7) >> 4) };
                scalar::ycbcr_to_packed_row(yrow, cb2, cr2, dstrow, 2, Fmt);
            };
            emit_left(cu, ru, y0, d0);
            emit_left(cd, rd, y1, d1);
            c_x = 1u;
        }

        const unsigned max_simd_end = (c_end < cw) ? c_end : (cw - 1u);
        const __m128i bias_e = _mm_set1_epi16(8);
        const __m128i bias_o = _mm_set1_epi16(7);
        auto vsum_pair = [&](const int8_t* up, const int8_t* cur_p, const int8_t* dn,
                             unsigned pos, __m128i& s_up, __m128i& s_dn) noexcept {
            const __m128i c  = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cur_p + pos)));
            const __m128i c3 = _mm_add_epi16(c, _mm_slli_epi16(c, 1));
            s_up = _mm_add_epi16(c3, _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(up + pos))));
            s_dn = _mm_add_epi16(c3, _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(dn + pos))));
        };
        auto shift_pair = [&](__m128i s_prev, __m128i s_cur, __m128i s_next,
                              __m128i& out_lo, __m128i& out_hi) noexcept {
            const __m128i sm1 = _mm_alignr_epi8(s_cur, s_prev, 14);
            const __m128i sp1 = _mm_alignr_epi8(s_next, s_cur, 2);
            const __m128i s3  = _mm_add_epi16(s_cur, _mm_slli_epi16(s_cur, 1));
            const __m128i ev  = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(s3, sm1), bias_e), 4);
            const __m128i od  = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(s3, sp1), bias_o), 4);
            out_lo = _mm_unpacklo_epi16(ev, od);
            out_hi = _mm_unpackhi_epi16(ev, od);
        };
        auto emit_px16 = [&](unsigned ox, __m128i u0, __m128i u1, __m128i v0, __m128i v1,
                             const uint8_t* yrow, uint8_t* dstrow) noexcept {
            const __m128i yv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(yrow + ox));
            __m128i r0, g0, b0, r1, g1, b1;
            common::ycbcr8_i16_to_rgb8_i16_sse41(_mm_unpacklo_epi8(yv, z), u0, v0, r0, g0, b0);
            common::ycbcr8_i16_to_rgb8_i16_sse41(_mm_unpackhi_epi8(yv, z), u1, v1, r1, g1, b1);
            common::store_16px_rgb_bytes_sse41(_mm_packus_epi16(r0, r1), _mm_packus_epi16(g0, g1),
                                               _mm_packus_epi16(b0, b1), dstrow + static_cast<size_t>(ox) * bpp, Fmt);
        };

        if (c_x + 8u <= max_simd_end && (c_x * 2u + 16u) <= limit) {
            const int32_t ucL3 = 3 * cb[c_x - 1u];
            const int32_t vcL3 = 3 * cr[c_x - 1u];
            __m128i pu_u = _mm_set1_epi16(static_cast<int16_t>(ucL3 + cu[c_x - 1u]));
            __m128i pu_d = _mm_set1_epi16(static_cast<int16_t>(ucL3 + cd[c_x - 1u]));
            __m128i pv_u = _mm_set1_epi16(static_cast<int16_t>(vcL3 + ru[c_x - 1u]));
            __m128i pv_d = _mm_set1_epi16(static_cast<int16_t>(vcL3 + rd[c_x - 1u]));
            __m128i cu_u, cu_d, cv_u, cv_d;
            vsum_pair(cu, cb, cd, c_x, cu_u, cu_d);
            vsum_pair(ru, cr, rd, c_x, cv_u, cv_d);

            for (; c_x + 8u <= max_simd_end && (c_x * 2u + 16u) <= limit; c_x += 8u) {
                __m128i nu_u, nu_d, nv_u, nv_d;
                if (c_x + 16u <= max_simd_end && (c_x * 2u + 32u) <= limit) {
                    vsum_pair(cu, cb, cd, c_x + 8u, nu_u, nu_d);
                    vsum_pair(ru, cr, rd, c_x + 8u, nv_u, nv_d);
                } else {
                    const int32_t ucR3 = 3 * cb[c_x + 8u];
                    const int32_t vcR3 = 3 * cr[c_x + 8u];
                    nu_u = _mm_set1_epi16(static_cast<int16_t>(ucR3 + cu[c_x + 8u]));
                    nu_d = _mm_set1_epi16(static_cast<int16_t>(ucR3 + cd[c_x + 8u]));
                    nv_u = _mm_set1_epi16(static_cast<int16_t>(vcR3 + ru[c_x + 8u]));
                    nv_d = _mm_set1_epi16(static_cast<int16_t>(vcR3 + rd[c_x + 8u]));
                }
                __m128i u0a, u0b, u1a, u1b, v0a, v0b, v1a, v1b;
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
            __m128i cu_u, cu_d, cv_u, cv_d;
            vsum_pair(cu, cb, cd, sx, cu_u, cu_d);
            vsum_pair(ru, cr, rd, sx, cv_u, cv_d);
            const int32_t ucL3 = 3 * cb[sx - 1u], ucR3 = 3 * cb[sx + 8u];
            const int32_t vcL3 = 3 * cr[sx - 1u], vcR3 = 3 * cr[sx + 8u];
            __m128i u0a, u0b, u1a, u1b, v0a, v0b, v1a, v1b;
            shift_pair(_mm_set1_epi16(static_cast<int16_t>(ucL3 + cu[sx - 1u])), cu_u,
                       _mm_set1_epi16(static_cast<int16_t>(ucR3 + cu[sx + 8u])), u0a, u0b);
            shift_pair(_mm_set1_epi16(static_cast<int16_t>(ucL3 + cd[sx - 1u])), cu_d,
                       _mm_set1_epi16(static_cast<int16_t>(ucR3 + cd[sx + 8u])), u1a, u1b);
            shift_pair(_mm_set1_epi16(static_cast<int16_t>(vcL3 + ru[sx - 1u])), cv_u,
                       _mm_set1_epi16(static_cast<int16_t>(vcR3 + ru[sx + 8u])), v0a, v0b);
            shift_pair(_mm_set1_epi16(static_cast<int16_t>(vcL3 + rd[sx - 1u])), cv_d,
                       _mm_set1_epi16(static_cast<int16_t>(vcR3 + rd[sx + 8u])), v1a, v1b);
            const unsigned ox = sx * 2u;
            emit_px16(ox, u0a, u0b, v0a, v0b, y0, d0);
            emit_px16(ox, u1a, u1b, v1a, v1b, y1, d1);
            c_x = max_simd_end;
        }
    }
    const unsigned x = c_x * 2u;
    packed_tail4_sse41<Sampling::FancyHV, Fmt>(y0, cb, cu, cr, ru, d0, cw, x, limit);
    packed_tail4_sse41<Sampling::FancyHV, Fmt>(y1, cb, cd, cr, rd, d1, cw, x, limit);
}

void packed_h2v2_fancy_pair_sse41(const uint8_t* y0, const uint8_t* y1, const int8_t* cu,
                                  const int8_t* cb, const int8_t* cd, const int8_t* ru, const int8_t* cr,
                                  const int8_t* rd, uint8_t* d0, uint8_t* d1, unsigned cw, unsigned width,
                                  PixelFormat fmt, unsigned begin, unsigned end) noexcept {
    const unsigned x = 2u * begin;
    const unsigned limit = std::min(width, 2u * end);
    if (x >= limit) return;
    if (fmt == PixelFormat::Gray8) {
        std::memcpy(d0 + x, y0 + x, limit - x);
        std::memcpy(d1 + x, y1 + x, limit - x);
        return;
    }
    switch (fmt) {
        case PixelFormat::RGB24:  packed_h2v2_fancy_pair_sse41_fmt<PixelFormat::RGB24> (y0, y1, cu, cb, cd, ru, cr, rd, d0, d1, cw, width, begin, end); return;
        case PixelFormat::BGR24:  packed_h2v2_fancy_pair_sse41_fmt<PixelFormat::BGR24> (y0, y1, cu, cb, cd, ru, cr, rd, d0, d1, cw, width, begin, end); return;
        case PixelFormat::RGBA32: packed_h2v2_fancy_pair_sse41_fmt<PixelFormat::RGBA32>(y0, y1, cu, cb, cd, ru, cr, rd, d0, d1, cw, width, begin, end); return;
        case PixelFormat::BGRA32: packed_h2v2_fancy_pair_sse41_fmt<PixelFormat::BGRA32>(y0, y1, cu, cb, cd, ru, cr, rd, d0, d1, cw, width, begin, end); return;
        case PixelFormat::Gray8:
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
        case PixelFormat::NV21: case PixelFormat::CMYK32:
        case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <PixelFormat Fmt>
LJ_NOINLINE void packed_h2v2_box_pair_sse41_fmt(const uint8_t* LJ_RESTRICT y0, const uint8_t* LJ_RESTRICT y1,
                                                const int8_t* LJ_RESTRICT cb, const int8_t* LJ_RESTRICT cr,
                                                uint8_t* LJ_RESTRICT d0, uint8_t* LJ_RESTRICT d1,
                                                unsigned cw, unsigned width, unsigned begin, unsigned end) noexcept {
    constexpr unsigned bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    unsigned x = 2u * begin;
    const unsigned limit = std::min(width, 2u * end);
    if (x >= limit) return;

    const __m128i z = _mm_setzero_si128();
    for (; x + 16u <= limit && (x / 2u) + 8u <= cw; x += 16u) {
        const unsigned a = x / 2u;
        const __m128i u8 = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cb + a)));
        const __m128i v8 = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cr + a)));
        __m128i dr, dg, db;
        common::ycbcr8_chroma_deltas_sse41(u8, v8, dr, dg, db);
        const __m128i dr0 = _mm_unpacklo_epi16(dr, dr), dr1 = _mm_unpackhi_epi16(dr, dr);
        const __m128i dg0 = _mm_unpacklo_epi16(dg, dg), dg1 = _mm_unpackhi_epi16(dg, dg);
        const __m128i db0 = _mm_unpacklo_epi16(db, db), db1 = _mm_unpackhi_epi16(db, db);
        auto emit_box_row = [&](const uint8_t* yrow, uint8_t* dstrow) noexcept {
            const __m128i yv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(yrow + x));
            const __m128i yl = _mm_unpacklo_epi8(yv, z);
            const __m128i yh = _mm_unpackhi_epi8(yv, z);
            common::store_16px_rgb_bytes_sse41(
                _mm_packus_epi16(_mm_add_epi16(yl, dr0), _mm_add_epi16(yh, dr1)),
                _mm_packus_epi16(_mm_add_epi16(yl, dg0), _mm_add_epi16(yh, dg1)),
                _mm_packus_epi16(_mm_add_epi16(yl, db0), _mm_add_epi16(yh, db1)),
                dstrow + static_cast<size_t>(x) * bpp, Fmt);
        };
        emit_box_row(y0, d0);
        emit_box_row(y1, d1);
    }
    packed_tail4_sse41<Sampling::Box, Fmt>(y0, cb, nullptr, cr, nullptr, d0, cw, x, limit);
    packed_tail4_sse41<Sampling::Box, Fmt>(y1, cb, nullptr, cr, nullptr, d1, cw, x, limit);
}

void packed_h2v2_box_pair_sse41(const uint8_t* y0, const uint8_t* y1, const int8_t* cb, const int8_t* cr,
                                uint8_t* d0, uint8_t* d1, unsigned cw, unsigned width,
                                PixelFormat fmt, unsigned begin, unsigned end) noexcept {
    const unsigned x = 2u * begin;
    const unsigned limit = std::min(width, 2u * end);
    if (x >= limit) return;
    if (fmt == PixelFormat::Gray8) {
        std::memcpy(d0 + x, y0 + x, limit - x);
        std::memcpy(d1 + x, y1 + x, limit - x);
        return;
    }
    switch (fmt) {
        case PixelFormat::RGB24:  packed_h2v2_box_pair_sse41_fmt<PixelFormat::RGB24> (y0, y1, cb, cr, d0, d1, cw, width, begin, end); return;
        case PixelFormat::BGR24:  packed_h2v2_box_pair_sse41_fmt<PixelFormat::BGR24> (y0, y1, cb, cr, d0, d1, cw, width, begin, end); return;
        case PixelFormat::RGBA32: packed_h2v2_box_pair_sse41_fmt<PixelFormat::RGBA32>(y0, y1, cb, cr, d0, d1, cw, width, begin, end); return;
        case PixelFormat::BGRA32: packed_h2v2_box_pair_sse41_fmt<PixelFormat::BGRA32>(y0, y1, cb, cr, d0, d1, cw, width, begin, end); return;
        case PixelFormat::Gray8:
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
        case PixelFormat::NV21: case PixelFormat::CMYK32:
        case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

struct Sse41Traits : common::four_lane::DcRows, common::SimdRowOps, common::IfastFourLaneOps {
    static constexpr auto kBackendId = BackendId::Sse41;
    static constexpr bool kSupportsDirect444 = true;
    static constexpr bool kHasReduced2Blocks = true;
    static constexpr auto unstuff = unstuff_chunk_sse41;
    static constexpr auto zero_block64 = zero_block64_sse41;
    static constexpr auto init_block64_dc = init_block64_dc_sse41;
    static void nt_fence() noexcept { _mm_sfence(); }
    static void planar_fence() noexcept { _mm_sfence(); }
    static void cpu_relax() noexcept { _mm_pause(); }
    static constexpr bool supports_direct_packed_fmt(PixelFormat fmt) noexcept {
        return fmt == PixelFormat::RGB24 || fmt == PixelFormat::BGR24 ||
               fmt == PixelFormat::RGBA32 || fmt == PixelFormat::BGRA32;
    }
    static void idct_444_direct_packed(const int16_t* LJ_RESTRICT blocks,
                                       const BlockSparsity* LJ_RESTRICT sparsities,
                                       const QuantTableData& qy,
                                       const QuantTableData& qcb,
                                       const QuantTableData& qcr,
                                       uint8_t* LJ_RESTRICT dst,
                                       size_t dst_stride,
                                       PixelFormat fmt, bool = false) noexcept {
        switch (fmt) {
            case PixelFormat::RGB24:  idct_444_direct_packed_sse41_fmt<PixelFormat::RGB24> (blocks, sparsities, qy, qcb, qcr, dst, dst_stride); return;
            case PixelFormat::BGR24:  idct_444_direct_packed_sse41_fmt<PixelFormat::BGR24> (blocks, sparsities, qy, qcb, qcr, dst, dst_stride); return;
            case PixelFormat::RGBA32: idct_444_direct_packed_sse41_fmt<PixelFormat::RGBA32>(blocks, sparsities, qy, qcb, qcr, dst, dst_stride); return;
            case PixelFormat::BGRA32: idct_444_direct_packed_sse41_fmt<PixelFormat::BGRA32>(blocks, sparsities, qy, qcb, qcr, dst, dst_stride); return;
            case PixelFormat::Gray8:
            case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32:
            case PixelFormat::RGB48: case PixelFormat::Gray16: return;
        }
    }
    static void planar_y_row(const uint8_t* src, uint8_t* dst, uint32_t n, bool use_nt) noexcept {
        uint32_t x = 0u;
        if (use_nt && n >= 16u) {
            const uint32_t mis = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst) & 15u);
            const uint32_t pre = (16u - mis) & 15u;
            if (pre) std::memcpy(dst, src, pre);
            x = pre;
            for (; n - x >= 16u; x += 16u) {
                _mm_stream_si128(reinterpret_cast<__m128i*>(dst + x),
                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + x)));
            }
        }
        std::memcpy(dst + x, src + x, n - x);
    }
    static void planar_c_row(const int8_t* src, uint8_t* dst, uint32_t n, bool use_nt) noexcept {
        uint32_t x = 0u;
        const __m128i sign = _mm_set1_epi8(-128);
        if (use_nt && n >= 16u) {
            const uint32_t mis = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst) & 15u);
            const uint32_t pre = (16u - mis) & 15u;
            for (; x < pre; ++x) dst[x] = static_cast<uint8_t>(src[x] ^ 0x80);
            for (; n - x >= 16u; x += 16u) {
                const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + x));
                _mm_stream_si128(reinterpret_cast<__m128i*>(dst + x), _mm_xor_si128(v, sign));
            }
        } else {
            for (; n - x >= 16u; x += 16u) {
                const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + x));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x), _mm_xor_si128(v, sign));
            }
        }
        for (; x < n; ++x) dst[x] = static_cast<uint8_t>(src[x] + 128);
    }
    template <unsigned Size, typename T>
    static void reduced(const int16_t* c, const QuantTableData& q, T* out, size_t stride, BlockSparsity sp) noexcept {
        if constexpr (Size == 8) idct_1block_sse41<T>(c, q, out, stride, sp);
        else if constexpr (Size == 4) idct_4x4_1block_sse41<T>(c, q, out, stride, sp);
        else if constexpr (Size == 2) idct_2x2_1block_sse41<T>(c, q, out, stride, sp);
        else common::four_lane::transform<Size>(c, q, out, stride, sp);
    }
    template <unsigned Size, typename T>
    static void reduced_2blocks(const int16_t* c0, const int16_t* c1, const QuantTableData& q,
                                T* out, size_t stride, BlockSparsity sp0, BlockSparsity sp1) noexcept {
        if constexpr (Size == 8) pair<T>(c0, c1, q, q, out, out + 8, stride, sp0, sp1);
        else if constexpr (Size == 4) idct_4x4_2blocks_sse41<T>(c0, c1, q, out, stride, sp0, sp1);
        else if constexpr (Size == 2) idct_2x2_2blocks_sse41<T>(c0, c1, q, out, stride, sp0, sp1);
    }
    static constexpr auto idct_1block_u8 = idct_1block_sse41<uint8_t>;
    static constexpr auto idct_1block_i8 = idct_1block_sse41<int8_t>;

    template <typename T>
    static void pair(const int16_t* a, const int16_t* b, const QuantTableData& qa, const QuantTableData& qb,
                     T* pa, T* pb, size_t stride, BlockSparsity sa, BlockSparsity sb) noexcept {
        if (sa == BlockSparsity::DcOnly && sb == BlockSparsity::DcOnly && pb == pa + 8) {
            const uint64_t fA = dc_only_fill_u64<T>(a[0], qa.values[0]);
            const uint64_t fB = dc_only_fill_u64<T>(b[0], qb.values[0]);
            const __m128i row = _mm_set_epi64x(static_cast<int64_t>(fB), static_cast<int64_t>(fA));
            for (size_t r = 0; r < 8u; ++r) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(pa + r * stride), row);
            }
            return;
        }
        idct_1block_sse41<T>(a, qa, pa, stride, sa);
        idct_1block_sse41<T>(b, qb, pb, stride, sb);
    }
    static constexpr auto idct_2blocks_u8 = &pair<uint8_t>;
    static constexpr auto idct_2blocks_i8 = &pair<int8_t>;

    template <typename T>
    static void buffered_idct_row(const int16_t* block, uint32_t count, const QuantTableData& quant,
                                  T* out, size_t stride) noexcept {
        while (count >= 2u) {
            const BlockSparsity s0 = classify_block_sse41(block);
            const BlockSparsity s1 = classify_block_sse41(block + 64);
            pair<T>(block, block + 64, quant, quant, out, out + 8, stride, s0, s1);
            count -= 2u;
            block += 128;
            out += 16;
        }
        if (count) {
            idct_1block_sse41<T>(block, quant, out, stride, classify_block_sse41(block));
        }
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
        packed_range<Sampling::FancyHV>(y, cb, cb_adj, cr, cr_adj, dst, cw, width, fmt, first, end);
    }
    static void fused_h2v2_fancy_to_packed(const uint8_t* y, const int8_t* cb, const int8_t* cb_adj,
                                           const int8_t* cr, const int8_t* cr_adj, uint8_t* dst,
                                           unsigned cw, unsigned width, PixelFormat fmt, bool = false) noexcept {
        fused_h2v2_fancy_range(y, cb, cb_adj, cr, cr_adj, dst, cw, width, fmt, 0, cw);
    }
    static void fused_h2v2_fancy_pair_range(const uint8_t* y0, const uint8_t* y1, const int8_t* cu,
                                            const int8_t* cb, const int8_t* cd, const int8_t* ru, const int8_t* cr,
                                            const int8_t* rd, uint8_t* d0, uint8_t* d1, unsigned cw, unsigned width,
                                            PixelFormat fmt, unsigned first, unsigned end, bool = false) noexcept {
        packed_h2v2_fancy_pair_sse41(y0, y1, cu, cb, cd, ru, cr, rd, d0, d1, cw, width, fmt, first, end);
    }
    static void fused_h2v1_fancy_range(const uint8_t* y, const int8_t* cb, const int8_t* cr, uint8_t* dst,
                                       unsigned cw, unsigned width, PixelFormat fmt, unsigned first, unsigned end, bool = false) noexcept {
        packed_range<Sampling::FancyH>(y, cb, nullptr, cr, nullptr, dst, cw, width, fmt, first, end);
    }
    static void fused_h2_box_range(const uint8_t* y, const int8_t* cb, const int8_t* cr, uint8_t* dst,
                                   unsigned cw, unsigned width, PixelFormat fmt, unsigned first, unsigned end, bool = false) noexcept {
        packed_range<Sampling::Box>(y, cb, nullptr, cr, nullptr, dst, cw, width, fmt, first, end);
    }
    static void fused_h2v2_box_pair_range(const uint8_t* y0, const uint8_t* y1,
                                          const int8_t* cb, const int8_t* cr,
                                          uint8_t* dst0, uint8_t* dst1,
                                          unsigned cw, unsigned width, PixelFormat fmt,
                                          unsigned first, unsigned end, bool = false) noexcept {
        packed_h2v2_box_pair_sse41(y0, y1, cb, cr, dst0, dst1, cw, width, fmt, first, end);
    }
    static void ycbcr_444_range(const uint8_t* y, const int8_t* cb, const int8_t* cr, uint8_t* dst, unsigned width,
                                PixelFormat fmt, unsigned first, unsigned end, bool = false) noexcept {
        packed_range<Sampling::Direct>(y, cb, nullptr, cr, nullptr, dst, width, width, fmt, first, end);
    }
    static void gray_to_packed_range(const uint8_t* y, uint8_t* dst, unsigned width, PixelFormat fmt,
                                     unsigned first, unsigned end, bool = false) noexcept {
        packed_range<Sampling::Gray>(y, nullptr, nullptr, nullptr, nullptr, dst, width, width, fmt, first, end);
    }
    static void gray_to_packed_row(const uint8_t* y, uint8_t* dst, unsigned width, PixelFormat fmt, bool = false) noexcept {
        gray_to_packed_range(y, dst, width, fmt, 0, width);
    }
};
} // namespace

const common::BufferedKernels& buffered_kernels_sse41() noexcept {
    static constexpr auto kernels = common::buffered_kernels<Sse41Traits>(common::detail::emit_scanline_strip<Sse41Traits>);
    return kernels;
}

ErrorCode reconstruct_buffered_sse41(const ParsedFrame& frame,
                               const ComponentCoeffs comp_coeffs[4],
                               const DecodeOptions& opt, LeasedArena& arena,
                               HostSurface& dst, IExecutor* exec) noexcept {
    return common::reconstruct_buffered(buffered_kernels_sse41(), frame, comp_coeffs, opt, arena, dst, exec);
}

DecodeResult decode_single_scan_sse41(std::span<const uint8_t> src,
                                     const ParsedFrame& frame,
                                     size_t entropy_start,
                                     const DecodeOptions& opt,
                                     LeasedArena& arena,
                                     HostSurface& dst,
                                     EntropyStats* stats,
                                     IExecutor* exec,
                                     CustomHuffCache* huff_cache) noexcept {
    return common::decode_single_scan_streaming<Sse41Traits>(
        src, frame, entropy_start, opt, arena, dst, stats, exec, huff_cache);
}

} // namespace litejpeg::kernels::x86
