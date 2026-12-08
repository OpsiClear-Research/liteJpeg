// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "kernels/arm/neon_kernels.hpp"
#include "kernels/x86/avx2_kernels.hpp" // common buffered kernel interface

#if defined(__aarch64__) || defined(_M_ARM64)

#include "kernels/common/streaming_driver.hpp"
#include "kernels/common/idct_four_lane.hpp"
#include "kernels/common/idct_ifast_inl.hpp"
#include "kernels/common/row_ops_inl.hpp"
#include "kernels/scalar/scalar_kernels.hpp"
#include "platform/fast_copy.hpp"

#include <arm_neon.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#include <bit>
#include <cstdint>
#include <cstring>

namespace litejpeg::kernels::arm {

namespace {

// -----------------------------------------------------------------------------
// 1. ARM64 NEON 16-byte Fast Unstuffer
// -----------------------------------------------------------------------------
inline void unstuff_chunk_neon(UnstuffState& st, uint8_t* dst, size_t dst_cap,
                               size_t& out_written) noexcept {
    size_t w = 0;
    const uint8_t* s = st.src_base;

    if (st.prev_was_ff && st.src_pos < st.src_end && w < dst_cap) {
        unstuff_chunk_scalar(st, dst, dst_cap, out_written);
        return;
    }

    size_t p = st.src_pos;
    const size_t n = st.src_end;
    const uint8x16_t v_ff = vdupq_n_u8(0xFFu);

    while (p < n && w < dst_cap) {
        while (p + 32u <= n && w + 32u <= dst_cap) {
            const uint8x16_t v0 = vld1q_u8(s + p);
            const uint8x16_t v1 = vld1q_u8(s + p + 16u);
            const uint8x16_t eq = vorrq_u8(vceqq_u8(v0, v_ff), vceqq_u8(v1, v_ff));
            if (vmaxvq_u8(eq) != 0u) break;
            vst1q_u8(dst + w, v0);
            vst1q_u8(dst + w + 16u, v1);
            w += 32u;
            p += 32u;
        }
        if (p + 16u > n || w + 16u > dst_cap) break;
        const uint8x16_t v = vld1q_u8(s + p);
        const uint8x16_t eq = vceqq_u8(v, v_ff);
        vst1q_u8(dst + w, v);
        if (vmaxvq_u8(eq) == 0u) {
            w += 16u;
            p += 16u;
            continue;
        }
        const uint64_t bits = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq), 4)), 0);
        const uint32_t adv = static_cast<uint32_t>(std::countr_zero(bits)) >> 2;
        w += adv;
        p += adv;
        if (p + 1u < n && s[p + 1u] == 0x00u) {
            dst[w++] = 0xFFu;
            p += 2u;
            continue;
        }
        st.src_pos = p;
        size_t tail_written = 0;
        unstuff_chunk_scalar(st, dst + w, dst_cap - w, tail_written);
        out_written = w + tail_written;
        return;
    }

    st.src_pos = p;
    size_t tail_written = 0;
    if (!st.hit_marker && p < n && w < dst_cap) {
        unstuff_chunk_scalar(st, dst + w, dst_cap - w, tail_written);
    }
    out_written = w + tail_written;
}

LJ_FORCE_INLINE void zero_block64_neon(int16_t* p) noexcept {
    const int16x8_t z = vdupq_n_s16(0);
    for (int i = 0; i < 8; ++i) {
        vst1q_s16(p + i * 8, z);
    }
}

LJ_FORCE_INLINE void init_block64_dc_neon(int16_t* p, int16_t dc) noexcept {
    const int16x8_t z = vdupq_n_s16(0);
    vst1q_s16(p, vsetq_lane_s16(dc, z, 0));
    for (int i = 1; i < 8; ++i) {
        vst1q_s16(p + i * 8, z);
    }
}

// -----------------------------------------------------------------------------
// 2. Exact 0-LSB 1-Block ARM64 NEON ISLOW 8x8 IDCT
// -----------------------------------------------------------------------------
LJ_FORCE_INLINE void transpose_8x8_s16(int16x8_t& r0, int16x8_t& r1, int16x8_t& r2, int16x8_t& r3,
                                       int16x8_t& r4, int16x8_t& r5, int16x8_t& r6, int16x8_t& r7) noexcept {
    const int16x8_t a0 = vtrn1q_s16(r0, r1);
    const int16x8_t a1 = vtrn2q_s16(r0, r1);
    const int16x8_t a2 = vtrn1q_s16(r2, r3);
    const int16x8_t a3 = vtrn2q_s16(r2, r3);
    const int16x8_t a4 = vtrn1q_s16(r4, r5);
    const int16x8_t a5 = vtrn2q_s16(r4, r5);
    const int16x8_t a6 = vtrn1q_s16(r6, r7);
    const int16x8_t a7 = vtrn2q_s16(r6, r7);

    const int32x4_t b0 = vtrn1q_s32(vreinterpretq_s32_s16(a0), vreinterpretq_s32_s16(a2));
    const int32x4_t b1 = vtrn2q_s32(vreinterpretq_s32_s16(a0), vreinterpretq_s32_s16(a2));
    const int32x4_t b2 = vtrn1q_s32(vreinterpretq_s32_s16(a1), vreinterpretq_s32_s16(a3));
    const int32x4_t b3 = vtrn2q_s32(vreinterpretq_s32_s16(a1), vreinterpretq_s32_s16(a3));
    const int32x4_t b4 = vtrn1q_s32(vreinterpretq_s32_s16(a4), vreinterpretq_s32_s16(a6));
    const int32x4_t b5 = vtrn2q_s32(vreinterpretq_s32_s16(a4), vreinterpretq_s32_s16(a6));
    const int32x4_t b6 = vtrn1q_s32(vreinterpretq_s32_s16(a5), vreinterpretq_s32_s16(a7));
    const int32x4_t b7 = vtrn2q_s32(vreinterpretq_s32_s16(a5), vreinterpretq_s32_s16(a7));

    r0 = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(b0), vreinterpretq_s64_s32(b4)));
    r4 = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(b0), vreinterpretq_s64_s32(b4)));
    r1 = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(b2), vreinterpretq_s64_s32(b6)));
    r5 = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(b2), vreinterpretq_s64_s32(b6)));
    r2 = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(b1), vreinterpretq_s64_s32(b5)));
    r6 = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(b1), vreinterpretq_s64_s32(b5)));
    r3 = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(b3), vreinterpretq_s64_s32(b7)));
    r7 = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(b3), vreinterpretq_s64_s32(b7)));
}

// A saturated first-pass result is already outside the allowed +/-16383.
// Rounding shifts implement (x + 2^(Shift-1)) >> Shift, including negative ties.
template <int Shift>
LJ_FORCE_INLINE int16x4_t idct_descale(int32x4_t x) noexcept {
    if constexpr (Shift <= 16) {
        return vqrshrn_n_s32(x, Shift);
    } else {
        return vmovn_s32(vrshrq_n_s32(x, Shift));
    }
}

template <int Shift>
LJ_FORCE_INLINE int16x8_t idct_descale_pair(int32x4_t lo, int32x4_t hi) noexcept {
    if constexpr (Shift <= 16) {
        return vqrshrn_high_n_s32(vqrshrn_n_s32(lo, Shift), hi, Shift);
    } else {
        return vmovn_high_s32(vmovn_s32(vrshrq_n_s32(lo, Shift)), vrshrq_n_s32(hi, Shift));
    }
}

LJ_FORCE_INLINE uint16x8_t magnitude_bits(int16x8_t v) noexcept {
    // Unsigned interpretation also represents abs(INT16_MIN) exactly.
    return vreinterpretq_u16_s16(vabsq_s16(v));
}

LJ_FORCE_INLINE int16x4_t dequantize4(int16x4_t c, uint16x4_t q) noexcept {
    return vqmovn_s32(vmull_s16(c, vreinterpret_s16_u16(q)));
}

LJ_FORCE_INLINE bool is_neon_16k_fast_dequant(int16_t dc, const QuantTableData& q, BlockSparsity sp) noexcept {
    return q.ac_i8_safe && is_ac_i8_bounded(sp) &&
           static_cast<uint32_t>(static_cast<int32_t>(dc) + q.dc_safe_limit) <=
           static_cast<uint32_t>(q.dc_safe_limit) * 2u;
}

LJ_FORCE_INLINE bool dequantize_block(const int16_t* c, const uint16_t* q,
                                      int16x8_t (&rows)[8]) noexcept {
    uint16x8_t bits = vdupq_n_u16(0);
    for (int row = 0; row < 8; ++row) {
        const int16x8_t cr = vld1q_s16(c + row * 8);
        const uint16x8_t qr = vld1q_u16(q + row * 8);
        rows[row] = vcombine_s16(dequantize4(vget_low_s16(cr), vget_low_u16(qr)),
                                 dequantize4(vget_high_s16(cr), vget_high_u16(qr)));
        // Bit 14 flags an unsigned quantizer >= 32768. Bits 14/15 of
        // the magnitude flag every out-of-range product, even after saturation.
        bits = vorrq_u16(bits, vorrq_u16(vshrq_n_u16(qr, 1), magnitude_bits(rows[row])));
    }
    return vmaxvq_u16(bits) <= 16383u;
}

LJ_FORCE_INLINE bool dequantize_block_opt(const int16_t* c, const QuantTableData& q, BlockSparsity sp,
                                          int16x8_t (&rows)[8]) noexcept {
    if (is_neon_16k_fast_dequant(c[0], q, sp)) {
        for (int row = 0; row < 8; ++row) {
            rows[row] = vmulq_s16(vld1q_s16(c + row * 8), vreinterpretq_s16_u16(vld1q_u16(q.values + row * 8)));
        }
        return true;
    }
    return dequantize_block(c, q.values, rows);
}

LJ_FORCE_INLINE void idct_half_neon_s32(int16x4_t i0, int16x4_t i1, int16x4_t i2, int16x4_t i3,
                                        int16x4_t i4, int16x4_t i5, int16x4_t i6, int16x4_t i7,
                                        int32x4_t& o0, int32x4_t& o1, int32x4_t& o2, int32x4_t& o3,
                                        int32x4_t& o4, int32x4_t& o5, int32x4_t& o6, int32x4_t& o7) noexcept {
    const int32x4_t z1   = vmull_n_s16(vadd_s16(i2, i6), 4433);
    const int32x4_t tmp2 = vmlal_n_s16(z1, i6, -15137);
    const int32x4_t tmp3 = vmlal_n_s16(z1, i2, 6270);
    const int32x4_t tmp0 = vshll_n_s16(vadd_s16(i0, i4), 13);
    const int32x4_t tmp1 = vshll_n_s16(vsub_s16(i0, i4), 13);

    const int32x4_t tmp10 = vaddq_s32(tmp0, tmp3);
    const int32x4_t tmp13 = vsubq_s32(tmp0, tmp3);
    const int32x4_t tmp11 = vaddq_s32(tmp1, tmp2);
    const int32x4_t tmp12 = vsubq_s32(tmp1, tmp2);

    const int16x4_t s1 = vadd_s16(i7, i1);
    const int16x4_t s2 = vadd_s16(i5, i3);
    const int16x4_t s3 = vadd_s16(i7, i3);
    const int16x4_t s4 = vadd_s16(i5, i1);
    const int32x4_t z5 = vmulq_n_s32(vaddl_s16(s3, s4), 9633);

    const int32x4_t zz3 = vmlal_n_s16(z5, s3, -16069);
    const int32x4_t zz4 = vmlal_n_s16(z5, s4, -3196);
    const int32x4_t zz1 = vmull_n_s16(s1, -7373);
    const int32x4_t zz2 = vmull_n_s16(s2, -20995);

    const int32x4_t t0 = vaddq_s32(vmlal_n_s16(zz1, i7, 2446), zz3);
    const int32x4_t t1 = vaddq_s32(vmlal_n_s16(zz2, i5, 16819), zz4);
    const int32x4_t t2 = vaddq_s32(vmlal_n_s16(zz2, i3, 25172), zz3);
    const int32x4_t t3 = vaddq_s32(vmlal_n_s16(zz1, i1, 12299), zz4);

    o0 = vaddq_s32(tmp10, t3);
    o7 = vsubq_s32(tmp10, t3);
    o1 = vaddq_s32(tmp11, t2);
    o6 = vsubq_s32(tmp11, t2);
    o2 = vaddq_s32(tmp12, t1);
    o5 = vsubq_s32(tmp12, t1);
    o3 = vaddq_s32(tmp13, t0);
    o4 = vsubq_s32(tmp13, t0);
}

template <int Shift>
LJ_FORCE_INLINE void idct_pass_8pt_neon(int16x8_t& r0, int16x8_t& r1, int16x8_t& r2, int16x8_t& r3,
                                        int16x8_t& r4, int16x8_t& r5, int16x8_t& r6, int16x8_t& r7) noexcept {
    int32x4_t lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7;
    int32x4_t hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7;
    idct_half_neon_s32(
        vget_low_s16(r0), vget_low_s16(r1), vget_low_s16(r2), vget_low_s16(r3),
        vget_low_s16(r4), vget_low_s16(r5), vget_low_s16(r6), vget_low_s16(r7),
        lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7);
    idct_half_neon_s32(
        vget_high_s16(r0), vget_high_s16(r1), vget_high_s16(r2), vget_high_s16(r3),
        vget_high_s16(r4), vget_high_s16(r5), vget_high_s16(r6), vget_high_s16(r7),
        hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7);

    r0 = idct_descale_pair<Shift>(lo0, hi0);
    r1 = idct_descale_pair<Shift>(lo1, hi1);
    r2 = idct_descale_pair<Shift>(lo2, hi2);
    r3 = idct_descale_pair<Shift>(lo3, hi3);
    r4 = idct_descale_pair<Shift>(lo4, hi4);
    r5 = idct_descale_pair<Shift>(lo5, hi5);
    r6 = idct_descale_pair<Shift>(lo6, hi6);
    r7 = idct_descale_pair<Shift>(lo7, hi7);
}

LJ_FORCE_INLINE void transpose_4x4_s16(int16x4_t* rows) noexcept {
    const int16x4_t a = vtrn1_s16(rows[0], rows[1]);
    const int16x4_t b = vtrn2_s16(rows[0], rows[1]);
    const int16x4_t c = vtrn1_s16(rows[2], rows[3]);
    const int16x4_t d = vtrn2_s16(rows[2], rows[3]);
    rows[0] = vreinterpret_s16_s32(vtrn1_s32(vreinterpret_s32_s16(a), vreinterpret_s32_s16(c)));
    rows[1] = vreinterpret_s16_s32(vtrn1_s32(vreinterpret_s32_s16(b), vreinterpret_s32_s16(d)));
    rows[2] = vreinterpret_s16_s32(vtrn2_s32(vreinterpret_s32_s16(a), vreinterpret_s32_s16(c)));
    rows[3] = vreinterpret_s16_s32(vtrn2_s32(vreinterpret_s32_s16(b), vreinterpret_s32_s16(d)));
}

template <size_t N>
LJ_FORCE_INLINE bool pass1_in_range(const int16x4_t (&rows)[N]) noexcept {
    static_assert(N % 2 == 0);
    uint16x8_t bits = vdupq_n_u16(0);
    for (size_t i = 0; i < N; i += 2) {
        bits = vorrq_u16(bits, magnitude_bits(vcombine_s16(rows[i], rows[i + 1])));
    }
    return vmaxvq_u16(bits) <= 16383u;
}

template <bool SignedCentered>
LJ_FORCE_INLINE uint8_t dc_byte(int16_t c, uint16_t q) noexcept {
    const int32_t sample = static_cast<int32_t>((static_cast<int64_t>(c) * q + 4) >> 3);
    if constexpr (SignedCentered) {
        return static_cast<uint8_t>(::litejpeg::detail::clamp_i8(sample));
    } else {
        return ::litejpeg::detail::clamp_u8(sample + 128);
    }
}

template <bool SignedCentered>
LJ_FORCE_INLINE uint8x8_t pack_samples(int16x8_t samples) noexcept {
    if constexpr (SignedCentered) {
        return vreinterpret_u8_s8(vqmovn_s16(samples));
    } else {
        return vqmovun_s16(vaddq_s16(samples, vdupq_n_s16(128)));
    }
}

template <bool SignedCentered>
LJ_FORCE_INLINE void pack_and_transpose_8x8_neon(const int16x8_t (&r)[8], uint8x8_t (&rows_out)[8]) noexcept {
    auto pack_pair = [](int16x8_t lo, int16x8_t hi) noexcept -> uint8x16_t {
        if constexpr (SignedCentered) {
            return vreinterpretq_u8_s8(vqmovn_high_s16(vqmovn_s16(lo), hi));
        } else {
            const int16x8_t c128 = vdupq_n_s16(128);
            const int16x8_t a = vaddq_s16(lo, c128);
            const int16x8_t b = vaddq_s16(hi, c128);
            return vqmovun_high_s16(vqmovun_s16(a), b);
        }
    };
    const uint8x16_t p0 = pack_pair(r[0], r[4]);
    const uint8x16_t p1 = pack_pair(r[1], r[5]);
    const uint8x16_t p2 = pack_pair(r[2], r[6]);
    const uint8x16_t p3 = pack_pair(r[3], r[7]);

    const uint8x16_t t0 = vtrn1q_u8(p0, p1);
    const uint8x16_t t1 = vtrn2q_u8(p0, p1);
    const uint8x16_t t2 = vtrn1q_u8(p2, p3);
    const uint8x16_t t3 = vtrn2q_u8(p2, p3);

    const uint32x4_t u0 = vreinterpretq_u32_u16(vtrn1q_u16(vreinterpretq_u16_u8(t0), vreinterpretq_u16_u8(t2)));
    const uint32x4_t u1 = vreinterpretq_u32_u16(vtrn2q_u16(vreinterpretq_u16_u8(t0), vreinterpretq_u16_u8(t2)));
    const uint32x4_t u2 = vreinterpretq_u32_u16(vtrn1q_u16(vreinterpretq_u16_u8(t1), vreinterpretq_u16_u8(t3)));
    const uint32x4_t u3 = vreinterpretq_u32_u16(vtrn2q_u16(vreinterpretq_u16_u8(t1), vreinterpretq_u16_u8(t3)));

    rows_out[0] = vreinterpret_u8_u32(vtrn1_u32(vget_low_u32(u0), vget_high_u32(u0)));
    rows_out[4] = vreinterpret_u8_u32(vtrn2_u32(vget_low_u32(u0), vget_high_u32(u0)));
    rows_out[1] = vreinterpret_u8_u32(vtrn1_u32(vget_low_u32(u2), vget_high_u32(u2)));
    rows_out[5] = vreinterpret_u8_u32(vtrn2_u32(vget_low_u32(u2), vget_high_u32(u2)));
    rows_out[2] = vreinterpret_u8_u32(vtrn1_u32(vget_low_u32(u1), vget_high_u32(u1)));
    rows_out[6] = vreinterpret_u8_u32(vtrn2_u32(vget_low_u32(u1), vget_high_u32(u1)));
    rows_out[3] = vreinterpret_u8_u32(vtrn1_u32(vget_low_u32(u3), vget_high_u32(u3)));
    rows_out[7] = vreinterpret_u8_u32(vtrn2_u32(vget_low_u32(u3), vget_high_u32(u3)));
}

// Fold the scalar 8-point butterfly with frequencies 4..7 zero. The
// two-frequency specialization also drops every term involving i2 or i3.
template <int Shift, int Frequencies>
LJ_FORCE_INLINE void sparse_pass(const int16x4_t* in, int16x4_t (&rows)[8]) noexcept {
    static_assert(Frequencies == 2 || Frequencies == 4);
    const int32x4_t dc = vshll_n_s16(in[0], 13);
    int32x4_t e0 = dc, e1 = dc, e2 = dc, e3 = dc;
    int32x4_t o0 = vmull_n_s16(in[1], 11363);
    int32x4_t o1 = vmull_n_s16(in[1], 9633);
    int32x4_t o2 = vmull_n_s16(in[1], 6437);
    int32x4_t o3 = vmull_n_s16(in[1], 2260);
    if constexpr (Frequencies == 4) {
        const int32x4_t even0 = vmull_n_s16(in[2], 10703);
        const int32x4_t even1 = vmull_n_s16(in[2], 4433);
        e0 = vaddq_s32(dc, even0);
        e1 = vaddq_s32(dc, even1);
        e2 = vsubq_s32(dc, even1);
        e3 = vsubq_s32(dc, even0);
        o0 = vmlal_n_s16(o0, in[3], 9633);
        o1 = vmlal_n_s16(o1, in[3], -2259);
        o2 = vmlal_n_s16(o2, in[3], -11362);
        o3 = vmlal_n_s16(o3, in[3], -6436);
    }
    rows[0] = idct_descale<Shift>(vaddq_s32(e0, o0));
    rows[7] = idct_descale<Shift>(vsubq_s32(e0, o0));
    rows[1] = idct_descale<Shift>(vaddq_s32(e1, o1));
    rows[6] = idct_descale<Shift>(vsubq_s32(e1, o1));
    rows[2] = idct_descale<Shift>(vaddq_s32(e2, o2));
    rows[5] = idct_descale<Shift>(vsubq_s32(e2, o2));
    rows[3] = idct_descale<Shift>(vaddq_s32(e3, o3));
    rows[4] = idct_descale<Shift>(vsubq_s32(e3, o3));
}

template <int Frequencies>
LJ_FORCE_INLINE void sparse_half_to_i16_neon(const int16x4_t* columns, int16x8_t (&rows_out)[4]) noexcept {
    int16x4_t pixels[8];
    sparse_pass<18, Frequencies>(columns, pixels);
    transpose_4x4_s16(pixels);
    transpose_4x4_s16(pixels + 4);
    for (size_t i = 0; i < 4; ++i) {
        rows_out[i] = vcombine_s16(pixels[i], pixels[i + 4]);
    }
}

template <int Frequencies, bool SignedCentered, typename SampleT>
LJ_FORCE_INLINE void sparse_store_four_rows(const int16x4_t* columns, SampleT* out, size_t stride) noexcept {
    int16x8_t rows[4];
    sparse_half_to_i16_neon<Frequencies>(columns, rows);
    for (size_t i = 0; i < 4; ++i) {
        vst1_u8(reinterpret_cast<uint8_t*>(out + i * stride), pack_samples<SignedCentered>(rows[i]));
    }
}

LJ_FORCE_INLINE bool compute_sparse4x4_rows_neon(const int16_t* c, const QuantTableData& q,
                                                 BlockSparsity sp, int16x4_t (&rows)[8]) noexcept {
    int16x4_t in[4];
    if (is_neon_16k_fast_dequant(c[0], q, sp)) {
        for (int row = 0; row < 4; ++row) {
            in[row] = vmul_s16(vld1_s16(c + row * 8), vreinterpret_s16_u16(vld1_u16(q.values + row * 8)));
        }
    } else {
        uint16x4_t bits = vdup_n_u16(0);
        for (int row = 0; row < 4; ++row) {
            const uint16x4_t qr = vld1_u16(q.values + row * 8);
            in[row] = dequantize4(vld1_s16(c + row * 8), qr);
            bits = vorr_u16(bits, vorr_u16(vshr_n_u16(qr, 1), vreinterpret_u16_s16(vabs_s16(in[row]))));
        }
        if (vmaxv_u16(bits) > 16383u) return false;
    }

    sparse_pass<11, 4>(in, rows);
    if (!pass1_in_range(rows)) return false;
    transpose_4x4_s16(rows);
    transpose_4x4_s16(rows + 4);
    return true;
}

template <bool SignedCentered, typename SampleT>
inline bool idct_8x8_sparse4x4_neon(const int16_t* c, const QuantTableData& q, BlockSparsity sp, SampleT* out, size_t stride) noexcept {
    int16x4_t rows[8];
    if (!compute_sparse4x4_rows_neon(c, q, sp, rows)) return false;
    sparse_store_four_rows<4, SignedCentered>(rows, out, stride);
    sparse_store_four_rows<4, SignedCentered>(rows + 4, out + 4 * stride, stride);
    return true;
}

LJ_FORCE_INLINE bool compute_sparse2x2_cols_neon(const int16_t* c, const QuantTableData& q,
                                                 BlockSparsity sp, int16x4_t (&columns)[4]) noexcept {
    // Load exactly two elements per row, including for an unaligned block.
    int16_t coeffs[4];
    uint16_t quant[4];
    std::memcpy(coeffs, c, 2 * sizeof(*c));
    std::memcpy(coeffs + 2, c + 8, 2 * sizeof(*c));
    std::memcpy(quant, q.values, 2 * sizeof(*q.values));
    std::memcpy(quant + 2, q.values + 8, 2 * sizeof(*q.values));
    int16x4_t dq;
    if (is_neon_16k_fast_dequant(c[0], q, sp)) {
        dq = vmul_s16(vld1_s16(coeffs), vreinterpret_s16_u16(vld1_u16(quant)));
    } else {
        const uint16x4_t qr = vld1_u16(quant);
        dq = dequantize4(vld1_s16(coeffs), qr);
        if (vmaxv_u16(vorr_u16(vshr_n_u16(qr, 1), vreinterpret_u16_s16(vabs_s16(dq)))) > 16383u) return false;
    }

    // Each lane is an output row. The bottom four use the reversed AC weights.
    static constexpr int16_t weights[4]{11363, 9633, 6437, 2260};
    const int16x4_t w = vld1_s16(weights);
    const int32x4_t dc0 = vshll_n_s16(vdup_lane_s16(dq, 0), 13);
    const int32x4_t dc1 = vshll_n_s16(vdup_lane_s16(dq, 1), 13);
    const int32x4_t ac0 = vmull_lane_s16(w, dq, 2);
    const int32x4_t ac1 = vmull_lane_s16(w, dq, 3);
    columns[0] = idct_descale<11>(vaddq_s32(dc0, ac0));
    columns[1] = idct_descale<11>(vaddq_s32(dc1, ac1));
    columns[2] = vrev64_s16(idct_descale<11>(vsubq_s32(dc0, ac0)));
    columns[3] = vrev64_s16(idct_descale<11>(vsubq_s32(dc1, ac1)));
    return pass1_in_range(columns);
}

template <bool SignedCentered, typename SampleT>
inline bool idct_8x8_sparse2x2_neon(const int16_t* c, const QuantTableData& q, BlockSparsity sp, SampleT* out, size_t stride) noexcept {
    int16x4_t columns[4];
    if (!compute_sparse2x2_cols_neon(c, q, sp, columns)) return false;
    sparse_store_four_rows<2, SignedCentered>(columns, out, stride);
    sparse_store_four_rows<2, SignedCentered>(columns + 2, out + 4 * stride, stride);
    return true;
}

LJ_FORCE_INLINE bool compute_full8x8_pass2_neon(const int16_t* c, const QuantTableData& q, BlockSparsity sp,
                                                int16x8_t (&r)[8]) noexcept {
    if (!dequantize_block_opt(c, q, sp, r)) return false;
    idct_pass_8pt_neon<11>(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
    uint16x8_t bits = vdupq_n_u16(0);
    for (const auto& row : r) bits = vorrq_u16(bits, magnitude_bits(row));
    if (vmaxvq_u16(bits) > 16383u) return false;
    transpose_8x8_s16(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
    idct_pass_8pt_neon<18>(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
    return true;
}

template <bool SignedCentered>
LJ_FORCE_INLINE bool compute_full8x8_rows_neon(const int16_t* c, const QuantTableData& q, BlockSparsity sp,
                                               uint8x8_t (&rows_out)[8]) noexcept {
    int16x8_t r[8];
    if (!compute_full8x8_pass2_neon(c, q, sp, r)) return false;
    pack_and_transpose_8x8_neon<SignedCentered>(r, rows_out);
    return true;
}

LJ_FORCE_INLINE bool compute_8x8_to_i16_neon(const int16_t* c, const QuantTableData& q, BlockSparsity sp,
                                             int16x8_t (&rows_out)[8]) noexcept {
    if (sp == BlockSparsity::Sparse2x2) {
        int16x4_t columns[4];
        if (!compute_sparse2x2_cols_neon(c, q, sp, columns)) return false;
        int16x8_t top[4], bot[4];
        sparse_half_to_i16_neon<2>(columns, top);
        sparse_half_to_i16_neon<2>(columns + 2, bot);
        for (size_t i = 0; i < 4; ++i) {
            rows_out[i] = top[i];
            rows_out[4 + i] = bot[i];
        }
        return true;
    }
    if (sp == BlockSparsity::Sparse4x4 || sp == BlockSparsity::Sparse4x4Wide) {
        int16x4_t columns[8];
        if (!compute_sparse4x4_rows_neon(c, q, sp, columns)) return false;
        int16x8_t top[4], bot[4];
        sparse_half_to_i16_neon<4>(columns, top);
        sparse_half_to_i16_neon<4>(columns + 4, bot);
        for (size_t i = 0; i < 4; ++i) {
            rows_out[i] = top[i];
            rows_out[4 + i] = bot[i];
        }
        return true;
    }
    if (!compute_full8x8_pass2_neon(c, q, sp, rows_out)) return false;
    transpose_8x8_s16(rows_out[0], rows_out[1], rows_out[2], rows_out[3],
                      rows_out[4], rows_out[5], rows_out[6], rows_out[7]);
    return true;
}

template <bool SignedCentered>
LJ_NOINLINE void idct_1block_to_i16_neon(const int16_t* c, const QuantTableData& q,
                                         BlockSparsity sp, int16x8_t (&rows)[8]) noexcept {
    auto dc_i16 = [&q](int16_t c0) noexcept -> int16_t {
        const int32_t s = static_cast<int32_t>((static_cast<int64_t>(c0) * q.values[0] + 4) >> 3);
        if constexpr (SignedCentered) {
            return static_cast<int16_t>(::litejpeg::detail::clamp_i8(s));
        } else {
            return static_cast<int16_t>(::litejpeg::detail::clamp_u8(s + 128));
        }
    };
    if (sp == BlockSparsity::DcOnly) {
        const int16x8_t row = vdupq_n_s16(dc_i16(c[0]));
        for (size_t r = 0; r < 8u; ++r) rows[r] = row;
        return;
    }
    if (compute_8x8_to_i16_neon(c, q, sp, rows)) {
        const int16x8_t c_min = vdupq_n_s16(-128);
        const int16x8_t c_max = vdupq_n_s16(127);
        const int16x8_t c_128 = vdupq_n_s16(128);
        for (size_t r = 0; r < 8u; ++r) {
            int16x8_t clamped = vmaxq_s16(vminq_s16(rows[r], c_max), c_min);
            if constexpr (!SignedCentered) {
                clamped = vaddq_s16(clamped, c_128);
            }
            rows[r] = clamped;
        }
        return;
    }
    using SampleT = std::conditional_t<SignedCentered, int8_t, uint8_t>;
    alignas(16) SampleT tmp[64];
    if constexpr (SignedCentered) scalar::idct_8x8_islow_i8(c, q.values, tmp, 8u);
    else scalar::idct_8x8_islow_u8(c, q.values, tmp, 8u);
    for (size_t r = 0; r < 8u; ++r) {
        if constexpr (SignedCentered) {
            rows[r] = vmovl_s8(vld1_s8(tmp + r * 8u));
        } else {
            rows[r] = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(tmp + r * 8u)));
        }
    }
}

template <bool SignedCentered, typename SampleT>
inline bool idct_8x8_full_neon(const int16_t* c, const QuantTableData& q, BlockSparsity sp, SampleT* out, size_t stride) noexcept {
    uint8x8_t rows_out[8];
    if (!compute_full8x8_rows_neon<SignedCentered>(c, q, sp, rows_out)) return false;
    for (size_t y = 0; y < 8; ++y) {
        vst1_u8(reinterpret_cast<uint8_t*>(out + y * stride), rows_out[y]);
    }
    return true;
}

template <typename SampleT, bool SignedCentered>
inline void idct_1block_neon_impl(const int16_t* c, const QuantTableData& q,
                                  SampleT* out, size_t stride, BlockSparsity sp) noexcept {
    if (sp == BlockSparsity::DcOnly) {
        const uint64_t fill = dc_byte<SignedCentered>(c[0], q.values[0]) * UINT64_C(0x0101010101010101);
        for (size_t r = 0; r < 8; ++r) std::memcpy(out + r * stride, &fill, sizeof(fill));
        return;
    }
    if (sp == BlockSparsity::Sparse2x2) {
        if (idct_8x8_sparse2x2_neon<SignedCentered>(c, q, sp, out, stride)) return;
    } else if (sp == BlockSparsity::Sparse4x4 || sp == BlockSparsity::Sparse4x4Wide) {
        if (idct_8x8_sparse4x4_neon<SignedCentered>(c, q, sp, out, stride)) return;
    } else if (idct_8x8_full_neon<SignedCentered>(c, q, sp, out, stride)) {
        return;
    }
    if constexpr (SignedCentered) scalar::idct_8x8_islow_i8(c, q.values, out, stride);
    else scalar::idct_8x8_islow_u8(c, q.values, out, stride);
}

template <typename SampleT, bool SignedCentered, bool ContiguousPair>
inline void idct_2blocks_neon_impl(const int16_t* cA, const int16_t* cB, const QuantTableData& qA, const QuantTableData& qB,
                                   SampleT* outA, SampleT* outB, size_t stride,
                                   BlockSparsity spA, BlockSparsity spB) noexcept {
    SampleT* dstB = ContiguousPair ? (outA + 8) : outB;
    if (spA == BlockSparsity::DcOnly && spB == BlockSparsity::DcOnly) {
        const uint8_t bA = dc_byte<SignedCentered>(cA[0], qA.values[0]);
        const uint8_t bB = dc_byte<SignedCentered>(cB[0], qB.values[0]);
        if constexpr (ContiguousPair) {
            const uint8x16_t pair = vcombine_u8(vdup_n_u8(bA), vdup_n_u8(bB));
            for (size_t r = 0; r < 8u; ++r) vst1q_u8(reinterpret_cast<uint8_t*>(outA + r * stride), pair);
        } else {
            const uint64_t fA = bA * UINT64_C(0x0101010101010101);
            const uint64_t fB = bB * UINT64_C(0x0101010101010101);
            for (size_t r = 0; r < 8u; ++r) {
                std::memcpy(outA + r * stride, &fA, sizeof(fA));
                std::memcpy(dstB + r * stride, &fB, sizeof(fB));
            }
        }
        return;
    }

    auto is_full = [](BlockSparsity sp) noexcept {
        return sp != BlockSparsity::DcOnly && sp != BlockSparsity::Sparse2x2 &&
               sp != BlockSparsity::Sparse4x4 && sp != BlockSparsity::Sparse4x4Wide;
    };
    if (is_full(spA) && is_full(spB)) {
        int16x8_t rA[8], rB[8];
        if (dequantize_block_opt(cA, qA, spA, rA) && dequantize_block_opt(cB, qB, spB, rB)) {
            idct_pass_8pt_neon<11>(rA[0], rA[1], rA[2], rA[3], rA[4], rA[5], rA[6], rA[7]);
            idct_pass_8pt_neon<11>(rB[0], rB[1], rB[2], rB[3], rB[4], rB[5], rB[6], rB[7]);
            uint16x8_t bits = vdupq_n_u16(0);
            for (size_t i = 0; i < 8u; ++i) {
                bits = vorrq_u16(bits, vorrq_u16(magnitude_bits(rA[i]), magnitude_bits(rB[i])));
            }
            if (vmaxvq_u16(bits) <= 16383u) {
                transpose_8x8_s16(rA[0], rA[1], rA[2], rA[3], rA[4], rA[5], rA[6], rA[7]);
                transpose_8x8_s16(rB[0], rB[1], rB[2], rB[3], rB[4], rB[5], rB[6], rB[7]);
                idct_pass_8pt_neon<18>(rA[0], rA[1], rA[2], rA[3], rA[4], rA[5], rA[6], rA[7]);
                idct_pass_8pt_neon<18>(rB[0], rB[1], rB[2], rB[3], rB[4], rB[5], rB[6], rB[7]);
                uint8x8_t rowsA[8], rowsB[8];
                pack_and_transpose_8x8_neon<SignedCentered>(rA, rowsA);
                pack_and_transpose_8x8_neon<SignedCentered>(rB, rowsB);
                if constexpr (ContiguousPair) {
                    for (size_t y = 0; y < 8u; ++y) {
                        vst1q_u8(reinterpret_cast<uint8_t*>(outA + y * stride), vcombine_u8(rowsA[y], rowsB[y]));
                    }
                } else {
                    for (size_t y = 0; y < 8u; ++y) {
                        vst1_u8(reinterpret_cast<uint8_t*>(outA + y * stride), rowsA[y]);
                        vst1_u8(reinterpret_cast<uint8_t*>(dstB + y * stride), rowsB[y]);
                    }
                }
                return;
            }
        }
    }

    idct_1block_neon_impl<SampleT, SignedCentered>(cA, qA, outA, stride, spA);
    idct_1block_neon_impl<SampleT, SignedCentered>(cB, qB, dstB, stride, spB);
}

inline void idct_adjacent_y_blocks(const int16_t* c, const QuantTableData& q,
                                   const BlockSparsity* sp, uint8_t* out, size_t stride) noexcept {
    idct_2blocks_neon_impl<uint8_t, false, true>(c, c + 64, q, q, out, nullptr, stride, sp[0], sp[1]);
}

// Reduced ISLOW uses frequencies 0,1,2,3,5,6,7 in both dimensions.
// The largest sum of absolute weights is 77910, so +/-16383 inputs
// leave room for every multiply, accumulation and rounding bias in int32.
template <int Shift>
LJ_FORCE_INLINE void reduced_pass(const int16x4_t* in, int16x4_t* out) noexcept {
    const int32x4_t dc = vshll_n_s16(in[0], 14);
    const int32x4_t even = vmlal_n_s16(vmull_n_s16(in[2], 15137), in[6], -6270);
    const int32x4_t e0 = vaddq_s32(dc, even);
    const int32x4_t e1 = vsubq_s32(dc, even);

    int32x4_t o0 = vmlal_n_s16(vmull_n_s16(in[7], -4176), in[5], -4926);
    o0 = vmlal_n_s16(vmlal_n_s16(o0, in[3], 7373), in[1], 20995);
    int32x4_t o1 = vmlal_n_s16(vmull_n_s16(in[7], -1730), in[5], 11893);
    o1 = vmlal_n_s16(vmlal_n_s16(o1, in[3], -17799), in[1], 8697);

    out[0] = idct_descale<Shift>(vaddq_s32(e0, o0));
    out[3] = idct_descale<Shift>(vsubq_s32(e0, o0));
    out[1] = idct_descale<Shift>(vaddq_s32(e1, o1));
    out[2] = idct_descale<Shift>(vsubq_s32(e1, o1));
}

LJ_FORCE_INLINE bool compute_4x4_cols_neon(const int16_t* c, const QuantTableData& q,
                                           BlockSparsity sp, int16x4_t (&columns)[8]) noexcept {
    const bool fast_16k = is_neon_16k_fast_dequant(c[0], q, sp);
    if (is_sparse_4x4(sp)) {
        int16x4_t lo[4];
        if (fast_16k) {
            for (int r = 0; r < 4; ++r) {
                lo[r] = vmul_s16(vld1_s16(c + r * 8), vreinterpret_s16_u16(vld1_u16(q.values + r * 8)));
            }
        } else {
            uint16x4_t bits = vdup_n_u16(0);
            for (int r = 0; r < 4; ++r) {
                const uint16x4_t qr = vld1_u16(q.values + r * 8);
                lo[r] = dequantize4(vld1_s16(c + r * 8), qr);
                bits = vorr_u16(bits, vorr_u16(vshr_n_u16(qr, 1), vreinterpret_u16_s16(vabs_s16(lo[r]))));
            }
            if (vmaxv_u16(bits) > 16383u) return false;
        }
        const int16x4_t z = vdup_n_s16(0);
        const int16x4_t in_lo[8]{lo[0], lo[1], lo[2], lo[3], z, z, z, z};
        int16x4_t w[4];
        reduced_pass<12>(in_lo, w);
        uint16x8_t bits = vdupq_n_u16(0);
        for (int i = 0; i < 4; i += 2) bits = vorrq_u16(bits, magnitude_bits(vcombine_s16(w[i], w[i + 1])));
        if (vmaxvq_u16(bits) > 16383u) return false;
        transpose_4x4_s16(w);
        for (int i = 0; i < 4; ++i) {
            columns[i] = w[i];
            columns[4 + i] = z;
        }
        return true;
    }

    int16x8_t dq[8];
    if (!dequantize_block_opt(c, q, sp, dq)) return false;
    int16x4_t lo[8], hi[8];
    for (int i = 0; i < 8; ++i) {
        lo[i] = vget_low_s16(dq[i]);
        hi[i] = vget_high_s16(dq[i]);
    }
    reduced_pass<12>(lo, columns);
    reduced_pass<12>(hi, columns + 4);
    if (!pass1_in_range(columns)) return false;
    transpose_4x4_s16(columns);
    transpose_4x4_s16(columns + 4);
    return true;
}

template <typename SampleT, bool SignedCentered>
inline void idct_4x4_neon_impl(const int16_t* c, const QuantTableData& q, SampleT* out,
                               size_t stride, BlockSparsity sp) noexcept {
    if (sp == BlockSparsity::DcOnly) {
        const uint32_t fill = dc_byte<SignedCentered>(c[0], q.values[0]) * UINT32_C(0x01010101);
        for (size_t y = 0; y < 4; ++y) std::memcpy(out + y * stride, &fill, sizeof(fill));
        return;
    }

    int16x4_t columns[8];
    if (compute_4x4_cols_neon(c, q, sp, columns)) {
        int16x4_t rows[4];
        reduced_pass<19>(columns, rows);
        transpose_4x4_s16(rows);
        for (size_t y = 0; y < 4; y += 2) {
            const uint8x8_t pair = pack_samples<SignedCentered>(vcombine_s16(rows[y], rows[y + 1]));
            const uint32x2_t words = vreinterpret_u32_u8(pair);
            uint32_t word;
            vst1_lane_u32(&word, words, 0);
            std::memcpy(out + y * stride, &word, sizeof(word));
            vst1_lane_u32(&word, words, 1);
            std::memcpy(out + (y + 1) * stride, &word, sizeof(word));
        }
        return;
    }
    if constexpr (SignedCentered) scalar::idct_4x4_islow_i8(c, q.values, out, stride);
    else scalar::idct_4x4_islow_u8(c, q.values, out, stride);
}

template <typename SampleT, bool SignedCentered>
inline void idct_4x4_2blocks_neon_impl(const int16_t* cA, const int16_t* cB, const QuantTableData& q,
                                       SampleT* out, size_t stride, BlockSparsity spA, BlockSparsity spB) noexcept {
    if (spA == BlockSparsity::DcOnly && spB == BlockSparsity::DcOnly) {
        const uint32_t fA = dc_byte<SignedCentered>(cA[0], q.values[0]) * UINT32_C(0x01010101);
        const uint32_t fB = dc_byte<SignedCentered>(cB[0], q.values[0]) * UINT32_C(0x01010101);
        const uint64_t fAB = static_cast<uint64_t>(fA) | (static_cast<uint64_t>(fB) << 32);
        for (size_t y = 0; y < 4u; ++y) std::memcpy(out + y * stride, &fAB, 8u);
        return;
    }
    if (spA == BlockSparsity::DcOnly || spB == BlockSparsity::DcOnly) {
        idct_4x4_neon_impl<SampleT, SignedCentered>(cA, q, out + 0, stride, spA);
        idct_4x4_neon_impl<SampleT, SignedCentered>(cB, q, out + 4, stride, spB);
        return;
    }
    int16x4_t colsA[8], colsB[8];
    if (!compute_4x4_cols_neon(cA, q, spA, colsA) || !compute_4x4_cols_neon(cB, q, spB, colsB)) {
        idct_4x4_neon_impl<SampleT, SignedCentered>(cA, q, out + 0, stride, spA);
        idct_4x4_neon_impl<SampleT, SignedCentered>(cB, q, out + 4, stride, spB);
        return;
    }
    int16x4_t rA[4], rB[4];
    reduced_pass<19>(colsA, rA);
    reduced_pass<19>(colsB, rB);
    transpose_4x4_s16(rA);
    transpose_4x4_s16(rB);
    for (size_t y = 0; y < 4u; y += 2u) {
        const uint32x2_t wA = vreinterpret_u32_u8(pack_samples<SignedCentered>(vcombine_s16(rA[y], rA[y + 1u])));
        const uint32x2_t wB = vreinterpret_u32_u8(pack_samples<SignedCentered>(vcombine_s16(rB[y], rB[y + 1u])));
        vst1_u8(reinterpret_cast<uint8_t*>(out + (y + 0u) * stride), vreinterpret_u8_u32(vtrn1_u32(wA, wB)));
        vst1_u8(reinterpret_cast<uint8_t*>(out + (y + 1u) * stride), vreinterpret_u8_u32(vtrn2_u32(wA, wB)));
    }
}

template <int Shift>
LJ_FORCE_INLINE void reduced_2x2_pass_neon(int16x4_t f0, int16x4_t f1, int16x4_t f3,
                                           int16x4_t f5, int16x4_t f7,
                                           int16x4_t& w0, int16x4_t& w1) noexcept {
    const int32x4_t dc  = vshll_n_s16(f0, 15);
    int32x4_t odd = vmlal_n_s16(vmull_n_s16(f7, -5906), f5, 6967);
    odd = vmlal_n_s16(vmlal_n_s16(odd, f3, -10426), f1, 29692);
    w0 = idct_descale<Shift>(vaddq_s32(dc, odd));
    w1 = idct_descale<Shift>(vsubq_s32(dc, odd));
}

LJ_FORCE_INLINE bool reduced_2x2_pass1_1block_neon(const int16_t* c, const QuantTableData& q,
                                                   BlockSparsity sp,
                                                   uint32x2_t& u01, uint32x2_t& u3,
                                                   uint32x2_t& u5, uint32x2_t& u7) noexcept {
    const bool fast_16k = is_neon_16k_fast_dequant(c[0], q, sp);
    if (is_sparse_2x2(sp)) {
        int16x4_t f0, f1;
        if (fast_16k) {
            f0 = vmul_s16(vld1_s16(c + 0), vreinterpret_s16_u16(vld1_u16(q.values + 0)));
            f1 = vmul_s16(vld1_s16(c + 8), vreinterpret_s16_u16(vld1_u16(q.values + 8)));
        } else {
            const uint16x4_t q0 = vld1_u16(q.values + 0), q1 = vld1_u16(q.values + 8);
            f0 = dequantize4(vld1_s16(c + 0), q0);
            f1 = dequantize4(vld1_s16(c + 8), q1);
            const uint16x4_t b0 = vorr_u16(vshr_n_u16(q0, 1), vreinterpret_u16_s16(vabs_s16(f0)));
            const uint16x4_t b1 = vorr_u16(vshr_n_u16(q1, 1), vreinterpret_u16_s16(vabs_s16(f1)));
            if (vmaxv_u16(vorr_u16(b0, b1)) > 16383u) return false;
        }
        const int16x4_t z = vdup_n_s16(0);
        int16x4_t w0, w1;
        reduced_2x2_pass_neon<13>(f0, f1, z, z, z, w0, w1);
        if (vmaxvq_u16(magnitude_bits(vcombine_s16(w0, w1))) > 16383u) return false;
        const int16x4_t a0 = vtrn1_s16(w0, w1);
        const int16x4_t a1 = vtrn2_s16(w0, w1);
        // Keep u01 as [pair(c0), pair(c1)] packed across two u32 lanes:
        u01 = vtrn1_u32(vreinterpret_u32_s16(a0), vreinterpret_u32_s16(a1));
        u3 = vdup_n_u32(0);
        u5 = vdup_n_u32(0);
        u7 = vdup_n_u32(0);
        return true;
    }

    int16x8_t dq[8];
    static constexpr unsigned kRows[5]{0, 1, 3, 5, 7};
    if (fast_16k) {
        for (unsigned r : kRows) {
            dq[r] = vmulq_s16(vld1q_s16(c + r * 8), vreinterpretq_s16_u16(vld1q_u16(q.values + r * 8)));
        }
    } else {
        uint16x8_t bits = vdupq_n_u16(0);
        for (unsigned r : kRows) {
            const int16x8_t  cr = vld1q_s16(c + r * 8);
            const uint16x8_t qr = vld1q_u16(q.values + r * 8);
            dq[r] = vcombine_s16(dequantize4(vget_low_s16(cr), vget_low_u16(qr)),
                                 dequantize4(vget_high_s16(cr), vget_high_u16(qr)));
            bits = vorrq_u16(bits, vorrq_u16(vshrq_n_u16(qr, 1), magnitude_bits(dq[r])));
        }
        if (vmaxvq_u16(bits) > 16383u) return false;
    }
    int16x4_t w0_lo, w0_hi, w1_lo, w1_hi;
    reduced_2x2_pass_neon<13>(vget_low_s16(dq[0]), vget_low_s16(dq[1]), vget_low_s16(dq[3]),
                              vget_low_s16(dq[5]), vget_low_s16(dq[7]), w0_lo, w1_lo);
    reduced_2x2_pass_neon<13>(vget_high_s16(dq[0]), vget_high_s16(dq[1]), vget_high_s16(dq[3]),
                              vget_high_s16(dq[5]), vget_high_s16(dq[7]), w0_hi, w1_hi);
    const uint16x8_t mag = vorrq_u16(magnitude_bits(vcombine_s16(w0_lo, w0_hi)),
                                     magnitude_bits(vcombine_s16(w1_lo, w1_hi)));
    if (vmaxvq_u16(mag) > 16383u) return false;

    const uint32x2_t p02 = vreinterpret_u32_s16(vtrn1_s16(w0_lo, w1_lo)); // [c0, c2]
    const uint32x2_t p13 = vreinterpret_u32_s16(vtrn2_s16(w0_lo, w1_lo)); // [c1, c3]
    const uint32x2_t p57 = vreinterpret_u32_s16(vtrn2_s16(w0_hi, w1_hi)); // [c5, c7]
    u01 = vtrn1_u32(p02, p13);        // [c0, c1]
    u3  = vdup_lane_u32(p13, 1);      // [c3, c3]
    u5  = vdup_lane_u32(p57, 0);      // [c5, c5]
    u7  = vdup_lane_u32(p57, 1);      // [c7, c7]
    return true;
}

template <typename SampleT, bool SignedCentered>
inline void idct_2x2_neon_impl(const int16_t* c, const QuantTableData& q, SampleT* out,
                               size_t stride, BlockSparsity sp) noexcept {
    if (sp == BlockSparsity::DcOnly) {
        const uint8_t b = dc_byte<SignedCentered>(c[0], q.values[0]);
        const uint16_t fill = static_cast<uint16_t>(static_cast<uint32_t>(b) * 0x0101u);
        std::memcpy(out + 0u * stride, &fill, 2u);
        std::memcpy(out + 1u * stride, &fill, 2u);
        return;
    }
    uint32x2_t u01, u3, u5, u7;
    if (!reduced_2x2_pass1_1block_neon(c, q, sp, u01, u3, u5, u7)) {
        if constexpr (SignedCentered) scalar::idct_2x2_islow_i8(c, q.values, out, stride);
        else scalar::idct_2x2_islow_u8(c, q.values, out, stride);
        return;
    }
    int16x4_t out0, out1;
    reduced_2x2_pass_neon<20>(
        vreinterpret_s16_u32(vdup_lane_u32(u01, 0)),
        vreinterpret_s16_u32(vdup_lane_u32(u01, 1)),
        vreinterpret_s16_u32(u3),
        vreinterpret_s16_u32(u5),
        vreinterpret_s16_u32(u7), out0, out1);
    const uint8x8_t p = pack_samples<SignedCentered>(vcombine_s16(out0, out1));
    const uint8x8_t rows = vzip1_u8(p, vext_u8(p, p, 4));
    const uint32_t packed = vget_lane_u32(vreinterpret_u32_u8(rows), 0);
    const uint16_t r0 = static_cast<uint16_t>(packed & 0xFFFFu);
    const uint16_t r1 = static_cast<uint16_t>(packed >> 16);
    std::memcpy(out + 0u * stride, &r0, 2u);
    std::memcpy(out + 1u * stride, &r1, 2u);
}

template <typename SampleT, bool SignedCentered>
inline void idct_2x2_2blocks_neon_impl(const int16_t* cA, const int16_t* cB, const QuantTableData& q,
                                       SampleT* out, size_t stride, BlockSparsity spA, BlockSparsity spB) noexcept {
    if (spA == BlockSparsity::DcOnly && spB == BlockSparsity::DcOnly) {
        const uint16_t fA = static_cast<uint16_t>(static_cast<uint32_t>(dc_byte<SignedCentered>(cA[0], q.values[0])) * 0x0101u);
        const uint16_t fB = static_cast<uint16_t>(static_cast<uint32_t>(dc_byte<SignedCentered>(cB[0], q.values[0])) * 0x0101u);
        const uint32_t fAB = static_cast<uint32_t>(fA) | (static_cast<uint32_t>(fB) << 16);
        std::memcpy(out + 0u * stride, &fAB, 4u);
        std::memcpy(out + 1u * stride, &fAB, 4u);
        return;
    }
    if (spA == BlockSparsity::DcOnly || spB == BlockSparsity::DcOnly) {
        idct_2x2_neon_impl<SampleT, SignedCentered>(cA, q, out + 0, stride, spA);
        idct_2x2_neon_impl<SampleT, SignedCentered>(cB, q, out + 2, stride, spB);
        return;
    }
    uint32x2_t a01, a3, a5, a7, b01, b3, b5, b7;
    if (!reduced_2x2_pass1_1block_neon(cA, q, spA, a01, a3, a5, a7) ||
        !reduced_2x2_pass1_1block_neon(cB, q, spB, b01, b3, b5, b7)) {
        idct_2x2_neon_impl<SampleT, SignedCentered>(cA, q, out + 0, stride, spA);
        idct_2x2_neon_impl<SampleT, SignedCentered>(cB, q, out + 2, stride, spB);
        return;
    }
    int16x4_t out0, out1;
    reduced_2x2_pass_neon<20>(
        vreinterpret_s16_u32(vtrn1_u32(a01, b01)),
        vreinterpret_s16_u32(vtrn2_u32(a01, b01)),
        vreinterpret_s16_u32(vtrn1_u32(a3, b3)),
        vreinterpret_s16_u32(vtrn1_u32(a5, b5)),
        vreinterpret_s16_u32(vtrn1_u32(a7, b7)), out0, out1);
    const uint8x8_t p  = pack_samples<SignedCentered>(vcombine_s16(out0, out1));
    const uint8x8_t sh = vext_u8(p, p, 4);
    const uint32_t r0  = vget_lane_u32(vreinterpret_u32_u8(vtrn1_u8(p, sh)), 0);
    const uint32_t r1  = vget_lane_u32(vreinterpret_u32_u8(vtrn2_u8(p, sh)), 0);
    std::memcpy(out + 0u * stride, &r0, 4u);
    std::memcpy(out + 1u * stride, &r1, 4u);
}

LJ_FORCE_INLINE BlockSparsity classify_block_neon(const int16_t* c) noexcept {
    const int16x8_t r0 = vld1q_s16(c +  0), r1 = vld1q_s16(c +  8);
    const int16x8_t r2 = vld1q_s16(c + 16), r3 = vld1q_s16(c + 24);
    const int16x8_t r4 = vld1q_s16(c + 32), r5 = vld1q_s16(c + 40);
    const int16x8_t r6 = vld1q_s16(c + 48), r7 = vld1q_s16(c + 56);

    const uint16x8_t u0_ac = vreinterpretq_u16_s16(vsetq_lane_s16(0, r0, 0));
    const uint16x8_t u1 = vreinterpretq_u16_s16(r1);
    const uint16x8_t u2 = vreinterpretq_u16_s16(r2);
    const uint16x8_t u3 = vreinterpretq_u16_s16(r3);
    const uint16x8_t hi_or = vorrq_u16(vorrq_u16(vreinterpretq_u16_s16(r4), vreinterpretq_u16_s16(r5)),
                                       vorrq_u16(vreinterpretq_u16_s16(r6), vreinterpretq_u16_s16(r7)));
    const bool hi_zero = (vmaxvq_u16(hi_or) == 0u);
    const uint16x8_t lo_ac_or = vorrq_u16(vorrq_u16(u0_ac, u1), vorrq_u16(u2, u3));
    if (hi_zero && vmaxvq_u16(lo_ac_or) == 0u) return BlockSparsity::DcOnly;

    uint16x8_t abs_max = vmaxq_u16(vmaxq_u16(magnitude_bits(vreinterpretq_s16_u16(u0_ac)), magnitude_bits(r1)),
                                   vmaxq_u16(magnitude_bits(r2), magnitude_bits(r3)));
    if (!hi_zero) {
        const uint16x8_t m45 = vmaxq_u16(magnitude_bits(r4), magnitude_bits(r5));
        const uint16x8_t m67 = vmaxq_u16(magnitude_bits(r6), magnitude_bits(r7));
        abs_max = vmaxq_u16(abs_max, vmaxq_u16(m45, m67));
    }
    const bool ac_i8 = (vmaxvq_u16(abs_max) <= 127u);

    if (hi_zero) {
        const uint16x8_t u01 = vorrq_u16(vreinterpretq_u16_s16(r0), u1);
        if (ac_i8 && vmaxvq_u16(vorrq_u16(u2, u3)) == 0u) {
            static constexpr uint16_t kMask27[8]{0u, 0u, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu};
            if (vmaxvq_u16(vandq_u16(u01, vld1q_u16(kMask27))) == 0u) {
                return BlockSparsity::Sparse2x2;
            }
        }
        const uint16x8_t lo_all = vorrq_u16(u01, vorrq_u16(u2, u3));
        if (vgetq_lane_u64(vreinterpretq_u64_u16(lo_all), 1) == 0ULL) {
            return ac_i8 ? BlockSparsity::Sparse4x4 : BlockSparsity::Sparse4x4Wide;
        }
    }
    return ac_i8 ? BlockSparsity::Full8x8 : BlockSparsity::Full8x8Wide;
}

// -----------------------------------------------------------------------------
// 3. Fused ARM64 NEON Exact 0-LSB Color Conversion + Upsampling + vst3q/vst4q Pack
// -----------------------------------------------------------------------------
LJ_FORCE_INLINE void ycbcr8_chroma_deltas_neon(int16x8_t cb, int16x8_t cr,
                                               int16x8_t& out_dr, int16x8_t& out_dg, int16x8_t& out_db) noexcept {
    out_dr = vaddq_s16(cr, vqrdmulhq_n_s16(cr, 13172));
    out_db = vaddq_s16(cb, vqrdmulhq_n_s16(cb, 25297));

    const int32x4_t half = vdupq_n_s32(32768);
    const int32x4_t g_lo = vmlal_n_s16(vmlal_n_s16(half, vget_low_s16(cr), 18734), vget_low_s16(cb), -22554);
    const int32x4_t g_hi = vmlal_high_n_s16(vmlal_high_n_s16(half, cr, 18734), cb, -22554);
    out_dg = vsubq_s16(vshrn_high_n_s32(vshrn_n_s32(g_lo, 16), g_hi, 16), cr);
}

LJ_FORCE_INLINE void ycbcr8_s16_to_rgb8_s16_neon(int16x8_t y, int16x8_t cb, int16x8_t cr,
                                                 int16x8_t& out_r, int16x8_t& out_g, int16x8_t& out_b) noexcept {
    int16x8_t dr, dg, db;
    ycbcr8_chroma_deltas_neon(cb, cr, dr, dg, db);
    out_r = vaddq_s16(y, dr);
    out_g = vaddq_s16(y, dg);
    out_b = vaddq_s16(y, db);
}

template <PixelFormat Fmt>
LJ_FORCE_INLINE void store_16px_packed_neon(int16x8_t r_lo, int16x8_t r_hi,
                                            int16x8_t g_lo, int16x8_t g_hi,
                                            int16x8_t b_lo, int16x8_t b_hi,
                                            uint8_t* dst) noexcept {
    const uint8x16_t r8 = vqmovun_high_s16(vqmovun_s16(r_lo), r_hi);
    const uint8x16_t g8 = vqmovun_high_s16(vqmovun_s16(g_lo), g_hi);
    const uint8x16_t b8 = vqmovun_high_s16(vqmovun_s16(b_lo), b_hi);

    if constexpr (Fmt == PixelFormat::RGB24) {
        uint8x16x3_t p{ {r8, g8, b8} };
        vst3q_u8(dst, p);
    } else if constexpr (Fmt == PixelFormat::BGR24) {
        uint8x16x3_t p{ {b8, g8, r8} };
        vst3q_u8(dst, p);
    } else if constexpr (Fmt == PixelFormat::RGBA32) {
        uint8x16x4_t p{ {r8, g8, b8, vdupq_n_u8(0xFFu)} };
        vst4q_u8(dst, p);
    } else if constexpr (Fmt == PixelFormat::BGRA32) {
        uint8x16x4_t p{ {b8, g8, r8, vdupq_n_u8(0xFFu)} };
        vst4q_u8(dst, p);
    }
}

template <PixelFormat Fmt>
LJ_NOINLINE void idct_444_direct_packed_neon_fmt(const int16_t* LJ_RESTRICT blocks,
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
        int16x8_t y0[8], cb0[8], cr0[8], y1[8], cb1[8], cr1[8];
        idct_1block_to_i16_neon<false>(blocks + m0 * 192u + 0u * 64u, qy,  sparsities[m0 * 3u + 0u], y0);
        idct_1block_to_i16_neon<true> (blocks + m0 * 192u + 1u * 64u, qcb, sparsities[m0 * 3u + 1u], cb0);
        idct_1block_to_i16_neon<true> (blocks + m0 * 192u + 2u * 64u, qcr, sparsities[m0 * 3u + 2u], cr0);
        idct_1block_to_i16_neon<false>(blocks + m1 * 192u + 0u * 64u, qy,  sparsities[m1 * 3u + 0u], y1);
        idct_1block_to_i16_neon<true> (blocks + m1 * 192u + 1u * 64u, qcb, sparsities[m1 * 3u + 1u], cb1);
        idct_1block_to_i16_neon<true> (blocks + m1 * 192u + 2u * 64u, qcr, sparsities[m1 * 3u + 2u], cr1);

        uint8_t* row_dst = dst + static_cast<size_t>(half) * 16u * bpp;
        for (uint32_t r = 0u; r < 8u; ++r) {
            int16x8_t r0, g0, b0, r1, g1, b1;
            ycbcr8_s16_to_rgb8_s16_neon(y0[r], cb0[r], cr0[r], r0, g0, b0);
            ycbcr8_s16_to_rgb8_s16_neon(y1[r], cb1[r], cr1[r], r1, g1, b1);
            store_16px_packed_neon<Fmt>(r0, r1, g0, g1, b0, b1, row_dst + static_cast<size_t>(r) * dst_stride);
        }
    }
}

template <PixelFormat Fmt>
LJ_NOINLINE void fused_h2v2_fancy_range_neon_fmt(const uint8_t* LJ_RESTRICT y,
                                                 const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cb_nbr,
                                                 const int8_t* LJ_RESTRICT cr_cur, const int8_t* LJ_RESTRICT cr_nbr,
                                                 uint8_t* LJ_RESTRICT dst, uint32_t in_w, uint32_t out_w,
                                                 uint32_t x_begin, uint32_t x_end) noexcept {
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    uint32_t x = x_begin;

    if (in_w >= 2u && out_w >= 2u) {
        if (x_begin == 0u) {
            const int32_t s_cb0 = 3 * cb_cur[0] + cb_nbr[0];
            const int32_t s_cb1 = 3 * cb_cur[1] + cb_nbr[1];
            const int32_t s_cr0 = 3 * cr_cur[0] + cr_nbr[0];
            const int32_t s_cr1 = 3 * cr_cur[1] + cr_nbr[1];
            int8_t cb2[2]{ static_cast<int8_t>((4 * s_cb0 + 8) >> 4), static_cast<int8_t>((3 * s_cb0 + s_cb1 + 7) >> 4) };
            int8_t cr2[2]{ static_cast<int8_t>((4 * s_cr0 + 8) >> 4), static_cast<int8_t>((3 * s_cr0 + s_cr1 + 7) >> 4) };
            scalar::ycbcr_to_packed_row(y, cb2, cr2, dst, 2, Fmt);
            x = 1u;
        }
        const uint32_t simd_end = (x_end < in_w) ? x_end : (in_w - 1u);
        const int16x8_t c8 = vdupq_n_s16(8);
        const int16x8_t c7 = vdupq_n_s16(7);
        auto vsum8 = [](const int8_t* cur_p, const int8_t* nbr_p, uint32_t pos) noexcept {
            const int16x8_t c = vmovl_s8(vld1_s8(cur_p + pos));
            const int16x8_t n = vmovl_s8(vld1_s8(nbr_p + pos));
            return vaddq_s16(vaddq_s16(c, vshlq_n_s16(c, 1)), n);
        };
        auto shift8 = [&](int16x8_t s_prev, int16x8_t s_cur, int16x8_t s_next,
                          int16x8_t& out_lo, int16x8_t& out_hi) noexcept {
            const int16x8_t sm1  = vextq_s16(s_prev, s_cur, 7);
            const int16x8_t sp1  = vextq_s16(s_cur, s_next, 1);
            const int16x8_t s3   = vaddq_s16(s_cur, vshlq_n_s16(s_cur, 1));
            const int16x8_t even = vshrq_n_s16(vaddq_s16(vaddq_s16(s3, sm1), c8), 4);
            const int16x8_t odd  = vshrq_n_s16(vaddq_s16(vaddq_s16(s3, sp1), c7), 4);
            out_lo = vzip1q_s16(even, odd);
            out_hi = vzip2q_s16(even, odd);
        };
        auto emit_px16 = [&](uint32_t pos, int16x8_t cb_lo, int16x8_t cb_hi,
                             int16x8_t cr_lo, int16x8_t cr_hi) noexcept {
            const uint32_t ox = pos * 2u;
            const uint8x16_t y8 = vld1q_u8(y + ox);
            const int16x8_t y_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(y8)));
            const int16x8_t y_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(y8)));
            int16x8_t r_lo, g_lo, b_lo, r_hi, g_hi, b_hi;
            ycbcr8_s16_to_rgb8_s16_neon(y_lo, cb_lo, cr_lo, r_lo, g_lo, b_lo);
            ycbcr8_s16_to_rgb8_s16_neon(y_hi, cb_hi, cr_hi, r_hi, g_hi, b_hi);
            store_16px_packed_neon<Fmt>(r_lo, r_hi, g_lo, g_hi, b_lo, b_hi, dst + static_cast<size_t>(ox) * bpp);
        };

        if (x + 8u <= simd_end && (x * 2u + 16u) <= out_w) {
            int16x8_t s_prev_u = vdupq_n_s16(static_cast<int16_t>(3 * cb_cur[x - 1u] + cb_nbr[x - 1u]));
            int16x8_t s_prev_v = vdupq_n_s16(static_cast<int16_t>(3 * cr_cur[x - 1u] + cr_nbr[x - 1u]));
            int16x8_t s_cur_u  = vsum8(cb_cur, cb_nbr, x);
            int16x8_t s_cur_v  = vsum8(cr_cur, cr_nbr, x);
            while (x + 8u <= simd_end && (x * 2u + 16u) <= out_w) {
                const bool has_next = (x + 16u <= simd_end && (x * 2u + 32u) <= out_w);
                const int16x8_t s_next_u = has_next ? vsum8(cb_cur, cb_nbr, x + 8u)
                                                    : vdupq_n_s16(static_cast<int16_t>(3 * cb_cur[x + 8u] + cb_nbr[x + 8u]));
                const int16x8_t s_next_v = has_next ? vsum8(cr_cur, cr_nbr, x + 8u)
                                                    : vdupq_n_s16(static_cast<int16_t>(3 * cr_cur[x + 8u] + cr_nbr[x + 8u]));
                int16x8_t cb_lo, cb_hi, cr_lo, cr_hi;
                shift8(s_prev_u, s_cur_u, s_next_u, cb_lo, cb_hi);
                shift8(s_prev_v, s_cur_v, s_next_v, cr_lo, cr_hi);
                emit_px16(x, cb_lo, cb_hi, cr_lo, cr_hi);
                s_prev_u = s_cur_u; s_cur_u = s_next_u;
                s_prev_v = s_cur_v; s_cur_v = s_next_v;
                x += 8u;
            }
        }
        if (x_end >= in_w && x < simd_end && in_w >= 10u && x_begin <= in_w - 9u && simd_end * 2u <= out_w) {
            const uint32_t sx = in_w - 9u;
            int16x8_t cb_lo, cb_hi, cr_lo, cr_hi;
            shift8(vdupq_n_s16(static_cast<int16_t>(3 * cb_cur[sx - 1u] + cb_nbr[sx - 1u])),
                   vsum8(cb_cur, cb_nbr, sx),
                   vdupq_n_s16(static_cast<int16_t>(3 * cb_cur[sx + 8u] + cb_nbr[sx + 8u])), cb_lo, cb_hi);
            shift8(vdupq_n_s16(static_cast<int16_t>(3 * cr_cur[sx - 1u] + cr_nbr[sx - 1u])),
                   vsum8(cr_cur, cr_nbr, sx),
                   vdupq_n_s16(static_cast<int16_t>(3 * cr_cur[sx + 8u] + cr_nbr[sx + 8u])), cr_lo, cr_hi);
            emit_px16(sx, cb_lo, cb_hi, cr_lo, cr_hi);
            x = simd_end;
        }
    }

    const uint32_t tail_end = (x_end < in_w) ? x_end : in_w;
    for (; x < tail_end && (x * 2u) < out_w; ++x) {
        const uint32_t xm1 = (x == 0u) ? 0u : (x - 1u);
        const uint32_t xp1 = (x + 1u < in_w) ? (x + 1u) : (in_w - 1u);
        const int32_t s_cb0 = 3 * cb_cur[x] + cb_nbr[x];
        const int32_t s_cbL = 3 * cb_cur[xm1] + cb_nbr[xm1];
        const int32_t s_cbR = 3 * cb_cur[xp1] + cb_nbr[xp1];
        const int32_t s_cr0 = 3 * cr_cur[x] + cr_nbr[x];
        const int32_t s_crL = 3 * cr_cur[xm1] + cr_nbr[xm1];
        const int32_t s_crR = 3 * cr_cur[xp1] + cr_nbr[xp1];
        int8_t cb2[2]{ static_cast<int8_t>((3 * s_cb0 + s_cbL + 8) >> 4),
                       static_cast<int8_t>((3 * s_cb0 + s_cbR + 7) >> 4) };
        int8_t cr2[2]{ static_cast<int8_t>((3 * s_cr0 + s_crL + 8) >> 4),
                       static_cast<int8_t>((3 * s_cr0 + s_crR + 7) >> 4) };
        const uint32_t ox = x * 2u;
        const uint32_t cnt = (ox + 2u <= out_w) ? 2u : 1u;
        scalar::ycbcr_to_packed_row(y + ox, cb2, cr2, dst + static_cast<size_t>(ox) * bpp, cnt, Fmt);
    }
}

void fused_h2v2_fancy_range_neon(const uint8_t* y, const int8_t* cb_cur, const int8_t* cb_nbr,
                                 const int8_t* cr_cur, const int8_t* cr_nbr,
                                 uint8_t* dst, uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                 uint32_t x_begin, uint32_t x_end) noexcept {
    if (in_w == 0u || out_w == 0u || x_begin >= x_end) return;
    if (fmt == PixelFormat::Gray8) {
        const uint32_t px_b = x_begin * 2u;
        const uint32_t raw_e = x_end * 2u;
        const uint32_t px_e = (raw_e < out_w) ? raw_e : out_w;
        if (px_b < px_e) std::memcpy(dst + px_b, y + px_b, px_e - px_b);
        return;
    }
    switch (fmt) {
        case PixelFormat::RGB24:  fused_h2v2_fancy_range_neon_fmt<PixelFormat::RGB24> (y, cb_cur, cb_nbr, cr_cur, cr_nbr, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGR24:  fused_h2v2_fancy_range_neon_fmt<PixelFormat::BGR24> (y, cb_cur, cb_nbr, cr_cur, cr_nbr, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::RGBA32: fused_h2v2_fancy_range_neon_fmt<PixelFormat::RGBA32>(y, cb_cur, cb_nbr, cr_cur, cr_nbr, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGRA32: fused_h2v2_fancy_range_neon_fmt<PixelFormat::BGRA32>(y, cb_cur, cb_nbr, cr_cur, cr_nbr, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::Gray8:
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
        case PixelFormat::NV21: case PixelFormat::CMYK32:
        case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <PixelFormat Fmt>
LJ_NOINLINE void fused_h2v2_fancy_pair_range_neon_fmt(const uint8_t* LJ_RESTRICT y0, const uint8_t* LJ_RESTRICT y1,
                                                      const int8_t* LJ_RESTRICT cb_up, const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cb_dn,
                                                      const int8_t* LJ_RESTRICT cr_up, const int8_t* LJ_RESTRICT cr_cur, const int8_t* LJ_RESTRICT cr_dn,
                                                      uint8_t* LJ_RESTRICT dst0, uint8_t* LJ_RESTRICT dst1,
                                                      uint32_t in_w, uint32_t out_w,
                                                      uint32_t x_begin, uint32_t x_end) noexcept {
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    uint32_t x = x_begin;

    if (in_w >= 2u && out_w >= 2u) {
        if (x_begin == 0u) {
            auto emit_left = [&](const int8_t* cb_nbr, const int8_t* cr_nbr, const uint8_t* y_row, uint8_t* dst_row) {
                const int32_t s_cb0 = 3 * cb_cur[0] + cb_nbr[0];
                const int32_t s_cb1 = 3 * cb_cur[1] + cb_nbr[1];
                const int32_t s_cr0 = 3 * cr_cur[0] + cr_nbr[0];
                const int32_t s_cr1 = 3 * cr_cur[1] + cr_nbr[1];
                int8_t cb2[2]{ static_cast<int8_t>((4 * s_cb0 + 8) >> 4), static_cast<int8_t>((3 * s_cb0 + s_cb1 + 7) >> 4) };
                int8_t cr2[2]{ static_cast<int8_t>((4 * s_cr0 + 8) >> 4), static_cast<int8_t>((3 * s_cr0 + s_cr1 + 7) >> 4) };
                scalar::ycbcr_to_packed_row(y_row, cb2, cr2, dst_row, 2, Fmt);
            };
            emit_left(cb_up, cr_up, y0, dst0);
            emit_left(cb_dn, cr_dn, y1, dst1);
            x = 1u;
        }
        const uint32_t simd_end = (x_end < in_w) ? x_end : (in_w - 1u);
        const int16x8_t c8 = vdupq_n_s16(8);
        const int16x8_t c7 = vdupq_n_s16(7);
        auto vsum_pair = [](const int8_t* up_p, const int8_t* cur_p, const int8_t* dn_p,
                            uint32_t pos, int16x8_t& s_up, int16x8_t& s_dn) noexcept {
            const int16x8_t c  = vmovl_s8(vld1_s8(cur_p + pos));
            const int16x8_t c3 = vaddq_s16(c, vshlq_n_s16(c, 1));
            s_up = vaddq_s16(c3, vmovl_s8(vld1_s8(up_p + pos)));
            s_dn = vaddq_s16(c3, vmovl_s8(vld1_s8(dn_p + pos)));
        };
        auto shift8 = [&](int16x8_t s_prev, int16x8_t s_cur, int16x8_t s_next,
                          int16x8_t& out_lo, int16x8_t& out_hi) noexcept {
            const int16x8_t sm1  = vextq_s16(s_prev, s_cur, 7);
            const int16x8_t sp1  = vextq_s16(s_cur, s_next, 1);
            const int16x8_t s3   = vaddq_s16(s_cur, vshlq_n_s16(s_cur, 1));
            const int16x8_t even = vshrq_n_s16(vaddq_s16(vaddq_s16(s3, sm1), c8), 4);
            const int16x8_t odd  = vshrq_n_s16(vaddq_s16(vaddq_s16(s3, sp1), c7), 4);
            out_lo = vzip1q_s16(even, odd);
            out_hi = vzip2q_s16(even, odd);
        };
        auto emit_px16 = [&](uint32_t pos, int16x8_t cb_lo, int16x8_t cb_hi,
                             int16x8_t cr_lo, int16x8_t cr_hi,
                             const uint8_t* y_row, uint8_t* dst_row) noexcept {
            const uint32_t ox = pos * 2u;
            const uint8x16_t y8 = vld1q_u8(y_row + ox);
            const int16x8_t y_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(y8)));
            const int16x8_t y_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(y8)));
            int16x8_t r_lo, g_lo, b_lo, r_hi, g_hi, b_hi;
            ycbcr8_s16_to_rgb8_s16_neon(y_lo, cb_lo, cr_lo, r_lo, g_lo, b_lo);
            ycbcr8_s16_to_rgb8_s16_neon(y_hi, cb_hi, cr_hi, r_hi, g_hi, b_hi);
            store_16px_packed_neon<Fmt>(r_lo, r_hi, g_lo, g_hi, b_lo, b_hi, dst_row + static_cast<size_t>(ox) * bpp);
        };

        if (x + 8u <= simd_end && (x * 2u + 16u) <= out_w) {
            const int32_t ucL3 = 3 * cb_cur[x - 1u];
            const int32_t vcL3 = 3 * cr_cur[x - 1u];
            int16x8_t pu_u = vdupq_n_s16(static_cast<int16_t>(ucL3 + cb_up[x - 1u]));
            int16x8_t pu_d = vdupq_n_s16(static_cast<int16_t>(ucL3 + cb_dn[x - 1u]));
            int16x8_t pv_u = vdupq_n_s16(static_cast<int16_t>(vcL3 + cr_up[x - 1u]));
            int16x8_t pv_d = vdupq_n_s16(static_cast<int16_t>(vcL3 + cr_dn[x - 1u]));
            int16x8_t cu_u, cu_d, cv_u, cv_d;
            vsum_pair(cb_up, cb_cur, cb_dn, x, cu_u, cu_d);
            vsum_pair(cr_up, cr_cur, cr_dn, x, cv_u, cv_d);

            while (x + 8u <= simd_end && (x * 2u + 16u) <= out_w) {
                int16x8_t nu_u, nu_d, nv_u, nv_d;
                if (x + 16u <= simd_end && (x * 2u + 32u) <= out_w) {
                    vsum_pair(cb_up, cb_cur, cb_dn, x + 8u, nu_u, nu_d);
                    vsum_pair(cr_up, cr_cur, cr_dn, x + 8u, nv_u, nv_d);
                } else {
                    const int32_t ucR3 = 3 * cb_cur[x + 8u];
                    const int32_t vcR3 = 3 * cr_cur[x + 8u];
                    nu_u = vdupq_n_s16(static_cast<int16_t>(ucR3 + cb_up[x + 8u]));
                    nu_d = vdupq_n_s16(static_cast<int16_t>(ucR3 + cb_dn[x + 8u]));
                    nv_u = vdupq_n_s16(static_cast<int16_t>(vcR3 + cr_up[x + 8u]));
                    nv_d = vdupq_n_s16(static_cast<int16_t>(vcR3 + cr_dn[x + 8u]));
                }
                int16x8_t cb0_lo, cb0_hi, cb1_lo, cb1_hi, cr0_lo, cr0_hi, cr1_lo, cr1_hi;
                shift8(pu_u, cu_u, nu_u, cb0_lo, cb0_hi);
                shift8(pu_d, cu_d, nu_d, cb1_lo, cb1_hi);
                shift8(pv_u, cv_u, nv_u, cr0_lo, cr0_hi);
                shift8(pv_d, cv_d, nv_d, cr1_lo, cr1_hi);

                emit_px16(x, cb0_lo, cb0_hi, cr0_lo, cr0_hi, y0, dst0);
                emit_px16(x, cb1_lo, cb1_hi, cr1_lo, cr1_hi, y1, dst1);

                pu_u = cu_u; cu_u = nu_u; pu_d = cu_d; cu_d = nu_d;
                pv_u = cv_u; cv_u = nv_u; pv_d = cv_d; cv_d = nv_d;
                x += 8u;
            }
        }
        if (x_end >= in_w && x < simd_end && in_w >= 10u && x_begin <= in_w - 9u && simd_end * 2u <= out_w) {
            const uint32_t sx = in_w - 9u;
            int16x8_t cu_u, cu_d, cv_u, cv_d;
            vsum_pair(cb_up, cb_cur, cb_dn, sx, cu_u, cu_d);
            vsum_pair(cr_up, cr_cur, cr_dn, sx, cv_u, cv_d);
            const int32_t ucL3 = 3 * cb_cur[sx - 1u], ucR3 = 3 * cb_cur[sx + 8u];
            const int32_t vcL3 = 3 * cr_cur[sx - 1u], vcR3 = 3 * cr_cur[sx + 8u];
            int16x8_t cb0_lo, cb0_hi, cb1_lo, cb1_hi, cr0_lo, cr0_hi, cr1_lo, cr1_hi;
            shift8(vdupq_n_s16(static_cast<int16_t>(ucL3 + cb_up[sx - 1u])), cu_u,
                   vdupq_n_s16(static_cast<int16_t>(ucR3 + cb_up[sx + 8u])), cb0_lo, cb0_hi);
            shift8(vdupq_n_s16(static_cast<int16_t>(ucL3 + cb_dn[sx - 1u])), cu_d,
                   vdupq_n_s16(static_cast<int16_t>(ucR3 + cb_dn[sx + 8u])), cb1_lo, cb1_hi);
            shift8(vdupq_n_s16(static_cast<int16_t>(vcL3 + cr_up[sx - 1u])), cv_u,
                   vdupq_n_s16(static_cast<int16_t>(vcR3 + cr_up[sx + 8u])), cr0_lo, cr0_hi);
            shift8(vdupq_n_s16(static_cast<int16_t>(vcL3 + cr_dn[sx - 1u])), cv_d,
                   vdupq_n_s16(static_cast<int16_t>(vcR3 + cr_dn[sx + 8u])), cr1_lo, cr1_hi);
            emit_px16(sx, cb0_lo, cb0_hi, cr0_lo, cr0_hi, y0, dst0);
            emit_px16(sx, cb1_lo, cb1_hi, cr1_lo, cr1_hi, y1, dst1);
            x = simd_end;
        }
    }

    const uint32_t tail_end = (x_end < in_w) ? x_end : in_w;
    for (; x < tail_end && (x * 2u) < out_w; ++x) {
        const uint32_t xm1 = (x == 0u) ? 0u : (x - 1u);
        const uint32_t xp1 = (x + 1u < in_w) ? (x + 1u) : (in_w - 1u);
        const uint32_t ox = x * 2u;
        const uint32_t cnt = (ox + 2u <= out_w) ? 2u : 1u;
        const size_t dst_off = static_cast<size_t>(ox) * bpp;
        auto emit_tail = [&](const int8_t* cb_nbr, const int8_t* cr_nbr, const uint8_t* y_row, uint8_t* dst_row) {
            const int32_t s_cb0 = 3 * cb_cur[x] + cb_nbr[x];
            const int32_t s_cbL = 3 * cb_cur[xm1] + cb_nbr[xm1];
            const int32_t s_cbR = 3 * cb_cur[xp1] + cb_nbr[xp1];
            const int32_t s_cr0 = 3 * cr_cur[x] + cr_nbr[x];
            const int32_t s_crL = 3 * cr_cur[xm1] + cr_nbr[xm1];
            const int32_t s_crR = 3 * cr_cur[xp1] + cr_nbr[xp1];
            int8_t cb2[2]{ static_cast<int8_t>((3 * s_cb0 + s_cbL + 8) >> 4),
                           static_cast<int8_t>((3 * s_cb0 + s_cbR + 7) >> 4) };
            int8_t cr2[2]{ static_cast<int8_t>((3 * s_cr0 + s_crL + 8) >> 4),
                           static_cast<int8_t>((3 * s_cr0 + s_crR + 7) >> 4) };
            scalar::ycbcr_to_packed_row(y_row + ox, cb2, cr2, dst_row + dst_off, cnt, Fmt);
        };
        emit_tail(cb_up, cr_up, y0, dst0);
        emit_tail(cb_dn, cr_dn, y1, dst1);
    }
}

void fused_h2v2_fancy_pair_range_neon(const uint8_t* y0, const uint8_t* y1,
                                      const int8_t* cb_up, const int8_t* cb_cur, const int8_t* cb_dn,
                                      const int8_t* cr_up, const int8_t* cr_cur, const int8_t* cr_dn,
                                      uint8_t* dst0, uint8_t* dst1,
                                      uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                      uint32_t x_begin, uint32_t x_end) noexcept {
    if (in_w == 0u || out_w == 0u || x_begin >= x_end) return;
    if (fmt == PixelFormat::Gray8) {
        const uint32_t px_b = x_begin * 2u;
        const uint32_t raw_e = x_end * 2u;
        const uint32_t px_e = (raw_e < out_w) ? raw_e : out_w;
        if (px_b < px_e) {
            std::memcpy(dst0 + px_b, y0 + px_b, px_e - px_b);
            std::memcpy(dst1 + px_b, y1 + px_b, px_e - px_b);
        }
        return;
    }
    switch (fmt) {
        case PixelFormat::RGB24:  fused_h2v2_fancy_pair_range_neon_fmt<PixelFormat::RGB24> (y0, y1, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, dst0, dst1, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGR24:  fused_h2v2_fancy_pair_range_neon_fmt<PixelFormat::BGR24> (y0, y1, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, dst0, dst1, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::RGBA32: fused_h2v2_fancy_pair_range_neon_fmt<PixelFormat::RGBA32>(y0, y1, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, dst0, dst1, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGRA32: fused_h2v2_fancy_pair_range_neon_fmt<PixelFormat::BGRA32>(y0, y1, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, dst0, dst1, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::Gray8:
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
        case PixelFormat::NV21: case PixelFormat::CMYK32:
        case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <PixelFormat Fmt>
LJ_NOINLINE void fused_h2v1_fancy_range_neon_fmt(const uint8_t* LJ_RESTRICT y,
                                                 const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                                                 uint8_t* LJ_RESTRICT dst, uint32_t in_w, uint32_t out_w,
                                                 uint32_t x_begin, uint32_t x_end) noexcept {
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    uint32_t x = x_begin;
    if (in_w >= 2u && out_w >= 2u) {
        if (x_begin == 0u) {
            int8_t cb2[2]{ cb_cur[0], static_cast<int8_t>((3 * cb_cur[0] + cb_cur[1] + 2) >> 2) };
            int8_t cr2[2]{ cr_cur[0], static_cast<int8_t>((3 * cr_cur[0] + cr_cur[1] + 2) >> 2) };
            scalar::ycbcr_to_packed_row(y, cb2, cr2, dst, 2, Fmt);
            x = 1u;
        }
        const uint32_t simd_end = (x_end < in_w) ? x_end : (in_w - 1u);
        const int16x8_t c1 = vdupq_n_s16(1);
        const int16x8_t c2 = vdupq_n_s16(2);
        auto shift8 = [&](int16x8_t s_prev, int16x8_t s_cur, int16x8_t s_next,
                          int16x8_t& out_lo, int16x8_t& out_hi) noexcept {
            const int16x8_t m1   = vextq_s16(s_prev, s_cur, 7);
            const int16x8_t p1   = vextq_s16(s_cur, s_next, 1);
            const int16x8_t c0x3 = vaddq_s16(s_cur, vshlq_n_s16(s_cur, 1));
            const int16x8_t even = vshrq_n_s16(vaddq_s16(vaddq_s16(c0x3, m1), c1), 2);
            const int16x8_t odd  = vshrq_n_s16(vaddq_s16(vaddq_s16(c0x3, p1), c2), 2);
            out_lo = vzip1q_s16(even, odd);
            out_hi = vzip2q_s16(even, odd);
        };
        auto emit_px16 = [&](uint32_t pos, int16x8_t cb_lo, int16x8_t cb_hi,
                             int16x8_t cr_lo, int16x8_t cr_hi) noexcept {
            const uint32_t ox = pos * 2u;
            const uint8x16_t y8 = vld1q_u8(y + ox);
            const int16x8_t y_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(y8)));
            const int16x8_t y_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(y8)));
            int16x8_t r_lo, g_lo, b_lo, r_hi, g_hi, b_hi;
            ycbcr8_s16_to_rgb8_s16_neon(y_lo, cb_lo, cr_lo, r_lo, g_lo, b_lo);
            ycbcr8_s16_to_rgb8_s16_neon(y_hi, cb_hi, cr_hi, r_hi, g_hi, b_hi);
            store_16px_packed_neon<Fmt>(r_lo, r_hi, g_lo, g_hi, b_lo, b_hi, dst + static_cast<size_t>(ox) * bpp);
        };
        if (x + 8u <= simd_end && (x * 2u + 16u) <= out_w) {
            int16x8_t s_prev_u = vdupq_n_s16(cb_cur[x - 1u]);
            int16x8_t s_prev_v = vdupq_n_s16(cr_cur[x - 1u]);
            int16x8_t s_cur_u  = vmovl_s8(vld1_s8(cb_cur + x));
            int16x8_t s_cur_v  = vmovl_s8(vld1_s8(cr_cur + x));
            while (x + 8u <= simd_end && (x * 2u + 16u) <= out_w) {
                const bool has_next = (x + 16u <= simd_end && (x * 2u + 32u) <= out_w);
                const int16x8_t s_next_u = has_next ? vmovl_s8(vld1_s8(cb_cur + x + 8u)) : vdupq_n_s16(cb_cur[x + 8u]);
                const int16x8_t s_next_v = has_next ? vmovl_s8(vld1_s8(cr_cur + x + 8u)) : vdupq_n_s16(cr_cur[x + 8u]);
                int16x8_t cb_lo, cb_hi, cr_lo, cr_hi;
                shift8(s_prev_u, s_cur_u, s_next_u, cb_lo, cb_hi);
                shift8(s_prev_v, s_cur_v, s_next_v, cr_lo, cr_hi);
                emit_px16(x, cb_lo, cb_hi, cr_lo, cr_hi);
                s_prev_u = s_cur_u; s_cur_u = s_next_u;
                s_prev_v = s_cur_v; s_cur_v = s_next_v;
                x += 8u;
            }
        }
        if (x_end >= in_w && x < simd_end && in_w >= 10u && x_begin <= in_w - 9u && simd_end * 2u <= out_w) {
            const uint32_t sx = in_w - 9u;
            int16x8_t cb_lo, cb_hi, cr_lo, cr_hi;
            shift8(vdupq_n_s16(cb_cur[sx - 1u]), vmovl_s8(vld1_s8(cb_cur + sx)), vdupq_n_s16(cb_cur[sx + 8u]), cb_lo, cb_hi);
            shift8(vdupq_n_s16(cr_cur[sx - 1u]), vmovl_s8(vld1_s8(cr_cur + sx)), vdupq_n_s16(cr_cur[sx + 8u]), cr_lo, cr_hi);
            emit_px16(sx, cb_lo, cb_hi, cr_lo, cr_hi);
            x = simd_end;
        }
    }
    const uint32_t tail_end = (x_end < in_w) ? x_end : in_w;
    for (; x < tail_end && (x * 2u) < out_w; ++x) {
        const uint32_t xm1 = (x == 0u) ? 0u : (x - 1u);
        const uint32_t xp1 = (x + 1u < in_w) ? (x + 1u) : (in_w - 1u);
        int8_t cb2[2]{
            (x == 0u) ? cb_cur[0] : static_cast<int8_t>((3 * cb_cur[x] + cb_cur[xm1] + 1) >> 2),
            (x + 1u >= in_w) ? cb_cur[x] : static_cast<int8_t>((3 * cb_cur[x] + cb_cur[xp1] + 2) >> 2)
        };
        int8_t cr2[2]{
            (x == 0u) ? cr_cur[0] : static_cast<int8_t>((3 * cr_cur[x] + cr_cur[xm1] + 1) >> 2),
            (x + 1u >= in_w) ? cr_cur[x] : static_cast<int8_t>((3 * cr_cur[x] + cr_cur[xp1] + 2) >> 2)
        };
        const uint32_t ox = x * 2u;
        const uint32_t cnt = (ox + 2u <= out_w) ? 2u : 1u;
        scalar::ycbcr_to_packed_row(y + ox, cb2, cr2, dst + static_cast<size_t>(ox) * bpp, cnt, Fmt);
    }
}

void fused_h2v1_fancy_range_neon(const uint8_t* y, const int8_t* cb_cur, const int8_t* cr_cur,
                                 uint8_t* dst, uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                 uint32_t x_begin, uint32_t x_end) noexcept {
    if (in_w == 0u || out_w == 0u || x_begin >= x_end) return;
    if (fmt == PixelFormat::Gray8) {
        const uint32_t px_b = x_begin * 2u;
        const uint32_t raw_e = x_end * 2u;
        const uint32_t px_e = (raw_e < out_w) ? raw_e : out_w;
        if (px_b < px_e) std::memcpy(dst + px_b, y + px_b, px_e - px_b);
        return;
    }
    switch (fmt) {
        case PixelFormat::RGB24:  fused_h2v1_fancy_range_neon_fmt<PixelFormat::RGB24> (y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGR24:  fused_h2v1_fancy_range_neon_fmt<PixelFormat::BGR24> (y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::RGBA32: fused_h2v1_fancy_range_neon_fmt<PixelFormat::RGBA32>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGRA32: fused_h2v1_fancy_range_neon_fmt<PixelFormat::BGRA32>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::Gray8:
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
        case PixelFormat::NV21: case PixelFormat::CMYK32:
        case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <PixelFormat Fmt>
LJ_NOINLINE void fused_h2_box_range_neon_fmt(const uint8_t* LJ_RESTRICT y,
                                             const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                                             uint8_t* LJ_RESTRICT dst, uint32_t in_w, uint32_t out_w,
                                             uint32_t x_begin, uint32_t x_end) noexcept {
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    const uint32_t lim = (x_end < in_w) ? x_end : in_w;
    uint32_t x = x_begin;
    while (x + 8u <= lim && (x * 2u + 16u) <= out_w) {
        const int16x8_t cb = vmovl_s8(vld1_s8(cb_cur + x));
        const int16x8_t cr = vmovl_s8(vld1_s8(cr_cur + x));
        const uint32_t ox = x * 2u;
        const uint8x16_t y8 = vld1q_u8(y + ox);
        const int16x8_t y_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(y8)));
        const int16x8_t y_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(y8)));
        // Both pixels in a box pair share the same rounded chroma contributions.
        int16x8_t dr, dg, db;
        ycbcr8_chroma_deltas_neon(cb, cr, dr, dg, db);
        store_16px_packed_neon<Fmt>(vaddq_s16(y_lo, vzip1q_s16(dr, dr)), vaddq_s16(y_hi, vzip2q_s16(dr, dr)),
                                    vaddq_s16(y_lo, vzip1q_s16(dg, dg)), vaddq_s16(y_hi, vzip2q_s16(dg, dg)),
                                    vaddq_s16(y_lo, vzip1q_s16(db, db)), vaddq_s16(y_hi, vzip2q_s16(db, db)),
                                    dst + static_cast<size_t>(ox) * bpp);
        x += 8u;
    }
    for (; x < lim && (x * 2u) < out_w; ++x) {
        int8_t cb2[2]{ cb_cur[x], cb_cur[x] };
        int8_t cr2[2]{ cr_cur[x], cr_cur[x] };
        const uint32_t ox = x * 2u;
        const uint32_t cnt = (ox + 2u <= out_w) ? 2u : 1u;
        scalar::ycbcr_to_packed_row(y + ox, cb2, cr2, dst + static_cast<size_t>(ox) * bpp, cnt, Fmt);
    }
}

void fused_h2_box_range_neon(const uint8_t* y, const int8_t* cb_cur, const int8_t* cr_cur,
                             uint8_t* dst, uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                             uint32_t x_begin, uint32_t x_end) noexcept {
    if (in_w == 0u || out_w == 0u || x_begin >= x_end) return;
    if (fmt == PixelFormat::Gray8) {
        const uint32_t px_b = x_begin * 2u;
        const uint32_t raw_e = x_end * 2u;
        const uint32_t px_e = (raw_e < out_w) ? raw_e : out_w;
        if (px_b < px_e) std::memcpy(dst + px_b, y + px_b, px_e - px_b);
        return;
    }
    switch (fmt) {
        case PixelFormat::RGB24:  fused_h2_box_range_neon_fmt<PixelFormat::RGB24> (y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGR24:  fused_h2_box_range_neon_fmt<PixelFormat::BGR24> (y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::RGBA32: fused_h2_box_range_neon_fmt<PixelFormat::RGBA32>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGRA32: fused_h2_box_range_neon_fmt<PixelFormat::BGRA32>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::Gray8:
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
        case PixelFormat::NV21: case PixelFormat::CMYK32:
        case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <PixelFormat Fmt>
LJ_NOINLINE void fused_h2v2_box_pair_range_neon_fmt(const uint8_t* LJ_RESTRICT y0, const uint8_t* LJ_RESTRICT y1,
                                                    const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                                                    uint8_t* LJ_RESTRICT dst0, uint8_t* LJ_RESTRICT dst1,
                                                    uint32_t in_w, uint32_t out_w,
                                                    uint32_t x_begin, uint32_t x_end) noexcept {
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    const uint32_t lim = (x_end < in_w) ? x_end : in_w;
    uint32_t x = x_begin;
    while (x + 8u <= lim && (x * 2u + 16u) <= out_w) {
        const int16x8_t cb = vmovl_s8(vld1_s8(cb_cur + x));
        const int16x8_t cr = vmovl_s8(vld1_s8(cr_cur + x));
        int16x8_t dr, dg, db;
        ycbcr8_chroma_deltas_neon(cb, cr, dr, dg, db);
        const int16x8_t dr0 = vzip1q_s16(dr, dr), dr1 = vzip2q_s16(dr, dr);
        const int16x8_t dg0 = vzip1q_s16(dg, dg), dg1 = vzip2q_s16(dg, dg);
        const int16x8_t db0 = vzip1q_s16(db, db), db1 = vzip2q_s16(db, db);
        const uint32_t ox = x * 2u;
        const size_t dst_off = static_cast<size_t>(ox) * bpp;
        auto emit_row = [&](const uint8_t* y_row, uint8_t* dst_row) noexcept {
            const uint8x16_t y8 = vld1q_u8(y_row + ox);
            const int16x8_t y_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(y8)));
            const int16x8_t y_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(y8)));
            store_16px_packed_neon<Fmt>(vaddq_s16(y_lo, dr0), vaddq_s16(y_hi, dr1),
                                        vaddq_s16(y_lo, dg0), vaddq_s16(y_hi, dg1),
                                        vaddq_s16(y_lo, db0), vaddq_s16(y_hi, db1),
                                        dst_row + dst_off);
        };
        emit_row(y0, dst0);
        emit_row(y1, dst1);
        x += 8u;
    }
    for (; x < lim && (x * 2u) < out_w; ++x) {
        int8_t cb2[2]{ cb_cur[x], cb_cur[x] };
        int8_t cr2[2]{ cr_cur[x], cr_cur[x] };
        const uint32_t ox = x * 2u;
        const uint32_t cnt = (ox + 2u <= out_w) ? 2u : 1u;
        const size_t dst_off = static_cast<size_t>(ox) * bpp;
        scalar::ycbcr_to_packed_row(y0 + ox, cb2, cr2, dst0 + dst_off, cnt, Fmt);
        scalar::ycbcr_to_packed_row(y1 + ox, cb2, cr2, dst1 + dst_off, cnt, Fmt);
    }
}

void fused_h2v2_box_pair_range_neon(const uint8_t* y0, const uint8_t* y1,
                                    const int8_t* cb_cur, const int8_t* cr_cur,
                                    uint8_t* dst0, uint8_t* dst1,
                                    uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                    uint32_t x_begin, uint32_t x_end) noexcept {
    if (in_w == 0u || out_w == 0u || x_begin >= x_end) return;
    if (fmt == PixelFormat::Gray8) {
        const uint32_t px_b = x_begin * 2u;
        const uint32_t raw_e = x_end * 2u;
        const uint32_t px_e = (raw_e < out_w) ? raw_e : out_w;
        if (px_b < px_e) {
            std::memcpy(dst0 + px_b, y0 + px_b, px_e - px_b);
            std::memcpy(dst1 + px_b, y1 + px_b, px_e - px_b);
        }
        return;
    }
    switch (fmt) {
        case PixelFormat::RGB24:  fused_h2v2_box_pair_range_neon_fmt<PixelFormat::RGB24> (y0, y1, cb_cur, cr_cur, dst0, dst1, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGR24:  fused_h2v2_box_pair_range_neon_fmt<PixelFormat::BGR24> (y0, y1, cb_cur, cr_cur, dst0, dst1, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::RGBA32: fused_h2v2_box_pair_range_neon_fmt<PixelFormat::RGBA32>(y0, y1, cb_cur, cr_cur, dst0, dst1, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGRA32: fused_h2v2_box_pair_range_neon_fmt<PixelFormat::BGRA32>(y0, y1, cb_cur, cr_cur, dst0, dst1, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::Gray8:
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
        case PixelFormat::NV21: case PixelFormat::CMYK32:
        case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <PixelFormat Fmt>
LJ_NOINLINE void ycbcr_444_range_neon_fmt(const uint8_t* LJ_RESTRICT y,
                                          const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                                          uint8_t* LJ_RESTRICT dst, uint32_t lim, uint32_t x_begin) noexcept {
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    uint32_t x = x_begin;
    while (x + 16u <= lim) {
        const uint8x16_t y8  = vld1q_u8(y + x);
        const int8x16_t  cb8 = vld1q_s8(cb_cur + x);
        const int8x16_t  cr8 = vld1q_s8(cr_cur + x);
        const int16x8_t y_lo  = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(y8)));
        const int16x8_t y_hi  = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(y8)));
        const int16x8_t cb_lo = vmovl_s8(vget_low_s8(cb8));
        const int16x8_t cb_hi = vmovl_s8(vget_high_s8(cb8));
        const int16x8_t cr_lo = vmovl_s8(vget_low_s8(cr8));
        const int16x8_t cr_hi = vmovl_s8(vget_high_s8(cr8));
        int16x8_t r_lo, g_lo, b_lo, r_hi, g_hi, b_hi;
        ycbcr8_s16_to_rgb8_s16_neon(y_lo, cb_lo, cr_lo, r_lo, g_lo, b_lo);
        ycbcr8_s16_to_rgb8_s16_neon(y_hi, cb_hi, cr_hi, r_hi, g_hi, b_hi);
        store_16px_packed_neon<Fmt>(r_lo, r_hi, g_lo, g_hi, b_lo, b_hi, dst + static_cast<size_t>(x) * bpp);
        x += 16u;
    }
    if (x < lim) {
        scalar::ycbcr_to_packed_row(y + x, cb_cur + x, cr_cur + x,
                                    dst + static_cast<size_t>(x) * bpp, lim - x, Fmt);
    }
}

void ycbcr_444_range_neon(const uint8_t* y, const int8_t* cb_cur, const int8_t* cr_cur,
                          uint8_t* dst, uint32_t out_w, PixelFormat fmt,
                          uint32_t x_begin, uint32_t x_end) noexcept {
    const uint32_t lim = (x_end < out_w) ? x_end : out_w;
    if (x_begin >= lim) return;
    if (fmt == PixelFormat::Gray8) {
        std::memcpy(dst + x_begin, y + x_begin, lim - x_begin);
        return;
    }
    switch (fmt) {
        case PixelFormat::RGB24:  ycbcr_444_range_neon_fmt<PixelFormat::RGB24> (y, cb_cur, cr_cur, dst, lim, x_begin); return;
        case PixelFormat::BGR24:  ycbcr_444_range_neon_fmt<PixelFormat::BGR24> (y, cb_cur, cr_cur, dst, lim, x_begin); return;
        case PixelFormat::RGBA32: ycbcr_444_range_neon_fmt<PixelFormat::RGBA32>(y, cb_cur, cr_cur, dst, lim, x_begin); return;
        case PixelFormat::BGRA32: ycbcr_444_range_neon_fmt<PixelFormat::BGRA32>(y, cb_cur, cr_cur, dst, lim, x_begin); return;
        case PixelFormat::Gray8:
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
        case PixelFormat::NV21: case PixelFormat::CMYK32:
        case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <PixelFormat Fmt>
LJ_NOINLINE void gray_to_packed_range_neon_fmt(const uint8_t* LJ_RESTRICT y, uint8_t* LJ_RESTRICT dst,
                                               uint32_t lim, uint32_t x_begin) noexcept {
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    uint32_t x = x_begin;
    if constexpr (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) {
        while (x + 16u <= lim) {
            const uint8x16_t y8 = vld1q_u8(y + x);
            uint8x16x3_t p{ {y8, y8, y8} };
            vst3q_u8(dst + static_cast<size_t>(x) * 3u, p);
            x += 16u;
        }
    } else if constexpr (Fmt == PixelFormat::RGBA32 || Fmt == PixelFormat::BGRA32) {
        const uint8x16_t a = vdupq_n_u8(0xFFu);
        while (x + 16u <= lim) {
            const uint8x16_t y8 = vld1q_u8(y + x);
            uint8x16x4_t p{ {y8, y8, y8, a} };
            vst4q_u8(dst + static_cast<size_t>(x) * 4u, p);
            x += 16u;
        }
    }
    if (x < lim) {
        scalar::gray_to_packed_row(y + x, dst + static_cast<size_t>(x) * bpp, lim - x, Fmt);
    }
}

void gray_to_packed_range_neon(const uint8_t* y, uint8_t* dst, uint32_t out_w, PixelFormat fmt,
                               uint32_t x_begin, uint32_t x_end) noexcept {
    const uint32_t lim = (x_end < out_w) ? x_end : out_w;
    if (x_begin >= lim) return;
    if (fmt == PixelFormat::Gray8) {
        std::memcpy(dst + x_begin, y + x_begin, lim - x_begin);
        return;
    }
    switch (fmt) {
        case PixelFormat::RGB24:  gray_to_packed_range_neon_fmt<PixelFormat::RGB24> (y, dst, lim, x_begin); return;
        case PixelFormat::BGR24:  gray_to_packed_range_neon_fmt<PixelFormat::BGR24> (y, dst, lim, x_begin); return;
        case PixelFormat::RGBA32: gray_to_packed_range_neon_fmt<PixelFormat::RGBA32>(y, dst, lim, x_begin); return;
        case PixelFormat::BGRA32: gray_to_packed_range_neon_fmt<PixelFormat::BGRA32>(y, dst, lim, x_begin); return;
        case PixelFormat::Gray8:
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
        case PixelFormat::NV21: case PixelFormat::CMYK32:
        case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

static inline void emit_planar_y_row(const uint8_t* LJ_RESTRICT src, uint8_t* LJ_RESTRICT dst,
                                     uint32_t width, bool use_nt) noexcept {
    detail::copy_bytes_streaming(dst, src, width, use_nt);
}

static inline void emit_planar_c_row(const int8_t* LJ_RESTRICT src, uint8_t* LJ_RESTRICT dst,
                                     uint32_t width, bool use_nt) noexcept {
    // Signed IDCT samples are already saturated. Flipping the sign bit restores the unsigned sample.
    const auto* bytes = reinterpret_cast<const uint8_t*>(src);
    uint32_t x = 0;
    const uint8x16_t sign = vdupq_n_u8(0x80u);
#if defined(__clang__)
    if (use_nt && width >= 64u) {
        const uint32_t mis = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst) & 15u);
        const uint32_t pre = (16u - mis) & 15u;
        for (; x < pre; ++x) dst[x] = static_cast<uint8_t>(bytes[x] ^ 0x80u);
        for (; width - x >= 64u; x += 64u) {
            __builtin_nontemporal_store(veorq_u8(vld1q_u8(bytes + x),      sign), reinterpret_cast<uint8x16_t*>(dst + x));
            __builtin_nontemporal_store(veorq_u8(vld1q_u8(bytes + x + 16), sign), reinterpret_cast<uint8x16_t*>(dst + x + 16));
            __builtin_nontemporal_store(veorq_u8(vld1q_u8(bytes + x + 32), sign), reinterpret_cast<uint8x16_t*>(dst + x + 32));
            __builtin_nontemporal_store(veorq_u8(vld1q_u8(bytes + x + 48), sign), reinterpret_cast<uint8x16_t*>(dst + x + 48));
        }
        for (; width - x >= 16u; x += 16u) {
            __builtin_nontemporal_store(veorq_u8(vld1q_u8(bytes + x), sign), reinterpret_cast<uint8x16_t*>(dst + x));
        }
        for (; x < width; ++x) dst[x] = static_cast<uint8_t>(bytes[x] ^ 0x80u);
        return;
    }
#else
    (void)use_nt;
#endif
    for (; width - x >= 64u; x += 64u) {
        vst1q_u8(dst + x,      veorq_u8(vld1q_u8(bytes + x),      sign));
        vst1q_u8(dst + x + 16, veorq_u8(vld1q_u8(bytes + x + 16), sign));
        vst1q_u8(dst + x + 32, veorq_u8(vld1q_u8(bytes + x + 32), sign));
        vst1q_u8(dst + x + 48, veorq_u8(vld1q_u8(bytes + x + 48), sign));
    }
    for (; width - x >= 16u; x += 16u) {
        vst1q_u8(dst + x, veorq_u8(vld1q_u8(bytes + x), sign));
    }
    for (; x < width; ++x) dst[x] = static_cast<uint8_t>(bytes[x] ^ 0x80u);
}

struct NeonTraits : common::four_lane::DcRows, common::SimdRowOps, common::IfastFourLaneOps {
    static constexpr auto planar_y_row = emit_planar_y_row;
    static constexpr auto planar_c_row = emit_planar_c_row;
    static void cpu_relax() noexcept {
#if defined(_MSC_VER)
        __yield();
#else
        __asm__ __volatile__("yield" ::: "memory");
#endif
    }
    static void planar_fence() noexcept {
#if defined(__clang__)
        __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
    }
    static void nt_fence() noexcept {
#if defined(__clang__)
        __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
    }

    static constexpr BackendId kBackendId = BackendId::Neon;
    static constexpr bool kSupportsDirect444 = true;
    static constexpr bool kHasReduced2Blocks = true;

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
            case PixelFormat::RGB24:  idct_444_direct_packed_neon_fmt<PixelFormat::RGB24> (blocks, sparsities, qy, qcb, qcr, dst, dst_stride); return;
            case PixelFormat::BGR24:  idct_444_direct_packed_neon_fmt<PixelFormat::BGR24> (blocks, sparsities, qy, qcb, qcr, dst, dst_stride); return;
            case PixelFormat::RGBA32: idct_444_direct_packed_neon_fmt<PixelFormat::RGBA32>(blocks, sparsities, qy, qcb, qcr, dst, dst_stride); return;
            case PixelFormat::BGRA32: idct_444_direct_packed_neon_fmt<PixelFormat::BGRA32>(blocks, sparsities, qy, qcb, qcr, dst, dst_stride); return;
            case PixelFormat::Gray8:
            case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32:
            case PixelFormat::RGB48: case PixelFormat::Gray16: return;
        }
    }

    static void unstuff(UnstuffState& st, uint8_t* dst, size_t cap, size_t& out) noexcept {
        unstuff_chunk_neon(st, dst, cap, out);
    }
    LJ_FORCE_INLINE static void zero_block64(int16_t* p) noexcept {
        zero_block64_neon(p);
    }
    LJ_FORCE_INLINE static void init_block64_dc(int16_t* p, int16_t dc) noexcept {
        init_block64_dc_neon(p, dc);
    }
    static void idct_1block_u8(const int16_t* c, const QuantTableData& q, uint8_t* out, size_t stride, BlockSparsity sp) noexcept {
        idct_1block_neon_impl<uint8_t, false>(c, q, out, stride, sp);
    }
    static void idct_1block_i8(const int16_t* c, const QuantTableData& q, int8_t* out, size_t stride, BlockSparsity sp) noexcept {
        idct_1block_neon_impl<int8_t, true>(c, q, out, stride, sp);
    }
    template <unsigned Size, typename T>
    static void reduced(const int16_t* c, const QuantTableData& q, T* out, size_t stride, BlockSparsity sp) noexcept {
        if constexpr (Size == 8) {
            if constexpr (std::is_signed_v<T>) idct_1block_i8(c, q, out, stride, sp);
            else idct_1block_u8(c, q, out, stride, sp);
        } else if constexpr (Size == 4) {
            idct_4x4_neon_impl<T, std::is_signed_v<T>>(c, q, out, stride, sp);
        } else if constexpr (Size == 2) {
            idct_2x2_neon_impl<T, std::is_signed_v<T>>(c, q, out, stride, sp);
        } else {
            common::four_lane::transform<Size>(c, q, out, stride, sp);
        }
    }
    template <unsigned Size, typename T>
    static void reduced_2blocks(const int16_t* c0, const int16_t* c1, const QuantTableData& q,
                                T* out, size_t stride, BlockSparsity sp0, BlockSparsity sp1) noexcept {
        if constexpr (Size == 8) {
            if constexpr (std::is_signed_v<T>) idct_2blocks_i8(c0, c1, q, q, out, out + 8, stride, sp0, sp1);
            else idct_2blocks_u8(c0, c1, q, q, out, out + 8, stride, sp0, sp1);
        } else if constexpr (Size == 4) {
            idct_4x4_2blocks_neon_impl<T, std::is_signed_v<T>>(c0, c1, q, out, stride, sp0, sp1);
        } else if constexpr (Size == 2) {
            idct_2x2_2blocks_neon_impl<T, std::is_signed_v<T>>(c0, c1, q, out, stride, sp0, sp1);
        }
    }
    static void idct_2blocks_u8(const int16_t* cA, const int16_t* cB, const QuantTableData& qA, const QuantTableData& qB,
                                uint8_t* outA, uint8_t* outB, size_t stride, BlockSparsity spA, BlockSparsity spB) noexcept {
        if (outB == outA + 8) {
            idct_2blocks_neon_impl<uint8_t, false, true>(cA, cB, qA, qB, outA, nullptr, stride, spA, spB);
        } else {
            idct_2blocks_neon_impl<uint8_t, false, false>(cA, cB, qA, qB, outA, outB, stride, spA, spB);
        }
    }
    static void idct_2blocks_i8(const int16_t* cA, const int16_t* cB, const QuantTableData& qA, const QuantTableData& qB,
                                int8_t* outA, int8_t* outB, size_t stride, BlockSparsity spA, BlockSparsity spB) noexcept {
        if (outB == outA + 8) {
            idct_2blocks_neon_impl<int8_t, true, true>(cA, cB, qA, qB, outA, nullptr, stride, spA, spB);
        } else {
            idct_2blocks_neon_impl<int8_t, true, false>(cA, cB, qA, qB, outA, outB, stride, spA, spB);
        }
    }
    template <typename SampleT, bool SignedCentered>
    static void buffered_idct_row(const int16_t* block, uint32_t count, const QuantTableData& quant,
                                  SampleT* out, size_t stride) noexcept {
        while (count >= 2u) {
            const BlockSparsity s0 = classify_block_neon(block);
            const BlockSparsity s1 = classify_block_neon(block + 64);
            idct_2blocks_neon_impl<SampleT, SignedCentered, true>(
                block, block + 64, quant, quant, out, nullptr, stride, s0, s1);
            count -= 2u;
            block += 128;
            out += 16;
        }
        if (count) {
            idct_1block_neon_impl<SampleT, SignedCentered>(block, quant, out, stride, classify_block_neon(block));
        }
    }
    static constexpr auto idct_row_u8 = buffered_idct_row<uint8_t, false>;
    static constexpr auto idct_row_i8 = buffered_idct_row<int8_t, true>;
    LJ_NOINLINE static void idct_420_batch(const int16_t* LJ_RESTRICT blocks,
                                           const BlockSparsity* LJ_RESTRICT sparsities,
                                           const QuantTableData& qy,
                                           const QuantTableData& qcb,
                                           const QuantTableData& qcr,
                                           uint8_t* LJ_RESTRICT y_out, int8_t* LJ_RESTRICT cb_out,
                                           int8_t* LJ_RESTRICT cr_out, uint32_t y_stride,
                                           uint32_t c_stride, uint32_t num_mcus) noexcept {
        uint32_t m = 0;
        while (m + 2u <= num_mcus) {
            for (uint32_t k = 0; k < 2u; ++k) {
                const uint32_t mk = m + k;
                const int16_t* mb = blocks + static_cast<size_t>(mk) * 6u * 64u;
                const BlockSparsity* msp = sparsities + static_cast<size_t>(mk) * 6u;
                uint8_t* yt = y_out + static_cast<size_t>(mk) * 16u;
                uint8_t* yb = yt + static_cast<size_t>(8u) * y_stride;
                idct_adjacent_y_blocks(mb, qy, msp, yt, y_stride);
                idct_adjacent_y_blocks(mb + 2 * 64, qy, msp + 2, yb, y_stride);
            }
            const int16_t* b0 = blocks + static_cast<size_t>(m) * 6u * 64u;
            const int16_t* b1 = b0 + 6u * 64u;
            const BlockSparsity* s0 = sparsities + static_cast<size_t>(m) * 6u;
            const BlockSparsity* s1 = s0 + 6u;
            idct_2blocks_neon_impl<int8_t, true, true>(
                b0 + 4 * 64, b1 + 4 * 64, qcb, qcb, cb_out + static_cast<size_t>(m) * 8u, nullptr, c_stride, s0[4], s1[4]);
            idct_2blocks_neon_impl<int8_t, true, true>(
                b0 + 5 * 64, b1 + 5 * 64, qcr, qcr, cr_out + static_cast<size_t>(m) * 8u, nullptr, c_stride, s0[5], s1[5]);
            m += 2u;
        }
        if (m < num_mcus) {
            const int16_t* mb = blocks + static_cast<size_t>(m) * 6u * 64u;
            const BlockSparsity* msp = sparsities + static_cast<size_t>(m) * 6u;
            uint8_t* yt = y_out + static_cast<size_t>(m) * 16u;
            uint8_t* yb = yt + static_cast<size_t>(8u) * y_stride;
            idct_adjacent_y_blocks(mb, qy, msp, yt, y_stride);
            idct_adjacent_y_blocks(mb + 2 * 64, qy, msp + 2, yb, y_stride);
            idct_1block_neon_impl<int8_t, true>(mb + 4 * 64, qcb, cb_out + static_cast<size_t>(m) * 8u, c_stride, msp[4]);
            idct_1block_neon_impl<int8_t, true>(mb + 5 * 64, qcr, cr_out + static_cast<size_t>(m) * 8u, c_stride, msp[5]);
        }
    }
    LJ_NOINLINE static void idct_422_batch(const int16_t* LJ_RESTRICT blocks,
                                           const BlockSparsity* LJ_RESTRICT sparsities,
                                           const QuantTableData& qy,
                                           const QuantTableData& qcb,
                                           const QuantTableData& qcr,
                                           uint8_t* LJ_RESTRICT y_out, int8_t* LJ_RESTRICT cb_out,
                                           int8_t* LJ_RESTRICT cr_out, uint32_t y_stride,
                                           uint32_t c_stride, uint32_t num_mcus) noexcept {
        uint32_t m = 0;
        while (m + 2u <= num_mcus) {
            const int16_t* b0 = blocks + static_cast<size_t>(m) * 4u * 64u;
            const int16_t* b1 = b0 + 4u * 64u;
            const BlockSparsity* s0 = sparsities + static_cast<size_t>(m) * 4u;
            const BlockSparsity* s1 = s0 + 4u;
            idct_adjacent_y_blocks(b0, qy, s0, y_out + static_cast<size_t>(m) * 16u, y_stride);
            idct_adjacent_y_blocks(b1, qy, s1, y_out + static_cast<size_t>(m + 1u) * 16u, y_stride);
            idct_2blocks_neon_impl<int8_t, true, true>(
                b0 + 2 * 64, b1 + 2 * 64, qcb, qcb, cb_out + static_cast<size_t>(m) * 8u, nullptr, c_stride, s0[2], s1[2]);
            idct_2blocks_neon_impl<int8_t, true, true>(
                b0 + 3 * 64, b1 + 3 * 64, qcr, qcr, cr_out + static_cast<size_t>(m) * 8u, nullptr, c_stride, s0[3], s1[3]);
            m += 2u;
        }
        if (m < num_mcus) {
            const int16_t* mb = blocks + static_cast<size_t>(m) * 4u * 64u;
            const BlockSparsity* msp = sparsities + static_cast<size_t>(m) * 4u;
            uint8_t* yt = y_out + static_cast<size_t>(m) * 16u;
            idct_adjacent_y_blocks(mb, qy, msp, yt, y_stride);
            idct_1block_neon_impl<int8_t, true>(mb + 2 * 64, qcb, cb_out + static_cast<size_t>(m) * 8u, c_stride, msp[2]);
            idct_1block_neon_impl<int8_t, true>(mb + 3 * 64, qcr, cr_out + static_cast<size_t>(m) * 8u, c_stride, msp[3]);
        }
    }
    LJ_NOINLINE static void idct_444_batch(const int16_t* LJ_RESTRICT blocks,
                                           const BlockSparsity* LJ_RESTRICT sparsities,
                                           const QuantTableData& qy,
                                           const QuantTableData& qcb,
                                           const QuantTableData& qcr,
                                           uint8_t* LJ_RESTRICT y_out, int8_t* LJ_RESTRICT cb_out,
                                           int8_t* LJ_RESTRICT cr_out, uint32_t y_stride,
                                           uint32_t c_stride, uint32_t num_mcus) noexcept {
        uint32_t m = 0;
        while (m + 2u <= num_mcus) {
            const int16_t* b0 = blocks + static_cast<size_t>(m) * 3u * 64u;
            const int16_t* b1 = b0 + 3u * 64u;
            const BlockSparsity* s0 = sparsities + static_cast<size_t>(m) * 3u;
            const BlockSparsity* s1 = s0 + 3u;
            const size_t off = static_cast<size_t>(m) * 8u;
            idct_2blocks_neon_impl<uint8_t, false, true>(b0 + 0 * 64, b1 + 0 * 64, qy,  qy,  y_out  + off, nullptr, y_stride, s0[0], s1[0]);
            idct_2blocks_neon_impl<int8_t, true, true>  (b0 + 1 * 64, b1 + 1 * 64, qcb, qcb, cb_out + off, nullptr, c_stride, s0[1], s1[1]);
            idct_2blocks_neon_impl<int8_t, true, true>  (b0 + 2 * 64, b1 + 2 * 64, qcr, qcr, cr_out + off, nullptr, c_stride, s0[2], s1[2]);
            m += 2u;
        }
        if (m < num_mcus) {
            const int16_t* mb = blocks + static_cast<size_t>(m) * 3u * 64u;
            const BlockSparsity* msp = sparsities + static_cast<size_t>(m) * 3u;
            const size_t off = static_cast<size_t>(m) * 8u;
            idct_1block_neon_impl<uint8_t, false>(mb + 0 * 64, qy,  y_out  + off, y_stride, msp[0]);
            idct_1block_neon_impl<int8_t, true>  (mb + 1 * 64, qcb, cb_out + off, c_stride, msp[1]);
            idct_1block_neon_impl<int8_t, true>  (mb + 2 * 64, qcr, cr_out + off, c_stride, msp[2]);
        }
    }
    LJ_NOINLINE static void idct_gray_batch(const int16_t* LJ_RESTRICT blocks,
                                            const BlockSparsity* LJ_RESTRICT sparsities,
                                            const QuantTableData& qy,
                                            uint8_t* LJ_RESTRICT y_out, uint32_t y_stride,
                                            uint32_t num_mcus) noexcept {
        uint32_t m = 0;
        while (m + 2u <= num_mcus) {
            const int16_t* b0 = blocks + static_cast<size_t>(m) * 64u;
            idct_2blocks_neon_impl<uint8_t, false, true>(
                b0, b0 + 64u, qy, qy, y_out + static_cast<size_t>(m) * 8u, nullptr, y_stride,
                sparsities[m], sparsities[m + 1u]);
            m += 2u;
        }
        if (m < num_mcus) {
            idct_1block_neon_impl<uint8_t, false>(
                blocks + static_cast<size_t>(m) * 64u, qy,
                y_out + static_cast<size_t>(m) * 8u, y_stride, sparsities[m]);
        }
    }
    static void fused_h2v2_fancy_to_packed(const uint8_t* y, const int8_t* cb_c, const int8_t* cb_n,
                                           const int8_t* cr_c, const int8_t* cr_n,
                                           uint8_t* dst, uint32_t in_w, uint32_t out_w, PixelFormat fmt, bool /*use_nt*/ = false) noexcept {
        fused_h2v2_fancy_range_neon(y, cb_c, cb_n, cr_c, cr_n, dst, in_w, out_w, fmt, 0u, in_w);
    }
    static void fused_h2v2_fancy_range(const uint8_t* y, const int8_t* cb_c, const int8_t* cb_n,
                                       const int8_t* cr_c, const int8_t* cr_n,
                                       uint8_t* dst, uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                       uint32_t x_begin, uint32_t x_end, bool /*use_nt*/ = false) noexcept {
        fused_h2v2_fancy_range_neon(y, cb_c, cb_n, cr_c, cr_n, dst, in_w, out_w, fmt, x_begin, x_end);
    }
    static void fused_h2v2_fancy_pair_range(const uint8_t* y0, const uint8_t* y1,
                                            const int8_t* cb_up, const int8_t* cb_cur, const int8_t* cb_dn,
                                            const int8_t* cr_up, const int8_t* cr_cur, const int8_t* cr_dn,
                                            uint8_t* dst0, uint8_t* dst1,
                                            uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                            uint32_t x_begin, uint32_t x_end, bool /*use_nt*/ = false) noexcept {
        fused_h2v2_fancy_pair_range_neon(y0, y1, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, dst0, dst1, in_w, out_w, fmt, x_begin, x_end);
    }
    static void fused_h2v1_fancy_range(const uint8_t* y, const int8_t* cb_c, const int8_t* cr_c,
                                       uint8_t* dst, uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                       uint32_t x_begin, uint32_t x_end, bool /*use_nt*/ = false) noexcept {
        fused_h2v1_fancy_range_neon(y, cb_c, cr_c, dst, in_w, out_w, fmt, x_begin, x_end);
    }
    static void fused_h2_box_range(const uint8_t* y, const int8_t* cb_c, const int8_t* cr_c,
                                   uint8_t* dst, uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                   uint32_t x_begin, uint32_t x_end, bool /*use_nt*/ = false) noexcept {
        fused_h2_box_range_neon(y, cb_c, cr_c, dst, in_w, out_w, fmt, x_begin, x_end);
    }
    static void fused_h2v2_box_pair_range(const uint8_t* y0, const uint8_t* y1,
                                          const int8_t* cb_c, const int8_t* cr_c,
                                          uint8_t* dst0, uint8_t* dst1,
                                          uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                          uint32_t x_begin, uint32_t x_end, bool /*use_nt*/ = false) noexcept {
        fused_h2v2_box_pair_range_neon(y0, y1, cb_c, cr_c, dst0, dst1, in_w, out_w, fmt, x_begin, x_end);
    }
    static void ycbcr_444_range(const uint8_t* y, const int8_t* cb_c, const int8_t* cr_c,
                                uint8_t* dst, uint32_t out_w, PixelFormat fmt,
                                uint32_t x_begin, uint32_t x_end, bool /*use_nt*/ = false) noexcept {
        ycbcr_444_range_neon(y, cb_c, cr_c, dst, out_w, fmt, x_begin, x_end);
    }
    static void gray_to_packed_row(const uint8_t* y, uint8_t* dst, uint32_t out_w, PixelFormat fmt, bool /*use_nt*/ = false) noexcept {
        gray_to_packed_range_neon(y, dst, out_w, fmt, 0u, out_w);
    }
    static void gray_to_packed_range(const uint8_t* y, uint8_t* dst, uint32_t out_w, PixelFormat fmt,
                                     uint32_t x_begin, uint32_t x_end, bool /*use_nt*/ = false) noexcept {
        gray_to_packed_range_neon(y, dst, out_w, fmt, x_begin, x_end);
    }
};

} // namespace

const common::BufferedKernels& buffered_kernels_neon() noexcept {
    static constexpr auto kernels = common::buffered_kernels<NeonTraits>(common::detail::emit_scanline_strip<NeonTraits>);
    return kernels;
}

ErrorCode reconstruct_buffered_neon(const ParsedFrame& frame,
                               const ComponentCoeffs comp_coeffs[4],
                               const DecodeOptions& opt, LeasedArena& arena,
                               HostSurface& dst, IExecutor* exec) noexcept {
    return common::reconstruct_buffered(buffered_kernels_neon(), frame, comp_coeffs, opt, arena, dst, exec);
}

DecodeResult decode_single_scan_neon(std::span<const uint8_t> src,
                                     const ParsedFrame& frame,
                                     size_t entropy_start,
                                     const DecodeOptions& opt,
                                     LeasedArena& arena,
                                     HostSurface& dst,
                                     EntropyStats* stats,
                                     IExecutor* exec,
                                     CustomHuffCache* huff_cache) noexcept {
    return common::decode_single_scan_streaming<NeonTraits>(
        src, frame, entropy_start, opt, arena, dst, stats, exec, huff_cache);
}

} // namespace litejpeg::kernels::arm

#endif // __aarch64__ || _M_ARM64
