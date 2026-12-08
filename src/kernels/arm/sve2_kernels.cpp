// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "kernels/arm/sve2_kernels.hpp"
#include "kernels/x86/avx2_kernels.hpp"
#include "kernels/common/idct_four_lane.hpp"
#include "kernels/common/idct_ifast_inl.hpp"
#include "kernels/common/row_ops_inl.hpp"
#include "kernels/common/streaming_driver.hpp"

#if defined(__ARM_FEATURE_SVE2)

#include <algorithm>
#include <arm_neon.h>
#include <arm_sve.h>
#include <bit>
#include <cstring>

namespace litejpeg::kernels::arm {
namespace {

// 1. VLA SVE2 Entropy Unstuffer & Block Utilities
void unstuff_chunk_sve2(UnstuffState& st, uint8_t* dst, size_t capacity, size_t& written) noexcept {
    written = 0;
    if (st.hit_marker) return;
    const uint64_t vl = svcntb();
    const svbool_t pg = svptrue_b8();
    while (!st.prev_was_ff) {
        while (st.src_end - st.src_pos >= vl * 2u && capacity - written >= vl * 2u) {
            const uint8_t* p = st.src_base + st.src_pos;
            const svuint8_t v0 = svld1_u8(pg, p);
            const svuint8_t v1 = svld1_u8(pg, p + vl);
            const svbool_t eq0 = svcmpeq_n_u8(pg, v0, 0xFFu);
            const svbool_t eq1 = svcmpeq_n_u8(pg, v1, 0xFFu);
            if (svptest_any(pg, svorr_b_z(pg, eq0, eq1))) break;
            svst1_u8(pg, dst + written, v0);
            svst1_u8(pg, dst + written + vl, v1);
            st.src_pos += vl * 2u;
            written += vl * 2u;
        }
        if (st.src_end - st.src_pos < vl || capacity - written < vl) break;
        const uint8_t* p = st.src_base + st.src_pos;
        const svuint8_t v  = svld1_u8(pg, p);
        const svbool_t  eq = svcmpeq_n_u8(pg, v, 0xFFu);
        svst1_u8(pg, dst + written, v);
        if (!svptest_any(pg, eq)) {
            st.src_pos += vl;
            written += vl;
            continue;
        }
        const uint64_t count = svcntp_b8(pg, svbrkb_z(pg, eq));
        st.src_pos += count;
        written += count;
        if (st.src_end - st.src_pos < 2u || st.src_base[st.src_pos + 1u] != 0u) break;
        ++written;
        st.src_pos += 2u;
    }
    size_t tail = 0;
    unstuff_chunk_scalar(st, dst + written, capacity - written, tail);
    written += tail;
}

LJ_FORCE_INLINE void zero_block64_sve2(int16_t* block) noexcept {
    const uint64_t vl = svcnth();
    const svint16_t z = svdup_n_s16(0);
    for (uint64_t i = 0; i < 64u; i += vl) {
        svst1_s16(svwhilelt_b16(i, uint64_t{64}), block + i, z);
    }
}

LJ_FORCE_INLINE void init_block64_dc_sve2(int16_t* block, int16_t dc) noexcept {
    zero_block64_sve2(block);
    block[0] = dc;
}

LJ_FORCE_INLINE BlockSparsity classify_block_sve2(const int16_t* c) noexcept {
    const uint64_t vl = svcnth();
    if (vl >= 32u) {
        const svbool_t pg = svwhilelt_b16(uint64_t{0}, uint64_t{64});
        const svint16_t v0 = svld1_s16(pg, c);
        const svint16_t v1 = svld1_s16(pg, c + 32);
        const svbool_t not_dc = svwhilelt_b16(uint64_t{1}, uint64_t{32});
        const svuint16_t a0 = svreinterpret_u16_s16(svabs_s16_z(not_dc, v0));
        const svuint16_t a1 = svreinterpret_u16_s16(svabs_s16_z(svptrue_b16(), v1));
        const uint16_t max_lo = svmaxv_u16(svptrue_b16(), a0);
        const uint16_t max_hi = svmaxv_u16(svptrue_b16(), a1);
        if (max_lo == 0u && max_hi == 0u) return BlockSparsity::DcOnly;
        return (max_lo <= 127u && max_hi <= 127u) ? BlockSparsity::Full8x8 : BlockSparsity::Full8x8Wide;
    }
    const int16x8_t r0 = vld1q_s16(c +  0), r1 = vld1q_s16(c +  8);
    const int16x8_t r2 = vld1q_s16(c + 16), r3 = vld1q_s16(c + 24);
    const int16x8_t r4 = vld1q_s16(c + 32), r5 = vld1q_s16(c + 40);
    const int16x8_t r6 = vld1q_s16(c + 48), r7 = vld1q_s16(c + 56);
    const uint16x8_t u0_ac = vreinterpretq_u16_s16(vsetq_lane_s16(0, r0, 0));
    const uint16x8_t hi_or = vorrq_u16(vorrq_u16(vreinterpretq_u16_s16(r4), vreinterpretq_u16_s16(r5)),
                                       vorrq_u16(vreinterpretq_u16_s16(r6), vreinterpretq_u16_s16(r7)));
    const bool hi_zero = (vmaxvq_u16(hi_or) == 0u);
    const uint16x8_t lo_ac_or = vorrq_u16(vorrq_u16(u0_ac, vreinterpretq_u16_s16(r1)),
                                          vorrq_u16(vreinterpretq_u16_s16(r2), vreinterpretq_u16_s16(r3)));
    if (hi_zero && vmaxvq_u16(lo_ac_or) == 0u) return BlockSparsity::DcOnly;
    auto mag = [](int16x8_t v) noexcept { return vreinterpretq_u16_s16(vabsq_s16(v)); };
    uint16x8_t abs_max = vmaxq_u16(vmaxq_u16(mag(vreinterpretq_s16_u16(u0_ac)), mag(r1)),
                                   vmaxq_u16(mag(r2), mag(r3)));
    if (!hi_zero) {
        abs_max = vmaxq_u16(abs_max, vmaxq_u16(vmaxq_u16(mag(r4), mag(r5)), vmaxq_u16(mag(r6), mag(r7))));
    }
    const bool ac_i8 = (vmaxvq_u16(abs_max) <= 127u);
    if (hi_zero) {
        const uint16x8_t lo_all = vorrq_u16(vorrq_u16(vreinterpretq_u16_s16(r0), vreinterpretq_u16_s16(r1)),
                                            vorrq_u16(vreinterpretq_u16_s16(r2), vreinterpretq_u16_s16(r3)));
        if (vgetq_lane_u64(vreinterpretq_u64_u16(lo_all), 1) == 0ULL) {
            return ac_i8 ? BlockSparsity::Sparse4x4 : BlockSparsity::Sparse4x4Wide;
        }
    }
    return ac_i8 ? BlockSparsity::Full8x8 : BlockSparsity::Full8x8Wide;
}

// 2. Exact 0-LSB 8x8 ISLOW IDCT (8-lane block transform)
LJ_FORCE_INLINE void transpose_8x8_s16(int16x8_t& r0, int16x8_t& r1, int16x8_t& r2, int16x8_t& r3,
                                       int16x8_t& r4, int16x8_t& r5, int16x8_t& r6, int16x8_t& r7) noexcept {
    const int16x8_t a0 = vtrn1q_s16(r0, r1), a1 = vtrn2q_s16(r0, r1);
    const int16x8_t a2 = vtrn1q_s16(r2, r3), a3 = vtrn2q_s16(r2, r3);
    const int16x8_t a4 = vtrn1q_s16(r4, r5), a5 = vtrn2q_s16(r4, r5);
    const int16x8_t a6 = vtrn1q_s16(r6, r7), a7 = vtrn2q_s16(r6, r7);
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

template <int Shift>
LJ_FORCE_INLINE int16x8_t idct_descale_pair(int32x4_t lo, int32x4_t hi) noexcept {
    if constexpr (Shift <= 16) return vqrshrn_high_n_s32(vqrshrn_n_s32(lo, Shift), hi, Shift);
    else return vmovn_high_s32(vmovn_s32(vrshrq_n_s32(lo, Shift)), vrshrq_n_s32(hi, Shift));
}

LJ_FORCE_INLINE void idct_half_s32(int16x4_t i0, int16x4_t i1, int16x4_t i2, int16x4_t i3,
                                   int16x4_t i4, int16x4_t i5, int16x4_t i6, int16x4_t i7,
                                   int32x4_t& o0, int32x4_t& o1, int32x4_t& o2, int32x4_t& o3,
                                   int32x4_t& o4, int32x4_t& o5, int32x4_t& o6, int32x4_t& o7) noexcept {
    const int32x4_t z1   = vmull_n_s16(vadd_s16(i2, i6), 4433);
    const int32x4_t tmp2 = vmlal_n_s16(z1, i6, -15137);
    const int32x4_t tmp3 = vmlal_n_s16(z1, i2, 6270);
    const int32x4_t tmp0 = vshll_n_s16(vadd_s16(i0, i4), 13);
    const int32x4_t tmp1 = vshll_n_s16(vsub_s16(i0, i4), 13);
    const int32x4_t tmp10 = vaddq_s32(tmp0, tmp3), tmp13 = vsubq_s32(tmp0, tmp3);
    const int32x4_t tmp11 = vaddq_s32(tmp1, tmp2), tmp12 = vsubq_s32(tmp1, tmp2);

    const int16x4_t s1 = vadd_s16(i7, i1), s2 = vadd_s16(i5, i3);
    const int16x4_t s3 = vadd_s16(i7, i3), s4 = vadd_s16(i5, i1);
    const int32x4_t z5 = vmulq_n_s32(vaddl_s16(s3, s4), 9633);
    const int32x4_t zz3 = vmlal_n_s16(z5, s3, -16069), zz4 = vmlal_n_s16(z5, s4, -3196);
    const int32x4_t zz1 = vmull_n_s16(s1, -7373), zz2 = vmull_n_s16(s2, -20995);
    const int32x4_t t0 = vaddq_s32(vmlal_n_s16(zz1, i7, 2446), zz3);
    const int32x4_t t1 = vaddq_s32(vmlal_n_s16(zz2, i5, 16819), zz4);
    const int32x4_t t2 = vaddq_s32(vmlal_n_s16(zz2, i3, 25172), zz3);
    const int32x4_t t3 = vaddq_s32(vmlal_n_s16(zz1, i1, 12299), zz4);
    o0 = vaddq_s32(tmp10, t3); o7 = vsubq_s32(tmp10, t3);
    o1 = vaddq_s32(tmp11, t2); o6 = vsubq_s32(tmp11, t2);
    o2 = vaddq_s32(tmp12, t1); o5 = vsubq_s32(tmp12, t1);
    o3 = vaddq_s32(tmp13, t0); o4 = vsubq_s32(tmp13, t0);
}

template <int Shift>
LJ_FORCE_INLINE void idct_pass_8pt(int16x8_t& r0, int16x8_t& r1, int16x8_t& r2, int16x8_t& r3,
                                   int16x8_t& r4, int16x8_t& r5, int16x8_t& r6, int16x8_t& r7) noexcept {
    int32x4_t lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7;
    int32x4_t hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7;
    idct_half_s32(vget_low_s16(r0), vget_low_s16(r1), vget_low_s16(r2), vget_low_s16(r3),
                  vget_low_s16(r4), vget_low_s16(r5), vget_low_s16(r6), vget_low_s16(r7),
                  lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7);
    idct_half_s32(vget_high_s16(r0), vget_high_s16(r1), vget_high_s16(r2), vget_high_s16(r3),
                  vget_high_s16(r4), vget_high_s16(r5), vget_high_s16(r6), vget_high_s16(r7),
                  hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7);
    r0 = idct_descale_pair<Shift>(lo0, hi0); r1 = idct_descale_pair<Shift>(lo1, hi1);
    r2 = idct_descale_pair<Shift>(lo2, hi2); r3 = idct_descale_pair<Shift>(lo3, hi3);
    r4 = idct_descale_pair<Shift>(lo4, hi4); r5 = idct_descale_pair<Shift>(lo5, hi5);
    r6 = idct_descale_pair<Shift>(lo6, hi6); r7 = idct_descale_pair<Shift>(lo7, hi7);
}

template <typename SampleT, bool SignedCentered>
LJ_NOINLINE void idct_1block_sve2_core(const int16_t* c, const QuantTableData& q,
                                       SampleT* out, size_t stride, BlockSparsity sp) noexcept {
    auto fallback = [&]() noexcept {
        if constexpr (SignedCentered) scalar::idct_8x8_islow_i8(c, q.values, out, stride);
        else scalar::idct_8x8_islow_u8(c, q.values, out, stride);
    };
    int16x8_t r0, r1, r2, r3, r4, r5, r6, r7;
    if (q.ac_i8_safe && is_ac_i8_bounded(sp) &&
        static_cast<uint32_t>(static_cast<int32_t>(c[0]) + q.dc_safe_limit) <=
        static_cast<uint32_t>(q.dc_safe_limit) * 2u) {
        r0 = vmulq_s16(vld1q_s16(c +  0), vreinterpretq_s16_u16(vld1q_u16(q.values +  0)));
        r1 = vmulq_s16(vld1q_s16(c +  8), vreinterpretq_s16_u16(vld1q_u16(q.values +  8)));
        r2 = vmulq_s16(vld1q_s16(c + 16), vreinterpretq_s16_u16(vld1q_u16(q.values + 16)));
        r3 = vmulq_s16(vld1q_s16(c + 24), vreinterpretq_s16_u16(vld1q_u16(q.values + 24)));
        r4 = vmulq_s16(vld1q_s16(c + 32), vreinterpretq_s16_u16(vld1q_u16(q.values + 32)));
        r5 = vmulq_s16(vld1q_s16(c + 40), vreinterpretq_s16_u16(vld1q_u16(q.values + 40)));
        r6 = vmulq_s16(vld1q_s16(c + 48), vreinterpretq_s16_u16(vld1q_u16(q.values + 48)));
        r7 = vmulq_s16(vld1q_s16(c + 56), vreinterpretq_s16_u16(vld1q_u16(q.values + 56)));
    } else {
        auto dq_row = [&](size_t off, uint16x8_t& bits) noexcept {
            const int16x8_t  cr = vld1q_s16(c + off);
            const uint16x8_t qr = vld1q_u16(q.values + off);
            const int16x8_t  dr = vcombine_s16(vqmovn_s32(vmull_s16(vget_low_s16(cr), vreinterpret_s16_u16(vget_low_u16(qr)))),
                                               vqmovn_s32(vmull_s16(vget_high_s16(cr), vreinterpret_s16_u16(vget_high_u16(qr)))));
            bits = vorrq_u16(bits, vorrq_u16(vshrq_n_u16(qr, 1), vreinterpretq_u16_s16(vabsq_s16(dr))));
            return dr;
        };
        uint16x8_t bits = vdupq_n_u16(0);
        r0 = dq_row(0, bits); r1 = dq_row(8, bits); r2 = dq_row(16, bits); r3 = dq_row(24, bits);
        r4 = dq_row(32, bits); r5 = dq_row(40, bits); r6 = dq_row(48, bits); r7 = dq_row(56, bits);
        if (vmaxvq_u16(bits) > 16383u) { fallback(); return; }
    }
    idct_pass_8pt<11>(r0, r1, r2, r3, r4, r5, r6, r7);
    auto mag = [](int16x8_t v) noexcept { return vreinterpretq_u16_s16(vabsq_s16(v)); };
    const uint16x8_t mid = vmaxq_u16(vmaxq_u16(vmaxq_u16(mag(r0), mag(r1)), vmaxq_u16(mag(r2), mag(r3))),
                                     vmaxq_u16(vmaxq_u16(mag(r4), mag(r5)), vmaxq_u16(mag(r6), mag(r7))));
    if (vmaxvq_u16(mid) > 16383u) { fallback(); return; }
    transpose_8x8_s16(r0, r1, r2, r3, r4, r5, r6, r7);
    idct_pass_8pt<18>(r0, r1, r2, r3, r4, r5, r6, r7);
    transpose_8x8_s16(r0, r1, r2, r3, r4, r5, r6, r7);

    auto pack8 = [](int16x8_t v) noexcept -> uint64_t {
        if constexpr (SignedCentered) {
            return vget_lane_u64(vreinterpret_u64_s8(vqmovn_s16(v)), 0);
        } else {
            return vget_lane_u64(vreinterpret_u64_u8(vqmovun_s16(vaddq_s16(v, vdupq_n_s16(128)))), 0);
        }
    };
    const uint64_t s0 = pack8(r0), s1 = pack8(r1), s2 = pack8(r2), s3 = pack8(r3);
    const uint64_t s4 = pack8(r4), s5 = pack8(r5), s6 = pack8(r6), s7 = pack8(r7);
    std::memcpy(out + 0 * stride, &s0, 8u); std::memcpy(out + 1 * stride, &s1, 8u);
    std::memcpy(out + 2 * stride, &s2, 8u); std::memcpy(out + 3 * stride, &s3, 8u);
    std::memcpy(out + 4 * stride, &s4, 8u); std::memcpy(out + 5 * stride, &s5, 8u);
    std::memcpy(out + 6 * stride, &s6, 8u); std::memcpy(out + 7 * stride, &s7, 8u);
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
LJ_FORCE_INLINE void idct_1block_sve2(const int16_t* c, const QuantTableData& q,
                                      SampleT* out, size_t stride, BlockSparsity sp) noexcept {
    if (sp == BlockSparsity::DcOnly) {
        const uint64_t fill = dc_only_fill_u64<SampleT>(c[0], q.values[0]);
        for (size_t r = 0; r < 8u; ++r) std::memcpy(out + r * stride, &fill, 8u);
        return;
    }
    idct_1block_sve2_core<SampleT, std::is_signed_v<SampleT>>(c, q, out, stride, sp);
}

// 3. VLA SVE2 BT.601 Color Conversion + Upsampling + Planar
LJ_FORCE_INLINE void ycbcr8_chroma_deltas_sve2(svbool_t pg16, svint16_t cb, svint16_t cr,
                                               svint16_t& out_dr, svint16_t& out_dg, svint16_t& out_db) noexcept {
    out_dr = svadd_s16_x(pg16, cr, svqrdmulh_n_s16(cr, 13172));
    out_db = svadd_s16_x(pg16, cb, svqrdmulh_n_s16(cb, 25297));
    const svint32_t half32 = svdup_n_s32(32768);
    const svint32_t g_even = svmlalb_n_s32(svmlalb_n_s32(half32, cr, 18734), cb, -22554);
    const svint32_t g_odd  = svmlalt_n_s32(svmlalt_n_s32(half32, cr, 18734), cb, -22554);
    out_dg = svsub_s16_x(pg16, svshrnt_n_s32(svshrnb_n_s32(g_even, 16), g_odd, 16), cr);
}

template <PixelFormat Fmt>
LJ_FORCE_INLINE void store_vl8_packed_sve2(svbool_t pg8, svuint8_t r, svuint8_t g, svuint8_t b, uint8_t* dst) noexcept {
    if constexpr (Fmt == PixelFormat::RGB24) {
        svst3_u8(pg8, dst, svcreate3_u8(r, g, b));
    } else if constexpr (Fmt == PixelFormat::BGR24) {
        svst3_u8(pg8, dst, svcreate3_u8(b, g, r));
    } else if constexpr (Fmt == PixelFormat::RGBA32) {
        svst4_u8(pg8, dst, svcreate4_u8(r, g, b, svdup_n_u8(0xFFu)));
    } else if constexpr (Fmt == PixelFormat::BGRA32) {
        svst4_u8(pg8, dst, svcreate4_u8(b, g, r, svdup_n_u8(0xFFu)));
    }
}

LJ_FORCE_INLINE svuint8_t pack_pair_s16_to_u8(svint16_t lo, svint16_t hi) noexcept {
    return svuzp1_u8(svqxtunb_s16(lo), svqxtunb_s16(hi));
}

LJ_FORCE_INLINE svuint8_t pack_eo_s16_to_u8(svint16_t even, svint16_t odd) noexcept {
    return svqxtunt_s16(svqxtunb_s16(even), odd);
}

template <PixelFormat Fmt>
LJ_NOINLINE void packed_gray_sve2_fmt(const uint8_t* LJ_RESTRICT y, uint8_t* LJ_RESTRICT dst,
                                      unsigned start, unsigned limit) noexcept {
    const uint64_t vl8 = svcntb();
    const uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    for (uint64_t x = start; x < limit; x += vl8) {
        const svbool_t pg8 = svwhilelt_b8(x, static_cast<uint64_t>(limit));
        const svuint8_t yv = svld1_u8(pg8, y + x);
        store_vl8_packed_sve2<Fmt>(pg8, yv, yv, yv, dst + x * bpp);
    }
}

template <PixelFormat Fmt>
LJ_NOINLINE void packed_444_sve2_fmt(const uint8_t* LJ_RESTRICT y, const int8_t* LJ_RESTRICT cb,
                                     const int8_t* LJ_RESTRICT cr, uint8_t* LJ_RESTRICT dst,
                                     unsigned start, unsigned limit) noexcept {
    const uint64_t vl16 = svcnth();
    const uint64_t vl8  = svcntb();
    const uint32_t bpp  = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    for (uint64_t x = start; x < limit; x += vl8) {
        const svbool_t pg16_0 = svwhilelt_b16(x, static_cast<uint64_t>(limit));
        const svbool_t pg16_1 = svwhilelt_b16(x + vl16, static_cast<uint64_t>(limit));
        const svint16_t y0 = svld1ub_s16(pg16_0, y + x);
        const svint16_t u0 = svld1sb_s16(pg16_0, cb + x);
        const svint16_t v0 = svld1sb_s16(pg16_0, cr + x);
        svint16_t dr0, dg0, db0;
        ycbcr8_chroma_deltas_sve2(pg16_0, u0, v0, dr0, dg0, db0);
        const svint16_t r0 = svadd_s16_x(pg16_0, y0, dr0);
        const svint16_t g0 = svadd_s16_x(pg16_0, y0, dg0);
        const svint16_t b0 = svadd_s16_x(pg16_0, y0, db0);

        svint16_t r1 = svdup_n_s16(0), g1 = r1, b1 = r1;
        if (x + vl16 < limit) {
            const svint16_t y1 = svld1ub_s16(pg16_1, y + x + vl16);
            const svint16_t u1 = svld1sb_s16(pg16_1, cb + x + vl16);
            const svint16_t v1 = svld1sb_s16(pg16_1, cr + x + vl16);
            svint16_t dr1, dg1, db1;
            ycbcr8_chroma_deltas_sve2(pg16_1, u1, v1, dr1, dg1, db1);
            r1 = svadd_s16_x(pg16_1, y1, dr1);
            g1 = svadd_s16_x(pg16_1, y1, dg1);
            b1 = svadd_s16_x(pg16_1, y1, db1);
        }
        const svbool_t pg8 = svwhilelt_b8(x, static_cast<uint64_t>(limit));
        store_vl8_packed_sve2<Fmt>(pg8, pack_pair_s16_to_u8(r0, r1), pack_pair_s16_to_u8(g0, g1),
                                   pack_pair_s16_to_u8(b0, b1), dst + x * bpp);
    }
}

enum class Sampling { Box, FancyH, FancyHV };

template <Sampling Mode>
LJ_FORCE_INLINE void packed_tail_scalar(const uint8_t* y, const int8_t* cb, const int8_t* cb_adj,
                                        const int8_t* cr, const int8_t* cr_adj, uint8_t* dst,
                                        unsigned cw, unsigned x, unsigned limit, PixelFormat fmt) noexcept {
    const uint32_t bpp = (fmt == PixelFormat::RGB24 || fmt == PixelFormat::BGR24) ? 3u : 4u;
    for (; x < limit; ++x) {
        const unsigned a = x >> 1;
        int8_t cbx, crx;
        if constexpr (Mode == Sampling::Box) {
            cbx = cb[a]; crx = cr[a];
        } else {
            const unsigned n = (x & 1u) ? (std::min)(a + 1u, cw - 1u) : (a ? a - 1u : 0u);
            if constexpr (Mode == Sampling::FancyHV) {
                const int32_t c_cb = 3 * cb[a] + cb_adj[a], n_cb = 3 * cb[n] + cb_adj[n];
                const int32_t c_cr = 3 * cr[a] + cr_adj[a], n_cr = 3 * cr[n] + cr_adj[n];
                cbx = static_cast<int8_t>((3 * c_cb + n_cb + 8 - static_cast<int32_t>(x & 1u)) >> 4);
                crx = static_cast<int8_t>((3 * c_cr + n_cr + 8 - static_cast<int32_t>(x & 1u)) >> 4);
            } else {
                cbx = static_cast<int8_t>((3 * cb[a] + cb[n] + 1 + static_cast<int32_t>(x & 1u)) >> 2);
                crx = static_cast<int8_t>((3 * cr[a] + cr[n] + 1 + static_cast<int32_t>(x & 1u)) >> 2);
            }
        }
        scalar::ycbcr_to_packed_row(y + x, &cbx, &crx, dst + static_cast<size_t>(x) * bpp, 1u, fmt);
    }
}

template <Sampling Mode, PixelFormat Fmt>
LJ_NOINLINE void packed_h2_sve2_fmt(const uint8_t* LJ_RESTRICT y, const int8_t* LJ_RESTRICT cb, const int8_t* LJ_RESTRICT cb_adj,
                                    const int8_t* LJ_RESTRICT cr, const int8_t* LJ_RESTRICT cr_adj,
                                    uint8_t* LJ_RESTRICT dst, unsigned cw, unsigned width,
                                    unsigned begin, unsigned end) noexcept {
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    const uint64_t vl16 = svcnth(), vl8 = svcntb();
    const svbool_t pg16 = svptrue_b16(), pg8 = svptrue_b8();
    const unsigned limit = std::min(width, 2u * end);
    const unsigned c_end = std::min(end, cw);
    unsigned c_x = begin;
    if (c_x * 2u >= limit) return;

    if constexpr (Mode == Sampling::Box) {
        for (; c_x + vl16 <= c_end && c_x * 2u + vl8 <= limit; c_x += static_cast<unsigned>(vl16)) {
            const svint16_t u16 = svld1sb_s16(pg16, cb + c_x);
            const svint16_t v16 = svld1sb_s16(pg16, cr + c_x);
            svint16_t dr, dg, db;
            ycbcr8_chroma_deltas_sve2(pg16, u16, v16, dr, dg, db);
            const unsigned ox = c_x * 2u;
            const svuint16_t yw = svreinterpret_u16_u8(svld1_u8(pg8, y + ox));
            const svint16_t y_ev = svreinterpret_s16_u16(svand_n_u16_x(pg16, yw, 0x00FFu));
            const svint16_t y_od = svreinterpret_s16_u16(svlsr_n_u16_x(pg16, yw, 8));
            store_vl8_packed_sve2<Fmt>(
                pg8,
                pack_eo_s16_to_u8(svadd_s16_x(pg16, y_ev, dr), svadd_s16_x(pg16, y_od, dr)),
                pack_eo_s16_to_u8(svadd_s16_x(pg16, y_ev, dg), svadd_s16_x(pg16, y_od, dg)),
                pack_eo_s16_to_u8(svadd_s16_x(pg16, y_ev, db), svadd_s16_x(pg16, y_od, db)),
                dst + static_cast<size_t>(ox) * bpp);
        }
        packed_tail_scalar<Sampling::Box>(y, cb, nullptr, cr, nullptr, dst, cw, c_x * 2u, limit, Fmt);
        return;
    }

    if (c_x < c_end && cw >= 2u && limit >= 2u) {
        if (c_x == 0u) {
            int8_t cb2[2], cr2[2];
            if constexpr (Mode == Sampling::FancyHV) {
                const int32_t sc0 = 3 * cb[0] + cb_adj[0], sc1 = 3 * cb[1] + cb_adj[1];
                const int32_t sr0 = 3 * cr[0] + cr_adj[0], sr1 = 3 * cr[1] + cr_adj[1];
                cb2[0] = static_cast<int8_t>((4 * sc0 + 8) >> 4);
                cb2[1] = static_cast<int8_t>((3 * sc0 + sc1 + 7) >> 4);
                cr2[0] = static_cast<int8_t>((4 * sr0 + 8) >> 4);
                cr2[1] = static_cast<int8_t>((3 * sr0 + sr1 + 7) >> 4);
            } else {
                cb2[0] = cb[0]; cb2[1] = static_cast<int8_t>((3 * cb[0] + cb[1] + 2) >> 2);
                cr2[0] = cr[0]; cr2[1] = static_cast<int8_t>((3 * cr[0] + cr[1] + 2) >> 2);
            }
            scalar::ycbcr_to_packed_row(y, cb2, cr2, dst, 2u, Fmt);
            c_x = 1u;
        }
        const unsigned max_simd_end = (c_end < cw) ? c_end : (cw - 1u);
        auto vsum = [&](const int8_t* p, const int8_t* adj, unsigned pos) noexcept -> svint16_t {
            const svint16_t c = svld1sb_s16(pg16, p + pos);
            if constexpr (Mode == Sampling::FancyHV) {
                const svint16_t n = svld1sb_s16(pg16, adj + pos);
                return svadd_s16_x(pg16, svadd_s16_x(pg16, c, svlsl_n_s16_x(pg16, c, 1)), n);
            } else {
                (void)adj;
                return c;
            }
        };
        auto edge_val = [&](const int8_t* p, const int8_t* adj, unsigned pos) noexcept -> int16_t {
            if constexpr (Mode == Sampling::FancyHV) return static_cast<int16_t>(3 * p[pos] + adj[pos]);
            else { (void)adj; return p[pos]; }
        };
        constexpr uint16_t shift = (Mode == Sampling::FancyHV) ? 4u : 2u;
        constexpr int16_t c8 = (Mode == Sampling::FancyHV) ? 8 : 1;
        constexpr int16_t c7 = (Mode == Sampling::FancyHV) ? 7 : 2;
        for (; c_x + vl16 <= max_simd_end && (c_x * 2u + vl8) <= limit; c_x += static_cast<unsigned>(vl16)) {
            auto upsample_chroma = [&](const int8_t* p, const int8_t* adj, svint16_t& ev, svint16_t& od) noexcept {
                const svint16_t sc  = vsum(p, adj, c_x);
                const svint16_t sm1 = svinsr_n_s16(sc, edge_val(p, adj, c_x - 1u));
                const svint16_t sp1 = svext_s16(sc, svdup_n_s16(edge_val(p, adj, c_x + static_cast<unsigned>(vl16))), 1);
                const svint16_t s3  = svadd_s16_x(pg16, sc, svlsl_n_s16_x(pg16, sc, 1));
                ev = svasr_n_s16_x(pg16, svadd_n_s16_x(pg16, svadd_s16_x(pg16, s3, sm1), c8), shift);
                od = svasr_n_s16_x(pg16, svadd_n_s16_x(pg16, svadd_s16_x(pg16, s3, sp1), c7), shift);
            };
            svint16_t u_ev, u_od, v_ev, v_od;
            upsample_chroma(cb, cb_adj, u_ev, u_od);
            upsample_chroma(cr, cr_adj, v_ev, v_od);
            svint16_t dr_ev, dg_ev, db_ev, dr_od, dg_od, db_od;
            ycbcr8_chroma_deltas_sve2(pg16, u_ev, v_ev, dr_ev, dg_ev, db_ev);
            ycbcr8_chroma_deltas_sve2(pg16, u_od, v_od, dr_od, dg_od, db_od);
            const unsigned ox = c_x * 2u;
            const svuint16_t yw = svreinterpret_u16_u8(svld1_u8(pg8, y + ox));
            const svint16_t y_ev = svreinterpret_s16_u16(svand_n_u16_x(pg16, yw, 0x00FFu));
            const svint16_t y_od = svreinterpret_s16_u16(svlsr_n_u16_x(pg16, yw, 8));
            store_vl8_packed_sve2<Fmt>(
                pg8,
                pack_eo_s16_to_u8(svadd_s16_x(pg16, y_ev, dr_ev), svadd_s16_x(pg16, y_od, dr_od)),
                pack_eo_s16_to_u8(svadd_s16_x(pg16, y_ev, dg_ev), svadd_s16_x(pg16, y_od, dg_od)),
                pack_eo_s16_to_u8(svadd_s16_x(pg16, y_ev, db_ev), svadd_s16_x(pg16, y_od, db_od)),
                dst + static_cast<size_t>(ox) * bpp);
        }
    }
    packed_tail_scalar<Mode>(y, cb, cb_adj, cr, cr_adj, dst, cw, c_x * 2u, limit, Fmt);
}

struct Sve2Traits : common::four_lane::DcRows, common::SimdRowOps, common::IfastFourLaneOps {
    static constexpr auto kBackendId = BackendId::Sve2;
    static constexpr bool kSupportsDirect444 = false;
    static constexpr bool kHasReduced2Blocks = false;
    static constexpr auto unstuff = unstuff_chunk_sve2;
    static constexpr auto zero_block64 = zero_block64_sve2;
    static constexpr auto init_block64_dc = init_block64_dc_sve2;

    static void cpu_relax() noexcept { __asm__ __volatile__("yield" ::: "memory"); }
    static void planar_fence() noexcept { __atomic_thread_fence(__ATOMIC_RELEASE); }
    static void nt_fence() noexcept { __atomic_thread_fence(__ATOMIC_RELEASE); }

    static void planar_y_row(const uint8_t* src, uint8_t* dst, uint32_t width, bool use_nt) noexcept {
        if (!use_nt) { std::memcpy(dst, src, width); return; }
        const uint64_t vl = svcntb();
        const svbool_t pg = svptrue_b8();
        uint64_t x = 0;
        for (; x + vl <= width; x += vl) svstnt1_u8(pg, dst + x, svld1_u8(pg, src + x));
        if (x < width) std::memcpy(dst + x, src + x, width - x);
    }
    static void planar_c_row(const int8_t* src, uint8_t* dst, uint32_t width, bool use_nt) noexcept {
        const uint64_t vl = svcntb();
        uint64_t x = 0;
        for (; x < width; x += vl) {
            const svbool_t pg = svwhilelt_b8(x, static_cast<uint64_t>(width));
            const svuint8_t v = sveor_n_u8_x(pg, svld1_u8(pg, reinterpret_cast<const uint8_t*>(src + x)), 0x80u);
            if (use_nt && x + vl <= width) svstnt1_u8(pg, dst + x, v);
            else svst1_u8(pg, dst + x, v);
        }
    }

    template <unsigned Size, typename T>
    static void reduced(const int16_t* c, const QuantTableData& q, T* out, size_t stride, BlockSparsity sp) noexcept {
        if constexpr (Size == 8) idct_1block_sve2<T>(c, q, out, stride, sp);
        else common::four_lane::transform<Size>(c, q, out, stride, sp);
    }
    static constexpr auto idct_1block_u8 = idct_1block_sve2<uint8_t>;
    static constexpr auto idct_1block_i8 = idct_1block_sve2<int8_t>;
    static void idct_2blocks_u8(const int16_t* cA, const int16_t* cB, const QuantTableData& qA, const QuantTableData& qB,
                                uint8_t* outA, uint8_t* outB, size_t stride, BlockSparsity spA, BlockSparsity spB) noexcept {
        idct_1block_sve2<uint8_t>(cA, qA, outA, stride, spA);
        idct_1block_sve2<uint8_t>(cB, qB, outB, stride, spB);
    }
    static void idct_2blocks_i8(const int16_t* cA, const int16_t* cB, const QuantTableData& qA, const QuantTableData& qB,
                                int8_t* outA, int8_t* outB, size_t stride, BlockSparsity spA, BlockSparsity spB) noexcept {
        idct_1block_sve2<int8_t>(cA, qA, outA, stride, spA);
        idct_1block_sve2<int8_t>(cB, qB, outB, stride, spB);
    }
    template <typename T>
    static void buffered_idct_row(const int16_t* block, uint32_t count, const QuantTableData& quant,
                                  T* out, size_t stride) noexcept {
        for (uint32_t i = 0; i < count; ++i) {
            idct_1block_sve2<T>(block + 64u * i, quant, out + 8u * i, stride, classify_block_sve2(block + 64u * i));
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
            idct_1block_i8(blocks + 64 * luma,      qu, u + m * 8, cs, sp[luma]);
            idct_1block_i8(blocks + 64 * (luma + 1), qv, v + m * 8, cs, sp[luma + 1]);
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
        const unsigned x = 2u * first, limit = std::min(width, 2u * end);
        if (x >= limit) return;
        if (fmt == PixelFormat::Gray8) { std::memcpy(dst + x, y + x, limit - x); return; }
        switch (fmt) {
            case PixelFormat::RGB24:  packed_h2_sve2_fmt<Sampling::FancyHV, PixelFormat::RGB24> (y, cb, cb_adj, cr, cr_adj, dst, cw, width, first, end); return;
            case PixelFormat::BGR24:  packed_h2_sve2_fmt<Sampling::FancyHV, PixelFormat::BGR24> (y, cb, cb_adj, cr, cr_adj, dst, cw, width, first, end); return;
            case PixelFormat::RGBA32: packed_h2_sve2_fmt<Sampling::FancyHV, PixelFormat::RGBA32>(y, cb, cb_adj, cr, cr_adj, dst, cw, width, first, end); return;
            case PixelFormat::BGRA32: packed_h2_sve2_fmt<Sampling::FancyHV, PixelFormat::BGRA32>(y, cb, cb_adj, cr, cr_adj, dst, cw, width, first, end); return;
            case PixelFormat::Gray8: case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32: case PixelFormat::RGB48: case PixelFormat::Gray16: return;
        }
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
        fused_h2v2_fancy_range(y0, cb, cu, cr, ru, d0, cw, width, fmt, first, end);
        fused_h2v2_fancy_range(y1, cb, cd, cr, rd, d1, cw, width, fmt, first, end);
    }
    static void fused_h2v1_fancy_range(const uint8_t* y, const int8_t* cb, const int8_t* cr, uint8_t* dst,
                                       unsigned cw, unsigned width, PixelFormat fmt, unsigned first, unsigned end, bool = false) noexcept {
        const unsigned x = 2u * first, limit = std::min(width, 2u * end);
        if (x >= limit) return;
        if (fmt == PixelFormat::Gray8) { std::memcpy(dst + x, y + x, limit - x); return; }
        switch (fmt) {
            case PixelFormat::RGB24:  packed_h2_sve2_fmt<Sampling::FancyH, PixelFormat::RGB24> (y, cb, nullptr, cr, nullptr, dst, cw, width, first, end); return;
            case PixelFormat::BGR24:  packed_h2_sve2_fmt<Sampling::FancyH, PixelFormat::BGR24> (y, cb, nullptr, cr, nullptr, dst, cw, width, first, end); return;
            case PixelFormat::RGBA32: packed_h2_sve2_fmt<Sampling::FancyH, PixelFormat::RGBA32>(y, cb, nullptr, cr, nullptr, dst, cw, width, first, end); return;
            case PixelFormat::BGRA32: packed_h2_sve2_fmt<Sampling::FancyH, PixelFormat::BGRA32>(y, cb, nullptr, cr, nullptr, dst, cw, width, first, end); return;
            case PixelFormat::Gray8: case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32: case PixelFormat::RGB48: case PixelFormat::Gray16: return;
        }
    }
    static void fused_h2_box_range(const uint8_t* y, const int8_t* cb, const int8_t* cr, uint8_t* dst,
                                   unsigned cw, unsigned width, PixelFormat fmt, unsigned first, unsigned end, bool = false) noexcept {
        const unsigned x = 2u * first, limit = std::min(width, 2u * end);
        if (x >= limit) return;
        if (fmt == PixelFormat::Gray8) { std::memcpy(dst + x, y + x, limit - x); return; }
        switch (fmt) {
            case PixelFormat::RGB24:  packed_h2_sve2_fmt<Sampling::Box, PixelFormat::RGB24> (y, cb, nullptr, cr, nullptr, dst, cw, width, first, end); return;
            case PixelFormat::BGR24:  packed_h2_sve2_fmt<Sampling::Box, PixelFormat::BGR24> (y, cb, nullptr, cr, nullptr, dst, cw, width, first, end); return;
            case PixelFormat::RGBA32: packed_h2_sve2_fmt<Sampling::Box, PixelFormat::RGBA32>(y, cb, nullptr, cr, nullptr, dst, cw, width, first, end); return;
            case PixelFormat::BGRA32: packed_h2_sve2_fmt<Sampling::Box, PixelFormat::BGRA32>(y, cb, nullptr, cr, nullptr, dst, cw, width, first, end); return;
            case PixelFormat::Gray8: case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32: case PixelFormat::RGB48: case PixelFormat::Gray16: return;
        }
    }
    static void fused_h2v2_box_pair_range(const uint8_t* y0, const uint8_t* y1, const int8_t* cb, const int8_t* cr,
                                          uint8_t* d0, uint8_t* d1, unsigned cw, unsigned width,
                                          PixelFormat fmt, unsigned first, unsigned end, bool = false) noexcept {
        fused_h2_box_range(y0, cb, cr, d0, cw, width, fmt, first, end);
        fused_h2_box_range(y1, cb, cr, d1, cw, width, fmt, first, end);
    }
    static void ycbcr_444_range(const uint8_t* y, const int8_t* cb, const int8_t* cr, uint8_t* dst, unsigned width,
                                PixelFormat fmt, unsigned first, unsigned end, bool = false) noexcept {
        const unsigned limit = std::min(width, end);
        if (first >= limit) return;
        if (fmt == PixelFormat::Gray8) { std::memcpy(dst + first, y + first, limit - first); return; }
        switch (fmt) {
            case PixelFormat::RGB24:  packed_444_sve2_fmt<PixelFormat::RGB24> (y, cb, cr, dst, first, limit); return;
            case PixelFormat::BGR24:  packed_444_sve2_fmt<PixelFormat::BGR24> (y, cb, cr, dst, first, limit); return;
            case PixelFormat::RGBA32: packed_444_sve2_fmt<PixelFormat::RGBA32>(y, cb, cr, dst, first, limit); return;
            case PixelFormat::BGRA32: packed_444_sve2_fmt<PixelFormat::BGRA32>(y, cb, cr, dst, first, limit); return;
            case PixelFormat::Gray8: case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32: case PixelFormat::RGB48: case PixelFormat::Gray16: return;
        }
    }
    static void gray_to_packed_range(const uint8_t* y, uint8_t* dst, unsigned width, PixelFormat fmt,
                                     unsigned first, unsigned end, bool = false) noexcept {
        const unsigned limit = std::min(width, end);
        if (first >= limit) return;
        if (fmt == PixelFormat::Gray8) { std::memcpy(dst + first, y + first, limit - first); return; }
        switch (fmt) {
            case PixelFormat::RGB24:  packed_gray_sve2_fmt<PixelFormat::RGB24> (y, dst, first, limit); return;
            case PixelFormat::BGR24:  packed_gray_sve2_fmt<PixelFormat::BGR24> (y, dst, first, limit); return;
            case PixelFormat::RGBA32: packed_gray_sve2_fmt<PixelFormat::RGBA32>(y, dst, first, limit); return;
            case PixelFormat::BGRA32: packed_gray_sve2_fmt<PixelFormat::BGRA32>(y, dst, first, limit); return;
            case PixelFormat::Gray8: case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32: case PixelFormat::RGB48: case PixelFormat::Gray16: return;
        }
    }
    static void gray_to_packed_row(const uint8_t* y, uint8_t* dst, unsigned width, PixelFormat fmt, bool = false) noexcept {
        gray_to_packed_range(y, dst, width, fmt, 0u, width);
    }
};

} // namespace

const common::BufferedKernels& buffered_kernels_sve2() noexcept {
    static constexpr auto kernels = common::buffered_kernels<Sve2Traits>(common::detail::emit_scanline_strip<Sve2Traits>);
    return kernels;
}

ErrorCode reconstruct_buffered_sve2(const ParsedFrame& frame, const ComponentCoeffs comp_coeffs[4],
                                    const DecodeOptions& opt, LeasedArena& arena,
                                    HostSurface& dst, IExecutor* exec) noexcept {
    return common::reconstruct_buffered(buffered_kernels_sve2(), frame, comp_coeffs, opt, arena, dst, exec);
}

DecodeResult decode_single_scan_sve2(std::span<const uint8_t> src, const ParsedFrame& frame, size_t entropy_start,
                                     const DecodeOptions& opt, LeasedArena& arena, HostSurface& dst,
                                     EntropyStats* stats, IExecutor* exec, CustomHuffCache* huff_cache) noexcept {
    return common::decode_single_scan_streaming<Sve2Traits>(
        src, frame, entropy_start, opt, arena, dst, stats, exec, huff_cache);
}

} // namespace litejpeg::kernels::arm

#else

namespace litejpeg::kernels::arm {

const common::BufferedKernels& buffered_kernels_sve2() noexcept {
    static const common::BufferedKernels empty{};
    return empty;
}

ErrorCode reconstruct_buffered_sve2(const ParsedFrame&, const ComponentCoeffs[4],
                                    const DecodeOptions&, LeasedArena&, HostSurface&, IExecutor*) noexcept {
    return ErrorCode::UnsupportedFeature;
}

DecodeResult decode_single_scan_sve2(std::span<const uint8_t>, const ParsedFrame&, size_t,
                                     const DecodeOptions&, LeasedArena&, HostSurface&,
                                     EntropyStats*, IExecutor*, CustomHuffCache*) noexcept {
    return {ErrorCode::UnsupportedFeature};
}

} // namespace litejpeg::kernels::arm

#endif
