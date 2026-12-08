// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "kernels/riscv/rvv_kernels.hpp"
#include "kernels/x86/avx2_kernels.hpp"
#include "kernels/common/idct_four_lane.hpp"
#include "kernels/common/idct_ifast_inl.hpp"
#include "kernels/common/row_ops_inl.hpp"
#include "kernels/common/streaming_driver.hpp"

#if defined(__riscv) && defined(__riscv_vector)

#include <algorithm>
#include <cstring>
#include <riscv_vector.h>

namespace litejpeg::kernels::riscv {
namespace {

// 1. VLA RVV 1.0 Entropy Unstuffer & Block Utilities
void unstuff_chunk_rvv(UnstuffState& st, uint8_t* dst, size_t capacity, size_t& written) noexcept {
    written = 0;
    if (st.hit_marker) return;
    while (!st.prev_was_ff && st.src_pos < st.src_end && written < capacity) {
        const size_t avail = std::min(st.src_end - st.src_pos, capacity - written);
        if (avail < 16u) break;
        const size_t vl = __riscv_vsetvl_e8m4(avail);
        const vuint8m4_t v = __riscv_vle8_v_u8m4(st.src_base + st.src_pos, vl);
        const vbool2_t eq  = __riscv_vmseq_vx_u8m4_b2(v, 0xFFu, vl);
        const long first   = __riscv_vfirst_m_b2(eq, vl);
        __riscv_vse8_v_u8m4(dst + written, v, vl);
        if (first < 0) {
            st.src_pos += vl;
            written += vl;
            continue;
        }
        const size_t count = static_cast<size_t>(first);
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

LJ_FORCE_INLINE void zero_block64_rvv(int16_t* block) noexcept {
    size_t i = 0;
    const size_t vl0 = __riscv_vsetvl_e16m4(64);
    const vint16m4_t z = __riscv_vmv_v_x_i16m4(0, vl0);
    for (size_t rem = 64u; rem > 0u;) {
        const size_t vl = __riscv_vsetvl_e16m4(rem);
        __riscv_vse16_v_i16m4(block + i, z, vl);
        i += vl;
        rem -= vl;
    }
}

LJ_FORCE_INLINE void init_block64_dc_rvv(int16_t* block, int16_t dc) noexcept {
    zero_block64_rvv(block);
    block[0] = dc;
}

LJ_FORCE_INLINE BlockSparsity classify_block_rvv(const int16_t* c) noexcept {
    uint16_t max_mag = 0u;
    size_t i = 1;
    while (i < 64u) {
        const size_t vl = __riscv_vsetvl_e16m4(64u - i);
        const vint16m4_t v = __riscv_vle16_v_i16m4(c + i, vl);
        const vuint16m4_t uv = __riscv_vreinterpret_v_i16m4_u16m4(
            __riscv_vmax_vv_i16m4(v, __riscv_vrsub_vx_i16m4(v, 0, vl), vl));
        const vuint16m1_t m = __riscv_vredmaxu_vs_u16m4_u16m1(uv, __riscv_vmv_s_x_u16m1(0u, 1), vl);
        const uint16_t peak = __riscv_vmv_x_s_u16m1_u16(m);
        if (peak > max_mag) max_mag = peak;
        i += vl;
    }
    if (max_mag == 0u) return BlockSparsity::DcOnly;
    return max_mag <= 127u ? BlockSparsity::Full8x8 : BlockSparsity::Full8x8Wide;
}

// 2. Exact 0-LSB 8x8 ISLOW IDCT (8-lane RVV pass)
LJ_FORCE_INLINE bool loeffler_pass_rvv(vint32m2_t i0, vint32m2_t i1, vint32m2_t i2, vint32m2_t i3,
                                       vint32m2_t i4, vint32m2_t i5, vint32m2_t i6, vint32m2_t i7,
                                       int shift, int32_t bias, bool check_overflow,
                                       vint32m2_t& o0, vint32m2_t& o1, vint32m2_t& o2, vint32m2_t& o3,
                                       vint32m2_t& o4, vint32m2_t& o5, vint32m2_t& o6, vint32m2_t& o7) noexcept {
    constexpr size_t vl = 8;
    const vint32m2_t z1   = __riscv_vmul_vx_i32m2(__riscv_vadd_vv_i32m2(i2, i6, vl), 4433, vl);
    const vint32m2_t tmp2 = __riscv_vmacc_vx_i32m2(z1, -15137, i6, vl);
    const vint32m2_t tmp3 = __riscv_vmacc_vx_i32m2(z1,   6270, i2, vl);
    const vint32m2_t tmp0 = __riscv_vsll_vx_i32m2(__riscv_vadd_vv_i32m2(i0, i4, vl), 13, vl);
    const vint32m2_t tmp1 = __riscv_vsll_vx_i32m2(__riscv_vsub_vv_i32m2(i0, i4, vl), 13, vl);
    const vint32m2_t tmp10 = __riscv_vadd_vv_i32m2(tmp0, tmp3, vl), tmp13 = __riscv_vsub_vv_i32m2(tmp0, tmp3, vl);
    const vint32m2_t tmp11 = __riscv_vadd_vv_i32m2(tmp1, tmp2, vl), tmp12 = __riscv_vsub_vv_i32m2(tmp1, tmp2, vl);

    const vint32m2_t s1 = __riscv_vadd_vv_i32m2(i7, i1, vl), s2 = __riscv_vadd_vv_i32m2(i5, i3, vl);
    const vint32m2_t s3 = __riscv_vadd_vv_i32m2(i7, i3, vl), s4 = __riscv_vadd_vv_i32m2(i5, i1, vl);
    const vint32m2_t z5 = __riscv_vmul_vx_i32m2(__riscv_vadd_vv_i32m2(s3, s4, vl), 9633, vl);
    const vint32m2_t zz3 = __riscv_vmacc_vx_i32m2(z5, -16069, s3, vl);
    const vint32m2_t zz4 = __riscv_vmacc_vx_i32m2(z5,  -3196, s4, vl);
    const vint32m2_t zz1 = __riscv_vmul_vx_i32m2(s1, -7373, vl);
    const vint32m2_t zz2 = __riscv_vmul_vx_i32m2(s2, -20995, vl);
    const vint32m2_t t0  = __riscv_vadd_vv_i32m2(__riscv_vmacc_vx_i32m2(zz1,  2446, i7, vl), zz3, vl);
    const vint32m2_t t1  = __riscv_vadd_vv_i32m2(__riscv_vmacc_vx_i32m2(zz2, 16819, i5, vl), zz4, vl);
    const vint32m2_t t2  = __riscv_vadd_vv_i32m2(__riscv_vmacc_vx_i32m2(zz2, 25172, i3, vl), zz3, vl);
    const vint32m2_t t3  = __riscv_vadd_vv_i32m2(__riscv_vmacc_vx_i32m2(zz1, 12299, i1, vl), zz4, vl);

    auto desc = [&](vint32m2_t v) noexcept {
        return __riscv_vsra_vx_i32m2(__riscv_vadd_vx_i32m2(v, bias, vl), static_cast<size_t>(shift), vl);
    };
    o0 = desc(__riscv_vadd_vv_i32m2(tmp10, t3, vl)); o7 = desc(__riscv_vsub_vv_i32m2(tmp10, t3, vl));
    o1 = desc(__riscv_vadd_vv_i32m2(tmp11, t2, vl)); o6 = desc(__riscv_vsub_vv_i32m2(tmp11, t2, vl));
    o2 = desc(__riscv_vadd_vv_i32m2(tmp12, t1, vl)); o5 = desc(__riscv_vsub_vv_i32m2(tmp12, t1, vl));
    o3 = desc(__riscv_vadd_vv_i32m2(tmp13, t0, vl)); o4 = desc(__riscv_vsub_vv_i32m2(tmp13, t0, vl));

    if (!check_overflow) return true;
    auto abs32 = [&](vint32m2_t v) noexcept {
        return __riscv_vmax_vv_i32m2(v, __riscv_vrsub_vx_i32m2(v, 0, vl), vl);
    };
    const vint32m2_t m01 = __riscv_vmax_vv_i32m2(abs32(o0), abs32(o1), vl);
    const vint32m2_t m23 = __riscv_vmax_vv_i32m2(abs32(o2), abs32(o3), vl);
    const vint32m2_t m45 = __riscv_vmax_vv_i32m2(abs32(o4), abs32(o5), vl);
    const vint32m2_t m67 = __riscv_vmax_vv_i32m2(abs32(o6), abs32(o7), vl);
    const vint32m2_t mx  = __riscv_vmax_vv_i32m2(__riscv_vmax_vv_i32m2(m01, m23, vl),
                                                 __riscv_vmax_vv_i32m2(m45, m67, vl), vl);
    return __riscv_vfirst_m_b16(__riscv_vmsgt_vx_i32m2_b16(mx, 16383, vl), vl) < 0;
}

template <typename SampleT, bool SignedCentered>
LJ_NOINLINE void idct_1block_rvv_core(const int16_t* c, const QuantTableData& q,
                                      SampleT* out, size_t stride) noexcept {
    auto fallback = [&]() noexcept {
        if constexpr (SignedCentered) scalar::idct_8x8_islow_i8(c, q.values, out, stride);
        else scalar::idct_8x8_islow_u8(c, q.values, out, stride);
    };
    const size_t vl = __riscv_vsetvl_e32m2(8);
    if (vl < 8u) { fallback(); return; }

    auto load_dq = [&](size_t off) noexcept {
        const vint32m2_t cv = __riscv_vsext_vf2_i32m2(__riscv_vle16_v_i16m1(c + off, 8), 8);
        const vint32m2_t qv = __riscv_vreinterpret_v_u32m2_i32m2(
            __riscv_vzext_vf2_u32m2(__riscv_vle16_v_u16m1(q.values + off, 8), 8));
        return __riscv_vmul_vv_i32m2(cv, qv, 8);
    };
    const vint32m2_t i0 = load_dq(0),  i1 = load_dq(8),  i2 = load_dq(16), i3 = load_dq(24);
    const vint32m2_t i4 = load_dq(32), i5 = load_dq(40), i6 = load_dq(48), i7 = load_dq(56);
    auto abs32 = [&](vint32m2_t v) noexcept {
        return __riscv_vmax_vv_i32m2(v, __riscv_vrsub_vx_i32m2(v, 0, 8), 8);
    };
    const vint32m2_t in_max = __riscv_vmax_vv_i32m2(
        __riscv_vmax_vv_i32m2(__riscv_vmax_vv_i32m2(abs32(i0), abs32(i1), 8),
                              __riscv_vmax_vv_i32m2(abs32(i2), abs32(i3), 8), 8),
        __riscv_vmax_vv_i32m2(__riscv_vmax_vv_i32m2(abs32(i4), abs32(i5), 8),
                              __riscv_vmax_vv_i32m2(abs32(i6), abs32(i7), 8), 8), 8);
    if (__riscv_vfirst_m_b16(__riscv_vmsgt_vx_i32m2_b16(in_max, 16383, 8), 8) >= 0) {
        fallback(); return;
    }

    vint32m2_t p0, p1, p2, p3, p4, p5, p6, p7;
    if (!loeffler_pass_rvv(i0, i1, i2, i3, i4, i5, i6, i7, 11, 1024, true, p0, p1, p2, p3, p4, p5, p6, p7)) {
        fallback(); return;
    }
    alignas(16) int16_t ws[64];
    constexpr ptrdiff_t kColStride = 8 * sizeof(int16_t);
    __riscv_vsse16_v_i16m1(ws + 0, kColStride, __riscv_vnsra_wx_i16m1(p0, 0, 8), 8);
    __riscv_vsse16_v_i16m1(ws + 1, kColStride, __riscv_vnsra_wx_i16m1(p1, 0, 8), 8);
    __riscv_vsse16_v_i16m1(ws + 2, kColStride, __riscv_vnsra_wx_i16m1(p2, 0, 8), 8);
    __riscv_vsse16_v_i16m1(ws + 3, kColStride, __riscv_vnsra_wx_i16m1(p3, 0, 8), 8);
    __riscv_vsse16_v_i16m1(ws + 4, kColStride, __riscv_vnsra_wx_i16m1(p4, 0, 8), 8);
    __riscv_vsse16_v_i16m1(ws + 5, kColStride, __riscv_vnsra_wx_i16m1(p5, 0, 8), 8);
    __riscv_vsse16_v_i16m1(ws + 6, kColStride, __riscv_vnsra_wx_i16m1(p6, 0, 8), 8);
    __riscv_vsse16_v_i16m1(ws + 7, kColStride, __riscv_vnsra_wx_i16m1(p7, 0, 8), 8);

    auto load_ws = [&](size_t off) noexcept {
        return __riscv_vsext_vf2_i32m2(__riscv_vle16_v_i16m1(ws + off, 8), 8);
    };
    vint32m2_t o0, o1, o2, o3, o4, o5, o6, o7;
    loeffler_pass_rvv(load_ws(0), load_ws(8), load_ws(16), load_ws(24),
                      load_ws(32), load_ws(40), load_ws(48), load_ws(56),
                      18, 131072, false, o0, o1, o2, o3, o4, o5, o6, o7);

    alignas(16) uint8_t tmp[64];
    auto store_col = [&](vint32m2_t v, size_t x) noexcept {
        if constexpr (SignedCentered) {
            const vint32m2_t cl = __riscv_vmin_vx_i32m2(__riscv_vmax_vx_i32m2(v, -128, 8), 127, 8);
            const vint16m1_t w  = __riscv_vnsra_wx_i16m1(cl, 0, 8);
            const vint8mf2_t b  = __riscv_vnsra_wx_i8mf2(w, 0, 8);
            __riscv_vsse8_v_u8mf2(tmp + x, 8, __riscv_vreinterpret_v_i8mf2_u8mf2(b), 8);
        } else {
            const vint32m2_t cl = __riscv_vmin_vx_i32m2(__riscv_vmax_vx_i32m2(__riscv_vadd_vx_i32m2(v, 128, 8), 0, 8), 255, 8);
            const vuint16m1_t w = __riscv_vreinterpret_v_i16m1_u16m1(__riscv_vnsra_wx_i16m1(cl, 0, 8));
            const vuint8mf2_t b = __riscv_vnsrl_wx_u8mf2(w, 0, 8);
            __riscv_vsse8_v_u8mf2(tmp + x, 8, b, 8);
        }
    };
    store_col(o0, 0); store_col(o1, 1); store_col(o2, 2); store_col(o3, 3);
    store_col(o4, 4); store_col(o5, 5); store_col(o6, 6); store_col(o7, 7);
    for (size_t r = 0; r < 8u; ++r) std::memcpy(out + r * stride, tmp + r * 8u, 8u);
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
LJ_FORCE_INLINE void idct_1block_rvv(const int16_t* c, const QuantTableData& q,
                                     SampleT* out, size_t stride, BlockSparsity sp) noexcept {
    if (sp == BlockSparsity::DcOnly) {
        const uint64_t fill = dc_only_fill_u64<SampleT>(c[0], q.values[0]);
        for (size_t r = 0; r < 8u; ++r) std::memcpy(out + r * stride, &fill, 8u);
        return;
    }
    idct_1block_rvv_core<SampleT, std::is_signed_v<SampleT>>(c, q, out, stride);
}

// 3. VLA RVV BT.601 Color Conversion + Segmented Stores
LJ_FORCE_INLINE vuint8m1_t clamp_s16_to_u8_m1(vint16m2_t v, size_t vl) noexcept {
    const vint16m2_t c = __riscv_vmin_vx_i16m2(__riscv_vmax_vx_i16m2(v, 0, vl), 255, vl);
    return __riscv_vnsrl_wx_u8m1(__riscv_vreinterpret_v_i16m2_u16m2(c), 0, vl);
}

template <PixelFormat Fmt>
LJ_FORCE_INLINE void store_vl_packed_rvv(vuint8m1_t r, vuint8m1_t g, vuint8m1_t b, uint8_t* dst, size_t vl) noexcept {
    if constexpr (Fmt == PixelFormat::RGB24) {
        vuint8m1x3_t tup = __riscv_vundefined_u8m1x3();
        tup = __riscv_vset_v_u8m1_u8m1x3(tup, 0, r);
        tup = __riscv_vset_v_u8m1_u8m1x3(tup, 1, g);
        tup = __riscv_vset_v_u8m1_u8m1x3(tup, 2, b);
        __riscv_vsseg3e8_v_u8m1x3(dst, tup, vl);
    } else if constexpr (Fmt == PixelFormat::BGR24) {
        vuint8m1x3_t tup = __riscv_vundefined_u8m1x3();
        tup = __riscv_vset_v_u8m1_u8m1x3(tup, 0, b);
        tup = __riscv_vset_v_u8m1_u8m1x3(tup, 1, g);
        tup = __riscv_vset_v_u8m1_u8m1x3(tup, 2, r);
        __riscv_vsseg3e8_v_u8m1x3(dst, tup, vl);
    } else if constexpr (Fmt == PixelFormat::RGBA32) {
        vuint8m1x4_t tup = __riscv_vundefined_u8m1x4();
        tup = __riscv_vset_v_u8m1_u8m1x4(tup, 0, r);
        tup = __riscv_vset_v_u8m1_u8m1x4(tup, 1, g);
        tup = __riscv_vset_v_u8m1_u8m1x4(tup, 2, b);
        tup = __riscv_vset_v_u8m1_u8m1x4(tup, 3, __riscv_vmv_v_x_u8m1(0xFFu, vl));
        __riscv_vsseg4e8_v_u8m1x4(dst, tup, vl);
    } else if constexpr (Fmt == PixelFormat::BGRA32) {
        vuint8m1x4_t tup = __riscv_vundefined_u8m1x4();
        tup = __riscv_vset_v_u8m1_u8m1x4(tup, 0, b);
        tup = __riscv_vset_v_u8m1_u8m1x4(tup, 1, g);
        tup = __riscv_vset_v_u8m1_u8m1x4(tup, 2, r);
        tup = __riscv_vset_v_u8m1_u8m1x4(tup, 3, __riscv_vmv_v_x_u8m1(0xFFu, vl));
        __riscv_vsseg4e8_v_u8m1x4(dst, tup, vl);
    }
}

LJ_FORCE_INLINE void ycbcr8_chroma_deltas_rvv(vint16m2_t cb, vint16m2_t cr, size_t vl,
                                              vint16m2_t& out_dr, vint16m2_t& out_dg, vint16m2_t& out_db) noexcept {
    const vint32m4_t cb32 = __riscv_vsext_vf2_i32m4(cb, vl);
    const vint32m4_t cr32 = __riscv_vsext_vf2_i32m4(cr, vl);
    const vint32m4_t half = __riscv_vmv_v_x_i32m4(32768, vl);
    const vint32m4_t r32  = __riscv_vmacc_vx_i32m4(half, 91881, cr32, vl);
    const vint32m4_t b32  = __riscv_vmacc_vx_i32m4(half, 116130, cb32, vl);
    const vint32m4_t g32  = __riscv_vmacc_vx_i32m4(__riscv_vmacc_vx_i32m4(half, -22554, cb32, vl), -46802, cr32, vl);
    out_dr = __riscv_vnsra_wx_i16m2(r32, 16, vl);
    out_dg = __riscv_vnsra_wx_i16m2(g32, 16, vl);
    out_db = __riscv_vnsra_wx_i16m2(b32, 16, vl);
}

template <PixelFormat Fmt>
LJ_NOINLINE void packed_gray_rvv_fmt(const uint8_t* LJ_RESTRICT y, uint8_t* LJ_RESTRICT dst,
                                     unsigned start, unsigned limit) noexcept {
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    for (unsigned x = start; x < limit;) {
        const size_t vl = __riscv_vsetvl_e8m1(limit - x);
        const vuint8m1_t yv = __riscv_vle8_v_u8m1(y + x, vl);
        store_vl_packed_rvv<Fmt>(yv, yv, yv, dst + static_cast<size_t>(x) * bpp, vl);
        x += static_cast<unsigned>(vl);
    }
}

template <PixelFormat Fmt>
LJ_NOINLINE void packed_444_rvv_fmt(const uint8_t* LJ_RESTRICT y, const int8_t* LJ_RESTRICT cb,
                                    const int8_t* LJ_RESTRICT cr, uint8_t* LJ_RESTRICT dst,
                                    unsigned start, unsigned limit) noexcept {
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    for (unsigned x = start; x < limit;) {
        const size_t vl = __riscv_vsetvl_e8m1(limit - x);
        const vint16m2_t y16  = __riscv_vreinterpret_v_u16m2_i16m2(__riscv_vzext_vf2_u16m2(__riscv_vle8_v_u8m1(y + x, vl), vl));
        const vint16m2_t cb16 = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(cb + x, vl), vl);
        const vint16m2_t cr16 = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(cr + x, vl), vl);
        vint16m2_t dr, dg, db;
        ycbcr8_chroma_deltas_rvv(cb16, cr16, vl, dr, dg, db);
        store_vl_packed_rvv<Fmt>(
            clamp_s16_to_u8_m1(__riscv_vadd_vv_i16m2(y16, dr, vl), vl),
            clamp_s16_to_u8_m1(__riscv_vadd_vv_i16m2(y16, dg, vl), vl),
            clamp_s16_to_u8_m1(__riscv_vadd_vv_i16m2(y16, db, vl), vl),
            dst + static_cast<size_t>(x) * bpp, vl);
        x += static_cast<unsigned>(vl);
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
LJ_NOINLINE void packed_h2_rvv_fmt(const uint8_t* LJ_RESTRICT y, const int8_t* LJ_RESTRICT cb, const int8_t* LJ_RESTRICT cb_adj,
                                   const int8_t* LJ_RESTRICT cr, const int8_t* LJ_RESTRICT cr_adj,
                                   uint8_t* LJ_RESTRICT dst, unsigned cw, unsigned width,
                                   unsigned begin, unsigned end) noexcept {
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    const unsigned limit = std::min(width, 2u * end);
    const unsigned c_end = std::min(end, cw);
    unsigned c_x = begin;
    if (c_x * 2u >= limit) return;

    auto emit_pairs_strided = [&](vint16m2_t y_ev, vint16m2_t y_od,
                                  vint16m2_t u_ev, vint16m2_t v_ev,
                                  vint16m2_t u_od, vint16m2_t v_od,
                                  unsigned ox, size_t vl) noexcept {
        vint16m2_t dr_ev, dg_ev, db_ev, dr_od, dg_od, db_od;
        ycbcr8_chroma_deltas_rvv(u_ev, v_ev, vl, dr_ev, dg_ev, db_ev);
        ycbcr8_chroma_deltas_rvv(u_od, v_od, vl, dr_od, dg_od, db_od);
        const vuint8m1_t r_ev = clamp_s16_to_u8_m1(__riscv_vadd_vv_i16m2(y_ev, dr_ev, vl), vl);
        const vuint8m1_t g_ev = clamp_s16_to_u8_m1(__riscv_vadd_vv_i16m2(y_ev, dg_ev, vl), vl);
        const vuint8m1_t b_ev = clamp_s16_to_u8_m1(__riscv_vadd_vv_i16m2(y_ev, db_ev, vl), vl);
        const vuint8m1_t r_od = clamp_s16_to_u8_m1(__riscv_vadd_vv_i16m2(y_od, dr_od, vl), vl);
        const vuint8m1_t g_od = clamp_s16_to_u8_m1(__riscv_vadd_vv_i16m2(y_od, dg_od, vl), vl);
        const vuint8m1_t b_od = clamp_s16_to_u8_m1(__riscv_vadd_vv_i16m2(y_od, db_od, vl), vl);

        const ptrdiff_t pair_stride = static_cast<ptrdiff_t>(2u * bpp);
        uint8_t* dst_ev = dst + static_cast<size_t>(ox) * bpp;
        uint8_t* dst_od = dst_ev + bpp;
        auto store_strided = [&](vuint8m1_t r, vuint8m1_t g, vuint8m1_t b, uint8_t* out_p) noexcept {
            if constexpr (Fmt == PixelFormat::RGB24) {
                vuint8m1x3_t t = __riscv_vundefined_u8m1x3();
                t = __riscv_vset_v_u8m1_u8m1x3(t, 0, r);
                t = __riscv_vset_v_u8m1_u8m1x3(t, 1, g);
                t = __riscv_vset_v_u8m1_u8m1x3(t, 2, b);
                __riscv_vssseg3e8_v_u8m1x3(out_p, pair_stride, t, vl);
            } else if constexpr (Fmt == PixelFormat::BGR24) {
                vuint8m1x3_t t = __riscv_vundefined_u8m1x3();
                t = __riscv_vset_v_u8m1_u8m1x3(t, 0, b);
                t = __riscv_vset_v_u8m1_u8m1x3(t, 1, g);
                t = __riscv_vset_v_u8m1_u8m1x3(t, 2, r);
                __riscv_vssseg3e8_v_u8m1x3(out_p, pair_stride, t, vl);
            } else if constexpr (Fmt == PixelFormat::RGBA32) {
                vuint8m1x4_t t = __riscv_vundefined_u8m1x4();
                t = __riscv_vset_v_u8m1_u8m1x4(t, 0, r);
                t = __riscv_vset_v_u8m1_u8m1x4(t, 1, g);
                t = __riscv_vset_v_u8m1_u8m1x4(t, 2, b);
                t = __riscv_vset_v_u8m1_u8m1x4(t, 3, __riscv_vmv_v_x_u8m1(0xFFu, vl));
                __riscv_vssseg4e8_v_u8m1x4(out_p, pair_stride, t, vl);
            } else if constexpr (Fmt == PixelFormat::BGRA32) {
                vuint8m1x4_t t = __riscv_vundefined_u8m1x4();
                t = __riscv_vset_v_u8m1_u8m1x4(t, 0, b);
                t = __riscv_vset_v_u8m1_u8m1x4(t, 1, g);
                t = __riscv_vset_v_u8m1_u8m1x4(t, 2, r);
                t = __riscv_vset_v_u8m1_u8m1x4(t, 3, __riscv_vmv_v_x_u8m1(0xFFu, vl));
                __riscv_vssseg4e8_v_u8m1x4(out_p, pair_stride, t, vl);
            }
        };
        store_strided(r_ev, g_ev, b_ev, dst_ev);
        store_strided(r_od, g_od, b_od, dst_od);
    };

    if constexpr (Mode == Sampling::Box) {
        for (; c_x < c_end && (c_x * 2u + 1u) < limit;) {
            const size_t avail = std::min(c_end - c_x, (limit - c_x * 2u) / 2u);
            if (!avail) break;
            const size_t vl = __riscv_vsetvl_e8m1(avail);
            const unsigned ox = c_x * 2u;
            const vuint8m1x2_t y_eo = __riscv_vlseg2e8_v_u8m1x2(y + ox, vl);
            const vint16m2_t y_ev = __riscv_vreinterpret_v_u16m2_i16m2(__riscv_vzext_vf2_u16m2(__riscv_vget_v_u8m1x2_u8m1(y_eo, 0), vl));
            const vint16m2_t y_od = __riscv_vreinterpret_v_u16m2_i16m2(__riscv_vzext_vf2_u16m2(__riscv_vget_v_u8m1x2_u8m1(y_eo, 1), vl));
            const vint16m2_t u16  = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(cb + c_x, vl), vl);
            const vint16m2_t v16  = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(cr + c_x, vl), vl);
            emit_pairs_strided(y_ev, y_od, u16, v16, u16, v16, ox, vl);
            c_x += static_cast<unsigned>(vl);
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
        auto vsum = [&](const int8_t* p, const int8_t* adj, unsigned pos, size_t vl) noexcept -> vint16m2_t {
            const vint16m2_t c = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(p + pos, vl), vl);
            if constexpr (Mode == Sampling::FancyHV) {
                const vint16m2_t n = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(adj + pos, vl), vl);
                return __riscv_vadd_vv_i16m2(__riscv_vmul_vx_i16m2(c, 3, vl), n, vl);
            } else {
                (void)adj;
                return c;
            }
        };
        constexpr size_t shift = (Mode == Sampling::FancyHV) ? 4u : 2u;
        constexpr int16_t c8 = (Mode == Sampling::FancyHV) ? 8 : 1;
        constexpr int16_t c7 = (Mode == Sampling::FancyHV) ? 7 : 2;
        for (; c_x < max_simd_end && (c_x * 2u + 1u) < limit;) {
            const size_t avail = std::min(max_simd_end - c_x, (limit - c_x * 2u) / 2u);
            if (!avail) break;
            const size_t vl = __riscv_vsetvl_e8m1(avail);
            auto upsample_chroma = [&](const int8_t* p, const int8_t* adj, vint16m2_t& ev, vint16m2_t& od) noexcept {
                const vint16m2_t sm1 = vsum(p, adj, c_x - 1u, vl);
                const vint16m2_t sc  = vsum(p, adj, c_x,      vl);
                const vint16m2_t sp1 = vsum(p, adj, c_x + 1u, vl);
                const vint16m2_t s3  = __riscv_vmul_vx_i16m2(sc, 3, vl);
                ev = __riscv_vsra_vx_i16m2(__riscv_vadd_vx_i16m2(__riscv_vadd_vv_i16m2(s3, sm1, vl), c8, vl), shift, vl);
                od = __riscv_vsra_vx_i16m2(__riscv_vadd_vx_i16m2(__riscv_vadd_vv_i16m2(s3, sp1, vl), c7, vl), shift, vl);
            };
            vint16m2_t u_ev, u_od, v_ev, v_od;
            upsample_chroma(cb, cb_adj, u_ev, u_od);
            upsample_chroma(cr, cr_adj, v_ev, v_od);
            const unsigned ox = c_x * 2u;
            const vuint8m1x2_t y_eo = __riscv_vlseg2e8_v_u8m1x2(y + ox, vl);
            const vint16m2_t y_ev = __riscv_vreinterpret_v_u16m2_i16m2(__riscv_vzext_vf2_u16m2(__riscv_vget_v_u8m1x2_u8m1(y_eo, 0), vl));
            const vint16m2_t y_od = __riscv_vreinterpret_v_u16m2_i16m2(__riscv_vzext_vf2_u16m2(__riscv_vget_v_u8m1x2_u8m1(y_eo, 1), vl));
            emit_pairs_strided(y_ev, y_od, u_ev, v_ev, u_od, v_od, ox, vl);
            c_x += static_cast<unsigned>(vl);
        }
    }
    packed_tail_scalar<Mode>(y, cb, cb_adj, cr, cr_adj, dst, cw, c_x * 2u, limit, Fmt);
}

struct RvvTraits : common::four_lane::DcRows, common::SimdRowOps, common::IfastScalarOps {
    static constexpr auto kBackendId = BackendId::Rvv;
    static constexpr bool kSupportsDirect444 = false;
    static constexpr bool kHasReduced2Blocks = false;
    static constexpr auto unstuff = unstuff_chunk_rvv;
    static constexpr auto zero_block64 = zero_block64_rvv;
    static constexpr auto init_block64_dc = init_block64_dc_rvv;
    static void cpu_relax() noexcept {}
    static void planar_fence() noexcept { __atomic_thread_fence(__ATOMIC_RELEASE); }
    static void nt_fence() noexcept { __atomic_thread_fence(__ATOMIC_RELEASE); }

    static void planar_y_row(const uint8_t* src, uint8_t* dst, uint32_t width, bool) noexcept {
        std::memcpy(dst, src, width);
    }
    static void planar_c_row(const int8_t* src, uint8_t* dst, uint32_t width, bool) noexcept {
        for (uint32_t x = 0; x < width;) {
            const size_t vl = __riscv_vsetvl_e8m4(width - x);
            const vuint8m4_t v = __riscv_vle8_v_u8m4(reinterpret_cast<const uint8_t*>(src + x), vl);
            __riscv_vse8_v_u8m4(dst + x, __riscv_vxor_vx_u8m4(v, 0x80u, vl), vl);
            x += static_cast<uint32_t>(vl);
        }
    }

    template <unsigned Size, typename T>
    static void reduced(const int16_t* c, const QuantTableData& q, T* out, size_t stride, BlockSparsity sp) noexcept {
        if constexpr (Size == 8) idct_1block_rvv<T>(c, q, out, stride, sp);
        else common::four_lane::transform<Size>(c, q, out, stride, sp);
    }
    static constexpr auto idct_1block_u8 = idct_1block_rvv<uint8_t>;
    static constexpr auto idct_1block_i8 = idct_1block_rvv<int8_t>;
    static void idct_2blocks_u8(const int16_t* cA, const int16_t* cB, const QuantTableData& qA, const QuantTableData& qB,
                                uint8_t* outA, uint8_t* outB, size_t stride, BlockSparsity spA, BlockSparsity spB) noexcept {
        idct_1block_rvv<uint8_t>(cA, qA, outA, stride, spA);
        idct_1block_rvv<uint8_t>(cB, qB, outB, stride, spB);
    }
    static void idct_2blocks_i8(const int16_t* cA, const int16_t* cB, const QuantTableData& qA, const QuantTableData& qB,
                                int8_t* outA, int8_t* outB, size_t stride, BlockSparsity spA, BlockSparsity spB) noexcept {
        idct_1block_rvv<int8_t>(cA, qA, outA, stride, spA);
        idct_1block_rvv<int8_t>(cB, qB, outB, stride, spB);
    }
    template <typename T>
    static void buffered_idct_row(const int16_t* block, uint32_t count, const QuantTableData& quant,
                                  T* out, size_t stride) noexcept {
        for (uint32_t i = 0; i < count; ++i) {
            idct_1block_rvv<T>(block + 64u * i, quant, out + 8u * i, stride, classify_block_rvv(block + 64u * i));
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
            case PixelFormat::RGB24:  packed_h2_rvv_fmt<Sampling::FancyHV, PixelFormat::RGB24> (y, cb, cb_adj, cr, cr_adj, dst, cw, width, first, end); return;
            case PixelFormat::BGR24:  packed_h2_rvv_fmt<Sampling::FancyHV, PixelFormat::BGR24> (y, cb, cb_adj, cr, cr_adj, dst, cw, width, first, end); return;
            case PixelFormat::RGBA32: packed_h2_rvv_fmt<Sampling::FancyHV, PixelFormat::RGBA32>(y, cb, cb_adj, cr, cr_adj, dst, cw, width, first, end); return;
            case PixelFormat::BGRA32: packed_h2_rvv_fmt<Sampling::FancyHV, PixelFormat::BGRA32>(y, cb, cb_adj, cr, cr_adj, dst, cw, width, first, end); return;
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
            case PixelFormat::RGB24:  packed_h2_rvv_fmt<Sampling::FancyH, PixelFormat::RGB24> (y, cb, nullptr, cr, nullptr, dst, cw, width, first, end); return;
            case PixelFormat::BGR24:  packed_h2_rvv_fmt<Sampling::FancyH, PixelFormat::BGR24> (y, cb, nullptr, cr, nullptr, dst, cw, width, first, end); return;
            case PixelFormat::RGBA32: packed_h2_rvv_fmt<Sampling::FancyH, PixelFormat::RGBA32>(y, cb, nullptr, cr, nullptr, dst, cw, width, first, end); return;
            case PixelFormat::BGRA32: packed_h2_rvv_fmt<Sampling::FancyH, PixelFormat::BGRA32>(y, cb, nullptr, cr, nullptr, dst, cw, width, first, end); return;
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
            case PixelFormat::RGB24:  packed_h2_rvv_fmt<Sampling::Box, PixelFormat::RGB24> (y, cb, nullptr, cr, nullptr, dst, cw, width, first, end); return;
            case PixelFormat::BGR24:  packed_h2_rvv_fmt<Sampling::Box, PixelFormat::BGR24> (y, cb, nullptr, cr, nullptr, dst, cw, width, first, end); return;
            case PixelFormat::RGBA32: packed_h2_rvv_fmt<Sampling::Box, PixelFormat::RGBA32>(y, cb, nullptr, cr, nullptr, dst, cw, width, first, end); return;
            case PixelFormat::BGRA32: packed_h2_rvv_fmt<Sampling::Box, PixelFormat::BGRA32>(y, cb, nullptr, cr, nullptr, dst, cw, width, first, end); return;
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
            case PixelFormat::RGB24:  packed_444_rvv_fmt<PixelFormat::RGB24> (y, cb, cr, dst, first, limit); return;
            case PixelFormat::BGR24:  packed_444_rvv_fmt<PixelFormat::BGR24> (y, cb, cr, dst, first, limit); return;
            case PixelFormat::RGBA32: packed_444_rvv_fmt<PixelFormat::RGBA32>(y, cb, cr, dst, first, limit); return;
            case PixelFormat::BGRA32: packed_444_rvv_fmt<PixelFormat::BGRA32>(y, cb, cr, dst, first, limit); return;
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
            case PixelFormat::RGB24:  packed_gray_rvv_fmt<PixelFormat::RGB24> (y, dst, first, limit); return;
            case PixelFormat::BGR24:  packed_gray_rvv_fmt<PixelFormat::BGR24> (y, dst, first, limit); return;
            case PixelFormat::RGBA32: packed_gray_rvv_fmt<PixelFormat::RGBA32>(y, dst, first, limit); return;
            case PixelFormat::BGRA32: packed_gray_rvv_fmt<PixelFormat::BGRA32>(y, dst, first, limit); return;
            case PixelFormat::Gray8: case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32: case PixelFormat::RGB48: case PixelFormat::Gray16: return;
        }
    }
    static void gray_to_packed_row(const uint8_t* y, uint8_t* dst, unsigned width, PixelFormat fmt, bool = false) noexcept {
        gray_to_packed_range(y, dst, width, fmt, 0u, width);
    }
};

} // namespace

const common::BufferedKernels& buffered_kernels_rvv() noexcept {
    static constexpr auto kernels = common::buffered_kernels<RvvTraits>(common::detail::emit_scanline_strip<RvvTraits>);
    return kernels;
}

ErrorCode reconstruct_buffered_rvv(const ParsedFrame& frame, const ComponentCoeffs comp_coeffs[4],
                                   const DecodeOptions& opt, LeasedArena& arena,
                                   HostSurface& dst, IExecutor* exec) noexcept {
    return common::reconstruct_buffered(buffered_kernels_rvv(), frame, comp_coeffs, opt, arena, dst, exec);
}

DecodeResult decode_single_scan_rvv(std::span<const uint8_t> src, const ParsedFrame& frame, size_t entropy_start,
                                    const DecodeOptions& opt, LeasedArena& arena, HostSurface& dst,
                                    EntropyStats* stats, IExecutor* exec, CustomHuffCache* huff_cache) noexcept {
    return common::decode_single_scan_streaming<RvvTraits>(
        src, frame, entropy_start, opt, arena, dst, stats, exec, huff_cache);
}

} // namespace litejpeg::kernels::riscv

#else

namespace litejpeg::kernels::riscv {

const common::BufferedKernels& buffered_kernels_rvv() noexcept {
    static const common::BufferedKernels empty{};
    return empty;
}

ErrorCode reconstruct_buffered_rvv(const ParsedFrame&, const ComponentCoeffs[4],
                                   const DecodeOptions&, LeasedArena&, HostSurface&, IExecutor*) noexcept {
    return ErrorCode::UnsupportedFeature;
}

DecodeResult decode_single_scan_rvv(std::span<const uint8_t>, const ParsedFrame&, size_t,
                                    const DecodeOptions&, LeasedArena&, HostSurface&,
                                    EntropyStats*, IExecutor*, CustomHuffCache*) noexcept {
    return {ErrorCode::UnsupportedFeature};
}

} // namespace litejpeg::kernels::riscv

#endif
