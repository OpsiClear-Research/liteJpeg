// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "core/parser.hpp"
#include "kernels/common/scan_workspace.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace litejpeg::kernels::common {

namespace detail {

// The reduced-scale specialization is defined in scale_half_inl.hpp.
template <typename IsaTraits, unsigned Dct>
inline void reconstruct_reduced_mcus(const int16_t* blocks, const BlockSparsity* sp, size_t block_stride,
                                  const ParsedFrame& frame, const ScanDescription* scan, uint32_t first_mx,
                                  uint32_t count, uint8_t y_hs, uint8_t y_vs, uint32_t y_stride,
                                  const uint32_t c_stride[3], uint8_t* y, int8_t* cb, int8_t* cr) noexcept;

// Reconstruct all blocks of 1 decoded MCU into (y_out, cb_out, cr_out) strips.
template <typename IsaTraits, unsigned Dct = 8>
LJ_FORCE_INLINE void reconstruct_mcu_blocks(const int16_t* mcu_blocks,
                                            const BlockSparsity* sparsities,
                                            const ParsedFrame& frame,
                                            const ScanDescription* scan,
                                            uint32_t mx,
                                            uint8_t num_comp,
                                            uint8_t y_hs,
                                            uint8_t y_vs,
                                            uint32_t y_strip_w,
                                            const uint32_t c_strip_w[3],
                                            uint8_t* y_out,
                                            int8_t* cb_out,
                                            int8_t* cr_out,
                                            size_t blk_stride) noexcept {
    if constexpr (Dct != 8) {
        reconstruct_reduced_mcus<IsaTraits, Dct>(mcu_blocks, sparsities, blk_stride, frame, scan, mx, 1u, y_hs, y_vs,
                                         y_strip_w, c_strip_w, y_out, cb_out, cr_out);
    } else if (num_comp == 1) {
        const QuantTableData& q0 = frame.comp_latched_q[0];
        uint8_t* dst_y = y_out + static_cast<size_t>(mx) * 8u;
        IsaTraits::idct_1block_u8(mcu_blocks, q0, dst_y, y_strip_w, sparsities[0]);
    } else if (num_comp == 3 && y_hs == 2 && y_vs == 2 && scan->mcu_blocks == 6 &&
               scan->mcu_schedule[0].comp_index == 0 && scan->mcu_schedule[1].comp_index == 0 &&
               scan->mcu_schedule[2].comp_index == 0 && scan->mcu_schedule[3].comp_index == 0 &&
               scan->mcu_schedule[4].comp_index == 1 && scan->mcu_schedule[5].comp_index == 2) {
        const QuantTableData& qy  = frame.comp_latched_q[0];
        const QuantTableData& qcb = frame.comp_latched_q[1];
        const QuantTableData& qcr = frame.comp_latched_q[2];

        uint8_t* y_top = y_out + static_cast<size_t>(mx) * 16u;
        uint8_t* y_bot = y_top + static_cast<size_t>(8) * y_strip_w;
        IsaTraits::idct_2blocks_u8(mcu_blocks + 0 * blk_stride, mcu_blocks + 1 * blk_stride,
                                   qy, qy, y_top, y_top + 8, y_strip_w,
                                   sparsities[0], sparsities[1]);
        IsaTraits::idct_2blocks_u8(mcu_blocks + 2 * blk_stride, mcu_blocks + 3 * blk_stride,
                                   qy, qy, y_bot, y_bot + 8, y_strip_w,
                                   sparsities[2], sparsities[3]);
        IsaTraits::idct_2blocks_i8(mcu_blocks + 4 * blk_stride, mcu_blocks + 5 * blk_stride,
                                   qcb, qcr,
                                   cb_out + static_cast<size_t>(mx) * 8u,
                                   cr_out + static_cast<size_t>(mx) * 8u,
                                   c_strip_w[1],
                                   sparsities[4], sparsities[5]);
    } else if (num_comp == 3 && y_hs == 2 && y_vs == 1 && scan->mcu_blocks == 4 &&
               scan->mcu_schedule[0].comp_index == 0 && scan->mcu_schedule[1].comp_index == 0 &&
               scan->mcu_schedule[2].comp_index == 1 && scan->mcu_schedule[3].comp_index == 2) {
        const QuantTableData& qy  = frame.comp_latched_q[0];
        const QuantTableData& qcb = frame.comp_latched_q[1];
        const QuantTableData& qcr = frame.comp_latched_q[2];

        uint8_t* y_dst = y_out + static_cast<size_t>(mx) * 16u;
        IsaTraits::idct_2blocks_u8(mcu_blocks + 0 * blk_stride, mcu_blocks + 1 * blk_stride,
                                   qy, qy, y_dst, y_dst + 8, y_strip_w,
                                   sparsities[0], sparsities[1]);
        IsaTraits::idct_2blocks_i8(mcu_blocks + 2 * blk_stride, mcu_blocks + 3 * blk_stride,
                                   qcb, qcr,
                                   cb_out + static_cast<size_t>(mx) * 8u,
                                   cr_out + static_cast<size_t>(mx) * 8u,
                                   c_strip_w[1],
                                   sparsities[2], sparsities[3]);
    } else {
        for (uint8_t b = 0; b < scan->mcu_blocks; ++b) {
            const ScanBlockStep& step = scan->mcu_schedule[b];
            const uint8_t ci = step.comp_index;
            const QuantTableData& q = frame.comp_latched_q[ci];
            const int16_t* blk = mcu_blocks + static_cast<size_t>(b) * blk_stride;
            if (ci == 0) {
                uint8_t* dst_y = y_out + static_cast<size_t>(step.sub_y) * 8u * y_strip_w +
                                 (static_cast<size_t>(mx) * y_hs + step.sub_x) * 8u;
                IsaTraits::idct_1block_u8(blk, q, dst_y, y_strip_w, sparsities[b]);
            } else {
                int8_t* base_c = (ci == 1) ? cb_out : cr_out;
                int8_t* dst_c = base_c + static_cast<size_t>(step.sub_y) * 8u * c_strip_w[ci] +
                                (static_cast<size_t>(mx) * frame.info.components[ci].h_samp + step.sub_x) * 8u;
                IsaTraits::idct_1block_i8(blk, q, dst_c, c_strip_w[ci], sparsities[b]);
            }
        }
    }
}

template <typename IsaTraits, unsigned Dct = 8>
LJ_FORCE_INLINE void conceal_mcu_row_range(const ParsedFrame& frame,
                                           const ScanDescription* scan,
                                           uint32_t start_mx,
                                           uint32_t mcu_cols,
                                           uint8_t y_hs,
                                           uint32_t y_strip_w,
                                           const uint32_t c_strip_w[3],
                                           uint8_t* y_out,
                                           int8_t* cb_out,
                                           int8_t* cr_out) noexcept {
    constexpr uint32_t y_dct = Dct;
    const uint32_t c_dct = Dct < 8 && y_hs == 2 && frame.info.max_v_samp == 2 ? 2u * Dct : Dct;
    for (uint32_t mx = start_mx; mx < mcu_cols; ++mx) {
        for (uint8_t b = 0; b < scan->mcu_blocks; ++b) {
            const ScanBlockStep& step = scan->mcu_schedule[b];
            const uint8_t ci = step.comp_index;
            if (ci == 0) {
                uint8_t* dst_y = y_out + static_cast<size_t>(step.sub_y) * y_dct * y_strip_w +
                                 (static_cast<size_t>(mx) * y_hs + step.sub_x) * y_dct;
                for (uint32_t r = 0; r < y_dct; ++r) {
                    std::memset(dst_y + static_cast<size_t>(r) * y_strip_w, 128, y_dct);
                }
            } else {
                int8_t* base_c = (ci == 1) ? cb_out : cr_out;
                int8_t* dst_c = base_c + static_cast<size_t>(step.sub_y) * c_dct * c_strip_w[ci] +
                                (static_cast<size_t>(mx) * frame.info.components[ci].h_samp + step.sub_x) * c_dct;
                for (uint32_t r = 0; r < c_dct; ++r) {
                    std::memset(dst_c + static_cast<size_t>(r) * c_strip_w[ci], 0, c_dct);
                }
            }
        }
    }
}

template <typename IsaTraits>
inline void emit_planar_mcu_row(uint32_t my, const uint8_t* y_strip,
                                uint32_t y_strip_w, uint32_t y_strip_h, int8_t* const c_cur[3],
                                const uint32_t c_strip_w[3], const uint32_t c_strip_h[3],
                                HostSurface& dst, bool use_nt) noexcept {
    const auto emit_plane = [&](uint8_t c, const auto* strip, uint32_t strip_w, uint32_t strip_h,
                                auto emit_row) noexcept {
        const HostPlane& plane = dst.planes[c];
        const uint32_t width = plane.width;
        const uint32_t base_y = my * strip_h;
        const uint32_t rows = plane.height > base_y ? (std::min)(strip_h, plane.height - base_y) : 0u;
        const size_t stride = plane.stride_bytes ? plane.stride_bytes : width;
        for (uint32_t r = 0; r < rows; ++r) {
            emit_row(strip + static_cast<size_t>(r) * strip_w, plane.data + static_cast<size_t>(base_y + r) * stride,
                     width, use_nt);
        }
    };
    emit_plane(0u, y_strip, y_strip_w, y_strip_h, IsaTraits::planar_y_row);
    for (uint8_t c = 1; c < 3; ++c) {
        emit_plane(c, c_cur[c], c_strip_w[c], c_strip_h[c], IsaTraits::planar_c_row);
    }
}

template <typename IsaTraits>
inline void emit_nv12_mcu_row(uint32_t my, const uint8_t* y_strip,
                                uint32_t y_strip_w, uint32_t y_strip_h, int8_t* const c_cur[3],
                                const uint32_t c_strip_w[3], uint8_t num_comp,
                                uint8_t eff_h, uint8_t eff_v,
                                HostSurface& dst, bool use_nt) noexcept {
    const HostPlane& yp = dst.planes[0];
    const uint32_t y_base = my * y_strip_h;
    const uint32_t y_rows = yp.height > y_base ? (std::min)(y_strip_h, yp.height - y_base) : 0u;
    const size_t y_stride = yp.stride_bytes ? yp.stride_bytes : yp.width;
    for (uint32_t r = 0; r < y_rows; ++r) {
        IsaTraits::planar_y_row(y_strip + static_cast<size_t>(r) * y_strip_w,
                                yp.data + static_cast<size_t>(y_base + r) * y_stride,
                                yp.width, use_nt);
    }

    const HostPlane& uv = dst.planes[1];
    const uint32_t uv_base = y_base / 2u;
    const uint32_t uv_rows = uv.height > uv_base ? (std::min)((y_rows + 1u) / 2u, uv.height - uv_base) : 0u;
    const size_t uv_stride = uv.stride_bytes ? uv.stride_bytes : uv.width;
    if (num_comp == 1u) {
        for (uint32_t r = 0; r < uv_rows; ++r) {
            std::memset(uv.data + static_cast<size_t>(uv_base + r) * uv_stride, 128, uv.width);
        }
        return;
    }

    const uint32_t pairs = (yp.width + 1u) / 2u;
    const uint32_t rem_w = yp.width;
    const bool is_nv21 = (dst.format == PixelFormat::NV21);
    for (uint32_t r = 0; r < uv_rows; ++r) {
        const uint32_t local_y0 = 2u * r;
        const uint32_t local_y1 = (local_y0 + 1u < y_rows) ? (local_y0 + 1u) : local_y0;
        const uint32_t cy0 = local_y0 / eff_v;
        const uint32_t cy1 = local_y1 / eff_v;
        const int8_t* cb0 = c_cur[1] + static_cast<size_t>(cy0) * c_strip_w[1];
        const int8_t* cb1 = (cy1 == cy0) ? cb0 : c_cur[1] + static_cast<size_t>(cy1) * c_strip_w[1];
        const int8_t* cr0 = c_cur[2] + static_cast<size_t>(cy0) * c_strip_w[2];
        const int8_t* cr1 = (cy1 == cy0) ? cr0 : c_cur[2] + static_cast<size_t>(cy1) * c_strip_w[2];
        uint8_t* uv_dst = uv.data + static_cast<size_t>(uv_base + r) * uv_stride;
        IsaTraits::nv12_chroma_i8(cb0, cb1, cr0, cr1, uv_dst, pairs, rem_w, eff_h, is_nv21);
    }
}

template <typename IsaTraits>
LJ_FORCE_INLINE void emit_scanline_row_range(uint32_t my,
                                             uint32_t r,
                                             const uint8_t* y_row,
                                             int8_t* const c_cur[3],
                                             int8_t* const c_prev_row[3],
                                             uint8_t* dst_row,
                                             uint8_t eff_h,
                                             uint8_t eff_v,
                                             bool use_fancy,
                                             uint32_t cw,
                                             uint32_t ch,
                                             uint32_t out_w,
                                             const uint32_t c_strip_w[3],
                                             const uint32_t c_strip_h[3],
                                             PixelFormat fmt,
                                             uint32_t x_begin,
                                             uint32_t x_end, bool use_nt) noexcept {
    if (eff_h == 2 && eff_v == 2) {
        const uint32_t cy_local  = r >> 1;
        const uint32_t cy_global = my * c_strip_h[1] + cy_local;
        const int8_t* cb_cur = c_cur[1] + static_cast<size_t>(cy_local) * c_strip_w[1];
        const int8_t* cr_cur = c_cur[2] + static_cast<size_t>(cy_local) * c_strip_w[2];

        if (use_fancy) {
            const uint32_t v_phase = r & 1u;
            const int8_t* cb_nbr = cb_cur;
            const int8_t* cr_nbr = cr_cur;
            if (v_phase == 0) {
                if (cy_global > 0) {
                    if (cy_local == 0) {
                        cb_nbr = c_prev_row[1];
                        cr_nbr = c_prev_row[2];
                    } else {
                        cb_nbr = c_cur[1] + static_cast<size_t>(cy_local - 1) * c_strip_w[1];
                        cr_nbr = c_cur[2] + static_cast<size_t>(cy_local - 1) * c_strip_w[2];
                    }
                }
            } else {
                if (cy_global + 1 < ch) {
                    cb_nbr = c_cur[1] + static_cast<size_t>(cy_local + 1) * c_strip_w[1];
                    cr_nbr = c_cur[2] + static_cast<size_t>(cy_local + 1) * c_strip_w[2];
                }
            }
            IsaTraits::fused_h2v2_fancy_range(y_row, cb_cur, cb_nbr, cr_cur, cr_nbr,
                                              dst_row, cw, out_w, fmt, x_begin, x_end, use_nt);
        } else {
            IsaTraits::fused_h2_box_range(y_row, cb_cur, cr_cur, dst_row, cw, out_w, fmt, x_begin, x_end, use_nt);
        }
    } else if (eff_h == 2 && eff_v == 1) {
        const int8_t* cb_cur = c_cur[1] + static_cast<size_t>(r) * c_strip_w[1];
        const int8_t* cr_cur = c_cur[2] + static_cast<size_t>(r) * c_strip_w[2];
        if (use_fancy) {
            IsaTraits::fused_h2v1_fancy_range(y_row, cb_cur, cr_cur, dst_row, cw, out_w, fmt, x_begin, x_end, use_nt);
        } else {
            IsaTraits::fused_h2_box_range(y_row, cb_cur, cr_cur, dst_row, cw, out_w, fmt, x_begin, x_end, use_nt);
        }
    } else {
        const int8_t* cb_cur = c_cur[1] + static_cast<size_t>(r) * c_strip_w[1];
        const int8_t* cr_cur = c_cur[2] + static_cast<size_t>(r) * c_strip_w[2];
        IsaTraits::ycbcr_444_range(y_row, cb_cur, cr_cur, dst_row, out_w, fmt, x_begin, x_end, use_nt);
    }
}

template <typename IsaTraits>
LJ_FORCE_INLINE void emit_scanline_strip_range(uint32_t my,
                                               uint32_t r_begin,
                                               uint32_t r_end,
                                               const uint8_t* y_strip,
                                               int8_t* const c_cur[3],
                                               int8_t* const c_prev_row[3],
                                               uint8_t* dst_base,
                                               size_t dst_stride,
                                               uint32_t y_base,
                                               uint32_t y_strip_w,
                                               uint8_t eff_h,
                                               uint8_t eff_v,
                                               bool use_fancy,
                                               uint32_t cw,
                                               uint32_t ch,
                                               uint32_t out_w,
                                               const uint32_t c_strip_w[3],
                                               const uint32_t c_strip_h[3],
                                               PixelFormat fmt,
                                               uint32_t x_begin,
                                               uint32_t x_end, bool use_nt) noexcept {
    uint32_t r = r_begin;
    if (eff_h == 2 && eff_v == 2) {
        if (r < r_end && (r & 1u) != 0u) {
            emit_scanline_row_range<IsaTraits>(
                my, r, y_strip + static_cast<size_t>(r) * y_strip_w, c_cur, c_prev_row,
                dst_base + static_cast<size_t>(y_base + r) * dst_stride,
                eff_h, eff_v, use_fancy, cw, ch, out_w, c_strip_w, c_strip_h, fmt, x_begin, x_end, use_nt);
            ++r;
        }
        if (use_fancy) {
            while (r + 1u < r_end) {
                const uint32_t cy_local  = r >> 1;
                const uint32_t cy_global = my * c_strip_h[1] + cy_local;
                const int8_t* cb_cur_p = c_cur[1] + static_cast<size_t>(cy_local) * c_strip_w[1];
                const int8_t* cr_cur_p = c_cur[2] + static_cast<size_t>(cy_local) * c_strip_w[2];

                const int8_t* cb_up = cb_cur_p;
                const int8_t* cr_up = cr_cur_p;
                if (cy_global > 0) {
                    if (cy_local == 0) {
                        cb_up = c_prev_row[1];
                        cr_up = c_prev_row[2];
                    } else {
                        cb_up = cb_cur_p - c_strip_w[1];
                        cr_up = cr_cur_p - c_strip_w[2];
                    }
                }

                const bool has_dn = (cy_global + 1u < ch) && (cy_local + 1u < c_strip_h[1]);
                const int8_t* cb_dn = has_dn ? (cb_cur_p + c_strip_w[1]) : cb_cur_p;
                const int8_t* cr_dn = has_dn ? (cr_cur_p + c_strip_w[2]) : cr_cur_p;

                const uint8_t* y0 = y_strip + static_cast<size_t>(r) * y_strip_w;
                const uint8_t* y1 = y0 + y_strip_w;
                uint8_t* dst0 = dst_base + static_cast<size_t>(y_base + r) * dst_stride;
                uint8_t* dst1 = dst0 + dst_stride;
                IsaTraits::fused_h2v2_fancy_pair_range(
                    y0, y1, cb_up, cb_cur_p, cb_dn, cr_up, cr_cur_p, cr_dn,
                    dst0, dst1, cw, out_w, fmt, x_begin, x_end, use_nt);
                r += 2u;
            }
        } else {
            while (r + 1u < r_end) {
                const uint32_t cy_local = r >> 1;
                const int8_t* cb_cur_p = c_cur[1] + static_cast<size_t>(cy_local) * c_strip_w[1];
                const int8_t* cr_cur_p = c_cur[2] + static_cast<size_t>(cy_local) * c_strip_w[2];
                const uint8_t* y0 = y_strip + static_cast<size_t>(r) * y_strip_w;
                const uint8_t* y1 = y0 + y_strip_w;
                uint8_t* dst0 = dst_base + static_cast<size_t>(y_base + r) * dst_stride;
                uint8_t* dst1 = dst0 + dst_stride;
                IsaTraits::fused_h2v2_box_pair_range(
                    y0, y1, cb_cur_p, cr_cur_p, dst0, dst1, cw, out_w, fmt, x_begin, x_end, use_nt);
                r += 2u;
            }
        }
    }
    for (; r < r_end; ++r) {
        emit_scanline_row_range<IsaTraits>(
            my, r, y_strip + static_cast<size_t>(r) * y_strip_w, c_cur, c_prev_row,
            dst_base + static_cast<size_t>(y_base + r) * dst_stride,
            eff_h, eff_v, use_fancy, cw, ch, out_w, c_strip_w, c_strip_h, fmt, x_begin, x_end, use_nt);
    }
}

template <typename IsaTraits>
LJ_FORCE_INLINE void emit_scanline_strip(uint32_t my,
                                         uint32_t r_begin,
                                         uint32_t r_end,
                                         const uint8_t* y_strip,
                                         int8_t* const c_cur[3],
                                         int8_t* const c_prev_row[3],
                                         uint8_t* dst_base,
                                         size_t dst_stride,
                                         uint32_t y_base,
                                         uint32_t y_strip_w,
                                         uint8_t eff_h,
                                         uint8_t eff_v,
                                         bool use_fancy,
                                         uint32_t cw,
                                         uint32_t ch,
                                         uint32_t out_w,
                                         const uint32_t c_strip_w[3],
                                         const uint32_t c_strip_h[3],
                                         PixelFormat fmt, bool use_nt) noexcept {
    const uint32_t full_end = (eff_h == 2u) ? cw : out_w;
    emit_scanline_strip_range<IsaTraits>(
        my, r_begin, r_end, y_strip, c_cur, c_prev_row, dst_base, dst_stride,
        y_base, y_strip_w, eff_h, eff_v, use_fancy, cw, ch, out_w, c_strip_w, c_strip_h,
        fmt, 0u, full_end, use_nt);
}

template <typename IsaTraits>
LJ_NOINLINE void maybe_emit_tile(TileEmitCtx& tc, uint32_t mx_done) noexcept {
    if (tc.next_tile_mx == 0u || mx_done < tc.next_tile_mx || mx_done >= tc.mcu_cols) {
        return;
    }
    if (tc.num_comp == 1u) {
        const uint32_t decoded_px = mx_done * 8u;
        const uint32_t lim = (decoded_px < tc.out_w) ? decoded_px : tc.out_w;
        const uint32_t avail = (lim > tc.x_emitted) ? (lim - tc.x_emitted) : 0u;
        const uint32_t chunk = avail & ~63u;
        if (chunk >= 64u) {
            const uint32_t x_end = tc.x_emitted + chunk;
            for (uint32_t r = tc.r_begin; r < tc.r_end; ++r) {
                IsaTraits::gray_to_packed_range(
                    tc.y_strip + static_cast<size_t>(r) * tc.y_strip_w,
                    tc.dst_base + static_cast<size_t>(tc.y_base + r) * tc.dst_stride,
                    tc.out_w, tc.fmt, tc.x_emitted, x_end, tc.use_nt);
            }
            tc.x_emitted = x_end;
        }
    } else if (tc.eff_h == 2u) {
        const uint32_t decoded_c = mx_done * 8u;
        if (tc.use_fancy) {
            const uint32_t safe_c = (decoded_c > 1u) ? (decoded_c - 1u) : 0u;
            const uint32_t max_in = (tc.cw > 1u) ? (tc.cw - 1u) : 0u;
            const uint32_t max_o  = tc.out_w / 2u;
            uint32_t lim = safe_c;
            if (max_in < lim) lim = max_in;
            if (max_o  < lim) lim = max_o;
            const uint32_t cur_start = (tc.x_emitted == 0u) ? 1u : tc.x_emitted;
            if (lim > cur_start) {
                const uint32_t chunk = (lim - cur_start) & ~31u;
                if (chunk >= 32u) {
                    const uint32_t x_end = cur_start + chunk;
                    if (tc.has_deferred) {
                        IsaTraits::fused_h2v2_fancy_range(
                            tc.y_prev_row, tc.c_prev_row[1], tc.c_cur[1], tc.c_prev_row[2], tc.c_cur[2],
                            tc.dst_base + static_cast<size_t>(tc.y_base - 1u) * tc.dst_stride,
                            tc.cw, tc.out_w, tc.fmt, tc.x_emitted, x_end, tc.use_nt);
                    }
                    emit_scanline_strip_range<IsaTraits>(
                        tc.my, tc.r_begin, tc.r_end, tc.y_strip, tc.c_cur, tc.c_prev_row,
                        tc.dst_base, tc.dst_stride, tc.y_base, tc.y_strip_w,
                        tc.eff_h, tc.eff_v, true, tc.cw, tc.ch, tc.out_w,
                        tc.c_strip_w, tc.c_strip_h, tc.fmt, tc.x_emitted, x_end, tc.use_nt);
                    tc.x_emitted = x_end;
                }
            }
        } else {
            uint32_t lim = decoded_c;
            if (tc.cw < lim) lim = tc.cw;
            if ((tc.out_w / 2u) < lim) lim = tc.out_w / 2u;
            const uint32_t avail = (lim > tc.x_emitted) ? (lim - tc.x_emitted) : 0u;
            const uint32_t chunk = avail & ~31u;
            if (chunk >= 32u) {
                const uint32_t x_end = tc.x_emitted + chunk;
                emit_scanline_strip_range<IsaTraits>(
                    tc.my, tc.r_begin, tc.r_end, tc.y_strip, tc.c_cur, tc.c_prev_row,
                    tc.dst_base, tc.dst_stride, tc.y_base, tc.y_strip_w,
                    tc.eff_h, tc.eff_v, false, tc.cw, tc.ch, tc.out_w,
                    tc.c_strip_w, tc.c_strip_h, tc.fmt, tc.x_emitted, x_end, tc.use_nt);
                tc.x_emitted = x_end;
            }
        }
    } else {
        const uint32_t decoded_px = mx_done * 8u;
        const uint32_t lim = (decoded_px < tc.out_w) ? decoded_px : tc.out_w;
        const uint32_t avail = (lim > tc.x_emitted) ? (lim - tc.x_emitted) : 0u;
        const uint32_t chunk = avail & ~63u;
        if (chunk >= 64u) {
            const uint32_t x_end = tc.x_emitted + chunk;
            emit_scanline_strip_range<IsaTraits>(
                tc.my, tc.r_begin, tc.r_end, tc.y_strip, tc.c_cur, tc.c_prev_row,
                tc.dst_base, tc.dst_stride, tc.y_base, tc.y_strip_w,
                tc.eff_h, tc.eff_v, tc.use_fancy, tc.cw, tc.ch, tc.out_w,
                tc.c_strip_w, tc.c_strip_h, tc.fmt, tc.x_emitted, x_end, tc.use_nt);
            tc.x_emitted = x_end;
        }
    }
    tc.next_tile_mx += kTileStepMcus;
}

template <typename IsaTraits>
LJ_FORCE_INLINE void check_emit_tile(TileEmitCtx* tc, uint32_t mx_done) noexcept {
    if (tc && tc->next_tile_mx != 0u && mx_done >= tc->next_tile_mx && mx_done < tc->mcu_cols) [[unlikely]] {
        maybe_emit_tile<IsaTraits>(*tc, mx_done);
    }
}

template <typename IsaTraits>
LJ_NOINLINE void flush_tile_tail(TileEmitCtx& tc) noexcept {
    const uint32_t full_end = (tc.num_comp == 1u || tc.eff_h == 1u) ? tc.out_w : tc.cw;
    if (tc.x_emitted >= full_end) {
        return;
    }
    if (tc.num_comp == 1u) {
        for (uint32_t r = tc.r_begin; r < tc.r_end; ++r) {
            IsaTraits::gray_to_packed_range(
                tc.y_strip + static_cast<size_t>(r) * tc.y_strip_w,
                tc.dst_base + static_cast<size_t>(tc.y_base + r) * tc.dst_stride,
                tc.out_w, tc.fmt, tc.x_emitted, full_end, tc.use_nt);
        }
        return;
    }
    if (tc.has_deferred) {
        IsaTraits::fused_h2v2_fancy_range(
            tc.y_prev_row, tc.c_prev_row[1], tc.c_cur[1], tc.c_prev_row[2], tc.c_cur[2],
            tc.dst_base + static_cast<size_t>(tc.y_base - 1u) * tc.dst_stride,
            tc.cw, tc.out_w, tc.fmt, tc.x_emitted, full_end, tc.use_nt);
    }
    emit_scanline_strip_range<IsaTraits>(
        tc.my, tc.r_begin, tc.r_end, tc.y_strip, tc.c_cur, tc.c_prev_row,
        tc.dst_base, tc.dst_stride, tc.y_base, tc.y_strip_w,
        tc.eff_h, tc.eff_v, tc.use_fancy, tc.cw, tc.ch, tc.out_w,
        tc.c_strip_w, tc.c_strip_h, tc.fmt, tc.x_emitted, full_end, tc.use_nt);
}

enum class BatchKind : uint8_t {
    None = 0,
    Y420 = 1,
    Y422 = 2,
    Y444 = 3,
    Gray = 4
};

static inline bool is_std_420_schedule(uint8_t num_comp, uint8_t y_hs, uint8_t y_vs,
                                const ScanDescription* scan) noexcept {
    return num_comp == 3 && y_hs == 2 && y_vs == 2 && scan->mcu_blocks == 6 &&
           scan->mcu_schedule[0].comp_index == 0 && scan->mcu_schedule[1].comp_index == 0 &&
           scan->mcu_schedule[2].comp_index == 0 && scan->mcu_schedule[3].comp_index == 0 &&
           scan->mcu_schedule[4].comp_index == 1 && scan->mcu_schedule[5].comp_index == 2 &&
           scan->mcu_schedule[0].dc_table_id == scan->mcu_schedule[1].dc_table_id &&
           scan->mcu_schedule[0].ac_table_id == scan->mcu_schedule[1].ac_table_id &&
           scan->mcu_schedule[0].dc_table_id == scan->mcu_schedule[2].dc_table_id &&
           scan->mcu_schedule[0].ac_table_id == scan->mcu_schedule[2].ac_table_id &&
           scan->mcu_schedule[0].dc_table_id == scan->mcu_schedule[3].dc_table_id &&
           scan->mcu_schedule[0].ac_table_id == scan->mcu_schedule[3].ac_table_id;
}

static inline bool is_baseline_420(const ParsedFrame& frame) noexcept {
    const ImageInfo& info = frame.info;
    const ScanDescription* scan = frame.scans_head;
    return scan && scan->num_components == 3 && info.is_baseline && !info.is_progressive &&
           info.precision == 8 && info.color_space == ColorSpace::YCbCr &&
           info.components[1].h_samp == 1 && info.components[1].v_samp == 1 &&
           info.components[2].h_samp == 1 && info.components[2].v_samp == 1 &&
           is_std_420_schedule(info.num_components, info.components[0].h_samp, info.components[0].v_samp, scan);
}

static inline bool is_std_422_schedule(uint8_t num_comp, uint8_t y_hs, uint8_t y_vs,
                                const ScanDescription* scan) noexcept {
    return num_comp == 3 && y_hs == 2 && y_vs == 1 && scan->mcu_blocks == 4 &&
           scan->mcu_schedule[0].comp_index == 0 && scan->mcu_schedule[1].comp_index == 0 &&
           scan->mcu_schedule[2].comp_index == 1 && scan->mcu_schedule[3].comp_index == 2 &&
           scan->mcu_schedule[0].dc_table_id == scan->mcu_schedule[1].dc_table_id &&
           scan->mcu_schedule[0].ac_table_id == scan->mcu_schedule[1].ac_table_id;
}

static inline bool is_std_444_schedule(uint8_t num_comp, uint8_t y_hs, uint8_t y_vs,
                                const ScanDescription* scan) noexcept {
    return num_comp == 3 && y_hs == 1 && y_vs == 1 && scan->mcu_blocks == 3 &&
           scan->mcu_schedule[0].comp_index == 0 &&
           scan->mcu_schedule[1].comp_index == 1 &&
           scan->mcu_schedule[2].comp_index == 2;
}

static inline BatchKind classify_batch_kind(uint8_t num_comp, uint8_t y_hs, uint8_t y_vs,
                                     const ScanDescription* scan) noexcept {
    if (is_std_420_schedule(num_comp, y_hs, y_vs, scan)) return BatchKind::Y420;
    if (is_std_422_schedule(num_comp, y_hs, y_vs, scan)) return BatchKind::Y422;
    if (is_std_444_schedule(num_comp, y_hs, y_vs, scan)) return BatchKind::Y444;
    if (num_comp == 1 && scan->mcu_blocks == 1)          return BatchKind::Gray;
    return BatchKind::None;
}

static inline void clear_missing_blocks(int16_t* blocks, BlockSparsity* sparsity, uint8_t first, uint8_t count,
                                        size_t block_stride) noexcept {
    for (uint8_t b = first; b < count; ++b) {
        std::fill_n(blocks + static_cast<size_t>(b) * block_stride, 64u, int16_t{0});
        sparsity[b] = BlockSparsity::DcOnly;
    }
}

template <typename IsaTraits, bool CollectStats>
LJ_NOINLINE bool decode_y420_tail_batched(SlabBitReader<IsaTraits>& reader,
                                          const ParsedFrame& frame,
                                          const ScanDescription* scan,
                                          const DecodeOptions& opt,
                                          const FastDcTable* const comp_dc[4],
                                          const FastAcTable* const ac_tables[4],
                                          int16_t* tail_blocks,
                                          BlockSparsity* tail_sp,
                                          uint32_t my,
                                          uint32_t& mx,
                                          uint32_t end_mx,
                                          uint32_t mcu_cols,
                                          uint32_t y_strip_w,
                                          const uint32_t c_strip_w[3],
                                          int32_t dc_pred[4],
                                          uint16_t& restarts_left,
                                          uint8_t& next_rst_idx,
                                          uint32_t& warnings,
                                          ErrorPolicy rst_marker_policy,
                                          uint8_t* y_out,
                                          int8_t* cb_out,
                                          int8_t* cr_out,
                                          EntropyStats* stats,
                                          ErrorCode& out_abort_err,
                                          uint32_t& out_abort_mcu,
                                          uint16_t& out_abort_comp,
                                          TileEmitCtx* tile_ctx,
                                          bool* recovered_partial_mcu) noexcept {
    uint32_t tail_start_mx = mx;
    uint32_t tail_cnt = 0u;
    const QuantTableData& qy  = frame.comp_latched_q[0];
    const QuantTableData& qcb = frame.comp_latched_q[1];
    const QuantTableData& qcr = frame.comp_latched_q[2];

    auto flush_tail = [&]() noexcept {
        if (tail_cnt == 0u) return;
        IsaTraits::idct_420_batch(
            tail_blocks, tail_sp, qy, qcb, qcr,
            y_out + static_cast<size_t>(tail_start_mx) * 16u,
            cb_out + static_cast<size_t>(tail_start_mx) * 8u,
            cr_out + static_cast<size_t>(tail_start_mx) * 8u,
            y_strip_w, c_strip_w[1], tail_cnt);
        check_emit_tile<IsaTraits>(tile_ctx, tail_start_mx + tail_cnt);
        tail_cnt = 0u;
    };

    for (; mx < end_mx; ++mx) {
        const uint32_t mcu_idx = my * mcu_cols + mx;
        if (scan->restart_interval > 0u) {
            if (restarts_left == 0u) {
                flush_tail();
                if (!reader.consume_restart_marker(next_rst_idx, rst_marker_policy, warnings)) {
                    out_abort_err  = ErrorCode::TruncatedInput;
                    out_abort_mcu  = mcu_idx;
                    out_abort_comp = 0;
                    return false;
                }
                next_rst_idx  = static_cast<uint8_t>((next_rst_idx + 1u) & 7u);
                restarts_left = scan->restart_interval;
                dc_pred[0] = dc_pred[1] = dc_pred[2] = dc_pred[3] = 0;
            }
            --restarts_left;
        }

        if (tail_cnt == 0u) tail_start_mx = mx;
        int16_t* mblocks = tail_blocks + static_cast<size_t>(tail_cnt) * 6u * 64u;
        BlockSparsity* msp = tail_sp + static_cast<size_t>(tail_cnt) * 6u;
        for (uint8_t b = 0; b < 6u; ++b) {
            reader.ensure_block_slab();
            const bool use_fast = reader.has_fast_block_margin();
            const ScanBlockStep& step = scan->mcu_schedule[b];
            const uint8_t ci = step.comp_index;
            int16_t* blk = mblocks + static_cast<size_t>(b) * 64u;
            ErrorCode dec_ec = use_fast
                ? reader.template decode_block_fast<CollectStats>(
                    *comp_dc[ci], *ac_tables[step.ac_table_id],
                    dc_pred[ci], blk, msp[b], opt.error_policy, stats)
                : reader.template decode_block_checked<CollectStats>(
                    *comp_dc[ci], *ac_tables[step.ac_table_id],
                    dc_pred[ci], blk, msp[b], opt.error_policy, stats);
            if (dec_ec != ErrorCode::Ok) {
                flush_tail();
                if (recovered_partial_mcu && b > 0u) {
                    clear_missing_blocks(mblocks, msp, b, 6u, 64u);
                    reconstruct_mcu_blocks<IsaTraits, 8u>(
                        mblocks, msp, frame, scan, mx, 3u, 2u, 2u, y_strip_w, c_strip_w,
                        y_out, cb_out, cr_out, 64u);
                    *recovered_partial_mcu = true;
                }
                out_abort_err  = dec_ec;
                out_abort_mcu  = mcu_idx;
                out_abort_comp = ci;
                return false;
            }
        }
        ++tail_cnt;
        if (tail_cnt == 4u) flush_tail();
    }
    flush_tail();
    return true;
}

template <typename IsaTraits, bool CollectStats, unsigned Dct = 8>
LJ_FORCE_INLINE bool decode_mcu_row_batched(SlabBitReader<IsaTraits>& reader,
                                            const ParsedFrame& frame,
                                            const ScanDescription* scan,
                                            const DecodeOptions& opt,
                                            const FastDcTable* const comp_dc[4],
                                            const FastAcTable* const ac_tables[4],
                                            int16_t* single_mcu_buf,
                                            uint32_t my,
                                            uint32_t mcu_cols,
                                            uint8_t num_comp,
                                            uint8_t y_hs,
                                            uint8_t y_vs,
                                            uint32_t y_strip_w,
                                            const uint32_t c_strip_w[3],
                                            BatchKind batch_kind,
                                            int32_t dc_pred[4],
                                            uint16_t& restarts_left,
                                            uint8_t& next_rst_idx,
                                            uint32_t& warnings,
                                            ErrorPolicy rst_marker_policy,
                                            uint8_t* y_out,
                                            int8_t* cb_out,
                                            int8_t* cr_out,
                                            EntropyStats* stats,
                                            ErrorCode& out_abort_err,
                                            uint32_t& out_abort_mcu,
                                            uint16_t& out_abort_comp,
                                            TileEmitCtx* tile_ctx = nullptr,
                                            bool* recovered_partial_mcu = nullptr,
                                            uint32_t first_mx = 0,
                                            uint32_t end_mx = UINT32_MAX,
                                            uint32_t first_batch_limit = 4u) noexcept {
    uint32_t mx = first_mx;
    end_mx = (std::min)(mcu_cols, end_mx);

    // Scalar concealment keeps every complete block before the first entropy error.
    auto recover_partial = [&](int16_t* blocks, BlockSparsity* sp, uint8_t complete, size_t stride) noexcept {
        if (complete == 0u) return;
        clear_missing_blocks(blocks, sp, complete, scan->mcu_blocks, stride);
        reconstruct_mcu_blocks<IsaTraits, Dct>(blocks, sp, frame, scan, mx, num_comp, y_hs, y_vs, y_strip_w,
                                          c_strip_w, y_out, cb_out, cr_out, stride);
        *recovered_partial_mcu = true;
    };

    if (batch_kind != BatchKind::None) {
        constexpr uint32_t kBatchMcus = 4u;
        alignas(64) int16_t batch_blocks[kBatchMcus * 6u * 64u + 64u];
        BlockSparsity batch_sp[kBatchMcus * 6u];
        const uint8_t yt_ac_id = scan->mcu_schedule[0].ac_table_id;
        const QuantTableData& qy_d = frame.comp_latched_q[0];

        while (mx < end_mx) {
            uint32_t max_n = end_mx - mx;
            if (max_n > kBatchMcus) max_n = kBatchMcus;
            if (mx == first_mx && max_n > first_batch_limit) max_n = first_batch_limit;
            if (scan->restart_interval > 0u) {
                if (restarts_left == 0u) {
                    if (!reader.consume_restart_marker(next_rst_idx, rst_marker_policy, warnings)) {
                        out_abort_err  = ErrorCode::TruncatedInput;
                        out_abort_mcu  = my * mcu_cols + mx;
                        out_abort_comp = 0;
                        return false;
                    }
                    next_rst_idx  = static_cast<uint8_t>((next_rst_idx + 1u) & 7u);
                    restarts_left = scan->restart_interval;
                    dc_pred[0] = dc_pred[1] = dc_pred[2] = dc_pred[3] = 0;
                }
                if (max_n > restarts_left) max_n = restarts_left;
            }

            // The batch reader publishes sparsity only after decoding an entire block.
            constexpr auto pending = static_cast<BlockSparsity>(0xffu);
            if (recovered_partial_mcu) std::fill_n(batch_sp, kBatchMcus * 6u, pending);
            ErrorCode batch_err = ErrorCode::Ok;
            uint16_t  batch_comp = 0;
            uint32_t  done = 0;
            if (batch_kind == BatchKind::Y420) {
                const uint8_t cbt_ac_id = scan->mcu_schedule[4].ac_table_id;
                const uint8_t crt_ac_id = scan->mcu_schedule[5].ac_table_id;
                done = reader.template decode_420_batch_fast<CollectStats, (Dct == 1)>(
                    *comp_dc[0], *ac_tables[yt_ac_id],
                    *comp_dc[1], *ac_tables[cbt_ac_id],
                    *comp_dc[2], *ac_tables[crt_ac_id],
                    dc_pred, batch_blocks, batch_sp, max_n,
                    opt.error_policy, stats, batch_err, batch_comp);
                if constexpr (Dct == 8) {
                    if (done > 0u) {
                        IsaTraits::idct_420_batch(
                            batch_blocks, batch_sp,
                            qy_d, frame.comp_latched_q[1], frame.comp_latched_q[2],
                            y_out + static_cast<size_t>(mx) * 16u,
                            cb_out + static_cast<size_t>(mx) * 8u,
                            cr_out + static_cast<size_t>(mx) * 8u,
                            y_strip_w, c_strip_w[1], done);
                    }
                }
            } else if (batch_kind == BatchKind::Y422) {
                const uint8_t cbt_ac_id = scan->mcu_schedule[2].ac_table_id;
                const uint8_t crt_ac_id = scan->mcu_schedule[3].ac_table_id;
                done = reader.template decode_422_batch_fast<CollectStats, (Dct == 1)>(
                    *comp_dc[0], *ac_tables[yt_ac_id],
                    *comp_dc[1], *ac_tables[cbt_ac_id],
                    *comp_dc[2], *ac_tables[crt_ac_id],
                    dc_pred, batch_blocks, batch_sp, max_n,
                    opt.error_policy, stats, batch_err, batch_comp);
                if constexpr (Dct == 8) {
                    if (done > 0u) {
                        IsaTraits::idct_422_batch(
                            batch_blocks, batch_sp,
                            qy_d, frame.comp_latched_q[1], frame.comp_latched_q[2],
                            y_out + static_cast<size_t>(mx) * 16u,
                            cb_out + static_cast<size_t>(mx) * 8u,
                            cr_out + static_cast<size_t>(mx) * 8u,
                            y_strip_w, c_strip_w[1], done);
                    }
                }
            } else if (batch_kind == BatchKind::Y444) {
                const uint8_t cbt_ac_id = scan->mcu_schedule[1].ac_table_id;
                const uint8_t crt_ac_id = scan->mcu_schedule[2].ac_table_id;
                done = reader.template decode_444_batch_fast<CollectStats, (Dct == 1)>(
                    *comp_dc[0], *ac_tables[yt_ac_id],
                    *comp_dc[1], *ac_tables[cbt_ac_id],
                    *comp_dc[2], *ac_tables[crt_ac_id],
                    dc_pred, batch_blocks, batch_sp, max_n,
                    opt.error_policy, stats, batch_err, batch_comp);
                if constexpr (Dct == 8) {
                    if (done > 0u) {
                        if constexpr (IsaTraits::kSupportsDirect444) {
                            if (done == 4u &&
                                tile_ctx != nullptr &&
                                tile_ctx->r_begin == 0u &&
                                tile_ctx->r_end == 8u &&
                                tile_ctx->x_emitted == mx * 8u &&
                                (mx * 8u + 32u) <= tile_ctx->out_w &&
                                IsaTraits::supports_direct_packed_fmt(tile_ctx->fmt)) {
                                const uint32_t bpp = (tile_ctx->fmt == PixelFormat::RGB24 ||
                                                      tile_ctx->fmt == PixelFormat::BGR24) ? 3u : 4u;
                                uint8_t* dst_p = tile_ctx->dst_base +
                                    static_cast<size_t>(tile_ctx->y_base) * tile_ctx->dst_stride +
                                    static_cast<size_t>(tile_ctx->x_emitted) * bpp;
                                IsaTraits::idct_444_direct_packed(
                                    batch_blocks, batch_sp,
                                    qy_d, frame.comp_latched_q[1], frame.comp_latched_q[2],
                                    dst_p, tile_ctx->dst_stride, tile_ctx->fmt, tile_ctx->use_nt);
                                tile_ctx->x_emitted += 32u;
                            } else {
                                IsaTraits::idct_444_batch(
                                    batch_blocks, batch_sp,
                                    qy_d, frame.comp_latched_q[1], frame.comp_latched_q[2],
                                    y_out + static_cast<size_t>(mx) * 8u,
                                    cb_out + static_cast<size_t>(mx) * 8u,
                                    cr_out + static_cast<size_t>(mx) * 8u,
                                    y_strip_w, c_strip_w[1], done);
                            }
                        } else {
                            IsaTraits::idct_444_batch(
                                batch_blocks, batch_sp,
                                qy_d, frame.comp_latched_q[1], frame.comp_latched_q[2],
                                y_out + static_cast<size_t>(mx) * 8u,
                                cb_out + static_cast<size_t>(mx) * 8u,
                                cr_out + static_cast<size_t>(mx) * 8u,
                                y_strip_w, c_strip_w[1], done);
                        }
                    }
                }
            } else {
                done = reader.template decode_gray_batch_fast<CollectStats, (Dct == 1)>(
                    *comp_dc[0], *ac_tables[yt_ac_id],
                    dc_pred[0], batch_blocks, batch_sp, max_n,
                    opt.error_policy, stats, batch_err);
                if constexpr (Dct == 8) {
                    if (done > 0u) {
                        IsaTraits::idct_gray_batch(
                            batch_blocks, batch_sp,
                            qy_d,
                            y_out + static_cast<size_t>(mx) * 8u,
                            y_strip_w, done);
                    }
                }
            }

            if constexpr (Dct != 8) {
                reconstruct_reduced_mcus<IsaTraits, Dct>(batch_blocks, batch_sp, 64u, frame, scan, mx, done, y_hs, y_vs,
                                                 y_strip_w, c_strip_w, y_out, cb_out, cr_out);
            }

            if (scan->restart_interval > 0u) {
                restarts_left = static_cast<uint16_t>(restarts_left - done);
            }
            mx += done;

            check_emit_tile<IsaTraits>(tile_ctx, mx);

            if (batch_err != ErrorCode::Ok) {
                if (recovered_partial_mcu) {
                    const size_t off = static_cast<size_t>(done) * scan->mcu_blocks;
                    uint8_t complete = 0;
                    while (complete < scan->mcu_blocks && batch_sp[off + complete] != pending) ++complete;
                    recover_partial(batch_blocks + off * 64u, batch_sp + off, complete, 64u);
                }
                out_abort_err  = batch_err;
                out_abort_mcu  = my * mcu_cols + mx;
                out_abort_comp = batch_comp;
                return false;
            }
            if (done < max_n) {
                if constexpr (Dct == 8u) {
                    if (batch_kind == BatchKind::Y420 && mx < end_mx) {
                        if (!decode_y420_tail_batched<IsaTraits, CollectStats>(
                                reader, frame, scan, opt, comp_dc, ac_tables,
                                batch_blocks, batch_sp, my, mx, end_mx, mcu_cols,
                                y_strip_w, c_strip_w, dc_pred, restarts_left, next_rst_idx,
                                warnings, rst_marker_policy, y_out, cb_out, cr_out, stats,
                                out_abort_err, out_abort_mcu, out_abort_comp, tile_ctx, recovered_partial_mcu)) {
                            return false;
                        }
                        if (mx >= end_mx) return true;
                    }
                }
                break;
            }
        }
    }

    for (; mx < end_mx; ++mx) {
        const uint32_t mcu_idx = my * mcu_cols + mx;
        if (scan->restart_interval > 0u) {
            if (restarts_left == 0u) {
                if (!reader.consume_restart_marker(next_rst_idx, rst_marker_policy, warnings)) {
                    out_abort_err  = ErrorCode::TruncatedInput;
                    out_abort_mcu  = mcu_idx;
                    out_abort_comp = 0;
                    return false;
                }
                next_rst_idx  = static_cast<uint8_t>((next_rst_idx + 1u) & 7u);
                restarts_left = scan->restart_interval;
                dc_pred[0] = dc_pred[1] = dc_pred[2] = dc_pred[3] = 0;
            }
            --restarts_left;
        }

        BlockSparsity sparsities[10]{};
        for (uint8_t b = 0; b < scan->mcu_blocks; ++b) {
            reader.ensure_block_slab();
            const bool use_fast = reader.has_fast_block_margin();
            const ScanBlockStep& step = scan->mcu_schedule[b];
            const uint8_t ci = step.comp_index;
            int16_t* blk = single_mcu_buf + static_cast<size_t>(b) * 96u;
            ErrorCode dec_ec = use_fast
                ? reader.template decode_block_fast<CollectStats>(
                    *comp_dc[ci], *ac_tables[step.ac_table_id],
                    dc_pred[ci], blk, sparsities[b], opt.error_policy, stats)
                : reader.template decode_block_checked<CollectStats>(
                    *comp_dc[ci], *ac_tables[step.ac_table_id],
                    dc_pred[ci], blk, sparsities[b], opt.error_policy, stats);
            if (dec_ec != ErrorCode::Ok) {
                if (recovered_partial_mcu) recover_partial(single_mcu_buf, sparsities, b, 96u);
                out_abort_err  = dec_ec;
                out_abort_mcu  = mcu_idx;
                out_abort_comp = ci;
                return false;
            }
        }

        reconstruct_mcu_blocks<IsaTraits, Dct>(
            single_mcu_buf, sparsities, frame, scan, mx,
            num_comp, y_hs, y_vs, y_strip_w, c_strip_w,
            y_out, cb_out, cr_out, 96u);
        check_emit_tile<IsaTraits>(tile_ctx, mx + 1u);
    }
    return true;
}

struct OutputRow420 {
    const ParsedFrame& frame;
    const DecodeOptions& opt;
    HostSurface& dst;
    WorkerStrip& ws;
    size_t stride;
    uint32_t yw = frame.scans_head->mcu_cols * 16u;
    uint32_t cw[3]{0u, yw / 2u, yw / 2u};
    uint32_t ch[3]{0u, 8u, 8u};
    bool planar = dst.format == PixelFormat::PlanarYCbCr8;
    bool semi = is_semi_planar_fmt(dst.format);
    bool multi = planar || semi;
    bool fancy = !multi && opt.upsample == UpsampleMode::Fancy && frame.info.components[1].comp_width > 2u;
    bool pending = false;

    Halo420 previous() const noexcept { return {ws.y_prev_row, ws.c_prev_row[1], ws.c_prev_row[2]}; }

    LJ_FORCE_INLINE TileEmitCtx begin(uint32_t my, bool skip_top = false) const noexcept {
        const uint32_t base = my * 16u;
        const uint32_t rows = fancy && my + 1u < frame.scans_head->mcu_rows
            ? 15u : (std::min)(16u, frame.info.height - base);
        const uint32_t cols = frame.scans_head->mcu_cols;
        return {my, skip_top ? 1u : 0u, rows, base, pending, ws.y_prev_row, ws.y_strip, ws.c_cur, ws.c_prev_row,
                dst.planes[0].data, stride, yw, 3u, 2u, 2u, fancy, opt.use_non_temporal_stores,
                frame.info.components[1].comp_width, frame.info.components[1].comp_height, frame.info.width,
                cw, ch, dst.format, cols, 0u, !multi && cols >= kTileThresholdMcuCols ? kTileStepMcus : 0u};
    }

    template <typename ISA>
    void publish(TileEmitCtx& tile, Halo420 top = {}, Halo420 bottom = {}) noexcept {
        if (planar) {
            emit_planar_mcu_row<ISA>(tile.my, ws.y_strip, yw, 16u, ws.c_cur, cw, ch, dst,
                                     opt.use_non_temporal_stores);
            return;
        }
        if (semi) {
            emit_nv12_mcu_row<ISA>(tile.my, ws.y_strip, yw, 16u, ws.c_cur, cw, 3u, 2u, 2u, dst,
                                   opt.use_non_temporal_stores);
            return;
        }
        flush_tile_tail<ISA>(tile);
        auto copy = [&](Halo420 h, uint32_t r) noexcept {
            std::memcpy(h.y, ws.y_strip + static_cast<size_t>(r) * yw, frame.info.width);
            std::memcpy(h.cb, ws.c_cur[1] + static_cast<size_t>(r / 2u) * cw[1], cw[1]);
            std::memcpy(h.cr, ws.c_cur[2] + static_cast<size_t>(r / 2u) * cw[2], cw[2]);
        };
        if (top.y) copy(top, 0u);
        const bool defer = fancy && tile.my + 1u < frame.scans_head->mcu_rows;
        pending = defer && !bottom.y;
        if (defer) copy(bottom.y ? bottom : previous(), 15u);
    }
};

template <typename ISA>
struct Stream420 {
    OutputRow420& out;
    const FastDcTable* const* dc;
    const FastAcTable* const* ac;
    SlabBitReader<ISA> reader;
    EntropyStats* stats;
    uint32_t& warnings;
    const ScanDescription* scan = out.frame.scans_head;
    const FastAcTable* comp_ac[3]{ac[scan->mcu_schedule[0].ac_table_id], ac[scan->mcu_schedule[4].ac_table_id],
                                  ac[scan->mcu_schedule[5].ac_table_id]};
    int32_t pred[4]{};
    uint16_t restarts_left = scan->restart_interval;
    uint8_t next_rst = 0;
    uint32_t mx = 0;
    uint32_t batch_left = 4u;
    ErrorCode error = ErrorCode::Ok;
    uint32_t abort_mcu = 0;
    uint16_t abort_comp = 0;
    bool recovered_partial = false;

    uint32_t available(uint32_t end) const noexcept {
        return scan->restart_interval ? (std::min)(end - mx, static_cast<uint32_t>(restarts_left)) : end - mx;
    }

    bool enter_interval(uint32_t my) noexcept {
        if (!scan->restart_interval || restarts_left) return true;
        if (!reader.consume_restart_marker(next_rst, out.opt.error_policy, warnings)) {
            error = ErrorCode::TruncatedInput;
            abort_mcu = my * scan->mcu_cols + mx;
            abort_comp = 0;
            return false;
        }
        next_rst = static_cast<uint8_t>((next_rst + 1u) & 7u);
        restarts_left = scan->restart_interval;
        std::fill_n(pred, 4u, 0);
        return true;
    }

    template <bool CollectStats>
    void finish(TileEmitCtx& tile, uint32_t end, ErrorPolicy marker_policy) noexcept {
        if (error != ErrorCode::Ok || mx == end) return;
        bool* recover = out.planar && out.opt.error_policy == ErrorPolicy::Permissive ? &recovered_partial : nullptr;
        if (decode_mcu_row_batched<ISA, CollectStats>(reader, out.frame, scan, out.opt, dc, ac,
                out.ws.mcu_blocks_buf, tile.my, scan->mcu_cols, 3, 2, 2, out.yw, out.cw, BatchKind::Y420,
                pred, restarts_left, next_rst, warnings, marker_policy, out.ws.y_strip, out.ws.c_cur[1],
                out.ws.c_cur[2], stats, error, abort_mcu, abort_comp, &tile, recover, mx, end, batch_left)) {
            mx = end;
        }
        batch_left = 4u;
    }

    void accept(const typename SlabBitReader<ISA>::Batch420Lane& lane, TileEmitCtx& tile, uint32_t target) noexcept {
        WorkerStrip& ws = out.ws;
        if (lane.completed) {
            ISA::idct_420_batch(lane.blocks, lane.sparsity, out.frame.comp_latched_q[0],
                out.frame.comp_latched_q[1], out.frame.comp_latched_q[2], ws.y_strip + mx * 16u,
                ws.c_cur[1] + mx * 8u, ws.c_cur[2] + mx * 8u, out.yw, out.cw[1], lane.completed);
            mx += lane.completed;
            if (scan->restart_interval) restarts_left = static_cast<uint16_t>(restarts_left - lane.completed);
        }
        // A short batch in the partner can split this lane's normal group of
        // four. Keep its original tile publication point, including on errors.
        batch_left = target - lane.completed;
        if (!batch_left || lane.error != ErrorCode::Ok) {
            check_emit_tile<ISA>(&tile, mx);
            batch_left = 4u;
        }
        if (lane.error == ErrorCode::Ok) return;
        error = lane.error;
        abort_mcu = tile.my * scan->mcu_cols + mx;
        abort_comp = scan->mcu_schedule[lane.failed_block].comp_index;
        if (out.planar && out.opt.error_policy == ErrorPolicy::Permissive && lane.failed_block) {
            const size_t offset = static_cast<size_t>(lane.completed) * 6u;
            int16_t* blocks = lane.blocks + offset * 64u;
            BlockSparsity* sp = lane.sparsity + offset;
            clear_missing_blocks(blocks, sp, lane.failed_block, 6u, 64u);
            reconstruct_mcu_blocks<ISA>(blocks, sp, out.frame, scan, mx, 3, 2, 2, out.yw, out.cw,
                                        ws.y_strip, ws.c_cur[1], ws.c_cur[2], 64u);
            recovered_partial = true;
        }
    }
};

template <typename ISA, bool CollectStats>
LJ_NOINLINE void decode_pair_prefix_420(Stream420<ISA>& a, TileEmitCtx& ta, uint32_t end_a,
                                        Stream420<ISA>& b, TileEmitCtx& tb, uint32_t end_b) noexcept {
    using Reader = SlabBitReader<ISA>;
    constexpr uint32_t batch = 4;
    struct Coefficients {
        int16_t blocks[batch * 6u * 64u + 64u];
        BlockSparsity sp[batch * 6u];
    };
    alignas(64) Coefficients ca;
    alignas(64) Coefficients cb;
    typename Reader::Batch420Lane la{a.reader, a.dc, a.comp_ac, a.pred, ca.blocks, ca.sp, a.out.opt.error_policy, a.stats};
    typename Reader::Batch420Lane lb{b.reader, b.dc, b.comp_ac, b.pred, cb.blocks, cb.sp, b.out.opt.error_policy, b.stats};
    while (a.mx < end_a && b.mx < end_b && a.error == ErrorCode::Ok && b.error == ErrorCode::Ok) {
        if (!a.enter_interval(ta.my) || !b.enter_interval(tb.my)) break;
        const uint32_t target_a = (std::min)(a.batch_left, a.available(end_a));
        const uint32_t target_b = (std::min)(b.batch_left, b.available(end_b));
        const uint32_t n = (std::min)(target_a, target_b);
        const uint32_t paired = Reader::template decode_2stream_420_batch_fast<CollectStats>(la, lb, n);
        a.accept(la, ta, target_a);
        b.accept(lb, tb, target_b);
        if (paired < n) break;
    }
}

} // namespace detail
} // namespace litejpeg::kernels::common
