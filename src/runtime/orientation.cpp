// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "runtime/orientation.hpp"
#include "kernels/x86/avx2_kernels.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>

namespace litejpeg::runtime_detail {

namespace {

inline void map_inv_d4(uint32_t xd, uint32_t yd, uint32_t sw, uint32_t sh,
                       uint8_t orientation, uint32_t& xs, uint32_t& ys) noexcept {
    switch (orientation) {
        case 2u: xs = sw - 1u - xd; ys = yd;            break;
        case 3u: xs = sw - 1u - xd; ys = sh - 1u - yd;  break;
        case 4u: xs = xd;           ys = sh - 1u - yd;  break;
        case 5u: xs = yd;           ys = xd;            break;
        case 6u: xs = yd;           ys = sh - 1u - xd;  break;
        case 7u: xs = sw - 1u - yd; ys = sh - 1u - xd;  break;
        case 8u: xs = sw - 1u - yd; ys = xd;            break;
        default: xs = xd;           ys = yd;            break;
    }
}

template <size_t Bpp, uint8_t Orient>
void orient_plane_transposed(const uint8_t* src, size_t src_stride, uint32_t src_x0, uint32_t src_y0,
                             uint32_t full_sw, uint32_t full_sh,
                             uint32_t dst_x0, uint32_t dst_y0, uint32_t dst_w, uint32_t y_begin, uint32_t y_end,
                             uint8_t* dst, size_t dst_stride,
                             const kernels::common::BufferedKernels* kernels) noexcept {
    // Orientations 5..8 swap X/Y: specialize orientation outside inner tile loops with zero branch/switch per pixel.
    constexpr uint32_t kTile = 32u;
    constexpr uint32_t kBlk = (Bpp == 1u) ? 16u : 8u;
    alignas(64) uint8_t row_tile[kTile * Bpp]{};
    const ptrdiff_t sstep = (Orient == 6u || Orient == 7u)
        ? -static_cast<ptrdiff_t>(src_stride) : static_cast<ptrdiff_t>(src_stride);
    const ptrdiff_t dstep = (Orient == 7u || Orient == 8u)
        ? -static_cast<ptrdiff_t>(dst_stride) : static_cast<ptrdiff_t>(dst_stride);

    for (uint32_t ty = y_begin; ty < y_end; ty += kTile) {
        const uint32_t th = (std::min)(kTile, y_end - ty);
        for (uint32_t tx = 0u; tx < dst_w; tx += kTile) {
            const uint32_t tw = (std::min)(kTile, dst_w - tx);
            const uint32_t xd0 = dst_x0 + tx;
            const size_t ys0_rel = (Orient == 6u || Orient == 7u)
                ? static_cast<size_t>((full_sh - 1u - xd0) - src_y0)
                : static_cast<size_t>(xd0 - src_y0);

            auto scalar_rows = [&](uint32_t y0, uint32_t y1, uint32_t x0, uint32_t x1) noexcept {
                const uint32_t len = x1 - x0;
                for (uint32_t y = y0; y < y1; ++y) {
                    const uint32_t yd = dst_y0 + ty + y;
                    const uint32_t xs = (Orient == 5u || Orient == 6u) ? yd : (full_sw - 1u - yd);
                    const uint8_t* col_base = src + static_cast<size_t>(xs - src_x0) * Bpp;
                    for (uint32_t x = x0; x < x1; ++x) {
                        const size_t y_idx = (Orient == 6u || Orient == 7u) ? (ys0_rel - x) : (ys0_rel + x);
                        std::memcpy(row_tile + static_cast<size_t>(x - x0) * Bpp,
                                    col_base + y_idx * src_stride, Bpp);
                    }
                    std::memcpy(dst + static_cast<size_t>(ty + y) * dst_stride + static_cast<size_t>(tx + x0) * Bpp,
                                row_tile, static_cast<size_t>(len) * Bpp);
                }
            };

            if (!kernels || tw < kBlk || th < kBlk) {
                scalar_rows(0u, th, 0u, tw);
                continue;
            }

            const uint32_t by_end = th - (th % kBlk);
            const uint32_t bx_end = tw - (tw % kBlk);
            for (uint32_t by = 0u; by < by_end; by += kBlk) {
                const uint32_t xs_left = (Orient == 5u || Orient == 6u)
                    ? (dst_y0 + ty + by - src_x0)
                    : (full_sw - (dst_y0 + ty + by + kBlk) - src_x0);
                uint8_t* const d_row_base = dst + static_cast<size_t>(
                    (Orient == 7u || Orient == 8u) ? (ty + by + kBlk - 1u) : (ty + by)) * dst_stride;
                for (uint32_t bx = 0u; bx < bx_end; bx += kBlk) {
                    const size_t ys_start = (Orient == 6u || Orient == 7u)
                        ? (ys0_rel - bx) : (ys0_rel + bx);
                    const uint8_t* const stl = src + ys_start * src_stride + static_cast<size_t>(xs_left) * Bpp;
                    uint8_t* const dtl = d_row_base + static_cast<size_t>(tx + bx) * Bpp;
                    if constexpr (Bpp == 1u) {
                        kernels->orient_transpose_16x16_u8(stl, sstep, dtl, dstep);
                    } else {
                        kernels->orient_transpose_8x8(stl, sstep, dtl, dstep, Bpp);
                    }
                }
            }
            if (bx_end < tw) scalar_rows(0u, by_end, bx_end, tw);
            if (by_end < th) scalar_rows(by_end, th, 0u, tw);
        }
    }
}

template <size_t Bpp>
void orient_plane_bpp(const uint8_t* src, size_t src_stride, uint32_t src_x0, uint32_t src_y0,
                      uint32_t full_sw, uint32_t full_sh, uint8_t orientation,
                      uint32_t dst_x0, uint32_t dst_y0, uint32_t dst_w, uint32_t y_begin, uint32_t y_end,
                      uint8_t* dst, size_t dst_stride,
                      const kernels::common::BufferedKernels* kernels) noexcept {
    if (dst_w == 0u || y_begin >= y_end || full_sw == 0u || full_sh == 0u) return;

    if (orientation == 1u || orientation == 4u) {
        for (uint32_t y = y_begin; y < y_end; ++y) {
            const uint32_t yd = dst_y0 + y;
            const uint32_t ys = (orientation == 4u) ? (full_sh - 1u - yd) : yd;
            const uint8_t* srow = src + static_cast<size_t>(ys - src_y0) * src_stride +
                                  static_cast<size_t>(dst_x0 - src_x0) * Bpp;
            std::memcpy(dst + static_cast<size_t>(y) * dst_stride, srow, static_cast<size_t>(dst_w) * Bpp);
        }
        return;
    }

    if (orientation == 2u || orientation == 3u) {
        const size_t x_slice_off = static_cast<size_t>(full_sw - dst_x0 - dst_w - src_x0) * Bpp;
        for (uint32_t y = y_begin; y < y_end; ++y) {
            const uint32_t yd = dst_y0 + y;
            const uint32_t ys = (orientation == 3u) ? (full_sh - 1u - yd) : yd;
            const uint8_t* srow = src + static_cast<size_t>(ys - src_y0) * src_stride;
            uint8_t* drow = dst + static_cast<size_t>(y) * dst_stride;
            if (kernels) {
                kernels->orient_reverse_row(srow + x_slice_off, drow, dst_w, Bpp);
            } else {
                for (uint32_t x = 0u; x < dst_w; ++x) {
                    const uint32_t xs = full_sw - 1u - (dst_x0 + x);
                    std::memcpy(drow + static_cast<size_t>(x) * Bpp,
                                srow + static_cast<size_t>(xs - src_x0) * Bpp, Bpp);
                }
            }
        }
        return;
    }

    switch (orientation) {
        case 5u: orient_plane_transposed<Bpp, 5u>(src, src_stride, src_x0, src_y0, full_sw, full_sh, dst_x0, dst_y0, dst_w, y_begin, y_end, dst, dst_stride, kernels); break;
        case 6u: orient_plane_transposed<Bpp, 6u>(src, src_stride, src_x0, src_y0, full_sw, full_sh, dst_x0, dst_y0, dst_w, y_begin, y_end, dst, dst_stride, kernels); break;
        case 7u: orient_plane_transposed<Bpp, 7u>(src, src_stride, src_x0, src_y0, full_sw, full_sh, dst_x0, dst_y0, dst_w, y_begin, y_end, dst, dst_stride, kernels); break;
        case 8u: orient_plane_transposed<Bpp, 8u>(src, src_stride, src_x0, src_y0, full_sw, full_sh, dst_x0, dst_y0, dst_w, y_begin, y_end, dst, dst_stride, kernels); break;
        default: break;
    }
}

void orient_plane_range(size_t bpp, const uint8_t* src, size_t src_stride, uint32_t src_x0, uint32_t src_y0,
                        uint32_t full_sw, uint32_t full_sh, uint8_t orientation,
                        uint32_t dst_x0, uint32_t dst_y0, uint32_t dst_w, uint32_t y_begin, uint32_t y_end,
                        uint8_t* dst, size_t dst_stride,
                        const kernels::common::BufferedKernels* kernels) noexcept {
    switch (bpp) {
        case 1u: orient_plane_bpp<1u>(src, src_stride, src_x0, src_y0, full_sw, full_sh, orientation, dst_x0, dst_y0, dst_w, y_begin, y_end, dst, dst_stride, kernels); break;
        case 2u: orient_plane_bpp<2u>(src, src_stride, src_x0, src_y0, full_sw, full_sh, orientation, dst_x0, dst_y0, dst_w, y_begin, y_end, dst, dst_stride, kernels); break;
        case 3u: orient_plane_bpp<3u>(src, src_stride, src_x0, src_y0, full_sw, full_sh, orientation, dst_x0, dst_y0, dst_w, y_begin, y_end, dst, dst_stride, kernels); break;
        case 4u: orient_plane_bpp<4u>(src, src_stride, src_x0, src_y0, full_sw, full_sh, orientation, dst_x0, dst_y0, dst_w, y_begin, y_end, dst, dst_stride, kernels); break;
        case 6u: orient_plane_bpp<6u>(src, src_stride, src_x0, src_y0, full_sw, full_sh, orientation, dst_x0, dst_y0, dst_w, y_begin, y_end, dst, dst_stride, kernels); break;
        default: break;
    }
}

void orient_plane_dispatch(size_t bpp, const uint8_t* src, size_t src_stride, uint32_t src_x0, uint32_t src_y0,
                           uint32_t full_sw, uint32_t full_sh, uint8_t orientation,
                           uint32_t dst_x0, uint32_t dst_y0, uint32_t dst_w, uint32_t dst_h,
                           uint8_t* dst, size_t dst_stride, IExecutor* exec,
                           const kernels::common::BufferedKernels* kernels) noexcept {
    const bool use_mt = exec && exec->max_concurrency() > 1u && dst_h >= 64u && dst_w > 0u;
    if (!use_mt) {
        orient_plane_range(bpp, src, src_stride, src_x0, src_y0, full_sw, full_sh, orientation,
                           dst_x0, dst_y0, dst_w, 0u, dst_h, dst, dst_stride, kernels);
        return;
    }
    const uint32_t band_gran = (orientation >= 5u) ? 32u : 1u;
    const uint32_t units = (dst_h + band_gran - 1u) / band_gran;
    const uint32_t min_per = (orientation >= 5u) ? 1u : 32u;
    const uint32_t stripes = (std::max)(1u, (std::min)({exec->max_concurrency(), units / min_per, ThreadPoolExecutor::kMaxThreads}));
    if (stripes <= 1u) {
        orient_plane_range(bpp, src, src_stride, src_x0, src_y0, full_sw, full_sh, orientation,
                           dst_x0, dst_y0, dst_w, 0u, dst_h, dst, dst_stride, kernels);
        return;
    }
    auto worker = [&](uint32_t first, uint32_t last) noexcept {
        const uint32_t y0 = (std::min)(dst_h, band_gran * (units * first / stripes));
        const uint32_t y1 = (std::min)(dst_h, band_gran * (units * last / stripes));
        if (y0 < y1) {
            orient_plane_range(bpp, src, src_stride, src_x0, src_y0, full_sw, full_sh, orientation,
                               dst_x0, dst_y0, dst_w, y0, y1, dst, dst_stride, kernels);
        }
    };
    exec->parallel_for(stripes, [](void* raw, uint32_t first, uint32_t last, uint32_t) noexcept {
        (*static_cast<decltype(worker)*>(raw))(first, last);
    }, &worker);
}

} // namespace

OrientationPlan make_orientation_plan(const ImageInfo& info, const DecodeOptions& opt, bool semi_planar) noexcept {
    OrientationPlan plan{};
    plan.orientation = (opt.auto_orient && info.exif_orientation >= 2u && info.exif_orientation <= 8u)
        ? info.exif_orientation : 1u;
    plan.active = (plan.orientation >= 2u);
    plan.full_src_w = info.scaled_width;
    plan.full_src_h = info.scaled_height;
    const uint32_t full_dst_w = (plan.orientation >= 5u) ? plan.full_src_h : plan.full_src_w;
    const uint32_t full_dst_h = (plan.orientation >= 5u) ? plan.full_src_w : plan.full_src_h;
    plan.dst_region = opt.region.empty()
        ? DecodeRegion{0u, 0u, full_dst_w, full_dst_h}
        : opt.region;
    if (!plan.active) {
        plan.src_region = opt.region;
        return plan;
    }
    if (opt.region.empty() || plan.full_src_w == 0u || plan.full_src_h == 0u) {
        plan.src_region = {};
        return plan;
    }

    uint32_t x_a = 0u, y_a = 0u, x_b = 0u, y_b = 0u;
    map_inv_d4(plan.dst_region.x, plan.dst_region.y, plan.full_src_w, plan.full_src_h, plan.orientation, x_a, y_a);
    map_inv_d4(plan.dst_region.x + plan.dst_region.width - 1u, plan.dst_region.y + plan.dst_region.height - 1u,
               plan.full_src_w, plan.full_src_h, plan.orientation, x_b, y_b);
    uint32_t x0 = (std::min)(x_a, x_b);
    uint32_t x1 = (std::max)(x_a, x_b);
    uint32_t y0 = (std::min)(y_a, y_b);
    uint32_t y1 = (std::max)(y_a, y_b);
    if (semi_planar) {
        x0 &= ~1u;
        y0 &= ~1u;
    }
    plan.src_region = {x0, y0, x1 - x0 + 1u, y1 - y0 + 1u};
    return plan;
}

void apply_orientation(const HostSurface& src, const OrientationPlan& plan, HostSurface& dst,
                       IExecutor* exec, const kernels::common::BufferedKernels* kernels) noexcept {
    if (!plan.active || dst.num_planes == 0u) return;
    const uint32_t sx0 = plan.src_region.empty() ? 0u : plan.src_region.x;
    const uint32_t sy0 = plan.src_region.empty() ? 0u : plan.src_region.y;
    const size_t bpp = layout_detail::sample_bytes(dst.format);
    orient_plane_dispatch(bpp, src.planes[0].data, src.planes[0].stride_bytes, sx0, sy0,
                          plan.full_src_w, plan.full_src_h, plan.orientation,
                          plan.dst_region.x, plan.dst_region.y, plan.dst_region.width, plan.dst_region.height,
                          dst.planes[0].data, dst.planes[0].stride_bytes, exec, kernels);

    if (layout_detail::semi_planar(dst.format) && dst.num_planes >= 2u && src.num_planes >= 2u) {
        const uint32_t uv_full_sw = static_cast<uint32_t>(layout_detail::ceil_div(plan.full_src_w, 2u));
        const uint32_t uv_full_sh = static_cast<uint32_t>(layout_detail::ceil_div(plan.full_src_h, 2u));
        const uint32_t uv_sx0 = sx0 / 2u;
        const uint32_t uv_sy0 = sy0 / 2u;
        const uint32_t uv_dx0 = plan.dst_region.x / 2u;
        const uint32_t uv_dy0 = plan.dst_region.y / 2u;
        const uint32_t uv_dw = static_cast<uint32_t>(layout_detail::ceil_div(plan.dst_region.width, 2u));
        const uint32_t uv_dh = static_cast<uint32_t>(layout_detail::ceil_div(plan.dst_region.height, 2u));
        orient_plane_dispatch(2u, src.planes[1].data, src.planes[1].stride_bytes, uv_sx0, uv_sy0,
                              uv_full_sw, uv_full_sh, plan.orientation,
                              uv_dx0, uv_dy0, uv_dw, uv_dh,
                              dst.planes[1].data, dst.planes[1].stride_bytes, exec, kernels);
    }
}

} // namespace litejpeg::runtime_detail
