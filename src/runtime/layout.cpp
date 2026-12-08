// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "litejpeg/types.hpp"

#include <algorithm>
#include <utility>

namespace litejpeg {
namespace {

OutputLayout make_layout(const ImageInfo& info, const DecodeOptions& opt,
                         size_t alignment, bool device, uint32_t pitch) noexcept {
    const uint32_t scale = static_cast<uint32_t>(opt.scale);
    const uint32_t bpp = pixel_format_sample_bytes(opt.format);
    if (!info.width || !info.height || !alignment || !bpp ||
        (scale != 1 && scale != 2 && scale != 4 && scale != 8)) return {};

    const bool planar = opt.format == PixelFormat::PlanarYCbCr8;
    if (planar && (info.num_components != 3 || !info.max_h_samp || !info.max_v_samp)) return {};
    if (planar && opt.auto_orient && info.exif_orientation >= 2u && info.exif_orientation <= 8u) return {};
    OutputLayout layout{};
    layout.format = opt.format;
    uint32_t base_w = static_cast<uint32_t>(layout_detail::ceil_div(info.width, scale));
    uint32_t base_h = static_cast<uint32_t>(layout_detail::ceil_div(info.height, scale));
    if (opt.auto_orient && info.exif_orientation >= 5u && info.exif_orientation <= 8u) {
        std::swap(base_w, base_h);
    }
    layout.width = base_w;
    layout.height = base_h;
    const auto& r = opt.region;
    if (r.empty()) {
        if (r.x || r.y) return {};
    } else {
        if (!r.width || !r.height || r.x > layout.width || r.width > layout.width - r.x ||
            r.y > layout.height || r.height > layout.height - r.y) return {};
        if (is_semi_planar(opt.format) && ((r.x | r.y) & 1u)) return {};
        layout.width = r.width;
        layout.height = r.height;
    }
    layout.num_planes = pixel_format_plane_count(opt.format);
    const uint32_t y_pitch = pitch < layout.width ? layout.width : pitch;
    for (uint8_t i = 0; i < layout.num_planes; ++i) {
        uint32_t w = layout.width;
        uint32_t h = layout.height;
        if (is_semi_planar(opt.format) && i == 1) {
            if (w == UINT32_MAX) return {};
            w = (w + 1u) & ~1u;
            h = static_cast<uint32_t>(layout_detail::ceil_div(h, 2));
        }
        if (planar) {
            const auto& c = info.components[i];
            if (!c.h_samp || c.h_samp > info.max_h_samp || !c.v_samp || c.v_samp > info.max_v_samp) return {};
            uint32_t dct = 8u / scale;
            if (!device) {
                const uint32_t rh = uint32_t{info.max_h_samp} / c.h_samp;
                const uint32_t rv = uint32_t{info.max_v_samp} / c.v_samp;
                dct *= rh < rv ? rh : rv;
                if (dct > 8u) dct = 8u;
            }
            w = layout_detail::component_extent(info.width, c.h_samp, info.max_h_samp, dct);
            h = layout_detail::component_extent(info.height, c.v_samp, info.max_v_samp, dct);
            if (!r.empty()) {
                const auto hx = info.max_h_samp * (8u / scale);
                const auto vy = info.max_v_samp * (8u / scale);
                const auto dx = c.h_samp * dct;
                const auto dy = c.v_samp * dct;
                if (uint64_t{r.x} * dx % hx || uint64_t{r.y} * dy % vy) return {};
                w = static_cast<uint32_t>(layout_detail::ceil_div(uint64_t{r.width} * dx, hx));
                h = static_cast<uint32_t>(layout_detail::ceil_div(uint64_t{r.height} * dy, vy));
            }
        }
        const uint64_t row = uint64_t{w} * bpp;
        if (row > SIZE_MAX) return {};
        size_t stride = static_cast<size_t>(row);
        if (device) {
            if (planar) {
                stride = i == 0 ? y_pitch
                                : static_cast<size_t>(layout_detail::ceil_div(uint64_t{y_pitch} * w, layout.width));
            } else if (is_semi_planar(opt.format)) {
                stride = (std::max)(stride, static_cast<size_t>(y_pitch));
            } else if (stride < pitch) {
                stride = pitch;
            }
            if (stride > UINT32_MAX) return {};
        } else if (const size_t rem = stride % alignment) {
            const size_t pad = alignment - rem;
            if (stride > SIZE_MAX - pad) return {};
            stride += pad;
        }
        if (stride > (SIZE_MAX - layout.total_bytes) / h) return {};
        const size_t bytes = stride * h;
        layout.planes[i] = {layout.total_bytes, stride, bytes, w, h};
        layout.total_bytes += bytes;
    }
    return layout;
}

DeviceSurface make_device_surface(DeviceHandleType type, uint64_t handle, const OutputLayout& layout,
                                  uint64_t device_id, void* completion_fence, bool check_addr_wrap) noexcept {
    const auto& y = layout.planes[0];
    const bool semi = is_semi_planar(layout.format);
    const auto bpp = pixel_format_sample_bytes(layout.format);
    if (!handle || !bpp || !layout.width || !layout.height || !layout.total_bytes ||
        layout.num_planes != pixel_format_plane_count(layout.format) || y.width != layout.width || y.height != layout.height ||
        y.stride_bytes > UINT32_MAX || y.stride_bytes < uint64_t{y.width} * bpp ||
        (check_addr_wrap && layout.total_bytes - 1u > UINT64_MAX - handle)) return {};

    // Device surfaces carry only the first pitch. Accept a layout only if
    // its remaining pitches and offsets can be reproduced by the backend.
    size_t offset = 0;
    for (uint8_t i = 0; i < layout.num_planes; ++i) {
        const auto& p = layout.planes[i];
        if (semi && i == 1 && (p.width != layout_detail::ceil_div(layout.width, 2) * 2 ||
                               p.height != layout_detail::ceil_div(layout.height, 2))) return {};
        const auto pitch = semi ? (std::max)(y.stride_bytes, static_cast<size_t>(p.width)) :
                           layout_detail::ceil_div(uint64_t{y.stride_bytes} * p.width, layout.width);
        if (!p.width || !p.height || p.stride_bytes != pitch || p.offset_bytes != offset ||
            pitch > (layout.total_bytes - offset) / p.height ||
            p.size_bytes != p.stride_bytes * p.height) return {};
        offset += p.size_bytes;
    }
    if (offset != layout.total_bytes) return {};
    return {type, handle, device_id, layout.width, layout.height,
            static_cast<uint32_t>(layout.planes[0].stride_bytes), layout.format, completion_fence};
}

} // namespace

OutputLayout compute_output_layout(const ImageInfo& info, const DecodeOptions& opt,
                                   size_t row_alignment) noexcept {
    return make_layout(info, opt, row_alignment, false, 0);
}

OutputLayout compute_device_layout(const ImageInfo& info, const DecodeOptions& opt,
                                   uint32_t y_pitch_bytes) noexcept {
    return make_layout(info, opt, 1, true, y_pitch_bytes);
}

HostSurface HostSurface::from_contiguous(uint8_t* data, size_t size_bytes,
                                         const OutputLayout& layout) noexcept {
    const HostSurface empty{layout.format, 0, {}};
    const auto bpp = pixel_format_sample_bytes(layout.format);
    if (!data || !bpp || !layout.width || !layout.height || size_bytes < layout.total_bytes ||
        layout.num_planes != pixel_format_plane_count(layout.format)) return empty;
    if (is_semi_planar(layout.format) &&
        (layout.planes[0].width != layout.width || layout.planes[0].height != layout.height ||
         layout.planes[1].width != layout_detail::ceil_div(layout.width, 2) * 2 ||
         layout.planes[1].height != layout_detail::ceil_div(layout.height, 2))) return empty;
    HostSurface surface{layout.format, layout.num_planes, {}};
    size_t end = 0;
    for (uint8_t i = 0; i < layout.num_planes; ++i) {
        const auto& p = layout.planes[i];
        const uint64_t row = uint64_t{p.width} * bpp;
        if (!row || !p.height || row > p.stride_bytes || row > p.size_bytes ||
            p.height - 1u > (p.size_bytes - row) / p.stride_bytes ||
            p.offset_bytes < end || p.offset_bytes > layout.total_bytes ||
            p.size_bytes > layout.total_bytes - p.offset_bytes) return empty;
        end = p.offset_bytes + p.size_bytes;
        surface.planes[i] = {data + p.offset_bytes, p.size_bytes, p.stride_bytes, p.width, p.height};
    }
    return surface;
}

HostSurface HostSurface::from_planar(uint8_t* y, size_t y_stride, uint8_t* cb, size_t cb_stride,
                                     uint8_t* cr, size_t cr_stride, const ImageInfo& info,
                                     ScaleFactor scale) noexcept {
    const auto layout = compute_output_layout(info, DecodeOptions::fast_planar_yuv().with_scale(scale));
    const HostSurface empty{PixelFormat::PlanarYCbCr8, 0, {}};
    if (!y || !cb || !cr || !layout.num_planes) return empty;
    uint8_t* const data[] = {y, cb, cr};
    const size_t strides[] = {y_stride, cb_stride, cr_stride};
    HostSurface surface{layout.format, layout.num_planes, {}};
    for (uint8_t i = 0; i < layout.num_planes; ++i) {
        const auto& p = layout.planes[i];
        const size_t stride = strides[i] ? strides[i] : p.width;
        if (stride < p.width || p.height - 1u > (SIZE_MAX - p.width) / stride) return empty;
        const size_t extent = (p.height - 1u) * stride + p.width;
        surface.planes[i] = {data[i], extent, stride, p.width, p.height};
    }
    return surface;
}

HostSurface HostSurface::from_semi_planar(uint8_t* y, size_t y_stride, uint8_t* uv,
                                          size_t uv_stride, const ImageInfo& info,
                                          ScaleFactor scale, bool nv21) noexcept {
    const auto layout = compute_output_layout(info, DecodeOptions::fast_nv12(nv21).with_scale(scale));
    HostSurface surface{nv21 ? PixelFormat::NV21 : PixelFormat::NV12, 0, {}};
    if (!y || !uv || layout.num_planes != 2) return surface;
    for (unsigned i = 0; i < 2; ++i) {
        const auto& p = layout.planes[i];
        size_t stride = i ? uv_stride : y_stride;
        if (!stride) stride = p.width;
        if (stride < p.width || p.height - 1u > (SIZE_MAX - p.width) / stride) return surface;
        surface.planes[i] = {i ? uv : y, (p.height - 1u) * stride + p.width, stride, p.width, p.height};
    }
    surface.num_planes = 2;
    return surface;
}

DeviceSurface DeviceSurface::from_cuda(uint64_t dev_ptr, const OutputLayout& layout,
                                       uint64_t device_id, void* completion_fence) noexcept {
    return make_device_surface(DeviceHandleType::CudaDevicePtr, dev_ptr, layout, device_id, completion_fence, true);
}

DeviceSurface DeviceSurface::from_vulkan_buffer(uint64_t vk_buffer, const OutputLayout& layout,
                                                uint64_t device_id, void* completion_fence) noexcept {
    return make_device_surface(DeviceHandleType::VulkanBuffer, vk_buffer, layout, device_id, completion_fence, false);
}

} // namespace litejpeg
