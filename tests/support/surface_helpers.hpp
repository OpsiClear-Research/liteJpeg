#pragma once

#include "litejpeg/types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <vector>

namespace litejpeg::test_support {

inline constexpr uint8_t kPoisonAA = 0xAA;
inline constexpr uint8_t kPoison55 = 0x55;
inline constexpr uint8_t kEdgeSentinel = 0xAD;

inline bool sentinel_intact(std::span<const uint8_t> bytes, uint8_t sentinel = kEdgeSentinel) {
    return std::all_of(bytes.begin(), bytes.end(), [sentinel](uint8_t value) { return value == sentinel; });
}

inline HostSurface make_packed_surface(const ImageInfo& info, PixelFormat format,
                                       std::vector<uint8_t>& pixels, size_t stride, uint8_t fill) {
    pixels.assign(stride * info.height, fill);
    return HostSurface::from_packed(pixels.data(), pixels.size(), info.width, info.height, stride, format);
}

inline DeviceSurface make_cuda_surface(const ImageInfo& info, uint64_t handle, uint32_t pitch,
                                       PixelFormat format) {
    return {DeviceHandleType::CudaDevicePtr, handle, 0, info.width, info.height, pitch, format};
}

inline HostSurface make_planar_surface(const ImageInfo& info, std::vector<uint8_t>& buf,
                                          size_t extra_stride = 0,
                                       std::optional<uint8_t> fill = kEdgeSentinel) {
    HostSurface host{};
    host.format = PixelFormat::PlanarYCbCr8;
    host.num_planes = 3;
    size_t bytes = 0;
    for (size_t c = 0; c < 3; ++c) {
        const auto& comp = info.components[c];
        const size_t stride = comp.comp_width + extra_stride;
        const size_t size = stride * comp.comp_height;
        host.planes[c] = {nullptr, size, stride, comp.comp_width, comp.comp_height};
        bytes += size;
    }
    if (fill) buf.assign(bytes, *fill);
    else buf.resize(bytes);
    size_t offset = 0;
    for (auto& plane : host.planes) {
        plane.data = buf.data() + offset;
        offset += plane.size_bytes;
    }
    return host;
}

// The reference concatenates active rows, including subsampled chroma at its native size.
inline bool matches_tight_reference(const HostSurface& host, const std::vector<uint8_t>& ref) {
    size_t offset = 0;
    for (size_t c = 0; c < host.num_planes; ++c) {
        const auto& plane = host.planes[c];
        const size_t row = host.format == PixelFormat::RGB24 ? plane.width * 3u : plane.width;
        for (uint32_t y = 0; y < plane.height; ++y) {
            const auto* data = plane.data + y * plane.stride_bytes;
            if (row > ref.size() - offset || std::memcmp(data, ref.data() + offset, row) != 0 ||
                !sentinel_intact({data + row, plane.stride_bytes - row}))
                return false;
            offset += row;
        }
    }
    return offset == ref.size();
}

} // namespace litejpeg::test_support
