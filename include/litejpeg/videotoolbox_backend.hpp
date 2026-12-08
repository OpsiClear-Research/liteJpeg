// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "litejpeg/export.h"

#include "litejpeg/device_backend.hpp"

#include <cstdint>

namespace litejpeg {

struct VideoToolboxRuntimeInfo {
    bool available = false;
    bool apple_silicon = false;
};

// Host-side Apple ImageIO / CoreGraphics hardware-accelerated JPEG backend (macOS).
// Zero compile-time framework dependencies: frameworks are resolved dynamically at runtime.
class VideoToolboxBackend final : public IDecodeBackend {
public:
    explicit LITEJPEG_API VideoToolboxBackend(VideoToolboxConfig cfg = {}) noexcept;
    LITEJPEG_API ~VideoToolboxBackend() noexcept override;

    VideoToolboxBackend(const VideoToolboxBackend&) = delete;
    VideoToolboxBackend& operator=(const VideoToolboxBackend&) = delete;

    LITEJPEG_API bool is_available() const noexcept;
    LITEJPEG_API VideoToolboxRuntimeInfo runtime_info() const noexcept;

    LITEJPEG_API BackendTier tier() const noexcept override;
    LITEJPEG_API BackendId id() const noexcept override;
    LITEJPEG_API bool supports(const ImageInfo& info, const DecodeOptions& opt,
                               OutputKind out_kind) const noexcept override;
    LITEJPEG_API BackendCostEstimate estimate_cost(const ImageInfo& info, const DecodeOptions& opt,
                                                   OutputKind out_kind, size_t batch_size,
                                                   RoutePolicy policy) const noexcept override;
    LITEJPEG_API DecodeResult decode_surface(std::span<const uint8_t> src,
                                             const ImageInfo& info,
                                             const DecodeOptions& opt,
                                             OutputSurface& dst) noexcept override;
    LITEJPEG_API bool decode_batch_host(std::span<BatchItem> items) noexcept override;
    LITEJPEG_API bool decode_batch_host(std::span<BatchItem> items, IExecutor* exec) noexcept override;
    LITEJPEG_API void close() noexcept override;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace litejpeg
