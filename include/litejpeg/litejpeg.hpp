// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "litejpeg/export.h"

#include "litejpeg/allocator.hpp"
#include "litejpeg/device_backend.hpp"
#include "litejpeg/executor.hpp"
#include "litejpeg/types.hpp"

#include <cstddef>
#include <span>

namespace litejpeg {

namespace runtime_detail {
struct DecoderImpl;
struct DecoderAccess;
} // namespace runtime_detail

struct BatchItem {
    std::span<const uint8_t> src;
    HostSurface              dst;
    DecodeOptions            opt{};
    ImageInfo                info{};
    DecodeResult             result{};
};

struct DeviceBatchItem {
    std::span<const uint8_t> src;
    DeviceSurface            dst{};
    DecodeOptions            opt{};
    ImageInfo                info{};
    DecodeResult             result{};
};

class Decoder {
public:
    static constexpr uint32_t kMaxBackends = 8u;

    explicit LITEJPEG_API Decoder(IAllocator* allocator = nullptr,
                     MemoryPolicy mem_policy = {},
                     IExecutor* executor = nullptr) noexcept;
    LITEJPEG_API ~Decoder() noexcept;

    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;
    LITEJPEG_API Decoder(Decoder&& other) noexcept;
    LITEJPEG_API Decoder& operator=(Decoder&& other) noexcept;

    // Register a borrowed external/HW/compute IDecodeBackend plugin (up to kMaxBackends, 0 allocs).
    LITEJPEG_API bool register_backend(IDecodeBackend* backend) noexcept;
    LITEJPEG_API void set_route_policy(RoutePolicy policy) noexcept;
    LITEJPEG_API RoutePolicy route_policy() const noexcept;

    // Probe JPEG header, dimensions, sampling, and metadata without allocating decode buffers.
    LITEJPEG_API DecodeResult probe_header(std::span<const uint8_t> src, ImageInfo& out_info,
                              const DecodeOptions& opt = {}) const noexcept;

    // Pull JPEG header incrementally from a StreamReader without reading the full stream.
    LITEJPEG_API DecodeResult probe_stream(StreamReader reader, ImageInfo& out_info,
                              const DecodeOptions& opt = {}) const noexcept;

    // Decode a JPEG from a pull StreamReader into a HostSurface.
    LITEJPEG_API DecodeResult decode_stream(StreamReader reader, HostSurface& dst,
                              const DecodeOptions& opt = {}, ImageInfo* out_info = nullptr,
                              DecodeProfileStats* out_stats = nullptr) noexcept;

    // An empty ICC span requests the summary alone. A short span still receives the summary in out_meta.
    LITEJPEG_API DecodeResult probe_metadata(std::span<const uint8_t> src, MetadataSummary& out_meta,
                                             std::span<uint8_t> icc_out = {},
                                             const DecodeOptions& opt = {}) const noexcept;
    // APP and COM payloads borrow src. Returning false from cb ends enumeration successfully.
    LITEJPEG_API DecodeResult enumerate_markers(std::span<const uint8_t> src, MarkerCallback cb,
                                                void* user_ctx, const DecodeOptions& opt = {}) const noexcept;

    // Query exact scratch size and alignment required for decode_with_scratch().
    LITEJPEG_API DecodeResult query_required_scratch(std::span<const uint8_t> src,
                                        const DecodeOptions& opt,
                                        ScratchRequirement& out_req) const noexcept;

    // Decode into a HostSurface using the configured allocator & MemoryPolicy.
    LITEJPEG_API DecodeResult decode(std::span<const uint8_t> src, HostSurface& dst,
                        const DecodeOptions& opt = {}, ImageInfo* out_info = nullptr,
                        DecodeProfileStats* out_stats = nullptr) noexcept;

    // Parallel batch decode across items using the configured IExecutor.
    LITEJPEG_API void decode_batch(std::span<BatchItem> items) noexcept;

    // Batch decode into caller DeviceSurface destinations using registered GPU/compute backends.
    LITEJPEG_API void decode_batch_device(std::span<DeviceBatchItem> items) noexcept;

    // Decode into a HostSurface using ONLY caller-supplied scratch (0 allocator calls).
    LITEJPEG_API DecodeResult decode_with_scratch(std::span<const uint8_t> src, HostSurface& dst,
                                     std::span<uint8_t> scratch,
                                     const DecodeOptions& opt = {},
                                     ImageInfo* out_info = nullptr) noexcept;

    // Decode into an OutputSurface (Host or Device), routing across registered backends + CPU SIMD.
    LITEJPEG_API DecodeResult decode_surface(std::span<const uint8_t> src, OutputSurface& dst,
                                const DecodeOptions& opt = {},
                                ImageInfo* out_info = nullptr) noexcept;

    // Decode raw quantized DCT coefficients (natural 8x8 order) for differential testing.
    LITEJPEG_API DecodeResult decode_coefficients(std::span<const uint8_t> src, CoeffOutput& out_coeffs,
                                     const DecodeOptions& opt = {},
                                     ImageInfo* out_info = nullptr) noexcept;

    // Memory & lifecycle management.
    LITEJPEG_API void set_memory_policy(MemoryPolicy policy) noexcept;
    LITEJPEG_API MemoryFootprint query_memory_footprint() const noexcept;
    LITEJPEG_API void reclaim() noexcept;
    LITEJPEG_API void close() noexcept;

private:
    friend struct runtime_detail::DecoderAccess;
    static constexpr size_t kStorageBytes = 320;
    static constexpr size_t kStorageAlign = alignof(std::max_align_t);

    runtime_detail::DecoderImpl& impl() noexcept;
    const runtime_detail::DecoderImpl& impl() const noexcept;

    alignas(kStorageAlign) std::byte storage_[kStorageBytes]{};
};

} // namespace litejpeg
