// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "litejpeg/export.h"

#include "litejpeg/device_backend.hpp"
#include "litejpeg/types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace litejpeg {

struct BatchItem;
struct DeviceBatchItem;
class IExecutor;

struct NvJpegRuntimeInfo {
    bool       available = false;
    bool       hw_engine_active = false;
    uint32_t   hw_engines = 0;
    uint32_t   hw_cores_per_engine = 0;
    NvJpegMode active_mode = NvJpegMode::Auto;
};

class NvJpegBackend final : public IGpuBackend {
public:
    explicit LITEJPEG_API NvJpegBackend(NvJpegConfig cfg = {}) noexcept;
    LITEJPEG_API ~NvJpegBackend() noexcept override;

    NvJpegBackend(const NvJpegBackend&) = delete;
    NvJpegBackend& operator=(const NvJpegBackend&) = delete;

    LITEJPEG_API bool is_available() const noexcept override;
    LITEJPEG_API NvJpegRuntimeInfo runtime_info() const noexcept;
    LITEJPEG_API int device_id() const noexcept;

    LITEJPEG_API BackendTier tier() const noexcept override;
    LITEJPEG_API BackendId   id() const noexcept override;
    LITEJPEG_API bool supports(const ImageInfo& info, const DecodeOptions& opt,
                  OutputKind out_kind) const noexcept override;
    LITEJPEG_API BackendCostEstimate estimate_cost(const ImageInfo& info, const DecodeOptions& opt,
                                      OutputKind out_kind, size_t batch_size,
                                      RoutePolicy policy) const noexcept override;

    // A PlanarYCbCr8 DeviceSurface stores Y, Cb, Cr back-to-back in one CudaDevicePtr allocation.
    // Y starts at 0 with height rows and y_pitch = pitch_bytes ? pitch_bytes : width.
    // Cb starts at y_pitch * height, Cr at y_pitch * height + c_pitch * comp_height.
    // Both have comp_height rows and c_pitch = pitch_bytes ? ceil(y_pitch * comp_width / width) : comp_width.
    LITEJPEG_API DecodeResult decode_surface(std::span<const uint8_t> src, const ImageInfo& info,
                                const DecodeOptions& opt, OutputSurface& dst) noexcept override;
    LITEJPEG_API bool decode_batch_device(std::span<const std::span<const uint8_t>> srcs,
                             std::span<DeviceSurface> dsts, const DecodeOptions& opt,
                             std::span<DecodeResult> results) noexcept override;
    LITEJPEG_API bool decode_batch_device(std::span<DeviceBatchItem> items) noexcept override;
    LITEJPEG_API bool decode_batch_host(std::span<BatchItem> items) noexcept override;
    LITEJPEG_API bool decode_batch_host(std::span<BatchItem> items, IExecutor* exec) noexcept override;

    // Async stream-ordered device batch API (up to 1 batch per ring pass; drains active ring before new submit).
    LITEJPEG_API bool submit_batch_device_async(std::span<const std::span<const uint8_t>> srcs,
                                   std::span<DeviceSurface> dsts, const DecodeOptions& opt,
                                   std::span<DecodeResult> results,
                                   void* cuda_stream = nullptr) noexcept override;
    LITEJPEG_API bool wait_batch_device_async() noexcept override;

    // Double-buffered async host batch API (up to 2 banks in flight, FIFO): overlaps
    // D2H copy of batch k on copy_stream with NVJPG decode of batch k+1.
    // Caller must keep items' src bitstreams, dst surfaces, and BatchItem structs alive until wait_batch_host_async().
    // A true submit queues one FIFO entry, including a forced batch with only errors. False permits CPU fallback.
    // Pair each accepted batch with one wait. A third accepted submit implicitly waits for the oldest batch,
    // and synchronous decode, copy, synchronize and close implicitly wait for all outstanding batches.
    // Wait returns false for an empty FIFO or a failed Auto batch. Check individual results for forced batches.
    LITEJPEG_API bool submit_batch_host_async(std::span<BatchItem> items, IExecutor* exec = nullptr) noexcept override;
    LITEJPEG_API bool wait_batch_host_async() noexcept override;

    LITEJPEG_API void close() noexcept override;

    // The caller owns these device allocations and releases them before close().
    LITEJPEG_API uint64_t alloc_device(size_t bytes) noexcept override;
    LITEJPEG_API void     free_device(uint64_t dev_ptr) noexcept override;

    // Caller-owned pinned host allocations for zero-copy D2H readback; release before close().
    LITEJPEG_API void* alloc_pinned_host(size_t bytes) noexcept override;
    LITEJPEG_API void  free_pinned_host(void* host_ptr) noexcept override;

    LITEJPEG_API bool     copy_device_to_host(void* host_dst, size_t host_pitch,
                                 uint64_t dev_src, size_t dev_pitch,
                                 size_t width_bytes, size_t height) noexcept override;
    LITEJPEG_API bool     copy_host_to_device(uint64_t dev_dst, size_t dev_pitch, const void* host_src, size_t host_pitch,
                                 size_t width_bytes, size_t height, void* cuda_stream = nullptr) noexcept override;
    LITEJPEG_API bool     copy_device_to_device(uint64_t dev_dst, size_t dst_pitch,
                                   uint64_t dev_src, size_t src_pitch,
                                   size_t width_bytes, size_t height,
                                   void* cuda_stream = nullptr) noexcept override;
    LITEJPEG_API bool     synchronize() noexcept override;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace litejpeg
