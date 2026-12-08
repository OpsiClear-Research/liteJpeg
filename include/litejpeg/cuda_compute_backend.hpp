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

namespace runtime_detail {
struct CudaBackendAccess;
} // namespace runtime_detail

struct CudaComputeRuntimeInfo {
    bool     available = false;
    int      device_id = 0;
    uint32_t sm_count = 0;
    int      cc_major = 0;
    int      cc_minor = 0;
    int      driver_version = 0;
    char     device_name[128]{};
};

class CudaComputeBackend final : public IGpuBackend {
public:
    explicit LITEJPEG_API CudaComputeBackend(CudaComputeConfig cfg = {}) noexcept;
    LITEJPEG_API ~CudaComputeBackend() noexcept override;

    CudaComputeBackend(const CudaComputeBackend&) = delete;
    CudaComputeBackend& operator=(const CudaComputeBackend&) = delete;

    LITEJPEG_API bool is_available() const noexcept override;
    LITEJPEG_API CudaComputeRuntimeInfo runtime_info() const noexcept;

    LITEJPEG_API BackendTier tier() const noexcept override;
    LITEJPEG_API BackendId   id() const noexcept override;
    LITEJPEG_API bool supports(const ImageInfo& info, const DecodeOptions& opt,
                  OutputKind out_kind) const noexcept override;
    LITEJPEG_API BackendCostEstimate estimate_cost(const ImageInfo& info, const DecodeOptions& opt,
                                      OutputKind out_kind, size_t batch_size,
                                      RoutePolicy policy) const noexcept override;

    // Planar device output uses one allocation. Y is followed by Cb and Cr.
    // Chroma pitch is ceil(Y pitch * chroma width / image width).
    // Scaled planar device output requires 4:4:4. NV12 and NV21 store UV after pitch_bytes * height.
    // An entropy error can leave a partially written planar device surface.
    LITEJPEG_API DecodeResult decode_surface(std::span<const uint8_t> src, const ImageInfo& info,
                                const DecodeOptions& opt, OutputSurface& dst) noexcept override;
    LITEJPEG_API bool decode_batch_device(std::span<const std::span<const uint8_t>> srcs,
                             std::span<DeviceSurface> dsts, const DecodeOptions& opt,
                             std::span<DecodeResult> results) noexcept override;
    LITEJPEG_API bool decode_batch_device(std::span<DeviceBatchItem> items) noexcept override;
    LITEJPEG_API bool decode_batch_host(std::span<BatchItem> items) noexcept override;
    LITEJPEG_API bool decode_batch_host(std::span<BatchItem> items, IExecutor* exec) noexcept override;

    // Double-buffered async host batch API (up to 2 banks in flight, FIFO) and async stream-ordered device APIs.
    LITEJPEG_API bool submit_batch_host_async(std::span<BatchItem> items, IExecutor* exec = nullptr) noexcept override;
    LITEJPEG_API bool wait_batch_host_async() noexcept override;
    LITEJPEG_API bool submit_batch_device_async(std::span<const std::span<const uint8_t>> srcs,
                                   std::span<DeviceSurface> dsts, const DecodeOptions& opt,
                                   std::span<DecodeResult> results,
                                   void* cuda_stream = nullptr) noexcept override;
    LITEJPEG_API bool wait_batch_device_async() noexcept override;

    // Zero-PCIe VRAM-to-VRAM baseline JPEG decode (single-scan, 8-bit, 0-LSB ISLOW).
    LITEJPEG_API DecodeResult decode_vram_to_vram(const DeviceBufferView& src, DeviceSurface& dst,
                                     const DecodeOptions& opt = {}, void* cuda_stream = nullptr) noexcept override;
    LITEJPEG_API bool decode_batch_vram_to_vram(std::span<const DeviceBufferView> srcs,
                                   std::span<DeviceSurface> dsts, const DecodeOptions& opt,
                                   std::span<DecodeResult> results, void* cuda_stream = nullptr) noexcept;

    // Convert native planar samples to RGB, BGR, RGBA, BGRA, Gray8, NV12 or NV21 on device.
    LITEJPEG_API bool convert_yuv_to_packed_device(const DeviceSurface& yuv_src, const ImageInfo& info,
                                      DeviceSurface& packed_dst, UpsampleMode upsample = UpsampleMode::Fancy,
                                      void* cuda_stream = nullptr) noexcept;

    LITEJPEG_API void close() noexcept override;

    // Caller-owned allocations must be released before close().
    LITEJPEG_API uint64_t alloc_device(size_t bytes) noexcept override;
    LITEJPEG_API void     free_device(uint64_t dev_ptr) noexcept override;
    LITEJPEG_API void*    alloc_pinned_host(size_t bytes) noexcept override;
    LITEJPEG_API void     free_pinned_host(void* host_ptr) noexcept override;
    LITEJPEG_API bool     copy_device_to_host(void* host_dst, size_t host_pitch,
                                 uint64_t dev_src, size_t dev_pitch,
                                 size_t width_bytes, size_t height) noexcept override;
    LITEJPEG_API bool     copy_host_to_device(uint64_t dev_dst, size_t dev_pitch,
                                 const void* host_src, size_t host_pitch,
                                 size_t width_bytes, size_t height,
                                 void* cuda_stream = nullptr) noexcept override;
    LITEJPEG_API bool     copy_device_to_device(uint64_t dev_dst, size_t dst_pitch,
                                   uint64_t dev_src, size_t src_pitch,
                                   size_t width_bytes, size_t height,
                                   void* cuda_stream = nullptr) noexcept override;
    LITEJPEG_API bool     synchronize() noexcept override;

private:
    friend struct runtime_detail::CudaBackendAccess;

    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace litejpeg
