// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "litejpeg/export.h"

#include "litejpeg/types.hpp"

#include <cstdint>
#include <span>

namespace litejpeg {

struct BatchItem;
struct DeviceBatchItem;
class IExecutor;

enum class NvJpegMode : uint8_t {
    Auto = 0,
    Hardware,
    GpuHybrid,
    Hybrid
};

struct NvJpegConfig {
    NvJpegMode mode = NvJpegMode::Auto;
    uint32_t   max_cpu_threads = 8;
    int        device_id = 0;
    bool       blocking_sync = true; // Sleep on blocking CUDA events while waiting for completion.
    uint32_t   hw_ring_slots = 6;    // Concurrent hardware slots, clamped to 1..8.
    uint32_t   hw_chunk_size = 2;    // Frames per hardware submission (1..2 avoids ring spin, 0 uses the full batch).
};

struct CudaComputeConfig {
    int  device_id = 0;
    bool blocking_sync = true;
};

struct VideoToolboxConfig {
    bool prefer_hardware = true;
};

struct VulkanComputeConfig {
    int  device_id = -1;
    bool prefer_discrete = true;
    bool enable_async_overlap = true;
};

enum class RoutePolicy : uint8_t {
    Balanced = 0,
    MinLatency,
    MaxThroughput,
    MinPower
};

struct BackendCostEstimate {
    bool   supported = false;
    double estimated_microseconds = 0.0;
    size_t required_device_bytes = 0;
    size_t required_host_bytes = 0;
};

struct DeviceCapabilities {
    bool     has_vulkan_runtime       = false;
    bool     has_d3d12_runtime        = false;
    bool     has_cuda_runtime         = false;
    bool     has_nvjpeg_runtime       = false;
    bool     has_vaapi_runtime        = false;
    bool     has_videotoolbox_runtime = false;
    uint32_t vulkan_device_count      = 0;
    char     primary_gpu_name[128]{};
};

// Zero-dependency dynamic runtime probe for Vulkan, D3D12, CUDA, nvJPEG, VAAPI, VideoToolbox.
LITEJPEG_API const DeviceCapabilities& probe_device_capabilities() noexcept;

struct RuntimeCapabilities {
    BackendId best_cpu_backend = BackendId::Scalar;
    uint32_t logical_cores = 1;
    bool has_sse41 = false;
    bool has_avx2 = false;
    bool has_avx512 = false;
    bool has_neon = false;
    DeviceCapabilities device{};
};

LITEJPEG_API const RuntimeCapabilities& probe_runtime_capabilities() noexcept;
LITEJPEG_API bool is_backend_available_on_host(BackendId id) noexcept;

class IDecodeBackend {
public:
    virtual ~IDecodeBackend() = default;
    virtual BackendTier tier() const noexcept = 0;
    virtual BackendId   id()   const noexcept = 0;
    virtual bool supports(const ImageInfo& info, const DecodeOptions& opt,
                          OutputKind out_kind) const noexcept = 0;
    virtual BackendCostEstimate estimate_cost(const ImageInfo& info, const DecodeOptions& opt,
                                              OutputKind out_kind, size_t batch_size,
                                              RoutePolicy policy) const noexcept = 0;
    virtual DecodeResult decode_surface(std::span<const uint8_t> src,
                                        const ImageInfo& info,
                                        const DecodeOptions& opt,
                                        OutputSurface& dst) noexcept = 0;
    virtual void close() noexcept = 0;
    // Return true after assigning every item a result. Returning false permits CPU fallback.
    virtual bool decode_batch_host(std::span<BatchItem> items) noexcept {
        (void)items;
        return false;
    }
    virtual bool decode_batch_host(std::span<BatchItem> items, IExecutor* exec) noexcept {
        (void)exec;
        return decode_batch_host(items);
    }
    virtual bool decode_batch_device(std::span<DeviceBatchItem> items) noexcept {
        (void)items;
        return false;
    }
};

class IGpuBackend : public IDecodeBackend {
public:
    ~IGpuBackend() override = default;
    using IDecodeBackend::decode_batch_device;

    virtual bool is_available() const noexcept = 0;
    virtual uint64_t alloc_device(size_t bytes) noexcept = 0;
    virtual void free_device(uint64_t dev_ptr) noexcept = 0;
    virtual void* alloc_pinned_host(size_t bytes) noexcept = 0;
    virtual void free_pinned_host(void* host_ptr) noexcept = 0;
    virtual bool copy_device_to_host(void* host_dst, size_t host_pitch, uint64_t dev_src, size_t dev_pitch,
                                     size_t width_bytes, size_t height) noexcept = 0;
    virtual bool copy_device_to_device(uint64_t dev_dst, size_t dst_pitch, uint64_t dev_src, size_t src_pitch,
                                       size_t width_bytes, size_t height, void* cuda_stream = nullptr) noexcept = 0;

    virtual bool decode_batch_device(std::span<const std::span<const uint8_t>> srcs,
                                     std::span<DeviceSurface> dsts, const DecodeOptions& opt,
                                     std::span<DecodeResult> results) noexcept = 0;
    virtual bool submit_batch_device_async(std::span<const std::span<const uint8_t>> srcs,
                                           std::span<DeviceSurface> dsts, const DecodeOptions& opt,
                                           std::span<DecodeResult> results, void* cuda_stream = nullptr) noexcept = 0;
    virtual bool wait_batch_device_async() noexcept = 0;
    // Keep the executor and item storage alive until the corresponding wait.
    virtual bool submit_batch_host_async(std::span<BatchItem> items, IExecutor* exec = nullptr) noexcept = 0;
    virtual bool copy_host_to_device(uint64_t dev_dst, size_t dev_pitch, const void* host_src, size_t host_pitch,
                                     size_t width_bytes, size_t height, void* cuda_stream = nullptr) noexcept = 0;
    virtual bool wait_batch_host_async() noexcept = 0;
    virtual bool synchronize() noexcept = 0;
    virtual DecodeResult decode_vram_to_vram(const DeviceBufferView& src, DeviceSurface& dst,
                                             const DecodeOptions& opt = {}, void* cuda_stream = nullptr) noexcept {
        (void)src; (void)dst; (void)opt; (void)cuda_stream;
        DecodeResult r{};
        r.code = ErrorCode::UnsupportedFeature;
        return r;
    }
};

struct RouteDecision {
    IDecodeBackend* plugin      = nullptr;
    BackendId       selected_id = BackendId::Scalar;
};

class AutoRouter {
public:
    static LITEJPEG_API RouteDecision select(std::span<IDecodeBackend* const> backends,
                                BackendId cpu_best,
                                const ImageInfo& info,
                                const DecodeOptions& opt,
                                OutputKind out_kind,
                                RoutePolicy policy,
                                size_t batch_size = 1) noexcept;
};

} // namespace litejpeg
