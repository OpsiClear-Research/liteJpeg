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

struct VulkanComputeRuntimeInfo {
    bool     available = false;
    int      device_id = 0;
    uint32_t api_version = 0;
    uint32_t driver_version = 0;
    uint32_t vendor_id = 0;
    uint32_t device_type = 0;
    uint32_t compute_queue_family = 0;
    char     device_name[256]{};
};

class VulkanComputeBackend final : public IGpuBackend {
public:
    explicit LITEJPEG_API VulkanComputeBackend(VulkanComputeConfig cfg = {}) noexcept;
    LITEJPEG_API ~VulkanComputeBackend() noexcept override;

    VulkanComputeBackend(const VulkanComputeBackend&) = delete;
    VulkanComputeBackend& operator=(const VulkanComputeBackend&) = delete;

    LITEJPEG_API bool is_available() const noexcept override;
    LITEJPEG_API VulkanComputeRuntimeInfo runtime_info() const noexcept;

    LITEJPEG_API BackendTier tier() const noexcept override;
    LITEJPEG_API BackendId   id() const noexcept override;
    LITEJPEG_API bool supports(const ImageInfo& info, const DecodeOptions& opt,
                               OutputKind out_kind) const noexcept override;
    LITEJPEG_API BackendCostEstimate estimate_cost(const ImageInfo& info, const DecodeOptions& opt,
                                                   OutputKind out_kind, size_t batch_size,
                                                   RoutePolicy policy) const noexcept override;

    LITEJPEG_API DecodeResult decode_surface(std::span<const uint8_t> src, const ImageInfo& info,
                                             const DecodeOptions& opt, OutputSurface& dst) noexcept override;
    LITEJPEG_API bool decode_batch_device(std::span<const std::span<const uint8_t>> srcs,
                                          std::span<DeviceSurface> dsts, const DecodeOptions& opt,
                                          std::span<DecodeResult> results) noexcept override;
    LITEJPEG_API bool decode_batch_device(std::span<DeviceBatchItem> items) noexcept override;
    LITEJPEG_API bool decode_batch_host(std::span<BatchItem> items) noexcept override;
    LITEJPEG_API bool decode_batch_host(std::span<BatchItem> items, IExecutor* exec) noexcept override;

    LITEJPEG_API bool submit_batch_host_async(std::span<BatchItem> items,
                                              IExecutor* exec = nullptr) noexcept override;
    LITEJPEG_API bool wait_batch_host_async() noexcept override;
    LITEJPEG_API bool submit_batch_device_async(std::span<const std::span<const uint8_t>> srcs,
                                                std::span<DeviceSurface> dsts, const DecodeOptions& opt,
                                                std::span<DecodeResult> results,
                                                void* queue_stream = nullptr) noexcept override;
    LITEJPEG_API bool wait_batch_device_async() noexcept override;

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
                                              void* queue_stream = nullptr) noexcept override;
    LITEJPEG_API bool     copy_device_to_device(uint64_t dev_dst, size_t dst_pitch,
                                                uint64_t dev_src, size_t src_pitch,
                                                size_t width_bytes, size_t height,
                                                void* queue_stream = nullptr) noexcept override;
    LITEJPEG_API bool     synchronize() noexcept override;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace litejpeg
