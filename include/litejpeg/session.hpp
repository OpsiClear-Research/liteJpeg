// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "litejpeg/export.h"

#include "litejpeg/device_backend.hpp"
#include "litejpeg/litejpeg.hpp"

namespace litejpeg {

class NvJpegBackend;
class CudaComputeBackend;
class VideoToolboxBackend;
class VulkanComputeBackend;

struct SessionConfig {
    uint32_t cpu_threads = 0; // 0 selects up to 32 logical cores, 1 runs inline.
    bool enable_nvjpeg = false;
    bool enable_cuda_compute = false;
    RoutePolicy route_policy = RoutePolicy::Balanced;
    MemoryPolicy memory_policy{};
    IAllocator* allocator = nullptr;
    NvJpegConfig nvjpeg{};
    CudaComputeConfig cuda_compute{};
    bool enable_videotoolbox = false;
    VideoToolboxConfig videotoolbox{};
    bool enable_vulkan_compute = false;
    VulkanComputeConfig vulkan_compute{};
};

class Session {
public:
    explicit LITEJPEG_API Session(const SessionConfig& cfg = {}) noexcept;
    LITEJPEG_API ~Session() noexcept;
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    LITEJPEG_API Session(Session&& other) noexcept;
    LITEJPEG_API Session& operator=(Session&& other) noexcept;

    // References remain safe after close(); pointers to backends/executor are valid until close().
    LITEJPEG_API bool is_open() const noexcept;
    LITEJPEG_API Decoder& decoder() noexcept;
    LITEJPEG_API const Decoder& decoder() const noexcept;
    LITEJPEG_API IDecodeBackend* primary_accelerator() noexcept;
    LITEJPEG_API const IDecodeBackend* primary_accelerator() const noexcept;
    LITEJPEG_API IGpuBackend* primary_gpu() noexcept;
    LITEJPEG_API const IGpuBackend* primary_gpu() const noexcept;
    LITEJPEG_API NvJpegBackend* nvjpeg() noexcept;
    LITEJPEG_API CudaComputeBackend* cuda_compute() noexcept;
    LITEJPEG_API VideoToolboxBackend* videotoolbox() noexcept;
    LITEJPEG_API VulkanComputeBackend* vulkan_compute() noexcept;
    LITEJPEG_API IExecutor* executor() noexcept;
    LITEJPEG_API const RuntimeCapabilities& capabilities() const noexcept;
    LITEJPEG_API void close() noexcept;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace litejpeg
