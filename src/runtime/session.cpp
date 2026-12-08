// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "litejpeg/session.hpp"

#include "litejpeg/cuda_compute_backend.hpp"
#include "litejpeg/nvjpeg_backend.hpp"
#include "litejpeg/videotoolbox_backend.hpp"
#include "litejpeg/vulkan_compute_backend.hpp"
#include "platform/hardware_caps.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <new>
#include <optional>

namespace litejpeg {

namespace {

uint32_t resolve_session_threads(uint32_t requested) noexcept {
    if (requested == 0u) {
        return std::clamp(probe_hardware_caps().logical_cores, 1u, 32u);
    }
    return std::min(requested, ThreadPoolExecutor::kMaxThreads);
}

struct PoolHolder {
    std::optional<ThreadPoolExecutor> pool;

    explicit PoolHolder(uint32_t threads) noexcept {
        if (threads > 1u) {
            pool.emplace(threads);
        }
    }

    IExecutor* exec() noexcept {
        return pool ? static_cast<IExecutor*>(&*pool) : inline_executor();
    }
};

Decoder& closed_fallback_decoder() noexcept {
    alignas(Decoder) static std::byte storage[sizeof(Decoder)]{};
    static const bool initialized = []() noexcept {
        Decoder* dec = std::construct_at(reinterpret_cast<Decoder*>(storage));
        dec->close();
        return true;
    }();
    (void)initialized;
    return *std::launder(reinterpret_cast<Decoder*>(storage));
}

} // namespace

struct Session::Impl {
    PoolHolder pool_holder;
    std::optional<NvJpegBackend> nvjpeg;
    std::optional<CudaComputeBackend> cuda_compute;
    std::optional<VideoToolboxBackend> videotoolbox;
    std::optional<VulkanComputeBackend> vulkan_compute;
    Decoder decoder;
    bool closed = false;

    explicit Impl(const SessionConfig& cfg) noexcept
        : pool_holder(resolve_session_threads(cfg.cpu_threads)),
          decoder(cfg.allocator, cfg.memory_policy, pool_holder.exec()) {
        decoder.set_route_policy(cfg.route_policy);
        if (cfg.enable_nvjpeg) {
            nvjpeg.emplace(cfg.nvjpeg);
            if (nvjpeg->is_available()) {
                decoder.register_backend(&*nvjpeg);
            } else {
                nvjpeg.reset();
            }
        }
        if (cfg.enable_cuda_compute) {
            cuda_compute.emplace(cfg.cuda_compute);
            if (cuda_compute->is_available()) {
                decoder.register_backend(&*cuda_compute);
            } else {
                cuda_compute.reset();
            }
        }
        if (cfg.enable_videotoolbox) {
            videotoolbox.emplace(cfg.videotoolbox);
            if (videotoolbox->is_available()) {
                decoder.register_backend(&*videotoolbox);
            } else {
                videotoolbox.reset();
            }
        }
        if (cfg.enable_vulkan_compute) {
            vulkan_compute.emplace(cfg.vulkan_compute);
            if (vulkan_compute->is_available()) {
                decoder.register_backend(&*vulkan_compute);
            } else {
                vulkan_compute.reset();
            }
        }
    }

    ~Impl() noexcept {
        close();
    }

    void close() noexcept {
        if (closed) return;
        closed = true;
        decoder.close();
        if (nvjpeg) nvjpeg->close();
        nvjpeg.reset();
        if (cuda_compute) cuda_compute->close();
        cuda_compute.reset();
        if (videotoolbox) videotoolbox->close();
        videotoolbox.reset();
        if (vulkan_compute) vulkan_compute->close();
        vulkan_compute.reset();
        if (pool_holder.pool) pool_holder.pool->close();
        pool_holder.pool.reset();
    }
};

Session::Session(const SessionConfig& cfg) noexcept
    : impl_(new (std::nothrow) Impl(cfg)) {}

Session::~Session() noexcept {
    close();
    delete impl_;
    impl_ = nullptr;
}

Session::Session(Session&& other) noexcept
    : impl_(other.impl_) {
    other.impl_ = nullptr;
}

Session& Session::operator=(Session&& other) noexcept {
    if (this == &other) return *this;
    close();
    delete impl_;
    impl_ = other.impl_;
    other.impl_ = nullptr;
    return *this;
}

bool Session::is_open() const noexcept {
    return impl_ != nullptr && !impl_->closed;
}

Decoder& Session::decoder() noexcept {
    return impl_ ? impl_->decoder : closed_fallback_decoder();
}

const Decoder& Session::decoder() const noexcept {
    return impl_ ? impl_->decoder : closed_fallback_decoder();
}

IDecodeBackend* Session::primary_accelerator() noexcept {
    if (!impl_ || impl_->closed) return nullptr;
    if (impl_->nvjpeg) return &*impl_->nvjpeg;
    if (impl_->cuda_compute) return &*impl_->cuda_compute;
    if (impl_->vulkan_compute) return &*impl_->vulkan_compute;
    if (impl_->videotoolbox) return &*impl_->videotoolbox;
    return nullptr;
}

const IDecodeBackend* Session::primary_accelerator() const noexcept {
    if (!impl_ || impl_->closed) return nullptr;
    if (impl_->nvjpeg) return &*impl_->nvjpeg;
    if (impl_->cuda_compute) return &*impl_->cuda_compute;
    if (impl_->vulkan_compute) return &*impl_->vulkan_compute;
    if (impl_->videotoolbox) return &*impl_->videotoolbox;
    return nullptr;
}

IGpuBackend* Session::primary_gpu() noexcept {
    if (!impl_ || impl_->closed) return nullptr;
    if (impl_->nvjpeg) return &*impl_->nvjpeg;
    if (impl_->cuda_compute) return &*impl_->cuda_compute;
    if (impl_->vulkan_compute) return &*impl_->vulkan_compute;
    return nullptr;
}

const IGpuBackend* Session::primary_gpu() const noexcept {
    if (!impl_ || impl_->closed) return nullptr;
    if (impl_->nvjpeg) return &*impl_->nvjpeg;
    if (impl_->cuda_compute) return &*impl_->cuda_compute;
    if (impl_->vulkan_compute) return &*impl_->vulkan_compute;
    return nullptr;
}

NvJpegBackend* Session::nvjpeg() noexcept {
    return (impl_ && !impl_->closed && impl_->nvjpeg) ? &*impl_->nvjpeg : nullptr;
}

CudaComputeBackend* Session::cuda_compute() noexcept {
    return (impl_ && !impl_->closed && impl_->cuda_compute) ? &*impl_->cuda_compute : nullptr;
}

VideoToolboxBackend* Session::videotoolbox() noexcept {
    return (impl_ && !impl_->closed && impl_->videotoolbox) ? &*impl_->videotoolbox : nullptr;
}

VulkanComputeBackend* Session::vulkan_compute() noexcept {
    return (impl_ && !impl_->closed && impl_->vulkan_compute) ? &*impl_->vulkan_compute : nullptr;
}

IExecutor* Session::executor() noexcept {
    if (!impl_ || impl_->closed) return nullptr;
    return impl_->pool_holder.exec();
}

const RuntimeCapabilities& Session::capabilities() const noexcept {
    return probe_runtime_capabilities();
}

void Session::close() noexcept {
    if (impl_) {
        impl_->close();
    }
}

} // namespace litejpeg
