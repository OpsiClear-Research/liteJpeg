// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "litejpeg/device_backend.hpp"

#include "backends/common/cuda_driver_api.hpp"
#include "platform/dynlib.hpp"
#include "platform/hardware_caps.hpp"
#include "runtime/decoder_internal.hpp"

#include <limits>

namespace litejpeg {

namespace {

#if defined(_WIN32) || defined(__linux__) || (defined(__APPLE__) && defined(LITEJPEG_ENABLE_VIDEOTOOLBOX))
template <size_t N>
void copy_cstr(char (&dst)[N], const char* src) noexcept {
    size_t i = 0;
    while (i + 1u < N && src[i] != '\0') {
        dst[i] = src[i];
        ++i;
    }
    dst[i] = '\0';
}
#endif

#if defined(_WIN32) || defined(__linux__)
// Minimal ABI-compatible Vulkan structures for zero-dependency runtime discovery
struct LjVkApplicationInfo {
    uint32_t    sType;
    const void* pNext;
    const char* pApplicationName;
    uint32_t    applicationVersion;
    const char* pEngineName;
    uint32_t    engineVersion;
    uint32_t    apiVersion;
};

struct LjVkInstanceCreateInfo {
    uint32_t                   sType;
    const void*                pNext;
    uint32_t                   flags;
    const LjVkApplicationInfo* pApplicationInfo;
    uint32_t                   enabledLayerCount;
    const char* const*         ppEnabledLayerNames;
    uint32_t                   enabledExtensionCount;
    const char* const*         ppEnabledExtensionNames;
};

struct LjVkPhysicalDeviceProperties {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType; // 2 = discrete GPU, 1 = integrated GPU
    char     deviceName[256];
    uint8_t  pipelineCacheUUID[16];
    uint8_t  limits_and_sparse[1024];
};

using PfnVkCreateInstance = int32_t (*)(const LjVkInstanceCreateInfo*, const void*, void**);
using PfnVkDestroyInstance = void (*)(void*, const void*);
using PfnVkEnumeratePhysicalDevices = int32_t (*)(void*, uint32_t*, void**);
using PfnVkGetPhysicalDeviceProperties = void (*)(void*, LjVkPhysicalDeviceProperties*);

void probe_vulkan(const detail::DynLib& vk, DeviceCapabilities& caps) noexcept {
    PfnVkCreateInstance pCreate{};
    PfnVkDestroyInstance pDestroy{};
    PfnVkEnumeratePhysicalDevices pEnum{};
    PfnVkGetPhysicalDeviceProperties pProps{};
    if (!vk.bind(pCreate, "vkCreateInstance") || !vk.bind(pDestroy, "vkDestroyInstance") ||
        !vk.bind(pEnum, "vkEnumeratePhysicalDevices") || !vk.bind(pProps, "vkGetPhysicalDeviceProperties")) return;
    caps.has_vulkan_runtime = true;

    LjVkApplicationInfo app{};
    app.sType = 0; // VK_STRUCTURE_TYPE_APPLICATION_INFO
    app.pApplicationName = "liteJpeg";
    app.apiVersion = (1u << 22); // Vulkan 1.0

    LjVkInstanceCreateInfo ci{};
    ci.sType = 1; // VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
    ci.pApplicationInfo = &app;

    void* instance = nullptr;
    if (pCreate(&ci, nullptr, &instance) != 0 || !instance) return;

    uint32_t dev_count = 0;
    if (pEnum(instance, &dev_count, nullptr) == 0 && dev_count > 0) {
        caps.vulkan_device_count = dev_count;
        void* devs[16]{};
        uint32_t fetch = dev_count > 16u ? 16u : dev_count;
        int32_t er = pEnum(instance, &fetch, devs);
        if (er == 0 || er == 5) { // VK_SUCCESS or VK_INCOMPLETE
            int best_score = -1;
            for (uint32_t i = 0; i < fetch; ++i) {
                LjVkPhysicalDeviceProperties props{};
                pProps(devs[i], &props);
                int score = (props.deviceType == 2u) ? 3 : (props.deviceType == 1u ? 2 : 1);
                if (score > best_score) {
                    best_score = score;
                    copy_cstr(caps.primary_gpu_name, props.deviceName);
                }
            }
        }
    }
    pDestroy(instance, nullptr);
}
#endif

DeviceCapabilities detect_device_caps_once() noexcept {
    DeviceCapabilities caps{};
#if defined(_WIN32) || defined(__linux__)
    detail::DynLib lib;
    constexpr auto lazy = detail::DynLib::Binding::Lazy;
#if defined(_WIN32)
    constexpr char vulkan_name[] = "vulkan-1.dll";
#if defined(LITEJPEG_ENABLE_NVJPEG)
    constexpr const char* nvjpeg_names[] = {"nvjpeg64_13.dll", "nvjpeg64_12.dll"};
#endif
#else
    constexpr char vulkan_name[] = "libvulkan.so.1";
#if defined(LITEJPEG_ENABLE_NVJPEG)
    constexpr const char* nvjpeg_names[] = {"libnvjpeg.so.13", "libnvjpeg.so.12", "libnvjpeg.so"};
#endif
#endif
    if (lib.open(vulkan_name, lazy)) probe_vulkan(lib, caps);
#if defined(_WIN32)
    caps.has_d3d12_runtime = lib.open("d3d12.dll") && lib.open("dxgi.dll");
#endif
    caps.has_cuda_runtime = lib.open(detail::cuda::driver_name, lazy);
#if defined(LITEJPEG_ENABLE_NVJPEG)
    caps.has_nvjpeg_runtime = lib.try_open_any(nvjpeg_names, lazy);
#endif
#if defined(__linux__)
    caps.has_vaapi_runtime = lib.open("libva.so.2", lazy);
#endif
#elif defined(__APPLE__) && defined(LITEJPEG_ENABLE_VIDEOTOOLBOX)
    detail::DynLib cf, iio, cg;
    constexpr auto lazy = detail::DynLib::Binding::Lazy;
    caps.has_videotoolbox_runtime =
        cf.open("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation", lazy) &&
        iio.open("/System/Library/Frameworks/ImageIO.framework/ImageIO", lazy) &&
        cg.open("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics", lazy) &&
        cf.symbol("CFDataCreate") && cf.symbol("CFRelease") &&
        iio.symbol("CGImageSourceCreateWithData") && iio.symbol("CGImageSourceCreateImageAtIndex") &&
        cg.symbol("CGBitmapContextCreate") && cg.symbol("CGContextDrawImage");
    if (caps.has_videotoolbox_runtime) {
#if defined(__aarch64__) || defined(_M_ARM64)
        copy_cstr(caps.primary_gpu_name, "Apple Silicon VideoToolbox/ImageIO");
#else
        copy_cstr(caps.primary_gpu_name, "Apple VideoToolbox/ImageIO");
#endif
    }
#endif
    return caps;
}

bool is_cpu_backend_id(BackendId id) noexcept {
    return id == BackendId::Scalar || id == BackendId::Sse41 || id == BackendId::Avx2 ||
           id == BackendId::Avx512 || id == BackendId::Neon || id == BackendId::Sve2 ||
           id == BackendId::Rvv || id == BackendId::Wasm128;
}

} // namespace

const DeviceCapabilities& probe_device_capabilities() noexcept {
    static const DeviceCapabilities caps = detect_device_caps_once();
    return caps;
}

const RuntimeCapabilities& probe_runtime_capabilities() noexcept {
    static const RuntimeCapabilities caps = []() noexcept {
        const auto& hw = probe_hardware_caps();
        using runtime_detail::resolve_cpu_backend;
        return RuntimeCapabilities{resolve_cpu_backend(BackendId::Auto, hw), hw.logical_cores, hw.has_sse41,
                                   resolve_cpu_backend(BackendId::Avx2, hw) == BackendId::Avx2,
                                   resolve_cpu_backend(BackendId::Avx512, hw) == BackendId::Avx512,
                                   hw.has_neon, probe_device_capabilities()};
    }();
    return caps;
}

bool is_backend_available_on_host(BackendId id) noexcept {
    if (id == BackendId::HwNvJpeg) return probe_device_capabilities().has_nvjpeg_runtime;
    if (id == BackendId::CudaCompute) return probe_device_capabilities().has_cuda_runtime;
    if (id == BackendId::VulkanCompute) {
        const auto& caps = probe_device_capabilities();
        return caps.has_vulkan_runtime && caps.vulkan_device_count > 0u;
    }
    if (id == BackendId::HwVideoToolbox) return probe_device_capabilities().has_videotoolbox_runtime;
    return id == BackendId::Auto || runtime_detail::resolve_cpu_backend(id) == id;
}

RouteDecision AutoRouter::select(std::span<IDecodeBackend* const> backends,
                                 BackendId cpu_best,
                                 const ImageInfo& info,
                                 const DecodeOptions& opt,
                                 OutputKind out_kind,
                                 RoutePolicy policy,
                                 size_t batch_size) noexcept {
    if (opt.force_backend != BackendId::Auto) {
        for (IDecodeBackend* b : backends) {
            if (b && b->id() == opt.force_backend && b->supports(info, opt, out_kind)) {
                return RouteDecision{b, b->id()};
            }
        }
        if (out_kind == OutputKind::Host && is_cpu_backend_id(opt.force_backend)) {
            return RouteDecision{nullptr, cpu_best};
        }
        return RouteDecision{nullptr, BackendId::Auto};
    }

    IDecodeBackend* best_plugin = nullptr;
    double best_score = std::numeric_limits<double>::max();

    for (IDecodeBackend* b : backends) {
        if (!b || !b->supports(info, opt, out_kind)) continue;
        BackendCostEstimate est = b->estimate_cost(info, opt, out_kind, batch_size, policy);
        if (!est.supported) continue;
        double score = est.estimated_microseconds;
        if (policy == RoutePolicy::MinPower && b->tier() == BackendTier::HwFixedFunction) {
            score *= 0.25;
        } else if (policy == RoutePolicy::MaxThroughput && batch_size >= 4u) {
            score *= (b->tier() == BackendTier::HwFixedFunction) ? 0.85 : 0.90;
        } else if (policy == RoutePolicy::MinLatency && out_kind == OutputKind::Host && batch_size <= 1u) {
            score *= 1.25;
        }
        if (score < best_score) {
            best_score = score;
            best_plugin = b;
        }
    }

    if (out_kind == OutputKind::Device) {
        if (best_plugin) {
            return RouteDecision{best_plugin, best_plugin->id()};
        }
        return RouteDecision{nullptr, BackendId::Auto};
    }

    // OutputKind::Host: compare best registered plugin against native CPU SIMD tier
    const double cpu_mp = (static_cast<double>(info.width) * info.height) / 1e6;
    const double cpu_est_us = (cpu_mp > 0.0) ? (cpu_mp * 2800.0) : 50.0;
    if (best_plugin && best_score < cpu_est_us) {
        return RouteDecision{best_plugin, best_plugin->id()};
    }
    return RouteDecision{nullptr, cpu_best};
}

} // namespace litejpeg
