#include "durability.hpp"

#include "../support/alloc_guard.hpp"
#include "../support/surface_helpers.hpp"
#include "litejpeg/cuda_compute_backend.hpp"
#include "litejpeg/c_api.h"
#include "litejpeg/nvjpeg_backend.hpp"
#include "litejpeg/videotoolbox_backend.hpp"
#include "litejpeg/vulkan_compute_backend.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <memory>

namespace litejpeg::durability {

namespace {

using namespace test_support;

class MockSurfaceBackend final : public litejpeg::IDecodeBackend {
public:
    bool fail_device_lost = false;
    litejpeg::BackendId id_val = litejpeg::BackendId::VulkanCompute;

    litejpeg::BackendTier tier() const noexcept override { return litejpeg::BackendTier::GpuCompute; }
    litejpeg::BackendId   id()   const noexcept override { return id_val; }
    bool supports(const litejpeg::ImageInfo&, const litejpeg::DecodeOptions&,
                  litejpeg::OutputKind) const noexcept override {
        return true;
    }
    litejpeg::BackendCostEstimate estimate_cost(const litejpeg::ImageInfo&, const litejpeg::DecodeOptions&,
                                                litejpeg::OutputKind, size_t, litejpeg::RoutePolicy) const noexcept override {
        return litejpeg::BackendCostEstimate{true, 10.0, 0, 0};
    }
    litejpeg::DecodeResult decode_surface(std::span<const uint8_t>, const litejpeg::ImageInfo& info,
                                        const litejpeg::DecodeOptions&, litejpeg::OutputSurface& dst) noexcept override {
        litejpeg::DecodeResult r{};
        r.actual_backend = id_val;
        if (fail_device_lost) {
            r.code = litejpeg::ErrorCode::DeviceLost;
            return r;
        }
        if (dst.kind == litejpeg::OutputKind::Device) {
            r.code = litejpeg::ErrorCode::Ok;
            r.output.validity = litejpeg::OutputValidity::CompleteFullFrame;
            r.output.valid_rows = info.scaled_height;
            r.output.total_rows = info.scaled_height;
            return r;
        }
        r.code = litejpeg::ErrorCode::DeviceLost;
        return r;
    }
    void close() noexcept override {}
};

bool test_hw_probe_and_autorouter(const std::vector<uint8_t>& edges512) {
    std::cout << "[Durability] HW device probe + AutoRouter + DeviceLost fallback... ";
    const auto& dcaps = litejpeg::probe_device_capabilities();
    (void)dcaps;

    litejpeg::Decoder dec;
    litejpeg::ImageInfo info{};
    if (!dec.probe_header(edges512, info).ok()) return false;

    std::vector<uint8_t> host_ref(512u * 512u * 3u);
    std::vector<uint8_t> host_out(512u * 512u * 3u);
    auto hsurf_ref = litejpeg::HostSurface::from_packed(host_ref.data(), host_ref.size(), 512, 512, 512 * 3u, litejpeg::PixelFormat::RGB24);
    if (!dec.decode(edges512, hsurf_ref).ok()) return false;

    // 1. DeviceSurface with no plugin -> BackendUnavailable; null handle -> InvalidArgument
    litejpeg::OutputSurface dev_surf{};
    dev_surf.kind = litejpeg::OutputKind::Device;
    dev_surf.device.handle_type = litejpeg::DeviceHandleType::VulkanImage;
    dev_surf.device.handle = 0;
    dev_surf.device.width = 512;
    dev_surf.device.height = 512;
    if (dec.decode_surface(edges512, dev_surf).code != litejpeg::ErrorCode::InvalidArgument) {
        std::cerr << "\nFAIL null DeviceSurface not rejected!\n";
        return false;
    }
    dev_surf.device.handle = 0x12345678ULL;
    if (dec.decode_surface(edges512, dev_surf).code != litejpeg::ErrorCode::BackendUnavailable) {
        std::cerr << "\nFAIL unsupported DeviceSurface did not return BackendUnavailable!\n";
        return false;
    }

    // 2. Register MockDeviceBackend -> handles DeviceSurface + falls back cleanly on DeviceLost for Host
    MockSurfaceBackend mock;
    if (!dec.register_backend(&mock)) return false;

    auto dr_dev = dec.decode_surface(edges512, dev_surf);
    if (!dr_dev.ok() || dr_dev.actual_backend != litejpeg::BackendId::VulkanCompute) {
        std::cerr << "\nFAIL DeviceSurface dispatch via AutoRouter!\n";
        return false;
    }

    mock.fail_device_lost = true;
    auto dr_dev_lost = dec.decode_surface(edges512, dev_surf);
    if (dr_dev_lost.code != litejpeg::ErrorCode::DeviceLost ||
        dr_dev_lost.output.validity != litejpeg::OutputValidity::None) {
        std::cerr << "\nFAIL DeviceLost on DeviceSurface should not conceal/fallback!\n";
        return false;
    }

    litejpeg::OutputSurface h_out_surf{};
    h_out_surf.kind = litejpeg::OutputKind::Host;
    h_out_surf.host = litejpeg::HostSurface::from_packed(host_out.data(), host_out.size(), 512, 512, 512 * 3u, litejpeg::PixelFormat::RGB24);
    litejpeg::DecodeOptions forced{};
    forced.force_backend = litejpeg::BackendId::VulkanCompute;
    auto dr_fallback = dec.decode_surface(edges512, h_out_surf, forced);
    if (!dr_fallback.ok() ||
        !dr_fallback.has_warning(litejpeg::WarningFlag::BackendFallback) ||
        host_out != host_ref) {
        std::cerr << "\nFAIL HostSurface DeviceLost automatic CPU fallback!\n";
        return false;
    }

    std::cout << "PASS (vk=" << (dcaps.has_vulkan_runtime ? "yes" : "no")
              << ", devs=" << dcaps.vulkan_device_count
              << ", gpu=\"" << (dcaps.primary_gpu_name[0] ? dcaps.primary_gpu_name : "none") << "\")\n";
    return true;
}

bool test_nvjpeg_modes(const std::vector<uint8_t>& jpeg) {
    using namespace litejpeg;
    for (const auto mode : {NvJpegMode::Hardware, NvJpegMode::GpuHybrid}) {
        const char* name = mode == NvJpegMode::Hardware ? "Hardware" : "GpuHybrid";
        CountingGuardAllocator alloc;
        NvJpegBackend nv(NvJpegConfig{mode, 4, 0});
        if (!nv.is_available()) {
            std::cout << "[Durability] nvJPEG " << name << ": SKIP (mode unavailable)\n";
            continue;
        }
        Decoder decoder(&alloc);
        ImageInfo info{};
        if (nv.runtime_info().active_mode != mode || !decoder.register_backend(&nv) ||
            !decoder.probe_header(jpeg, info).ok()) {
            std::cerr << "FAIL nvJPEG " << name << " setup\n";
            return false;
        }
        DecodeOptions opt{};
        opt.force_backend = BackendId::HwNvJpeg;
        const uint32_t pitch = info.width * 3u;
        const uint64_t ptr = nv.alloc_device(static_cast<size_t>(pitch) * info.height);
        if (!ptr) {
            std::cerr << "FAIL nvJPEG " << name << " device allocation\n";
            return false;
        }
        OutputSurface dst{};
        dst.kind = OutputKind::Device;
        dst.device = {DeviceHandleType::CudaDevicePtr, 0, 0, info.width, info.height, pitch, opt.format};
        const auto null_handle = nv.decode_surface(jpeg, info, opt, dst);
        dst.device.handle = ptr;
        dst.device.pitch_bytes = pitch - 1;
        const auto short_pitch = nv.decode_surface(jpeg, info, opt, dst);
        dst.device.pitch_bytes = pitch;
        const auto valid = decoder.decode_surface(jpeg, dst, opt);
        nv.free_device(ptr);
        decoder.close();
        nv.close();
        if (null_handle.code != ErrorCode::InvalidArgument || short_pitch.code != ErrorCode::InvalidArgument ||
            !valid.ok() || valid.actual_backend != BackendId::HwNvJpeg || nv.is_available() ||
            alloc.live_count() != 0 || alloc.live_bytes() != 0) {
            std::cerr << "FAIL nvJPEG " << name << " null=" << int(null_handle.code)
                      << " short_pitch=" << int(short_pitch.code) << " decode=" << int(valid.code)
                      << " live_allocations=" << alloc.live_count() << " bytes=" << alloc.live_bytes() << "\n";
            return false;
        }
        std::cout << "[Durability] nvJPEG " << name << ": PASS (0 host leaks)\n";
    }
    return true;
}

bool test_cuda_compute_durability(const std::vector<uint8_t>& edges512, const std::vector<uint8_t>& tex1080rst) {
    using namespace litejpeg;
    CountingGuardAllocator alloc;
    CudaComputeBackend backend;
    Decoder dec(&alloc);
    ImageInfo info{}, rst_info{};
    if (backend.id() != BackendId::CudaCompute || backend.tier() != BackendTier::GpuCompute ||
        !dec.probe_header(edges512, info).ok() || !dec.probe_header(tex1080rst, rst_info).ok() ||
        backend.supports(info, {}, OutputKind::Host)) return false;

    constexpr uint8_t sentinel = kEdgeSentinel;
    const auto stride = [](const ImageInfo& image) { return static_cast<size_t>(image.width) * 3u + 7u; };
    auto surface = [&](const ImageInfo& image, uint8_t* ptr) {
        return HostSurface::from_packed(ptr, stride(image) * image.height, image.width, image.height,
                                        stride(image), PixelFormat::RGB24);
    };
    std::vector<uint8_t> ref(stride(info) * info.height, sentinel);
    BatchItem probe{};
    probe.src = edges512;
    probe.dst = surface(info, ref.data());
    probe.opt.force_backend = BackendId::CudaCompute;
    dec.decode_batch({&probe, 1});
    if (probe.result.code != ErrorCode::BackendUnavailable || !dec.register_backend(&backend)) return false;
    OutputSurface host{};
    host.host = probe.dst;
    const auto cpu = dec.decode_surface(edges512, host, DecodeOptions{});
    if (!cpu.ok() || cpu.actual_backend == BackendId::CudaCompute) return false;
    if (backend.alloc_device(0) != 0 || backend.alloc_pinned_host(0) != nullptr) return false;
    backend.free_device(0);
    backend.free_pinned_host(nullptr);
    uint8_t local = 0;
    backend.free_pinned_host(&local);
    const bool available = backend.is_available();
    if (available) {
        const auto handle = backend.alloc_device(ref.size());
        if (!handle) return false;
        backend.free_device(handle);
        std::vector<uint8_t> rst_ref(stride(rst_info) * rst_info.height, sentinel);
        host.host = surface(rst_info, rst_ref.data());
        const auto cpu_rst = dec.decode_surface(tex1080rst, host, DecodeOptions{});
        if (!cpu_rst.ok() || cpu_rst.actual_backend == BackendId::CudaCompute) return false;

        const size_t total = ref.size() * 4u + rst_ref.size();
        auto release = [&](uint8_t* ptr) { backend.free_pinned_host(ptr); };
        std::unique_ptr<uint8_t, decltype(release)> pool(static_cast<uint8_t*>(backend.alloc_pinned_host(total)), release);
        if (!pool) return false;
        std::memset(pool.get(), sentinel, total);
        auto* next = pool.get();
        BatchItem items[5]{};
        for (size_t i = 0; i < 5; ++i) {
            items[i].src = i == 4 ? tex1080rst : edges512;
            items[i].dst = surface(i == 4 ? rst_info : info, next);
            items[i].opt.force_backend = BackendId::CudaCompute;
            items[i].opt.error_policy = ErrorPolicy::Strict;
            next += items[i].dst.planes[0].size_bytes;
        }
        items[0].src = {};
        items[2].dst.planes[0].size_bytes = (info.height - 1u) * stride(info) + info.width * 3u - 1u;
        items[3].src = items[3].src.first(edges512.size() / 2u);
        dec.decode_batch(items);
        const auto trunc = items[3].result.code;
        if (items[0].result.code != ErrorCode::InvalidHeader ||
            items[2].result.code != ErrorCode::OutputBufferTooSmall ||
            (trunc != ErrorCode::TruncatedInput && trunc != ErrorCode::CorruptEntropy &&
             trunc != ErrorCode::InvalidHeader && trunc != ErrorCode::NeedMoreInput)) {
            std::cerr << "FAIL CUDA-SM rejected-item codes " << int(items[0].result.code) << ", "
                      << int(items[2].result.code) << ", " << int(items[3].result.code) << "\n";
            return false;
        }
        for (const auto i : {0u, 2u, 3u}) {
            const auto* ptr = items[i].dst.planes[0].data;
            if (!sentinel_intact({ptr, ref.size()})) return false;
        }
        for (const auto i : {1u, 4u}) {
            const auto& expected = i == 1 ? ref : rst_ref;
            const auto& plane = items[i].dst.planes[0];
            if (!items[i].result.ok() || items[i].result.actual_backend != BackendId::CudaCompute ||
                !std::equal(expected.begin(), expected.end(), plane.data)) return false;
            for (uint32_t y = 0; y < plane.height; ++y) {
                const auto* row = plane.data + y * plane.stride_bytes;
                if (!sentinel_intact({row + plane.width * 3u, plane.stride_bytes - plane.width * 3u})) return false;
            }
        }

        // VRAM->VRAM negative, bounds, and 0xAD sentinel preservation checks.
        const size_t row = size_t(info.width) * 3u;
        const size_t full_bytes = row * info.height;
        const size_t rst_row = size_t(rst_info.width) * 3u;
        const uint64_t src_ok = backend.alloc_device(edges512.size());
        const uint64_t src_rst = backend.alloc_device(tex1080rst.size());
        const uint64_t src_trunc = backend.alloc_device(edges512.size() / 2u);
        const uint64_t dst_ok = backend.alloc_device(full_bytes);
        const uint64_t dst_small = backend.alloc_device(4096u);
        const uint64_t dst_bad = backend.alloc_device(full_bytes);
        if (!src_ok || !src_rst || !src_trunc || !dst_ok || !dst_small || !dst_bad) return false;
        std::vector<uint8_t> v_sentinel(full_bytes, sentinel), v_read(full_bytes, 0);
        if (!backend.copy_host_to_device(src_ok, edges512.size(), edges512.data(), edges512.size(), edges512.size(), 1) ||
            !backend.copy_host_to_device(src_rst, tex1080rst.size(), tex1080rst.data(), tex1080rst.size(), tex1080rst.size(), 1) ||
            !backend.copy_host_to_device(src_trunc, edges512.size() / 2u, edges512.data(),
                                         edges512.size() / 2u, edges512.size() / 2u, 1) ||
            !backend.copy_host_to_device(dst_bad, full_bytes, v_sentinel.data(), full_bytes, full_bytes, 1)) {
            return false;
        }
        DecodeOptions vopt{};
        vopt.force_backend = BackendId::CudaCompute;
        auto ds_bad = make_cuda_surface(info, dst_bad, static_cast<uint32_t>(row), PixelFormat::RGB24);
        auto ds_small = make_cuda_surface(rst_info, dst_small, static_cast<uint32_t>(rst_row), PixelFormat::RGB24);
        DeviceSurface ds_mismatch{DeviceHandleType::CudaDevicePtr, dst_bad, 0, info.width + 8u, info.height, 0, PixelFormat::RGB24};
        DeviceBufferView view_null{DeviceHandleType::CudaDevicePtr, 0, 0, edges512.size()};
        DeviceBufferView view_zero{DeviceHandleType::CudaDevicePtr, src_ok, 0, 0};
        DeviceBufferView view_host{DeviceHandleType::CudaDevicePtr, reinterpret_cast<uintptr_t>(edges512.data()), 0, edges512.size()};
        DeviceBufferView view_wrong_dev{DeviceHandleType::CudaDevicePtr, src_ok, 99u, edges512.size()};
        DeviceBufferView view_trunc{DeviceHandleType::CudaDevicePtr, src_trunc, 0, edges512.size() / 2u};
        DeviceBufferView view_ok{DeviceHandleType::CudaDevicePtr, src_ok, 0, edges512.size()};
        DeviceBufferView view_rst{DeviceHandleType::CudaDevicePtr, src_rst, 0, tex1080rst.size()};
        const auto r_null = backend.decode_vram_to_vram(view_null, ds_bad, vopt);
        const auto r_zero = backend.decode_vram_to_vram(view_zero, ds_bad, vopt);
        const auto r_host = backend.decode_vram_to_vram(view_host, ds_bad, vopt);
        const auto r_dev = backend.decode_vram_to_vram(view_wrong_dev, ds_bad, vopt);
        const auto r_trunc = backend.decode_vram_to_vram(view_trunc, ds_bad, vopt);
        const auto r_dim = backend.decode_vram_to_vram(view_ok, ds_mismatch, vopt);
        const auto r_small = backend.decode_vram_to_vram(view_rst, ds_small, vopt);
        if (r_null.code != ErrorCode::InvalidArgument || r_zero.code != ErrorCode::InvalidArgument ||
            r_host.code != ErrorCode::InvalidArgument || r_dev.code != ErrorCode::InvalidArgument ||
            (r_trunc.code != ErrorCode::TruncatedInput && r_trunc.code != ErrorCode::CorruptEntropy &&
             r_trunc.code != ErrorCode::InvalidHeader && r_trunc.code != ErrorCode::NeedMoreInput) ||
            r_dim.code != ErrorCode::InvalidArgument || r_small.code != ErrorCode::OutputBufferTooSmall ||
            !backend.copy_device_to_host(v_read.data(), full_bytes, dst_bad, full_bytes, full_bytes, 1) ||
            v_read != v_sentinel) {
            std::cerr << "FAIL CUDA-SM VRAM->VRAM negative/sentinel checks\n";
            return false;
        }
        DeviceBufferView mix_srcs[2]{view_ok, view_trunc};
        DeviceSurface mix_dsts[2]{
            make_cuda_surface(info, dst_ok, static_cast<uint32_t>(row), PixelFormat::RGB24), ds_bad};
        DecodeResult mix_res[2]{};
        if (!backend.decode_batch_vram_to_vram(mix_srcs, mix_dsts, vopt, mix_res) ||
            !mix_res[0].ok() || mix_res[1].ok() ||
            !backend.copy_device_to_host(v_read.data(), full_bytes, dst_bad, full_bytes, full_bytes, 1) ||
            v_read != v_sentinel) {
            std::cerr << "FAIL CUDA-SM mixed VRAM->VRAM isolation check\n";
            return false;
        }
        // Verify async host & device queue drain cleanly when free/close runs.
        const std::span<const uint8_t> d_src = edges512;
        DecodeResult async_dr{};
        if (!backend.submit_batch_device_async({&d_src, 1}, {mix_dsts, 1}, vopt, {&async_dr, 1}) ||
            !backend.submit_batch_host_async({items + 1, 1})) {
            std::cerr << "FAIL CUDA-SM async queue submit durability\n";
            return false;
        }
        backend.free_device(src_ok);
        backend.free_device(src_rst);
        backend.free_device(src_trunc);
        backend.free_device(dst_ok);
        backend.free_device(dst_small);
        backend.free_device(dst_bad);
    }
    backend.close();
    backend.close();
    probe.result = {};
    dec.decode_batch({&probe, 1});
    dec.close();
    if (probe.result.code != ErrorCode::BackendUnavailable || backend.is_available() ||
        alloc.live_count() != 0 || alloc.live_bytes() != 0) return false;
    std::cout << "[Durability] CUDA-SM " << (available ? "PASS" : "SKIP (no CUDA driver runtime)")
              << " (closed routing checked, 0 host leaks)\n";
    return true;
}

bool test_nvjpeg_batch(const std::vector<uint8_t>& jpeg) {
    using namespace litejpeg;
    std::cout << "[Durability] nvJPEG routing, batch isolation and pitched output... ";
    CountingGuardAllocator alloc;
    NvJpegBackend backend;
    Decoder decoder(&alloc);
    ImageInfo info{};
    if (!decoder.probe_header(jpeg, info).ok() || !decoder.register_backend(&backend)) return false;
    const size_t row = static_cast<size_t>(info.width) * 3;
    const size_t stride = row + 7;
    const size_t bytes = stride * info.height;
    constexpr uint8_t sentinel = kEdgeSentinel;
    std::vector<uint8_t> reference(bytes, sentinel), output(bytes, sentinel);
    auto surface = [&](std::vector<uint8_t>& pixels) noexcept {
        return HostSurface::from_packed(pixels.data(), bytes, info.width, info.height, stride, PixelFormat::RGB24);
    };
    auto ref = surface(reference);
    if (!decoder.decode(jpeg, ref).ok()) return false;
    BatchItem items[5]{};
    items[0].src = jpeg;
    items[0].dst = surface(output);
    decoder.decode_batch({items, 1});
    if (!items[0].result.ok() || items[0].result.actual_backend == BackendId::HwNvJpeg ||
        output != reference || backend.supports(info, {}, OutputKind::Host)) return false;

    if (backend.alloc_pinned_host(0) != nullptr) return false;
    backend.free_pinned_host(nullptr);
    uint8_t local_byte = 0;
    backend.free_pinned_host(&local_byte);
    if (backend.wait_batch_host_async() || backend.wait_batch_device_async()) return false;
    std::vector<uint8_t> readback(bytes, sentinel);
    const bool available = backend.is_available();
    if (available) {
        DecodeOptions forced{};
        forced.force_backend = BackendId::HwNvJpeg;
        std::vector<std::vector<uint8_t>> batch_pixels(5, std::vector<uint8_t>(bytes, sentinel));
        for (size_t i = 0; i < batch_pixels.size(); ++i) {
            items[i].src = jpeg;
            items[i].dst = surface(batch_pixels[i]);
            items[i].opt = forced;
        }
        const size_t tight_bytes = row * info.height;
        auto release = [&](uint8_t* p) { backend.free_pinned_host(p); };
        std::unique_ptr<uint8_t, decltype(release)> pinned(
            static_cast<uint8_t*>(backend.alloc_pinned_host(tight_bytes + bytes)), release);
        if (!pinned) return false;
        std::memset(pinned.get(), sentinel, tight_bytes + bytes);
        items[1].dst = HostSurface::from_packed(pinned.get(), tight_bytes, info.width, info.height, row, forced.format);
        items[3].dst.planes[0].data = pinned.get() + tight_bytes;
        items[0].src = {};
        items[2].dst.planes[0].size_bytes = row - 1;
        decoder.decode_batch(items);
        if (items[0].result.code != ErrorCode::InvalidHeader ||
            items[2].result.code != ErrorCode::OutputBufferTooSmall) {
            std::cerr << "FAIL nvJPEG mixed batch error codes " << int(items[0].result.code)
                      << ", " << int(items[2].result.code) << "\n";
            return false;
        }
        for (const auto i : {1u, 3u, 4u}) {
            const auto& r = items[i].result;
            if (!r.ok() || r.actual_backend != BackendId::HwNvJpeg ||
                r.output.validity != OutputValidity::CompleteFullFrame ||
                r.output.valid_rows != info.height || items[i].info.width != info.width) {
                std::cerr << "FAIL nvJPEG mixed batch item " << i << " code=" << int(r.code) << "\n";
                return false;
            }
        }

        DeviceSurface device{};
        device.handle_type = DeviceHandleType::CudaDevicePtr;
        device.handle = backend.alloc_device(bytes);
        if (!device.handle) return false;
        device.format = PixelFormat::RGB24;
        device.width = info.width;
        device.height = info.height;
        device.pitch_bytes = static_cast<uint32_t>(stride);
        const std::span<const uint8_t> src = jpeg;
        DecodeResult result{};
        const bool decoded = backend.decode_batch_device({&src, 1}, {&device, 1}, forced, {&result, 1}) &&
                             result.ok() && backend.copy_device_to_host(readback.data(), stride, device.handle,
                                                                        stride, row, info.height);
        OutputSurface single{};
        single.kind = OutputKind::Device;
        single.device = device;
        const auto direct = decoder.decode_surface(jpeg, single, forced);
        DeviceBatchItem dev_item{};
        dev_item.src = jpeg;
        dev_item.dst = device;
        dev_item.opt = forced;
        decoder.decode_batch_device({&dev_item, 1});
        DecodeResult async_dev_res{};
        const bool async_dev = backend.submit_batch_device_async({&src, 1}, {&device, 1}, forced, {&async_dev_res, 1}) &&
                               backend.wait_batch_device_async() && async_dev_res.ok();
        backend.free_device(device.handle);
        if (!decoded || !direct.ok() || direct.actual_backend != BackendId::HwNvJpeg ||
            !dev_item.result.ok() || !async_dev ||
            sentinel_intact(readback)) {
            std::cerr << "FAIL nvJPEG pitched device decode/readback\n";
            return false;
        }
        auto check_mixed = [&] {
            if (items[0].result.code != ErrorCode::InvalidHeader ||
                items[2].result.code != ErrorCode::OutputBufferTooSmall) return false;
            for (const auto i : {0u, 2u}) {
                if (!std::all_of(batch_pixels[i].begin(), batch_pixels[i].end(),
                                 [](uint8_t v) { return v == sentinel; })) return false;
            }
            for (const auto i : {1u, 3u, 4u}) {
                const auto& item_result = items[i].result;
                if (!item_result.ok() || item_result.actual_backend != BackendId::HwNvJpeg ||
                    item_result.output.valid_rows != info.height) return false;
                const auto& plane = items[i].dst.planes[0];
                for (uint32_t y = 0; y < info.height; ++y) {
                    const auto* data = plane.data + y * plane.stride_bytes;
                    if (std::memcmp(data, readback.data() + y * stride, row) == 0 &&
                        sentinel_intact({data + row, plane.stride_bytes - row}))
                        continue;
                    std::cerr << "FAIL nvJPEG mixed batch pixels or row padding on item " << i << "\n";
                    return false;
                }
            }
            return true;
        };
        if (!check_mixed()) return false;
        for (auto& pixels : batch_pixels) std::fill(pixels.begin(), pixels.end(), sentinel);
        std::memset(pinned.get(), sentinel, tight_bytes + bytes);
        for (auto& item : items) item.result = {};
        const std::span<BatchItem> fifo(items);
        const bool queued = backend.submit_batch_host_async(fifo.first(2)) &&
                            backend.submit_batch_host_async(fifo.last(2)) &&
                            backend.submit_batch_host_async(fifo.subspan(2, 1));
        const bool oldest_complete = queued && items[0].result.code == ErrorCode::InvalidHeader &&
            items[1].result.ok() && items[1].result.actual_backend == BackendId::HwNvJpeg &&
            std::memcmp(pinned.get(), readback.data(), row) == 0;
        const bool second_complete = backend.wait_batch_host_async() &&
            items[3].result.ok() && items[4].result.ok() && batch_pixels[4] == readback;
        const bool error_batch = backend.wait_batch_host_async();
        if (!oldest_complete || !second_complete || !error_batch ||
            backend.wait_batch_host_async() || !check_mixed()) {
            std::cerr << "FAIL nvJPEG async host FIFO results, pixels or padding\n";
            return false;
        }

        pinned.reset();

        OutputSurface planar{};
        planar.host.format = PixelFormat::PlanarYCbCr8;
        planar.host.num_planes = 3;
        std::vector<uint8_t> planes[3];
        for (size_t c = 0; c < 3; ++c) {
            const auto& comp = info.components[c];
            planes[c].assign(static_cast<size_t>(comp.comp_width) * comp.comp_height, sentinel);
            planar.host.planes[c] = {planes[c].data(), planes[c].size(), comp.comp_width,
                                     comp.comp_width, comp.comp_height};
        }
        --planar.host.planes[2].size_bytes;
        forced.format = planar.host.format;
        if (decoder.decode_surface(jpeg, planar, forced).code != ErrorCode::OutputBufferTooSmall ||
            backend.decode_surface(jpeg, info, forced, planar).code != ErrorCode::OutputBufferTooSmall) {
            std::cerr << "FAIL nvJPEG accepted undersized Cr plane or returned wrong error\n";
            return false;
        }
        for (const auto& plane : planes) {
            if (!sentinel_intact(plane)) {
                std::cerr << "FAIL nvJPEG wrote to rejected planar surface\n";
                return false;
            }
        }

        decoder.set_route_policy(RoutePolicy::MinPower);
        OutputSurface host{};
        host.host = surface(output);
        std::fill(output.begin(), output.end(), sentinel);
        const auto strict = decoder.decode_surface(jpeg, host, {});
        if (!strict.ok() || strict.actual_backend == BackendId::HwNvJpeg || output != reference) {
            std::cerr << "FAIL strict MinPower CPU routing or pixel parity\n";
            return false;
        }
        DecodeOptions relaxed{};
        relaxed.strict_bit_exact_mode = false;
        const auto auto_gpu = decoder.decode_surface(jpeg, host, relaxed);
        const bool expect_single_gpu = backend.runtime_info().hw_engine_active;
        if (!auto_gpu.ok() || (auto_gpu.actual_backend == BackendId::HwNvJpeg) != expect_single_gpu ||
            output != (expect_single_gpu ? readback : reference)) {
            std::cerr << "FAIL relaxed MinPower surface routing or pixels\n";
            return false;
        }
        for (size_t i = 0; i < batch_pixels.size(); ++i) {
            items[i].src = jpeg;
            items[i].opt = relaxed;
            std::fill(batch_pixels[i].begin(), batch_pixels[i].end(), sentinel);
            items[i].dst = surface(batch_pixels[i]);
        }
        decoder.decode_batch(items);
        for (size_t i = 0; i < batch_pixels.size(); ++i) {
            if (!items[i].result.ok() || items[i].result.actual_backend != BackendId::HwNvJpeg ||
                batch_pixels[i] != readback) {
                std::cerr << "FAIL relaxed MinPower batch routing or pixels on item " << i << "\n";
                return false;
            }
        }
    }
    {
        ThreadPoolExecutor pool(4);
        Decoder hybrid(&alloc, {}, &pool);
        if (!hybrid.register_backend(&backend)) return false;
        hybrid.set_route_policy(RoutePolicy::MaxThroughput);
        std::vector<BatchItem> batch(16);
        std::vector<std::vector<uint8_t>> pixels(batch.size(), std::vector<uint8_t>(bytes, sentinel));
        for (size_t i = 0; i < batch.size(); ++i) {
            batch[i].src = jpeg;
            batch[i].dst = surface(pixels[i]);
            batch[i].opt.strict_bit_exact_mode = false;
            batch[i].opt.force_backend = BackendId::Auto;
        }
        hybrid.decode_batch(batch);
        for (size_t i = 0; i < batch.size(); ++i) {
            const auto& result = batch[i].result;
            const bool gpu = result.actual_backend == BackendId::HwNvJpeg;
            if (!result.ok() || result.output.validity != OutputValidity::CompleteFullFrame ||
                result.output.valid_rows != info.height || (gpu && !available) ||
                pixels[i] != (gpu ? readback : reference)) {
                std::cerr << "FAIL MaxThroughput batch on item " << i << " backend="
                          << int(result.actual_backend) << " code=" << int(result.code) << "\n";
                return false;
            }
        }
        hybrid.close();
    }
    decoder.close();
    backend.close();
    backend.close();
    items[0].dst = surface(output);
    items[0].src = jpeg;
    items[0].opt.force_backend = BackendId::HwNvJpeg;
    Decoder closed_probe(&alloc);
    if (!closed_probe.register_backend(&backend)) return false;
    closed_probe.decode_batch({items, 1});
    const auto closed_single = closed_probe.decode(jpeg, items[0].dst, items[0].opt);
    if (items[0].result.code != ErrorCode::BackendUnavailable ||
        closed_single.code != ErrorCode::BackendUnavailable) return false;
    closed_probe.close();
    if (backend.is_available() || backend.alloc_device(16) || backend.alloc_pinned_host(64) ||
        backend.synchronize() || alloc.live_count() != 0 || alloc.live_bytes() != 0) return false;

    // Verify zero leaks + safe lifetime when CudaComputeBackend closes before Decoder after chaining,
    // plus scale and ROI host decode allocations cleanly released.
    if (available) {
        CountingGuardAllocator chain_alloc;
        NvJpegBackend nv_chain;
        CudaComputeBackend cc_chain;
        if (nv_chain.is_available() && cc_chain.is_available()) {
            Decoder cdec(&chain_alloc);
            if (!cdec.register_backend(&nv_chain) || !cdec.register_backend(&cc_chain)) return false;
            const auto opt_rgba = DecodeOptions::gpu_max_throughput(PixelFormat::RGBA32);
            const auto lay_rgba = compute_output_layout(info, opt_rgba);
            std::vector<uint8_t> rgba_buf(lay_rgba.total_bytes, sentinel);
            auto rgba_surf = HostSurface::from_contiguous(rgba_buf.data(), rgba_buf.size(), lay_rgba);
            const auto r1 = cdec.decode(jpeg, rgba_surf, opt_rgba);
            const auto opt_nv12 = DecodeOptions::gpu_max_throughput(PixelFormat::NV12);
            const auto lay_nv12 = compute_output_layout(info, opt_nv12);
            std::vector<uint8_t> nv12_buf(lay_nv12.total_bytes, sentinel);
            auto nv12_surf = HostSurface::from_contiguous(nv12_buf.data(), nv12_buf.size(), lay_nv12);
            const auto r2 = cdec.decode(jpeg, nv12_surf, opt_nv12);
            const auto opt_scale = DecodeOptions::gpu_max_throughput(PixelFormat::RGB24).with_scale(ScaleFactor::Scale1_2);
            const auto lay_scale = compute_output_layout(info, opt_scale);
            std::vector<uint8_t> scale_buf(lay_scale.total_bytes, sentinel);
            auto scale_surf = HostSurface::from_contiguous(scale_buf.data(), scale_buf.size(), lay_scale);
            const auto r3 = cdec.decode(jpeg, scale_surf, opt_scale);
            const auto opt_roi = DecodeOptions::gpu_max_throughput(PixelFormat::RGB24).with_region({8, 8, 96, 64});
            const auto lay_roi = compute_output_layout(info, opt_roi);
            std::vector<uint8_t> roi_buf(lay_roi.total_bytes, sentinel);
            auto roi_surf = HostSurface::from_contiguous(roi_buf.data(), roi_buf.size(), lay_roi);
            const auto r4 = cdec.decode(jpeg, roi_surf, opt_roi);
            if (!r1.ok() || !r2.ok() || !r3.ok() || !r4.ok()) return false;
            // Close CudaComputeBackend before Decoder::close(), then verify safe teardown & zero leaks.
            cc_chain.close();
            cdec.close();
            nv_chain.close();
            if (chain_alloc.live_count() != 0 || chain_alloc.live_bytes() != 0) return false;
        }
    }
    std::cout << (available ? "PASS (CUDA)\n" : "SKIP (no CUDA/nvJPEG runtime, CPU fallback passed)\n");
    return true;
}

bool test_c_gpu(const std::vector<uint8_t>& jpeg) {
    CountingGuardAllocator guard;
    lj_allocator_t alloc{sizeof(alloc), &guard,
        [](void* ctx, size_t n, size_t a) { return static_cast<CountingGuardAllocator*>(ctx)->allocate(n, a); },
        [](void* ctx, void* p, size_t n, size_t a) { static_cast<CountingGuardAllocator*>(ctx)->deallocate(p, n, a); }};
    lj_decoder_config_t cfg{};
    lj_decoder_config_init(&cfg);
    cfg.cpu_threads = 1;
    cfg.enable_cuda_compute = 1;
    std::unique_ptr<lj_decoder_t, decltype(&lj_decoder_destroy)> owner(lj_decoder_create_ex(&alloc, nullptr, &cfg),
                                                                      lj_decoder_destroy);
    auto* dec = owner.get();
    if (!dec) return false;
    if (!lj_has_gpu(dec)) return !lj_is_backend_available(LJ_BACKEND_CUDA_COMPUTE);
    if (lj_primary_gpu_id(dec) != LJ_BACKEND_CUDA_COMPUTE) return false;
    lj_decode_options_t opt{};
    lj_decode_options_init(&opt);
    opt.format = LJ_PIXEL_NV21;
    opt.force_backend = LJ_BACKEND_CUDA_COMPUTE;
    lj_image_info_t info{};
    info.struct_size = sizeof(info);
    if (lj_probe_header(dec, jpeg.data(), jpeg.size(), &opt, &info).error_code) return false;
    auto planar = opt;
    planar.format = LJ_PIXEL_PLANAR_YCBCR8;
    lj_output_layout_t layout{}, planes{};
    if (lj_compute_device_layout(&info, &opt, 0, &layout).error_code ||
        lj_compute_device_layout(&info, &planar, info.width + 5, &planes).error_code) return false;
    auto cpu = opt;
    cpu.force_backend = LJ_BACKEND_SCALAR;
    std::vector<uint8_t> expected(layout.total_bytes);
    if (lj_decode_host(dec, jpeg.data(), jpeg.size(), expected.data(), expected.size(), 0, &cpu, nullptr).error_code)
        return false;
    {
        struct Allocation {
            lj_decoder_t* decoder;
            uint64_t ptr;
            ~Allocation() { lj_gpu_free_device(decoder, ptr); }
        };
        Allocation compressed{dec, lj_gpu_alloc_device(dec, jpeg.size())};
        Allocation target{dec, lj_gpu_alloc_device(dec, layout.total_bytes)};
        Allocation yuv{dec, lj_gpu_alloc_device(dec, planes.total_bytes)};
        Allocation mirror{dec, lj_gpu_alloc_device(dec, layout.total_bytes)};
        auto release = [dec](uint8_t* p) { lj_gpu_free_pinned_host(dec, p); };
        std::unique_ptr<uint8_t, decltype(release)> host(
            static_cast<uint8_t*>(lj_gpu_alloc_pinned_host(dec, layout.total_bytes)), release);
        if (!compressed.ptr || !target.ptr || !yuv.ptr || !mirror.ptr || !host) return false;
        const lj_device_buffer_view_t src{LJ_HANDLE_CUDA_DEVICE_PTR, compressed.ptr, 0, jpeg.size()};
        lj_device_surface_t dst{LJ_HANDLE_CUDA_DEVICE_PTR, target.ptr, 0, info.width, info.height,
                                info.width, opt.format, nullptr};
        lj_device_surface_t raw{LJ_HANDLE_CUDA_DEVICE_PTR, yuv.ptr, 0, info.width, info.height,
                                info.width + 5, planar.format, nullptr};
        const auto n = expected.size();
        auto clear = [&] {
            std::memset(host.get(), 0xa5, n);
            return lj_gpu_copy_h2d(dec, target.ptr, n, host.get(), n, n, 1, nullptr);
        };
        auto exact = [&] {
            return lj_gpu_copy_d2d(dec, mirror.ptr, n, target.ptr, n, n, 1, nullptr) &&
                   lj_gpu_synchronize(dec) && lj_gpu_copy_d2h(dec, host.get(), n, mirror.ptr, n, n, 1) &&
                   std::memcmp(host.get(), expected.data(), n) == 0;
        };
        auto decoded = [](lj_decode_result_t r) { return !r.error_code && r.actual_backend == LJ_BACKEND_CUDA_COMPUTE; };
        lj_decode_options_t unnorm_opt{};
        lj_decode_options_init(&unnorm_opt); // Deliberately leaves format = RGB24 to verify normalization to dst.format!
        if (!lj_gpu_copy_h2d(dec, compressed.ptr, jpeg.size(), jpeg.data(), jpeg.size(), jpeg.size(), 1, nullptr) ||
            !clear() || !decoded(lj_decode_device(dec, jpeg.data(), jpeg.size(), &dst, &opt, &info)) || !exact() ||
            !clear() || !decoded(lj_decode_vram_to_vram(dec, &src, &dst, &opt, nullptr)) || !exact() ||
            !clear() || !decoded(lj_decode_vram_to_vram(dec, &src, &dst, &unnorm_opt, nullptr)) || !exact()) return false;
        lj_device_batch_item_t batch[]{{jpeg.data(), jpeg.size(), dst, &opt, nullptr, {}},
                                      {jpeg.data(), jpeg.size(), raw, &planar, &info, {}}};
        if (!clear() || lj_decode_batch_device(dec, batch, 2).error_code ||
            !decoded(batch[0].result) || !decoded(batch[1].result) || !exact() || !clear() ||
            !lj_convert_yuv_to_packed_device(dec, &raw, &info, &dst, opt.upsample, nullptr) || !exact()) return false;
    }
    owner.reset();
    if (!guard.total_allocs() || guard.live_count() || guard.live_bytes()) return false;

    // Validate LJ_HANDLE_D3D12_RESOURCE == 5 and lj_decode_batch_vram_to_vram guards without leaks
    {
        CountingGuardAllocator vguard;
        lj_allocator_t valloc{sizeof(valloc), &vguard,
            [](void* ctx, size_t n, size_t a) { return static_cast<CountingGuardAllocator*>(ctx)->allocate(n, a); },
            [](void* ctx, void* p, size_t n, size_t a) { static_cast<CountingGuardAllocator*>(ctx)->deallocate(p, n, a); }};
        lj_decoder_t* vdec = lj_decoder_create(&valloc, nullptr);
        if (!vdec) return false;
        const lj_device_buffer_view_t d3d_src{LJ_HANDLE_D3D12_RESOURCE, 0x1000ULL, 0u, jpeg.size()};
        lj_device_surface_t d3d_dst{LJ_HANDLE_D3D12_RESOURCE, 0x2000ULL, 0u, 31u, 33u, 31u * 3u, LJ_PIXEL_RGB24, nullptr};
        const auto r_d3d = lj_decode_vram_to_vram(vdec, &d3d_src, &d3d_dst, nullptr, nullptr);
        if (LJ_HANDLE_D3D12_RESOURCE != 5 || r_d3d.error_code != LJ_ERROR_BACKEND_UNAVAILABLE) {
            lj_decoder_destroy(vdec);
            return false;
        }
        lj_vram_batch_item_t vbatch[2]{
            {d3d_src, d3d_dst, nullptr, {}},
            {d3d_src, d3d_dst, nullptr, {}}
        };
        if (lj_decode_batch_vram_to_vram(nullptr, vbatch, 2u, nullptr).error_code != LJ_ERROR_INVALID_ARGUMENT ||
            lj_decode_batch_vram_to_vram(vdec, nullptr, 1u, nullptr).error_code != LJ_ERROR_INVALID_ARGUMENT ||
            lj_decode_batch_vram_to_vram(vdec, vbatch, 0u, nullptr).error_code != LJ_ERROR_OK ||
            lj_decode_batch_vram_to_vram(vdec, vbatch, 2u, nullptr).error_code != LJ_ERROR_BACKEND_UNAVAILABLE ||
            vbatch[0].result.error_code != LJ_ERROR_BACKEND_UNAVAILABLE ||
            vbatch[1].result.error_code != LJ_ERROR_BACKEND_UNAVAILABLE) {
            lj_decoder_destroy(vdec);
            return false;
        }
        lj_decoder_destroy(vdec);
        if (vguard.live_count() != 0 || vguard.live_bytes() != 0) return false;
    }

    std::cout << "[Durability] C GPU transfers, batch, VRAM (incl. batch_vram_to_vram & D3D12 handle guard) and NV21 conversion: PASS (0 LSB, 0 host leaks)\n";
    return true;
}

bool test_videotoolbox_durability(const std::vector<uint8_t>& edges512) {
    litejpeg::VideoToolboxBackend vt;
#if defined(__APPLE__) && defined(LITEJPEG_ENABLE_VIDEOTOOLBOX)
    if (!vt.is_available()) return false;
    litejpeg::Decoder dec;
    if (!dec.register_backend(&vt)) return false;
    litejpeg::ImageInfo info{};
    if (!dec.probe_header(edges512, info).ok()) return false;
    std::vector<uint8_t> small(16);
    auto small_surf = litejpeg::HostSurface::from_packed(small.data(), small.size(), info.width, info.height, info.width * 3u,
                                                         litejpeg::PixelFormat::RGB24);
    const auto too_small = dec.decode(edges512, small_surf,
                                      litejpeg::DecodeOptions{}.with_backend(litejpeg::BackendId::HwVideoToolbox));
    if (too_small.code != litejpeg::ErrorCode::OutputBufferTooSmall) return false;
    std::vector<uint8_t> garbage{0xff, 0xd8, 0xff, 0xc0, 0x00, 0x03};
    litejpeg::OutputSurface bad_out{};
    bad_out.kind = litejpeg::OutputKind::Host;
    bad_out.host = small_surf;
    const auto corrupt = vt.decode_surface(garbage, info, litejpeg::DecodeOptions{}, bad_out);
    if (corrupt.ok()) return false;
    vt.close();
    vt.close();
    if (vt.is_available() || vt.decode_surface(edges512, info, litejpeg::DecodeOptions{}, bad_out).code !=
        litejpeg::ErrorCode::BackendUnavailable) return false;
    std::cout << "[Durability] macOS VideoToolbox: PASS (0 leaks)\n";
#else
    (void)edges512;
    litejpeg::OutputSurface out{};
    if (vt.is_available() ||
        vt.decode_surface({}, litejpeg::ImageInfo{}, litejpeg::DecodeOptions{}, out).code !=
            litejpeg::ErrorCode::BackendUnavailable) return false;
    vt.close();
    vt.close();
#endif
    return true;
}

bool test_vulkan_compute_durability(const std::vector<uint8_t>& edges512, const std::vector<uint8_t>& tex1080rst) {
    using namespace litejpeg;
    CountingGuardAllocator alloc;
    VulkanComputeBackend backend;
    Decoder dec(&alloc);
    ImageInfo info{}, rst_info{};
    if (backend.id() != BackendId::VulkanCompute || backend.tier() != BackendTier::GpuCompute ||
        !dec.probe_header(edges512, info).ok() || !dec.probe_header(tex1080rst, rst_info).ok()) return false;

    const auto stride = [](const ImageInfo& image) { return static_cast<size_t>(image.width) * 3u + 7u; };
    auto surface = [&](const ImageInfo& image, uint8_t* ptr) {
        return HostSurface::from_packed(ptr, stride(image) * image.height, image.width, image.height,
                                        stride(image), PixelFormat::RGB24);
    };
    std::vector<uint8_t> ref(stride(info) * info.height, kEdgeSentinel);
    BatchItem probe{};
    probe.src = edges512;
    probe.dst = surface(info, ref.data());
    probe.opt.force_backend = BackendId::VulkanCompute;
    dec.decode_batch({&probe, 1});
    if (probe.result.code != ErrorCode::BackendUnavailable || !dec.register_backend(&backend)) return false;

    OutputSurface host{};
    host.host = probe.dst;
    const auto cpu = dec.decode_surface(edges512, host, DecodeOptions{});
    if (!cpu.ok() || cpu.actual_backend == BackendId::VulkanCompute) return false;
    if (backend.alloc_device(0) != 0 || backend.alloc_pinned_host(0) != nullptr) return false;
    backend.free_device(0);
    backend.free_device(0xDEADBEEFULL);
    backend.free_pinned_host(nullptr);
    uint8_t local = 0;
    backend.free_pinned_host(&local);

    if (backend.is_available()) {
        const auto handle = backend.alloc_device(ref.size());
        if (!handle) return false;
        backend.free_device(handle);

        std::vector<uint8_t> rst_ref(stride(rst_info) * rst_info.height, kEdgeSentinel);
        host.host = surface(rst_info, rst_ref.data());
        const auto cpu_rst = dec.decode_surface(tex1080rst, host, DecodeOptions{});
        if (!cpu_rst.ok() || cpu_rst.actual_backend == BackendId::VulkanCompute) return false;

        const size_t total = ref.size() * 4u + rst_ref.size();
        auto release = [&](uint8_t* ptr) { backend.free_pinned_host(ptr); };
        std::unique_ptr<uint8_t, decltype(release)> pool(static_cast<uint8_t*>(backend.alloc_pinned_host(total)), release);
        if (!pool) return false;
        std::memset(pool.get(), kEdgeSentinel, total);
        auto* next = pool.get();
        BatchItem items[5]{};
        for (size_t i = 0; i < 5; ++i) {
            items[i].src = i == 4 ? tex1080rst : edges512;
            items[i].dst = surface(i == 4 ? rst_info : info, next);
            items[i].opt.force_backend = BackendId::VulkanCompute;
            items[i].opt.error_policy = ErrorPolicy::Strict;
            next += items[i].dst.planes[0].size_bytes;
        }
        items[0].src = {};
        items[2].dst.planes[0].size_bytes = (info.height - 1u) * stride(info) + info.width * 3u - 1u;
        items[3].src = items[3].src.first(edges512.size() / 2u);
        dec.decode_batch(items);
        const auto trunc = items[3].result.code;
        if (items[0].result.code != ErrorCode::InvalidHeader ||
            items[2].result.code != ErrorCode::OutputBufferTooSmall ||
            (trunc != ErrorCode::TruncatedInput && trunc != ErrorCode::CorruptEntropy &&
             trunc != ErrorCode::InvalidHeader && trunc != ErrorCode::NeedMoreInput)) {
            std::cerr << "FAIL VulkanCompute rejected-item codes " << int(items[0].result.code) << ", "
                      << int(items[2].result.code) << ", " << int(items[3].result.code) << "\n";
            return false;
        }
        for (const auto i : {0u, 2u, 3u}) {
            const auto* ptr = items[i].dst.planes[0].data;
            if (!sentinel_intact({ptr, ref.size()})) return false;
        }
        for (const auto i : {1u, 4u}) {
            const auto& expected = i == 1 ? ref : rst_ref;
            const auto& plane = items[i].dst.planes[0];
            if (!items[i].result.ok() || items[i].result.actual_backend != BackendId::VulkanCompute ||
                !std::equal(expected.begin(), expected.end(), plane.data)) return false;
            for (uint32_t y = 0; y < plane.height; ++y) {
                const auto* row = plane.data + y * plane.stride_bytes;
                if (!sentinel_intact({row + plane.width * 3u, plane.stride_bytes - plane.width * 3u})) return false;
            }
        }

        // DeviceSurface negative validation + sentinel preservation
        const size_t full_bytes = size_t{info.width} * 3u * info.height;
        const uint64_t vk_bad = backend.alloc_device(full_bytes);
        const uint64_t vk_small = backend.alloc_device(4096u);
        if (!vk_bad || !vk_small) return false;
        std::vector<uint8_t> d_sentinel(full_bytes, kEdgeSentinel), d_read(full_bytes, 0u);
        if (!backend.copy_host_to_device(vk_bad, full_bytes, d_sentinel.data(), full_bytes, full_bytes, 1u)) return false;

        DecodeOptions dopt = DecodeOptions{}.with_backend(BackendId::VulkanCompute);
        const auto dlay = compute_device_layout(info, dopt);
        OutputSurface out_wrong_type = OutputSurface::from_device(
            {DeviceHandleType::CudaDevicePtr, vk_bad, 0u, info.width, info.height, dlay.planes[0].stride_bytes ? static_cast<uint32_t>(dlay.planes[0].stride_bytes) : 0u, PixelFormat::RGB24});
        OutputSurface out_bogus_handle = OutputSurface::from_device(
            DeviceSurface::from_vulkan_buffer(0xDEADBEEFULL, dlay));
        OutputSurface out_wrong_dev = OutputSurface::from_device(
            DeviceSurface::from_vulkan_buffer(vk_bad, dlay, 99u));
        OutputSurface out_short_pitch = OutputSurface::from_device(
            {DeviceHandleType::VulkanBuffer, vk_bad, 0u, info.width, info.height, 8u, PixelFormat::RGB24});
        OutputSurface out_small = OutputSurface::from_device(
            {DeviceHandleType::VulkanBuffer, vk_small, 0u, info.width, info.height, static_cast<uint32_t>(info.width * 3u), PixelFormat::RGB24});

        const bool neg_ok =
            backend.decode_surface(edges512, info, dopt, out_wrong_type).code == ErrorCode::InvalidArgument &&
            backend.decode_surface(edges512, info, dopt, out_bogus_handle).code == ErrorCode::InvalidArgument &&
            backend.decode_surface(edges512, info, dopt, out_wrong_dev).code == ErrorCode::InvalidArgument &&
            backend.decode_surface(edges512, info, dopt, out_short_pitch).code == ErrorCode::InvalidArgument &&
            backend.decode_surface(edges512, info, dopt, out_small).code == ErrorCode::OutputBufferTooSmall &&
            backend.copy_device_to_host(d_read.data(), full_bytes, vk_bad, full_bytes, full_bytes, 1u) &&
            d_read == d_sentinel;
        backend.free_device(vk_bad);
        backend.free_device(vk_small);
        if (!neg_ok) {
            std::cerr << "FAIL VulkanCompute negative DeviceSurface / sentinel checks\n";
            return false;
        }
    }

    const bool was_avail = backend.is_available();
    backend.close();
    backend.close();
    OutputSurface post_out = OutputSurface::from_host(probe.dst);
    if (backend.is_available() ||
        backend.decode_surface(edges512, info, DecodeOptions{}.with_backend(BackendId::VulkanCompute), post_out).code !=
            ErrorCode::BackendUnavailable) {
        std::cerr << "FAIL VulkanCompute post-close contract\n";
        return false;
    }
    dec.close();
    if (alloc.live_count() != 0 || alloc.live_bytes() != 0) {
        std::cerr << "FAIL VulkanCompute durability host leak\n";
        return false;
    }
    std::cout << "[Durability] VulkanCompute: " << (was_avail ? "PASS (0 leaks)" : "SKIP (runtime unavailable)") << "\n";
    return true;
}

} // namespace

bool run_gpu_durability_tests(const CorpusSamples& samples) {
    const auto& edges512 = samples.edges512;
    const auto& odd31 = samples.odd31;
    const auto& tex1080rst = samples.tex1080rst;
    if (!test_c_gpu(odd31) || !test_hw_probe_and_autorouter(edges512)) return false;
    if (!test_nvjpeg_batch(edges512) || !test_nvjpeg_modes(odd31)) {
        std::cerr << "FAIL nvJPEG durability checks\n";
        return false;
    }
    if (!test_cuda_compute_durability(edges512, tex1080rst)) {
        std::cerr << "FAIL CUDA-SM durability checks\n";
        return false;
    }
    if (!test_vulkan_compute_durability(edges512, tex1080rst)) {
        std::cerr << "FAIL VulkanCompute durability checks\n";
        return false;
    }
    if (!test_videotoolbox_durability(edges512)) {
        std::cerr << "FAIL VideoToolbox durability checks\n";
        return false;
    }
    return true;
}

} // namespace litejpeg::durability
