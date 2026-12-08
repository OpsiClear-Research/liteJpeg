#include "correctness.hpp"

#include "../support/alloc_guard.hpp"
#include "../support/io.hpp"
#include "../support/surface_helpers.hpp"
#include "../support/turbo_ref.hpp"
#include "litejpeg/c_api.h"
#include "litejpeg/cuda_compute_backend.hpp"
#include "litejpeg/nvjpeg_backend.hpp"
#include "litejpeg/session.hpp"
#include "litejpeg/videotoolbox_backend.hpp"
#include "litejpeg/vulkan_compute_backend.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <memory>
#include <span>
#include <utility>

#include "../support/turbojpeg_api.hpp"

namespace fs = std::filesystem;

namespace litejpeg::correctness {

namespace {

using namespace test_support;

bool test_gpu_interface(IGpuBackend* gpu, std::span<const uint8_t> jpeg, const ImageInfo& info,
                        const std::vector<uint8_t>& reference) {
    auto fail = [&](const char* step) {
        std::cerr << "FAIL IGpuBackend " << to_string(gpu->id()) << " " << step << '\n';
        return false;
    };
    const auto opt = DecodeOptions::gpu_max_throughput(PixelFormat::Gray8).with_backend(gpu->id());
    const auto layout = compute_device_layout(info, opt, info.width + 32u);
    const auto& plane = layout.planes[0];
    if (!gpu->supports(info, opt, OutputKind::Host) || !gpu->supports(info, opt, OutputKind::Device) ||
        layout.num_planes != 1) return fail("surface support");

    constexpr size_t count = 3;
    struct DeviceAllocations {
        IGpuBackend* gpu;
        uint64_t handles[count + 1]{};
        ~DeviceAllocations() {
            for (auto handle : handles)
                if (handle) gpu->free_device(handle);
        }
    } device{gpu};
    for (auto& handle : device.handles) {
        handle = gpu->alloc_device(layout.total_bytes);
        if (!handle) return fail("device allocation");
    }
    auto release_pinned = [gpu](uint8_t* ptr) { gpu->free_pinned_host(ptr); };
    const size_t pinned_bytes = count * layout.total_bytes;
    std::unique_ptr<uint8_t, decltype(release_pinned)> pinned(
        static_cast<uint8_t*>(gpu->alloc_pinned_host(pinned_bytes)), release_pinned);
    if (!pinned) return fail("pinned allocation");
    const auto mirror = device.handles[count];
    const size_t row = plane.width;
    const size_t pitch = plane.stride_bytes;
    const size_t height = plane.height;

    // Check the pitched transfer independently before using the same allocation for device copies.
    std::memset(pinned.get(), kEdgeSentinel, pinned_bytes);
    std::copy(reference.begin(), reference.end(), pinned.get());
    if (!gpu->copy_host_to_device(mirror, pitch, pinned.get(), row, row, height))
        return fail("host-to-device transfer");
    auto readback = HostSurface::from_packed(pinned.get(), layout.total_bytes, info.width, info.height,
                                             pitch, opt.format);
    std::memset(pinned.get(), kEdgeSentinel, layout.total_bytes);
    if (!gpu->copy_device_to_host(pinned.get(), pitch, mirror, pitch, row, height) ||
        !matches_tight_reference(readback, reference)) return fail("upload readback");

    std::array<std::span<const uint8_t>, count> srcs;
    srcs.fill(jpeg);
    std::array<DeviceSurface, count> dsts{};
    std::array<DecodeResult, count> results{};
    for (size_t i = 0; i < count; ++i) {
        dsts[i] = gpu->id() == BackendId::VulkanCompute
                  ? DeviceSurface::from_vulkan_buffer(device.handles[i], layout)
                  : DeviceSurface::from_cuda(device.handles[i], layout);
    }
    if (!gpu->decode_batch_device(srcs, dsts, opt, results) || !gpu->synchronize())
        return fail("device batch decode");
    for (size_t i = 0; i < count; ++i) {
        std::memset(pinned.get(), kEdgeSentinel, layout.total_bytes);
        if (!results[i].ok() || results[i].actual_backend != gpu->id() ||
            !gpu->copy_host_to_device(mirror, pitch, pinned.get(), pitch, row, height) ||
            !gpu->copy_device_to_device(mirror, pitch, dsts[i].handle, pitch, row, height) ||
            !gpu->synchronize() ||
            !gpu->copy_device_to_host(pinned.get(), pitch, mirror, pitch, row, height) ||
            !matches_tight_reference(readback, reference)) return fail("device batch pixels or transfer");
    }

    ThreadPoolExecutor pool(4);
    std::array<BatchItem, count> items{};
    std::memset(pinned.get(), kEdgeSentinel, pinned_bytes);
    for (size_t i = 0; i < count; ++i) {
        auto* frame = pinned.get() + i * layout.total_bytes;
        items[i] = {jpeg, HostSurface::from_packed(frame, layout.total_bytes, info.width, info.height, pitch, opt.format),
                    opt, {}, DecodeResult{.code = ErrorCode::Cancelled}};
    }
    const bool submitted = gpu->submit_batch_host_async(items, &pool);
    const bool waited = submitted && gpu->wait_batch_host_async();
    const bool synced = gpu->synchronize();
    if (!waited || !synced) return fail("asynchronous host batch");
    for (const auto& item : items) {
        if (!item.result.ok() || item.result.actual_backend != gpu->id() ||
            !matches_tight_reference(item.dst, reference)) return fail("host batch pixels");
    }
    return true;
}

bool test_gpu_polymorphism(const fs::path& corpus_dir, const std::string& filter) {
    const bool all = filter.empty() || filter == "gpu";
    const bool test_nv = all || filter == "nvjpeg";
    const bool test_cuda = all || filter == "cuda" || filter == "cuda_compute";
    const bool test_vk = all || filter == "vulkan" || filter == "vulkan_compute";
    if (!test_nv && !test_cuda && !test_vk) return true;
    CountingGuardAllocator alloc;
    Session session(SessionConfig{.cpu_threads = 4, .enable_nvjpeg = test_nv, .enable_cuda_compute = test_cuda,
                                  .allocator = &alloc, .enable_vulkan_compute = test_vk});
    struct Backend { bool selected; BackendId id; IGpuBackend* gpu; };
    const Backend backends[]{{test_nv, BackendId::HwNvJpeg, session.nvjpeg()},
                             {test_cuda, BackendId::CudaCompute, session.cuda_compute()},
                             {test_vk, BackendId::VulkanCompute, session.vulkan_compute()}};
    if (!session.primary_gpu()) {
        for (const auto& backend : backends) {
            if (backend.selected)
                std::cout << "[Test] IGpuBackend " << to_string(backend.id) << ": SKIP (runtime unavailable)\n";
        }
        return true;
    }
    // A constant grayscale fixture gives both hardware and compute backends an exact IDCT oracle.
    const auto jpeg = load_corpus_file(corpus_dir, "flat_gray_256.jpg");
    auto& decoder = session.decoder();
    const auto opt = DecodeOptions{}.with_format(PixelFormat::Gray8).with_backend(BackendId::Scalar);
    ImageInfo info{};
    if (!decoder.probe_header(jpeg, info).ok() || info.color_space != ColorSpace::Grayscale) {
        std::cerr << "FAIL probing IGpuBackend grayscale fixture\n";
        return false;
    }
    const auto layout = compute_output_layout(info, opt);
    std::vector<uint8_t> reference(layout.total_bytes);
    auto surface = HostSurface::from_contiguous(reference.data(), reference.size(), layout);
    const auto scalar = decoder.decode(jpeg, surface, opt);
    if (!scalar.ok() || scalar.actual_backend != BackendId::Scalar) return false;

    for (const auto& backend : backends) {
        if (!backend.selected) continue;
        if (!backend.gpu) {
            std::cout << "[Test] IGpuBackend " << to_string(backend.id) << ": SKIP (runtime unavailable)\n";
            continue;
        }
        for (bool crop : {false, true}) {
            auto unsupported = opt.with_backend(backend.id).with_strict_bit_exact(false);
            if (crop) unsupported.region = {1, 2, 7, 5};
            else unsupported.idct = IdctMode::IFast;
            OutputSurface dst{};
            dst.host = surface;
            if (crop) {
                if (!backend.gpu->supports(info, unsupported, OutputKind::Host) ||
                    !backend.gpu->supports(info, unsupported, OutputKind::Device)) {
                    std::cerr << "FAIL " << to_string(backend.id) << " should support DecodeRegion\n";
                    return false;
                }
                std::vector<uint8_t> roi_ref(static_cast<size_t>(unsupported.region.width) * unsupported.region.height);
                std::vector<uint8_t> roi_out(roi_ref.size(), kEdgeSentinel);
                auto roi_surf_ref = HostSurface::from_packed(roi_ref.data(), roi_ref.size(),
                                                             unsupported.region.width, unsupported.region.height,
                                                             unsupported.region.width, opt.format);
                OutputSurface roi_dst{};
                roi_dst.host = HostSurface::from_packed(roi_out.data(), roi_out.size(),
                                                        unsupported.region.width, unsupported.region.height,
                                                        unsupported.region.width, opt.format);
                if (!decoder.decode(jpeg, roi_surf_ref, unsupported.with_backend(BackendId::Scalar)).ok() ||
                    !decoder.decode_surface(jpeg, roi_dst, unsupported).ok() || roi_out != roi_ref) {
                    std::cerr << "FAIL " << to_string(backend.id) << " DecodeRegion polymorphism check\n";
                    return false;
                }
                continue;
            }
            if (backend.gpu->supports(info, unsupported, OutputKind::Host) ||
                backend.gpu->supports(info, unsupported, OutputKind::Device) ||
                decoder.decode_surface(jpeg, dst, unsupported).code != ErrorCode::UnsupportedFeature) return false;
            const auto routed = decoder.decode_surface(jpeg, dst, unsupported.with_backend(BackendId::Auto));
            if (!routed.ok() || routed.actual_backend == backend.id ||
                (!crop && (routed.actual_backend == BackendId::HwNvJpeg ||
                           routed.actual_backend == BackendId::CudaCompute ||
                           routed.actual_backend == BackendId::VulkanCompute))) return false;
        }
        if (backend.id == BackendId::HwNvJpeg || backend.id == BackendId::VulkanCompute) {
            DeviceSurface dst{};
            if (backend.gpu->decode_vram_to_vram({}, dst).code != ErrorCode::UnsupportedFeature) return false;
        }
        if (backend.gpu->id() != backend.id || !test_gpu_interface(backend.gpu, jpeg, info, reference)) return false;
    }
    session.close();
    if (alloc.total_allocs() == 0 || alloc.live_count() != 0 || alloc.live_bytes() != 0) {
        std::cerr << "FAIL IGpuBackend host allocator accounting\n";
        return false;
    }
    std::cout << "[Test] IGpuBackend device and asynchronous host batches: PASS (0 LSB, 0 host leaks)\n";
    return true;
}

bool test_pinned_readback(litejpeg::NvJpegBackend& nv, litejpeg::Decoder& dec,
                          const std::vector<litejpeg::BatchItem>& pageable,
                          const std::vector<const std::vector<uint8_t>*>& refs, size_t extra_stride) {
    using namespace litejpeg;
    auto items = pageable;
    size_t bytes = 0;
    for (auto& item : items) {
        auto& host = item.dst;
        for (size_t c = 0; c < host.num_planes; ++c) {
            auto& p = host.planes[c];
            p.stride_bytes += extra_stride;
            p.size_bytes = p.stride_bytes * p.height;
            bytes += p.size_bytes;
        }
    }
    auto* pool = static_cast<uint8_t*>(nv.alloc_pinned_host(bytes));
    if (!pool) return false;
    auto* next = pool;
    for (auto& item : items) {
        for (size_t c = 0; c < item.dst.num_planes; ++c) {
            auto& p = item.dst.planes[c];
            p.data = next;
            next += p.size_bytes;
        }
    }
    std::memset(pool, kEdgeSentinel, bytes);
    auto exact = [&](size_t i, DecodeResult r) {
        return r.ok() && r.actual_backend == BackendId::HwNvJpeg && matches_tight_reference(items[i].dst, *refs[i]);
    };
    OutputSurface dst{};
    dst.host = items.front().dst;
    bool ok = exact(0, dec.decode_surface(items.front().src, dst, items.front().opt));
    std::vector<std::span<const uint8_t>> sources;
    std::vector<DeviceSurface> devices;
    std::vector<DecodeResult> results(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& host = pageable[i].dst;
        const auto& p = host.planes[0];
        const uint32_t pitch = host.num_planes == 1 ? static_cast<uint32_t>(p.stride_bytes) : 0u;
        const auto handle = nv.alloc_device(refs[i]->size());
        if (!handle) break;
        devices.push_back({DeviceHandleType::CudaDevicePtr, handle, 0, p.width, p.height, pitch, host.format});
        sources.push_back(items[i].src);
    }
    std::memset(pool, kEdgeSentinel, bytes);
    dec.decode_batch(items);
    // Issue the device batch before freeing pinned memory or performing any other CUDA operation.
    bool device_ok = devices.size() == items.size() && nv.decode_batch_device(sources, devices, items[0].opt, results);
    for (size_t i = 0; i < items.size(); ++i) ok = ok && exact(i, items[i].result);
    if (!ok) std::cerr << "FAIL pinned single/batch output, format=" << int(items[0].opt.format) << "\n";
    for (size_t i = 0; device_ok && i < devices.size(); ++i) {
        std::vector<uint8_t> output(refs[i]->size(), kEdgeSentinel);
        device_ok = results[i].ok() && results[i].actual_backend == BackendId::HwNvJpeg &&
             nv.copy_device_to_host(output.data(), output.size(), devices[i].handle, output.size(), output.size(), 1) &&
             output == *refs[i];
    }
    for (const auto& device : devices) nv.free_device(device.handle);
    if (items[0].opt.format == PixelFormat::RGB24 && extra_stride == 0) {
        std::memset(pool, kEdgeSentinel, bytes);
        for (auto& item : items) item.result = {};
        const std::span<BatchItem> batch(items);
        const size_t half = (batch.size() - 1) / 2;
        const bool submitted = nv.submit_batch_host_async(batch.first(half)) &&
            nv.submit_batch_host_async(batch.subspan(half, batch.size() - half - 1)) &&
            nv.submit_batch_host_async(batch.last(1));
        // A successful third submit has already completed the oldest batch.
        if (submitted) {
            for (size_t i = 0; i < half; ++i) ok = exact(i, items[i].result) && ok;
        }
        const bool first_wait = nv.wait_batch_host_async();
        const bool second_wait = nv.wait_batch_host_async();
        ok = submitted && first_wait && second_wait && ok;
        for (size_t i = 0; i < items.size(); ++i) ok = exact(i, items[i].result) && ok;
        if (!ok) std::cerr << "FAIL nvJPEG async pinned RGB batch\n";
    }
    nv.free_pinned_host(pool);
    if (!device_ok) std::cerr << "FAIL post-host VRAM batch, format=" << int(items[0].opt.format) << "\n";
    return ok && device_ok;
}

bool test_videotoolbox(const fs::path& corpus_dir, const std::string& backend_filter) {
    if (!backend_filter.empty() && backend_filter != "gpu" && backend_filter != "videotoolbox") return true;
#if defined(__APPLE__) && defined(LITEJPEG_ENABLE_VIDEOTOOLBOX)
    CountingGuardAllocator alloc;
    SessionConfig vt_cfg{};
    vt_cfg.cpu_threads = 4;
    vt_cfg.allocator = &alloc;
    vt_cfg.enable_videotoolbox = true;
    Session sess(vt_cfg);
    auto* vt = sess.videotoolbox();
    auto& dec = sess.decoder();
    if (!probe_device_capabilities().has_videotoolbox_runtime || !vt || !vt->is_available() ||
        vt->id() != BackendId::HwVideoToolbox || vt->tier() != BackendTier::HwFixedFunction ||
        !is_backend_available_on_host(BackendId::HwVideoToolbox)) {
        std::cerr << "FAIL macOS VideoToolbox backend unavailable\n";
        return false;
    }
    const bool apple_silicon = vt->runtime_info().apple_silicon;
    auto calc_mae = [](std::span<const uint8_t> a, std::span<const uint8_t> b) -> double {
        uint64_t sum = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            sum += static_cast<uint64_t>(a[i] > b[i] ? a[i] - b[i] : b[i] - a[i]);
        }
        return a.empty() ? 0.0 : static_cast<double>(sum) / static_cast<double>(a.size());
    };
    struct VtFixture {
        const char* name;
        bool check_box;
        int max_lsb;
        double max_mae;
    };
    // 4:2:0 hardware chroma siting/filtering differs slightly from software bilinear upsampling
    // on synthetic 2px red/cyan bars; validate <=4 LSB on 4:4:4/Gray, smooth 4:2:0 parity,
    // and bounded MAE + exact forced/auto equivalence across all 4:2:0 fixtures.
    for (const VtFixture fx : {VtFixture{"checker_256_444.jpg", false, 4, 0.0},
                               VtFixture{"flat_gray_256.jpg", false, 4, 0.0},
                               VtFixture{"gradient_512_420.jpg", true, 8, 1.5},
                               VtFixture{"edges_512_420.jpg", true, -1, 6.0}}) {
        const auto fixture = load_corpus_file(corpus_dir, fx.name);
        ImageInfo info{};
        if (!dec.probe_header(fixture, info).ok()) return false;
        for (PixelFormat fmt : {PixelFormat::RGB24, PixelFormat::BGR24, PixelFormat::RGBA32,
                                PixelFormat::BGRA32, PixelFormat::Gray8}) {
            const auto lay = compute_output_layout(info, DecodeOptions{}.with_format(fmt));
            std::vector<uint8_t> ref_fancy(lay.total_bytes, 0), ref_box, out(lay.total_bytes, kEdgeSentinel),
                aout(lay.total_bytes, kEdgeSentinel);
            auto rfsurf = HostSurface::from_contiguous(ref_fancy.data(), ref_fancy.size(), lay);
            auto osurf = HostSurface::from_contiguous(out.data(), out.size(), lay);
            auto asurf = HostSurface::from_contiguous(aout.data(), aout.size(), lay);
            if (!dec.decode(fixture, rfsurf,
                            DecodeOptions{}.with_format(fmt).with_upsample(UpsampleMode::Fancy).with_backend(BackendId::Scalar)).ok()) {
                return false;
            }
            if (fx.check_box) {
                ref_box.assign(lay.total_bytes, 0);
                auto rbsurf = HostSurface::from_contiguous(ref_box.data(), ref_box.size(), lay);
                if (!dec.decode(fixture, rbsurf,
                                DecodeOptions{}.with_format(fmt).with_upsample(UpsampleMode::Box).with_backend(BackendId::Scalar)).ok()) {
                    return false;
                }
            }
            const auto forced = dec.decode(fixture, osurf, DecodeOptions{}.with_format(fmt).with_backend(BackendId::HwVideoToolbox));
            const auto routed = dec.decode(
                fixture, asurf, DecodeOptions{}.with_format(fmt).with_backend(BackendId::Auto).with_strict_bit_exact(false));
            const int df = measure_pixel_diff(out, ref_fancy).max_lsb;
            int db = df;
            double min_mae = calc_mae(out, ref_fancy);
            bool tol_ok = (out == aout);
            if (fx.check_box) {
                db = measure_pixel_diff(out, ref_box).max_lsb;
                min_mae = std::min(min_mae, calc_mae(out, ref_box));
                const int min_max = std::min(df, db);
                tol_ok = tol_ok && (fx.max_lsb < 0 || min_max <= fx.max_lsb) && min_mae <= fx.max_mae;
            } else {
                const int adf = measure_pixel_diff(aout, ref_fancy).max_lsb;
                tol_ok = tol_ok && df <= fx.max_lsb && adf <= fx.max_lsb;
            }
            if (!forced.ok() || forced.actual_backend != BackendId::HwVideoToolbox ||
                !routed.ok() || routed.actual_backend != BackendId::HwVideoToolbox || !tol_ok) {
                std::cerr << "FAIL VideoToolbox decode fixture=" << fx.name << " fmt=" << int(fmt)
                          << " fcode=" << int(forced.code) << " rcode=" << int(routed.code)
                          << " rbe=" << int(routed.actual_backend) << " df=" << df << " db=" << db
                          << " min_mae=" << min_mae << " same=" << (out == aout) << "\n";
                return false;
            }
            if (fmt == PixelFormat::RGBA32 || fmt == PixelFormat::BGRA32) {
                for (size_t i = 3; i < out.size(); i += 4) {
                    if (out[i] != 255u || aout[i] != 255u) {
                        std::cerr << "FAIL VideoToolbox alpha byte != 255\n";
                        return false;
                    }
                }
            }
        }
    }
    const auto checker = load_corpus_file(corpus_dir, "checker_256_444.jpg");
    ImageInfo cinfo{};
    if (!dec.probe_header(checker, cinfo).ok()) return false;
    const auto blay = compute_output_layout(cinfo, DecodeOptions{}.with_format(PixelFormat::RGBA32));
    std::array<std::vector<uint8_t>, 3> refs, outs;
    std::array<BatchItem, 3> items{};
    for (size_t i = 0; i < 3; ++i) {
        outs[i].assign(blay.total_bytes, kEdgeSentinel);
        refs[i].assign(blay.total_bytes, 0);
        auto rsurf = HostSurface::from_contiguous(refs[i].data(), refs[i].size(), blay);
        if (!dec.decode(checker, rsurf, DecodeOptions{}.with_format(PixelFormat::RGBA32).with_backend(BackendId::Scalar)).ok())
            return false;
        items[i].src = checker;
        items[i].dst = HostSurface::from_contiguous(outs[i].data(), outs[i].size(), blay);
        items[i].opt = DecodeOptions{}.with_format(PixelFormat::RGBA32).with_backend(BackendId::HwVideoToolbox);
    }
    dec.decode_batch(items);
    for (size_t i = 0; i < 3; ++i) {
        if (!items[i].result.ok() || items[i].result.actual_backend != BackendId::HwVideoToolbox ||
            measure_pixel_diff(outs[i], refs[i]).max_lsb > 4) {
            std::cerr << "FAIL VideoToolbox batch item " << i << "\n";
            return false;
        }
    }
    sess.close();
    if (alloc.live_count() != 0 || alloc.live_bytes() != 0) {
        std::cerr << "FAIL VideoToolbox host allocator leak\n";
        return false;
    }
    std::cout << "[Test] macOS VideoToolbox Hardware Backend: PASS ("
              << (apple_silicon ? "AppleSilicon" : "x86_64") << ", 0 leaks)\n";
#else
    (void)corpus_dir;
    VideoToolboxBackend vt;
    if (vt.is_available() || vt.id() != BackendId::HwVideoToolbox ||
        vt.tier() != BackendTier::HwFixedFunction || is_backend_available_on_host(BackendId::HwVideoToolbox)) {
        std::cerr << "FAIL disabled/non-Apple VideoToolbox stub should report unavailable\n";
        return false;
    }
    OutputSurface out{};
    if (vt.decode_surface({}, ImageInfo{}, DecodeOptions{}, out).code != ErrorCode::BackendUnavailable) {
        std::cerr << "FAIL disabled/non-Apple VideoToolbox stub should return BackendUnavailable\n";
        return false;
    }
    std::cout << "[Test] macOS VideoToolbox Hardware Backend: SKIP (disabled or non-Apple platform)\n";
#endif
    return true;
}

bool verify_vk_host_exact_and_sentinels(const HostSurface& got, const HostSurface& ref,
                                        uint32_t row_bytes_p0, uint32_t max_tol) {
    if (got.num_planes != ref.num_planes || got.format != ref.format) return false;
    for (uint8_t c = 0; c < got.num_planes; ++c) {
        const auto& gp = got.planes[c];
        const auto& rp = ref.planes[c];
        const size_t row_bytes = (c == 0) ? size_t{row_bytes_p0} : size_t{gp.width};
        if (gp.width != rp.width || gp.height != rp.height) return false;
        for (uint32_t y = 0; y < gp.height; ++y) {
            const uint8_t* g_row = gp.data + size_t{y} * gp.stride_bytes;
            const uint8_t* r_row = rp.data + size_t{y} * rp.stride_bytes;
            for (size_t x = 0; x < row_bytes; ++x) {
                const int diff = std::abs(int{g_row[x]} - int{r_row[x]});
                if (static_cast<uint32_t>(diff) > max_tol) {
                    std::cerr << "  mismatch c=" << int(c) << " y=" << y << " byte=" << x
                              << " got=" << int(g_row[x]) << " ref=" << int(r_row[x]) << "\n";
                    return false;
                }
            }
            if (!sentinel_intact({g_row + row_bytes, gp.stride_bytes - row_bytes})) {
                std::cerr << "  sentinel clobbered c=" << int(c) << " y=" << y << "\n";
                return false;
            }
        }
    }
    return true;
}

bool test_vulkan_compute_correctness(const fs::path& corpus_dir) {
    VulkanComputeBackend probe;
    if (!probe.is_available()) {
        std::cout << "[Test] VulkanCompute Differential: SKIP (runtime unavailable)\n";
        return true;
    }
    const auto rt = probe.runtime_info();
    probe.close();

    CountingGuardAllocator alloc;
    Session session(SessionConfig{.cpu_threads = 4, .allocator = &alloc, .enable_vulkan_compute = true});
    auto& dec = session.decoder();
    auto* vk = session.vulkan_compute();
    if (!vk || !vk->is_available()) {
        std::cerr << "FAIL Session VulkanCompute unavailable\n";
        return false;
    }

    const char* fixtures[] = {
        "edges_512_420.jpg", "odd_31x33_420.jpg", "odd_127x95_422.jpg",
        "texture_1080p_q85_444.jpg", "texture_512_q85_440.jpg",
        "flat_gray_256.jpg", "rgb_app14_256.jpg", "wave_b/420.jpg", "multiscan_256_420.jpg"
    };
    constexpr PixelFormat formats[] = {
        PixelFormat::RGB24, PixelFormat::BGR24, PixelFormat::RGBA32, PixelFormat::BGRA32,
        PixelFormat::Gray8, PixelFormat::PlanarYCbCr8, PixelFormat::NV12, PixelFormat::NV21
    };

    size_t cases_checked = 0;
    for (const char* name : fixtures) {
        if (!fs::exists(corpus_dir / name)) continue;
        const auto jpg = load_corpus_file(corpus_dir, name);
        ImageInfo info{};
        if (!dec.probe_header(jpg, info).ok()) {
            std::cerr << "FAIL VulkanCompute probe " << name << "\n";
            return false;
        }

        for (const PixelFormat fmt : formats) {
            if (fmt == PixelFormat::PlanarYCbCr8 && info.color_space != ColorSpace::YCbCr) continue;
            if (layout_detail::semi_planar(fmt) && info.color_space == ColorSpace::Rgb) continue;

            for (const ScaleFactor scale : {ScaleFactor::Scale1_1, ScaleFactor::Scale1_2}) {
                const auto upsample_list = (info.num_components == 3 && info.color_space == ColorSpace::YCbCr &&
                                            fmt != PixelFormat::PlanarYCbCr8 && !layout_detail::semi_planar(fmt))
                                           ? std::initializer_list<UpsampleMode>{UpsampleMode::Fancy, UpsampleMode::Box}
                                           : std::initializer_list<UpsampleMode>{UpsampleMode::Fancy};
                for (const UpsampleMode up : upsample_list) {
                    const uint32_t sden = static_cast<uint32_t>(scale);
                    const uint32_t sw = static_cast<uint32_t>(layout_detail::ceil_div(info.width, sden));
                    const uint32_t sh = static_cast<uint32_t>(layout_detail::ceil_div(info.height, sden));

                    DecodeRegion regions[2]{};
                    uint32_t reg_count = 1u;
                    if (sw >= 24u && sh >= 24u) {
                        const bool semi_or_planar = (fmt == PixelFormat::PlanarYCbCr8 || layout_detail::semi_planar(fmt));
                        const uint32_t rx = semi_or_planar ? 4u : 3u;
                        const uint32_t ry = semi_or_planar ? 4u : 5u;
                        const uint32_t rw = (std::min)(13u, sw - rx);
                        const uint32_t rh = (std::min)(11u, sh - ry);
                        if (rw > 0u && rh > 0u) {
                            regions[1] = DecodeRegion{rx, ry, rw, rh};
                            reg_count = 2u;
                        }
                    }

                    for (uint32_t ri = 0u; ri < reg_count; ++ri) {
                        DecodeOptions base_opt = DecodeOptions{}.with_format(fmt).with_scale(scale).with_upsample(up);
                        base_opt.region = regions[ri];
                        if (!vk->supports(info, base_opt, OutputKind::Host)) continue;

                        const auto ref_layout = compute_output_layout(info, base_opt, 1u);
                        const auto pad_layout = compute_output_layout(info, base_opt, 17u);
                        if (!ref_layout.num_planes || !pad_layout.num_planes) continue;

                        std::vector<uint8_t> ref_buf(ref_layout.total_bytes, 0u);
                        auto ref_surf = HostSurface::from_contiguous(ref_buf.data(), ref_buf.size(), ref_layout);
                        for (uint8_t p = 0u; p < ref_surf.num_planes; ++p) {
                            ref_surf.planes[p].stride_bytes = ref_layout.planes[p].width *
                                (p == 0u ? pixel_format_sample_bytes(fmt) : 1u);
                        }
                        if (!dec.decode(jpg, ref_surf, base_opt.with_backend(BackendId::Scalar)).ok()) {
                            std::cerr << "FAIL Scalar oracle for " << name << " fmt=" << int(fmt) << "\n";
                            return false;
                        }

                        // 1. Host padded output (0 LSB + sentinels)
                        std::vector<uint8_t> host_buf(pad_layout.total_bytes + 64u, kEdgeSentinel);
                        HostSurface host_surf = HostSurface::from_contiguous(host_buf.data(), pad_layout.total_bytes, pad_layout);
                        for (uint8_t p = 0u; p < host_surf.num_planes; ++p) {
                            host_surf.planes[p].stride_bytes = pad_layout.planes[p].stride_bytes + 7u;
                            host_surf.planes[p].size_bytes = host_surf.planes[p].stride_bytes * host_surf.planes[p].height;
                        }
                        size_t needed_host = 0u;
                        for (uint8_t p = 0u; p < host_surf.num_planes; ++p) needed_host += host_surf.planes[p].size_bytes;
                        host_buf.assign(needed_host, kEdgeSentinel);
                        size_t hoff = 0u;
                        for (uint8_t p = 0u; p < host_surf.num_planes; ++p) {
                            host_surf.planes[p].data = host_buf.data() + hoff;
                            hoff += host_surf.planes[p].size_bytes;
                        }

                        const auto dr_h = dec.decode(jpg, host_surf, base_opt.with_backend(BackendId::VulkanCompute));
                        const uint32_t row_bytes0 = ref_layout.planes[0].width * pixel_format_sample_bytes(fmt);
                        if (!dr_h.ok() || dr_h.actual_backend != BackendId::VulkanCompute ||
                            !verify_vk_host_exact_and_sentinels(host_surf, ref_surf, row_bytes0, 0u)) {
                            std::cerr << "FAIL VulkanCompute host 0-LSB on " << name << " fmt=" << int(fmt)
                                      << " scale=" << int(scale) << " up=" << int(up)
                                      << " roi=" << ri << " code=" << int(dr_h.code) << "\n";
                            return false;
                        }
                        ++cases_checked;

                        // 2. Device VulkanBuffer padded output + readback (0 LSB + sentinels)
                        if (scale == ScaleFactor::Scale1_2 && fmt == PixelFormat::PlanarYCbCr8 &&
                            (info.components[1].h_samp != info.max_h_samp || info.components[1].v_samp != info.max_v_samp)) {
                            continue;
                        }
                        const uint32_t dev_pitch = row_bytes0 + 13u;
                        const auto dev_layout = compute_device_layout(info, base_opt, dev_pitch);
                        if (!dev_layout.num_planes || !vk->supports(info, base_opt, OutputKind::Device)) continue;

                        const uint64_t vk_buf = vk->alloc_device(dev_layout.total_bytes);
                        if (!vk_buf) return false;
                        std::vector<uint8_t> init_dev(dev_layout.total_bytes, kEdgeSentinel);
                        if (!vk->copy_host_to_device(vk_buf, dev_layout.total_bytes, init_dev.data(),
                                                     dev_layout.total_bytes, dev_layout.total_bytes, 1u)) {
                            vk->free_device(vk_buf);
                            return false;
                        }

                        OutputSurface dev_out = OutputSurface::from_device(
                            DeviceSurface::from_vulkan_buffer(vk_buf, dev_layout, static_cast<uint64_t>(rt.device_id)));
                        const auto dr_d = dec.decode_surface(jpg, dev_out, base_opt.with_backend(BackendId::VulkanCompute));
                        std::vector<uint8_t> rb_buf(dev_layout.total_bytes, kEdgeSentinel);
                        const bool copied = dr_d.ok() && vk->copy_device_to_host(
                            rb_buf.data(), dev_layout.total_bytes, vk_buf, dev_layout.total_bytes, dev_layout.total_bytes, 1u);
                        vk->free_device(vk_buf);

                        HostSurface rb_surf = HostSurface::from_contiguous(rb_buf.data(), rb_buf.size(), dev_layout);
                        if (!dr_d.ok() || dr_d.actual_backend != BackendId::VulkanCompute || !copied ||
                            !verify_vk_host_exact_and_sentinels(rb_surf, ref_surf, row_bytes0, 0u)) {
                            std::cerr << "FAIL VulkanCompute device 0-LSB on " << name << " fmt=" << int(fmt)
                                      << " scale=" << int(scale) << " up=" << int(up)
                                      << " roi=" << ri << " code=" << int(dr_d.code) << "\n";
                            return false;
                        }
                        ++cases_checked;
                    }
                }
            }
        }
    }

    // 3. Double-buffered async host & device batches
    {
        const auto edges = load_corpus_file(corpus_dir, "edges_512_420.jpg");
        const auto prog = load_corpus_file(corpus_dir, "wave_b/420.jpg");
        ImageInfo einfo{}, pinfo{};
        if (!dec.probe_header(edges, einfo).ok() || !dec.probe_header(prog, pinfo).ok()) return false;

        const auto hopt = DecodeOptions{}.with_format(PixelFormat::RGBA32).with_backend(BackendId::VulkanCompute);
        const auto dopt = DecodeOptions{}.with_format(PixelFormat::BGR24).with_backend(BackendId::VulkanCompute);
        const auto elay = compute_output_layout(einfo, hopt);
        const auto play = compute_output_layout(pinfo, hopt);
        const auto edlay = compute_device_layout(einfo, dopt, einfo.width * 3u + 5u);
        const auto pdlay = compute_device_layout(pinfo, dopt, pinfo.width * 3u + 5u);

        std::vector<uint8_t> href0(elay.total_bytes), href1(play.total_bytes);
        std::vector<uint8_t> dref0(edlay.total_bytes), dref1(pdlay.total_bytes);
        auto hsref0 = HostSurface::from_contiguous(href0.data(), href0.size(), elay);
        auto hsref1 = HostSurface::from_contiguous(href1.data(), href1.size(), play);
        const auto drlay0 = compute_output_layout(einfo, dopt);
        const auto drlay1 = compute_output_layout(pinfo, dopt);
        std::vector<uint8_t> dsref0(drlay0.total_bytes), dsref1(drlay1.total_bytes);
        auto hsdref0 = HostSurface::from_contiguous(dsref0.data(), dsref0.size(), drlay0);
        auto hsdref1 = HostSurface::from_contiguous(dsref1.data(), dsref1.size(), drlay1);
        if (!dec.decode(edges, hsref0, hopt.with_backend(BackendId::Scalar)).ok() ||
            !dec.decode(prog, hsref1, hopt.with_backend(BackendId::Scalar)).ok() ||
            !dec.decode(edges, hsdref0, dopt.with_backend(BackendId::Scalar)).ok() ||
            !dec.decode(prog, hsdref1, dopt.with_backend(BackendId::Scalar)).ok()) return false;

        std::vector<uint8_t> hout0(elay.total_bytes, kEdgeSentinel), hout1(play.total_bytes, kEdgeSentinel);
        BatchItem hitems[2]{
            {edges, HostSurface::from_contiguous(hout0.data(), hout0.size(), elay), hopt, {}, {}},
            {prog, HostSurface::from_contiguous(hout1.data(), hout1.size(), play), hopt, {}, {}},
        };
        const uint64_t db0 = vk->alloc_device(edlay.total_bytes);
        const uint64_t db1 = vk->alloc_device(pdlay.total_bytes);
        if (!db0 || !db1) return false;
        std::span<const uint8_t> dsrcs[2]{edges, prog};
        DeviceSurface ddsts[2]{
            DeviceSurface::from_vulkan_buffer(db0, edlay),
            DeviceSurface::from_vulkan_buffer(db1, pdlay),
        };
        DecodeResult dres[2]{};

        ThreadPoolExecutor pool(2);
        const bool ok_sub_h = vk->submit_batch_host_async(hitems, &pool);
        const bool ok_sub_d = vk->submit_batch_device_async(dsrcs, ddsts, dopt, dres);
        const bool ok_wait_h = vk->wait_batch_host_async();
        const bool ok_wait_d = vk->wait_batch_device_async();
        std::vector<uint8_t> rb0(edlay.total_bytes, kEdgeSentinel), rb1(pdlay.total_bytes, kEdgeSentinel);
        const bool ok_cp = ok_wait_d &&
            vk->copy_device_to_host(rb0.data(), edlay.planes[0].stride_bytes, db0, edlay.planes[0].stride_bytes,
                                    einfo.width * 3u, einfo.height) &&
            vk->copy_device_to_host(rb1.data(), pdlay.planes[0].stride_bytes, db1, pdlay.planes[0].stride_bytes,
                                    pinfo.width * 3u, pinfo.height);
        vk->free_device(db0);
        vk->free_device(db1);
        if (!ok_sub_h || !ok_sub_d || !ok_wait_h || !ok_cp ||
            !hitems[0].result.ok() || !hitems[1].result.ok() || !dres[0].ok() || !dres[1].ok() ||
            hout0 != href0 || hout1 != href1) {
            std::cerr << "FAIL VulkanCompute overlapped async host/device batches\n";
            return false;
        }
        auto drb0 = HostSurface::from_contiguous(rb0.data(), rb0.size(), edlay);
        auto drb1 = HostSurface::from_contiguous(rb1.data(), rb1.size(), pdlay);
        for (uint32_t y = 0; y < einfo.height; ++y) {
            if (std::memcmp(drb0.planes[0].data + size_t{y} * edlay.planes[0].stride_bytes,
                            dsref0.data() + size_t{y} * einfo.width * 3u, einfo.width * 3u) != 0) return false;
        }
        for (uint32_t y = 0; y < pinfo.height; ++y) {
            if (std::memcmp(drb1.planes[0].data + size_t{y} * pdlay.planes[0].stride_bytes,
                            dsref1.data() + size_t{y} * pinfo.width * 3u, pinfo.width * 3u) != 0) return false;
        }
    }

    session.close();
    if (alloc.live_count() != 0 || alloc.live_bytes() != 0) {
        std::cerr << "FAIL VulkanCompute host allocator leak\n";
        return false;
    }
    std::cout << "[Test] VulkanCompute Differential (device=" << rt.device_name
              << ", cases=" << cases_checked << "): PASS (0 LSB, 0 host leaks)\n";
    return true;
}

} // namespace

bool run_gpu_correctness_tests(const fs::path& corpus_dir, const std::string& backend_filter) {
    using namespace test_support;
    if (!test_gpu_polymorphism(corpus_dir, backend_filter)) return false;
    if (!test_videotoolbox(corpus_dir, backend_filter)) return false;
    if (backend_filter.empty() || backend_filter == "gpu" ||
        backend_filter == "vulkan" || backend_filter == "vulkan_compute") {
        if (!test_vulkan_compute_correctness(corpus_dir)) return false;
    }
    if (!backend_filter.empty() && backend_filter != "gpu" && backend_filter != "nvjpeg") return true;
    NvJpegBackend nv(NvJpegConfig{NvJpegMode::Auto, 8, 0});
    if (!nv.is_available()) {
        std::cout << "[Test] nvJPEG GPU Differential: SKIP (no CUDA/nvJPEG runtime)\n";
        return true;
    }
    const auto rt = nv.runtime_info();
    const int gpu_tol = (rt.active_mode == NvJpegMode::Hardware) ? 2 : 4;
    Decoder dec;
    if (!dec.register_backend(&nv)) {
        std::cerr << "FAIL registering nvJPEG backend\n";
        return false;
    }
    struct BatchFrame {
        const char* name;
        std::vector<uint8_t> jpeg, single;
        uint32_t width, height;
    };
    std::vector<BatchFrame> frames;
    int worst_diff = 0;
    bool guard_checked = false;
    for (const auto& sample : kNvJpegSamples) {
        const auto path = corpus_dir / sample.name;
        if (!fs::exists(path)) continue;
        const auto jpeg = read_file(path);
        ImageInfo info{};
        if (!dec.probe_header(jpeg, info).ok()) {
            std::cerr << "FAIL probing " << sample.name << "\n";
            return false;
        }
        int sample_diff = 0;
        for (int pf : {TJPF_RGB, TJPF_BGR, TJPF_GRAY}) {
            if (pf == TJPF_GRAY && info.num_components != 1) continue;
            DecodeOptions opt{};
            opt.format = pf == TJPF_RGB ? PixelFormat::RGB24 :
                         pf == TJPF_BGR ? PixelFormat::BGR24 : PixelFormat::Gray8;
            opt.force_backend = BackendId::HwNvJpeg;
            if (!nv.supports(info, opt, OutputKind::Host)) {
                std::cerr << "FAIL nvJPEG host support on " << sample.name << " format=" << pf << "\n";
                return false;
            }
            const uint32_t pitch = info.width * static_cast<uint32_t>(tjPixelSize[pf]);
            std::vector<uint8_t> reference_box(static_cast<size_t>(pitch) * info.height);
            std::vector<uint8_t> reference_fancy;
            if (!turbo_reference(jpeg, info, pf, UpsampleMode::Box, reference_box) ||
                (sample.guard && pf == TJPF_RGB && !turbo_reference(jpeg, info, pf, UpsampleMode::Fancy, reference_fancy))) {
                std::cerr << "FAIL Turbo reference on " << sample.name << " format=" << pf << "\n";
                return false;
            }
            std::vector<uint8_t> pixels(reference_box.size());
            auto check = [&](const char* route, DecodeResult dr, bool gpu, const std::vector<uint8_t>& ref) {
                const int diff = measure_pixel_diff(pixels, ref).max_lsb;
                if (gpu) sample_diff = std::max(sample_diff, diff);
                if (dr.ok() && (dr.actual_backend == BackendId::HwNvJpeg) == gpu &&
                    diff <= (gpu ? gpu_tol : 0)) return true;
                std::cerr << "FAIL " << route << " on " << sample.name << " format=" << pf
                          << " code=" << int(dr.code) << " backend=" << int(dr.actual_backend)
                          << " worst_diff=" << diff << " LSB\n";
                return false;
            };
            OutputSurface host{};
            host.host = HostSurface::from_packed(pixels.data(), pixels.size(), info.width, info.height,
                                                 pitch, opt.format);
            if (!check("GPU host", dec.decode_surface(jpeg, host, opt), true, reference_box)) return false;
            if (pf == TJPF_RGB && frames.size() < 8)
                frames.push_back({sample.name, jpeg, pixels, info.width, info.height});
            if (sample.device) {
                OutputSurface dst{};
                dst.kind = OutputKind::Device;
                dst.device = {DeviceHandleType::CudaDevicePtr, nv.alloc_device(pixels.size()), 0,
                              info.width, info.height, pitch, opt.format};
                if (!dst.device.handle) {
                    std::cerr << "FAIL device allocation on " << sample.name << "\n";
                    return false;
                }
                const auto dr = dec.decode_surface(jpeg, dst, opt);
                std::fill(pixels.begin(), pixels.end(), kEdgeSentinel);
                const bool copied = dr.ok() && nv.copy_device_to_host(pixels.data(), pitch,
                    dst.device.handle, pitch, pitch, info.height);
                nv.free_device(dst.device.handle);
                if (!check("GPU device", dr, true, reference_box)) return false;
                if (!copied) {
                    std::cerr << "FAIL device readback on " << sample.name << "\n";
                    return false;
                }
            }
            if (sample.guard && pf == TJPF_RGB) {
                std::fill(pixels.begin(), pixels.end(), kEdgeSentinel);
                if (!check("strict CPU", dec.decode_surface(jpeg, host, DecodeOptions{}), false, reference_fancy)) return false;
                guard_checked = true;
            }
        }
        worst_diff = std::max(worst_diff, sample_diff);
        if ((info.width & 1u) || (info.height & 1u))
            std::cout << "[Test] nvJPEG " << sample.name << " worst_diff=" << sample_diff << " LSB\n";
    }
    if (frames.empty()) {
        std::cout << "[Test] nvJPEG GPU Differential: SKIP (no representative corpus JPEGs)\n";
        return true;
    }
    std::vector<BatchItem> items(15);
    std::vector<std::vector<uint8_t>> sources(items.size()), outputs(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& frame = frames[i % frames.size()];
        outputs[i].resize(frame.single.size());
        sources[i] = frame.jpeg;
        items[i].dst = HostSurface::from_packed(outputs[i].data(), outputs[i].size(), frame.width,
            frame.height, frame.width * 3u, PixelFormat::RGB24);
        items[i].opt.force_backend = BackendId::HwNvJpeg;
    }
    for (bool distinct : {false, true}) {
        for (size_t i = 0; i < items.size(); ++i) {
            items[i].src = distinct ? sources[i] : frames[i % frames.size()].jpeg;
            std::fill(outputs[i].begin(), outputs[i].end(), kEdgeSentinel);
            items[i].result = {};
        }
        dec.decode_batch(items);
        for (size_t i = 0; i < items.size(); ++i) {
            const auto& frame = frames[i % frames.size()];
            const auto& dr = items[i].result;
            if (!dr.ok() || dr.actual_backend != BackendId::HwNvJpeg || outputs[i] != frame.single) {
                std::cerr << "FAIL nvJPEG batch item " << i << " (" << frame.name << ") code="
                          << int(dr.code) << " backend=" << int(dr.actual_backend) << "\n";
                return false;
            }
        }
    }
    std::vector<const std::vector<uint8_t>*> rgb_refs;
    for (size_t i = 0; i < items.size(); ++i) rgb_refs.push_back(&frames[i % frames.size()].single);
    for (size_t padding : {0u, 7u})
        if (!test_pinned_readback(nv, dec, items, rgb_refs, padding)) return false;
    struct YuvFrame {
        const char* name;
        ImageInfo info;
        std::vector<uint8_t> jpeg, single;
    };
    int worst_yuv_diff = 0;
    std::vector<YuvFrame> yuv_frames;
    DecodeOptions yuv{};
    yuv.format = PixelFormat::PlanarYCbCr8;
    DecodeOptions gpu_yuv = yuv;
    gpu_yuv.force_backend = BackendId::HwNvJpeg;
    for (const char* name : {"texture_1080p_q85_420.jpg", "texture_1080p_q85_422.jpg",
                             "texture_1080p_q85_444.jpg", "odd_31x33_420.jpg"}) {
        if (!fs::exists(corpus_dir / name)) continue;
        YuvFrame frame{name, {}, load_corpus_file(corpus_dir, name), {}};
        if (!dec.probe_header(frame.jpeg, frame.info).ok() || frame.info.num_components != 3) {
            std::cerr << "FAIL probing YUV fixture " << name << "\n";
            return false;
        }
        std::vector<uint8_t> reference, readback;
        OutputSurface host{};
        host.host = make_planar_surface(frame.info, reference);
        const auto cpu = dec.decode_surface(frame.jpeg, host, yuv);
        if (!cpu.ok() || cpu.actual_backend == BackendId::HwNvJpeg) {
            std::cerr << "FAIL CPU planar reference on " << name << "\n";
            return false;
        }
        auto check_yuv = [&](const char* route, const DecodeResult& result,
                             const std::vector<uint8_t>& pixels) {
            const int diff = measure_pixel_diff(pixels, reference).max_lsb;
            worst_yuv_diff = std::max(worst_yuv_diff, diff);
            if (result.ok() && result.actual_backend == BackendId::HwNvJpeg && diff <= 1) return true;
            std::cerr << "FAIL planar " << route << " on " << name << " code=" << int(result.code)
                      << " backend=" << int(result.actual_backend) << " diff=" << diff << " LSB\n";
            return false;
        };
        host.host = make_planar_surface(frame.info, frame.single);
        if (!check_yuv("host", dec.decode_surface(frame.jpeg, host, gpu_yuv), frame.single)) return false;

        const auto planes = make_planar_surface(frame.info, readback);
        OutputSurface device{};
        device.kind = OutputKind::Device;
        device.device = {DeviceHandleType::CudaDevicePtr, nv.alloc_device(readback.size()), 0,
                         frame.info.width, frame.info.height, 0, yuv.format};
        if (!device.device.handle) {
            std::cerr << "FAIL planar device allocation on " << name << "\n";
            return false;
        }
        const auto result = dec.decode_surface(frame.jpeg, device, gpu_yuv);
        uint64_t addr = device.device.handle;
        bool copied = result.ok();
        for (const auto& plane : planes.planes) {
            copied = copied && nv.copy_device_to_host(plane.data, plane.width, addr, plane.width,
                                                      plane.width, plane.height);
            addr += plane.size_bytes;
        }
        nv.free_device(device.device.handle);
        if (!check_yuv("device", result, readback)) return false;
        if (!copied) {
            std::cerr << "FAIL planar device readback on " << name << "\n";
            return false;
        }
        yuv_frames.push_back(std::move(frame));
    }
    if (!yuv_frames.empty()) {
        std::vector<BatchItem> batch(13);
        std::vector<std::vector<uint8_t>> planar_outputs(batch.size());
        for (size_t i = 0; i < batch.size(); ++i) {
            const auto& frame = yuv_frames[i % yuv_frames.size()];
            batch[i].src = frame.jpeg;
            batch[i].dst = make_planar_surface(frame.info, planar_outputs[i]);
            batch[i].opt = gpu_yuv;
        }
        dec.decode_batch(batch);
        for (size_t i = 0; i < batch.size(); ++i) {
            const auto& frame = yuv_frames[i % yuv_frames.size()];
            if (!batch[i].result.ok() || batch[i].result.actual_backend != BackendId::HwNvJpeg ||
                planar_outputs[i] != frame.single) {
                std::cerr << "FAIL planar batch item " << i << " (" << frame.name << ")\n";
                return false;
            }
        }
        std::vector<const std::vector<uint8_t>*> refs;
        for (size_t i = 0; i < batch.size(); ++i) refs.push_back(&yuv_frames[i % yuv_frames.size()].single);
        for (size_t padding : {0u, 7u})
            if (!test_pinned_readback(nv, dec, batch, refs, padding)) return false;
        std::cout << "[Test] nvJPEG YUV Differential (PlanarYCbCr8 Host + Device + 13f Batch): PASS "
                  << "(worst_diff=" << worst_yuv_diff << " LSB)\n";
    } else {
        std::cout << "[Test] nvJPEG YUV Differential: SKIP (no planar fixtures)\n";
    }
    {
        CudaComputeBackend cc;
        if (cc.is_available()) {
            const size_t ext_count = std::min<size_t>(frames.size(), 8u);
            size_t ext_bytes = 0;
            std::vector<BatchItem> ext_items(ext_count);
            for (size_t i = 0; i < ext_count; ++i) {
                ext_bytes += frames[i].single.size();
            }
            auto* ext_pool = static_cast<uint8_t*>(cc.alloc_pinned_host(ext_bytes));
            if (!ext_pool) {
                std::cerr << "FAIL external pinned allocation\n";
                return false;
            }
            std::memset(ext_pool, kEdgeSentinel, ext_bytes);
            auto* ext_next = ext_pool;
            for (size_t i = 0; i < ext_count; ++i) {
                const auto& f = frames[i];
                ext_items[i].src = f.jpeg;
                ext_items[i].opt.force_backend = BackendId::HwNvJpeg;
                ext_items[i].dst = HostSurface::from_packed(ext_next, f.single.size(), f.width, f.height,
                                                          f.width * 3u, PixelFormat::RGB24);
                ext_next += f.single.size();
            }
            dec.decode_batch(ext_items);
            bool ext_ok = true;
            for (size_t i = 0; i < ext_count; ++i) {
                if (!ext_items[i].result.ok() || ext_items[i].result.actual_backend != BackendId::HwNvJpeg ||
                    !matches_tight_reference(ext_items[i].dst, frames[i].single)) {
                    ext_ok = false;
                }
            }
            cc.free_pinned_host(ext_pool);
            if (!ext_ok) {
                std::cerr << "FAIL nvJPEG external pinned memory readback\n";
                return false;
            }
        }
    }
    {
        const size_t dev_count = std::min<size_t>(frames.size(), 4u);
        std::vector<DeviceBatchItem> dev_items(dev_count);
        std::vector<std::span<const uint8_t>> dev_srcs(dev_count);
        std::vector<DeviceSurface> dev_dsts(dev_count);
        std::vector<DecodeResult> dev_results(dev_count);
        for (size_t i = 0; i < dev_count; ++i) {
            const auto& f = frames[i];
            const uint32_t pitch = f.width * 3u;
            const uint64_t handle = nv.alloc_device(static_cast<size_t>(pitch) * f.height);
            if (!handle) {
                for (size_t j = 0; j < i; ++j) nv.free_device(dev_dsts[j].handle);
                std::cerr << "FAIL nvJPEG device batch alloc\n";
                return false;
            }
            dev_srcs[i] = f.jpeg;
            dev_dsts[i] = {DeviceHandleType::CudaDevicePtr, handle, 0, f.width, f.height, pitch, PixelFormat::RGB24};
            dev_items[i].src = f.jpeg;
            dev_items[i].dst = dev_dsts[i];
            dev_items[i].opt.force_backend = BackendId::HwNvJpeg;
        }
        dec.decode_batch_device(dev_items);
        bool unified_ok = true;
        for (size_t i = 0; i < dev_count; ++i) {
            std::vector<uint8_t> rb(frames[i].single.size(), kEdgeSentinel);
            const size_t row = frames[i].width * 3u;
            if (!dev_items[i].result.ok() || dev_items[i].result.actual_backend != BackendId::HwNvJpeg ||
                !nv.copy_device_to_host(rb.data(), row, dev_dsts[i].handle, row, row, frames[i].height) ||
                rb != frames[i].single) {
                unified_ok = false;
            }
        }
        const uint64_t d2d_dst = nv.alloc_device(frames[0].single.size());
        bool async_dev_ok = d2d_dst != 0 &&
            nv.submit_batch_device_async(dev_srcs, dev_dsts, dev_items[0].opt, dev_results, nullptr) &&
            nv.wait_batch_device_async();
        for (size_t i = 0; async_dev_ok && i < dev_count; ++i) {
            std::vector<uint8_t> rb(frames[i].single.size(), kEdgeSentinel);
            const size_t row = frames[i].width * 3u;
            async_dev_ok = dev_results[i].ok() && dev_results[i].actual_backend == BackendId::HwNvJpeg &&
                           nv.copy_device_to_host(rb.data(), row, dev_dsts[i].handle, row, row, frames[i].height) &&
                           rb == frames[i].single;
        }
        if (async_dev_ok) {
            std::vector<uint8_t> rb(frames[0].single.size(), kEdgeSentinel);
            const size_t row = frames[0].width * 3u;
            async_dev_ok = nv.copy_device_to_device(d2d_dst, row, dev_dsts[0].handle, row, row, frames[0].height) &&
                           nv.copy_device_to_host(rb.data(), row, d2d_dst, row, row, frames[0].height) &&
                           rb == frames[0].single;
        }
        if (d2d_dst) nv.free_device(d2d_dst);
        for (const auto& d : dev_dsts) nv.free_device(d.handle);
        if (!unified_ok || !async_dev_ok) {
            std::cerr << "FAIL nvJPEG unified/async device batch or D2D copy\n";
            return false;
        }
    }
    dec.close();
    nv.close();
    const char* mode = rt.active_mode == NvJpegMode::Hardware ? "Hardware" :
                       rt.active_mode == NvJpegMode::GpuHybrid ? "GpuHybrid" : "Hybrid";
    std::cout << "[Test] nvJPEG GPU Differential (Host + Device + Batch, mode=" << mode
              << ", engines=" << rt.hw_engines << "x" << rt.hw_cores_per_engine
              << (guard_checked ? ", strict 0-LSB CPU preserved" : ", CPU guard fixture absent")
              << "): PASS (worst_diff=" << worst_diff << " LSB)\n";

    // Comprehensive verification of C++ Decoder::decode auto-routing, format normalization,
    // nvJPEG HW scale/ROI, Auto-hybrid fallback, NVJPG->CUDA pack chaining, and mixed batches.
    {
        CountingGuardAllocator alloc;
        Session sess(SessionConfig{.cpu_threads = 4, .enable_nvjpeg = true, .enable_cuda_compute = true,
                                   .allocator = &alloc});
        auto& sdec = sess.decoder();
        auto* nv_sess = sess.nvjpeg();
        auto* cc_sess = sess.cuda_compute();
        if (!nv_sess || !nv_sess->is_available()) {
            std::cerr << "FAIL Session nvJPEG unavailable\n";
            return false;
        }
        const auto edges = load_corpus_file(corpus_dir, "edges_512_420.jpg");
        const auto odd31 = load_corpus_file(corpus_dir, "odd_31x33_420.jpg");
        const auto odd127 = load_corpus_file(corpus_dir, "odd_127x95_420.jpg");
        const auto flat_gray = load_corpus_file(corpus_dir, "flat_gray_256.jpg");
        const auto tex1080 = load_corpus_file(corpus_dir, "texture_1080p_q85_420.jpg");
        const auto tex1080rst = load_corpus_file(corpus_dir, "texture_1080p_q85_420_rst_row.jpg");
        const auto tex444 = load_corpus_file(corpus_dir, "texture_1080p_q85_444.jpg");
        const auto prog = load_corpus_file(corpus_dir, "wave_b/420.jpg");
        const auto multiscan = load_corpus_file(corpus_dir, "multiscan_256_420.jpg");

        auto is_gpu_backend = [](BackendId id) {
            return id == BackendId::HwNvJpeg || id == BackendId::CudaCompute;
        };

        auto alloc_surface = [](const OutputLayout& lay, std::vector<uint8_t>& buf) {
            buf.assign(lay.total_bytes, kEdgeSentinel);
            return HostSurface::from_contiguous(buf.data(), buf.size(), lay);
        };

        // 1. C++ Decoder::decode routing + opt.format normalization (Host & C++ / C11 Device)
        {
            ImageInfo einfo{};
            if (!sdec.probe_header(edges, einfo).ok()) return false;
            const auto bgr_lay = compute_output_layout(einfo, DecodeOptions{}.with_format(PixelFormat::BGR24));
            std::vector<uint8_t> ref_bgr, out_bgr, out_rgb;
            auto s_ref = alloc_surface(bgr_lay, ref_bgr);
            if (!sdec.decode(edges, s_ref, DecodeOptions{}.with_format(PixelFormat::BGR24)
                                                 .with_upsample(UpsampleMode::Box)
                                                 .with_backend(BackendId::Scalar)).ok())
                return false;

            // Default Decoder::decode stays on CPU
            const auto rgb_lay = compute_output_layout(einfo, DecodeOptions{});
            auto s_cpu = alloc_surface(rgb_lay, out_rgb);
            const auto cpu_res = sdec.decode(edges, s_cpu, DecodeOptions{});
            if (!cpu_res.ok() || is_gpu_backend(cpu_res.actual_backend)) {
                std::cerr << "FAIL strict C++ Decoder::decode escaped to GPU\n";
                return false;
            }

            // Relaxed Auto Decoder::decode routes to GPU (edges under MinPower, 1080p under Balanced)
            auto s_gpu = alloc_surface(bgr_lay, out_bgr);
            // Deliberately keep opt.format = RGB24 to verify Decoder::decode normalizes opt.format to dst.format!
            sdec.set_route_policy(RoutePolicy::MinPower);
            const auto auto_res = sdec.decode(edges, s_gpu, DecodeOptions{}.with_strict_bit_exact(false));
            sdec.set_route_policy(RoutePolicy::Balanced);
            if (!auto_res.ok() || !is_gpu_backend(auto_res.actual_backend) ||
                measure_pixel_diff(out_bgr, ref_bgr).max_lsb > 4) {
                std::cerr << "FAIL C++ Decoder::decode auto-routing/format normalization (MinPower 512p) code="
                          << int(auto_res.code) << " backend=" << int(auto_res.actual_backend)
                          << " diff=" << measure_pixel_diff(out_bgr, ref_bgr).max_lsb << "\n";
                return false;
            }
            {
                ImageInfo tinfo{};
                if (!sdec.probe_header(tex1080, tinfo).ok()) return false;
                const auto tbgr_lay = compute_output_layout(tinfo, DecodeOptions{}.with_format(PixelFormat::BGR24));
                std::vector<uint8_t> tref, tout;
                auto ts_ref = alloc_surface(tbgr_lay, tref);
                auto ts_out = alloc_surface(tbgr_lay, tout);
                if (!sdec.decode(tex1080, ts_ref,
                                 DecodeOptions{}.with_format(PixelFormat::BGR24).with_upsample(UpsampleMode::Box)
                                     .with_backend(BackendId::Scalar)).ok()) return false;
                const auto t_auto = sdec.decode(tex1080, ts_out, DecodeOptions{}.with_strict_bit_exact(false));
                if (!t_auto.ok() || !is_gpu_backend(t_auto.actual_backend) ||
                    measure_pixel_diff(tout, tref).max_lsb > gpu_tol) {
                    std::cerr << "FAIL C++ Decoder::decode auto-routing/format normalization (Balanced 1080p) code="
                              << int(t_auto.code) << " backend=" << int(t_auto.actual_backend)
                              << " diff=" << measure_pixel_diff(tout, tref).max_lsb << "\n";
                    return false;
                }
            }

            // Forced HwNvJpeg via Decoder::decode
            std::fill(out_bgr.begin(), out_bgr.end(), kEdgeSentinel);
            const auto forced_res = sdec.decode(edges, s_gpu, DecodeOptions{}.with_backend(BackendId::HwNvJpeg));
            if (!forced_res.ok() || forced_res.actual_backend != BackendId::HwNvJpeg ||
                measure_pixel_diff(out_bgr, ref_bgr).max_lsb > gpu_tol) {
                std::cerr << "FAIL C++ Decoder::decode forced HwNvJpeg diff="
                          << measure_pixel_diff(out_bgr, ref_bgr).max_lsb << "\n";
                return false;
            }

            // Unnormalized opt.format on DeviceSurface via decode_surface and C11 lj_decode_device
            const uint64_t dev_ptr = nv_sess->alloc_device(bgr_lay.total_bytes);
            if (!dev_ptr) return false;
            OutputSurface dev_out{};
            dev_out.kind = OutputKind::Device;
            dev_out.device = DeviceSurface::from_cuda(dev_ptr, bgr_lay);
            const auto dev_res = sdec.decode_surface(edges, dev_out, DecodeOptions{}.with_backend(BackendId::HwNvJpeg));
            std::vector<uint8_t> rb(bgr_lay.total_bytes, kEdgeSentinel);
            const bool dev_ok = dev_res.ok() && dev_res.actual_backend == BackendId::HwNvJpeg &&
                nv_sess->copy_device_to_host(rb.data(), bgr_lay.planes[0].stride_bytes, dev_ptr,
                                             bgr_lay.planes[0].stride_bytes, bgr_lay.planes[0].stride_bytes, bgr_lay.height) &&
                measure_pixel_diff(rb, ref_bgr).max_lsb <= gpu_tol;
            nv_sess->free_device(dev_ptr);
            if (!dev_ok) {
                std::cerr << "FAIL decode_surface format normalization\n";
                return false;
            }

            CountingGuardAllocator calloc;
            lj_allocator_t c_alloc{sizeof(lj_allocator_t), &calloc,
                [](void* ctx, size_t n, size_t a) { return static_cast<CountingGuardAllocator*>(ctx)->allocate(n, a); },
                [](void* ctx, void* p, size_t n, size_t a) { static_cast<CountingGuardAllocator*>(ctx)->deallocate(p, n, a); }};
            lj_decoder_config_t c_cfg{};
            lj_decoder_config_init(&c_cfg);
            c_cfg.enable_nvjpeg = 1;
            c_cfg.enable_cuda_compute = 1;
            std::unique_ptr<lj_decoder_t, decltype(&lj_decoder_destroy)> cdec(
                lj_decoder_create_ex(&c_alloc, nullptr, &c_cfg), lj_decoder_destroy);
            const uint64_t c_ptr = lj_gpu_alloc_device(cdec.get(), bgr_lay.total_bytes);
            if (!c_ptr) return false;
            lj_device_surface_t c_surf{LJ_HANDLE_CUDA_DEVICE_PTR, c_ptr, 0, bgr_lay.width, bgr_lay.height,
                                       static_cast<uint32_t>(bgr_lay.planes[0].stride_bytes),
                                       static_cast<uint8_t>(PixelFormat::BGR24), nullptr};
            lj_decode_options_t c_opt{};
            lj_decode_options_init(&c_opt);
            c_opt.force_backend = LJ_BACKEND_HW_NVJPEG;
            // Deliberately leave c_opt.format = RGB24 to verify C11 normalization to c_surf.format!
            const auto c_res = lj_decode_device(cdec.get(), edges.data(), edges.size(), &c_surf, &c_opt, nullptr);
            std::fill(rb.begin(), rb.end(), kEdgeSentinel);
            const bool c_ok = !c_res.error_code && c_res.actual_backend == LJ_BACKEND_HW_NVJPEG &&
                lj_gpu_copy_d2h(cdec.get(), rb.data(), bgr_lay.planes[0].stride_bytes, c_ptr,
                                bgr_lay.planes[0].stride_bytes, bgr_lay.planes[0].stride_bytes, bgr_lay.height) &&
                measure_pixel_diff(rb, ref_bgr).max_lsb <= gpu_tol;
            lj_gpu_free_device(cdec.get(), c_ptr);
            if (!c_ok) {
                std::cerr << "FAIL C11 lj_decode_device format normalization code=" << c_res.error_code << "\n";
                return false;
            }
        }

        // 2. nvJPEG hardware scaling (1/2, 1/4, 1/8) across even + odd dimensions & Host/Device
        int worst_scale_diff = 0;
        {
            struct ScaleCase { const char* name; const std::vector<uint8_t>& jpeg; PixelFormat fmt; };
            const ScaleCase cases[]{
                {"edges_512", edges, PixelFormat::RGB24},
                {"tex1080_420", tex1080, PixelFormat::BGR24},
                {"tex1080_444", tex444, PixelFormat::RGB24},
                {"flat_gray_256", flat_gray, PixelFormat::Gray8},
                {"odd_31x33", odd31, PixelFormat::RGB24},
                {"odd_127x95", odd127, PixelFormat::BGR24}
            };
            for (const auto& sc : cases) {
                ImageInfo sinfo{};
                if (!sdec.probe_header(sc.jpeg, sinfo).ok()) return false;
                for (ScaleFactor sf : {ScaleFactor::Scale1_2, ScaleFactor::Scale1_4, ScaleFactor::Scale1_8}) {
                    const auto gpu_opt = DecodeOptions::gpu_max_throughput(sc.fmt)
                                             .with_scale(sf).with_backend(BackendId::HwNvJpeg);
                    const auto lay = compute_output_layout(sinfo, gpu_opt);
                    if (!nv_sess->supports(sinfo, gpu_opt, OutputKind::Host) ||
                        !nv_sess->supports(sinfo, gpu_opt, OutputKind::Device)) {
                        std::cerr << "FAIL nvJPEG scale supports " << sc.name << " " << to_string(sf) << "\n";
                        return false;
                    }
                    std::vector<uint8_t> ref_px, fancy_px, host_px, dev_px;
                    auto ref_surf = alloc_surface(lay, ref_px);
                    auto fancy_surf = alloc_surface(lay, fancy_px);
                    if (!sdec.decode(sc.jpeg, ref_surf,
                                     gpu_opt.with_upsample(UpsampleMode::Box).with_backend(BackendId::Scalar)).ok() ||
                        !sdec.decode(sc.jpeg, fancy_surf,
                                     gpu_opt.with_upsample(UpsampleMode::Fancy).with_backend(BackendId::Scalar)).ok())
                        return false;

                    auto host_surf = alloc_surface(lay, host_px);
                    const auto hres = sdec.decode(sc.jpeg, host_surf, gpu_opt);
                    const auto pd_box = measure_pixel_diff(host_px, ref_px);
                    const auto pd_fancy = measure_pixel_diff(host_px, fancy_px);
                    const int hdiff = std::min(pd_box.max_lsb, pd_fancy.max_lsb);
                    const auto& best_ref = (pd_box.max_lsb <= pd_fancy.max_lsb) ? ref_px : fancy_px;
                    double mean_abs = 0.0;
                    int max_luma_diff = 0;
                    const size_t bpp = lay.planes[0].stride_bytes / lay.width;
                    for (size_t i = 0; i < host_px.size(); ++i) {
                        mean_abs += std::abs(int(host_px[i]) - int(best_ref[i]));
                    }
                    mean_abs /= static_cast<double>(host_px.size());
                    if (bpp == 3u) {
                        const bool is_bgr = (sc.fmt == PixelFormat::BGR24);
                        for (size_t i = 0; i + 2 < host_px.size(); i += 3) {
                            auto luma = [&](const std::vector<uint8_t>& buf) {
                                const int r = buf[i + (is_bgr ? 2 : 0)];
                                const int g = buf[i + 1];
                                const int b = buf[i + (is_bgr ? 0 : 2)];
                                return (77 * r + 150 * g + 29 * b + 128) >> 8;
                            };
                            max_luma_diff = std::max(max_luma_diff, std::abs(luma(host_px) - luma(best_ref)));
                        }
                    } else {
                        max_luma_diff = hdiff;
                    }
                    const bool is_420 = (sinfo.num_components == 3 && sinfo.components[0].h_samp == 2 &&
                                         sinfo.components[0].v_samp == 2);
                    const int tol = is_420 ? 16 : 16;
                    const bool quality_ok = is_420 ? (mean_abs <= 24.0 && max_luma_diff <= 20) : (hdiff <= tol);
                    worst_scale_diff = std::max(worst_scale_diff, is_420 ? max_luma_diff : hdiff);

                    const uint64_t dptr = nv_sess->alloc_device(lay.total_bytes);
                    if (!dptr) return false;
                    OutputSurface dout{};
                    dout.kind = OutputKind::Device;
                    dout.device = DeviceSurface::from_cuda(dptr, lay);
                    const auto dres = sdec.decode_surface(sc.jpeg, dout, gpu_opt);
                    dev_px.assign(lay.total_bytes, kEdgeSentinel);
                    const bool copied = dres.ok() && nv_sess->copy_device_to_host(
                        dev_px.data(), lay.planes[0].stride_bytes, dptr,
                        lay.planes[0].stride_bytes, lay.planes[0].stride_bytes, lay.height);
                    nv_sess->free_device(dptr);
                    if (!hres.ok() || hres.actual_backend != BackendId::HwNvJpeg ||
                        !dres.ok() || dres.actual_backend != BackendId::HwNvJpeg || !copied ||
                        !quality_ok || host_px != dev_px) {
                        std::cerr << "FAIL nvJPEG scale " << sc.name << " " << to_string(sf)
                                  << " (" << lay.width << "x" << lay.height << ")"
                                  << " hcode=" << int(hres.code) << " dcode=" << int(dres.code)
                                  << " max_diff=" << hdiff << " mean_abs=" << mean_abs
                                  << " max_luma=" << max_luma_diff << " h_eq_d=" << (host_px == dev_px) << "\n";
                        return false;
                    }
                }
            }
        }

        // 3. nvJPEG ROI crop (aligned + unaligned + scaled ROI + invalid ROI)
        int worst_roi_diff = 0;
        {
            struct RoiCase { const char* name; const std::vector<uint8_t>& jpeg; DecodeOptions opt; };
            const RoiCase roi_cases[]{
                {"edges_aligned_rgb", edges, DecodeOptions::gpu_max_throughput(PixelFormat::RGB24)
                                                 .with_region({32, 48, 128, 96}).with_backend(BackendId::HwNvJpeg)},
                {"edges_unaligned_bgr", edges, DecodeOptions::gpu_max_throughput(PixelFormat::BGR24)
                                                   .with_region({13, 17, 111, 73}).with_backend(BackendId::HwNvJpeg)},
                {"flat_gray_roi", flat_gray, DecodeOptions::gpu_max_throughput(PixelFormat::Gray8)
                                                 .with_region({7, 9, 61, 53}).with_backend(BackendId::HwNvJpeg)}
            };
            for (const auto& rc : roi_cases) {
                ImageInfo rinfo{};
                if (!sdec.probe_header(rc.jpeg, rinfo).ok()) return false;
                const auto lay = compute_output_layout(rinfo, rc.opt);
                std::vector<uint8_t> ref_px, host_px, dev_px;
                auto ref_surf = alloc_surface(lay, ref_px);
                if (!sdec.decode(rc.jpeg, ref_surf,
                                 rc.opt.with_upsample(UpsampleMode::Box).with_backend(BackendId::Scalar)).ok())
                    return false;
                auto host_surf = alloc_surface(lay, host_px);
                const auto hres = sdec.decode(rc.jpeg, host_surf, rc.opt);
                const int hdiff = measure_pixel_diff(host_px, ref_px).max_lsb;
                worst_roi_diff = std::max(worst_roi_diff, hdiff);

                const uint64_t dptr = nv_sess->alloc_device(lay.total_bytes);
                if (!dptr) return false;
                OutputSurface dout{};
                dout.kind = OutputKind::Device;
                dout.device = DeviceSurface::from_cuda(dptr, lay);
                const auto dres = sdec.decode_surface(rc.jpeg, dout, rc.opt);
                dev_px.assign(lay.total_bytes, kEdgeSentinel);
                const bool copied = dres.ok() && nv_sess->copy_device_to_host(
                    dev_px.data(), lay.planes[0].stride_bytes, dptr,
                    lay.planes[0].stride_bytes, lay.planes[0].stride_bytes, lay.height);
                nv_sess->free_device(dptr);
                const int ddiff = measure_pixel_diff(dev_px, ref_px).max_lsb;
                worst_roi_diff = std::max(worst_roi_diff, ddiff);
                if (!hres.ok() || hres.actual_backend != BackendId::HwNvJpeg ||
                    !dres.ok() || dres.actual_backend != BackendId::HwNvJpeg || !copied ||
                    hdiff > 8 || ddiff > 8 || host_px != dev_px) {
                    std::cerr << "FAIL nvJPEG ROI " << rc.name << " hcode=" << int(hres.code)
                              << " dcode=" << int(dres.code) << " hdiff=" << hdiff << " ddiff=" << ddiff << "\n";
                    return false;
                }
            }
            // Combined Scale1_2 + DecodeRegion is unsupported on HwNvJpeg and falls back to CPU under Auto.
            {
                ImageInfo einfo{};
                if (!sdec.probe_header(edges, einfo).ok()) return false;
                const auto scaled_roi_opt = DecodeOptions::gpu_max_throughput(PixelFormat::RGB24)
                                                .with_scale(ScaleFactor::Scale1_2)
                                                .with_region({16, 16, 128, 96});
                const auto lay = compute_output_layout(einfo, scaled_roi_opt);
                std::vector<uint8_t> ref_px, out_px;
                auto ref_surf = alloc_surface(lay, ref_px);
                auto out_surf = alloc_surface(lay, out_px);
                if (!sdec.decode(edges, ref_surf, scaled_roi_opt.with_backend(BackendId::Scalar)).ok() ||
                    nv_sess->supports(einfo, scaled_roi_opt.with_backend(BackendId::HwNvJpeg), OutputKind::Host) ||
                    sdec.decode(edges, out_surf, scaled_roi_opt.with_backend(BackendId::HwNvJpeg)).code !=
                        ErrorCode::UnsupportedFeature) {
                    std::cerr << "FAIL HwNvJpeg combined Scale+ROI rejection\n";
                    return false;
                }
                const auto fb = sdec.decode(edges, out_surf, scaled_roi_opt.with_backend(BackendId::Auto));
                if (!fb.ok() || is_gpu_backend(fb.actual_backend) || out_px != ref_px) {
                    std::cerr << "FAIL Scale+ROI Auto CPU fallback\n";
                    return false;
                }
            }
            // Out-of-bounds ROI must fail cleanly
            ImageInfo einfo{};
            if (!sdec.probe_header(edges, einfo).ok()) return false;
            const auto bad_roi = DecodeOptions::gpu_max_throughput(PixelFormat::RGB24)
                                     .with_region({500, 500, 32, 32}).with_backend(BackendId::HwNvJpeg);
            std::vector<uint8_t> tmp(32u * 32u * 3u, kEdgeSentinel);
            auto bad_surf = HostSurface::from_packed(tmp.data(), tmp.size(), 32, 32, 32 * 3u, PixelFormat::RGB24);
            const auto oob_res = sdec.decode(edges, bad_surf, bad_roi);
            if (oob_res.ok() || (oob_res.code != ErrorCode::InvalidArgument &&
                                 oob_res.code != ErrorCode::UnsupportedFeature)) {
                std::cerr << "FAIL nvJPEG OOB ROI unexpected code=" << int(oob_res.code) << "\n";
                return false;
            }
        }

        // 4. NvJpegMode::Auto GPU_HYBRID fallback on progressive + multi-scan vs NvJpegMode::Hardware strict rejection
        int worst_hybrid_diff = 0;
        {
            NvJpegBackend nv_hw(NvJpegConfig{NvJpegMode::Hardware, 4, 0});
            Decoder hw_dec;
            if (!nv_hw.is_available() || !hw_dec.register_backend(&nv_hw)) {
                std::cerr << "FAIL explicit NvJpegMode::Hardware setup\n";
                return false;
            }
            for (const auto* fjpeg : {&prog, &multiscan}) {
                ImageInfo finfo{};
                if (!sdec.probe_header(*fjpeg, finfo).ok()) return false;
                const auto opt_gpu = DecodeOptions::gpu_max_throughput(PixelFormat::RGB24)
                                         .with_backend(BackendId::HwNvJpeg);
                const auto lay = compute_output_layout(finfo, opt_gpu);
                std::vector<uint8_t> ref_px, out_px;
                auto ref_surf = alloc_surface(lay, ref_px);
                if (!sdec.decode(*fjpeg, ref_surf,
                                 opt_gpu.with_upsample(UpsampleMode::Box).with_backend(BackendId::Scalar)).ok())
                    return false;

                // Strict Hardware mode rejects progressive and multiscan.
                // Note: probe_header stops at first SOS (scan_count == 1) until scan markers are decoded.
                auto rej_surf = alloc_surface(lay, out_px);
                const bool known_from_header = !finfo.is_baseline || finfo.is_progressive || finfo.scan_count > 1u;
                const bool hsup = nv_hw.supports(finfo, opt_gpu, OutputKind::Host);
                const bool dsup = nv_hw.supports(finfo, opt_gpu, OutputKind::Device);
                const auto hdec = hw_dec.decode(*fjpeg, rej_surf, opt_gpu);
                if ((known_from_header && (hsup || dsup)) || hdec.code != ErrorCode::UnsupportedFeature) {
                    std::cerr << "FAIL strict Hardware accepted base=" << finfo.is_baseline
                              << " prog=" << finfo.is_progressive << " scans=" << finfo.scan_count
                              << " hsup=" << hsup << " dsup=" << dsup
                              << " code=" << int(hdec.code) << " be=" << int(hdec.actual_backend) << "\n";
                    return false;
                }

                // Session NvJpegMode::Auto accepts via secondary GPU_HYBRID on both Host & Device
                if (!nv_sess->supports(finfo, opt_gpu, OutputKind::Host) ||
                    !nv_sess->supports(finfo, opt_gpu, OutputKind::Device)) {
                    std::cerr << "FAIL Auto mode supports=false on progressive/multiscan\n";
                    return false;
                }
                auto auto_surf = alloc_surface(lay, out_px);
                const auto hres = sdec.decode(*fjpeg, auto_surf, opt_gpu);
                const int hdiff = measure_pixel_diff(out_px, ref_px).max_lsb;
                worst_hybrid_diff = std::max(worst_hybrid_diff, hdiff);

                const uint64_t dptr = nv_sess->alloc_device(lay.total_bytes);
                if (!dptr) return false;
                OutputSurface dout{};
                dout.kind = OutputKind::Device;
                dout.device = DeviceSurface::from_cuda(dptr, lay);
                const auto dres = sdec.decode_surface(*fjpeg, dout, opt_gpu);
                std::vector<uint8_t> dpx(lay.total_bytes, kEdgeSentinel);
                const bool copied = dres.ok() && nv_sess->copy_device_to_host(
                    dpx.data(), lay.planes[0].stride_bytes, dptr,
                    lay.planes[0].stride_bytes, lay.planes[0].stride_bytes, lay.height);
                nv_sess->free_device(dptr);
                const int ddiff = measure_pixel_diff(dpx, ref_px).max_lsb;
                worst_hybrid_diff = std::max(worst_hybrid_diff, ddiff);
                if (!hres.ok() || hres.actual_backend != BackendId::HwNvJpeg ||
                    !dres.ok() || dres.actual_backend != BackendId::HwNvJpeg || !copied ||
                    hdiff > 8 || ddiff > 8) {
                    std::cerr << "FAIL Auto hybrid fallback hcode=" << int(hres.code)
                              << " dcode=" << int(dres.code) << " hdiff=" << hdiff << " ddiff=" << ddiff << "\n";
                    return false;
                }
            }
            // Verify explicit NvJpegMode::Hardware ROI decode behavior matches its supports() contract.
            {
                ImageInfo einfo{};
                if (!hw_dec.probe_header(edges, einfo).ok()) return false;
                const auto hw_roi = DecodeOptions::gpu_max_throughput(PixelFormat::RGB24)
                                        .with_region({32, 48, 128, 96}).with_backend(BackendId::HwNvJpeg);
                const auto rlay = compute_output_layout(einfo, hw_roi);
                std::vector<uint8_t> rbuf;
                auto rsurf = alloc_surface(rlay, rbuf);
                const bool sup = nv_hw.supports(einfo, hw_roi, OutputKind::Host);
                const auto rres = hw_dec.decode(edges, rsurf, hw_roi);
                if (sup != rres.ok()) {
                    std::cerr << "FAIL NvJpegMode::Hardware ROI supports()=" << sup
                              << " mismatch decode code=" << int(rres.code) << "\n";
                    return false;
                }
            }
            hw_dec.close();
            nv_hw.close();
        }

        // 5. Automatic NVJPG -> CUDA pack chaining (RGBA32, BGRA32, NV12, NV21; 1:1, 1:2, ROI)
        int worst_chain_diff = 0;
        if (cc_sess && cc_sess->is_available()) {
            struct ChainCase {
                const char* name;
                const std::vector<uint8_t>& jpeg;
                PixelFormat fmt;
                ScaleFactor scale;
                DecodeRegion region;
            };
            const ChainCase chain_cases[]{
                {"edges_rgba32_fancy", edges, PixelFormat::RGBA32, ScaleFactor::Scale1_1, {}},
                {"edges_rgba32_box", edges, PixelFormat::RGBA32, ScaleFactor::Scale1_1, {}},
                {"edges_bgra32", edges, PixelFormat::BGRA32, ScaleFactor::Scale1_1, {}},
                {"edges_nv12", edges, PixelFormat::NV12, ScaleFactor::Scale1_1, {}},
                {"edges_nv21", edges, PixelFormat::NV21, ScaleFactor::Scale1_1, {}},
                {"tex1080rst_rgba32_1_2", tex1080rst, PixelFormat::RGBA32, ScaleFactor::Scale1_2, {}},
                {"tex1080_nv12", tex1080, PixelFormat::NV12, ScaleFactor::Scale1_1, {}},
                {"tex1080_bgra32", tex1080, PixelFormat::BGRA32, ScaleFactor::Scale1_1, {}}
            };
            for (const auto& ch : chain_cases) {
                ImageInfo cinfo{};
                if (!sdec.probe_header(ch.jpeg, cinfo).ok()) return false;
                const UpsampleMode up = (std::string(ch.name) == "edges_rgba32_box")
                    ? UpsampleMode::Box : UpsampleMode::Fancy;
                const auto cpu_opt = DecodeOptions::gpu_max_throughput(ch.fmt)
                                         .with_scale(ch.scale).with_region(ch.region)
                                         .with_upsample(up).with_backend(BackendId::Scalar);
                const auto gpu_opt = DecodeOptions::gpu_max_throughput(ch.fmt)
                                         .with_scale(ch.scale).with_region(ch.region)
                                         .with_upsample(up).with_backend(BackendId::Auto);
                const auto lay = compute_output_layout(cinfo, gpu_opt);
                std::vector<uint8_t> ref_px, host_px, dev_px;
                auto ref_surf = alloc_surface(lay, ref_px);
                if (!sdec.decode(ch.jpeg, ref_surf, cpu_opt).ok()) return false;

                auto host_surf = alloc_surface(lay, host_px);
                const auto hres = sdec.decode(ch.jpeg, host_surf, gpu_opt);
                const int hdiff = measure_pixel_diff(host_px, ref_px).max_lsb;
                worst_chain_diff = std::max(worst_chain_diff, hdiff);

                const uint64_t dptr = cc_sess->alloc_device(lay.total_bytes);
                if (!dptr) return false;
                OutputSurface dout{};
                dout.kind = OutputKind::Device;
                dout.device = DeviceSurface::from_cuda(dptr, lay);
                const auto dres = sdec.decode_surface(ch.jpeg, dout, gpu_opt);
                dev_px.assign(lay.total_bytes, kEdgeSentinel);
                const bool copied = dres.ok() && cc_sess->copy_device_to_host(
                    dev_px.data(), lay.total_bytes, dptr, lay.total_bytes, lay.total_bytes, 1);
                cc_sess->free_device(dptr);
                const int ddiff = measure_pixel_diff(dev_px, ref_px).max_lsb;
                worst_chain_diff = std::max(worst_chain_diff, ddiff);
                if (!hres.ok() || !is_gpu_backend(hres.actual_backend) ||
                    !dres.ok() || !is_gpu_backend(dres.actual_backend) || !copied ||
                    hdiff > 16 || ddiff > 16) {
                    std::cerr << "FAIL NVJPG->CUDA chain " << ch.name << " hcode=" << int(hres.code)
                              << " hbe=" << int(hres.actual_backend) << " dcode=" << int(dres.code)
                              << " dbe=" << int(dres.actual_backend) << " hdiff=" << hdiff
                              << " ddiff=" << ddiff << "\n";
                    return false;
                }
            }
            // NV12 + DecodeRegion routes to CudaCompute on Device (and RST Host) with 0 LSB; Scale1_2 + DecodeRegion falls back cleanly to CPU under Auto.
            {
                ImageInfo tinfo{};
                if (!sdec.probe_header(tex1080rst, tinfo).ok()) return false;
                const auto nv12_roi_opt = DecodeOptions::gpu_max_throughput(PixelFormat::NV12)
                                              .with_region({16, 16, 128, 96});
                const auto lay = compute_output_layout(tinfo, nv12_roi_opt);
                std::vector<uint8_t> ref_px, out_px;
                auto ref_surf = alloc_surface(lay, ref_px);
                auto out_surf = alloc_surface(lay, out_px);
                if (!sdec.decode(tex1080rst, ref_surf, nv12_roi_opt.with_backend(BackendId::Scalar)).ok()) return false;
                const auto fb = sdec.decode(tex1080rst, out_surf, nv12_roi_opt);
                if (!fb.ok() || fb.actual_backend != BackendId::CudaCompute || out_px != ref_px) {
                    std::cerr << "FAIL NV12+ROI CudaCompute 0-LSB match code=" << int(fb.code)
                              << " be=" << int(fb.actual_backend) << "\n";
                    return false;
                }
                const auto scaled_roi_opt = nv12_roi_opt.with_scale(ScaleFactor::Scale1_2);
                const auto slay = compute_output_layout(tinfo, scaled_roi_opt);
                auto sref_surf = alloc_surface(slay, ref_px);
                auto sout_surf = alloc_surface(slay, out_px);
                if (!sdec.decode(tex1080rst, sref_surf, scaled_roi_opt.with_backend(BackendId::Scalar)).ok()) return false;
                const auto sfb = sdec.decode(tex1080rst, sout_surf, scaled_roi_opt);
                if (!sfb.ok() || is_gpu_backend(sfb.actual_backend) || out_px != ref_px) {
                    std::cerr << "FAIL NV12+Scale+ROI Auto CPU fallback\n";
                    return false;
                }
            }
        }

        // 6. Mixed Host & Device batch routing across RGB24, scaled RGBA32, NV12, progressive, IFast CPU fallback
        {
            struct MixedSpec {
                const std::vector<uint8_t>& jpeg;
                DecodeOptions opt;
                bool expect_host_gpu;
                bool expect_device_gpu;
            };
            const MixedSpec specs[]{
                {tex1080, DecodeOptions::gpu_max_throughput(PixelFormat::RGB24).with_upsample(UpsampleMode::Box), true, true},
                {tex1080rst, DecodeOptions::gpu_max_throughput(PixelFormat::RGBA32)
                                 .with_scale(ScaleFactor::Scale1_2).with_upsample(UpsampleMode::Box), true, true},
                {tex1080, DecodeOptions::gpu_max_throughput(PixelFormat::NV12).with_upsample(UpsampleMode::Box), true, true},
                {prog, DecodeOptions::gpu_max_throughput(PixelFormat::RGB24).with_upsample(UpsampleMode::Box)
                           .with_backend(BackendId::HwNvJpeg), true, true},
                {prog, DecodeOptions::gpu_max_throughput(PixelFormat::RGB24).with_upsample(UpsampleMode::Box), false, true},
                {edges, DecodeOptions::gpu_max_throughput(PixelFormat::RGB24)
                            .with_idct(IdctMode::IFast).with_upsample(UpsampleMode::Box), false, false}
            };
            constexpr size_t N = sizeof(specs) / sizeof(specs[0]);
            std::vector<OutputLayout> lays(N);
            std::vector<std::vector<uint8_t>> refs(N), host_out(N);
            std::vector<BatchItem> hbatch(N);
            for (size_t i = 0; i < N; ++i) {
                ImageInfo minfo{};
                if (!sdec.probe_header(specs[i].jpeg, minfo).ok()) return false;
                lays[i] = compute_output_layout(minfo, specs[i].opt);
                auto rs = alloc_surface(lays[i], refs[i]);
                if (!sdec.decode(specs[i].jpeg, rs, specs[i].opt.with_backend(BackendId::Scalar)).ok())
                    return false;
                hbatch[i].src = specs[i].jpeg;
                hbatch[i].dst = alloc_surface(lays[i], host_out[i]);
                hbatch[i].opt = specs[i].opt;
            }
            sdec.set_route_policy(RoutePolicy::MinPower);
            sdec.decode_batch(hbatch);
            sdec.set_route_policy(RoutePolicy::Balanced);
            for (size_t i = 0; i < N; ++i) {
                const auto& r = hbatch[i].result;
                const int diff = measure_pixel_diff(host_out[i], refs[i]).max_lsb;
                if (!r.ok() || is_gpu_backend(r.actual_backend) != specs[i].expect_host_gpu || diff > 16) {
                    std::cerr << "FAIL mixed host batch item " << i << " code=" << int(r.code)
                              << " be=" << int(r.actual_backend) << " diff=" << diff << "\n";
                    return false;
                }
            }

            // Mixed Device batch (items 0..4; item 5 uses IFast which has no GPU backend)
            constexpr size_t DN = 5;
            std::vector<DeviceBatchItem> dbatch(DN);
            for (size_t i = 0; i < DN; ++i) {
                const uint64_t ptr = nv_sess->alloc_device(lays[i].total_bytes);
                if (!ptr) {
                    for (size_t j = 0; j < i; ++j) nv_sess->free_device(dbatch[j].dst.handle);
                    return false;
                }
                dbatch[i].src = specs[i].jpeg;
                dbatch[i].dst = DeviceSurface::from_cuda(ptr, lays[i]);
                dbatch[i].opt = specs[i].opt;
            }
            sdec.decode_batch_device(dbatch);
            bool db_ok = true;
            for (size_t i = 0; i < DN; ++i) {
                std::vector<uint8_t> rb(lays[i].total_bytes, kEdgeSentinel);
                const bool cp = dbatch[i].result.ok() &&
                    is_gpu_backend(dbatch[i].result.actual_backend) == specs[i].expect_device_gpu &&
                    nv_sess->copy_device_to_host(rb.data(), lays[i].total_bytes, dbatch[i].dst.handle,
                                                 lays[i].total_bytes, lays[i].total_bytes, 1);
                const int diff = measure_pixel_diff(rb, refs[i]).max_lsb;
                if (!cp || diff > 16) {
                    std::cerr << "FAIL mixed device batch item " << i << " code=" << int(dbatch[i].result.code)
                              << " be=" << int(dbatch[i].result.actual_backend) << " diff=" << diff << "\n";
                    db_ok = false;
                }
                nv_sess->free_device(dbatch[i].dst.handle);
            }
            if (!db_ok) return false;

            // Forced HwNvJpeg batch mixing baseline + progressive (requires_hybrid) items
            std::array<std::vector<uint8_t>, 3> fh_out, fh_ref;
            std::array<BatchItem, 3> fh_batch{};
            const std::array<const std::vector<uint8_t>*, 3> fh_src{&tex1080, &prog, &edges};
            for (size_t i = 0; i < 3; ++i) {
                ImageInfo minfo{};
                if (!sdec.probe_header(*fh_src[i], minfo).ok()) return false;
                const auto fopt = DecodeOptions::gpu_max_throughput(PixelFormat::RGB24)
                                      .with_upsample(UpsampleMode::Box).with_backend(BackendId::HwNvJpeg);
                const auto flay = compute_output_layout(minfo, fopt);
                auto rsurf = alloc_surface(flay, fh_ref[i]);
                if (!sdec.decode(*fh_src[i], rsurf, fopt.with_backend(BackendId::Scalar)).ok()) return false;
                fh_batch[i].src = *fh_src[i];
                fh_batch[i].dst = alloc_surface(flay, fh_out[i]);
                fh_batch[i].opt = fopt;
            }
            sdec.decode_batch(fh_batch);
            for (size_t i = 0; i < 3; ++i) {
                if (!fh_batch[i].result.ok() || fh_batch[i].result.actual_backend != BackendId::HwNvJpeg ||
                    measure_pixel_diff(fh_out[i], fh_ref[i]).max_lsb > 8) {
                    std::cerr << "FAIL forced HwNvJpeg mixed requires_hybrid batch item " << i
                              << " code=" << int(fh_batch[i].result.code) << "\n";
                    return false;
                }
            }

            // 7. Batched HwNvJpeg (Scale1_2, Scale1_4, Scale1_8, DecodeRegion Host & Device)
            for (ScaleFactor sc : {ScaleFactor::Scale1_2, ScaleFactor::Scale1_4, ScaleFactor::Scale1_8}) {
                std::array<std::vector<uint8_t>, 3> bout, bref;
                std::array<BatchItem, 3> hitems{};
                std::array<DeviceBatchItem, 3> ditems{};
                const std::array<const std::vector<uint8_t>*, 3> bsrcs{&edges, &tex1080, &tex1080rst};
                for (size_t i = 0; i < 3; ++i) {
                    ImageInfo minfo{};
                    if (!sdec.probe_header(*bsrcs[i], minfo).ok()) return false;
                    const auto bopt = DecodeOptions::gpu_max_throughput(PixelFormat::RGB24)
                                          .with_scale(sc).with_backend(BackendId::HwNvJpeg);
                    const auto blay = compute_output_layout(minfo, bopt);
                    auto rsurf = alloc_surface(blay, bref[i]);
                    if (!sdec.decode(*bsrcs[i], rsurf, bopt).ok()) return false;
                    hitems[i].src = *bsrcs[i];
                    hitems[i].dst = alloc_surface(blay, bout[i]);
                    hitems[i].opt = bopt;
                    const uint64_t ptr = nv_sess->alloc_device(blay.total_bytes);
                    if (!ptr) return false;
                    ditems[i].src = *bsrcs[i];
                    ditems[i].dst = DeviceSurface::from_cuda(ptr, blay);
                    ditems[i].opt = bopt;
                }
                sdec.decode_batch(hitems);
                sdec.decode_batch_device(ditems);
                for (size_t i = 0; i < 3; ++i) {
                    const size_t total = bout[i].size();
                    std::vector<uint8_t> drb(total, kEdgeSentinel);
                    const bool dcp = ditems[i].result.ok() &&
                        nv_sess->copy_device_to_host(drb.data(), total, ditems[i].dst.handle, total, total, 1);
                    nv_sess->free_device(ditems[i].dst.handle);
                    const int hdiff = measure_pixel_diff(bout[i], bref[i]).max_lsb;
                    const int ddiff = dcp ? measure_pixel_diff(drb, bref[i]).max_lsb : -1;
                    if (!hitems[i].result.ok() || hitems[i].result.actual_backend != BackendId::HwNvJpeg ||
                        hdiff > 2 || !ditems[i].result.ok() ||
                        ditems[i].result.actual_backend != BackendId::HwNvJpeg || !dcp || ddiff > 2) {
                        std::cerr << "FAIL HwNvJpeg batched scale=" << int(sc) << " item=" << i
                                  << " hcode=" << int(hitems[i].result.code)
                                  << " dcode=" << int(ditems[i].result.code)
                                  << " hdiff=" << hdiff << " ddiff=" << ddiff << "\n";
                        return false;
                    }
                }
            }

            // Batched HwNvJpeg DecodeRegion (Host + Device)
            {
                const DecodeRegion rois[3]{{16, 16, 128, 96}, {64, 32, 160, 120}, {32, 48, 96, 80}};
                const std::array<const std::vector<uint8_t>*, 3> rsrcs{&edges, &tex1080, &tex1080rst};
                std::array<std::vector<uint8_t>, 3> rout, rref_scalar, rref_hw;
                std::array<BatchItem, 3> hitems{};
                std::array<DeviceBatchItem, 3> ditems{};
                for (size_t i = 0; i < 3; ++i) {
                    ImageInfo minfo{};
                    if (!sdec.probe_header(*rsrcs[i], minfo).ok()) return false;
                    const auto ropt = DecodeOptions::gpu_max_throughput(PixelFormat::RGB24)
                                          .with_region(rois[i]).with_backend(BackendId::HwNvJpeg);
                    const auto rlay = compute_output_layout(minfo, ropt);
                    auto rs_sc = alloc_surface(rlay, rref_scalar[i]);
                    auto rs_hw = alloc_surface(rlay, rref_hw[i]);
                    if (!sdec.decode(*rsrcs[i], rs_sc,
                                     ropt.with_upsample(UpsampleMode::Box).with_backend(BackendId::Scalar)).ok() ||
                        !sdec.decode(*rsrcs[i], rs_hw, ropt).ok()) return false;
                    hitems[i].src = *rsrcs[i];
                    hitems[i].dst = alloc_surface(rlay, rout[i]);
                    hitems[i].opt = ropt;
                    const uint64_t ptr = nv_sess->alloc_device(rlay.total_bytes);
                    if (!ptr) return false;
                    ditems[i].src = *rsrcs[i];
                    ditems[i].dst = DeviceSurface::from_cuda(ptr, rlay);
                    ditems[i].opt = ropt;
                }
                sdec.decode_batch(hitems);
                sdec.decode_batch_device(ditems);
                for (size_t i = 0; i < 3; ++i) {
                    const size_t total = rout[i].size();
                    std::vector<uint8_t> drb(total, kEdgeSentinel);
                    const bool dcp = ditems[i].result.ok() &&
                        nv_sess->copy_device_to_host(drb.data(), total, ditems[i].dst.handle, total, total, 1);
                    nv_sess->free_device(ditems[i].dst.handle);
                    const int hw_hdiff = measure_pixel_diff(rout[i], rref_hw[i]).max_lsb;
                    const int hw_ddiff = dcp ? measure_pixel_diff(drb, rref_hw[i]).max_lsb : -1;
                    const int sc_hdiff = measure_pixel_diff(rout[i], rref_scalar[i]).max_lsb;
                    if (!hitems[i].result.ok() || hitems[i].result.actual_backend != BackendId::HwNvJpeg ||
                        !ditems[i].result.ok() || ditems[i].result.actual_backend != BackendId::HwNvJpeg || !dcp ||
                        hw_hdiff > 2 || hw_ddiff > 2 || sc_hdiff > 8) {
                        std::cerr << "FAIL HwNvJpeg batched ROI item=" << i
                                  << " hcode=" << int(hitems[i].result.code)
                                  << " dcode=" << int(ditems[i].result.code)
                                  << " hw_hdiff=" << hw_hdiff << " hw_ddiff=" << hw_ddiff
                                  << " sc_hdiff=" << sc_hdiff << "\n";
                        return false;
                    }
                }
            }

            // 8. HwNvJpeg CMYK support (Cmyk+Adobe within <=2 LSB; Ycck declined cleanly to Auto fallback)
            for (const char* name : {"wave_b/cmyk_seq.jpg", "wave_b/ycck_seq.jpg", "wave_b/cmyk.jpg", "wave_b/ycck.jpg"}) {
                const auto cj = load_corpus_file(corpus_dir, name);
                ImageInfo cinfo{};
                if (!sdec.probe_header(cj, cinfo).ok()) return false;
                const bool expect_nv = (cinfo.color_space == ColorSpace::Cmyk && cinfo.has_adobe_app14);
                for (PixelFormat fmt : {PixelFormat::RGB24, PixelFormat::BGR24, PixelFormat::Gray8}) {
                    const auto copt = DecodeOptions::gpu_max_throughput(fmt).with_backend(BackendId::HwNvJpeg);
                    const auto clay = compute_output_layout(cinfo, copt);
                    std::vector<uint8_t> cref, cout, aout;
                    auto rsurf = alloc_surface(clay, cref);
                    auto osurf = alloc_surface(clay, cout);
                    auto asurf = alloc_surface(clay, aout);
                    if (!sdec.decode(cj, rsurf, copt.with_backend(BackendId::Scalar)).ok()) return false;
                    const auto cres = sdec.decode(cj, osurf, copt);
                    const auto ares = sdec.decode(cj, asurf, copt.with_backend(BackendId::Auto));
                    if (expect_nv) {
                        if (!cres.ok() || cres.actual_backend != BackendId::HwNvJpeg ||
                            measure_pixel_diff(cout, cref).max_lsb > 2 || !ares.ok()) {
                            std::cerr << "FAIL HwNvJpeg CMYK " << name << " fmt=" << int(fmt)
                                      << " code=" << int(cres.code) << "\n";
                            return false;
                        }
                    } else {
                        if (cres.code != ErrorCode::UnsupportedFeature || !ares.ok() ||
                            ares.actual_backend == BackendId::HwNvJpeg ||
                            measure_pixel_diff(aout, cref).max_lsb > 1) {
                            std::cerr << "FAIL HwNvJpeg YCCK decline / Auto fallback " << name
                                      << " fmt=" << int(fmt) << " ccode=" << int(cres.code)
                                      << " acode=" << int(ares.code) << "\n";
                            return false;
                        }
                    }
                }
            }

            // 9. Batched Auto NVJPG -> CUDA-SM chaining (Host & Device, MinPower, RGBA32/BGRA32/NV12/NV21)
            if (cc_sess && cc_sess->is_available()) {
                const std::array<const std::vector<uint8_t>*, 3> bsrcs{&edges, &tex1080, &flat_gray};
                sdec.set_route_policy(RoutePolicy::MinPower);
                for (PixelFormat cfmt : {PixelFormat::RGBA32, PixelFormat::BGRA32, PixelFormat::NV12, PixelFormat::NV21}) {
                    std::array<OutputLayout, 3> clays{};
                    std::array<std::vector<uint8_t>, 3> crefs, chost_out;
                    std::array<BatchItem, 3> chbatch{};
                    std::array<DeviceBatchItem, 3> cdbatch{};
                    for (size_t i = 0; i < 3; ++i) {
                        ImageInfo cinfo{};
                        if (!sdec.probe_header(*bsrcs[i], cinfo).ok()) return false;
                        const auto copt = DecodeOptions::gpu_max_throughput(cfmt);
                        clays[i] = compute_output_layout(cinfo, copt);
                        auto rsurf = alloc_surface(clays[i], crefs[i]);
                        if (!sdec.decode(*bsrcs[i], rsurf, copt.with_backend(BackendId::Scalar)).ok()) return false;
                        chbatch[i].src = *bsrcs[i];
                        chbatch[i].dst = alloc_surface(clays[i], chost_out[i]);
                        chbatch[i].opt = copt;
                        const uint64_t dptr = nv_sess->alloc_device(clays[i].total_bytes);
                        if (!dptr) return false;
                        cdbatch[i].src = *bsrcs[i];
                        cdbatch[i].dst = DeviceSurface::from_cuda(dptr, clays[i]);
                        cdbatch[i].opt = copt;
                    }
                    sdec.decode_batch(chbatch);
                    sdec.decode_batch_device(cdbatch);
                    for (size_t i = 0; i < 3; ++i) {
                        std::vector<uint8_t> drb(clays[i].total_bytes, kEdgeSentinel);
                        const bool dcp = cdbatch[i].result.ok() &&
                            nv_sess->copy_device_to_host(drb.data(), clays[i].total_bytes, cdbatch[i].dst.handle,
                                                         clays[i].total_bytes, clays[i].total_bytes, 1);
                        nv_sess->free_device(cdbatch[i].dst.handle);
                        const int hdiff = measure_pixel_diff(chost_out[i], crefs[i]).max_lsb;
                        const int ddiff = dcp ? measure_pixel_diff(drb, crefs[i]).max_lsb : -1;
                        if (!chbatch[i].result.ok() || chbatch[i].result.actual_backend != BackendId::HwNvJpeg ||
                            !cdbatch[i].result.ok() || cdbatch[i].result.actual_backend != BackendId::HwNvJpeg ||
                            !dcp || hdiff > 16 || ddiff > 16) {
                            std::cerr << "FAIL batched NVJPG->CUDA chain fmt=" << int(cfmt) << " item=" << i
                                      << " hcode=" << int(chbatch[i].result.code) << " hbe=" << int(chbatch[i].result.actual_backend)
                                      << " dcode=" << int(cdbatch[i].result.code) << " dbe=" << int(cdbatch[i].result.actual_backend)
                                      << " hdiff=" << hdiff << " ddiff=" << ddiff << "\n";
                            sdec.set_route_policy(RoutePolicy::Balanced);
                            return false;
                        }
                    }
                }
                sdec.set_route_policy(RoutePolicy::Balanced);
            }
        }

        sess.close();
        if (alloc.live_count() != 0 || alloc.live_bytes() != 0) {
            std::cerr << "FAIL HW/CUDA routing test host memory leak\n";
            return false;
        }
        std::cout << "[Test] HW Routing/Scale/ROI/Hybrid/Chain/MixedBatch: PASS "
                  << "(scale_diff=" << worst_scale_diff << " roi_diff=" << worst_roi_diff
                  << " hybrid_diff=" << worst_hybrid_diff << " chain_diff=" << worst_chain_diff << " LSB, 0 host leaks)\n";
    }
    return true;
}

} // namespace litejpeg::correctness
