#include "bench_common.hpp"

#include "../tests/support/io.hpp"

#include "../tests/support/turbojpeg_api.hpp"
#include "litejpeg/cuda_compute_backend.hpp"
#include "litejpeg/nvjpeg_backend.hpp"
#include "litejpeg/vulkan_compute_backend.hpp"

#include <iomanip>
#include <iostream>
#include <memory>
#include <thread>

namespace fs = std::filesystem;

namespace litejpeg::bench {

namespace {

using test_support::load_corpus_file;

template<class Backend>
double gpu_device_batch_ms(Backend& backend, const std::vector<uint8_t>& jpg,
                           const litejpeg::ImageInfo& info, uint32_t frames,
                           PixelFormat format = PixelFormat::RGB24, uint64_t* cycles = nullptr) {
    using namespace litejpeg;
    const uint32_t pitch = format == PixelFormat::RGB24 ? info.width * 3u : 0;
    size_t bytes = static_cast<size_t>(pitch) * info.height;
    if (format == PixelFormat::PlanarYCbCr8) {
        for (size_t c = 0; c < 3; ++c) {
            const auto& comp = info.components[c];
            bytes += static_cast<size_t>(comp.comp_width) * comp.comp_height;
        }
    }
    std::vector<std::span<const uint8_t>> srcs(frames, jpg);
    std::vector<DeviceSurface> dsts(frames);
    std::vector<DecodeResult> results(frames);
    DecodeOptions opt{};
    opt.format = format;
    opt.force_backend = backend.id();
    opt.upsample = UpsampleMode::Fancy;
    const auto handle_type = backend.id() == BackendId::VulkanCompute ? DeviceHandleType::VulkanBuffer
                                                                      : DeviceHandleType::CudaDevicePtr;
    for (auto& dst : dsts) {
        dst = {handle_type, backend.alloc_device(bytes), 0,
               info.width, info.height, pitch, format};
        if (!dst.handle) break;
    }
    double ms = -1.0;
    if (dsts.back().handle) {
        ms = median_batch_ms([&] {
            return backend.decode_batch_device(srcs, dsts, opt, results) &&
                   ((opt.force_backend != BackendId::CudaCompute &&
                     opt.force_backend != BackendId::VulkanCompute) || backend.synchronize()) &&
                   std::all_of(results.begin(), results.end(), [&](const DecodeResult& r) {
                       return r.ok() && r.actual_backend == opt.force_backend;
                   });
        }, cycles);
    }
    for (const auto& dst : dsts) backend.free_device(dst.handle);
    return ms;
}

template<class Backend>
double gpu_pinned_batch_ms(Backend& gpu, std::vector<litejpeg::BatchItem> items,
                           uint64_t* cycles = nullptr) {
    using namespace litejpeg;
    size_t bytes = 0;
    for (const auto& item : items) {
        for (size_t c = 0; c < item.dst.num_planes; ++c) bytes += item.dst.planes[c].size_bytes;
    }
    auto release = [&](uint8_t* ptr) { gpu.free_pinned_host(ptr); };
    std::unique_ptr<uint8_t, decltype(release)> pool(static_cast<uint8_t*>(gpu.alloc_pinned_host(bytes)), release);
    if (!pool) return -1.0;
    auto* next = pool.get();
    const BackendId target_id = gpu.id();
    for (auto& item : items) {
        item.opt.force_backend = target_id;
        item.opt.upsample = UpsampleMode::Fancy;
        for (size_t c = 0; c < item.dst.num_planes; ++c) {
            auto& plane = item.dst.planes[c];
            plane.data = next;
            next += plane.size_bytes;
        }
    }
    Decoder dec;
    if (!dec.register_backend(&gpu)) return -1.0;
    return median_batch_ms([&] {
        dec.decode_batch(items);
        return std::all_of(items.begin(), items.end(), [target_id](const BatchItem& item) {
            return item.result.ok() && item.result.actual_backend == target_id;
        });
    }, cycles);
}

} // namespace

bool bench_gpu(const fs::path& corpus_dir) {
    using namespace litejpeg;
    {
        const auto& caps = probe_device_capabilities();
        NvJpegBackend nv;
        const auto rt = nv.runtime_info();
        std::cout << "[GPU] " << (caps.primary_gpu_name[0] ? caps.primary_gpu_name : "unknown GPU")
                  << " cuda=" << caps.has_cuda_runtime << " nvJPEG=" << caps.has_nvjpeg_runtime
                  << " vulkan=" << caps.has_vulkan_runtime
                  << " active_mode=" << nv_mode_name(rt.active_mode) << " hw_engines=" << rt.hw_engines
                  << " hw_cores_per_engine=" << rt.hw_cores_per_engine << "\n";
        if (!nv.is_available()) {
            std::cout << "[GPU] nvJPEG SKIP (runtime unavailable)\n";
            if (!CudaComputeBackend{}.is_available() && !VulkanComputeBackend{}.is_available()) return true;
        }
        nv.close();
    }
    const uint32_t threads = std::clamp(std::thread::hardware_concurrency(), 1u, 32u);
    ThreadPoolExecutor pool(threads);
    const std::string suffix = "-" + std::to_string(pool.max_concurrency()) + "T";
    struct Input { const char* name; uint32_t frames; };
    constexpr Input inputs[] = {{"texture_1080p_q85_420.jpg", 64}, {"texture_4k_q85_420.jpg", 32}};
    for (const auto& [name, frames] : inputs) {
        Decoder cpu(nullptr, {}, &pool);
        const auto jpg = load_corpus_file(corpus_dir, name);
        ImageInfo info{};
        if (!cpu.probe_header(jpg, info).ok()) {
            std::cerr << "GPU benchmark could not read " << name << "\n";
            return false;
        }
        const uint32_t pitch = info.width * 3u;
        std::vector<std::vector<uint8_t>> pixels(frames);
        std::vector<BatchItem> items(frames);
        for (uint32_t i = 0; i < frames; ++i) {
            pixels[i].resize(static_cast<size_t>(pitch) * info.height);
            items[i].src = jpg;
            items[i].dst = HostSurface::from_packed(pixels[i].data(), pixels[i].size(),
                info.width, info.height, pitch, PixelFormat::RGB24);
        }
        const double lite_ms = median_batch_ms([&] {
            cpu.decode_batch(items);
            return std::all_of(items.begin(), items.end(), [](const BatchItem& item) { return item.result.ok(); });
        });
        const double turbo_ms = turbo_batch_ms(pool, name, jpg, info, items, static_cast<int>(pitch), TJPF_RGB, false);
        if (lite_ms <= 0.0 || turbo_ms <= 0.0) {
            std::cerr << "CPU baseline failed for " << name << " (Lite=" << lite_ms << ", Turbo=" << turbo_ms << ")\n";
            return false;
        }
        std::cout << "\n" << name << " | " << frames << " RGB24 frames\n"
                  << "Backend | MP/s | ms/batch | vs Turbo" << suffix << " | vs Lite-CPU" << suffix << "\n";
        const double work = static_cast<double>(info.width) * info.height * frames / 1000.0;
        auto print = [&](const std::string& label, double ms) {
            print_gpu_row(label, work, ms, turbo_ms, lite_ms);
        };
        print("Turbo" + suffix, turbo_ms);
        const auto backend = items.front().result.actual_backend;
        print("Lite-CPU" + suffix + " (" + backend_name(backend) + ")", lite_ms);
        for (auto& item : items) item.opt.force_backend = BackendId::HwNvJpeg;
        for (const auto mode : {NvJpegMode::Hardware, NvJpegMode::GpuHybrid}) {
            NvJpegBackend nv(NvJpegConfig{mode, 8, 0});
            const std::string label = nv_mode_name(mode);
            if (!nv.is_available()) {
                std::cout << label << " | SKIP (mode unavailable)\n";
                continue;
            }
            const double device_ms = gpu_device_batch_ms(nv, jpg, info, frames);
            Decoder dec;
            if (device_ms <= 0.0 || !dec.register_backend(&nv)) {
                std::cerr << label << " device batch or registration failed for " << name << "\n";
                return false;
            }
            print(label + " VRAM-only", device_ms);
            const double host_ms = median_batch_ms([&] {
                dec.decode_batch(items);
                return std::all_of(items.begin(), items.end(), [](const BatchItem& item) {
                    return item.result.ok() && item.result.actual_backend == BackendId::HwNvJpeg;
                });
            });
            dec.close();
            nv.close();
            if (host_ms <= 0.0) {
                std::cerr << label << " host readback failed for " << name << "\n";
                return false;
            }
            print(label + " host readback", host_ms);
        }
        CudaComputeBackend cc;
        if (cc.is_available()) {
            const double device_ms = gpu_device_batch_ms(cc, jpg, info, frames);
            const double pinned_ms = gpu_pinned_batch_ms(cc, items);
            if (device_ms <= 0.0 || pinned_ms <= 0.0) {
                std::cerr << "CUDA-SM benchmark failed for " << name << "\n";
                return false;
            }
            print("CUDA-SM PTX (Device VRAM)", device_ms);
            print("CUDA-SM PTX (Host Pinned)", pinned_ms);
        }
        cc.close();
        VulkanComputeBackend vk;
        if (vk.is_available()) {
            const double device_ms = gpu_device_batch_ms(vk, jpg, info, frames);
            const double host_ms = gpu_pinned_batch_ms(vk, items);
            if (device_ms <= 0.0 || host_ms <= 0.0) {
                std::cerr << "VulkanCompute benchmark failed for " << name << "\n";
                return false;
            }
            print("Vulkan Compute (Device VRAM)", device_ms);
            print("Vulkan Compute (Host Readback)", host_ms);
        }
        vk.close();
    }
    return true;
}

bool bench_efficiency(const fs::path& corpus_dir) {
    using namespace litejpeg;
    const bool compute_available = CudaComputeBackend{}.is_available();
    bool available;
    {
        NvJpegBackend probe;
        available = probe.is_available();
        const auto& caps = probe_device_capabilities();
        std::cout << "[GPU] " << (caps.primary_gpu_name[0] ? caps.primary_gpu_name : "unknown GPU")
                  << " cuda=" << caps.has_cuda_runtime << " nvJPEG=" << caps.has_nvjpeg_runtime
                  << " active_mode=" << nv_mode_name(probe.runtime_info().active_mode) << "\n";
    }
    std::cout << "[Efficiency] CPU, nvJPEG and CUDA-SM comparison "
                 "(wall ms, MP/s, host CPU Mcycles/batch, CPU cyc/px)\n";
    print_cycle_estimate_note();
    if (!available) std::cout << "[GPU] nvJPEG SKIP (runtime unavailable)\n";
    if (!compute_available) std::cout << "[GPU] CUDA-SM SKIP (driver runtime unavailable)\n";

    ThreadPoolExecutor pool(std::clamp(std::thread::hardware_concurrency(), 1u, 32u));
    struct Input { const char* name; uint32_t frames; bool restart; };
    constexpr Input inputs[] = {{"texture_1080p_q85_420.jpg", 64, false}, {"texture_4k_q85_420.jpg", 32, false},
        {"texture_1080p_q85_420_rst_row.jpg", 64, true}, {"texture_4k_q85_420_rst_row.jpg", 32, true}};
    for (const auto& [name, frames, restart] : inputs) {
        if (restart && !compute_available) continue;
        Decoder single(nullptr, {}, inline_executor());
        Decoder multi(nullptr, {}, &pool);
        const auto jpg = load_corpus_file(corpus_dir, name);
        ImageInfo info{};
        if (!single.probe_header(jpg, info).ok() || info.num_components != 3) {
            std::cerr << "Efficiency benchmark could not read color JPEG " << name << "\n";
            return false;
        }
        const uint32_t pitch = info.width * 3u;
        std::vector<std::vector<uint8_t>> pixels(frames);
        std::vector<BatchItem> items(frames);
        auto set_outputs = [&](PixelFormat format) {
            for (size_t i = 0; i < frames; ++i) {
                items[i].src = jpg;
                items[i].opt.format = format;
                items[i].dst = make_host_output(info, format, pixels[i]);
            }
        };
        set_outputs(PixelFormat::RGB24);
        const double total_pixels = static_cast<double>(info.width) * info.height * frames;
        uint64_t baseline_cycles = 0;
        auto report = [&](const std::string& label, double ms, uint64_t cycles) {
            return print_efficiency_row(name, label, total_pixels, ms, cycles, baseline_cycles);
        };
        std::cout << "\n" << name << " | " << frames << " frames\n" << std::left << std::setw(52)
                  << "Mode" << std::right << " |     MP/s | ms/batch |  CPU Mcyc | CPU cyc/px | vs Lite-1T CPU\n";
        auto host_ms = [&](Decoder& decoder, uint64_t& cycles) {
            return median_batch_ms([&] {
                decoder.decode_batch(items);
                return std::all_of(items.begin(), items.end(), [](const BatchItem& item) {
                    return item.result.ok() && (item.opt.force_backend != BackendId::HwNvJpeg ||
                                                item.result.actual_backend == BackendId::HwNvJpeg);
                });
            }, &cycles);
        };
        auto lite_label = [&](uint32_t threads) {
            const auto id = items.front().result.actual_backend;
            const char* isa = backend_name(id);
            const bool planar = items.front().opt.format == PixelFormat::PlanarYCbCr8;
            return "Lite-CPU-" + std::to_string(threads) + "T (" + isa +
                   (planar ? ", PlanarYCbCr8, 0-LSB)" : ", 0-LSB)");
        };
        const double baseline_ms = host_ms(single, baseline_cycles);
        if (!report(lite_label(1), baseline_ms, baseline_cycles)) return false;
        if (!restart) {
            for (IExecutor* executor : {inline_executor(), static_cast<IExecutor*>(&pool)}) {
                uint64_t cycles = 0;
                const double ms = turbo_batch_ms(*executor, name, jpg, info, items, static_cast<int>(pitch),
                                                 TJPF_RGB, false, &cycles);
                const auto label = "Turbo-" + std::to_string(executor->max_concurrency()) + "T (RGB24 Fancy)";
                if (!report(label, ms, cycles)) return false;
            }
        }
        uint64_t cycles = 0;
        const double multi_ms = host_ms(multi, cycles);
        if (!report(lite_label(pool.max_concurrency()), multi_ms, cycles)) return false;

        set_outputs(PixelFormat::PlanarYCbCr8);
        if (!restart) {
            const double planar_single_ms = host_ms(single, cycles);
            if (!report(lite_label(1), planar_single_ms, cycles)) return false;
        }
        const double planar_multi_ms = host_ms(multi, cycles);
        if (!report(lite_label(pool.max_concurrency()), planar_multi_ms, cycles)) return false;

        if (compute_available) {
            CudaComputeBackend cc(CudaComputeConfig{0, true});
            for (const auto format : {PixelFormat::RGB24, PixelFormat::PlanarYCbCr8}) {
                const std::string label = format == PixelFormat::RGB24 ? "CUDA-SM PTX RGB24 Fancy" : "CUDA-SM PTX YUV";
                const double device_ms = gpu_device_batch_ms(cc, jpg, info, frames, format, &cycles);
                if (!report(label + " (VRAM-only)", device_ms, cycles)) return false;
                set_outputs(format);
                const double pinned_ms = gpu_pinned_batch_ms(cc, items, &cycles);
                if (!report(label + " (Pinned Host)", pinned_ms, cycles)) return false;
            }
            cc.close();
        }
        if (!available || restart) continue;
        set_outputs(PixelFormat::RGB24);
        constexpr NvJpegConfig configs[] = {{NvJpegMode::Hardware, 8, 0, false, 1, 0},
                                            {NvJpegMode::Hardware, 1, 0, true, 6, 2}};
        for (const auto& config : configs) {
            NvJpegBackend nv(config);
            const std::string label = config.blocking_sync ? "nvJPEG HW Ring(6x2) Blocking " : "nvJPEG HW Spin Full ";
            if (!nv.is_available()) {
                std::cout << label << "| SKIP (hardware mode unavailable)\n";
                continue;
            }
            Decoder gpu;
            if (!gpu.register_backend(&nv)) {
                std::cerr << "Efficiency benchmark could not register " << label << "\n";
                return false;
            }
            for (auto format : {PixelFormat::RGB24, PixelFormat::PlanarYCbCr8}) {
                const bool planar = format == PixelFormat::PlanarYCbCr8;
                if (planar && !config.blocking_sync) continue;
                const auto mode = label + (planar ? "YUV" : "RGB24");
                const double device_ms = gpu_device_batch_ms(nv, jpg, info, frames, format, &cycles);
                if (!report(mode + " (VRAM-only)", device_ms, cycles)) return false;
                if (!config.blocking_sync) continue;
                set_outputs(format);
                for (auto& item : items) item.opt.force_backend = BackendId::HwNvJpeg;
                const double readback_ms = host_ms(gpu, cycles);
                if (!report(mode + " (Host readback)", readback_ms, cycles)) return false;

                const size_t total_batch_bytes = pixels.front().size() * frames;
                void* pinned_pool = nv.alloc_pinned_host(total_batch_bytes);
                if (!pinned_pool) {
                    std::cerr << "Pinned allocation failed for " << mode << " (" << total_batch_bytes << " bytes)\n";
                    return false;
                }
                auto* next = static_cast<uint8_t*>(pinned_pool);
                for (auto& item : items) {
                    for (size_t c = 0; c < item.dst.num_planes; ++c) {
                        auto& plane = item.dst.planes[c];
                        plane.data = next;
                        next += plane.size_bytes;
                    }
                }
                auto release = [&](void* ptr) { nv.free_pinned_host(ptr); };
                std::unique_ptr<void, decltype(release)> pinned(pinned_pool, release);
                const double pinned_ms = host_ms(gpu, cycles);
                if (!report(mode + " (Pinned Host)", pinned_ms, cycles)) return false;

                const std::span<BatchItem> batch(items);
                const auto half = batch.size() / 2;
                const double async_ms = median_batch_ms([&] {
                    if (!nv.submit_batch_host_async(batch.first(half))) return false;
                    const bool submitted = nv.submit_batch_host_async(batch.subspan(half));
                    const bool first = nv.wait_batch_host_async();
                    const bool second = submitted && nv.wait_batch_host_async();
                    return first && second && std::all_of(items.begin(), items.end(), [](const BatchItem& item) {
                        return item.result.ok() && item.result.actual_backend == BackendId::HwNvJpeg;
                    });
                }, &cycles);
                if (!report(mode + " (Async 2-Bank Pinned)", async_ms, cycles)) return false;

                std::vector<std::vector<uint8_t>> sources(frames, jpg);
                for (size_t i = 0; i < items.size(); ++i) items[i].src = sources[i];
                const double distinct_ms = host_ms(gpu, cycles);
                if (!report(mode + " (Distinct Pinned)", distinct_ms, cycles)) return false;

                if (!planar && nv.runtime_info().hw_engine_active) {
                    Decoder hybrid(nullptr, {}, &pool);
                    if (!hybrid.register_backend(&nv)) return false;
                    hybrid.set_route_policy(RoutePolicy::MaxThroughput);
                    for (auto& item : items) {
                        item.src = jpg;
                        item.opt.force_backend = BackendId::Auto;
                        item.opt.strict_bit_exact_mode = false;
                    }
                    const double hybrid_ms = host_ms(hybrid, cycles);
                    hybrid.close();
                    if (!report("Hybrid MaxThroughput (CPU + NVJPG)", hybrid_ms, cycles)) return false;
                }
                set_outputs(format);
            }
            gpu.close();
            nv.close();
        }
    }
    return true;
}

} // namespace litejpeg::bench
