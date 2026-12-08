#include "bench_common.hpp"

#include "../tests/support/surface_helpers.hpp"
#include "../tests/support/turbojpeg_api.hpp"
#include "litejpeg/nvjpeg_backend.hpp"

#include <atomic>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#if defined(_MSC_VER)
#include <Windows.h>
#else
#include <windows.h>
#endif
#else
#include <time.h>
#endif

namespace litejpeg::bench {

#if defined(_WIN32)
void pin_bench_thread(uint64_t mask) {
    SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(mask));
}

std::string bench_executable_path() {
    char path[MAX_PATH]{};
    GetModuleFileNameA(nullptr, path, MAX_PATH);
    return path;
}
#endif

litejpeg::BackendId best_cpu_backend(const std::vector<uint8_t>& sample_jpeg) {
    using namespace litejpeg;
    Decoder probe;
    DecodeOptions opt{};
    ScratchRequirement req{};
    for (const auto id : {BackendId::Avx512, BackendId::Avx2, BackendId::Neon, BackendId::Scalar}) {
        opt.force_backend = id;
        if (probe.query_required_scratch(sample_jpeg, opt, req).ok()) return id;
    }
    return BackendId::Scalar;
}

const char* backend_name(litejpeg::BackendId id) {
    using litejpeg::BackendId;
    if (id == BackendId::Avx512) return "AVX-512";
    if (id == BackendId::Avx2) return "AVX2";
    if (id == BackendId::Sse41) return "SSE4.1";
    if (id == BackendId::Neon) return "NEON";
    if (id == BackendId::Scalar) return "Scalar";
    if (id == BackendId::CudaCompute) return "CUDA-SM";
    return "unknown";
}

const char* nv_mode_name(litejpeg::NvJpegMode mode) {
    switch (mode) {
        case litejpeg::NvJpegMode::Auto: return "Auto";
        case litejpeg::NvJpegMode::Hardware: return "Hardware";
        case litejpeg::NvJpegMode::GpuHybrid: return "GpuHybrid";
        case litejpeg::NvJpegMode::Hybrid: return "Hybrid";
    }
    return "unknown";
}

litejpeg::HostSurface make_host_output(const litejpeg::ImageInfo& info, PixelFormat format,
                                       std::vector<uint8_t>& pixels) {
    using litejpeg::HostSurface;
    if (format != PixelFormat::PlanarYCbCr8) {
        const size_t stride = static_cast<size_t>(info.scaled_width) * (format == PixelFormat::RGB24 ? 3u : 4u);
        pixels.resize(stride * info.scaled_height);
        return HostSurface::from_packed(pixels.data(), pixels.size(), info.scaled_width, info.scaled_height, stride, format);
    }
    return test_support::make_planar_surface(info, pixels, 0, std::nullopt);
}

double bench_turbo(const std::vector<uint8_t>& jpg, int iters, int& out_w, int& out_h,
                   const BenchMode& mode) {
    tjhandle tj = tj3Init(TJINIT_DECOMPRESS);
    if (!tj) return -1.0;

    int w = 0, h = 0;
    if (tj3DecompressHeader(tj, jpg.data(), jpg.size()) != 0 ||
        tj3Set(tj, TJPARAM_FASTDCT, 0) != 0 ||
        tj3Set(tj, TJPARAM_FASTUPSAMPLE, mode.upsample == UpsampleMode::Box) != 0) {
        tj3Destroy(tj);
        return -1.0;
    }
    w = tj3Get(tj, TJPARAM_JPEGWIDTH);
    h = tj3Get(tj, TJPARAM_JPEGHEIGHT);
    if (mode.scale_num != 8) {
        const tjscalingfactor factor{1, 8 / mode.scale_num};
        if (tj3SetScalingFactor(tj, factor) != 0) {
            tj3Destroy(tj);
            return -1.0;
        }
        w = TJSCALED(w, factor);
        h = TJSCALED(h, factor);
    }
    out_w = w;
    out_h = h;

    const bool planar = mode.format == PixelFormat::PlanarYCbCr8;
    const int turbo_format = mode.format == PixelFormat::RGB24 ? TJPF_RGB : TJPF_RGBA;
    const int stride = planar ? 0 : w * tjPixelSize[turbo_format];
    std::vector<uint8_t> dst(static_cast<size_t>(stride) * static_cast<size_t>(h));
    std::vector<uint8_t> planes[3];
    unsigned char* ptrs[3]{};
    if (planar) {
        const int subsamp = tj3Get(tj, TJPARAM_SUBSAMP);
        for (int c = 0; c < 3; ++c) {
            const size_t bytes = tj3YUVPlaneSize(c, w, 0, h, subsamp);
            if (!bytes) {
                tj3Destroy(tj);
                return -1.0;
            }
            planes[c].resize(bytes);
            ptrs[c] = planes[c].data();
        }
    }
    auto decompress = [&] {
        return planar ? tj3DecompressToYUVPlanes8(tj, jpg.data(), jpg.size(), ptrs, nullptr) :
                        tj3Decompress8(tj, jpg.data(), jpg.size(), dst.data(), stride, turbo_format);
    };
    for (int i = 0; i < 3; ++i) {
        if (decompress() != 0) {
            tj3Destroy(tj);
            return -1.0;
        }
    }

    const double ms = median_decode_ms(iters, [&] { return decompress() == 0; });
    tj3Destroy(tj);
    return ms;
}

uint64_t cpu_cycles_now() {
#if defined(_WIN32)
    ULONG64 cycles = 0;
    return QueryProcessCycleTime(GetCurrentProcess(), &cycles) ? cycles : 0;
#else
    timespec ts{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0) return 0;
    const uint64_t ns = static_cast<uint64_t>(ts.tv_sec) * 1000000000u + static_cast<uint64_t>(ts.tv_nsec);
    return ns * 4u; // Nominal 4 GHz estimate from process CPU time.
#endif
}

void print_cycle_estimate_note() {
#if !defined(_WIN32)
    std::cout << "Host cycles estimated from process CPU time at 4 GHz.\n";
#endif
}

bool print_fast_result(const char* name, const char* mode, uint32_t threads, uint32_t frames,
                       double megapixels, double turbo_ms, double lite_ms) {
    if (turbo_ms <= 0.0 || lite_ms <= 0.0) {
        std::cerr << (turbo_ms <= 0.0 ? "Turbo" : "Lite") << " decode failed for " << name
                  << " (" << mode << ", " << threads << "T)\n";
        return false;
    }
    const double work = megapixels * frames * 1000.0;
    std::cout << name << " | " << mode << " | " << threads << "T, " << frames << " frame(s)"
              << std::fixed << std::setprecision(1) << " | Turbo=" << work / turbo_ms
              << " MP/s | Lite=" << work / lite_ms << " MP/s | Speedup="
              << std::setprecision(2) << turbo_ms / lite_ms << "x\n";
    return true;
}

void print_gpu_row(std::string_view label, double work, double ms, double turbo_ms, double lite_ms) {
    std::cout << label << std::fixed << std::setprecision(1) << " | " << work / ms
              << std::setprecision(2) << " | " << ms << " | " << turbo_ms / ms
              << "x | " << lite_ms / ms << "x\n";
}

bool print_efficiency_row(const char* name, std::string_view label, double total_pixels, double ms,
                          uint64_t cycles, uint64_t baseline_cycles) {
    if (ms <= 0 || !cycles || !baseline_cycles) {
        std::cerr << "Efficiency measurement failed for " << name << " (" << label << ")\n";
        return false;
    }
    const double cpu = static_cast<double>(cycles);
    std::cout << std::left << std::setw(52) << label << std::right << std::fixed
              << std::setprecision(1) << " | " << std::setw(8) << total_pixels / (1000.0 * ms)
              << std::setprecision(2) << " | " << std::setw(8) << ms
              << " | " << std::setw(9) << cpu / 1e6 << " | " << std::setw(10) << cpu / total_pixels
              << " | " << static_cast<double>(baseline_cycles) / cpu << "x\n";
    return true;
}

void print_traffic_row(const char* domain, const char* mode, double total_px, double mpix_total,
                       double ms, double bytes_out, uint64_t cycles) {
    if (ms <= 0) {
        std::cout << std::left << std::setw(12) << domain << " | " << std::setw(44) << mode
                  << " | FAIL\n";
        return;
    }
    const double mps = mpix_total * 1000.0 / ms;
    const double gbs = bytes_out / (ms * 1e6);
    std::cout << std::left << std::setw(12) << domain << " | " << std::setw(44) << mode
              << std::right << std::fixed << std::setprecision(1) << " | " << std::setw(8) << mps
              << std::setprecision(2) << " | " << std::setw(8) << ms
              << " | " << std::setw(7) << gbs
              << " | " << std::setw(10) << (static_cast<double>(cycles) / total_px) << "\n";
}

double turbo_batch_ms(litejpeg::IExecutor& pool, const char* name,
                      const std::vector<uint8_t>& jpg, const litejpeg::ImageInfo& info,
                      const std::vector<litejpeg::BatchItem>& items, int stride,
                      int format, bool fast_upsample, uint64_t* cycles) {
    using TurboHandle = std::unique_ptr<void, decltype(&tj3Destroy)>;
    std::vector<TurboHandle> handles;
    for (uint32_t i = 0; i < pool.max_concurrency(); ++i) {
        tjhandle tj = handles.emplace_back(tj3Init(TJINIT_DECOMPRESS), &tj3Destroy).get();
        if (!tj || tj3DecompressHeader(tj, jpg.data(), jpg.size()) != 0 ||
            tj3Get(tj, TJPARAM_JPEGWIDTH) != static_cast<int>(info.width) ||
            tj3Get(tj, TJPARAM_JPEGHEIGHT) != static_cast<int>(info.height) ||
            tj3Set(tj, TJPARAM_FASTDCT, 0) != 0 || tj3Set(tj, TJPARAM_FASTUPSAMPLE, fast_upsample) != 0) {
            std::cerr << "Turbo setup failed for " << name << "\n";
            return -1.0;
        }
    }
    const bool planar = items.front().dst.format == PixelFormat::PlanarYCbCr8;
    int plane_strides[3]{};
    if (planar) {
        const int subsamp = tj3Get(handles.front().get(), TJPARAM_SUBSAMP);
        for (int c = 0; c < 3; ++c) {
            plane_strides[c] = static_cast<int>(items.front().dst.planes[c].stride_bytes);
            const int w = static_cast<int>(info.width);
            const size_t required = tj3YUVPlaneSize(c, w, plane_strides[c], static_cast<int>(info.height), subsamp);
            if (!required || plane_strides[c] < tj3YUVPlaneWidth(c, w, subsamp)) return -1.0;
            for (const auto& item : items) {
                const auto& plane = item.dst.planes[c];
                if (plane.stride_bytes != static_cast<size_t>(plane_strides[c]) || plane.size_bytes < required)
                    return -1.0;
            }
        }
    }
    std::atomic<bool> failed{false};
    auto decode_range = [&](uint32_t begin, uint32_t end, uint32_t worker) noexcept {
        for (uint32_t i = begin; i < end; ++i) {
            const auto& planes = items[i].dst.planes;
            int status;
            if (planar) {
                unsigned char* ptrs[] = {planes[0].data, planes[1].data, planes[2].data};
                status = tj3DecompressToYUVPlanes8(handles[worker].get(), jpg.data(), jpg.size(), ptrs, plane_strides);
            } else {
                status = tj3Decompress8(handles[worker].get(), jpg.data(), jpg.size(), planes[0].data, stride, format);
            }
            if (status != 0) {
                failed.store(true, std::memory_order_relaxed);
                break;
            }
        }
    };
    return median_batch_ms([&] {
        pool.parallel_for(static_cast<uint32_t>(items.size()), [](void* ctx, uint32_t begin, uint32_t end, uint32_t worker) noexcept {
            (*static_cast<decltype(decode_range)*>(ctx))(begin, end, worker);
        }, &decode_range);
        return !failed.load(std::memory_order_relaxed);
    }, cycles);
}

} // namespace litejpeg::bench
