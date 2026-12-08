#include "bench_common.hpp"

#include "../tests/support/io.hpp"

#include "litejpeg/cuda_compute_backend.hpp"
#include "litejpeg/nvjpeg_backend.hpp"

#include <iomanip>
#include <iostream>
#include <memory>
#include <thread>

namespace fs = std::filesystem;

namespace litejpeg::bench {

bool bench_traffic(const fs::path& corpus_dir) {
    using namespace litejpeg;
    auto nv = std::make_unique<NvJpegBackend>(NvJpegConfig{NvJpegMode::Hardware, 1, 0, true, 6, 2});
    if (!nv->is_available()) nv = std::make_unique<NvJpegBackend>(NvJpegConfig{NvJpegMode::Auto, 8, 0, true, 6, 2});
    const bool nv_avail = nv->is_available();
    const bool cc_avail = CudaComputeBackend{}.is_available();
    const auto& caps = probe_device_capabilities();
    std::cout << "[GPU] " << (caps.primary_gpu_name[0] ? caps.primary_gpu_name : "unknown GPU")
              << " cuda=" << caps.has_cuda_runtime << " nvJPEG=" << caps.has_nvjpeg_runtime
              << " active_mode=" << nv_mode_name(nv->runtime_info().active_mode) << "\n";
    std::cout << "[Traffic] All-Domains Benchmark (RAM->RAM, RAM->VRAM, VRAM->RAM, VRAM->VRAM)\n";
    print_cycle_estimate_note();
    nv->close();

    ThreadPoolExecutor pool(std::clamp(std::thread::hardware_concurrency(), 1u, 32u));
    struct Input { const char* name; uint32_t frames; bool restart; };
    constexpr Input inputs[] = {
        {"texture_1080p_q85_420.jpg", 64, false},
        {"texture_4k_q85_420.jpg", 32, false},
        {"texture_1080p_q85_420_rst_row.jpg", 64, true},
        {"texture_4k_q85_420_rst_row.jpg", 32, true}
    };
    for (const auto& [name, frames, restart] : inputs) {
        if (restart && !cc_avail) continue;
        const auto jpg = test_support::load_corpus_file(corpus_dir, name);
        Decoder cpu(nullptr, {}, &pool);
        ImageInfo info{};
        if (!cpu.probe_header(jpg, info).ok() || info.num_components != 3) continue;
        const double mpix_total = static_cast<double>(info.width) * info.height * frames / 1e6;
        const double total_px = static_cast<double>(info.width) * info.height * frames;
        size_t yuv_frame_bytes = 0;
        for (size_t c = 0; c < 3; ++c) yuv_frame_bytes += size_t(info.components[c].comp_width) * info.components[c].comp_height;

        std::cout << "\n" << name << " | " << frames << " frames\n"
                  << std::left << std::setw(12) << "Domain" << " | " << std::setw(44) << "Mode"
                  << std::right << " |     MP/s | ms/batch |    GB/s | CPU cyc/px\n";
        auto report = [&](const char* domain, const char* mode, double ms, double bytes_out, uint64_t cycles) {
            print_traffic_row(domain, mode, total_px, mpix_total, ms, bytes_out, cycles);
        };

        std::vector<std::vector<uint8_t>> host_bufs(frames);
        std::vector<BatchItem> host_items(frames);
        auto prep_host = [&](PixelFormat fmt, BackendId force) {
            for (size_t i = 0; i < frames; ++i) {
                host_items[i].src = jpg;
                host_items[i].opt = DecodeOptions{};
                host_items[i].opt.format = fmt;
                host_items[i].opt.force_backend = force;
                host_items[i].opt.upsample = UpsampleMode::Fancy;
                host_items[i].dst = make_host_output(info, fmt, host_bufs[i]);
            }
        };

        // 1. RAM -> RAM
        for (const PixelFormat fmt : {PixelFormat::RGB24, PixelFormat::PlanarYCbCr8}) {
            prep_host(fmt, BackendId::Auto);
            uint64_t cyc = 0;
            const double ms = median_batch_ms([&] {
                cpu.decode_batch(host_items);
                return std::all_of(host_items.begin(), host_items.end(),
                                   [](const BatchItem& b) { return b.result.ok(); });
            }, &cyc);
            const double b_out = static_cast<double>(fmt == PixelFormat::RGB24 ? size_t(info.width) * info.height * 3u : yuv_frame_bytes) * frames;
            report("RAM->RAM", fmt == PixelFormat::RGB24 ? "Lite-CPU-MT RGB24 Fancy (0-LSB)" : "Lite-CPU-MT PlanarYCbCr8 (0-LSB)",
                   ms, b_out, cyc);
        }

        auto bench_nv_domain = [&] {
            if (!nv_avail || restart) return;
            auto nvb = std::make_unique<NvJpegBackend>(NvJpegConfig{NvJpegMode::Hardware, 1, 0, true, 6, 2});
            if (!nvb->is_available()) nvb = std::make_unique<NvJpegBackend>(NvJpegConfig{NvJpegMode::Auto, 8, 0, true, 6, 2});
            if (!nvb->is_available()) return;

            for (const PixelFormat fmt : {PixelFormat::RGB24, PixelFormat::PlanarYCbCr8}) {
                const size_t fbytes = fmt == PixelFormat::RGB24 ? size_t(info.width) * info.height * 3u : yuv_frame_bytes;
                const uint32_t pitch = fmt == PixelFormat::RGB24 ? info.width * 3u : 0u;
                std::vector<std::span<const uint8_t>> srcs(frames, jpg);
                std::vector<DeviceSurface> dsts(frames);
                std::vector<DecodeResult> res(frames);
                for (auto& d : dsts) {
                    d = {DeviceHandleType::CudaDevicePtr, nvb->alloc_device(fbytes), 0, info.width, info.height, pitch, fmt};
                }
                DecodeOptions opt{};
                opt.format = fmt;
                opt.force_backend = BackendId::HwNvJpeg;
                if (dsts.back().handle) {
                    uint64_t cyc = 0;
                    const double ms_sync = median_batch_ms([&] {
                        return nvb->decode_batch_device(srcs, dsts, opt, res) &&
                               std::all_of(res.begin(), res.end(), [](const DecodeResult& r) { return r.ok(); });
                    }, &cyc);
                    report("RAM->VRAM", fmt == PixelFormat::RGB24 ? "nvJPEG DeviceBatch Sync (RGB24)" : "nvJPEG DeviceBatch Sync (YUV)",
                           ms_sync, double(fbytes) * frames, cyc);
                    if (fmt == PixelFormat::RGB24) {
                        const double ms_async = median_batch_ms([&] {
                            return nvb->submit_batch_device_async(srcs, dsts, opt, res) &&
                                   nvb->wait_batch_device_async() &&
                                   std::all_of(res.begin(), res.end(), [](const DecodeResult& r) { return r.ok(); });
                        }, &cyc);
                        report("RAM->VRAM", "nvJPEG DeviceBatch Async (RGB24)", ms_async, double(fbytes) * frames, cyc);
                    }
                }
                for (const auto& d : dsts) nvb->free_device(d.handle);
            }

            // VRAM -> RAM (1T Pageable, MT+NT Pageable, Ext-Pinned, Own-Pinned)
            for (const PixelFormat fmt : {PixelFormat::RGB24, PixelFormat::PlanarYCbCr8}) {
                const size_t fbytes = fmt == PixelFormat::RGB24 ? size_t(info.width) * info.height * 3u : yuv_frame_bytes;
                prep_host(fmt, BackendId::HwNvJpeg);
                Decoder g_inline(nullptr, {}, inline_executor());
                Decoder g_mt(nullptr, {}, &pool);
                g_inline.register_backend(nvb.get());
                g_mt.register_backend(nvb.get());
                uint64_t cyc = 0;
                if (fmt == PixelFormat::RGB24) {
                    const double ms_1t = median_batch_ms([&] {
                        g_inline.decode_batch(host_items);
                        return std::all_of(host_items.begin(), host_items.end(), [](const BatchItem& b) { return b.result.ok(); });
                    }, &cyc);
                    report("VRAM->RAM", "nvJPEG Pageable 1T-pub (RGB24)", ms_1t, double(fbytes) * frames, cyc);
                }
                const double ms_mt = median_batch_ms([&] {
                    g_mt.decode_batch(host_items);
                    return std::all_of(host_items.begin(), host_items.end(), [](const BatchItem& b) { return b.result.ok(); });
                }, &cyc);
                report("VRAM->RAM", fmt == PixelFormat::RGB24 ? "nvJPEG Pageable MT+NT-pub (RGB24)" : "nvJPEG Pageable MT+NT-pub (YUV)",
                       ms_mt, double(fbytes) * frames, cyc);
                if (fmt == PixelFormat::RGB24 && cc_avail) {
                    CudaComputeBackend cc_alloc;
                    if (auto* ep = static_cast<uint8_t*>(cc_alloc.alloc_pinned_host(fbytes * frames))) {
                        auto* nx = ep;
                        for (auto& b : host_items) { b.dst.planes[0].data = nx; nx += b.dst.planes[0].size_bytes; }
                        const double ms_ext = median_batch_ms([&] {
                            g_mt.decode_batch(host_items);
                            return std::all_of(host_items.begin(), host_items.end(), [](const BatchItem& b) { return b.result.ok(); });
                        }, &cyc);
                        report("VRAM->RAM", "nvJPEG Ext-Pinned Coalesced (RGB24)", ms_ext, double(fbytes) * frames, cyc);
                        cc_alloc.free_pinned_host(ep);
                    }
                    cc_alloc.close();
                }
                prep_host(fmt, BackendId::HwNvJpeg);
                if (auto* op = static_cast<uint8_t*>(nvb->alloc_pinned_host(fbytes * frames))) {
                    auto* nx = op;
                    for (auto& b : host_items) {
                        for (size_t c = 0; c < b.dst.num_planes; ++c) { b.dst.planes[c].data = nx; nx += b.dst.planes[c].size_bytes; }
                    }
                    const double ms_own = median_batch_ms([&] {
                        g_mt.decode_batch(host_items);
                        return std::all_of(host_items.begin(), host_items.end(), [](const BatchItem& b) { return b.result.ok(); });
                    }, &cyc);
                    report("VRAM->RAM", fmt == PixelFormat::RGB24 ? "nvJPEG Own-Pinned 2-Bank (RGB24)" : "nvJPEG Own-Pinned 2-Bank (YUV)",
                           ms_own, double(fbytes) * frames, cyc);
                    nvb->free_pinned_host(op);
                }
                g_inline.close();
                g_mt.close();
            }
            nvb->close();
        };
        bench_nv_domain();

        if (cc_avail) {
            CudaComputeBackend cc;
            for (const PixelFormat fmt : {PixelFormat::RGB24, PixelFormat::PlanarYCbCr8}) {
                const size_t fbytes = fmt == PixelFormat::RGB24 ? size_t(info.width) * info.height * 3u : yuv_frame_bytes;
                const uint32_t pitch = fmt == PixelFormat::RGB24 ? info.width * 3u : 0u;
                std::vector<std::span<const uint8_t>> srcs(frames, jpg);
                std::vector<DeviceSurface> dsts(frames);
                std::vector<DecodeResult> res(frames);
                for (auto& d : dsts) d = {DeviceHandleType::CudaDevicePtr, cc.alloc_device(fbytes), 0, info.width, info.height, pitch, fmt};
                DecodeOptions opt{};
                opt.format = fmt;
                opt.force_backend = BackendId::CudaCompute;
                opt.upsample = UpsampleMode::Fancy;
                if (dsts.back().handle) {
                    uint64_t cyc = 0;
                    const double ms_sync = median_batch_ms([&] {
                        return cc.decode_batch_device(srcs, dsts, opt, res) &&
                               std::all_of(res.begin(), res.end(), [](const DecodeResult& r) { return r.ok(); });
                    }, &cyc);
                    report("RAM->VRAM", fmt == PixelFormat::RGB24 ? "CUDA-SM DeviceBatch Sync (RGB24)" : "CUDA-SM DeviceBatch Sync (YUV)",
                           ms_sync, double(fbytes) * frames, cyc);
                    if (fmt == PixelFormat::RGB24) {
                        const double ms_async = median_batch_ms([&] {
                            return cc.submit_batch_device_async(srcs, dsts, opt, res) &&
                                   cc.wait_batch_device_async() &&
                                   std::all_of(res.begin(), res.end(), [](const DecodeResult& r) { return r.ok(); });
                        }, &cyc);
                        report("RAM->VRAM", "CUDA-SM DeviceBatch Async (RGB24)", ms_async, double(fbytes) * frames, cyc);
                    }
                }
                for (const auto& d : dsts) cc.free_device(d.handle);

                // VRAM -> RAM
                prep_host(fmt, BackendId::CudaCompute);
                Decoder g_mt(nullptr, {}, &pool);
                g_mt.register_backend(&cc);
                uint64_t cyc = 0;
                if (fmt == PixelFormat::RGB24) {
                    const double ms_mt = median_batch_ms([&] {
                        g_mt.decode_batch(host_items);
                        return std::all_of(host_items.begin(), host_items.end(), [](const BatchItem& b) { return b.result.ok(); });
                    }, &cyc);
                    report("VRAM->RAM", "CUDA-SM Pageable 2-Bank MT+NT (RGB24)", ms_mt, double(fbytes) * frames, cyc);
                }
                if (auto* p = static_cast<uint8_t*>(cc.alloc_pinned_host(fbytes * frames))) {
                    auto* nx = p;
                    for (auto& b : host_items) {
                        for (size_t c = 0; c < b.dst.num_planes; ++c) { b.dst.planes[c].data = nx; nx += b.dst.planes[c].size_bytes; }
                    }
                    const double ms_pin = median_batch_ms([&] {
                        g_mt.decode_batch(host_items);
                        return std::all_of(host_items.begin(), host_items.end(), [](const BatchItem& b) { return b.result.ok(); });
                    }, &cyc);
                    report("VRAM->RAM", fmt == PixelFormat::RGB24 ? "CUDA-SM Coalesced Pinned 2-Bank (RGB24)" : "CUDA-SM Coalesced Pinned 2-Bank (YUV)",
                           ms_pin, double(fbytes) * frames, cyc);
                    cc.free_pinned_host(p);
                }
                g_mt.close();
            }

            // VRAM -> VRAM (Zero-PCIe)
            std::vector<DeviceBufferView> v_srcs(frames);
            for (size_t i = 0; i < frames; ++i) {
                const uint64_t h = cc.alloc_device(jpg.size());
                if (h && cc.copy_host_to_device(h, jpg.size(), jpg.data(), jpg.size(), jpg.size(), 1)) {
                    v_srcs[i] = {DeviceHandleType::CudaDevicePtr, h, 0, jpg.size()};
                }
            }
            for (const PixelFormat fmt : {PixelFormat::RGB24, PixelFormat::RGBA32, PixelFormat::PlanarYCbCr8}) {
                const size_t fbytes = fmt == PixelFormat::RGB24 ? size_t(info.width) * info.height * 3u :
                                      fmt == PixelFormat::RGBA32 ? size_t(info.width) * info.height * 4u : yuv_frame_bytes;
                const uint32_t pitch = fmt == PixelFormat::PlanarYCbCr8 ? 0u :
                                       (fmt == PixelFormat::RGBA32 ? info.width * 4u : info.width * 3u);
                std::vector<DeviceSurface> v_dsts(frames);
                std::vector<DecodeResult> v_res(frames);
                for (auto& d : v_dsts) d = {DeviceHandleType::CudaDevicePtr, cc.alloc_device(fbytes), 0, info.width, info.height, pitch, fmt};
                DecodeOptions opt{};
                opt.format = fmt;
                opt.force_backend = BackendId::CudaCompute;
                opt.upsample = UpsampleMode::Fancy;
                if (v_srcs.back().handle && v_dsts.back().handle) {
                    uint64_t cyc = 0;
                    const double ms_v2v = median_batch_ms([&] {
                        return cc.decode_batch_vram_to_vram(v_srcs, v_dsts, opt, v_res) &&
                               std::all_of(v_res.begin(), v_res.end(), [](const DecodeResult& r) { return r.ok(); });
                    }, &cyc);
                    const char* lbl = fmt == PixelFormat::RGB24 ? "CUDA-SM Zero-PCIe VRAM->VRAM (RGB24)" :
                                      fmt == PixelFormat::RGBA32 ? "CUDA-SM Zero-PCIe VRAM->VRAM (RGBA32)" :
                                                                   "CUDA-SM Zero-PCIe VRAM->VRAM (YUV)";
                    report("VRAM->VRAM", lbl, ms_v2v, double(fbytes) * frames, cyc);
                }
                for (const auto& d : v_dsts) cc.free_device(d.handle);
            }
            // Also measure pure GPU D2D YUV -> RGBA32 Fancy conversion throughput across N frames.
            {
                const uint64_t yuv_h = cc.alloc_device(yuv_frame_bytes);
                const size_t rgba_bytes = size_t(info.width) * info.height * 4u;
                const uint64_t rgba_h = cc.alloc_device(rgba_bytes);
                DeviceSurface yuv_s{DeviceHandleType::CudaDevicePtr, yuv_h, 0, info.width, info.height, 0, PixelFormat::PlanarYCbCr8};
                DeviceSurface rgba_s{DeviceHandleType::CudaDevicePtr, rgba_h, 0, info.width, info.height, info.width * 4u, PixelFormat::RGBA32};
                DecodeOptions opt{};
                opt.format = PixelFormat::PlanarYCbCr8;
                if (yuv_h && rgba_h && v_srcs[0].handle && cc.decode_vram_to_vram(v_srcs[0], yuv_s, opt).ok()) {
                    uint64_t cyc = 0;
                    const double ms_d2d = median_batch_ms([&] {
                        for (uint32_t i = 0; i < frames; ++i) {
                            if (!cc.convert_yuv_to_packed_device(yuv_s, info, rgba_s, UpsampleMode::Fancy)) return false;
                        }
                        return true;
                    }, &cyc);
                    report("VRAM->VRAM", "CUDA-SM D2D YUV->RGBA32 Fancy Convert", ms_d2d, double(rgba_bytes) * frames, cyc);
                }
                cc.free_device(yuv_h);
                cc.free_device(rgba_h);
            }
            for (const auto& s : v_srcs) cc.free_device(s.handle);
            cc.close();
        }
    }
    return true;
}

} // namespace litejpeg::bench
