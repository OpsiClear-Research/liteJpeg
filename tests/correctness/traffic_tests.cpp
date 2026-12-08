#include "correctness.hpp"

#include "../support/io.hpp"
#include "../support/surface_helpers.hpp"
#include "../support/turbo_ref.hpp"
#include "litejpeg/cuda_compute_backend.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <span>
#include <utility>

#include "../support/turbojpeg_api.hpp"

namespace fs = std::filesystem;

namespace litejpeg::correctness {

namespace {

bool test_device_layout_factories(const ImageInfo& info) {
    // Use opaque addresses for validation without a CUDA runtime.
    constexpr uint64_t address = 0x1000;
    constexpr ScaleFactor scales[]{ScaleFactor::Scale1_1, ScaleFactor::Scale1_2,
                                   ScaleFactor::Scale1_4, ScaleFactor::Scale1_8};
    for (auto scale : scales) {
        for (auto format : {PixelFormat::RGB24, PixelFormat::BGR24, PixelFormat::RGBA32,
                            PixelFormat::BGRA32, PixelFormat::Gray8, PixelFormat::PlanarYCbCr8}) {
            const auto opt = DecodeOptions{}.with_format(format).with_scale(scale);
            const bool planar = format == PixelFormat::PlanarYCbCr8;
            const uint32_t divisor = static_cast<uint32_t>(scale);
            const uint32_t width = (31u + divisor - 1u) / divisor;
            const uint32_t height = (33u + divisor - 1u) / divisor;
            const uint32_t bpp = format == PixelFormat::RGBA32 || format == PixelFormat::BGRA32 ? 4u :
                                 format == PixelFormat::RGB24 || format == PixelFormat::BGR24 ? 3u : 1u;
            const uint32_t pitch = width * bpp + 17u;
            const auto layout = compute_device_layout(info, opt, pitch);
            const uint8_t planes = planar ? 3 : 1;
            if (layout.width != width || layout.height != height || layout.format != format ||
                layout.num_planes != planes) return false;
            size_t offset = 0;
            for (size_t i = 0; i < planes; ++i) {
                const uint32_t w = i == 0 ? width : (16u + divisor - 1u) / divisor;
                const uint32_t h = i == 0 ? height : (17u + divisor - 1u) / divisor;
                const size_t stride = (size_t{pitch} * w + width - 1u) / width;
                const auto& p = layout.planes[i];
                if (p.width != w || p.height != h || p.offset_bytes != offset ||
                    p.stride_bytes != stride || p.size_bytes != stride * h) return false;
                offset += p.size_bytes;
            }
            int fence = 0;
            const auto surface = DeviceSurface::from_cuda(address, layout, 2, &fence);
            const auto buffer = DeviceBufferView::from_cuda(address, offset, 2);
            if (layout.total_bytes != offset || surface.handle_type != DeviceHandleType::CudaDevicePtr ||
                surface.handle != address || surface.device_id != 2 || surface.completion_fence != &fence ||
                surface.format != format || surface.width != width || surface.height != height ||
                surface.pitch_bytes != pitch || buffer.handle_type != DeviceHandleType::CudaDevicePtr ||
                buffer.handle != address || buffer.device_id != 2 || buffer.size_bytes != offset) return false;
        }
    }
    const auto planar = DecodeOptions::fast_planar_yuv();
    const auto pitched = compute_device_layout(info, planar, 49);
    auto invalid = info;
    invalid.components[1].h_samp = 0;
    auto huge = info;
    huge.width = huge.height = UINT32_MAX;
    auto wrong_pitch = pitched;
    ++wrong_pitch.planes[1].stride_bytes;
    auto wrong_offset = pitched;
    ++wrong_offset.planes[2].offset_bytes;
    auto wrong_size = pitched;
    --wrong_size.total_bytes;
    return compute_device_layout(invalid, planar).num_planes == 0 &&
           compute_device_layout(huge, DecodeOptions::bit_exact_rgba()).num_planes == 0 &&
           compute_device_layout(huge, planar, UINT32_MAX).num_planes == 0 &&
           DeviceSurface::from_cuda(0, pitched).handle_type == DeviceHandleType::None &&
           DeviceSurface::from_cuda(UINT64_MAX, pitched).handle_type == DeviceHandleType::None &&
           DeviceSurface::from_cuda(address, wrong_pitch).handle_type == DeviceHandleType::None &&
           DeviceSurface::from_cuda(address, wrong_offset).handle_type == DeviceHandleType::None &&
           DeviceSurface::from_cuda(address, wrong_size).handle_type == DeviceHandleType::None;
}

bool check_cuda_scales(Decoder& dec, CudaComputeBackend& gpu, const fs::path& corpus) {
    using namespace test_support;
    for (const char* name : {"wave_b/gray_seq.jpg", "wave_b/444_seq.jpg", "wave_b/422_seq.jpg",
                             "odd_31x33_420.jpg", "wave_c/440_rst.jpg"}) {
        const auto jpeg = load_corpus_file(corpus, name);
        ImageInfo info{};
        if (!dec.probe_header(jpeg, info).ok()) return false;
        struct Allocation {
            IGpuBackend& backend;
            uint64_t ptr;
            ~Allocation() { backend.free_device(ptr); }
        };
        Allocation source{gpu, gpu.alloc_device(jpeg.size())};
        if (!gpu.copy_host_to_device(source.ptr, jpeg.size(), jpeg.data(), jpeg.size(), jpeg.size(), 1)) return false;
        const auto view = DeviceBufferView::from_cuda(source.ptr, jpeg.size());
        for (const auto scale : {ScaleFactor::Scale1_1, ScaleFactor::Scale1_2, ScaleFactor::Scale1_4, ScaleFactor::Scale1_8})
        for (const auto mode : {UpsampleMode::Fancy, UpsampleMode::Box})
        for (const auto fmt : {PixelFormat::RGB24, PixelFormat::BGR24, PixelFormat::RGBA32, PixelFormat::BGRA32,
                               PixelFormat::Gray8, PixelFormat::NV12, PixelFormat::NV21, PixelFormat::PlanarYCbCr8}) {
            if (fmt == PixelFormat::PlanarYCbCr8 && info.num_components == 1) continue;
            auto opt = DecodeOptions{}.with_scale(scale).with_format(fmt).with_upsample(mode).with_backend(BackendId::Scalar);
            const auto host_layout = compute_output_layout(info, opt);
            std::vector<uint8_t> reference(host_layout.total_bytes), pixels(host_layout.total_bytes);
            auto host_surface = [&](std::vector<uint8_t>& bytes) {
                return HostSurface::from_contiguous(bytes.data(), bytes.size(), host_layout);
            };
            auto scalar = host_surface(reference);
            auto fail = [&](const char* route) {
                std::cerr << "FAIL " << route << " on " << name << " " << to_string(fmt) << " "
                          << to_string(scale) << " " << to_string(mode) << "\n";
                return false;
            };
            if (!dec.decode(jpeg, scalar, opt).ok()) return fail("scalar");
            if (fmt <= PixelFormat::Gray8) {
                TurboImage turbo;
                if (!turbo_reference(jpeg, fmt, mode, 8 / static_cast<int>(scale), turbo) ||
                    reference != turbo.pixels) return fail("turbo reference");
            }
            opt.force_backend = BackendId::CudaCompute;
            OutputSurface out{};
            out.host = host_surface(pixels);
            const auto host_result = dec.decode_surface(jpeg, out, opt);
            if (!host_result.ok() || host_result.actual_backend != opt.force_backend || pixels != reference) return fail("host");
            const bool supported = fmt != PixelFormat::PlanarYCbCr8 || scale == ScaleFactor::Scale1_1 ||
                                   (info.max_h_samp == 1 && info.max_v_samp == 1);
            if (gpu.supports(info, opt, OutputKind::Device) != supported) return fail("eligibility");
            if (!supported) continue;
            const auto layout = compute_device_layout(info, opt, mode == UpsampleMode::Box ?
                static_cast<uint32_t>(host_layout.planes[0].stride_bytes) + 7u : 0u);
            Allocation dest{gpu, gpu.alloc_device(layout.total_bytes)};
            out.kind = OutputKind::Device;
            out.device = DeviceSurface::from_cuda(dest.ptr, layout);
            auto matches = [&](DecodeResult r) {
                if (!r.ok() || r.actual_backend != opt.force_backend || r.output.valid_rows != layout.height) return false;
                for (unsigned c = 0; c < layout.num_planes; ++c) {
                    const auto& h = host_layout.planes[c];
                    const auto& d = layout.planes[c];
                    if (!gpu.copy_device_to_host(pixels.data() + h.offset_bytes, h.stride_bytes,
                        dest.ptr + d.offset_bytes, d.stride_bytes, h.stride_bytes, h.height)) return false;
                }
                return pixels == reference;
            };
            std::vector<uint8_t> blank(layout.total_bytes, 0xa5);
            auto clear = [&] { return gpu.copy_host_to_device(dest.ptr, blank.size(), blank.data(), blank.size(), blank.size(), 1); };
            if (!clear() || !matches(dec.decode_surface(jpeg, out, opt))) return fail("device");
            IGpuBackend& backend = gpu;
            if (!clear() || !matches(backend.decode_vram_to_vram(view, out.device, opt))) return fail("VRAM");
            if (scale == ScaleFactor::Scale1_1 && fmt != PixelFormat::PlanarYCbCr8) {
                const auto planar = opt.with_format(info.num_components == 1 ? PixelFormat::Gray8 : PixelFormat::PlanarYCbCr8);
                const auto pl = compute_device_layout(info, planar, info.width + 3);
                Allocation yuv{gpu, gpu.alloc_device(pl.total_bytes)};
                auto src = DeviceSurface::from_cuda(yuv.ptr, pl);
                const auto r = backend.decode_vram_to_vram(view, src, planar);
                if (!r.ok() || !clear() || !gpu.convert_yuv_to_packed_device(src, info, out.device, mode) ||
                    !matches(r)) return fail("D2D conversion");
            }
        }
    }
    std::cout << "[Test] CUDA host, device, VRAM and D2D scale and sampling matrix: PASS (0 LSB)\n";
    return true;
}

} // namespace

bool run_traffic_correctness_tests(const fs::path& corpus_dir, const std::string& backend_filter) {
    using namespace test_support;
    if (!backend_filter.empty() && backend_filter != "gpu" && backend_filter != "cuda" &&
        backend_filter != "cuda_compute") return true;
    Decoder dec;
    const auto odd = load_corpus_file(corpus_dir, "odd_31x33_420.jpg");
    ImageInfo odd_info{};
    if (!dec.probe_header(odd, odd_info).ok() || !test_device_layout_factories(odd_info)) {
        std::cerr << "FAIL public CUDA layouts and factory validation\n";
        return false;
    }
    std::cout << "[Test] Public CUDA layouts and factory validation across all scales and formats: PASS\n";
    CudaComputeBackend cc;
    if (!cc.is_available()) {
        std::cout << "[Test] CUDA-SM Compute Differential: SKIP (no CUDA driver runtime)\n";
        return true;
    }
    if (!dec.register_backend(&cc) || !check_cuda_scales(dec, cc, corpus_dir)) return false;
    struct Frame { std::vector<uint8_t> jpeg, rgb; ImageInfo info; };
    std::vector<Frame> frames;
    for (const auto& sample : kCudaSamples) {
        if (sample.gray && !fs::exists(corpus_dir / sample.name)) continue;
        Frame frame{load_corpus_file(corpus_dir, sample.name), {}, {}};
        auto& info = frame.info;
        if (!dec.probe_header(frame.jpeg, info).ok()) {
            std::cerr << "FAIL CUDA-SM fixture " << sample.name << "\n";
            return false;
        }
        auto check_surfaces = [&](DecodeOptions opt, OutputSurface& host, std::vector<uint8_t>& pixels,
                                  const std::vector<uint8_t>& reference) {
            opt.force_backend = BackendId::CudaCompute;
            auto exact = [&](const char* route, DecodeResult r) {
                if (r.ok() && r.actual_backend == opt.force_backend && pixels == reference) return true;
                std::cerr << "FAIL CUDA-SM " << route << " on " << sample.name << " format=" << int(opt.format)
                          << " upsample=" << int(opt.upsample) << " code=" << int(r.code)
                          << " backend=" << int(r.actual_backend) << "\n";
                return false;
            };
            std::fill(pixels.begin(), pixels.end(), kEdgeSentinel);
            if (!exact("host", dec.decode_surface(frame.jpeg, host, opt))) return false;
            const auto tight = compute_device_layout(info, opt);
            const auto layout = compute_device_layout(info, opt, static_cast<uint32_t>(tight.planes[0].stride_bytes) + 17u);
            OutputSurface device{};
            device.kind = OutputKind::Device;
            const auto handle = cc.alloc_device(layout.total_bytes);
            if (!handle) return false;
            device.device = DeviceSurface::from_cuda(handle, layout);
            const auto result = dec.decode_surface(frame.jpeg, device, opt);
            std::fill(pixels.begin(), pixels.end(), kEdgeSentinel);
            bool copied = result.ok();
            for (size_t c = 0; copied && c < host.host.num_planes; ++c) {
                const auto& plane = host.host.planes[c];
                const auto& dp = layout.planes[c];
                copied = cc.copy_device_to_host(plane.data, plane.stride_bytes, handle + dp.offset_bytes, dp.stride_bytes,
                                                plane.stride_bytes, plane.height);
            }
            cc.free_device(handle);
            if (result.ok() && !copied) std::cerr << "FAIL CUDA-SM device readback on " << sample.name << "\n";
            return exact("device", result) && copied;
        };
        struct Format { PixelFormat format; int turbo; };
        constexpr Format formats[] = {{PixelFormat::RGB24, TJPF_RGB}, {PixelFormat::BGR24, TJPF_BGR},
            {PixelFormat::RGBA32, TJPF_RGBA}, {PixelFormat::BGRA32, TJPF_BGRA}, {PixelFormat::Gray8, TJPF_GRAY}};
        for (const auto mode : {UpsampleMode::Fancy, UpsampleMode::Box}) {
            DecodeOptions opt{};
            opt.upsample = mode;
            for (const auto& [format, pf] : formats) {
                if (format == PixelFormat::Gray8 && info.num_components != 1) continue;
                opt.format = format;
                std::vector<uint8_t> reference;
                if (!turbo_reference(frame.jpeg, info, pf, mode, reference)) return false;
                std::vector<uint8_t> pixels(reference.size());
                OutputSurface host{};
                host.host = HostSurface::from_packed(pixels.data(), pixels.size(), info.width, info.height,
                    static_cast<size_t>(info.width) * static_cast<size_t>(tjPixelSize[pf]), format);
                if (format == PixelFormat::RGB24 && mode == UpsampleMode::Fancy) {
                    const auto result = dec.decode_surface(frame.jpeg, host, DecodeOptions{});
                    const auto id = result.actual_backend;
                    if (!result.ok() || (id != BackendId::Scalar && id != BackendId::Avx2 &&
                        id != BackendId::Avx512 && id != BackendId::Neon) || pixels != reference) {
                        std::cerr << "FAIL strict CPU default on " << sample.name << "\n";
                        return false;
                    }
                    frame.rgb = reference;
                }
                if (!check_surfaces(opt, host, pixels, reference)) return false;
            }
        }
        if (info.num_components == 3) {
            DecodeOptions opt{};
            opt.format = PixelFormat::PlanarYCbCr8;
            opt.force_backend = BackendId::Scalar;
            std::vector<uint8_t> reference, pixels;
            OutputSurface host{};
            host.host = make_planar_surface(info, reference);
            const auto cpu = dec.decode_surface(frame.jpeg, host, opt);
            if (!cpu.ok() || cpu.actual_backend != BackendId::Scalar) return false;
            host.host = make_planar_surface(info, pixels);
            if (!check_surfaces(opt, host, pixels, reference)) return false;
        }
        frames.push_back(std::move(frame));
    }
    std::vector<BatchItem> batch(16);
    size_t bytes = 0;
    for (size_t i = 0; i < batch.size(); ++i) bytes += frames[i % frames.size()].rgb.size();
    auto* pool = static_cast<uint8_t*>(cc.alloc_pinned_host(bytes));
    if (!pool) return false;
    std::memset(pool, kEdgeSentinel, bytes);
    auto* next = pool;
    for (size_t i = 0; i < batch.size(); ++i) {
        const auto& frame = frames[i % frames.size()];
        auto& item = batch[i];
        item.src = frame.jpeg;
        item.opt.force_backend = BackendId::CudaCompute;
        item.dst = HostSurface::from_packed(next, frame.rgb.size(), frame.info.width, frame.info.height,
                                             frame.info.width * 3u, item.opt.format);
        next += frame.rgb.size();
    }
    dec.decode_batch(batch);
    bool ok = true;
    for (size_t i = 0; i < batch.size(); ++i) {
        const auto& item = batch[i];
        if (!item.result.ok() || item.result.actual_backend != BackendId::CudaCompute ||
            !matches_tight_reference(item.dst, frames[i % frames.size()].rgb)) {
            std::cerr << "FAIL CUDA-SM pinned batch item " << i << " code=" << int(item.result.code) << "\n";
            ok = false;
        }
    }
    std::memset(pool, kEdgeSentinel, bytes);
    for (auto& item : batch) item.result = {};
    {
        const std::span<BatchItem> async_span(batch);
        const size_t third = async_span.size() / 3u;
        const bool submitted = cc.submit_batch_host_async(async_span.first(third)) &&
                               cc.submit_batch_host_async(async_span.subspan(third, third)) &&
                               cc.submit_batch_host_async(async_span.subspan(third * 2u));
        bool async_ok = submitted && cc.wait_batch_host_async() && cc.wait_batch_host_async();
        for (size_t i = 0; async_ok && i < batch.size(); ++i) {
            if (!batch[i].result.ok() || batch[i].result.actual_backend != BackendId::CudaCompute ||
                !matches_tight_reference(batch[i].dst, frames[i % frames.size()].rgb)) {
                async_ok = false;
            }
        }
        if (!async_ok) {
            std::cerr << "FAIL CUDA-SM async 2-bank pinned batch\n";
            cc.free_pinned_host(pool);
            return false;
        }
    }
    cc.free_pinned_host(pool);

    {
        ThreadPoolExecutor mt_pool(8);
        Decoder mt_dec(nullptr, {}, &mt_pool);
        if (!mt_dec.register_backend(&cc)) return false;
        std::vector<BatchItem> pag_batch(16);
        std::vector<std::vector<uint8_t>> pag_pixels(16);
        for (size_t i = 0; i < 16; ++i) {
            const auto& frame = frames[i % frames.size()];
            pag_pixels[i].assign(frame.rgb.size(), kEdgeSentinel);
            pag_batch[i].src = frame.jpeg;
            pag_batch[i].opt.force_backend = BackendId::CudaCompute;
            pag_batch[i].dst = HostSurface::from_packed(pag_pixels[i].data(), pag_pixels[i].size(),
                                                        frame.info.width, frame.info.height,
                                                        frame.info.width * 3u, PixelFormat::RGB24);
        }
        mt_dec.decode_batch(pag_batch);
        for (size_t i = 0; i < 16; ++i) {
            if (!pag_batch[i].result.ok() || pag_batch[i].result.actual_backend != BackendId::CudaCompute ||
                pag_pixels[i] != frames[i % frames.size()].rgb) {
                std::cerr << "FAIL CUDA-SM 2-bank MT pageable host batch item " << i << "\n";
                return false;
            }
        }
        mt_dec.close();
    }

    // Zero-PCIe VRAM-to-VRAM 0-LSB differential suite (single + mixed RST/non-RST batch + pitched + D2D convert).
    {
        const size_t n = frames.size();
        std::vector<DeviceBufferView> vram_srcs(n);
        std::vector<DeviceSurface> vram_dsts(n);
        std::vector<DecodeResult> vram_results(n);
        for (size_t i = 0; i < n; ++i) {
            const auto& f = frames[i];
            const uint64_t sh = cc.alloc_device(f.jpeg.size());
            vram_srcs[i] = DeviceBufferView::from_cuda(sh, f.jpeg.size());
            if (!sh || !cc.copy_host_to_device(sh, f.jpeg.size(), f.jpeg.data(), f.jpeg.size(), f.jpeg.size(), 1)) {
                std::cerr << "FAIL CUDA-SM VRAM input upload\n";
                for (const auto& s : vram_srcs) cc.free_device(s.handle);
                return false;
            }
        }

        // Single-frame VRAM->VRAM check across all formats, upsamplers, and tight/pitched surfaces.
        for (size_t i = 0; i < n; ++i) {
            const auto& f = frames[i];
            for (const auto mode : {UpsampleMode::Fancy, UpsampleMode::Box}) {
                for (PixelFormat fmt : {PixelFormat::RGB24, PixelFormat::RGBA32, PixelFormat::BGR24,
                                        PixelFormat::BGRA32, PixelFormat::Gray8, PixelFormat::PlanarYCbCr8}) {
                    if (fmt == PixelFormat::Gray8 && f.info.num_components != 1) continue;
                    if (fmt == PixelFormat::PlanarYCbCr8 && f.info.num_components != 3) continue;
                    DecodeOptions opt{};
                    opt.format = fmt;
                    opt.upsample = mode;
                    const uint32_t pitch_pad = (i & 1u) ? 16u : 0u;
                    if (fmt == PixelFormat::PlanarYCbCr8) {
                        DecodeOptions sc_opt = opt;
                        sc_opt.force_backend = BackendId::Scalar;
                        std::vector<uint8_t> ref_yuv;
                        const HostSurface ref_surf = make_planar_surface(f.info, ref_yuv);
                        OutputSurface h{};
                        h.host = ref_surf;
                        if (!dec.decode_surface(f.jpeg, h, sc_opt).ok()) return false;
                        const auto layout = compute_device_layout(f.info, opt, f.info.width + pitch_pad);
                        const uint64_t dh = cc.alloc_device(layout.total_bytes);
                        if (!dh) return false;
                        auto ds = DeviceSurface::from_cuda(dh, layout);
                        const auto dr = cc.decode_vram_to_vram(vram_srcs[i], ds, opt);
                        bool match = dr.ok() && dr.actual_backend == BackendId::CudaCompute;
                        for (size_t c = 0; match && c < 3; ++c) {
                            const auto& p = ref_surf.planes[c];
                            const auto& dp = layout.planes[c];
                            std::vector<uint8_t> rb(size_t(p.width) * p.height, kEdgeSentinel);
                            match = cc.copy_device_to_host(rb.data(), p.width, dh + dp.offset_bytes, dp.stride_bytes, p.width, p.height) &&
                                    std::equal(rb.begin(), rb.end(), ref_yuv.begin() +
                                               static_cast<std::ptrdiff_t>(c == 0 ? size_t(0) : c == 1 ? ref_surf.planes[0].size_bytes :
                                                                           ref_surf.planes[0].size_bytes + ref_surf.planes[1].size_bytes));
                        }
                        if (match && f.info.width >= 32 && mode == UpsampleMode::Fancy) {
                            // Also verify zero-PCIe D2D YUV -> RGBA32 conversion matches CPU Fancy RGBA32 at 0 LSB.
                            std::vector<uint8_t> rgba_ref;
                            if (!turbo_reference(f.jpeg, f.info, TJPF_RGBA, UpsampleMode::Fancy, rgba_ref)) return false;
                            const uint64_t packed_h = cc.alloc_device(rgba_ref.size());
                            if (!packed_h) return false;
                            auto ps = make_cuda_surface(f.info, packed_h, f.info.width * 4u, PixelFormat::RGBA32);
                            std::vector<uint8_t> rgba_rb(rgba_ref.size(), kEdgeSentinel);
                            match = cc.convert_yuv_to_packed_device(ds, f.info, ps, UpsampleMode::Fancy) &&
                                    cc.copy_device_to_host(rgba_rb.data(), f.info.width * 4u, packed_h,
                                                           f.info.width * 4u, f.info.width * 4u, f.info.height) &&
                                    rgba_rb == rgba_ref;
                            cc.free_device(packed_h);
                        }
                        cc.free_device(dh);
                        if (!match) {
                            std::cerr << "FAIL CUDA-SM VRAM->VRAM planar on sample " << i << "\n";
                            for (const auto& s : vram_srcs) cc.free_device(s.handle);
                            return false;
                        }
                    } else {
                        const int tjpf = fmt == PixelFormat::RGB24 ? TJPF_RGB :
                                         fmt == PixelFormat::BGR24 ? TJPF_BGR :
                                         fmt == PixelFormat::RGBA32 ? TJPF_RGBA :
                                         fmt == PixelFormat::BGRA32 ? TJPF_BGRA : TJPF_GRAY;
                        std::vector<uint8_t> ref;
                        if (!turbo_reference(f.jpeg, f.info, tjpf, mode, ref)) return false;
                        const uint32_t row = f.info.width * static_cast<uint32_t>(tjPixelSize[tjpf]);
                        const auto layout = compute_device_layout(f.info, opt, row + pitch_pad);
                        const uint64_t dh = cc.alloc_device(layout.total_bytes);
                        if (!dh) return false;
                        auto ds = DeviceSurface::from_cuda(dh, layout);
                        const auto dr = cc.decode_vram_to_vram(vram_srcs[i], ds, opt);
                        std::vector<uint8_t> rb(ref.size(), kEdgeSentinel);
                        const bool match = dr.ok() && dr.actual_backend == BackendId::CudaCompute &&
                                           cc.copy_device_to_host(rb.data(), row, dh, ds.pitch_bytes, row, f.info.height) &&
                                           rb == ref;
                        cc.free_device(dh);
                        if (!match) {
                            std::cerr << "FAIL CUDA-SM VRAM->VRAM packed on sample " << i << " fmt=" << int(fmt) << "\n";
                            for (const auto& s : vram_srcs) cc.free_device(s.handle);
                            return false;
                        }
                    }
                }
            }
        }

        // Mixed-frame batch VRAM->VRAM (RST + non-RST + odd + gray + multi-sampling) & Decoder::decode_batch_device.
        for (size_t i = 0; i < n; ++i) {
            const auto& f = frames[i];
            const uint32_t pitch = f.info.width * 3u + ((i & 1u) ? 16u : 0u);
            vram_dsts[i] = {DeviceHandleType::CudaDevicePtr, cc.alloc_device(size_t(pitch) * f.info.height), 0,
                            f.info.width, f.info.height, pitch, PixelFormat::RGB24};
            if (!vram_dsts[i].handle) return false;
        }
        DecodeOptions vopt{};
        vopt.format = PixelFormat::RGB24;
        vopt.upsample = UpsampleMode::Fancy;
        auto invalid_dst = vram_dsts.front();
        const auto oversized = DeviceBufferView::from_cuda(vram_srcs.front().handle, SIZE_MAX);
        const auto rejected = cc.decode_vram_to_vram(oversized, invalid_dst, vopt.with_backend(BackendId::CudaCompute));
        if (rejected.code != ErrorCode::InvalidArgument) {
            std::cerr << "FAIL CUDA-SM oversized VRAM buffer view\n";
            for (const auto& s : vram_srcs) cc.free_device(s.handle);
            for (const auto& d : vram_dsts) cc.free_device(d.handle);
            return false;
        }
        bool mix_ok = cc.decode_batch_vram_to_vram(vram_srcs, vram_dsts, vopt, vram_results);
        for (size_t i = 0; mix_ok && i < n; ++i) {
            const auto& f = frames[i];
            const uint32_t row = f.info.width * 3u;
            std::vector<uint8_t> rb(f.rgb.size(), kEdgeSentinel);
            mix_ok = vram_results[i].ok() && vram_results[i].actual_backend == BackendId::CudaCompute &&
                     cc.copy_device_to_host(rb.data(), row, vram_dsts[i].handle, vram_dsts[i].pitch_bytes,
                                            row, f.info.height) &&
                     rb == f.rgb;
        }
        // Also test async RAM->VRAM device batch & unified Decoder::decode_batch_device.
        std::vector<std::span<const uint8_t>> host_srcs(n);
        std::vector<DeviceBatchItem> u_items(n);
        for (size_t i = 0; i < n; ++i) {
            host_srcs[i] = frames[i].jpeg;
            u_items[i].src = frames[i].jpeg;
            u_items[i].dst = vram_dsts[i];
            u_items[i].opt = vopt;
            u_items[i].opt.force_backend = BackendId::CudaCompute;
        }
        bool async_dev_ok = cc.submit_batch_device_async(host_srcs, vram_dsts, vopt, vram_results) &&
                            cc.wait_batch_device_async();
        for (size_t i = 0; async_dev_ok && i < n; ++i) {
            std::vector<uint8_t> rb(frames[i].rgb.size(), kEdgeSentinel);
            const uint32_t row = frames[i].info.width * 3u;
            async_dev_ok = vram_results[i].ok() &&
                           cc.copy_device_to_host(rb.data(), row, vram_dsts[i].handle, vram_dsts[i].pitch_bytes,
                                                  row, frames[i].info.height) &&
                           rb == frames[i].rgb;
        }
        dec.decode_batch_device(u_items);
        for (size_t i = 0; async_dev_ok && i < n; ++i) {
            std::vector<uint8_t> rb(frames[i].rgb.size(), kEdgeSentinel);
            const uint32_t row = frames[i].info.width * 3u;
            async_dev_ok = u_items[i].result.ok() && u_items[i].result.actual_backend == BackendId::CudaCompute &&
                           cc.copy_device_to_host(rb.data(), row, vram_dsts[i].handle, vram_dsts[i].pitch_bytes,
                                                  row, frames[i].info.height) &&
                           rb == frames[i].rgb;
        }
        for (const auto& d : vram_dsts) cc.free_device(d.handle);
        for (const auto& s : vram_srcs) cc.free_device(s.handle);
        if (!mix_ok || !async_dev_ok) {
            std::cerr << "FAIL CUDA-SM VRAM->VRAM batch or async device batch\n";
            return false;
        }
    }

    // CUDA-SM DecodeRegion ROI (0 LSB exact across 4:2:0/4:2:2/4:4:4/4:4:0/Gray, Fancy/Box, Host & Device)
    {
        const struct {
            const char* name;
            DecodeRegion region;
            bool try_nv12;
        } roi_fixtures[]{
            {"edges_512_420.jpg", {13, 17, 111, 73}, false},
            {"edges_512_420.jpg", {16, 16, 128, 96}, true},
            {"edges_512_422.jpg", {7, 9, 95, 61}, false},
            {"edges_512_444.jpg", {11, 5, 83, 77}, false},
            {"texture_512_q85_440.jpg", {9, 11, 87, 65}, false},
            {"flat_gray_256.jpg", {4, 6, 71, 59}, true}
        };
        for (const auto& rf : roi_fixtures) {
            if (!fs::exists(corpus_dir / rf.name)) continue;
            const auto jpeg = load_corpus_file(corpus_dir, rf.name);
            ImageInfo rinfo{};
            if (!dec.probe_header(jpeg, rinfo).ok()) return false;
            const PixelFormat fmts[] = {PixelFormat::RGB24, PixelFormat::BGR24, PixelFormat::RGBA32,
                                        PixelFormat::BGRA32, PixelFormat::Gray8, PixelFormat::NV12, PixelFormat::NV21};
            for (PixelFormat fmt : fmts) {
                if ((fmt == PixelFormat::NV12 || fmt == PixelFormat::NV21) && !rf.try_nv12) continue;
                for (UpsampleMode up : {UpsampleMode::Fancy, UpsampleMode::Box}) {
                    const auto ropt = DecodeOptions{}.with_format(fmt).with_upsample(up)
                                          .with_region(rf.region).with_backend(BackendId::CudaCompute);
                    const auto lay = compute_output_layout(rinfo, ropt);
                    const auto dlay = compute_device_layout(rinfo, ropt);
                    std::vector<uint8_t> ref(lay.total_bytes, 0), hout(lay.total_bytes, kEdgeSentinel);
                    auto rsurf = HostSurface::from_contiguous(ref.data(), ref.size(), lay);
                    auto hsurf = HostSurface::from_contiguous(hout.data(), hout.size(), lay);
                    if (!dec.decode(jpeg, rsurf, ropt.with_backend(BackendId::Scalar)).ok()) return false;
                    const auto hres = dec.decode(jpeg, hsurf, ropt);
                    const uint64_t dptr = cc.alloc_device(dlay.total_bytes);
                    if (!dptr) return false;
                    OutputSurface dout{};
                    dout.kind = OutputKind::Device;
                    dout.device = DeviceSurface::from_cuda(dptr, dlay);
                    const auto dres = dec.decode_surface(jpeg, dout, ropt);
                    std::vector<uint8_t> dout_px(lay.total_bytes, kEdgeSentinel);
                    bool dcp = dres.ok();
                    for (uint8_t p = 0; dcp && p < dlay.num_planes; ++p) {
                        dcp = cc.copy_device_to_host(dout_px.data() + lay.planes[p].offset_bytes,
                                                     lay.planes[p].stride_bytes, dptr + dlay.planes[p].offset_bytes,
                                                     dlay.planes[p].stride_bytes, lay.planes[p].stride_bytes,
                                                     lay.planes[p].height);
                    }
                    cc.free_device(dptr);
                    if (!hres.ok() || hres.actual_backend != BackendId::CudaCompute || hout != ref ||
                        !dres.ok() || dres.actual_backend != BackendId::CudaCompute || !dcp || dout_px != ref) {
                        std::cerr << "FAIL CUDA-SM ROI 0-LSB " << rf.name << " fmt=" << int(fmt)
                                  << " up=" << int(up) << " hcode=" << int(hres.code)
                                  << " dcode=" << int(dres.code) << "\n";
                        return false;
                    }
                }
            }
        }
    }

    // CUDA-SM ColorSpace::Rgb and 4-component CMYK/YCCK (Host + Device + VRAM->VRAM, 0 LSB exact)
    {
        const struct {
            const char* name;
            bool is_cmyk;
        } color_fixtures[]{
            {"rgb_app14_256.jpg", false},
            {"wave_b/cmyk_seq.jpg", true},
            {"wave_b/ycck_seq.jpg", true}
        };
        for (const auto& cf : color_fixtures) {
            if (!fs::exists(corpus_dir / cf.name)) continue;
            const auto jpeg = load_corpus_file(corpus_dir, cf.name);
            ImageInfo cinfo{};
            if (!dec.probe_header(jpeg, cinfo).ok()) return false;
            const uint64_t vsrc_ptr = cc.alloc_device(jpeg.size());
            if (!vsrc_ptr || !cc.copy_host_to_device(vsrc_ptr, jpeg.size(), jpeg.data(), jpeg.size(), jpeg.size(), 1)) {
                if (vsrc_ptr) cc.free_device(vsrc_ptr);
                return false;
            }
            const auto vsrc = DeviceBufferView::from_cuda(vsrc_ptr, jpeg.size());
            for (PixelFormat fmt : {PixelFormat::RGB24, PixelFormat::BGR24, PixelFormat::RGBA32,
                                    PixelFormat::BGRA32, PixelFormat::Gray8, PixelFormat::CMYK32}) {
                if (fmt == PixelFormat::CMYK32 && !cf.is_cmyk) continue;
                const auto copt = DecodeOptions{}.with_format(fmt).with_backend(BackendId::CudaCompute);
                const auto lay = compute_output_layout(cinfo, copt);
                std::vector<uint8_t> ref(lay.total_bytes, 0), hout(lay.total_bytes, kEdgeSentinel),
                    dout_px(lay.total_bytes, kEdgeSentinel), vout_px(lay.total_bytes, kEdgeSentinel);
                auto rsurf = HostSurface::from_contiguous(ref.data(), ref.size(), lay);
                auto hsurf = HostSurface::from_contiguous(hout.data(), hout.size(), lay);
                if (!dec.decode(jpeg, rsurf, copt.with_backend(BackendId::Scalar)).ok()) {
                    cc.free_device(vsrc_ptr);
                    return false;
                }
                const auto hres = dec.decode(jpeg, hsurf, copt);
                const uint64_t dptr = cc.alloc_device(lay.total_bytes);
                if (!dptr) {
                    cc.free_device(vsrc_ptr);
                    return false;
                }
                OutputSurface dout{};
                dout.kind = OutputKind::Device;
                dout.device = DeviceSurface::from_cuda(dptr, lay);
                const auto dres = dec.decode_surface(jpeg, dout, copt);
                const bool dcp = dres.ok() && cc.copy_device_to_host(dout_px.data(), lay.total_bytes, dptr,
                                                                     lay.total_bytes, lay.total_bytes, 1);
                auto vdst = DeviceSurface::from_cuda(dptr, lay);
                const auto vres = cc.decode_vram_to_vram(vsrc, vdst, copt);
                const bool vcp = vres.ok() && cc.copy_device_to_host(vout_px.data(), lay.total_bytes, dptr,
                                                                     lay.total_bytes, lay.total_bytes, 1);
                cc.free_device(dptr);
                if (!hres.ok() || hres.actual_backend != BackendId::CudaCompute || hout != ref ||
                    !dres.ok() || dres.actual_backend != BackendId::CudaCompute || !dcp || dout_px != ref ||
                    !vres.ok() || vres.actual_backend != BackendId::CudaCompute || !vcp || vout_px != ref) {
                    std::cerr << "FAIL CUDA-SM color/CMYK 0-LSB " << cf.name << " fmt=" << int(fmt)
                              << " hcode=" << int(hres.code) << " dcode=" << int(dres.code)
                              << " vcode=" << int(vres.code) << "\n";
                    cc.free_device(vsrc_ptr);
                    return false;
                }
            }
            cc.free_device(vsrc_ptr);
        }
    }
    dec.close();
    cc.close();
    if (ok) std::cout << "[Test] CUDA-SM Compute Differential: PASS (0 LSB)\n";
    return ok;
}

} // namespace litejpeg::correctness
