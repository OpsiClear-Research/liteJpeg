#include "bench_common.hpp"

#include "../tests/support/io.hpp"
#include "../tests/support/turbojpeg_api.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <thread>

namespace fs = std::filesystem;

namespace litejpeg::bench {

namespace {

using test_support::load_corpus_file;
using test_support::read_file;

constexpr BenchMode kModes[] = {
    kDefaultMode,
    {"RGBA32 + Fancy", PixelFormat::RGBA32, UpsampleMode::Fancy, false},
    {"Scale 1/2 (RGB24 Fancy)", PixelFormat::RGB24, UpsampleMode::Fancy, false, 4},
    {"RGB24 + Box", PixelFormat::RGB24, UpsampleMode::Box, false},
    {"RGBA32 + Box", PixelFormat::RGBA32, UpsampleMode::Box, false},
    {"RGBA32 + Box + NT", PixelFormat::RGBA32, UpsampleMode::Box, true},
    {"PlanarYCbCr8", PixelFormat::PlanarYCbCr8, UpsampleMode::Fancy, false},
};

double bench_litejpeg(const std::vector<uint8_t>& jpg, int iters, litejpeg::BackendId backend,
                      int& out_w, int& out_h, litejpeg::DecodeProfileStats* out_stats = nullptr,
                      litejpeg::IExecutor* exec = nullptr, const BenchMode& mode = kDefaultMode) {
    litejpeg::MemoryPolicy mpol{};
    if (exec) mpol.soft_retain_bytes = 64ULL << 20;
    litejpeg::Decoder dec(nullptr, mpol, exec);
    litejpeg::DecodeOptions opt{};
    opt.format = mode.format;
    opt.upsample = mode.upsample;
    opt.scale = static_cast<litejpeg::ScaleFactor>(8 / mode.scale_num);
    opt.use_non_temporal_stores = mode.nt;
    opt.idct = litejpeg::IdctMode::ISlow;
    opt.force_backend = backend;

    litejpeg::ImageInfo info{};
    auto pr = dec.probe_header(jpg, info, opt);
    if (!pr.ok()) return -1.0;
    out_w = static_cast<int>(info.scaled_width);
    out_h = static_cast<int>(info.scaled_height);

    std::vector<uint8_t> dst;
    auto surf = make_host_output(info, mode.format, dst);

    // Warmup (+ optional stats on first warmup run)
    const auto warmup = dec.decode(jpg, surf, opt, nullptr, out_stats);
    if (!warmup.ok() || (mode.format == PixelFormat::PlanarYCbCr8 && warmup.actual_backend != backend)) return -1.0;
    for (int i = 0; i < 2; ++i) {
        if (!dec.decode(jpg, surf, opt).ok()) return -1.0;
    }

    return median_decode_ms(iters, [&] { return dec.decode(jpg, surf, opt).ok(); });
}

void bench_mt_threads(const fs::path& corpus_dir, uint32_t requested_threads) noexcept {
    litejpeg::ThreadPoolExecutor pool(requested_threads);
    const uint32_t n_threads = pool.max_concurrency();
    std::cout << "\n=== Multi-Thread Benchmark (" << pool.max_concurrency()
              << " threads, ISLOW + Fancy + RGB24, 0-LSB Exact) ===\n";

    const char* single_mt_files[] = {
        "texture_1080p_q85_420_rst_row.jpg",
        "texture_4k_q85_420_rst_row.jpg",
        "texture_1080p_q85_420.jpg",
        "texture_1080p_q95_420.jpg",
        "texture_4k_q85_420.jpg"
    };

    std::cout << std::left << std::setw(36) << "Single-Image (Mode)"
              << std::right << std::setw(12) << "Turbo-1T"
              << std::setw(12) << "Lite-1T"
              << std::setw(12) << ("Lite-" + std::to_string(n_threads) + "T")
              << std::setw(11) << "MT/1T"
              << std::setw(11) << "MT/Turbo\n";
    std::cout << std::string(94, '-') << "\n";

    for (const char* name : single_mt_files) {
        fs::path p = corpus_dir / name;
        if (!fs::exists(p)) continue;
        auto bytes = read_file(p);
        litejpeg::ImageInfo info{};
        litejpeg::Decoder pdec;
        if (!pdec.probe_header(bytes, info).ok()) continue;
        int w = 0, h = 0;
        const int iters = (info.width > 2000u) ? 20 : 60;
        const auto backend = best_cpu_backend(bytes);
        double t1  = bench_turbo(bytes, iters, w, h);
        double l1  = bench_litejpeg(bytes, iters, backend, w, h, nullptr, nullptr);
        double lmt = bench_litejpeg(bytes, iters, backend, w, h, nullptr, &pool);
        double mpix = (static_cast<double>(w) * h) / 1e6;
        std::cout << std::left << std::setw(36) << name
                  << std::right << std::fixed
                  << std::setw(11) << std::setprecision(1) << (mpix / (t1 / 1000.0)) << " "
                  << std::setw(11) << std::setprecision(1) << (mpix / (l1 / 1000.0)) << " "
                  << std::setw(11) << std::setprecision(1) << (mpix / (lmt / 1000.0)) << " "
                  << std::setw(10) << std::setprecision(2) << (l1 / lmt) << "x"
                  << std::setw(10) << std::setprecision(2) << (t1 / lmt) << "x  " << backend_name(backend) << "\n";
    }

    // Batch benchmark: 64 frames across N threads vs N libjpeg-turbo threads
    std::cout << "\n=== Batch Decode Throughput (64 frames at 1080p, 32 at 4K, " << pool.max_concurrency()
              << " threads, CPU vs libjpeg-turbo) ===\n";
    for (const char* bname : {"texture_1080p_q85_420.jpg", "texture_4k_q85_420.jpg"}) {
        fs::path p = corpus_dir / bname;
        if (!fs::exists(p)) continue;
        auto bytes = read_file(p);
        litejpeg::ImageInfo info{};
        litejpeg::Decoder pdec;
        if (!pdec.probe_header(bytes, info).ok()) continue;
        const auto backend = best_cpu_backend(bytes);
        const uint32_t batch_n = (info.width > 2000u) ? 32u : 64u;
        const size_t img_sz = static_cast<size_t>(info.width) * info.height * 3u;

        std::vector<std::vector<uint8_t>> outs(batch_n, std::vector<uint8_t>(img_sz));
        std::vector<litejpeg::BatchItem> items(batch_n);
        for (uint32_t i = 0; i < batch_n; ++i) {
            items[i].src = bytes;
            items[i].dst = litejpeg::HostSurface::from_packed(
                outs[i].data(), outs[i].size(), info.width, info.height, info.width * 3u,
                litejpeg::PixelFormat::RGB24);
            items[i].opt.force_backend = backend;
        }
        litejpeg::Decoder bdec(nullptr, {}, &pool);
        bdec.decode_batch(items); // warmup
        auto lt0 = std::chrono::steady_clock::now();
        bdec.decode_batch(items);
        auto lt1 = std::chrono::steady_clock::now();
        double l_ms = std::chrono::duration<double, std::milli>(lt1 - lt0).count();

        // Each Turbo worker has its own decompressor.
        std::vector<tjhandle> tj_handles(n_threads);
        for (uint32_t t = 0; t < n_threads; ++t) {
            tj_handles[t] = tj3Init(TJINIT_DECOMPRESS);
            tj3Set(tj_handles[t], TJPARAM_FASTDCT, 0);
            tj3Set(tj_handles[t], TJPARAM_FASTUPSAMPLE, 0);
            int w = 0, h = 0;
            tj3DecompressHeader(tj_handles[t], bytes.data(), bytes.size());
            w = tj3Get(tj_handles[t], TJPARAM_JPEGWIDTH);
            h = tj3Get(tj_handles[t], TJPARAM_JPEGHEIGHT);
            (void)w; (void)h;
        }
        auto run_turbo_batch = [&]() noexcept {
            std::atomic<uint32_t> idx{0};
            std::vector<std::thread> ts;
            ts.reserve(n_threads);
            for (uint32_t t = 0; t < n_threads; ++t) {
                ts.emplace_back([&, t]() noexcept {
                    for (;;) {
                        uint32_t k = idx.fetch_add(1u, std::memory_order_relaxed);
                        if (k >= batch_n) break;
                        tj3Decompress8(tj_handles[t], bytes.data(), bytes.size(),
                                       outs[k].data(), static_cast<int>(info.width * 3u), TJPF_RGB);
                    }
                });
            }
            for (auto& th : ts) th.join();
        };
        run_turbo_batch(); // warmup
        auto tt0 = std::chrono::steady_clock::now();
        run_turbo_batch();
        auto tt1 = std::chrono::steady_clock::now();
        double t_ms = std::chrono::duration<double, std::milli>(tt1 - tt0).count();
        for (auto h : tj_handles) tj3Destroy(h);

        const double total_mp = (static_cast<double>(info.width) * info.height * batch_n) / 1e6;
        const double t_mps = total_mp / (t_ms / 1000.0);
        const double l_mps = total_mp / (l_ms / 1000.0);
        std::cout << std::left << std::setw(32) << bname
                  << " | Turbo-" << n_threads << "T=" << std::fixed << std::setprecision(1) << t_mps << " MP/s"
                  << " | Lite-" << n_threads << "T (" << backend_name(backend) << ")=" << l_mps << " MP/s"
                  << " | Speedup=" << std::setprecision(2) << (t_ms / l_ms) << "x\n";
    }
}

bool bench_fast_batch(const char* name, const std::vector<uint8_t>& jpg,
                      const litejpeg::ImageInfo& info, uint32_t frames, uint32_t threads, PixelFormat format,
                      litejpeg::BackendId backend) {
    litejpeg::ThreadPoolExecutor pool(threads);
    if (pool.max_concurrency() != threads) {
        std::cerr << "Could not start " << threads << " benchmark threads\n";
        return false;
    }
    const int stride = static_cast<int>(info.width) * tjPixelSize[TJPF_RGBA];
    std::vector<std::vector<uint8_t>> outputs(frames);
    std::vector<litejpeg::BatchItem> items(frames);
    for (uint32_t i = 0; i < frames; ++i) {
        auto& item = items[i];
        item.src = jpg;
        item.opt.format = format;
        item.opt.upsample = UpsampleMode::Box;
        item.opt.force_backend = backend;
        item.dst = make_host_output(info, format, outputs[i]);
    }
    litejpeg::Decoder decoder(nullptr, {}, &pool);
    const double lite_ms = median_batch_ms([&] {
        decoder.decode_batch(items);
        return std::all_of(items.begin(), items.end(),
            [](const litejpeg::BatchItem& item) {
                return item.result.ok() && item.result.actual_backend == item.opt.force_backend;
            });
    });

    const double turbo_ms = turbo_batch_ms(pool, name, jpg, info, items, stride, TJPF_RGBA, true);
    const char* label = format == PixelFormat::PlanarYCbCr8 ? "PlanarYCbCr8" : "RGBA32 + Box (auto NT)";
    return print_fast_result(name, label, threads, frames,
        static_cast<double>(info.width) * info.height / 1e6, turbo_ms, lite_ms);
}

} // namespace

bool bench_fast_modes(const fs::path& corpus_dir, const std::string& ccd_label) {
    const bool run_32t = std::thread::hardware_concurrency() > 16u;
    std::cout << "\n=== Fast-Modes Benchmark (" << ccd_label << " 1T + "
              << (run_32t ? "16T/32T" : "16T") << " Batch, CPU vs libjpeg-turbo) ===\n";
    struct Input {
        const char* name;
        uint32_t batch_frames;
    };
    constexpr Input files[] = {
        {"texture_1080p_q85_420.jpg", 64}, {"texture_4k_q85_420.jpg", 32},
        {"texture_1080p_q85_422.jpg", 0}, {"multiscan_256_420.jpg", 64}
    };
    litejpeg::Decoder probe;
    for (const auto& [name, batch_frames] : files) {
        const auto jpg = load_corpus_file(corpus_dir, name);
        litejpeg::ImageInfo info{};
        if (!probe.probe_header(jpg, info).ok()) {
            std::cerr << "Could not read JPEG header for " << name << "\n";
            return false;
        }
        const int iters = info.width > 2000u ? 15 : 50;
        const auto backend = best_cpu_backend(jpg);
        std::cout << name << " CPU backend: " << backend_name(backend) << "\n";
        for (const BenchMode& mode : kModes) {
            int w = 0, h = 0;
            const double turbo_ms = bench_turbo(jpg, iters, w, h, mode);
            const double lite_ms = bench_litejpeg(jpg, iters, backend,
                                                  w, h, nullptr, nullptr, mode);
            if (!print_fast_result(name, mode.label, 1, 1, static_cast<double>(w) * h / 1e6,
                                   turbo_ms, lite_ms)) return false;
        }
        if (batch_frames > 0) {
            for (auto format : {PixelFormat::RGBA32, PixelFormat::PlanarYCbCr8}) {
                if (!bench_fast_batch(name, jpg, info, batch_frames, 16, format, backend)) return false;
                if (run_32t && !bench_fast_batch(name, jpg, info, batch_frames, 32, format, backend)) return false;
            }
        }
    }
    return true;
}

bool bench_1t_suite(const fs::path& corpus_dir, const std::string& ccd_label,
                    litejpeg::BackendId forced_backend) {
    std::cout << "\n=== Comprehensive 1T Benchmark Suite (" << ccd_label << ", CPU vs libjpeg-turbo";
    if (forced_backend != litejpeg::BackendId::Auto) {
        std::cout << " [" << backend_name(forced_backend) << "]";
    }
    std::cout << ") ===\n";
    auto run_case = [&](const char* name, const std::vector<uint8_t>& jpg, const BenchMode& mode, int iters) {
        if (jpg.empty()) return true;
        int w = 0, h = 0;
        const auto backend = (forced_backend != litejpeg::BackendId::Auto) ? forced_backend : best_cpu_backend(jpg);
        const double turbo_ms = bench_turbo(jpg, iters, w, h, mode);
        const double lite_ms = bench_litejpeg(jpg, iters, backend, w, h, nullptr, nullptr, mode);
        return print_fast_result(name, mode.label, 1, 1, static_cast<double>(w) * h / 1e6, turbo_ms, lite_ms);
    };

    const BenchMode fancy_rgb{"RGB24 Fancy", PixelFormat::RGB24, UpsampleMode::Fancy, false, 8};
    const BenchMode fancy_rgba{"RGBA32 Fancy", PixelFormat::RGBA32, UpsampleMode::Fancy, false, 8};
    const BenchMode box_rgb{"RGB24 Box", PixelFormat::RGB24, UpsampleMode::Box, false, 8};
    const BenchMode box_rgba{"RGBA32 Box", PixelFormat::RGBA32, UpsampleMode::Box, false, 8};
    const BenchMode planar{"PlanarYCbCr8", PixelFormat::PlanarYCbCr8, UpsampleMode::Fancy, false, 8};
    const BenchMode scale_1_2{"Scale 1/2 RGB24", PixelFormat::RGB24, UpsampleMode::Fancy, false, 4};
    const BenchMode scale_1_4{"Scale 1/4 RGB24", PixelFormat::RGB24, UpsampleMode::Fancy, false, 2};
    const BenchMode scale_1_8{"Scale 1/8 RGB24", PixelFormat::RGB24, UpsampleMode::Fancy, false, 1};

    for (const char* name : {"texture_1080p_q50_420.jpg", "texture_1080p_q85_420.jpg", "texture_1080p_q95_420.jpg",
                             "texture_1080p_q85_420_opt.jpg", "texture_1080p_q85_420_rst_row.jpg",
                             "texture_1080p_q85_422.jpg", "texture_1080p_q85_444.jpg",
                             "texture_4k_q85_420.jpg", "texture_4k_q85_420_rst_row.jpg",
                             "multiscan_256_420.jpg"}) {
        const auto jpg = load_corpus_file(corpus_dir, name);
        if (jpg.empty()) continue;
        const bool is_4k = std::string_view(name).find("_4k_") != std::string_view::npos;
        const bool is_small = std::string_view(name).find("_256_") != std::string_view::npos;
        const int iters = is_4k ? 15 : (is_small ? 200 : 50);

        if (!run_case(name, jpg, fancy_rgb, iters)) return false;
        if (std::string_view(name) == "texture_1080p_q85_420.jpg" ||
            std::string_view(name) == "texture_1080p_q85_420_rst_row.jpg" ||
            std::string_view(name) == "texture_1080p_q85_444.jpg") {
            if (!run_case(name, jpg, fancy_rgba, iters) ||
                !run_case(name, jpg, box_rgb, iters) ||
                !run_case(name, jpg, box_rgba, iters) ||
                !run_case(name, jpg, planar, iters)) return false;
        }
        if (std::string_view(name) == "texture_1080p_q85_420.jpg" ||
            std::string_view(name) == "texture_1080p_q85_422.jpg" ||
            std::string_view(name) == "texture_1080p_q85_444.jpg") {
            if (!run_case(name, jpg, scale_1_2, iters) ||
                !run_case(name, jpg, scale_1_4, iters) ||
                !run_case(name, jpg, scale_1_8, iters)) return false;
        }
    }

    // Generate an in-memory 1080p progressive JPEG from texture_1080p_q85_420.jpg to benchmark 1T progressive.
    const auto base_jpg = load_corpus_file(corpus_dir, "texture_1080p_q85_420.jpg");
    if (!base_jpg.empty()) {
        int w = 0, h = 0;
        tjhandle td = tj3Init(TJINIT_DECOMPRESS);
        std::vector<uint8_t> rgb;
        if (td && tj3DecompressHeader(td, base_jpg.data(), base_jpg.size()) == 0) {
            w = tj3Get(td, TJPARAM_JPEGWIDTH);
            h = tj3Get(td, TJPARAM_JPEGHEIGHT);
            rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
            if (tj3Decompress8(td, base_jpg.data(), base_jpg.size(), rgb.data(), w * 3, TJPF_RGB) != 0) rgb.clear();
        }
        if (td) tj3Destroy(td);
        if (!rgb.empty()) {
            tjhandle tc = tj3Init(TJINIT_COMPRESS);
            unsigned char* pbuf = nullptr;
            size_t psz = 0;
            if (tc &&
                tj3Set(tc, TJPARAM_QUALITY, 85) == 0 &&
                tj3Set(tc, TJPARAM_SUBSAMP, TJSAMP_420) == 0 &&
                tj3Set(tc, TJPARAM_PROGRESSIVE, 1) == 0 &&
                tj3Compress8(tc, rgb.data(), w, w * 3, h, TJPF_RGB, &pbuf, &psz) == 0 && pbuf) {
                std::vector<uint8_t> prog_jpg(pbuf, pbuf + psz);
                tj3Free(pbuf);
                pbuf = nullptr;
                if (!run_case("texture_1080p_q85_420_prog (mem)", prog_jpg, fancy_rgb, 30)) {
                    if (tc) tj3Destroy(tc);
                    return false;
                }
            }
            if (pbuf) tj3Free(pbuf);
            if (tc) tj3Destroy(tc);
        }
    }
    return true;
}

bool bench_secondary_1t(const fs::path& corpus_dir, const std::string& ccd_label) {
    std::cout << "\n=== Secondary 1T Benchmark Suite (" << ccd_label << ", CPU vs libjpeg-turbo) ===\n";

    auto bench_lite_opt = [](const std::vector<uint8_t>& jpg, int iters,
                             const litejpeg::DecodeOptions& base_opt,
                             int& out_w, int& out_h) noexcept -> double {
        litejpeg::Decoder dec;
        litejpeg::DecodeOptions opt = base_opt;
        if (opt.force_backend == litejpeg::BackendId::Auto) {
            opt.force_backend = best_cpu_backend(jpg);
        }
        litejpeg::ImageInfo info{};
        if (!dec.probe_header(jpg, info, opt).ok()) return -1.0;
        const auto layout = litejpeg::compute_output_layout(info, opt);
        if (layout.num_planes == 0u || layout.total_bytes == 0u) return -1.0;
        out_w = static_cast<int>(layout.width);
        out_h = static_cast<int>(layout.height);
        std::vector<uint8_t> dst(layout.total_bytes);
        auto surf = litejpeg::HostSurface::from_contiguous(dst.data(), dst.size(), layout);
        for (int i = 0; i < 3; ++i) {
            if (!dec.decode(jpg, surf, opt).ok()) return -1.0;
        }
        return median_decode_ms(iters, [&] { return dec.decode(jpg, surf, opt).ok(); });
    };

    auto bench_turbo_prec = [](const std::vector<uint8_t>& jpg, int iters, int prec, int tj_pf,
                               litejpeg::UpsampleMode upsample, int scale_num,
                               int& out_w, int& out_h) noexcept -> double {
        tjhandle tj = tj3Init(TJINIT_DECOMPRESS);
        if (!tj) return -1.0;
        if (tj3DecompressHeader(tj, jpg.data(), jpg.size()) != 0 ||
            tj3Set(tj, TJPARAM_FASTDCT, 0) != 0 ||
            tj3Set(tj, TJPARAM_FASTUPSAMPLE, upsample == UpsampleMode::Box) != 0) {
            tj3Destroy(tj);
            return -1.0;
        }
        int w = tj3Get(tj, TJPARAM_JPEGWIDTH);
        int h = tj3Get(tj, TJPARAM_JPEGHEIGHT);
        if (scale_num != 8) {
            const tjscalingfactor factor{1, 8 / scale_num};
            if (tj3SetScalingFactor(tj, factor) != 0) {
                tj3Destroy(tj);
                return -1.0;
            }
            w = TJSCALED(w, factor);
            h = TJSCALED(h, factor);
        }
        out_w = w;
        out_h = h;
        const size_t n_samples = static_cast<size_t>(w) * static_cast<size_t>(h) *
                                 static_cast<size_t>(tjPixelSize[tj_pf]);
        std::vector<uint8_t> dst8(prec == 8 ? n_samples : 0u);
        std::vector<short> dst12(prec == 12 ? n_samples : 0u);
        std::vector<unsigned short> dst16(prec == 16 ? n_samples : 0u);
        auto decomp = [&]() -> int {
            if (prec == 8) return tj3Decompress8(tj, jpg.data(), jpg.size(), dst8.data(), 0, tj_pf);
            if (prec == 12) return tj3Decompress12(tj, jpg.data(), jpg.size(), dst12.data(), 0, tj_pf);
            return tj3Decompress16(tj, jpg.data(), jpg.size(), dst16.data(), 0, tj_pf);
        };
        for (int i = 0; i < 3; ++i) {
            if (decomp() != 0) {
                tj3Destroy(tj);
                return -1.0;
            }
        }
        const double ms = median_decode_ms(iters, [&] { return decomp() == 0; });
        tj3Destroy(tj);
        return ms;
    };

    auto print_lite_only = [](const char* name, const char* mode, int w, int h, double lite_ms,
                              const char* extra = nullptr, double ref_ms = 0.0) -> bool {
        if (lite_ms <= 0.0) {
            std::cerr << "Lite decode failed for " << name << " (" << mode << ")\n";
            return false;
        }
        const double mpix = (static_cast<double>(w) * h) / 1e6;
        std::cout << name << " | " << mode << " | 1T"
                  << std::fixed << std::setprecision(1) << " | Lite=" << (mpix * 1000.0 / lite_ms)
                  << " MP/s (" << std::setprecision(3) << lite_ms << " ms)";
        if (extra && ref_ms > 0.0) {
            std::cout << " | " << extra << "=" << std::setprecision(2) << (lite_ms / ref_ms) << "x base";
        }
        std::cout << "\n";
        return true;
    };

    const auto base_jpg = load_corpus_file(corpus_dir, "texture_1080p_q85_420.jpg");
    if (base_jpg.empty()) {
        std::cerr << "Missing texture_1080p_q85_420.jpg in corpus\n";
        return false;
    }

    int base_w = 0, base_h = 0;
    std::vector<uint8_t> rgb8, gray8;
    {
        tjhandle td = tj3Init(TJINIT_DECOMPRESS);
        if (!td || tj3DecompressHeader(td, base_jpg.data(), base_jpg.size()) != 0) {
            if (td) tj3Destroy(td);
            return false;
        }
        base_w = tj3Get(td, TJPARAM_JPEGWIDTH);
        base_h = tj3Get(td, TJPARAM_JPEGHEIGHT);
        rgb8.resize(static_cast<size_t>(base_w) * static_cast<size_t>(base_h) * 3u);
        gray8.resize(static_cast<size_t>(base_w) * static_cast<size_t>(base_h));
        if (tj3Decompress8(td, base_jpg.data(), base_jpg.size(), rgb8.data(), 0, TJPF_RGB) != 0 ||
            tj3Decompress8(td, base_jpg.data(), base_jpg.size(), gray8.data(), 0, TJPF_GRAY) != 0) {
            tj3Destroy(td);
            return false;
        }
        tj3Destroy(td);
    }

    std::vector<short> rgb12(rgb8.size());
    std::vector<unsigned short> rgb16(rgb8.size());
    for (size_t i = 0; i < rgb8.size(); ++i) {
        const unsigned v = rgb8[i];
        rgb12[i] = static_cast<short>((v << 4) | (v >> 4));
        rgb16[i] = static_cast<unsigned short>(v * 257u);
    }

    auto compress_8 = [&](int subsamp, int quality, int prog, int arith, int lossless, int psv,
                          const uint8_t* pixels, int tj_pf) -> std::vector<uint8_t> {
        tjhandle tc = tj3Init(TJINIT_COMPRESS);
        unsigned char* buf = nullptr;
        size_t sz = 0;
        std::vector<uint8_t> out;
        if (tc) {
            tj3Set(tc, TJPARAM_PRECISION, 8);
            tj3Set(tc, TJPARAM_SUBSAMP, subsamp);
            if (!lossless) tj3Set(tc, TJPARAM_QUALITY, quality);
            tj3Set(tc, TJPARAM_PROGRESSIVE, prog);
            tj3Set(tc, TJPARAM_ARITHMETIC, arith);
            tj3Set(tc, TJPARAM_LOSSLESS, lossless);
            if (lossless) tj3Set(tc, TJPARAM_LOSSLESSPSV, psv);
            if (tj3Compress8(tc, pixels, base_w, 0, base_h, tj_pf, &buf, &sz) == 0 && buf) {
                out.assign(buf, buf + sz);
            }
            if (buf) tj3Free(buf);
            tj3Destroy(tc);
        }
        return out;
    };

    auto compress_12 = [&](int subsamp, int quality, int lossless, int psv) -> std::vector<uint8_t> {
        tjhandle tc = tj3Init(TJINIT_COMPRESS);
        unsigned char* buf = nullptr;
        size_t sz = 0;
        std::vector<uint8_t> out;
        if (tc) {
            tj3Set(tc, TJPARAM_PRECISION, 12);
            tj3Set(tc, TJPARAM_SUBSAMP, subsamp);
            if (!lossless) tj3Set(tc, TJPARAM_QUALITY, quality);
            tj3Set(tc, TJPARAM_LOSSLESS, lossless);
            if (lossless) tj3Set(tc, TJPARAM_LOSSLESSPSV, psv);
            if (tj3Compress12(tc, rgb12.data(), base_w, 0, base_h, TJPF_RGB, &buf, &sz) == 0 && buf) {
                out.assign(buf, buf + sz);
            }
            if (buf) tj3Free(buf);
            tj3Destroy(tc);
        }
        return out;
    };

    auto compress_16 = [&](int psv) -> std::vector<uint8_t> {
        tjhandle tc = tj3Init(TJINIT_COMPRESS);
        unsigned char* buf = nullptr;
        size_t sz = 0;
        std::vector<uint8_t> out;
        if (tc) {
            tj3Set(tc, TJPARAM_PRECISION, 16);
            tj3Set(tc, TJPARAM_SUBSAMP, TJSAMP_444);
            tj3Set(tc, TJPARAM_LOSSLESS, 1);
            tj3Set(tc, TJPARAM_LOSSLESSPSV, psv);
            if (tj3Compress16(tc, rgb16.data(), base_w, 0, base_h, TJPF_RGB, &buf, &sz) == 0 && buf) {
                out.assign(buf, buf + sz);
            }
            if (buf) tj3Free(buf);
            tj3Destroy(tc);
        }
        return out;
    };

    // 1. 12-bit DCT (SOF1)
    std::cout << "--- 12-bit DCT (SOF1, 1080p) ---\n";
    {
        const auto jpg12_420 = compress_12(TJSAMP_420, 85, 0, 0);
        const auto jpg12_444 = compress_12(TJSAMP_444, 85, 0, 0);
        if (jpg12_420.empty() || jpg12_444.empty()) return false;

        struct Case12 { const char* name; const char* label; const std::vector<uint8_t>* jpg; PixelFormat fmt; UpsampleMode up; int scale_num; };
        const Case12 cases[] = {
            {"12bit_1080p_q85_420 (mem)", "RGB48 Fancy", &jpg12_420, PixelFormat::RGB48, UpsampleMode::Fancy, 8},
            {"12bit_1080p_q85_420 (mem)", "RGB48 Box", &jpg12_420, PixelFormat::RGB48, UpsampleMode::Box, 8},
            {"12bit_1080p_q85_420 (mem)", "RGB24 Fancy", &jpg12_420, PixelFormat::RGB24, UpsampleMode::Fancy, 8},
            {"12bit_1080p_q85_420 (mem)", "Scale 1/2 RGB48", &jpg12_420, PixelFormat::RGB48, UpsampleMode::Fancy, 4},
            {"12bit_1080p_q85_420 (mem)", "Scale 1/4 RGB48", &jpg12_420, PixelFormat::RGB48, UpsampleMode::Fancy, 2},
            {"12bit_1080p_q85_444 (mem)", "RGB48 Fancy", &jpg12_444, PixelFormat::RGB48, UpsampleMode::Fancy, 8},
        };
        for (const auto& c : cases) {
            const auto opt = DecodeOptions{}.with_format(c.fmt).with_upsample(c.up).with_scale(static_cast<ScaleFactor>(8 / c.scale_num));
            int w = 0, h = 0;
            const double l_ms = bench_lite_opt(*c.jpg, 25, opt, w, h);
            if (c.fmt == PixelFormat::RGB24) {
                if (!print_lite_only(c.name, c.label, w, h, l_ms)) return false;
            } else {
                int tw = 0, th = 0;
                const double t_ms = bench_turbo_prec(*c.jpg, 25, 12, TJPF_RGB, c.up, c.scale_num, tw, th);
                if (!print_fast_result(c.name, c.label, 1, 1, static_cast<double>(w) * h / 1e6, t_ms, l_ms)) return false;
            }
        }
    }

    // 2. EXIF Orientation (inject 32-byte little-endian EXIF APP1 right after FF D8)
    std::cout << "--- EXIF Orientation (1080p) ---\n";
    {
        auto inject_exif = [&](uint8_t orientation) {
            const uint8_t app1[32] = {
                0xFF, 0xE1, 0x00, 0x1E,
                'E', 'x', 'i', 'f', 0x00, 0x00,
                'I', 'I', 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00,
                0x01, 0x00,
                0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, orientation, 0x00, 0x00, 0x00
            };
            std::vector<uint8_t> out;
            out.reserve(base_jpg.size() + sizeof(app1));
            out.insert(out.end(), base_jpg.begin(), base_jpg.begin() + 2);
            out.insert(out.end(), app1, app1 + sizeof(app1));
            out.insert(out.end(), base_jpg.begin() + 2, base_jpg.end());
            return out;
        };
        int rw = 0, rh = 0;
        const double ref_rgb24 = bench_lite_opt(base_jpg, 40, DecodeOptions{}.with_format(PixelFormat::RGB24), rw, rh);
        const double ref_rgba = bench_lite_opt(base_jpg, 40, DecodeOptions{}.with_format(PixelFormat::RGBA32), rw, rh);
        const double ref_rgb48 = bench_lite_opt(base_jpg, 40, DecodeOptions{}.with_format(PixelFormat::RGB48), rw, rh);
        struct OrientCase { uint8_t ori; PixelFormat fmt; const char* label; double ref_ms; };
        const OrientCase ocases[] = {
            {2u, PixelFormat::RGB24, "Orient 2 RGB24", ref_rgb24},
            {3u, PixelFormat::RGBA32, "Orient 3 RGBA32", ref_rgba},
            {6u, PixelFormat::RGB24, "Orient 6 RGB24", ref_rgb24},
            {6u, PixelFormat::RGBA32, "Orient 6 RGBA32", ref_rgba},
            {8u, PixelFormat::RGB24, "Orient 8 RGB24", ref_rgb24},
            {6u, PixelFormat::RGB48, "Orient 6 RGB48", ref_rgb48},
        };
        for (const auto& oc : ocases) {
            const auto ojpg = inject_exif(oc.ori);
            int w = 0, h = 0;
            const double l_ms = bench_lite_opt(ojpg, 40, DecodeOptions{}.with_format(oc.fmt).with_auto_orient(true), w, h);
            if (!print_lite_only("texture_1080p_q85_420+exif", oc.label, w, h, l_ms, "vs_no_orient", oc.ref_ms)) return false;
        }
    }

    // 3. Arithmetic (SOF9 & SOF10)
    std::cout << "--- Arithmetic (SOF9 / SOF10, 1080p) ---\n";
    {
        const auto jpg_sof9 = compress_8(TJSAMP_420, 85, 0, 1, 0, 0, rgb8.data(), TJPF_RGB);
        const auto jpg_sof10 = compress_8(TJSAMP_420, 85, 1, 1, 0, 0, rgb8.data(), TJPF_RGB);
        if (jpg_sof9.empty() || jpg_sof10.empty()) return false;
        for (const auto& [nm, jpg_a, it] : {
                 std::tuple{"arith_sof9_1080p_420 (mem)", &jpg_sof9, 20},
                 std::tuple{"arith_sof10_1080p_420 (mem)", &jpg_sof10, 15}}) {
            int w = 0, h = 0, tw = 0, th = 0;
            const double t_ms = bench_turbo_prec(*jpg_a, it, 8, TJPF_RGB, UpsampleMode::Fancy, 8, tw, th);
            const double l_ms = bench_lite_opt(*jpg_a, it, DecodeOptions{}.with_format(PixelFormat::RGB24), w, h);
            if (!print_fast_result(nm, "RGB24 Fancy", 1, 1, static_cast<double>(w) * h / 1e6, t_ms, l_ms)) return false;
        }
        int rw = 0, rh = 0;
        const auto roi_opt = DecodeOptions{}.with_format(PixelFormat::RGB24).with_region({0u, 0u, 1920u, 128u});
        const double l_roi_ms = bench_lite_opt(jpg_sof9, 30, roi_opt, rw, rh);
        if (!print_lite_only("arith_sof9_1080p_420 (mem)", "ROI 1920x128 RGB24 Fancy", rw, rh, l_roi_ms)) return false;
    }

    // 4. Lossless (SOF3)
    std::cout << "--- Lossless (SOF3, 1080p) ---\n";
    {
        const auto ll8_rgb_1 = compress_8(TJSAMP_444, 0, 0, 0, 1, 1, rgb8.data(), TJPF_RGB);
        const auto ll8_rgb_4 = compress_8(TJSAMP_444, 0, 0, 0, 1, 4, rgb8.data(), TJPF_RGB);
        const auto ll8_rgb_7 = compress_8(TJSAMP_444, 0, 0, 0, 1, 7, rgb8.data(), TJPF_RGB);
        const auto ll8_gray_1 = compress_8(TJSAMP_GRAY, 0, 0, 0, 1, 1, gray8.data(), TJPF_GRAY);
        const auto ll12_rgb_4 = compress_12(TJSAMP_444, 0, 1, 4);
        const auto ll16_rgb_1 = compress_16(1);
        struct LlCase { const char* name; const char* mode; const std::vector<uint8_t>* jpg; int prec; int tj_pf; PixelFormat fmt; int iters; };
        const LlCase lcases[] = {
            {"lossless_1080p_8bit_rgb_psv1", "RGB24", &ll8_rgb_1, 8, TJPF_RGB, PixelFormat::RGB24, 10},
            {"lossless_1080p_8bit_rgb_psv4", "RGB24", &ll8_rgb_4, 8, TJPF_RGB, PixelFormat::RGB24, 10},
            {"lossless_1080p_8bit_rgb_psv7", "RGB24", &ll8_rgb_7, 8, TJPF_RGB, PixelFormat::RGB24, 10},
            {"lossless_1080p_8bit_gray_psv1", "Gray8", &ll8_gray_1, 8, TJPF_GRAY, PixelFormat::Gray8, 15},
            {"lossless_1080p_12bit_rgb_psv4", "RGB48", &ll12_rgb_4, 12, TJPF_RGB, PixelFormat::RGB48, 10},
            {"lossless_1080p_16bit_rgb_psv1", "RGB48", &ll16_rgb_1, 16, TJPF_RGB, PixelFormat::RGB48, 10},
        };
        for (const auto& lc : lcases) {
            if (lc.jpg->empty()) return false;
            int w = 0, h = 0, tw = 0, th = 0;
            const double t_ms = bench_turbo_prec(*lc.jpg, lc.iters, lc.prec, lc.tj_pf, UpsampleMode::Fancy, 8, tw, th);
            const double l_ms = bench_lite_opt(*lc.jpg, lc.iters, DecodeOptions{}.with_format(lc.fmt), w, h);
            if (!print_fast_result(lc.name, lc.mode, 1, 1, static_cast<double>(w) * h / 1e6, t_ms, l_ms)) return false;
        }
    }

    // 5. Buffered Row Ops & No-Reparse
    std::cout << "--- Buffered Row Ops & Streaming-Decline Header Reuse ---\n";
    {
        int w = 0, h = 0, tw = 0, th = 0;
        const double t_roi = bench_turbo(base_jpg, 40, tw, th, kDefaultMode);
        const double l_rgb48 = bench_lite_opt(base_jpg, 40, DecodeOptions{}.with_format(PixelFormat::RGB48), w, h);
        if (!print_lite_only("texture_1080p_q85_420.jpg", "RGB48 Fancy (reconstruct_component_rows)", w, h, l_rgb48)) return false;
        const double l_roi_full = bench_lite_opt(base_jpg, 40, DecodeOptions{}.with_format(PixelFormat::RGB24).with_region({0u, 0u, 1920u, 1080u}), w, h);
        if (!print_fast_result("texture_1080p_q85_420.jpg", "Full ROI RGB24 Fancy (component_rows)", 1, 1, static_cast<double>(w) * h / 1e6, t_roi, l_roi_full)) return false;

        for (const auto& [fn, it] : {std::pair{"texture_512_q85_440.jpg", 120}, std::pair{"multiscan_256_420.jpg", 200}}) {
            const auto j = load_corpus_file(corpus_dir, fn);
            if (j.empty()) continue;
            const double tm = bench_turbo(j, it, tw, th, kDefaultMode);
            const double lm = bench_lite_opt(j, it, DecodeOptions{}.with_format(PixelFormat::RGB24), w, h);
            if (!print_fast_result(fn, "RGB24 Fancy (stream-decline)", 1, 1, static_cast<double>(w) * h / 1e6, tm, lm)) return false;
        }
    }

    return true;
}

void bench_mt(const fs::path& corpus_dir) {
    const auto& dcaps = litejpeg::probe_device_capabilities();
    std::cout << "[HW Probe] Vulkan=" << (dcaps.has_vulkan_runtime ? "yes" : "no")
              << " (devs=" << dcaps.vulkan_device_count << ", gpu=\""
              << (dcaps.primary_gpu_name[0] ? dcaps.primary_gpu_name : "none") << "\")"
              << " | D3D12=" << (dcaps.has_d3d12_runtime ? "yes" : "no")
              << " | CUDA=" << (dcaps.has_cuda_runtime ? "yes" : "no")
              << " | nvJPEG=" << (dcaps.has_nvjpeg_runtime ? "yes" : "no") << "\n";

    const uint32_t hw = std::thread::hardware_concurrency();
    bench_mt_threads(corpus_dir, std::clamp(hw, 1u, 16u));
    if (hw > 16u) bench_mt_threads(corpus_dir, std::min(hw, 32u));
}

int run_turbo_nosimd_probe(const fs::path& path, [[maybe_unused]] std::span<char*> affinity_flags) {
#if defined(_WIN32)
    _putenv_s("JSIMD_FORCENONE", "1");
    for (const char* flag : affinity_flags) {
        if (std::string_view(flag) == "--ccd0") pin_bench_thread(0x0001ULL);
        else if (std::string_view(flag) == "--ccd1") pin_bench_thread(0x10000ULL);
    }
#else
    setenv("JSIMD_FORCENONE", "1", 1);
#endif
    auto bytes = read_file(path);
    int w = 0, h = 0;
    double ms = bench_turbo(bytes, 20, w, h);
    std::cout << ms << "\n";
    return 0;
}

int bench_single_frame(const fs::path& corpus_dir, const std::string& ccd_label,
                       const std::string& ccd_flag, [[maybe_unused]] const char* executable) {
    // Verify libjpeg-turbo SIMD is genuinely active by comparing normal vs JSIMD_FORCENONE=1.
    auto probe_file = corpus_dir / "texture_1080p_q85_420.jpg";
    if (fs::exists(probe_file)) {
        auto bytes = read_file(probe_file);
        int pw = 0, ph = 0;
        double ms_simd = bench_turbo(bytes, 30, pw, ph);

#if defined(_WIN32)
        const auto self_exe = bench_executable_path();
        // Wrap entire command in outer quotes because _popen executes via cmd.exe /c
        std::string cmd = "\"\"" + self_exe + "\" --turbo-only-nosimd-probe \"" +
                          probe_file.string() + "\" " + ccd_flag + "\"";
        FILE* pipe = _popen(cmd.c_str(), "r");
#else
        std::string self_exe = executable;
        std::string cmd = "\"" + self_exe + "\" --turbo-only-nosimd-probe \"" +
                          probe_file.string() + "\" " + ccd_flag;
        FILE* pipe = popen(cmd.c_str(), "r");
#endif
        double ms_nosimd = 0.0;
        if (pipe) {
            char buf[128]{};
            if (std::fgets(buf, sizeof(buf), pipe)) {
                ms_nosimd = std::atof(buf);
            }
#if defined(_WIN32)
            _pclose(pipe);
#else
            pclose(pipe);
#endif
        }
        if (ms_nosimd <= 0.0 || ms_simd <= 0.0) {
            std::cerr << "ERROR: Failed to run JSIMD_FORCENONE verification probe!\n";
            return 1;
        }
        double simd_ratio = ms_nosimd / ms_simd;
        std::cout << "[SIMD Verify] libjpeg-turbo 1080p ISLOW+Fancy: SIMD="
                  << std::fixed << std::setprecision(2) << ms_simd
                  << " ms vs JSIMD_FORCENONE=" << ms_nosimd
                  << " ms (SIMD speedup=" << simd_ratio << "x)\n";
        if (simd_ratio < 1.5) {
            std::cerr << "ERROR: libjpeg-turbo SIMD speedup is <1.5x (SIMD may not be active)!\n";
            return 1;
        }
    }

    const char* bench_files[] = {
        "flat_gray_256.jpg",
        "flat_color_512.jpg",
        "texture_1080p_q50_420.jpg",
        "texture_1080p_q85_420.jpg",
        "texture_1080p_q95_420.jpg",
        "texture_1080p_q85_420_opt.jpg",
        "texture_1080p_q85_420_rst_row.jpg",
        "texture_1080p_q85_422.jpg",
        "texture_1080p_q85_444.jpg",
        "texture_1080p_q85_gray.jpg",
        "texture_4k_q85_420.jpg"
    };

    litejpeg::BackendId best = litejpeg::BackendId::Scalar;
    for (const char* name : bench_files) {
        const auto sample = load_corpus_file(corpus_dir, name);
        if (!sample.empty()) {
            best = best_cpu_backend(sample);
            break;
        }
    }
    const auto baseline = best == litejpeg::BackendId::Avx512 ? litejpeg::BackendId::Avx2 : litejpeg::BackendId::Scalar;
    std::cout << "\n=== Single-Thread Benchmark (" << ccd_label << ", ISLOW + Fancy + RGB24, 0-LSB Exact) ===\n";
    std::cout << std::left << std::setw(34) << "Image"
              << std::right << std::setw(8) << "B/px"
              << std::setw(12) << "Turbo(MP/s)"
              << std::setw(12) << (std::string(backend_name(baseline)) + "(MP/s)")
              << std::setw(13) << (std::string(backend_name(best)) + "(MP/s)")
              << std::setw(11) << (std::string(backend_name(baseline)) + "/T")
              << std::setw(11) << (std::string(backend_name(best)) + "/T")
              << std::setw(10) << "DC%"
              << std::setw(10) << "Pair%" << "\n";
    std::cout << std::string(121, '-') << "\n";

    litejpeg::Decoder probe_dec;
    for (const char* name : bench_files) {
        fs::path p = corpus_dir / name;
        if (!fs::exists(p)) continue;
        auto bytes = read_file(p);
        litejpeg::ImageInfo pinfo{};
        probe_dec.probe_header(bytes, pinfo);
        const uint64_t px = static_cast<uint64_t>(pinfo.width) * pinfo.height;
        int iters = (px > 4000000ULL) ? 15 : (px < 500000ULL) ? 300 : 50;
        int w = 0, h = 0;
        double t_ms   = bench_turbo(bytes, iters, w, h);
        litejpeg::DecodeProfileStats stats{};
        const double best_ms = bench_litejpeg(bytes, iters, best, w, h, &stats);
        const double baseline_ms = baseline == best ? best_ms : bench_litejpeg(bytes, iters, baseline, w, h);
        if (t_ms <= 0 || best_ms <= 0 || baseline_ms <= 0) {
            std::cerr << "Decode failed for " << name << "\n";
            return 1;
        }
        double mpix   = (static_cast<double>(w) * h) / 1e6;
        double bpp    = static_cast<double>(bytes.size()) / (static_cast<double>(w) * h);

        double t_mps  = mpix / (t_ms / 1000.0);
        const double baseline_mps = mpix * 1000.0 / baseline_ms;
        const double best_mps = mpix * 1000.0 / best_ms;
        double dc_pct = stats.blocks_total ? (100.0 * static_cast<double>(stats.blocks_dc_only) / static_cast<double>(stats.blocks_total)) : 0.0;
        double pr_pct = stats.ac_lookups   ? (100.0 * static_cast<double>(stats.ac_pair_hits) / static_cast<double>(stats.ac_lookups)) : 0.0;

        std::cout << std::left << std::setw(34) << name
                  << std::right << std::fixed
                  << std::setw(8)  << std::setprecision(3) << bpp
                  << std::setw(12) << std::setprecision(1) << t_mps
                  << std::setw(12) << std::setprecision(1) << baseline_mps
                  << std::setw(13) << std::setprecision(1) << best_mps
                  << std::setw(10) << std::setprecision(2) << (t_ms / baseline_ms) << "x"
                  << std::setw(10) << std::setprecision(2) << (t_ms / best_ms) << "x"
                  << std::setw(9)  << std::setprecision(1) << dc_pct << "%"
                  << std::setw(9)  << std::setprecision(1) << pr_pct << "%\n";
    }
    return 0;
}

} // namespace litejpeg::bench
