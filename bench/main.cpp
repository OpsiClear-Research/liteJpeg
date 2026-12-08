#include "bench_common.hpp"

#include <iostream>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    using namespace litejpeg::bench;

    if (argc >= 3 && std::string(argv[1]) == "--turbo-only-nosimd-probe") {
        return run_turbo_nosimd_probe(argv[2], {argv + 3, static_cast<size_t>(argc - 3)});
    }

    if (argc < 2) {
        std::cerr << "Usage: litejpeg_bench <corpus_dir> [--ccd0|--ccd1] [--mt] [--fast-modes] [--1t-suite] [--secondary-1t] [--backend=sse41|avx2|avx512|scalar] [--gpu] [--efficiency] [--traffic]\n";
        return 1;
    }

    fs::path corpus_dir(argv[1]);
    std::string ccd_label = "unpinned";
    std::string ccd_flag;
    bool mt_mode = false;
    bool fast_modes = false;
    bool suite_1t = false;
    bool secondary_1t = false;
    bool gpu_mode = false;
    bool efficiency_mode = false;
    bool traffic_mode = false;
    auto forced_backend = litejpeg::BackendId::Auto;
    for (int i = 2; i < argc; ++i) {
        const std::string arg(argv[i]);
#if defined(_WIN32)
        if (arg == "--ccd0") {
            pin_bench_thread(0x0001ULL);
            ccd_label = "CPU0 (CCD0)";
            ccd_flag = "--ccd0";
        } else if (arg == "--ccd1") {
            pin_bench_thread(0x10000ULL);
            ccd_label = "CPU16 (CCD1)";
            ccd_flag = "--ccd1";
        }
#endif
        if (arg == "--mt") mt_mode = true;
        if (arg == "--fast-modes") fast_modes = true;
        if (arg == "--1t-suite") suite_1t = true;
        if (arg == "--secondary-1t") secondary_1t = true;
        if (arg == "--efficiency") efficiency_mode = true;
        if (arg == "--traffic") traffic_mode = true;
        if (arg == "--gpu") gpu_mode = true;
        if (arg == "--backend=sse41") forced_backend = litejpeg::BackendId::Sse41;
        else if (arg == "--backend=avx2") forced_backend = litejpeg::BackendId::Avx2;
        else if (arg == "--backend=avx512") forced_backend = litejpeg::BackendId::Avx512;
        else if (arg == "--backend=scalar") forced_backend = litejpeg::BackendId::Scalar;
    }

    if (traffic_mode) return bench_traffic(corpus_dir) ? 0 : 1;
    if (efficiency_mode) return bench_efficiency(corpus_dir) ? 0 : 1;
    if (gpu_mode) return bench_gpu(corpus_dir) ? 0 : 1;
    if (fast_modes) {
#if defined(_WIN32)
        if (ccd_flag != "--ccd1") {
            pin_bench_thread(0x0001ULL);
            ccd_label = "CPU0 (CCD0)";
        }
#endif
        return bench_fast_modes(corpus_dir, ccd_label) ? 0 : 1;
    }
    if (suite_1t) {
#if defined(_WIN32)
        if (ccd_flag != "--ccd1") {
            pin_bench_thread(0x0001ULL);
            ccd_label = "CPU0 (CCD0)";
        }
#endif
        return bench_1t_suite(corpus_dir, ccd_label, forced_backend) ? 0 : 1;
    }
    if (secondary_1t) {
#if defined(_WIN32)
        if (ccd_flag != "--ccd1") {
            pin_bench_thread(0x0001ULL);
            ccd_label = "CPU0 (CCD0)";
        }
#endif
        return bench_secondary_1t(corpus_dir, ccd_label) ? 0 : 1;
    }

    if (mt_mode) {
        bench_mt(corpus_dir);
        return 0;
    }
    return bench_single_frame(corpus_dir, ccd_label, ccd_flag, argv[0]);
}
