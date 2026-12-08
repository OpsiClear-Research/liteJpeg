#pragma once

#include "litejpeg/litejpeg.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace litejpeg {
enum class NvJpegMode : uint8_t;
}

namespace litejpeg::bench {

struct BenchMode {
    const char* label;
    PixelFormat format;
    UpsampleMode upsample;
    bool nt;
    int scale_num = 8;
};

inline constexpr BenchMode kDefaultMode{"RGB24 + Fancy", PixelFormat::RGB24, UpsampleMode::Fancy, false};

BackendId best_cpu_backend(const std::vector<uint8_t>& sample_jpeg);
const char* backend_name(BackendId id);
const char* nv_mode_name(NvJpegMode mode);
HostSurface make_host_output(const ImageInfo& info, PixelFormat format, std::vector<uint8_t>& pixels);

#if defined(_WIN32)
void pin_bench_thread(uint64_t mask);
std::string bench_executable_path();
#endif

uint64_t cpu_cycles_now();
void print_cycle_estimate_note();

template<class Run>
double median_decode_ms(int iters, Run run) {
    constexpr int kRounds = 9;
    const int per_round = std::max(1, (iters + kRounds - 1) / kRounds);
    std::array<double, kRounds> samples{};
    for (auto& sample : samples) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < per_round; ++i) {
            if (!run()) return -1.0;
        }
        const auto end = std::chrono::steady_clock::now();
        sample = std::chrono::duration<double, std::milli>(end - start).count() / per_round;
    }
    std::sort(samples.begin(), samples.end());
    return samples[kRounds / 2];
}

template<class Run>
double median_batch_ms(Run run, uint64_t* median_round_cycles = nullptr) {
    if (!run()) return -1.0; // warmup
    struct Sample { double ms; uint64_t cycles; };
    std::array<Sample, 9> samples{};
    for (auto& sample : samples) {
        const auto start_cycles = median_round_cycles ? cpu_cycles_now() : 0;
        const auto start = std::chrono::steady_clock::now();
        if (!run()) return -1.0;
        sample.ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        if (median_round_cycles) {
            const auto end_cycles = cpu_cycles_now();
            if (!start_cycles || end_cycles <= start_cycles) return -1.0;
            sample.cycles = end_cycles - start_cycles;
        }
    }
    std::sort(samples.begin(), samples.end(), [](const Sample& a, const Sample& b) { return a.ms < b.ms; });
    const auto& median = samples[samples.size() / 2];
    if (median_round_cycles) *median_round_cycles = median.cycles;
    return median.ms;
}

double bench_turbo(const std::vector<uint8_t>& jpg, int iters, int& out_w, int& out_h,
                   const BenchMode& mode = kDefaultMode);
double turbo_batch_ms(IExecutor& pool, const char* name, const std::vector<uint8_t>& jpg,
                      const ImageInfo& info, const std::vector<BatchItem>& items, int stride,
                      int format, bool fast_upsample, uint64_t* cycles = nullptr);

bool print_fast_result(const char* name, const char* mode, uint32_t threads, uint32_t frames,
                       double megapixels, double turbo_ms, double lite_ms);
void print_gpu_row(std::string_view label, double work, double ms, double turbo_ms, double lite_ms);
bool print_efficiency_row(const char* name, std::string_view label, double total_pixels, double ms,
                          uint64_t cycles, uint64_t baseline_cycles);
void print_traffic_row(const char* domain, const char* mode, double total_px, double mpix_total,
                       double ms, double bytes_out, uint64_t cycles);

int bench_single_frame(const std::filesystem::path& corpus_dir, const std::string& ccd_label,
                       const std::string& ccd_flag, const char* executable);
int run_turbo_nosimd_probe(const std::filesystem::path& path, std::span<char*> affinity_flags);
void bench_mt(const std::filesystem::path& corpus_dir);
bool bench_fast_modes(const std::filesystem::path& corpus_dir, const std::string& ccd_label);
bool bench_1t_suite(const std::filesystem::path& corpus_dir, const std::string& ccd_label,
                    litejpeg::BackendId forced_backend = litejpeg::BackendId::Auto);
bool bench_secondary_1t(const std::filesystem::path& corpus_dir, const std::string& ccd_label);
bool bench_gpu(const std::filesystem::path& corpus_dir);
bool bench_efficiency(const std::filesystem::path& corpus_dir);
bool bench_traffic(const std::filesystem::path& corpus_dir);

} // namespace litejpeg::bench
