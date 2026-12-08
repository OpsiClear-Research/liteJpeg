#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace litejpeg {
class Decoder;
}

namespace litejpeg::correctness {

struct NvJpegSample {
    const char* name;
    bool device;
    bool guard = false;
};

inline constexpr NvJpegSample kNvJpegSamples[] = {
    {"texture_1080p_q85_420.jpg", true, true}, {"texture_1080p_q85_422.jpg", true},
    {"texture_1080p_q85_444.jpg", true}, {"texture_1080p_q85_gray.jpg", true},
    {"odd_31x33_420.jpg", false}, {"texture_1080p_q85_420_opt.jpg", false},
    {"texture_1080p_q85_420_rst_row.jpg", false}, {"flat_color_512.jpg", false},
    {"texture_1080p_q50_420.jpg", false}, {"texture_1080p_q95_420.jpg", false},
    {"texture_4k_q85_420.jpg", true}, {"flat_gray_256.jpg", false}, {"gradient_512_420.jpg", false}
};

struct CudaSample {
    const char* name;
    bool gray = false;
};

inline constexpr CudaSample kCudaSamples[] = {
    {"texture_1080p_q85_420.jpg"}, {"texture_1080p_q85_420_rst_row.jpg"}, {"texture_1080p_q85_422.jpg"},
    {"texture_1080p_q85_444.jpg"}, {"odd_31x33_420.jpg"}, {"texture_1080p_q85_gray.jpg", true},
    {"flat_gray_256.jpg", true}, {"gray_256.jpg", true}, {"odd_31x33_gray.jpg", true}
};

bool run_cpu_primitive_tests();
bool run_cpu_correctness_tests(Decoder& dec, const std::filesystem::path& corpus_dir,
                               const std::vector<std::filesystem::path>& files, const std::string& backend_filter);
bool run_gpu_correctness_tests(const std::filesystem::path& corpus_dir, const std::string& backend_filter);
bool run_traffic_correctness_tests(const std::filesystem::path& corpus_dir, const std::string& backend_filter);

} // namespace litejpeg::correctness
