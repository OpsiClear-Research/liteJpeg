#pragma once

#include "litejpeg/litejpeg.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace litejpeg::test_support {

struct TurboImage {
    uint32_t width = 0;
    uint32_t height = 0;
    size_t bytes_per_pixel = 0;
    std::vector<uint8_t> pixels;
};

struct PixelDiff {
    int max_lsb = 0;
    size_t first_mismatch = 0;
    size_t worst_mismatch = 0;
};

// Both buffers must cover the same pixel layout.
PixelDiff measure_pixel_diff(std::span<const uint8_t> pixels, std::span<const uint8_t> reference);

bool turbo_reference(const std::vector<uint8_t>& jpeg, const ImageInfo& info, int pf,
                     UpsampleMode upsample, std::vector<uint8_t>& pixels);
bool turbo_reference(const std::vector<uint8_t>& jpeg, PixelFormat format, UpsampleMode upsample,
                     int scale_num, TurboImage& image, IdctMode mode = IdctMode::ISlow);
bool turbo_planes(const std::vector<uint8_t>& jpeg, const DecodeOptions& opt,
                  std::vector<TurboImage>& planes);
bool check_coefficients_vs_turbo(const std::filesystem::path& file, const std::vector<uint8_t>& bytes,
                                 Decoder& dec);

} // namespace litejpeg::test_support
