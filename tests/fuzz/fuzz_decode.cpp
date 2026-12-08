// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "litejpeg/c_api.h"
#include "litejpeg/litejpeg.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#ifdef LITEJPEG_FUZZ_STANDALONE
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#endif

namespace {

using namespace litejpeg;

constexpr size_t kMaxInputBytes = 4u << 20;
constexpr DecodeLimits kLimits{
    .max_width = 2048,
    .max_height = 2048,
    .max_pixels = 2u << 20,
    .max_memory_bytes = 24u << 20,
    .max_scans = 16,
    .max_metadata_bytes = 512u << 10,
    .max_fill_bytes = 64u << 10,
    .max_block_visits = 1u << 20,
};

constexpr std::array kFormats{PixelFormat::RGB24, PixelFormat::BGR24, PixelFormat::RGBA32,
                              PixelFormat::BGRA32, PixelFormat::Gray8, PixelFormat::PlanarYCbCr8};
constexpr std::array kScales{ScaleFactor::Scale1_1, ScaleFactor::Scale1_2,
                             ScaleFactor::Scale1_4, ScaleFactor::Scale1_8};

void fuzz_cpp(Decoder& decoder, std::span<const uint8_t> src, const DecodeOptions& options) {
    ImageInfo info{};
    OutputLayout layout{};
    if (decoder.probe_header(src, info, options).ok()) {
        layout = compute_output_layout(info, options);
    }
    if (layout.total_bytes > kLimits.max_memory_bytes) return;

    std::vector<uint8_t> pixels(layout.total_bytes);
    auto surface = HostSurface::from_contiguous(pixels.data(), pixels.size(), layout);
    decoder.decode(src, surface, options);

    ScratchRequirement req{};
    if (decoder.query_required_scratch(src, options, req).ok() &&
        req.bytes <= kLimits.max_memory_bytes && req.alignment == 64u) {
        std::vector<uint8_t> storage(req.bytes + req.alignment - 1u);
        void* first = storage.data();
        size_t space = storage.size();
        if (auto* aligned = static_cast<uint8_t*>(std::align(req.alignment, req.bytes, first, space))) {
            decoder.decode_with_scratch(src, surface, {aligned, req.bytes}, options);
        }
    }
}

void fuzz_c(lj_decoder_t* decoder, std::span<const uint8_t> src, const DecodeOptions& options) {
    lj_decode_options_t opt{};
    lj_decode_options_init(&opt);
    opt.format = options.format == PixelFormat::PlanarYCbCr8 ? static_cast<uint8_t>(LJ_PIXEL_RGB24)
                                                            : static_cast<uint8_t>(options.format);
    opt.scale = static_cast<uint8_t>(options.scale);
    opt.error_policy = static_cast<uint8_t>(options.error_policy);
    opt.max_width = kLimits.max_width;
    opt.max_height = kLimits.max_height;
    opt.max_pixels = kLimits.max_pixels;
    opt.max_memory_bytes = kLimits.max_memory_bytes;
    opt.max_scans = kLimits.max_scans;
    opt.max_metadata_bytes = kLimits.max_metadata_bytes;
    opt.max_fill_bytes = kLimits.max_fill_bytes;
    opt.max_block_visits = kLimits.max_block_visits;

    lj_image_info_t info{};
    info.struct_size = sizeof(info);
    lj_output_layout_t layout{};
    if (lj_probe_header(decoder, src.data(), src.size(), &opt, &info).error_code == LJ_ERROR_OK) {
        if (lj_compute_output_layout(&info, &opt, 1, &layout).error_code != LJ_ERROR_OK) return;
    }
    if (layout.total_bytes > kLimits.max_memory_bytes) return;

    std::vector<uint8_t> pixels(layout.total_bytes);
    lj_decode_host(decoder, src.data(), src.size(), pixels.data(), pixels.size(),
                   layout.planes[0].stride_bytes, &opt, &info);
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size > kMaxInputBytes) return 0;

    const std::span<const uint8_t> src{data, size};
    // Derive options from the payload so a JPEG seed also works as a standalone input.
    size_t selector = src.empty() ? 0u : src.back();
    if (src.size() >= 2 && src[src.size() - 2] == 0xff && selector == 0xd9) {
        selector = src[src.size() / 2];
    }
    DecodeOptions options{};
    options.format = kFormats[selector % kFormats.size()];
    options.scale = kScales[(selector / kFormats.size()) % kScales.size()];
    options.limits = kLimits;
    Decoder decoder;
    const std::unique_ptr<lj_decoder_t, decltype(&lj_decoder_destroy)> c_decoder(
        lj_decoder_create(nullptr, nullptr), lj_decoder_destroy);
    for (const auto policy : {ErrorPolicy::Strict, ErrorPolicy::Permissive}) {
        options.error_policy = policy;
        fuzz_cpp(decoder, src, options);
        if (c_decoder) fuzz_c(c_decoder.get(), src, options);
    }
    return 0;
}

#ifdef LITEJPEG_FUZZ_STANDALONE
int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    if (argc != 2) {
        std::cerr << "Usage: litejpeg_fuzz_smoke <corpus_dir>\n";
        return 1;
    }

    const std::array<uint8_t, 4> markers{0xff, 0xd8, 0xff, 0xd9};
    LLVMFuzzerTestOneInput(markers.data(), 0);
    LLVMFuzzerTestOneInput(markers.data(), markers.size());

    size_t files = 0;
    for (const auto& entry : fs::recursive_directory_iterator(argv[1])) {
        if (!entry.is_regular_file() || entry.path().extension() != ".jpg") continue;
        std::ifstream input(entry.path(), std::ios::binary | std::ios::ate);
        const std::streamoff file_size = input.tellg();
        if (file_size < 0) {
            std::cerr << "Cannot size JPEG " << entry.path() << '\n';
            return 1;
        }
        const auto bytes = std::min(file_size, static_cast<std::streamoff>(kMaxInputBytes));
        std::vector<uint8_t> jpeg(static_cast<size_t>(bytes));
        if (!input.seekg(0) || (bytes != 0 && !input.read(reinterpret_cast<char*>(jpeg.data()), bytes))) {
            std::cerr << "Cannot read JPEG " << entry.path() << '\n';
            return 1;
        }
        ++files;
        LLVMFuzzerTestOneInput(jpeg.data(), jpeg.size());
        if (jpeg.empty()) continue;

        const size_t middle = jpeg.size() / 2u;
        LLVMFuzzerTestOneInput(jpeg.data(), middle);
        jpeg[middle] ^= 0x80u;
        LLVMFuzzerTestOneInput(jpeg.data(), jpeg.size());
        if (jpeg.size() < kMaxInputBytes) {
            jpeg[middle] ^= 0x80u;
            jpeg.push_back(static_cast<uint8_t>(files - 1u));
            LLVMFuzzerTestOneInput(jpeg.data(), jpeg.size());
        }
    }

    std::cout << "Fuzz smoke processed " << files << " JPEG files and their mutations.\n";
    return files == 0 ? 1 : 0;
}
#endif
