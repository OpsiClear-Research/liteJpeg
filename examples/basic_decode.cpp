// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "litejpeg/session.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>

namespace {

bool decode(litejpeg::Decoder& decoder, std::span<const uint8_t> jpeg,
            const litejpeg::ImageInfo& info, const litejpeg::DecodeOptions& options) {
    using namespace litejpeg;
    const auto layout = compute_output_layout(info, options);
    if (!layout.num_planes) {
        std::cerr << to_string(options.format) << ": no output layout for this image\n";
        return false;
    }

    std::vector<uint8_t> pixels(layout.total_bytes);
    HostSurface surface{};
    if (options.format == PixelFormat::PlanarYCbCr8) {
        const auto& y = layout.planes[0];
        const auto& cb = layout.planes[1];
        const auto& cr = layout.planes[2];
        surface = HostSurface::from_planar(pixels.data() + y.offset_bytes, y.stride_bytes,
                                           pixels.data() + cb.offset_bytes, cb.stride_bytes,
                                           pixels.data() + cr.offset_bytes, cr.stride_bytes,
                                           info, options.scale);
    } else {
        surface = HostSurface::from_contiguous(pixels.data(), pixels.size(), layout);
    }

    const auto result = decoder.decode(jpeg, surface, options);
    std::cout << to_string(options.format) << ' ' << layout.width << 'x' << layout.height
              << "  idct=" << to_string(options.idct)
              << "  backend=" << to_string(result.actual_backend)
              << "  result=" << to_string(result.code);
    if (result.ok()) {
        std::cout << "  checksum=" << std::accumulate(pixels.begin(), pixels.end(), uint64_t{0});
    }
    std::cout << '\n';
    return result.ok();
}

} // namespace

int main(int argc, char** argv) {
    using namespace litejpeg;
    if (argc != 2) {
        std::cerr << "Usage: litejpeg_example_basic <input.jpg>\n";
        return 1;
    }

    std::ifstream input(argv[1], std::ios::binary | std::ios::ate);
    const std::streamoff size = input.tellg();
    std::vector<uint8_t> jpeg;
    if (size <= 0 || static_cast<uintmax_t>(size) > jpeg.max_size()) {
        std::cerr << "Cannot size JPEG: " << argv[1] << '\n';
        return 1;
    }
    jpeg.resize(static_cast<size_t>(size));
    if (!input.seekg(0) || !input.read(reinterpret_cast<char*>(jpeg.data()), size)) {
        std::cerr << "Cannot read JPEG: " << argv[1] << '\n';
        return 1;
    }

    const auto& caps = probe_runtime_capabilities();
    std::cout << "CPU backend=" << to_string(caps.best_cpu_backend)
              << "  logical cores=" << caps.logical_cores
              << "  GPU probe=" << (caps.device.primary_gpu_name[0] ? caps.device.primary_gpu_name : "(none)")
              << '\n';

    Session session(SessionConfig{.cpu_threads = 0});
    auto& decoder = session.decoder();
    ImageInfo info{};
    const auto probe = decoder.probe_header(jpeg, info);
    if (!probe.ok()) {
        std::cerr << "Header probe: " << to_string(probe.code) << '\n';
        return 1;
    }
    std::cout << "JPEG " << info.width << 'x' << info.height << '\n';

    MetadataSummary metadata{};
    const auto meta_result = decoder.probe_metadata(jpeg, metadata);
    if (!meta_result.ok()) {
        std::cerr << "Metadata probe: " << to_string(meta_result.code) << '\n';
        return 1;
    }
    std::cout << "EXIF orientation=" << static_cast<unsigned>(metadata.exif.orientation)
              << "  ICC bytes=" << metadata.icc_profile_bytes
              << "  XMP bytes=" << metadata.xmp_bytes
              << "  comment bytes=" << metadata.comment_bytes << '\n';

    const bool rgb = decode(decoder, jpeg, info, DecodeOptions::bit_exact_rgb());
    const bool planar = info.color_space != ColorSpace::YCbCr ||
                        decode(decoder, jpeg, info, DecodeOptions::fast_planar_yuv());
    if (info.color_space != ColorSpace::YCbCr) {
        std::cout << "Skipping planar YCbCr output for " << to_string(info.color_space) << " input\n";
    }
    const bool supports_nv12 = info.color_space == ColorSpace::YCbCr || info.color_space == ColorSpace::Grayscale;
    const bool nv12 = !supports_nv12 || decode(decoder, jpeg, info, DecodeOptions::fast_nv12());

    // Crop the center at full scale to demonstrate the 8x8 AAN IDCT.
    const auto width = std::min(info.width, 256u);
    const auto height = std::min(info.height, 256u);
    const DecodeRegion region{(info.width - width) / 2, (info.height - height) / 2, width, height};
    const auto preview_opt = DecodeOptions::fast_preview(ScaleFactor::Scale1_1)
                                 .with_region(region)
                                 .with_idct(IdctMode::IFast);
    const bool preview = decode(decoder, jpeg, info, preview_opt);
    return rgb && planar && nv12 && preview ? 0 : 1;
}
