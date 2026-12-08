#include "turbo_ref.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <iostream>

#include <jpeglib.h>
#include "turbojpeg_api.hpp"

namespace litejpeg::test_support {

PixelDiff measure_pixel_diff(std::span<const uint8_t> pixels, std::span<const uint8_t> reference) {
    assert(pixels.size() == reference.size());
    PixelDiff diff{};
    for (size_t i = 0; i < pixels.size(); ++i) {
        const int lsb = std::abs(static_cast<int>(pixels[i]) - static_cast<int>(reference[i]));
        if (lsb > diff.max_lsb) {
            if (diff.max_lsb == 0) diff.first_mismatch = i;
            diff.max_lsb = lsb;
            diff.worst_mismatch = i;
        }
    }
    return diff;
}

bool turbo_reference(const std::vector<uint8_t>& jpeg, const litejpeg::ImageInfo& info, int pf,
                     litejpeg::UpsampleMode upsample, std::vector<uint8_t>& pixels) {
    const int pitch = static_cast<int>(info.width) * tjPixelSize[pf];
    pixels.resize(static_cast<size_t>(pitch) * info.height);
    tjhandle tj = tj3Init(TJINIT_DECOMPRESS);
    const bool ok = tj && tj3DecompressHeader(tj, jpeg.data(), jpeg.size()) == 0 &&
        tj3Get(tj, TJPARAM_JPEGWIDTH) == static_cast<int>(info.width) &&
        tj3Get(tj, TJPARAM_JPEGHEIGHT) == static_cast<int>(info.height) &&
        tj3Set(tj, TJPARAM_FASTDCT, 0) == 0 &&
        tj3Set(tj, TJPARAM_FASTUPSAMPLE, upsample == litejpeg::UpsampleMode::Box ? 1 : 0) == 0 &&
        tj3Decompress8(tj, jpeg.data(), jpeg.size(), pixels.data(), pitch, pf) == 0;
    if (tj) tj3Destroy(tj);
    return ok;
}

bool turbo_reference(const std::vector<uint8_t>& bytes, PixelFormat fmt, UpsampleMode upsample,
                     int scale_num, TurboImage& image, IdctMode mode) {
    jpeg_decompress_struct cinfo{};
    jpeg_error_mgr jerr{};
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_CreateDecompress(&cinfo, JPEG_LIB_VERSION, sizeof(cinfo));
    jpeg_mem_src(&cinfo, bytes.data(), static_cast<unsigned long>(bytes.size()));
    jpeg_read_header(&cinfo, TRUE);

    cinfo.dct_method = mode == IdctMode::IFast ? JDCT_IFAST : JDCT_ISLOW;
    cinfo.do_fancy_upsampling = (upsample == litejpeg::UpsampleMode::Fancy) ? TRUE : FALSE;
    cinfo.scale_num = static_cast<unsigned int>(scale_num);
    cinfo.scale_denom = 8;

    size_t bpp = 3;
    switch (fmt) {
        case litejpeg::PixelFormat::RGB24:  cinfo.out_color_space = JCS_RGB;      bpp = 3; break;
        case litejpeg::PixelFormat::BGR24:  cinfo.out_color_space = JCS_EXT_BGR;  bpp = 3; break;
        case litejpeg::PixelFormat::RGBA32: cinfo.out_color_space = JCS_EXT_RGBA; bpp = 4; break;
        case litejpeg::PixelFormat::BGRA32: cinfo.out_color_space = JCS_EXT_BGRA; bpp = 4; break;
        case litejpeg::PixelFormat::Gray8:  cinfo.out_color_space = JCS_GRAYSCALE;bpp = 1; break;
        case PixelFormat::CMYK32: cinfo.out_color_space = JCS_CMYK; bpp = 4; break;
        case PixelFormat::NV12:
        case PixelFormat::NV21:
        case PixelFormat::RGB48:
        case PixelFormat::Gray16:
        case litejpeg::PixelFormat::PlanarYCbCr8:
            jpeg_destroy_decompress(&cinfo);
            return false;
    }

    jpeg_start_decompress(&cinfo);
    image.width = cinfo.output_width;
    image.height = cinfo.output_height;
    const size_t t_stride = static_cast<size_t>(image.width) * bpp;
    image.bytes_per_pixel = bpp;
    image.pixels.resize(static_cast<size_t>(image.height) * t_stride);

    while (cinfo.output_scanline < cinfo.output_height) {
        JSAMPROW row = image.pixels.data() + static_cast<size_t>(cinfo.output_scanline) * t_stride;
        jpeg_read_scanlines(&cinfo, &row, 1);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return true;
}

bool turbo_planes(const std::vector<uint8_t>& jpeg, const DecodeOptions& opt,
                  std::vector<TurboImage>& planes) {
    jpeg_decompress_struct decoder{};
    jpeg_error_mgr errors{};
    decoder.err = jpeg_std_error(&errors);
    jpeg_create_decompress(&decoder);
    jpeg_mem_src(&decoder, jpeg.data(), static_cast<unsigned long>(jpeg.size()));
    jpeg_read_header(&decoder, TRUE);
    decoder.scale_num = 1;
    decoder.scale_denom = static_cast<unsigned>(opt.scale);
    decoder.dct_method = opt.idct == IdctMode::IFast ? JDCT_IFAST : JDCT_ISLOW;
    decoder.raw_data_out = TRUE;
    jpeg_start_decompress(&decoder);
    planes.resize(static_cast<size_t>(decoder.num_components));
    std::vector<uint8_t> stripes[4];
    JSAMPROW rows[4][32]{};
    JSAMPARRAY channels[]{rows[0], rows[1], rows[2], rows[3]};
    for (size_t c = 0; c < planes.size(); ++c) {
        const auto& comp = decoder.comp_info[c];
        auto& plane = planes[c];
        plane.width = comp.downsampled_width;
        plane.height = comp.downsampled_height;
        plane.bytes_per_pixel = 1;
        plane.pixels.resize(static_cast<size_t>(plane.width) * plane.height);
        const size_t pitch = comp.width_in_blocks * static_cast<size_t>(comp.DCT_scaled_size);
        const auto count = comp.v_samp_factor * comp.DCT_scaled_size;
        stripes[c].resize(pitch * static_cast<size_t>(count));
        for (int y = 0; y < count; ++y) rows[c][y] = stripes[c].data() + static_cast<size_t>(y) * pitch;
    }
    for (unsigned strip = 0; decoder.output_scanline < decoder.output_height; ++strip) {
        jpeg_read_raw_data(&decoder, channels, 32);
        for (size_t c = 0; c < planes.size(); ++c) {
            const auto& comp = decoder.comp_info[c];
            auto& plane = planes[c];
            const auto count = static_cast<unsigned>(comp.v_samp_factor * comp.DCT_scaled_size);
            for (unsigned r = 0; r < count && strip * count + r < plane.height; ++r)
                std::copy_n(rows[c][r], plane.width, plane.pixels.data() + size_t{strip * count + r} * plane.width);
        }
    }
    jpeg_finish_decompress(&decoder);
    jpeg_destroy_decompress(&decoder);
    return true;
}

bool check_coefficients_vs_turbo(const std::filesystem::path& file, const std::vector<uint8_t>& bytes,
                                 litejpeg::Decoder& dec) {
    jpeg_decompress_struct cinfo{};
    jpeg_error_mgr jerr{};
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_CreateDecompress(&cinfo, JPEG_LIB_VERSION, sizeof(cinfo));
    jpeg_mem_src(&cinfo, bytes.data(), static_cast<unsigned long>(bytes.size()));
    jpeg_read_header(&cinfo, TRUE);
    jvirt_barray_ptr* turbo_coeffs = jpeg_read_coefficients(&cinfo);

    litejpeg::ImageInfo info{};
    auto pr = dec.probe_header(bytes, info);
    if (!pr.ok()) {
        std::cerr << "FAIL probe_header on " << file.filename() << ": " << int(pr.code) << "\n";
        jpeg_destroy_decompress(&cinfo);
        return false;
    }

    if (info.num_components != static_cast<uint8_t>(cinfo.num_components)) {
        std::cerr << "FAIL num_components mismatch on " << file.filename() << "\n";
        jpeg_destroy_decompress(&cinfo);
        return false;
    }

    std::vector<std::vector<int16_t>> storage(info.num_components);
    litejpeg::CoeffOutput out{};
    out.num_planes = info.num_components;
    for (uint8_t c = 0; c < info.num_components; ++c) {
        size_t cap = static_cast<size_t>(info.components[c].mcu_blocks_h) * info.components[c].mcu_blocks_v;
        storage[c].resize(cap * 64u);
        out.planes[c].data = storage[c].data();
        out.planes[c].capacity_blocks = cap;
    }

    auto dr = dec.decode_coefficients(bytes, out);
    if (!dr.ok()) {
        std::cerr << "FAIL decode_coefficients on " << file.filename() << ": code=" << int(dr.code) << "\n";
        jpeg_destroy_decompress(&cinfo);
        return false;
    }

    for (uint8_t c = 0; c < info.num_components; ++c) {
        const auto& comp = info.components[c];
        const auto& tcomp = cinfo.comp_info[c];
        if (comp.blocks_h != tcomp.width_in_blocks || comp.blocks_v != tcomp.height_in_blocks) {
            std::cerr << "FAIL block dims mismatch on " << file.filename() << " comp=" << int(c) << "\n";
            jpeg_destroy_decompress(&cinfo);
            return false;
        }
        for (uint32_t by = 0; by < comp.blocks_v; ++by) {
            JBLOCKARRAY row_ptr = (*cinfo.mem->access_virt_barray)(
                reinterpret_cast<j_common_ptr>(&cinfo), turbo_coeffs[c], by, 1, FALSE);
            for (uint32_t bx = 0; bx < comp.blocks_h; ++bx) {
                const int16_t* turbo_blk = row_ptr[0][bx];
                const int16_t* lite_blk  = out.planes[c].data +
                    (static_cast<size_t>(by) * comp.mcu_blocks_h + bx) * 64u;
                for (int k = 0; k < 64; ++k) {
                    if (turbo_blk[k] != lite_blk[k]) {
                        std::cerr << "FAIL coeff mismatch on " << file.filename()
                                  << " comp=" << int(c) << " bx=" << bx << " by=" << by
                                  << " k=" << k << " turbo=" << turbo_blk[k]
                                  << " lite=" << lite_blk[k] << "\n";
                        jpeg_destroy_decompress(&cinfo);
                        return false;
                    }
                }
            }
        }
    }

    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return true;
}

} // namespace litejpeg::test_support
