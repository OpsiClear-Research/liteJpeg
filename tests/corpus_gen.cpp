#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <jpeglib.h>

namespace fs = std::filesystem;

namespace {

inline uint8_t clamp_byte(int v) {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return static_cast<uint8_t>(v);
}

std::vector<uint8_t> make_flat_gray(int w, int h, uint8_t val) {
    return std::vector<uint8_t>(static_cast<size_t>(w) * static_cast<size_t>(h), val);
}

std::vector<uint8_t> make_flat_color(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    std::vector<uint8_t> img(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    for (size_t i = 0; i < img.size(); i += 3) {
        img[i + 0] = r;
        img[i + 1] = g;
        img[i + 2] = b;
    }
    return img;
}

std::vector<uint8_t> make_gradient(int w, int h) {
    std::vector<uint8_t> img(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
            img[idx + 0] = static_cast<uint8_t>((x * 255) / (w > 1 ? w - 1 : 1));
            img[idx + 1] = static_cast<uint8_t>((y * 255) / (h > 1 ? h - 1 : 1));
            img[idx + 2] = static_cast<uint8_t>(((x + y) * 255) / (w + h > 2 ? w + h - 2 : 1));
        }
    }
    return img;
}

std::vector<uint8_t> make_edges(int w, int h) {
    std::vector<uint8_t> img(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
            bool box = (((x / 32) ^ (y / 32)) & 1) != 0;
            bool bar = ((x % 17) < 3) || ((y % 23) < 2);
            uint8_t v = box ? 235 : 20;
            img[idx + 0] = bar ? 250 : v;
            img[idx + 1] = bar ? 40 : static_cast<uint8_t>(255 - v);
            img[idx + 2] = ((x + y) % 19 == 0) ? 245 : 80;
        }
    }
    return img;
}

std::vector<uint8_t> make_checker(int w, int h) {
    std::vector<uint8_t> img(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
            bool odd = ((x ^ y) & 1) != 0;
            img[idx + 0] = odd ? 240 : 16;
            img[idx + 1] = odd ? 20  : 230;
            img[idx + 2] = odd ? 220 : 30;
        }
    }
    return img;
}

// Rich photographic-complexity texture (harmonics + sharp boundaries + deterministic micro-texture)
std::vector<uint8_t> make_texture_rgb(int w, int h) {
    std::vector<uint8_t> img(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    uint32_t rng = 0x12345678u;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            rng = rng * 1664525u + 1013904223u;
            int noise = static_cast<int>((rng >> 24) & 31) - 16;
            int wave1 = ((x * 7 + y * 5) & 63) - 32;
            int wave2 = (((x * x + y * 3) >> 4) & 63) - 32;
            int base_r = ((x * 211) / (w > 1 ? w : 1)) + wave1 + wave2 / 2 + noise;
            int base_g = ((y * 197) / (h > 1 ? h : 1)) - wave1 / 2 + wave2 + noise;
            int base_b = (((x ^ y) & 127) + 64) + noise;
            if ((x % 97) < 4 || (y % 89) < 3) {
                base_r = 250; base_g = 240; base_b = 30;
            }
            size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
            img[idx + 0] = clamp_byte(base_r);
            img[idx + 1] = clamp_byte(base_g);
            img[idx + 2] = clamp_byte(base_b);
        }
    }
    return img;
}

std::vector<uint8_t> make_texture_gray(int w, int h) {
    std::vector<uint8_t> rgb = make_texture_rgb(w, h);
    std::vector<uint8_t> gray(static_cast<size_t>(w) * static_cast<size_t>(h));
    for (size_t i = 0; i < gray.size(); ++i) {
        gray[i] = static_cast<uint8_t>((rgb[i * 3] * 30 + rgb[i * 3 + 1] * 59 + rgb[i * 3 + 2] * 11) / 100);
    }
    return gray;
}

enum class Subsampling { S420, S422, S444, S440, Gray, RgbDirect, Cmyk, Ycck };

bool write_jpeg(const fs::path& path, const std::vector<uint8_t>& pixels,
                int w, int h, int quality, Subsampling sub,
                bool optimize_huff = false, int restart_rows = 0,
                int restart_mcu = 0, bool multiscan_baseline = false, bool progressive = false) {
    jpeg_compress_struct cinfo{};
    jpeg_error_mgr jerr{};
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_compress(&cinfo);

    unsigned char* out_buf = nullptr;
    unsigned long out_size = 0;
    jpeg_mem_dest(&cinfo, &out_buf, &out_size);

    cinfo.image_width = static_cast<JDIMENSION>(w);
    cinfo.image_height = static_cast<JDIMENSION>(h);

    if (sub == Subsampling::Gray) {
        cinfo.input_components = 1;
        cinfo.in_color_space = JCS_GRAYSCALE;
    } else if (sub == Subsampling::Cmyk || sub == Subsampling::Ycck) {
        cinfo.input_components = 4;
        cinfo.in_color_space = JCS_CMYK;
    } else {
        cinfo.input_components = 3;
        cinfo.in_color_space = JCS_RGB;
    }

    jpeg_set_defaults(&cinfo);
    if (sub == Subsampling::RgbDirect) {
        jpeg_set_colorspace(&cinfo, JCS_RGB);
    }

    if (sub == Subsampling::Ycck) jpeg_set_colorspace(&cinfo, JCS_YCCK);
    jpeg_set_quality(&cinfo, quality, TRUE);
    cinfo.optimize_coding = optimize_huff ? TRUE : FALSE;
    cinfo.restart_in_rows = restart_rows;
    cinfo.restart_interval = static_cast<unsigned int>(restart_mcu);

    if (sub == Subsampling::S420) {
        cinfo.comp_info[0].h_samp_factor = 2; cinfo.comp_info[0].v_samp_factor = 2;
        cinfo.comp_info[1].h_samp_factor = 1; cinfo.comp_info[1].v_samp_factor = 1;
        cinfo.comp_info[2].h_samp_factor = 1; cinfo.comp_info[2].v_samp_factor = 1;
    } else if (sub == Subsampling::S422) {
        cinfo.comp_info[0].h_samp_factor = 2; cinfo.comp_info[0].v_samp_factor = 1;
        cinfo.comp_info[1].h_samp_factor = 1; cinfo.comp_info[1].v_samp_factor = 1;
        cinfo.comp_info[2].h_samp_factor = 1; cinfo.comp_info[2].v_samp_factor = 1;
    } else if (sub == Subsampling::S440) {
        cinfo.comp_info[0].h_samp_factor = 1; cinfo.comp_info[0].v_samp_factor = 2;
        cinfo.comp_info[1].h_samp_factor = 1; cinfo.comp_info[1].v_samp_factor = 1;
        cinfo.comp_info[2].h_samp_factor = 1; cinfo.comp_info[2].v_samp_factor = 1;
    } else if (sub == Subsampling::S444 || sub == Subsampling::RgbDirect) {
        for (int i = 0; i < 3; ++i) {
            cinfo.comp_info[i].h_samp_factor = 1;
            cinfo.comp_info[i].v_samp_factor = 1;
        }
    }

    if (sub == Subsampling::Cmyk && restart_mcu) {
        cinfo.comp_info[3].h_samp_factor = 2;
        cinfo.comp_info[3].v_samp_factor = 2;
    }
    jpeg_scan_info scans[3]{};
    if (multiscan_baseline && sub != Subsampling::Gray) {
        for (int s = 0; s < 3; ++s) {
            scans[s].comps_in_scan = 1;
            scans[s].component_index[0] = s;
            scans[s].Ss = 0;
            scans[s].Se = 63;
            scans[s].Ah = 0;
            scans[s].Al = 0;
        }
        cinfo.num_scans = 3;
        cinfo.scan_info = scans;
    }

    if (progressive) jpeg_simple_progression(&cinfo);
    jpeg_start_compress(&cinfo, TRUE);
    const size_t stride = static_cast<size_t>(w) * static_cast<size_t>(cinfo.input_components);
    while (cinfo.next_scanline < cinfo.image_height) {
        JSAMPROW row = const_cast<JSAMPROW>(pixels.data() + static_cast<size_t>(cinfo.next_scanline) * stride);
        jpeg_write_scanlines(&cinfo, &row, 1);
    }
    jpeg_finish_compress(&cinfo);

    std::ofstream out(path, std::ios::binary);
    if (!out) {
        std::free(out_buf);
        jpeg_destroy_compress(&cinfo);
        return false;
    }
    out.write(reinterpret_cast<const char*>(out_buf), static_cast<std::streamsize>(out_size));
    bool ok = out.good();
    std::free(out_buf);
    jpeg_destroy_compress(&cinfo);
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: litejpeg_corpus_gen <output_dir>\n";
        return 1;
    }
    fs::path out_dir(argv[1]);
    fs::create_directories(out_dir);

    auto tex1080 = make_texture_rgb(1920, 1080);
    auto tex512  = make_texture_rgb(512, 512);
    auto tex4k   = make_texture_rgb(3840, 2160);
    auto gray1080 = make_texture_gray(1920, 1080);

    struct Spec {
        std::string name;
        std::vector<uint8_t> data;
        int w, h, q;
        Subsampling sub;
        bool opt = false;
        int rst_rows = 0;
        int rst_mcu = 0;
        bool multiscan = false;
    };

    std::vector<Spec> specs;
    specs.push_back({"flat_gray_256.jpg", make_flat_gray(256, 256, 128), 256, 256, 85, Subsampling::Gray});
    specs.push_back({"flat_color_512.jpg", make_flat_color(512, 512, 73, 142, 201), 512, 512, 85, Subsampling::S420});
    specs.push_back({"gradient_512_420.jpg", make_gradient(512, 512), 512, 512, 85, Subsampling::S420});
    specs.push_back({"edges_512_420.jpg", make_edges(512, 512), 512, 512, 85, Subsampling::S420});
    specs.push_back({"checker_256_444.jpg", make_checker(256, 256), 256, 256, 90, Subsampling::S444});
    specs.push_back({"texture_1080p_q50_420.jpg", tex1080, 1920, 1080, 50, Subsampling::S420});
    specs.push_back({"texture_1080p_q85_420.jpg", tex1080, 1920, 1080, 85, Subsampling::S420});
    specs.push_back({"texture_1080p_q95_420.jpg", tex1080, 1920, 1080, 95, Subsampling::S420});
    specs.push_back({"texture_1080p_q85_420_opt.jpg", tex1080, 1920, 1080, 85, Subsampling::S420, true});
    specs.push_back({"texture_1080p_q85_420_rst_row.jpg", tex1080, 1920, 1080, 85, Subsampling::S420, false, 1});
    specs.push_back({"texture_512_q85_420_rst_mid.jpg", tex512, 512, 512, 85, Subsampling::S420, false, 0, 7});
    specs.push_back({"texture_1080p_q85_422.jpg", tex1080, 1920, 1080, 85, Subsampling::S422});
    specs.push_back({"texture_1080p_q85_444.jpg", tex1080, 1920, 1080, 85, Subsampling::S444});
    specs.push_back({"texture_512_q85_440.jpg", tex512, 512, 512, 85, Subsampling::S440});
    specs.push_back({"texture_1080p_q85_gray.jpg", gray1080, 1920, 1080, 85, Subsampling::Gray});
    specs.push_back({"texture_4k_q85_420.jpg", tex4k, 3840, 2160, 85, Subsampling::S420});
    specs.push_back({"texture_4k_q85_420_rst_row.jpg", tex4k, 3840, 2160, 85, Subsampling::S420, false, 1});
    specs.push_back({"multiscan_256_420.jpg", make_texture_rgb(256, 256), 256, 256, 85, Subsampling::S420, true, 0, 0, true});
    specs.push_back({"rgb_app14_256.jpg", make_texture_rgb(256, 256), 256, 256, 85, Subsampling::RgbDirect});

    // Odd & boundary sizes
    const std::pair<int, int> odd_sizes[] = {
        {1, 1}, {1, 17}, {17, 1}, {7, 9}, {15, 15}, {31, 33}, {127, 95}
    };
    for (auto [ow, oh] : odd_sizes) {
        auto img = make_texture_rgb(ow, oh);
        std::string n420 = "odd_" + std::to_string(ow) + "x" + std::to_string(oh) + "_420.jpg";
        std::string n422 = "odd_" + std::to_string(ow) + "x" + std::to_string(oh) + "_422.jpg";
        specs.push_back({n420, img, ow, oh, 85, Subsampling::S420});
        specs.push_back({n422, img, ow, oh, 85, Subsampling::S422});
    }

    const auto cuda_fixtures = out_dir / "wave_c";
    fs::create_directories(cuda_fixtures);
    if (!write_jpeg(cuda_fixtures / "440_rst.jpg", make_texture_rgb(67, 53), 67, 53, 85,
                    Subsampling::S440, true, 0, 3)) return 1;

    const auto wave = out_dir / "wave_b";
    fs::create_directories(wave);
    constexpr int w = 67, h = 53;
    for (auto [sub, label] : {std::pair{Subsampling::Gray, "gray"}, {Subsampling::S420, "420"},
                              {Subsampling::S422, "422"}, {Subsampling::S444, "444"},
                              {Subsampling::Cmyk, "cmyk"}, {Subsampling::Ycck, "ycck"}}) {
        auto image = sub == Subsampling::Gray ? make_texture_gray(w, h) : make_texture_rgb(w, h);
        if (sub == Subsampling::Cmyk || sub == Subsampling::Ycck) {
            auto rgb = image;
            image.resize(w * h * 4);
            for (size_t i = 0; i < w * h; ++i) {
                std::memcpy(image.data() + i * 4, rgb.data() + i * 3, 3);
                image[i * 4 + 3] = static_cast<uint8_t>(31u * i);
            }
        }
        for (int rst : {0, 5}) {
            const std::string stem = std::string(label) + (rst ? "_rst" : "");
            if (!write_jpeg(wave / (stem + ".jpg"), image, w, h, 85, sub, true, 0, rst, false, true)) return 1;
        }
        if (!write_jpeg(wave / (std::string(label) + "_seq.jpg"), image, w, h, 85, sub)) return 1;
    }
    int count = 0;
    for (const auto& s : specs) {
        fs::path p = out_dir / s.name;
        if (!write_jpeg(p, s.data, s.w, s.h, s.q, s.sub, s.opt, s.rst_rows, s.rst_mcu, s.multiscan)) {
            std::cerr << "Failed to write " << p << "\n";
            return 1;
        }
        ++count;
    }

    std::cout << "[corpus_gen] Generated " << count << " corpus JPEGs in " << out_dir.string() << "\n";
    return 0;
}
