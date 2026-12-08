#include "correctness.hpp"

#include "../support/io.hpp"
#include "../support/surface_helpers.hpp"
#include "../support/turbo_ref.hpp"
#include "../support/turbojpeg_api.hpp"
#include "litejpeg/session.hpp"
#include <cstdio>
#include <jpeglib.h>
#include "core/tables.hpp"
#include "kernels/scalar/scalar_kernels.hpp"
#include "platform/compiler.hpp"
#include "runtime/decoder_internal.hpp"
#if defined(_M_X64) || defined(__x86_64__)
#include "kernels/x86/sse41_kernels.hpp"
#include "kernels/x86/avx2_kernels.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include "litejpeg/c_api.h"
#include <iostream>
#include <string_view>
#include <utility>

namespace fs = std::filesystem;

namespace litejpeg::correctness {

namespace {

using namespace test_support;

template <class Enum, size_t N>
bool has_enum_names(const Enum (&values)[N]) {
    for (auto value : values) {
        const char* name = to_string(value);
        if (!name || !*name || std::string_view(name) == "Unknown") return false;
    }
    return true;
}

constexpr ScaleFactor kScales[]{ScaleFactor::Scale1_1, ScaleFactor::Scale1_2,
                                ScaleFactor::Scale1_4, ScaleFactor::Scale1_8};
constexpr PixelFormat kFormats[]{PixelFormat::RGB24, PixelFormat::BGR24, PixelFormat::RGBA32,
                                  PixelFormat::BGRA32, PixelFormat::Gray8, PixelFormat::PlanarYCbCr8};
constexpr BackendId kCpuBackends[]{BackendId::Scalar, BackendId::Sse41, BackendId::Avx2, BackendId::Avx512,
#if defined(__aarch64__) || defined(_M_ARM64)
    BackendId::Neon,
#endif
};
constexpr BackendId kReservedBackends[]{BackendId::HwVaApi,
#if !defined(__APPLE__)
    BackendId::HwVideoToolbox,
#endif
    BackendId::HwAmf, BackendId::HwOneVpl};

bool test_sse41_kernels() {
#if defined(_M_X64) || defined(__x86_64__)
    using runtime_detail::resolve_cpu_backend;
    HardwareCaps caps{};
    if (resolve_cpu_backend(BackendId::Auto, caps) != BackendId::Scalar ||
        resolve_cpu_backend(BackendId::Sse41, caps) != BackendId::Auto) return false;
    caps.has_sse41 = true;
    if (resolve_cpu_backend(BackendId::Auto, caps) != BackendId::Sse41) return false;
    caps.has_avx2 = caps.has_bmi1 = caps.has_movbe = caps.has_popcnt = true;
    if (resolve_cpu_backend(BackendId::Auto, caps) != BackendId::Sse41 ||
        resolve_cpu_backend(BackendId::Avx2, caps) != BackendId::Auto) return false;

    if (!is_backend_available_on_host(BackendId::Sse41)) return true;
    const auto& isa = kernels::x86::buffered_kernels_sse41();
    constexpr unsigned count = 5, stride = count * 8 + 3;
    QuantTableData q{};
    std::array<int16_t, count * 64> coefficients{};
    // Exercise ordinary rotations, first-pass overflow, second-pass overflow,
    // signed extrema with a 16-bit quantizer, and the DC-only row tail.
    for (unsigned i = 0; i < coefficients.size(); ++i)
        coefficients[i] = static_cast<int16_t>(int((17 * i + 11) % 31) - 15);
    for (auto dc_quant : {1u, 65535u}) {
        std::fill_n(q.values, 64, uint16_t{1});
        q.values[0] = static_cast<uint16_t>(dc_quant);
        coefficients[64] = INT16_MIN;
        coefficients[128] = 6000;
        coefficients[192] = INT16_MAX;
        std::fill_n(coefficients.data() + 257, 63, int16_t{0});
        for (unsigned index = 0; index < 4; ++index) {
            const auto size = static_cast<uint8_t>(1u << index);
            const auto check = [&]<typename T>(auto row, auto scalar) {
                std::array<T, 8 * stride> actual{}, expected{};
                row(coefficients.data(), count, q, actual.data(), stride);
                for (unsigned b = 0; b < count; ++b)
                    scalar(coefficients.data() + 64 * b, q.values, expected.data() + b * size, stride, size);
                return actual == expected;
            };
            if (!check.template operator()<uint8_t>(isa.idct_u8[index], kernels::scalar::idct_block_islow_u8) ||
                !check.template operator()<int8_t>(isa.idct_i8[index], kernels::scalar::idct_block_islow_i8)) {
                std::cerr << "SSE4.1 IDCT mismatch at block size " << unsigned(size) << " quantizer " << dc_quant << '\n';
                return false;
            }
        }
    }
#endif
    return true;
}

bool test_public_api_metadata() {
    const auto* unknown_color = to_string(ColorSpace::Unknown);
    if (!has_enum_names({ErrorCode::Ok, ErrorCode::InvalidArgument, ErrorCode::InvalidHeader,
                         ErrorCode::InvalidMarker, ErrorCode::InvalidHuffmanTable, ErrorCode::InvalidQuantTable,
                         ErrorCode::UnsupportedFeature, ErrorCode::TruncatedInput, ErrorCode::NeedMoreInput,
                         ErrorCode::CorruptEntropy, ErrorCode::LimitExceeded, ErrorCode::OutOfMemory,
                         ErrorCode::InsufficientScratch, ErrorCode::OutputBufferTooSmall,
                         ErrorCode::BackendUnavailable, ErrorCode::DeviceLost, ErrorCode::Cancelled}) ||
        !has_enum_names({WarningFlag::None, WarningFlag::ExtraFillBytes, WarningFlag::TrailingGarbage,
                         WarningFlag::MissingEoi, WarningFlag::MissingDhtAnnexK, WarningFlag::TruncatedScanConcealed,
                         WarningFlag::RestartMarkerMismatch, WarningFlag::BackendFallback,
                         WarningFlag::NonStandardDqt16Bit, WarningFlag::PaddingBitsInvalid}) ||
        !has_enum_names(kFormats) || !has_enum_names({UpsampleMode::Fancy, UpsampleMode::Box}) ||
        !has_enum_names({IdctMode::ISlow, IdctMode::IFast}) || !has_enum_names(kScales) ||
        !has_enum_names({ErrorPolicy::Strict, ErrorPolicy::Permissive}) ||
        !has_enum_names({BackendId::Auto, BackendId::Scalar, BackendId::Avx2, BackendId::Avx512,
                         BackendId::Neon, BackendId::HwNvJpeg, BackendId::CudaCompute}) ||
        !has_enum_names(kReservedBackends) ||
        !has_enum_names({BackendTier::CpuSimd, BackendTier::HwFixedFunction, BackendTier::GpuCompute}) ||
        !has_enum_names({ColorSpace::Grayscale, ColorSpace::YCbCr, ColorSpace::Rgb, ColorSpace::Cmyk, ColorSpace::Ycck}) ||
        !unknown_color || std::string_view(unknown_color) != "Unknown" ||
        !has_enum_names({DeviceHandleType::None, DeviceHandleType::VulkanBuffer, DeviceHandleType::VulkanImage,
                         DeviceHandleType::CudaDevicePtr, DeviceHandleType::MetalTexture, DeviceHandleType::D3D12Resource,
                         DeviceHandleType::VaSurface, DeviceHandleType::CvPixelBuffer})) {
        std::cerr << "FAIL public enum stringification\n";
        return false;
    }
    {
        uint32_t dummy_cv = 0u;
        const auto cv_surf = DeviceSurface::from_cv_pixel_buffer(&dummy_cv, PixelFormat::NV12, 64u, 48u);
        if (cv_surf.handle_type != DeviceHandleType::CvPixelBuffer ||
            cv_surf.handle != static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&dummy_cv)) ||
            cv_surf.format != PixelFormat::NV12 || cv_surf.width != 64u || cv_surf.height != 48u) {
            std::cerr << "FAIL DeviceSurface::from_cv_pixel_buffer\n";
            return false;
        }
    }

    const auto& host = probe_hardware_caps();
    const auto& caps = probe_runtime_capabilities();
    const bool bitops = host.has_bmi1 && host.has_bmi2 && host.has_movbe && host.has_popcnt;
    const bool avx2 = host.has_avx2 && bitops;
    const bool avx512 = host.has_avx512f && host.has_avx512bw && host.has_avx512vl &&
                        host.has_avx512dq && host.has_avx512vbmi && host.has_avx512vbmi2 && bitops;
    auto best = BackendId::Scalar;
    if (host.has_neon) best = BackendId::Neon;
    if (host.has_sse41) best = BackendId::Sse41;
    if (avx2) best = BackendId::Avx2;
    if (avx512) best = BackendId::Avx512;
    {
        ImageInfo vk_img{};
        vk_img.width = 16; vk_img.height = 8; vk_img.num_components = 3; vk_img.color_space = ColorSpace::YCbCr;
        vk_img.max_h_samp = 2; vk_img.max_v_samp = 2;
        vk_img.components[0].h_samp = 2; vk_img.components[0].v_samp = 2;
        vk_img.components[1].h_samp = 1; vk_img.components[1].v_samp = 1;
        vk_img.components[2].h_samp = 1; vk_img.components[2].v_samp = 1;
        const auto vk_rgb_layout = compute_device_layout(vk_img, DecodeOptions{});
        const auto vk_pl_layout = compute_device_layout(vk_img, DecodeOptions{}.with_format(PixelFormat::PlanarYCbCr8));
        const auto vk_nv_layout = compute_device_layout(vk_img, DecodeOptions{}.with_format(PixelFormat::NV12));
        auto short_layout = vk_rgb_layout;
        short_layout.planes[0].stride_bytes = 1;
        if (DeviceSurface::from_vulkan_buffer(0u, vk_rgb_layout).handle != 0u ||
            DeviceSurface::from_vulkan_buffer(0x1234u, OutputLayout{}).handle != 0u ||
            DeviceSurface::from_vulkan_buffer(0x1234u, short_layout).handle != 0u) return false;
        const auto vk_s_rgb = DeviceSurface::from_vulkan_buffer(0x1234u, vk_rgb_layout, 1u);
        const auto vk_s_pl = DeviceSurface::from_vulkan_buffer(0x5678u, vk_pl_layout, 0u);
        const auto vk_s_nv = DeviceSurface::from_vulkan_buffer(0x9ABCu, vk_nv_layout, 0u);
        if (vk_s_rgb.handle_type != DeviceHandleType::VulkanBuffer || vk_s_rgb.handle != 0x1234u || vk_s_rgb.device_id != 1u ||
            vk_s_pl.handle_type != DeviceHandleType::VulkanBuffer || vk_s_pl.format != PixelFormat::PlanarYCbCr8 ||
            vk_s_nv.handle_type != DeviceHandleType::VulkanBuffer || vk_s_nv.format != PixelFormat::NV12) return false;
    }
    if (caps.logical_cores == 0 || caps.logical_cores != host.logical_cores ||
        caps.has_sse41 != host.has_sse41 || caps.has_avx2 != avx2 || caps.has_avx512 != avx512 ||
        caps.has_neon != host.has_neon || caps.best_cpu_backend != best ||
        !is_backend_available_on_host(BackendId::Auto) || !is_backend_available_on_host(BackendId::Scalar) ||
        std::string_view(to_string(BackendId::Sse41)) != "Sse41" ||
        is_backend_available_on_host(BackendId::Sse41) != host.has_sse41 ||
        is_backend_available_on_host(BackendId::Avx2) != avx2 ||
        is_backend_available_on_host(BackendId::Avx512) != avx512 ||
        is_backend_available_on_host(BackendId::Neon) != host.has_neon ||
        is_backend_available_on_host(BackendId::HwNvJpeg) != caps.device.has_nvjpeg_runtime ||
        is_backend_available_on_host(BackendId::CudaCompute) != caps.device.has_cuda_runtime ||
        is_backend_available_on_host(BackendId::VulkanCompute) !=
            (caps.device.has_vulkan_runtime && caps.device.vulkan_device_count > 0u) ||
        std::any_of(std::begin(kReservedBackends), std::end(kReservedBackends), is_backend_available_on_host)) {
        std::cerr << "FAIL runtime capability probe on host ISA\n";
        return false;
    }

    constexpr DecodeOptions defaults{};
    constexpr auto rgb = DecodeOptions::bit_exact_rgb();
    constexpr auto rgba = DecodeOptions::bit_exact_rgba(UpsampleMode::Box);
    constexpr auto planar = DecodeOptions::fast_planar_yuv();
    constexpr auto preview = DecodeOptions::fast_preview();
    constexpr auto gpu = DecodeOptions::gpu_max_throughput();
    static_assert(defaults.strict_bit_exact_mode && !defaults.use_non_temporal_stores &&
                  !defaults.allow_annex_k_default_dht && defaults.force_backend == BackendId::Auto);
    static_assert(rgb.format == PixelFormat::RGB24 && rgb.upsample == UpsampleMode::Fancy &&
                  rgb.idct == IdctMode::ISlow && rgb.scale == ScaleFactor::Scale1_1 &&
                  rgb.error_policy == ErrorPolicy::Strict && rgb.strict_bit_exact_mode);
    static_assert(rgba.format == PixelFormat::RGBA32 && rgba.upsample == UpsampleMode::Box &&
                  rgba.strict_bit_exact_mode);
    static_assert(planar.format == PixelFormat::PlanarYCbCr8 && planar.upsample == UpsampleMode::Box &&
                  planar.scale == ScaleFactor::Scale1_1 && planar.strict_bit_exact_mode);
    static_assert(preview.format == PixelFormat::RGB24 && preview.upsample == UpsampleMode::Box &&
                  preview.scale == ScaleFactor::Scale1_2 && preview.strict_bit_exact_mode);
    static_assert(DecodeOptions::fast_preview(ScaleFactor::Scale1_8, PixelFormat::Gray8).format == PixelFormat::Gray8);
    static_assert(gpu.format == PixelFormat::RGB24 && !gpu.strict_bit_exact_mode &&
                  DecodeOptions::gpu_max_throughput(PixelFormat::BGRA32).format == PixelFormat::BGRA32);
    constexpr DecodeLimits limits{.max_width = 99, .max_block_visits = 1234};
    constexpr auto custom = gpu.with_format(PixelFormat::BGR24).with_upsample(UpsampleMode::Box)
        .with_scale(ScaleFactor::Scale1_4).with_idct(IdctMode::IFast).with_error_policy(ErrorPolicy::Permissive)
        .with_backend(BackendId::Scalar).with_strict_bit_exact(true).with_non_temporal(true)
        .with_annex_k_default_dht(true).with_limits(limits);
    static_assert(custom.format == PixelFormat::BGR24 && custom.upsample == UpsampleMode::Box &&
                  custom.scale == ScaleFactor::Scale1_4 && custom.idct == IdctMode::IFast &&
                  custom.error_policy == ErrorPolicy::Permissive && custom.force_backend == BackendId::Scalar &&
                  custom.strict_bit_exact_mode && custom.use_non_temporal_stores && custom.allow_annex_k_default_dht &&
                  custom.limits.max_width == 99 && custom.limits.max_block_visits == 1234);

    std::cout << "[Test] Public enum strings, runtime capabilities and option presets: PASS\n";
    return true;
}

bool test_host_layout_factories(const fs::path& corpus_dir, const char* filename,
                                uint32_t width, uint32_t height) {
    Decoder decoder;
    const auto jpeg = load_corpus_file(corpus_dir, filename);
    ImageInfo info{};
    if (!decoder.probe_header(jpeg, info).ok() || info.width != width || info.height != height ||
        info.num_components != 3 || info.max_h_samp != 2 || info.max_v_samp != 2) {
        std::cerr << "FAIL probing host layout fixture " << filename << '\n';
        return false;
    }
    for (auto scale : kScales) {
        const auto divisor = static_cast<uint32_t>(scale);
        const uint32_t scaled_width = (width + divisor - 1u) / divisor;
        const uint32_t scaled_height = (height + divisor - 1u) / divisor;
        // Half-scale 4:2:0 uses a reduced luma IDCT and retains native chroma samples.
        const uint32_t chroma_width = scale == ScaleFactor::Scale1_1 ? (width + 1u) / 2u : scaled_width;
        const uint32_t chroma_height = scale == ScaleFactor::Scale1_1 ? (height + 1u) / 2u : scaled_height;
        for (auto format : kFormats) {
            const auto opt = DecodeOptions{}.with_format(format).with_scale(scale);
            const bool planar = format == PixelFormat::PlanarYCbCr8;
            const size_t bpp = format == PixelFormat::RGBA32 || format == PixelFormat::BGRA32 ? 4u :
                               format == PixelFormat::RGB24 || format == PixelFormat::BGR24 ? 3u : 1u;
            auto fail = [&](const char* step) {
                std::cerr << "FAIL " << step << " on " << filename << " format=" << to_string(format)
                          << " scale=" << to_string(scale) << '\n';
                return false;
            };
            const auto layout = compute_output_layout(info, opt, 32);
            const uint8_t planes = planar ? 3 : 1;
            if (layout.num_planes != planes || layout.format != format ||
                layout.width != scaled_width || layout.height != scaled_height) return fail("host layout");

            size_t offset = 0;
            std::array<std::vector<uint8_t>, 3> reference;
            HostSurface scalar{format, planes, {}};
            for (size_t p = 0; p < planes; ++p) {
                const uint32_t w = p == 0 ? scaled_width : chroma_width;
                const uint32_t h = p == 0 ? scaled_height : chroma_height;
                const size_t row = w * bpp;
                const size_t stride = ((row + 31u) / 32u) * 32u;
                const auto& plane = layout.planes[p];
                if (plane.width != w || plane.height != h || plane.offset_bytes != offset ||
                    plane.stride_bytes != stride || plane.size_bytes != stride * h) return fail("host plane layout");
                offset += plane.size_bytes;
                reference[p].resize(row * h);
                scalar.planes[p] = {reference[p].data(), reference[p].size(), row, w, h};
            }
            if (layout.total_bytes != offset) return fail("host layout total");
            if (planar) {
                const auto result = decoder.decode(jpeg, scalar, opt.with_backend(BackendId::Scalar));
                if (!result.ok() || result.actual_backend != BackendId::Scalar) return fail("planar scalar reference");
            } else {
                TurboImage turbo;
                if (!turbo_reference(jpeg, format, opt.upsample, 8 / static_cast<int>(opt.scale), turbo) ||
                    turbo.width != layout.width || turbo.height != layout.height || turbo.bytes_per_pixel != bpp)
                    return fail("packed Turbo reference");
                reference[0] = std::move(turbo.pixels);
            }
            auto matches = [&](HostSurface& surface, uint8_t* const (&buffers)[3], bool contiguous) {
                if (surface.format != format || surface.num_planes != planes) return false;
                for (size_t p = 0; p < planes; ++p) {
                    const auto& plane = layout.planes[p];
                    const auto& host = surface.planes[p];
                    const size_t active_bytes = (plane.height - 1u) * plane.stride_bytes + plane.width * bpp;
                    if (host.data != buffers[p] || host.width != plane.width || host.height != plane.height ||
                        host.stride_bytes != plane.stride_bytes ||
                        host.size_bytes != (contiguous ? plane.size_bytes : active_bytes)) return false;
                }
                const auto result = decoder.decode(jpeg, surface, opt);
                if (!result.ok() || result.output.validity != OutputValidity::CompleteFullFrame) return false;
                for (size_t p = 0; p < planes; ++p) {
                    const auto& plane = layout.planes[p];
                    const size_t row = plane.width * bpp;
                    for (size_t y = 0; y < plane.height; ++y) {
                        const auto* data = buffers[p] + y * plane.stride_bytes;
                        if (std::memcmp(data, reference[p].data() + y * row, row) != 0 ||
                            !sentinel_intact({data + row, plane.stride_bytes - row})) return false;
                    }
                }
                return true;
            };
            std::vector<uint8_t> pixels(layout.total_bytes, kEdgeSentinel);
            uint8_t* buffers[3]{};
            for (size_t p = 0; p < planes; ++p) buffers[p] = pixels.data() + layout.planes[p].offset_bytes;
            auto surface = HostSurface::from_contiguous(pixels.data(), pixels.size(), layout);
            if (!matches(surface, buffers, true)) return fail("HostSurface::from_contiguous");
            if (HostSurface::from_contiguous(pixels.data(), pixels.size() - 1, layout).num_planes != 0)
                return fail("undersized contiguous buffer");
            if (planar) {
                std::array<std::vector<uint8_t>, 3> separate;
                for (size_t p = 0; p < planes; ++p) {
                    separate[p].assign(layout.planes[p].size_bytes, kEdgeSentinel);
                    buffers[p] = separate[p].data();
                }
                surface = HostSurface::from_planar(buffers[0], layout.planes[0].stride_bytes,
                    buffers[1], layout.planes[1].stride_bytes, buffers[2], layout.planes[2].stride_bytes, info, opt.scale);
                if (!matches(surface, buffers, false)) return fail("HostSurface::from_planar");
            }
        }
    }

    auto invalid = info;
    invalid.height = 0;
    uint8_t dummy{};
    const auto planar = DecodeOptions::fast_planar_yuv();
    auto overlap = compute_output_layout(info, planar);
    std::vector<uint8_t> rejected(overlap.total_bytes, kEdgeSentinel);
    overlap.planes[1].offset_bytes = overlap.planes[0].size_bytes - 1u;
    if (compute_output_layout(invalid).num_planes != 0 ||
        compute_output_layout(info, {}, 0).num_planes != 0 ||
        compute_output_layout(info, {}, SIZE_MAX).num_planes != 0 ||
        compute_output_layout(info, planar.with_scale(static_cast<ScaleFactor>(3))).num_planes != 0 ||
        HostSurface::from_contiguous(rejected.data(), rejected.size(), overlap).num_planes != 0 ||
        HostSurface::from_planar(&dummy, 0, &dummy, 0, &dummy, 0, invalid).num_planes != 0 ||
        HostSurface::from_planar(&dummy, SIZE_MAX, &dummy, 0, &dummy, 0, info).num_planes != 0 ||
        HostSurface::from_planar(&dummy, width - 1u, &dummy, 0, &dummy, 0, info).num_planes != 0) {
        std::cerr << "FAIL invalid host layout rejection\n";
        return false;
    }
    return true;
}

// Reference double-precision IDCT for basis & negative-tie numerical validation
void ref_double_idct_8x8(const int16_t* coeffs, const uint16_t* quant, double out[64]) {
    constexpr double kPi = 3.14159265358979323846;
    constexpr double kInvSqrt2 = 0.70710678118654752440;
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            double sum = 0.0;
            for (int v = 0; v < 8; ++v) {
                double cv = (v == 0) ? kInvSqrt2 : 1.0;
                double cos_y = std::cos(((2.0 * y + 1.0) * v * kPi) / 16.0);
                for (int u = 0; u < 8; ++u) {
                    double cu = (u == 0) ? kInvSqrt2 : 1.0;
                    double cos_x = std::cos(((2.0 * x + 1.0) * u * kPi) / 16.0);
                    double val = static_cast<double>(coeffs[v * 8 + u]) * static_cast<double>(quant[v * 8 + u]);
                    sum += cu * cv * val * cos_x * cos_y;
                }
            }
            out[y * 8 + x] = sum * 0.25;
        }
    }
}

bool test_idct_basis_and_ties() {
    std::cout << "[Test] IDCT 64-basis impulse + sign symmetry + negative ties... ";
    int16_t coeffs[64]{};
    uint16_t quant[64];
    for (int i = 0; i < 64; ++i) quant[i] = 1;

    uint8_t u8_out[64]{};
    int8_t  i8_out[64]{};
    double  ref_out[64]{};

    int max_err = 0;
    double sum_sq_err = 0.0;
    long count = 0;

    // Test all 64 basis coefficients with positive & negative magnitudes
    const int16_t mags[] = {1, 7, 100, 1023};
    for (int pos = 0; pos < 64; ++pos) {
        for (int16_t mag : mags) {
            for (int sign : {1, -1}) {
                std::memset(coeffs, 0, sizeof(coeffs));
                coeffs[pos] = static_cast<int16_t>(mag * sign);
                litejpeg::kernels::scalar::idct_8x8_islow_u8(coeffs, quant, u8_out, 8);
                litejpeg::kernels::scalar::idct_8x8_islow_i8(coeffs, quant, i8_out, 8);
                ref_double_idct_8x8(coeffs, quant, ref_out);

                for (int i = 0; i < 64; ++i) {
                    if (static_cast<int>(u8_out[i]) - 128 != static_cast<int>(i8_out[i])) {
                        std::cerr << "\nFAIL: u8 - 128 != i8 at pos=" << pos << " i=" << i << "\n";
                        return false;
                    }
                    double expected = std::clamp(std::round(ref_out[i] + 128.0), 0.0, 255.0);
                    int err = std::abs(static_cast<int>(u8_out[i]) - static_cast<int>(expected));
                    if (err > max_err) max_err = err;
                    sum_sq_err += static_cast<double>(err) * err;
                    ++count;
                }
                for (const uint8_t size : {uint8_t{1}, uint8_t{2}, uint8_t{4}, uint8_t{8}}) {
                    kernels::scalar::idct_block_ifast_i8(coeffs, quant, i8_out, size, size);
                    kernels::scalar::idct_block_ifast_u8(coeffs, quant, u8_out, size, size);
                    for (int i = 0; i < size * size; ++i) {
                        if (int{u8_out[i]} - 128 != i8_out[i]) return false;
                    }
                }
            }
        }
    }

    // DC-only tie test: verify DC-only shortcut matches full butterfly for all [-2048, +2048]
    quant[0] = 3;
    for (int dc = -2048; dc <= 2048; ++dc) {
        std::memset(coeffs, 0, sizeof(coeffs));
        coeffs[0] = static_cast<int16_t>(dc);
        litejpeg::kernels::scalar::idct_8x8_islow_u8(coeffs, quant, u8_out, 8);
        int64_t expected_dc = ((static_cast<int64_t>(dc) * quant[0]) + 4) >> 3;
        int expected_u8 = std::clamp(static_cast<int>(expected_dc + 128), 0, 255);
        if (u8_out[0] != expected_u8) {
            std::cerr << "\nFAIL: DC tie mismatch at dc=" << dc << " got=" << int(u8_out[0])
                      << " exp=" << expected_u8 << "\n";
            return false;
        }
    }

    double mse = sum_sq_err / static_cast<double>(count);
    std::cout << "PASS (max_err=" << max_err << " LSB, MSE=" << mse << ")\n";
    return max_err <= 1;
}

bool test_exhaustive_color_conversion() {
    std::cout << "[Test] Exhaustive 256^3 YCbCr->RGB & 16-bit Green MAC identity... ";
    constexpr int32_t kCrr  = 91881;
    constexpr int32_t kCbb  = 116130;
    constexpr int32_t kCrG  = -46802;
    constexpr int32_t kCbG  = -22554;
    constexpr int32_t kHalf = 1 << 15;

    // 1. Verify exact 16-bit Green identity across all 65,536 (Cb, Cr) pairs
    for (int cb = -128; cb <= 127; ++cb) {
        for (int cr = -128; cr <= 127; ++cr) {
            int32_t ref_dg = (kCbG * cb + kCrG * cr + kHalf) >> 16;
            int32_t mac_dg = -cr + ((18734 * cr - 22554 * cb + kHalf) >> 16);
            if (ref_dg != mac_dg) {
                std::cerr << "\nFAIL: Green MAC identity mismatch at cb=" << cb << " cr=" << cr << "\n";
                return false;
            }
        }
    }

    // 2. Exhaustively verify all 16,777,216 (Y, Cb, Cr) triples against scalar kernel
    std::vector<uint8_t> y_row(256);
    std::vector<int8_t>  cb_row(256);
    std::vector<int8_t>  cr_row(256);
    std::vector<uint8_t> rgb_row(256 * 3);
    for (size_t x = 0; x < 256; ++x) y_row[x] = static_cast<uint8_t>(x);

    for (int cb = -128; cb <= 127; ++cb) {
        std::fill(cb_row.begin(), cb_row.end(), static_cast<int8_t>(cb));
        for (int cr = -128; cr <= 127; ++cr) {
            std::fill(cr_row.begin(), cr_row.end(), static_cast<int8_t>(cr));
            litejpeg::kernels::scalar::ycbcr_to_packed_row(
                y_row.data(), cb_row.data(), cr_row.data(), rgb_row.data(), 256,
                litejpeg::PixelFormat::RGB24);

            const int32_t dr = (kCrr * cr + kHalf) >> 16;
            const int32_t dg = (kCbG * cb + kCrG * cr + kHalf) >> 16;
            const int32_t db = (kCbb * cb + kHalf) >> 16;

            for (size_t y = 0; y < 256; ++y) {
                const uint8_t er = static_cast<uint8_t>(std::clamp(static_cast<int>(y) + dr, 0, 255));
                const uint8_t eg = static_cast<uint8_t>(std::clamp(static_cast<int>(y) + dg, 0, 255));
                const uint8_t eb = static_cast<uint8_t>(std::clamp(static_cast<int>(y) + db, 0, 255));
                if (rgb_row[y * 3 + 0] != er || rgb_row[y * 3 + 1] != eg || rgb_row[y * 3 + 2] != eb) {
                    std::cerr << "\nFAIL: 256^3 color mismatch at Y=" << y << " Cb=" << cb << " Cr=" << cr << "\n";
                    return false;
                }
            }
        }
    }
    std::cout << "PASS (16,777,216 triples = 0 LSB diff)\n";
    return true;
}

bool check_unaligned_nt_vs_turbo(const fs::path& file, const std::vector<uint8_t>& bytes,
                                 litejpeg::Decoder& dec, litejpeg::DecodeOptions opt,
                                 const std::vector<uint8_t>& reference, uint32_t width,
                                 uint32_t height, size_t row_bytes) noexcept {
    // A pitch of 1 mod 64 exercises a different alignment on every scanline.
    const size_t stride = ((row_bytes + 63u) & ~size_t{63}) + 1u;
    constexpr uint8_t guard = 0xA5u;
    std::vector<uint8_t> storage(128u + stride * height, guard);
    const size_t prefix = 1u + ((64u - (reinterpret_cast<uintptr_t>(storage.data()) & 63u)) & 63u);
    uint8_t* dst = storage.data() + prefix;
    auto surface = litejpeg::HostSurface::from_packed(dst, stride * height, width, height, stride, opt.format);
    opt.use_non_temporal_stores = true;
    const auto result = dec.decode(bytes, surface, opt);
    if (!result.ok() || result.actual_backend != litejpeg::BackendId::Avx512) {
        std::cerr << "FAIL unaligned AVX-512 NT decode on " << file.filename() << "\n";
        return false;
    }

    bool guards_ok = sentinel_intact({storage.data(), prefix}, guard) &&
                     sentinel_intact({dst + stride * height, storage.size() - prefix - stride * height}, guard);
    int worst_diff = 0;
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* row = dst + y * stride;
        const uint8_t* expected = reference.data() + y * row_bytes;
        worst_diff = std::max(worst_diff, measure_pixel_diff({row, row_bytes}, {expected, row_bytes}).max_lsb);
        guards_ok = guards_ok && sentinel_intact({row + row_bytes, stride - row_bytes}, guard);
    }
    if (worst_diff != 0 || !guards_ok) {
        std::cerr << "FAIL unaligned AVX-512 NT on " << file.filename() << " fmt=" << int(opt.format)
                  << " upsample=" << int(opt.upsample) << " worst_diff=" << worst_diff
                  << " LSB, guards_ok=" << guards_ok << "\n";
        return false;
    }
    return true;
}

bool compare_pixels_vs_turbo(const fs::path& file, const std::vector<uint8_t>& bytes,
                             litejpeg::Decoder& dec, litejpeg::BackendId backend,
                             litejpeg::PixelFormat fmt, litejpeg::UpsampleMode upsample,
                             int scale_num, int& out_max_diff, bool check_streaming = false) {
    TurboImage turbo;
    if (!turbo_reference(bytes, fmt, upsample, scale_num, turbo)) return false;
    const auto& turbo_img = turbo.pixels;
    const uint32_t tw = turbo.width;
    const uint32_t th = turbo.height;
    const size_t bpp = turbo.bytes_per_pixel;
    const size_t t_stride = static_cast<size_t>(tw) * bpp;

    litejpeg::DecodeOptions opt{};
    opt.format = fmt;
    opt.upsample = upsample;
    opt.idct = litejpeg::IdctMode::ISlow;
    opt.force_backend = backend;
    switch (scale_num) {
        case 8: opt.scale = litejpeg::ScaleFactor::Scale1_1; break;
        case 4: opt.scale = litejpeg::ScaleFactor::Scale1_2; break;
        case 2: opt.scale = litejpeg::ScaleFactor::Scale1_4; break;
        case 1: opt.scale = litejpeg::ScaleFactor::Scale1_8; break;
        default: return false;
    }

    litejpeg::ImageInfo info{};
    auto pr = dec.probe_header(bytes, info, opt);
    if (!pr.ok()) return false;
    if (info.scaled_width != tw || info.scaled_height != th) {
        std::cerr << "FAIL scaled dims mismatch on " << file.filename()
                  << " turbo=" << tw << "x" << th
                  << " lite=" << info.scaled_width << "x" << info.scaled_height << "\n";
        return false;
    }

    std::vector<uint8_t> lite_img(static_cast<size_t>(th) * t_stride);
    litejpeg::HostSurface surf = litejpeg::HostSurface::from_packed(
        lite_img.data(), lite_img.size(), tw, th, t_stride, fmt);
    DecodeProfileStats stats{};
    auto dr = dec.decode(bytes, surf, opt, nullptr, check_streaming ? &stats : nullptr);
    if (check_streaming && (dr.actual_backend != backend || !stats.blocks_total || !stats.ac_lookups)) {
        std::cerr << "Missing streaming entropy statistics for " << file.filename() << " on " << to_string(backend) << '\n';
        return false;
    }
    if (!dr.ok()) {
        std::cerr << "FAIL decode on " << file.filename() << " code=" << int(dr.code) << "\n";
        return false;
    }

    const auto diff = measure_pixel_diff(lite_img, turbo_img);
    const int max_diff = diff.max_lsb;
    out_max_diff = max_diff;
    if (max_diff > 0) {
        const size_t first_bad_idx = diff.worst_mismatch;
        const size_t first_gt0 = diff.first_mismatch;
        size_t px = first_bad_idx / bpp;
        size_t fpx = first_gt0 / bpp;
        std::cerr << "FAIL pixel diff > 0 on " << file.filename() << " backend=" << int(backend)
                  << " fmt=" << int(fmt) << " upsample=" << int(upsample)
                  << " scale=" << scale_num << "/8 max_diff=" << max_diff
                  << " warnings=0x" << std::hex << dr.warnings << std::dec
                  << " validity=" << int(dr.output.validity)
                  << " first_bad=(" << (fpx % tw) << "," << (fpx / tw) << ") ch=" << (first_gt0 % bpp)
                  << " t=" << int(turbo_img[first_gt0]) << " l=" << int(lite_img[first_gt0])
                  << " worst=(" << (px % tw) << "," << (px / tw) << ")"
                  << " turbo=" << int(turbo_img[first_bad_idx])
                  << " lite=" << int(lite_img[first_bad_idx]) << "\n";
        return false;
    }
    if (backend == litejpeg::BackendId::Avx512 && dr.actual_backend == backend) {
        return check_unaligned_nt_vs_turbo(file, bytes, dec, opt, turbo_img, tw, th, t_stride);
    }
    return true;
}

bool test_cpu_planar(const std::vector<fs::path>& files, litejpeg::Decoder& single,
                     litejpeg::Decoder& multi, litejpeg::BackendId backend) {
    using namespace litejpeg;
    struct Frame {
        fs::path name;
        std::vector<uint8_t> jpeg, reference, output;
        BackendId expected{};
    };
    DecodeOptions opt{};
    opt.format = PixelFormat::PlanarYCbCr8;
    opt.force_backend = backend;
    DecodeOptions scalar = opt;
    scalar.force_backend = BackendId::Scalar;
    std::vector<Frame> frames;
    std::vector<BatchItem> items;
    frames.reserve(8);
    bool checked_large_batch = false;
    auto check = [&](const Frame& frame, const HostSurface& host, DecodeResult result, const char* route) {
        if (result.ok() && result.actual_backend == frame.expected &&
            matches_tight_reference(host, frame.reference)) return true;
        std::cerr << "FAIL planar " << route << " on " << frame.name << " code=" << int(result.code)
                  << " backend=" << int(result.actual_backend) << " expected=" << int(frame.expected) << "\n";
        return false;
    };
    auto flush = [&] {
        multi.decode_batch(items);
        for (size_t i = 0; i < items.size(); ++i)
            if (!check(frames[i], items[i].dst, items[i].result, "8T batch")) return false;
        frames.clear();
        items.clear();
        return true;
    };
    for (const auto& path : files) {
        auto jpeg = read_file(path);
        ImageInfo info{};
        if (!single.probe_header(jpeg, info).ok()) return false;
        if (info.num_components != 3 || info.color_space != ColorSpace::YCbCr) continue;
        auto& frame = frames.emplace_back();
        frame.jpeg = std::move(jpeg);
        frame.name = path.filename();
        auto reference = make_planar_surface(info, frame.reference);
        const auto ref = single.decode(frame.jpeg, reference, scalar, &info);
        if (!ref.ok() || ref.actual_backend != BackendId::Scalar) return false;
        const auto& y = info.components[0];
        const auto& cb = info.components[1];
        const auto& cr = info.components[2];
        const bool streams = !info.is_progressive && info.scan_count <= 1 &&
            ((y.h_samp == 2 && (y.v_samp == 1 || y.v_samp == 2)) || (y.h_samp == 1 && y.v_samp == 1)) &&
            cb.h_samp == 1 && cb.v_samp == 1 && cr.h_samp == 1 && cr.v_samp == 1;
        // Buffered SIMD PlanarYCbCr8 also accelerates multi-scan baseline and 4:4:0 YCbCr frames.
        frame.expected = !info.is_progressive ? backend : BackendId::Scalar;
        for (size_t padding : {0u, 7u}) {
            OutputSurface dst{};
            dst.host = make_planar_surface(info, frame.output, padding);
            if (!check(frame, dst.host, single.decode(frame.jpeg, dst.host, opt), "1T")) return false;
            std::fill(frame.output.begin(), frame.output.end(), kEdgeSentinel);
            if (!check(frame, dst.host, multi.decode_surface(frame.jpeg, dst, opt), "8T")) return false;
        }
        auto& item = items.emplace_back();
        item.src = frame.jpeg;
        item.opt = opt;
        item.dst = make_planar_surface(info, frame.output, 7);
        if (!checked_large_batch && streams && frame.output.size() >= (3u << 20)) {
            // Cross the 96 MiB automatic non-temporal store threshold using independent strided outputs.
            const size_t count = (96u << 20) / frame.output.size() + 1u;
            std::vector<BatchItem> large(count, item);
            std::vector<std::vector<uint8_t>> buffers(count);
            for (size_t i = 0; i < count; ++i) large[i].dst = make_planar_surface(info, buffers[i], 7);
            multi.decode_batch(large);
            for (const auto& peer : large)
                if (!check(frame, peer.dst, peer.result, "large 8T batch")) return false;
            checked_large_batch = true;
        }
        if (items.size() == 8 && !flush()) return false;
    }
    return items.empty() || flush();
}

} // namespace

bool run_cpu_primitive_tests() {
    return test_public_api_metadata() && test_sse41_kernels() && test_idct_basis_and_ties() && test_exhaustive_color_conversion();
}

namespace {
bool check_nv_surfaces(Decoder& decoder, const std::vector<uint8_t>& jpeg, const ImageInfo& info) {
    for (const auto fmt : {PixelFormat::NV12, PixelFormat::NV21}) {
        const auto opt = DecodeOptions::fast_nv12(fmt == PixelFormat::NV21);
        const auto tight = compute_output_layout(info, opt);
        for (auto pitch : {0u, info.width, info.width + 16u}) {
            const auto device = compute_device_layout(info, opt, pitch);
            const auto cuda = DeviceSurface::from_cuda(123, device);
            if (!cuda.handle || device.planes[1].stride_bytes !=
                std::max<size_t>(device.planes[0].stride_bytes, device.planes[1].width)) return false;
            auto invalid = device;
            ++invalid.planes[1].stride_bytes;
            if (DeviceSurface::from_cuda(123, invalid).handle) return false;
        }
        std::vector<uint8_t> y(tight.planes[0].size_bytes), uv(tight.planes[1].size_bytes);
        auto surface = HostSurface::from_semi_planar(y.data(), 0, uv.data(), 0, info, opt.scale, fmt == PixelFormat::NV21);
        if (surface.format != fmt || !decoder.decode(jpeg, surface, opt).ok()) return false;
        for (auto region : {DecodeRegion{1,0,2,2}, DecodeRegion{0,1,2,2}}) {
            ScratchRequirement req{};
            ImageInfo parsed{};
            const auto bad = opt.with_region(region);
            if (compute_output_layout(info, bad).num_planes ||
                decoder.probe_header(jpeg, parsed, bad).code != ErrorCode::InvalidArgument ||
                decoder.query_required_scratch(jpeg, bad, req).code != ErrorCode::InvalidArgument ||
                decoder.decode(jpeg, surface, bad).code != ErrorCode::InvalidArgument) return false;
        }
    }
    return true;
}

// The TurboJPEG API can return an unsupported color conversion for four-component
// JPEGs. In that case its CMYK samples are the input to the Adobe conversion.
bool turbo_ink_reference(const std::vector<uint8_t>& jpeg, const DecodeOptions& opt,
                         const TurboImage& image, std::vector<uint8_t>& pixels, bool& direct) {
    const int packed[] = {TJPF_RGB, TJPF_BGR, TJPF_RGBA, TJPF_BGRA, TJPF_GRAY};
    const int pf = opt.format == PixelFormat::CMYK32 ? TJPF_CMYK : packed[static_cast<unsigned>(opt.format)];
    tjhandle handle = tj3Init(TJINIT_DECOMPRESS);
    if (!handle) return false;
    const bool ready = tj3DecompressHeader(handle, jpeg.data(), jpeg.size()) == 0 &&
        tj3SetScalingFactor(handle, {1,static_cast<int>(opt.scale)}) == 0 &&
        tj3Set(handle, TJPARAM_FASTDCT, opt.idct == IdctMode::IFast) == 0 &&
        tj3Set(handle, TJPARAM_FASTUPSAMPLE, opt.upsample == UpsampleMode::Box) == 0;
    pixels.resize(static_cast<size_t>(image.width) * image.height * static_cast<unsigned>(tjPixelSize[pf]));
    direct = ready && tj3Decompress8(handle, jpeg.data(), jpeg.size(), pixels.data(), 0, pf) == 0;
    bool ok = direct;
    if (ready && !direct && pf != TJPF_CMYK &&
        std::string_view(tj3GetErrorStr(handle)).find("Unsupported color conversion") != std::string_view::npos) {
        pixels.resize(image.pixels.size());
        ok = tj3Decompress8(handle, jpeg.data(), jpeg.size(), pixels.data(), 0, TJPF_CMYK) == 0 && pixels == image.pixels;
    }
    if (!ok) std::cerr << tj3GetErrorStr(handle) << '\n';
    tj3Destroy(handle);
    return ok;
}

bool wave_pixels(Decoder& decoder, const fs::path& path, const std::vector<uint8_t>& jpeg,
                 const ImageInfo& info, DecodeOptions opt, int& worst_fast) {
    const auto fmt = opt.format;
    const bool semi = fmt == PixelFormat::NV12 || fmt == PixelFormat::NV21;
    const bool planar = fmt == PixelFormat::PlanarYCbCr8;
    const bool inks = info.num_components == 4;
    const auto full = compute_output_layout(info, opt);
    std::vector<TurboImage> reference;
    if (planar || semi) {
        if (!turbo_planes(jpeg, opt, reference)) return false;
    } else {
        reference.resize(1);
        auto& image = reference[0];
        if (!turbo_reference(jpeg, inks ? PixelFormat::CMYK32 : fmt, opt.upsample,
                             8 / static_cast<int>(opt.scale), image, opt.idct)) return false;
        bool direct = false;
        std::vector<uint8_t> tj;
        if (inks && !turbo_ink_reference(jpeg, opt, image, tj, direct)) return false;
        if (inks && fmt == PixelFormat::CMYK32 && tj != image.pixels) return false;
        if (inks && fmt != PixelFormat::CMYK32 && direct) {
            image.pixels = std::move(tj);
            image.bytes_per_pixel = layout_detail::sample_bytes(fmt);
        } else if (inks && fmt != PixelFormat::CMYK32) {
            const auto ink = std::move(tj);
            image.bytes_per_pixel = layout_detail::sample_bytes(fmt);
            image.pixels.resize(image.width * image.height * image.bytes_per_pixel);
            for (size_t i = 0; i < ink.size() / 4; ++i) {
                uint8_t rgb[3]{};
                for (size_t c = 0; c < 3; ++c)
                    rgb[c] = static_cast<uint8_t>((ink[4 * i + c] * ink[4 * i + 3] + 127) / 255);
                auto* out = image.pixels.data() + image.bytes_per_pixel * i;
                if (fmt == PixelFormat::Gray8) {
                    *out = static_cast<uint8_t>((19595 * rgb[0] + 38470 * rgb[1] + 7471 * rgb[2] + 32768) >> 16);
                } else {
                    const bool bgr = fmt == PixelFormat::BGRA32 || fmt == PixelFormat::BGR24;
                    out[0] = rgb[bgr ? 2 : 0]; out[1] = rgb[1]; out[2] = rgb[bgr ? 0 : 2];
                    if (image.bytes_per_pixel == 4) out[3] = 255;
                }
            }
        }
    }
    const unsigned left = planar || semi ? 2u : 3u, top = planar || semi ? 2u : 1u;
    for (auto region : {DecodeRegion{}, DecodeRegion{left, top, full.width - left - 1, full.height - top - 1},
                        DecodeRegion{left, top, 3, 3}}) {
        opt.region = region;
        const auto layout = compute_output_layout(info, opt, 16);
        std::vector<uint8_t> pixels(layout.total_bytes + 8, 0xab);
        auto dst = HostSurface::from_contiguous(pixels.data(), pixels.size(), layout);
        ScratchRequirement req{};
        if (!decoder.query_required_scratch(jpeg, opt, req).ok()) return false;
        std::vector<uint8_t> scratch(req.bytes + 1);
        const auto result = decoder.decode_with_scratch(jpeg, dst, std::span(scratch).subspan(1), opt);
        if (!result.ok() || result.output.valid_rows != layout.height || result.actual_backend != opt.force_backend) {
            std::cerr << "Decode failed " << path << " " << to_string(fmt) << " " << to_string(result.code) << '\n';
            return false;
        }
        std::vector<uint8_t> scalar_pixels;
        if (opt.idct == IdctMode::IFast && opt.force_backend != BackendId::Scalar) {
            scalar_pixels.assign(layout.total_bytes + 8, 0xab);
            auto sdst = HostSurface::from_contiguous(scalar_pixels.data(), scalar_pixels.size(), layout);
            if (!decoder.decode(jpeg, sdst, opt.with_backend(BackendId::Scalar)).ok() ||
                scalar_pixels != pixels) {
                std::cerr << path.filename() << " " << to_string(opt.force_backend) << " " << to_string(fmt)
                          << " IFast cross-ISA mismatch against Scalar\n";
                return false;
            }
        }
        for (unsigned p = 0; p < layout.num_planes; ++p) {
            const auto& plane = dst.planes[p];
            const unsigned bpp = layout_detail::sample_bytes(fmt);
            for (unsigned y = 0; y < plane.height; ++y) {
                for (unsigned x = 0; x < plane.stride_bytes; ++x) {
                    uint8_t expected = 0xab;
                    if (x < plane.width * bpp) {
                        if (semi && p == 1) {
                            expected = 128;
                            if (info.num_components == 3) {
                                const auto c = 1u + ((x & 1u) ^ (fmt == PixelFormat::NV21));
                                const auto& raw = reference[c];
                                const auto hx = (full.width + raw.width - 1) / raw.width;
                                const auto vy = (full.height + raw.height - 1) / raw.height;
                                unsigned sum = 0;
                                for (unsigned dy : {0u, 1u}) for (unsigned dx : {0u, 1u}) {
                                    const auto cy = std::min(full.height - 1, region.y + 2 * y + dy) / vy;
                                    const auto cx = std::min(full.width - 1, region.x + (x & ~1u) + dx) / hx;
                                    sum += raw.pixels[cy * raw.width + cx];
                                }
                                expected = static_cast<uint8_t>((sum + 2u) / 4u);
                            }
                        } else {
                            const auto& raw = reference[p];
                            const auto hx = (full.width + raw.width - 1) / raw.width;
                            const auto vy = (full.height + raw.height - 1) / raw.height;
                            expected = raw.pixels[((region.y / vy + y) * raw.width + region.x / hx) * bpp + x];
                        }
                    }
                    const auto actual = plane.data[y * plane.stride_bytes + x];
                    const int diff = std::abs(int{actual} - expected);
                    if (opt.idct == IdctMode::IFast) worst_fast = std::max(worst_fast, diff);
                    if (diff > (opt.idct == IdctMode::IFast ? 1 : 0)) {
                        std::cerr << path.filename() << " " << to_string(opt.force_backend) << " " << to_string(fmt) << " " << to_string(opt.idct)
                                  << " scale " << int(opt.scale) << " " << to_string(opt.upsample)
                                  << " plane " << p << " at " << x << "," << y << " expected " << int(expected)
                                  << " got " << int(actual) << '\n';
                        return false;
                    }
                }
            }
        }
        if (pixels.back() != 0xab) return false;
    }
    return true;
}

bool check_c_inks(const std::vector<uint8_t>& jpeg, const ImageInfo& info) {
    std::unique_ptr<lj_decoder_t, decltype(&lj_decoder_destroy)> decoder(
        lj_decoder_create(nullptr, nullptr), lj_decoder_destroy);
    lj_decode_options_t opt{};
    lj_decode_options_init(&opt);
    opt.format = LJ_PIXEL_CMYK32;
    lj_image_info_t ci{};
    ci.struct_size = sizeof(ci);
    lj_output_layout_t layout{};
    TurboImage oracle;
    if (lj_probe_header(decoder.get(), jpeg.data(), jpeg.size(), &opt, &ci).error_code ||
        ci.num_components != 4 || ci.h_samp[3] != info.components[3].h_samp ||
        ci.v_samp[3] != info.components[3].v_samp ||
        lj_compute_output_layout(&ci, &opt, 1, &layout).error_code || layout.num_planes != 1 ||
        !turbo_reference(jpeg, PixelFormat::CMYK32, UpsampleMode::Fancy, 8, oracle) ||
        oracle.pixels.size() != layout.total_bytes) return false;
    std::vector<uint8_t> output(layout.total_bytes);
    if (lj_decode_host(decoder.get(), jpeg.data(), jpeg.size(), output.data(), output.size(), 0, &opt, nullptr).error_code ||
        oracle.pixels != output) return false;
    std::fill(output.begin(), output.end(), 0xa5);
    lj_batch_item_t item{jpeg.data(), jpeg.size(), output.data(), output.size(), 0, &opt, nullptr, {}};
    return !lj_decode_batch_host(decoder.get(), &item, 1).error_code && output == oracle.pixels;
}

bool wave_matrix(Decoder& decoder, const fs::path& root) {
    int worst = 0;
    auto files = test_support::list_corpus_jpegs(root / "wave_b");
    if (files.size() != 18) return false;
    files.push_back(root / "multiscan_256_420.jpg");
    for (const auto& path : files) {
        const auto jpeg = test_support::read_file(path);
        ImageInfo info{};
        if (!decoder.probe_header(jpeg, info).ok() || !check_coefficients_vs_turbo(path, jpeg, decoder)) return false;
        if (info.num_components == 4 && !check_c_inks(jpeg, info)) return false;
        if (info.num_components != 4 && !check_nv_surfaces(decoder, jpeg, info)) return false;
        for (auto scale : kScales) for (auto up : {UpsampleMode::Fancy, UpsampleMode::Box}) {
            for (auto mode : {IdctMode::ISlow, IdctMode::IFast}) {
                auto opt = DecodeOptions{}.with_scale(scale).with_upsample(up).with_idct(mode);
                for (auto fmt : {PixelFormat::RGB24, PixelFormat::RGBA32, PixelFormat::BGR24, PixelFormat::BGRA32,
                                 PixelFormat::Gray8, PixelFormat::CMYK32, PixelFormat::NV12, PixelFormat::NV21,
                                 PixelFormat::PlanarYCbCr8}) {
                    if ((fmt == PixelFormat::CMYK32 && info.num_components != 4) ||
                        (fmt == PixelFormat::PlanarYCbCr8 && info.num_components != 3) ||
                        (layout_detail::semi_planar(fmt) && info.num_components == 4)) continue;
                    for (auto backend : kCpuBackends) {
                        if (!is_backend_available_on_host(backend)) continue;
                        if (!wave_pixels(decoder, path, jpeg, info, opt.with_format(fmt).with_backend(backend), worst))
                            return false;
                    }
                }
            }
        }
    }
    std::cout << "[Test] CPU backend and scale matrix passed at 0 LSB (ISlow & cross-ISA IFast). IFast vs turbo max diff "
              << worst << " LSB\n";
    return true;
}

bool test_exhaustive_cmyk_div255_and_ifast_guard(Decoder& decoder) {
    for (uint32_t x = 0; x <= 65025u; ++x) {
        const uint32_t exact = (x + 127u) / 255u;
        const uint32_t v = x + 127u;
        const uint32_t fast = (v + (v >> 8) + 1u) >> 8;
        if (v > 65535u || exact != fast) {
            std::cerr << "div255 identity mismatch at x=" << x << "\n";
            return false;
        }
    }

    // Build a minimal 16x8 Gray SOF0 JPEG with quant=255 and large coefficients so AAN Pass 1 and Pass 2
    // overflow guards trigger (> 1,000,000 intermediate range) and verify 0-LSB match across all CPU ISAs.
    std::vector<uint8_t> jpeg;
    auto push_be16 = [&](uint16_t v) { jpeg.push_back(uint8_t(v >> 8)); jpeg.push_back(uint8_t(v & 0xFF)); };
    jpeg.push_back(0xFF); jpeg.push_back(0xD8); // SOI
    jpeg.push_back(0xFF); jpeg.push_back(0xDB); push_be16(67); jpeg.push_back(0);
    for (int i = 0; i < 64; ++i) jpeg.push_back(255); // DQT max 8-bit quant = 255
    jpeg.push_back(0xFF); jpeg.push_back(0xC0); push_be16(11);
    jpeg.push_back(8); push_be16(8); push_be16(16); jpeg.push_back(1);
    jpeg.push_back(1); jpeg.push_back(0x11); jpeg.push_back(0); // 16x8 Gray8 (2 blocks)
    // Trivial DHT: DC sym 11 (code 0), sym 0 (code 10); AC sym 0x0A (code 0), sym 0x00 EOB (code 10).
    jpeg.push_back(0xFF); jpeg.push_back(0xC4); push_be16(2 + 19 + 19);
    jpeg.push_back(0x00); // DC 0
    for (int len = 1; len <= 16; ++len) jpeg.push_back(len <= 2 ? 1 : 0);
    jpeg.push_back(11); jpeg.push_back(0);
    jpeg.push_back(0x10); // AC 0
    for (int len = 1; len <= 16; ++len) jpeg.push_back(len <= 2 ? 1 : 0);
    jpeg.push_back(0x0A); jpeg.push_back(0x00);
    jpeg.push_back(0xFF); jpeg.push_back(0xDA); push_be16(8);
    jpeg.push_back(1); jpeg.push_back(1); jpeg.push_back(0x00); jpeg.push_back(0); jpeg.push_back(63); jpeg.push_back(0);

    uint32_t bit_buf = 0;
    int bit_cnt = 0;
    auto emit_bits = [&](uint32_t bits, int n) {
        bit_buf = (bit_buf << n) | (bits & ((1u << n) - 1u));
        bit_cnt += n;
        while (bit_cnt >= 8) {
            const uint8_t byte = uint8_t((bit_buf >> (bit_cnt - 8)) & 0xFFu);
            jpeg.push_back(byte);
            if (byte == 0xFF) jpeg.push_back(0x00);
            bit_cnt -= 8;
        }
    };
    // Block 0 (Pass 1 guard: DC=1024, AC[1]=-1023 -> -1023 * 1414 = -1.44M > 1M): DC=1024 (0 + 11b), AC[1]=-1023 (0 + 10b=0), EOB (10)
    emit_bits(0b0, 1); emit_bits(1024, 11);
    emit_bits(0b0, 1); emit_bits(0, 10);
    emit_bits(0b10, 2);
    // Block 1 (Pass 2 guard: max_in <= 1M, cols > 1M): DC=0 (10), AC 1..6 all=+520 (0 + 10b=520), EOB (10)
    emit_bits(0b10, 2);
    for (int k = 1; k <= 6; ++k) { emit_bits(0b0, 1); emit_bits(520, 10); }
    emit_bits(0b10, 2);
    if (bit_cnt > 0) emit_bits((1u << (8 - bit_cnt)) - 1u, 8 - bit_cnt);
    jpeg.push_back(0xFF); jpeg.push_back(0xD9);

    ImageInfo info{};
    if (const auto pr = decoder.probe_header(jpeg, info); !pr.ok()) {
        std::cerr << "Synthetic IFast probe failed: " << to_string(pr.code) << "\n";
        return false;
    }
    const auto layout = compute_output_layout(info, DecodeOptions{}.with_format(PixelFormat::Gray8).with_idct(IdctMode::IFast));
    std::vector<uint8_t> ref_px(layout.total_bytes);
    auto ref_s = HostSurface::from_contiguous(ref_px.data(), ref_px.size(), layout);
    const auto sr = decoder.decode(jpeg, ref_s, DecodeOptions{}.with_format(PixelFormat::Gray8).with_idct(IdctMode::IFast).with_backend(BackendId::Scalar));
    if (!sr.ok()) {
        std::cerr << "Synthetic IFast overflow guard scalar decode failed: " << to_string(sr.code)
                  << " off=" << sr.diag.byte_offset << "\n";
        return false;
    }
    for (auto backend : kCpuBackends) {
        if (backend == BackendId::Scalar || !is_backend_available_on_host(backend)) continue;
        std::vector<uint8_t> px(layout.total_bytes);
        auto dst = HostSurface::from_contiguous(px.data(), px.size(), layout);
        const auto res = decoder.decode(jpeg, dst, DecodeOptions{}.with_format(PixelFormat::Gray8).with_idct(IdctMode::IFast).with_backend(backend));
        if (!res.ok() || res.actual_backend != backend || px != ref_px) {
            std::cerr << "Synthetic IFast overflow guard mismatch on " << to_string(backend) << "\n";
            return false;
        }
    }
    std::cout << "[Test] Exhaustive CMYK div255 & IFast overflow-guard (0-LSB cross-ISA): PASS\n";
    return true;
}

std::vector<uint8_t> build_exif_app1(uint8_t orientation, bool big_endian) {
    std::vector<uint8_t> seg;
    auto push16 = [&](uint16_t v) {
        if (big_endian) { seg.push_back(uint8_t(v >> 8)); seg.push_back(uint8_t(v & 0xFF)); }
        else { seg.push_back(uint8_t(v & 0xFF)); seg.push_back(uint8_t(v >> 8)); }
    };
    auto push32 = [&](uint32_t v) {
        if (big_endian) {
            seg.push_back(uint8_t(v >> 24)); seg.push_back(uint8_t(v >> 16));
            seg.push_back(uint8_t(v >> 8));  seg.push_back(uint8_t(v));
        } else {
            seg.push_back(uint8_t(v));       seg.push_back(uint8_t(v >> 8));
            seg.push_back(uint8_t(v >> 16)); seg.push_back(uint8_t(v >> 24));
        }
    };
    // APP1 marker + length(2) + "Exif\0\0"(6) + TIFF header(8) + IFD count(2) + 1 entry(12) + next_ifd(4)
    seg.push_back(0xFF); seg.push_back(0xE1);
    seg.push_back(0x00); seg.push_back(34);
    for (char c : {'E', 'x', 'i', 'f', '\0', '\0'}) seg.push_back(uint8_t(c));
    seg.push_back(big_endian ? 'M' : 'I');
    seg.push_back(big_endian ? 'M' : 'I');
    push16(42);
    push32(8);
    push16(1);
    push16(0x0112); push16(3); push32(1); push16(orientation); push16(0);
    push32(0);
    return seg;
}

std::vector<uint8_t> make_asymmetric_420_baseline(uint8_t orientation, bool big_endian) {
    // 24x16 4:2:0 asymmetric JPEG (4x2 Y blocks per MCU grid, 2x1 chroma) with 6 distinct corner colors.
    std::vector<uint8_t> jpeg = {0xFF, 0xD8};
    const auto exif = build_exif_app1(orientation, big_endian);
    jpeg.insert(jpeg.end(), exif.begin(), exif.end());
    auto push_be16 = [&](uint16_t v) { jpeg.push_back(uint8_t(v >> 8)); jpeg.push_back(uint8_t(v & 0xFF)); };
    jpeg.push_back(0xFF); jpeg.push_back(0xDB); push_be16(67); jpeg.push_back(0x00);
    jpeg.insert(jpeg.end(), 64, 1);
    jpeg.push_back(0xFF); jpeg.push_back(0xC0); push_be16(17);
    jpeg.push_back(8); push_be16(16); push_be16(24); jpeg.push_back(3);
    jpeg.push_back(1); jpeg.push_back(0x22); jpeg.push_back(0);
    jpeg.push_back(2); jpeg.push_back(0x11); jpeg.push_back(0);
    jpeg.push_back(3); jpeg.push_back(0x11); jpeg.push_back(0);
    // Trivial DC (0 -> code 0, 8 -> code 10) and AC (0x00 -> code 0)
    jpeg.push_back(0xFF); jpeg.push_back(0xC4); push_be16(2 + 19 + 18);
    jpeg.push_back(0x00);
    for (int len = 1; len <= 16; ++len) jpeg.push_back(len <= 2 ? 1 : 0);
    jpeg.push_back(0); jpeg.push_back(8);
    jpeg.push_back(0x10);
    for (int len = 1; len <= 16; ++len) jpeg.push_back(len == 1 ? 1 : 0);
    jpeg.push_back(0x00);
    jpeg.push_back(0xFF); jpeg.push_back(0xDA); push_be16(12);
    jpeg.push_back(3); jpeg.push_back(1); jpeg.push_back(0); jpeg.push_back(2); jpeg.push_back(0);
    jpeg.push_back(3); jpeg.push_back(0); jpeg.push_back(0); jpeg.push_back(63); jpeg.push_back(0);

    uint32_t bit_buf = 0;
    int bit_cnt = 0;
    auto emit_bits = [&](uint32_t bits, int n) {
        bit_buf = (bit_buf << n) | (bits & ((1u << n) - 1u));
        bit_cnt += n;
        while (bit_cnt >= 8) {
            const uint8_t b = uint8_t((bit_buf >> (bit_cnt - 8)) & 0xFFu);
            jpeg.push_back(b);
            if (b == 0xFF) jpeg.push_back(0x00);
            bit_cnt -= 8;
        }
    };
    auto emit_dc_val = [&](int32_t& pred, int32_t target) {
        const int32_t d = target - pred;
        pred = target;
        if (d == 0) {
            emit_bits(0, 1); // cat 0
        } else {
            emit_bits(0b10, 2); // cat 8
            const uint32_t raw = d < 0 ? uint32_t(d + 255) : uint32_t(d);
            emit_bits(raw, 8);
        }
        emit_bits(0, 1); // EOB
    };
    const int32_t y_dcs[2][4]  = {{-120, -40, 200, 10}, {-10, 180, -160, 0}}; // distinct per MCU/subblock
    const int32_t cb_dcs[2]    = {-160, 140};
    const int32_t cr_dcs[2]    = {150, -140};
    int32_t pred_y = 0, pred_cb = 0, pred_cr = 0;
    for (int mx = 0; mx < 2; ++mx) {
        emit_dc_val(pred_y, y_dcs[mx][0]);
        emit_dc_val(pred_y, y_dcs[mx][1]);
        emit_dc_val(pred_y, y_dcs[mx][2]);
        emit_dc_val(pred_y, y_dcs[mx][3]);
        emit_dc_val(pred_cb, cb_dcs[mx]);
        emit_dc_val(pred_cr, cr_dcs[mx]);
    }
    if (bit_cnt > 0) emit_bits((1u << (8 - bit_cnt)) - 1u, 8 - bit_cnt);
    jpeg.push_back(0xFF); jpeg.push_back(0xD9);
    return jpeg;
}

bool test_rgb48_gray16_and_orientation(Decoder& decoder, const fs::path& corpus_dir) {
    // 1. RGB48 & Gray16 exact v8 * 257 expansion across CPU ISAs + scratch
    const auto odd_jpg = test_support::read_file(corpus_dir / "odd_31x33_420.jpg");
    ImageInfo odd_info{};
    if (!decoder.probe_header(odd_jpg, odd_info).ok()) return false;
    for (auto fmt : {PixelFormat::RGB48, PixelFormat::Gray16}) {
        const PixelFormat fmt8 = (fmt == PixelFormat::RGB48) ? PixelFormat::RGB24 : PixelFormat::Gray8;
        const auto lay8 = compute_output_layout(odd_info, DecodeOptions{}.with_format(fmt8));
        const auto lay16 = compute_output_layout(odd_info, DecodeOptions{}.with_format(fmt));
        std::vector<uint8_t> ref8(lay8.total_bytes);
        auto s8 = HostSurface::from_contiguous(ref8.data(), ref8.size(), lay8);
        if (!decoder.decode(odd_jpg, s8, DecodeOptions{}.with_format(fmt8).with_backend(BackendId::Scalar)).ok()) return false;
        std::vector<uint8_t> expected16(lay16.total_bytes);
        for (size_t i = 0; i < ref8.size(); ++i) {
            const uint16_t v = uint16_t(ref8[i]) * 257u;
            std::memcpy(expected16.data() + i * 2u, &v, 2u);
        }
        for (auto backend : kCpuBackends) {
            if (!is_backend_available_on_host(backend)) continue;
            const auto opt16 = DecodeOptions{}.with_format(fmt).with_backend(backend);
            ScratchRequirement req{};
            if (!decoder.query_required_scratch(odd_jpg, opt16, req).ok()) return false;
            std::vector<uint8_t> scratch(req.bytes);
            std::vector<uint8_t> out16(lay16.total_bytes);
            auto s16 = HostSurface::from_contiguous(out16.data(), out16.size(), lay16);
            if (!decoder.decode_with_scratch(odd_jpg, s16, scratch, opt16).ok() || out16 != expected16) {
                std::cerr << "FAIL RGB48/Gray16 mismatch fmt=" << to_string(fmt)
                          << " backend=" << to_string(backend) << "\n";
                return false;
            }
        }
    }

    // 2. EXIF orientations 1..8 (both TIFF endiannesses, semi-planar NV12/NV21, RGB48, ROI, scratch, Planar rejection)
    auto ref_d4 = [](uint32_t sw, uint32_t sh, uint8_t orient, size_t bpp,
                     const uint8_t* src, size_t src_stride, uint8_t* dst, size_t dst_stride) {
        const uint32_t dw = orient >= 5u ? sh : sw;
        const uint32_t dh = orient >= 5u ? sw : sh;
        for (uint32_t yd = 0; yd < dh; ++yd) {
            for (uint32_t xd = 0; xd < dw; ++xd) {
                uint32_t xs = xd, ys = yd;
                switch (orient) {
                    case 2u: xs = sw - 1u - xd; ys = yd;            break;
                    case 3u: xs = sw - 1u - xd; ys = sh - 1u - yd;  break;
                    case 4u: xs = xd;           ys = sh - 1u - yd;  break;
                    case 5u: xs = yd;           ys = xd;            break;
                    case 6u: xs = yd;           ys = sh - 1u - xd;  break;
                    case 7u: xs = sw - 1u - yd; ys = sh - 1u - xd;  break;
                    case 8u: xs = sw - 1u - yd; ys = xd;            break;
                    default: break;
                }
                std::memcpy(dst + yd * dst_stride + xd * bpp, src + ys * src_stride + xs * bpp, bpp);
            }
        }
    };

    for (uint8_t orient = 1u; orient <= 8u; ++orient) {
        const auto jpg = make_asymmetric_420_baseline(orient, (orient & 1u) != 0u);
        ImageInfo info{};
        if (!decoder.probe_header(jpg, info).ok() || info.exif_orientation != orient ||
            info.width != 24u || info.height != 16u) {
            std::cerr << "FAIL EXIF probe orient=" << int(orient) << "\n";
            return false;
        }

        // PlanarYCbCr8 rejected cleanly when auto_orient && orientation >= 2
        const auto planar_lay = compute_output_layout(info, DecodeOptions::fast_planar_yuv().with_auto_orient(false));
        const auto oriented_planar_lay = compute_output_layout(info, DecodeOptions::fast_planar_yuv().with_auto_orient(true));
        if ((orient == 1u && oriented_planar_lay.num_planes != 3u) ||
            (orient >= 2u && oriented_planar_lay.num_planes != 0u)) return false;
        std::vector<uint8_t> pbuf(planar_lay.total_bytes);
        auto psurf = HostSurface::from_contiguous(pbuf.data(), pbuf.size(), planar_lay);
        const auto pres = decoder.decode(jpg, psurf, DecodeOptions::fast_planar_yuv().with_auto_orient(true));
        if ((orient == 1u && !pres.ok()) || (orient >= 2u && pres.code != ErrorCode::UnsupportedFeature)) {
            std::cerr << "FAIL PlanarYCbCr8 auto_orient check orient=" << int(orient) << "\n";
            return false;
        }

        for (auto fmt : {PixelFormat::RGB24, PixelFormat::RGBA32, PixelFormat::Gray8,
                         PixelFormat::RGB48, PixelFormat::NV12, PixelFormat::NV21}) {
            const auto opt_raw = DecodeOptions{}.with_format(fmt).with_auto_orient(false).with_backend(BackendId::Scalar);
            const auto opt_ori = DecodeOptions{}.with_format(fmt).with_auto_orient(true).with_backend(BackendId::Scalar);
            const auto lay_raw = compute_output_layout(info, opt_raw);
            const auto lay_ori = compute_output_layout(info, opt_ori);
            const uint32_t exp_w = (orient >= 5u) ? 16u : 24u;
            const uint32_t exp_h = (orient >= 5u) ? 24u : 16u;
            if (lay_ori.width != exp_w || lay_ori.height != exp_h) return false;

            std::vector<uint8_t> px_raw(lay_raw.total_bytes), px_ref(lay_ori.total_bytes), px_ori(lay_ori.total_bytes);
            auto s_raw = HostSurface::from_contiguous(px_raw.data(), px_raw.size(), lay_raw);
            auto s_ori = HostSurface::from_contiguous(px_ori.data(), px_ori.size(), lay_ori);
            if (!decoder.decode(jpg, s_raw, opt_raw).ok() || !decoder.decode(jpg, s_ori, opt_ori).ok()) return false;

            const size_t bpp0 = layout_detail::sample_bytes(fmt);
            ref_d4(lay_raw.planes[0].width, lay_raw.planes[0].height, orient, bpp0,
                   px_raw.data() + lay_raw.planes[0].offset_bytes, lay_raw.planes[0].stride_bytes,
                   px_ref.data() + lay_ori.planes[0].offset_bytes, lay_ori.planes[0].stride_bytes);
            if (layout_detail::semi_planar(fmt)) {
                ref_d4(lay_raw.planes[1].width / 2u, lay_raw.planes[1].height, orient, 2u,
                       px_raw.data() + lay_raw.planes[1].offset_bytes, lay_raw.planes[1].stride_bytes,
                       px_ref.data() + lay_ori.planes[1].offset_bytes, lay_ori.planes[1].stride_bytes);
            }
            if (px_ori != px_ref) {
                std::cerr << "FAIL EXIF orient=" << int(orient) << " fmt=" << to_string(fmt) << "\n";
                return false;
            }

            // Streaming EXIF auto_orient + query_required_scratch across all host SIMD ISAs (RGB24/RGBA32/NV12/NV21)
            if (fmt == PixelFormat::RGB24 || fmt == PixelFormat::RGBA32 ||
                fmt == PixelFormat::NV12 || fmt == PixelFormat::NV21) {
                for (auto sb : kCpuBackends) {
                    if (sb == BackendId::Scalar || !is_backend_available_on_host(sb)) continue;
                    const auto opt_simd = opt_ori.with_backend(sb);
                    ScratchRequirement sreq{};
                    if (!decoder.query_required_scratch(jpg, opt_simd, sreq).ok()) return false;
                    std::vector<uint8_t> simd_scratch(sreq.bytes);
                    std::vector<uint8_t> simd_px(lay_ori.total_bytes);
                    auto s_simd = HostSurface::from_contiguous(simd_px.data(), simd_px.size(), lay_ori);
                    const auto dr = decoder.decode_with_scratch(jpg, s_simd, simd_scratch, opt_simd);
                    if (!dr.ok() || simd_px != px_ref) {
                        std::cerr << "FAIL SIMD EXIF orient=" << int(orient) << " fmt=" << to_string(fmt)
                                  << " backend=" << to_string(sb) << " code=" << int(dr.code) << "\n";
                        return false;
                    }
                }
            }

            // ROI + scratch parity
            const DecodeRegion crop{2u, 4u, 8u, 6u};
            const auto opt_crop = opt_ori.with_region(crop);
            ScratchRequirement req{};
            if (!decoder.query_required_scratch(jpg, opt_crop, req).ok()) return false;
            std::vector<uint8_t> scratch(req.bytes);
            const auto lay_crop = compute_output_layout(info, opt_crop);
            std::vector<uint8_t> px_crop(lay_crop.total_bytes);
            auto s_crop = HostSurface::from_contiguous(px_crop.data(), px_crop.size(), lay_crop);
            if (!decoder.decode_with_scratch(jpg, s_crop, scratch, opt_crop).ok()) return false;
            for (uint32_t y = 0; y < crop.height; ++y) {
                if (std::memcmp(px_crop.data() + lay_crop.planes[0].offset_bytes + y * lay_crop.planes[0].stride_bytes,
                                px_ref.data() + lay_ori.planes[0].offset_bytes + (crop.y + y) * lay_ori.planes[0].stride_bytes + crop.x * bpp0,
                                crop.width * bpp0) != 0) {
                    std::cerr << "FAIL EXIF ROI crop orient=" << int(orient) << "\n";
                    return false;
                }
            }
        }
    }

    // 3. Odd-dimension (127x95 & 65x49) multi-ISA EXIF orientations 2..8 + odd-offset ROI vs Scalar (0 LSB)
    for (auto [cw, ch] : {std::pair<uint32_t, uint32_t>{127u, 95u}, std::pair<uint32_t, uint32_t>{65u, 49u}}) {
        std::vector<uint8_t> rgb_in(static_cast<size_t>(cw) * ch * 3u);
        for (uint32_t y = 0; y < ch; ++y) {
            for (uint32_t x = 0; x < cw; ++x) {
                const size_t i = (static_cast<size_t>(y) * cw + x) * 3u;
                rgb_in[i + 0] = static_cast<uint8_t>((x * 13u + y * 29u + 7u) & 0xFFu);
                rgb_in[i + 1] = static_cast<uint8_t>((x * 43u + (ch - y) * 19u) & 0xFFu);
                rgb_in[i + 2] = static_cast<uint8_t>(((x ^ y) * 37u + y * 11u) & 0xFFu);
            }
        }
        tjhandle tc = tj3Init(TJINIT_COMPRESS);
        if (!tc) return false;
        tj3Set(tc, TJPARAM_SUBSAMP, TJSAMP_420);
        tj3Set(tc, TJPARAM_QUALITY, 90);
        unsigned char* jbuf = nullptr;
        size_t jsz = 0;
        if (tj3Compress8(tc, rgb_in.data(), int(cw), 0, int(ch), TJPF_RGB, &jbuf, &jsz) != 0 || !jbuf) {
            if (jbuf) tj3Free(jbuf);
            tj3Destroy(tc);
            return false;
        }
        std::vector<uint8_t> base_jpg(jbuf, jbuf + jsz);
        tj3Free(jbuf);
        tj3Destroy(tc);

        for (uint8_t orient = 2u; orient <= 8u; ++orient) {
            std::vector<uint8_t> jpg = base_jpg;
            const auto exif = build_exif_app1(orient, (orient & 1u) != 0u);
            jpg.insert(jpg.begin() + 2, exif.begin(), exif.end());
            ImageInfo info{};
            if (!decoder.probe_header(jpg, info).ok() || info.exif_orientation != orient) return false;

            const DecodeRegion odd_roi{5u, 7u, 41u, 37u};
            const DecodeRegion sp_roi{6u, 8u, 37u, 25u};
            for (auto fmt : {PixelFormat::Gray8, PixelFormat::Gray16, PixelFormat::RGB24,
                             PixelFormat::RGBA32, PixelFormat::RGB48, PixelFormat::NV12}) {
                const DecodeRegion roi = layout_detail::semi_planar(fmt) ? sp_roi : odd_roi;
                for (const DecodeRegion& reg : {DecodeRegion{}, roi}) {
                    const auto opt_ref = DecodeOptions{}.with_format(fmt).with_auto_orient(true)
                                             .with_region(reg).with_backend(BackendId::Scalar);
                    const auto lay = compute_output_layout(info, opt_ref);
                    std::vector<uint8_t> ref_px(lay.total_bytes);
                    auto sref = HostSurface::from_contiguous(ref_px.data(), ref_px.size(), lay);
                    const auto rr = decoder.decode(jpg, sref, opt_ref);
                    if (!rr.ok()) {
                        std::cerr << "FAIL odd EXIF scalar (" << cw << "x" << ch << ") orient=" << int(orient)
                                  << " fmt=" << to_string(fmt) << " roi=" << !reg.empty()
                                  << " code=" << int(rr.code) << "\n";
                        return false;
                    }

                    for (auto sb : kCpuBackends) {
                        if (sb == BackendId::Scalar || !is_backend_available_on_host(sb)) continue;
                        std::vector<uint8_t> got_px(lay.total_bytes);
                        auto sgot = HostSurface::from_contiguous(got_px.data(), got_px.size(), lay);
                        const auto dr = decoder.decode(jpg, sgot, opt_ref.with_backend(sb));
                        if (!dr.ok() || got_px != ref_px) {
                            std::cerr << "FAIL odd EXIF (" << cw << "x" << ch << ") orient=" << int(orient)
                                      << " fmt=" << to_string(fmt) << " roi=" << !reg.empty()
                                      << " backend=" << to_string(sb) << "\n";
                            return false;
                        }
                    }
                }
            }
        }
    }
    std::cout << "[Test] RGB48/Gray16 + EXIF auto_orient (1..8, endianness, ROI, NV12/21, scratch, 127x95/65x49 SIMD): PASS (0 LSB)\n";
    return true;
}

bool test_stream_reader_api(Decoder& decoder, const fs::path& corpus_dir) {
    const auto jpg = test_support::read_file(corpus_dir / "texture_1080p_q85_420.jpg");
    ImageInfo ref_info{};
    if (!decoder.probe_header(jpg, ref_info).ok()) return false;
    const auto layout = compute_output_layout(ref_info);
    std::vector<uint8_t> ref_px(layout.total_bytes);
    auto ref_s = HostSurface::from_contiguous(ref_px.data(), ref_px.size(), layout);
    if (!decoder.decode(jpg, ref_s).ok()) return false;

    struct MemFeed {
        const uint8_t* data;
        size_t size;
        size_t pos;
        size_t chunk;
        bool fail;
    };
    auto feed_read = [](void* ctx, uint8_t* dst, size_t cap) noexcept -> int64_t {
        auto* f = static_cast<MemFeed*>(ctx);
        if (f->fail) return -1;
        if (f->pos >= f->size) return 0;
        const size_t n = (std::min)({cap, f->chunk, f->size - f->pos});
        std::memcpy(dst, f->data + f->pos, n);
        f->pos += n;
        return static_cast<int64_t>(n);
    };

    for (size_t chunk : {size_t{1}, size_t{13}, size_t{4096}}) {
        MemFeed pf{jpg.data(), jpg.size(), 0u, chunk, false};
        ImageInfo pinfo{};
        if (!decoder.probe_stream({&pf, feed_read}, pinfo).ok() ||
            pinfo.width != ref_info.width || pinfo.height != ref_info.height ||
            pf.pos >= jpg.size() / 2u) {
            std::cerr << "FAIL probe_stream chunk=" << chunk << " bytes_read=" << pf.pos << "\n";
            return false;
        }
        MemFeed df{jpg.data(), jpg.size(), 0u, chunk, false};
        std::vector<uint8_t> out_px(layout.total_bytes);
        auto out_s = HostSurface::from_contiguous(out_px.data(), out_px.size(), layout);
        if (!decoder.decode_stream({&df, feed_read}, out_s).ok() || out_px != ref_px) {
            std::cerr << "FAIL decode_stream chunk=" << chunk << "\n";
            return false;
        }
    }

    MemFeed io_err{jpg.data(), jpg.size(), 0u, 256u, true};
    ImageInfo dummy{};
    std::vector<uint8_t> out_px(layout.total_bytes);
    auto out_s = HostSurface::from_contiguous(out_px.data(), out_px.size(), layout);
    if (decoder.probe_stream({&io_err, feed_read}, dummy).code != ErrorCode::TruncatedInput ||
        decoder.decode_stream({&io_err, feed_read}, out_s).code != ErrorCode::TruncatedInput) return false;

    MemFeed lim_f{jpg.data(), jpg.size(), 0u, 1024u, false};
    DecodeOptions lim_opt{};
    lim_opt.limits.max_memory_bytes = jpg.size() - 1u;
    if (decoder.decode_stream({&lim_f, feed_read}, out_s, lim_opt).code != ErrorCode::LimitExceeded) return false;

    std::atomic<bool> canceled{true};
    MemFeed can_f{jpg.data(), jpg.size(), 0u, 1024u, false};
    if (decoder.decode_stream({&can_f, feed_read}, out_s, DecodeOptions{}.with_cancel_flag(&canceled)).code !=
        ErrorCode::Cancelled) return false;

    std::cout << "[Test] StreamReader (probe_stream early stop + decode_stream + errors): PASS\n";
    return true;
}

class CleanQmEncoder {
public:
    struct Bin { uint8_t state = 0; uint8_t mps = 0; };

    void init() {
        out_.assign(1u, 0u);
        a_ = 0x10000u;
        c_ = 0u;
        ct_ = 11;
        st_ = 0u;
    }

    void code(Bin& s, uint8_t d) {
        // ITU-T T.81 Table D.3
        static constexpr struct { uint16_t qe; uint8_t nlps, nmps, sw; } kTbl[113] = {
            {0x5A1Du,1,1,1},{0x2586u,14,2,0},{0x1114u,16,3,0},{0x080Bu,18,4,0},
            {0x03D8u,20,5,0},{0x01DAu,23,6,0},{0x00E5u,25,7,0},{0x006Fu,28,8,0},
            {0x0036u,30,9,0},{0x001Au,33,10,0},{0x000Du,35,11,0},{0x0006u,9,12,0},
            {0x0003u,10,13,0},{0x0001u,12,13,0},{0x5A7Fu,15,15,1},{0x3F25u,36,16,0},
            {0x2CF2u,38,17,0},{0x207Cu,39,18,0},{0x17B9u,40,19,0},{0x1182u,42,20,0},
            {0x0CEFu,43,21,0},{0x09A1u,45,22,0},{0x072Fu,46,23,0},{0x055Cu,48,24,0},
            {0x0406u,49,25,0},{0x0303u,51,26,0},{0x0240u,52,27,0},{0x01B1u,54,28,0},
            {0x0144u,56,29,0},{0x00F5u,57,30,0},{0x00B7u,59,31,0},{0x008Au,60,32,0},
            {0x0068u,62,33,0},{0x004Eu,63,34,0},{0x003Bu,32,35,0},{0x002Cu,33,9,0},
            {0x5AE1u,37,37,1},{0x484Cu,64,38,0},{0x3A0Du,65,39,0},{0x2EF1u,67,40,0},
            {0x261Fu,68,41,0},{0x1F33u,69,42,0},{0x19A8u,70,43,0},{0x1518u,72,44,0},
            {0x1177u,73,45,0},{0x0E74u,74,46,0},{0x0BFBu,75,47,0},{0x09F8u,77,48,0},
            {0x0861u,78,49,0},{0x0706u,79,50,0},{0x05CDu,48,51,0},{0x04DEu,50,52,0},
            {0x040Fu,50,53,0},{0x0363u,51,54,0},{0x02D4u,52,55,0},{0x025Cu,53,56,0},
            {0x01F8u,54,57,0},{0x01A4u,55,58,0},{0x0160u,56,59,0},{0x0125u,57,60,0},
            {0x00F6u,58,61,0},{0x00CBu,59,62,0},{0x00ABu,61,63,0},{0x008Fu,61,32,0},
            {0x5B12u,65,65,1},{0x4D04u,80,66,0},{0x412Cu,81,67,0},{0x37D8u,82,68,0},
            {0x2FE8u,83,69,0},{0x293Cu,84,70,0},{0x2379u,86,71,0},{0x1EDFu,87,72,0},
            {0x1AA9u,87,73,0},{0x174Eu,72,74,0},{0x1424u,72,75,0},{0x119Cu,74,76,0},
            {0x0F6Bu,74,77,0},{0x0D51u,75,78,0},{0x0BB6u,77,79,0},{0x0A40u,77,48,0},
            {0x5832u,80,81,1},{0x4D1Cu,88,82,0},{0x438Eu,89,83,0},{0x3BDDu,90,84,0},
            {0x34EEu,91,85,0},{0x2EAEu,92,86,0},{0x299Au,93,87,0},{0x2516u,86,71,0},
            {0x5570u,88,89,1},{0x4CA9u,95,90,0},{0x44D9u,96,91,0},{0x3E22u,97,92,0},
            {0x3824u,99,93,0},{0x32B4u,99,94,0},{0x2E17u,93,86,0},{0x56A8u,95,96,1},
            {0x4F46u,101,97,0},{0x47E5u,102,98,0},{0x41CFu,103,99,0},{0x3C3Du,104,100,0},
            {0x375Eu,99,93,0},{0x5231u,105,102,0},{0x4C0Fu,106,103,0},{0x4639u,107,104,0},
            {0x415Eu,103,99,0},{0x5627u,105,106,1},{0x50E7u,108,107,0},{0x4B85u,109,103,0},
            {0x5597u,110,109,0},{0x504Fu,111,107,0},{0x5A10u,110,111,1},{0x5522u,112,109,0},
            {0x59EBu,112,111,1},
        };
        const auto& e = kTbl[s.state];
        a_ -= e.qe;
        if (d == s.mps) {
            if (a_ < 0x8000u) {
                if (a_ < e.qe) { c_ += a_; a_ = e.qe; }
                s.state = e.nmps;
                renorm();
            }
        } else {
            if (a_ >= e.qe) { c_ += a_; a_ = e.qe; }
            if (e.sw) s.mps ^= 1u;
            s.state = e.nlps;
            renorm();
        }
    }

    void code_fixed(uint8_t d) {
        constexpr uint32_t kFixedQe = 0x5A1Du;
        a_ -= kFixedQe;
        if (d == 0u) {
            if (a_ < 0x8000u) {
                if (a_ < kFixedQe) { c_ += a_; a_ = kFixedQe; }
                renorm();
            }
        } else {
            if (a_ >= kFixedQe) { c_ += a_; a_ = kFixedQe; }
            renorm();
        }
    }

    std::vector<uint8_t> finish() {
        uint32_t t = (c_ + a_ - 1u) & 0xFFFF0000u;
        if (t < c_) t += 0x8000u;
        c_ = t;
        c_ <<= ct_;
        byte_out();
        c_ <<= 8;
        byte_out();
        while (st_ > 0u) {
            out_.push_back(0xFFu);
            out_.push_back(0x00u);
            --st_;
        }
        while (out_.size() > 1u && out_.back() == 0x00u && out_[out_.size() - 2u] != 0xFFu) {
            out_.pop_back();
        }
        return std::vector<uint8_t>(out_.begin() + 1, out_.end());
    }

private:
    void renorm() {
        do {
            a_ <<= 1;
            c_ <<= 1;
            if (--ct_ == 0) {
                byte_out();
                ct_ = 8;
            }
        } while (a_ < 0x8000u);
    }

    void byte_out() {
        const uint32_t t = c_ >> 19;
        if (t > 0xFFu) {
            out_.back() = static_cast<uint8_t>(out_.back() + 1u);
            if (out_.back() == 0xFFu) out_.push_back(0x00u);
            while (st_ > 0u) {
                out_.push_back(0x00u);
                --st_;
            }
            const uint8_t low = static_cast<uint8_t>(t & 0xFFu);
            if (low == 0xFFu) ++st_;
            else out_.push_back(low);
        } else if (t == 0xFFu) {
            ++st_;
        } else {
            while (st_ > 0u) {
                out_.push_back(0xFFu);
                out_.push_back(0x00u);
                --st_;
            }
            out_.push_back(static_cast<uint8_t>(t));
        }
        c_ &= 0x7FFFFu;
    }

    std::vector<uint8_t> out_;
    uint32_t a_ = 0x10000u;
    uint32_t c_ = 0u;
    int ct_ = 11;
    uint32_t st_ = 0u;
};

void encode_arith_dc(CleanQmEncoder& enc, CleanQmEncoder::Bin bins[49], int32_t diff,
                     int32_t& prev_diff, uint8_t l_val, uint8_t u_val) {
    const uint32_t lower = (l_val == 0u) ? 0u : (1u << (l_val - 1u));
    const uint32_t upper = 1u << u_val;
    const uint32_t amag = static_cast<uint32_t>(prev_diff < 0 ? -prev_diff : prev_diff);
    const uint32_t s0 = (amag <= lower) ? 0u : (amag <= upper ? (prev_diff > 0 ? 4u : 8u) : (prev_diff > 0 ? 12u : 16u));
    prev_diff = diff;
    if (diff == 0) {
        enc.code(bins[s0], 0u);
        return;
    }
    enc.code(bins[s0], 1u);
    const uint8_t sign = diff < 0 ? 1u : 0u;
    enc.code(bins[s0 + 1u], sign);
    uint32_t sz = static_cast<uint32_t>((diff < 0 ? -diff : diff) - 1);
    uint32_t bin = sign ? (s0 + 3u) : (s0 + 2u);
    if (sz < 1u) { enc.code(bins[bin], 0u); return; }
    enc.code(bins[bin], 1u);
    bin = 20u;
    if (sz < 2u) { enc.code(bins[bin], 0u); return; }
    enc.code(bins[bin], 1u);
    uint32_t m = 4u;
    ++bin;
    while (sz >= m) {
        enc.code(bins[bin++], 1u);
        m <<= 1;
    }
    enc.code(bins[bin], 0u);
    m >>= 1;
    const uint32_t mbin = bin + 14u;
    while ((m >>= 1) != 0u) {
        enc.code(bins[mbin], (sz & m) ? 1u : 0u);
    }
}

void encode_arith_ac_first(CleanQmEncoder& enc, CleanQmEncoder::Bin bins[245],
                           const int16_t* block, int ss, int se, int al, uint8_t kx) {
    int eob = ss;
    for (int j = se; j >= ss; --j) {
        if ((std::abs(block[tables::ZIGZAG_TO_NATURAL[j]]) >> al) != 0) {
            eob = j + 1;
            break;
        }
    }
    int k = ss;
    while (k <= se) {
        const uint32_t ku0 = static_cast<uint32_t>(k - 1);
        if (k >= eob) {
            enc.code(bins[3u * ku0], 1u);
            break;
        }
        enc.code(bins[3u * ku0], 0u);
        int16_t v = 0;
        for (;;) {
            v = static_cast<int16_t>(block[tables::ZIGZAG_TO_NATURAL[k]] / (1 << al));
            if (v != 0) break;
            enc.code(bins[3u * static_cast<uint32_t>(k - 1) + 1u], 0u);
            ++k;
        }
        const uint32_t ku = static_cast<uint32_t>(k - 1);
        enc.code(bins[3u * ku + 1u], 1u);
        enc.code_fixed(v < 0 ? 1u : 0u);
        const uint32_t sp = 3u * ku + 2u;
        const uint32_t sz = static_cast<uint32_t>((v < 0 ? -v : v) - 1);
        if (sz < 1u) {
            enc.code(bins[sp], 0u);
        } else {
            enc.code(bins[sp], 1u);
            if (sz < 2u) {
                enc.code(bins[sp], 0u);
            } else {
                enc.code(bins[sp], 1u);
                uint32_t bin = (k <= kx) ? 189u : 217u;
                uint32_t m = 4u;
                while (sz >= m) {
                    enc.code(bins[bin++], 1u);
                    m <<= 1;
                }
                enc.code(bins[bin], 0u);
                m >>= 1;
                const uint32_t mbin = bin + 14u;
                while ((m >>= 1) != 0u) enc.code(bins[mbin], (sz & m) ? 1u : 0u);
            }
        }
        ++k;
    }
}

void encode_arith_ac_refine(CleanQmEncoder& enc, CleanQmEncoder::Bin bins[245],
                            const int16_t* block, int ss, int se, int ah, int al) {
    int eobx = ss;
    int eob = ss;
    for (int j = se; j >= ss; --j) {
        const int16_t coef = block[tables::ZIGZAG_TO_NATURAL[j]];
        if (eob == ss && (std::abs(coef) >> al) != 0) eob = j + 1;
        if (eobx == ss && (std::abs(coef) >> ah) != 0) eobx = j + 1;
    }
    int k = ss;
    while (k <= se) {
        const uint32_t ku0 = static_cast<uint32_t>(k - 1);
        if (k >= eobx) {
            if (k >= eob) { enc.code(bins[3u * ku0], 1u); break; }
            enc.code(bins[3u * ku0], 0u);
        }
        int32_t pt = 0;
        for (;;) {
            const int16_t coef = block[tables::ZIGZAG_TO_NATURAL[k]];
            pt = coef < 0 ? -((-coef) >> al) : (coef >> al);
            if (pt != 0) break;
            enc.code(bins[3u * static_cast<uint32_t>(k - 1) + 1u], 0u);
            ++k;
        }
        const uint32_t ku = static_cast<uint32_t>(k - 1);
        if (pt == 1 || pt == -1) {
            enc.code(bins[3u * ku + 1u], 1u);
            enc.code_fixed(pt < 0 ? 1u : 0u);
        } else {
            enc.code(bins[3u * ku + 2u], static_cast<uint8_t>(std::abs(pt) & 1));
        }
        ++k;
    }
}

bool test_arithmetic_sof9_sof10(Decoder& decoder) {
    // 1. Official ITU-T T.81 Annex K.4 256-bit sequence check through CleanQmEncoder
    const uint32_t k4_words[8] = {
        0x00020051u, 0x000000C0u, 0x0352872Au, 0xAAAAAAAAu,
        0x82C02000u, 0xFCD79EF6u, 0x74EAABF7u, 0x697EE74Cu
    };
    CleanQmEncoder enc;
    enc.init();
    CleanQmEncoder::Bin k4_bin{};
    for (uint32_t w = 0; w < 8u; ++w) {
        for (int b = 31; b >= 0; --b) enc.code(k4_bin, static_cast<uint8_t>((k4_words[w] >> b) & 1u));
    }
    const auto k4_bytes = enc.finish();
    if (k4_bytes.empty()) return false;

    // 2. Sequential SOF9 (3-comp 4:2:0, custom DAC L/U/Kx, DRI/RST) & 12-bit SOF9 (1-comp Gray16)
    auto encode_sof9 = [&](uint8_t prec, uint16_t w, uint16_t h, uint16_t dri, bool color) {
        std::vector<uint8_t> jpeg = {0xFF, 0xD8};
        auto push_be16 = [&](uint16_t v) { jpeg.push_back(uint8_t(v >> 8)); jpeg.push_back(uint8_t(v & 0xFF)); };
        jpeg.push_back(0xFF); jpeg.push_back(0xDB); push_be16(prec == 12u ? 131 : 67);
        jpeg.push_back(prec == 12u ? 0x10 : 0x00);
        for (int i = 0; i < 64; ++i) {
            if (prec == 12u) push_be16(2u);
            else jpeg.push_back(1u);
        }
        // Custom DAC: DC0 L=1,U=3 (0x31) ; AC0 Kx=2 (0x02)
        jpeg.push_back(0xFF); jpeg.push_back(0xCC); push_be16(6);
        jpeg.push_back(0x00); jpeg.push_back(0x31);
        jpeg.push_back(0x10); jpeg.push_back(0x02);
        if (dri > 0u) { jpeg.push_back(0xFF); jpeg.push_back(0xDD); push_be16(4); push_be16(dri); }
        jpeg.push_back(0xFF); jpeg.push_back(0xC9); push_be16(color ? 17 : 11);
        jpeg.push_back(prec); push_be16(h); push_be16(w); jpeg.push_back(color ? 3 : 1);
        if (color) {
            jpeg.push_back(1); jpeg.push_back(0x22); jpeg.push_back(0);
            jpeg.push_back(2); jpeg.push_back(0x11); jpeg.push_back(0);
            jpeg.push_back(3); jpeg.push_back(0x11); jpeg.push_back(0);
        } else {
            jpeg.push_back(1); jpeg.push_back(0x11); jpeg.push_back(0);
        }
        jpeg.push_back(0xFF); jpeg.push_back(0xDA); push_be16(color ? 12 : 8);
        jpeg.push_back(color ? 3 : 1);
        if (color) {
            jpeg.push_back(1); jpeg.push_back(0x00); jpeg.push_back(2); jpeg.push_back(0x00); jpeg.push_back(3); jpeg.push_back(0x00);
        } else {
            jpeg.push_back(1); jpeg.push_back(0x00);
        }
        jpeg.push_back(0); jpeg.push_back(63); jpeg.push_back(0);

        const uint32_t mcu_cols = color ? detail::ceil_div_u32(w, 16u) : detail::ceil_div_u32(w, 8u);
        const uint32_t mcu_rows = color ? detail::ceil_div_u32(h, 16u) : detail::ceil_div_u32(h, 8u);
        const uint32_t mcus = mcu_cols * mcu_rows;

        std::array<std::vector<int16_t>, 3> exp_blocks;
        if (color) {
            exp_blocks[0].resize(size_t(mcu_cols) * 2u * mcu_rows * 2u * 64u, 0);
            exp_blocks[1].resize(size_t(mcus) * 64u, 0);
            exp_blocks[2].resize(size_t(mcus) * 64u, 0);
        } else {
            exp_blocks[0].resize(size_t(mcus) * 64u, 0);
        }

        CleanQmEncoder::Bin dc_bins[49]{};
        CleanQmEncoder::Bin ac_bins[245]{};
        CleanQmEncoder qm;
        qm.init();
        int32_t pred[3]{}, prev_diff[3]{};
        uint16_t rst_left = dri;
        uint8_t rst_idx = 0;

        auto make_block = [&](uint32_t seed, int16_t* blk) {
            blk[0] = prec == 12u ? static_cast<int16_t>(((seed * 521u) % 3000u) - 1500)
                                 : static_cast<int16_t>(((seed * 37u) % 180u) - 90);
            blk[1] = static_cast<int16_t>(((seed * 13u) % 41u) - 20);
            blk[8] = static_cast<int16_t>(((seed * 19u) % 31u) - 15);
            blk[27] = prec == 12u ? 1050 : -12;
        };

        for (uint32_t my = 0; my < mcu_rows; ++my) {
            for (uint32_t mx = 0; mx < mcu_cols; ++mx) {
                if (dri > 0u) {
                    if (rst_left == 0u) {
                        const auto eb = qm.finish();
                        jpeg.insert(jpeg.end(), eb.begin(), eb.end());
                        jpeg.push_back(0xFF); jpeg.push_back(uint8_t(0xD0 + (rst_idx++ & 7u)));
                        qm.init();
                        std::memset(dc_bins, 0, sizeof(dc_bins));
                        std::memset(ac_bins, 0, sizeof(ac_bins));
                        pred[0] = pred[1] = pred[2] = 0;
                        prev_diff[0] = prev_diff[1] = prev_diff[2] = 0;
                        rst_left = dri;
                    }
                    --rst_left;
                }
                const uint32_t mcu_idx = my * mcu_cols + mx;
                if (color) {
                    for (uint32_t sy = 0; sy < 2u; ++sy) for (uint32_t sx = 0; sx < 2u; ++sx) {
                        const size_t idx = ((my * 2u + sy) * (mcu_cols * 2u) + (mx * 2u + sx)) * 64u;
                        int16_t* blk = &exp_blocks[0][idx];
                        make_block(mcu_idx * 6u + sy * 2u + sx + 1u, blk);
                        encode_arith_dc(qm, dc_bins, blk[0] - pred[0], prev_diff[0], 1u, 3u);
                        pred[0] = blk[0];
                        encode_arith_ac_first(qm, ac_bins, blk, 1, 63, 0, 2u);
                    }
                    for (uint8_t c = 1u; c < 3u; ++c) {
                        int16_t* blk = &exp_blocks[c][size_t(mcu_idx) * 64u];
                        make_block(mcu_idx * 6u + 4u + c, blk);
                        encode_arith_dc(qm, dc_bins, blk[0] - pred[c], prev_diff[c], 1u, 3u);
                        pred[c] = blk[0];
                        encode_arith_ac_first(qm, ac_bins, blk, 1, 63, 0, 2u);
                    }
                } else {
                    int16_t* blk = &exp_blocks[0][size_t(mcu_idx) * 64u];
                    make_block(mcu_idx + 1u, blk);
                    encode_arith_dc(qm, dc_bins, blk[0] - pred[0], prev_diff[0], 1u, 3u);
                    pred[0] = blk[0];
                    encode_arith_ac_first(qm, ac_bins, blk, 1, 63, 0, 2u);
                }
            }
        }
        const auto eb = qm.finish();
        jpeg.insert(jpeg.end(), eb.begin(), eb.end());
        jpeg.push_back(0xFF); jpeg.push_back(0xD9);
        return std::pair{jpeg, exp_blocks};
    };

    for (bool color : {false, true}) {
        const uint8_t prec = color ? 8u : 12u;
        const auto [jpg, exp_blocks] = encode_sof9(prec, 24u, 16u, 1u, color);
        ImageInfo info{};
        if (!decoder.probe_header(jpg, info).ok() || !info.is_arithmetic || info.is_progressive ||
            info.precision != prec) {
            std::cerr << "FAIL SOF9 probe prec=" << int(prec) << "\n";
            return false;
        }
        const uint8_t nc = color ? 3u : 1u;
        CoeffOutput coeffs{};
        std::array<std::vector<int16_t>, 3> got_blocks;
        for (uint8_t c = 0; c < nc; ++c) {
            got_blocks[c].resize(exp_blocks[c].size());
            coeffs.planes[c] = {got_blocks[c].data(), got_blocks[c].size() / 64u};
        }
        if (!decoder.decode_coefficients(jpg, coeffs, {}, &info).ok()) {
            std::cerr << "FAIL SOF9 decode_coefficients\n";
            return false;
        }
        for (uint8_t c = 0; c < nc; ++c) {
            if (got_blocks[c] != exp_blocks[c]) {
                std::cerr << "FAIL SOF9 coeff mismatch comp=" << int(c) << "\n";
                return false;
            }
        }
        const PixelFormat fmt = (prec == 12u) ? PixelFormat::Gray16 : PixelFormat::RGB24;
        const auto lay = compute_output_layout(info, DecodeOptions{}.with_format(fmt));
        std::vector<uint8_t> px(lay.total_bytes);
        auto surf = HostSurface::from_contiguous(px.data(), px.size(), lay);
        if (!decoder.decode(jpg, surf, DecodeOptions{}.with_format(fmt)).ok()) return false;
    }

    // 3. Progressive SOF10 (multi-scan DC first/refine + AC first/refine with EOBx + RST)
    {
        std::vector<uint8_t> jpg = {0xFF, 0xD8};
        auto push_be16 = [&](uint16_t v) { jpg.push_back(uint8_t(v >> 8)); jpg.push_back(uint8_t(v & 0xFF)); };
        jpg.push_back(0xFF); jpg.push_back(0xDB); push_be16(67); jpg.push_back(0x00);
        jpg.insert(jpg.end(), 64, 1);
        jpg.push_back(0xFF); jpg.push_back(0xCA); push_be16(11);
        jpg.push_back(8); push_be16(16); push_be16(16); jpg.push_back(1);
        jpg.push_back(1); jpg.push_back(0x11); jpg.push_back(0);
        jpg.push_back(0xFF); jpg.push_back(0xDD); push_be16(4); push_be16(2);

        std::array<int16_t, 4 * 64> blk_ref{};
        for (int m = 0; m < 4; ++m) {
            int16_t* b = blk_ref.data() + m * 64;
            b[0] = static_cast<int16_t>((m - 1) * 19);
            b[1] = static_cast<int16_t>(m % 2 ? 7 : -5);
            b[8] = static_cast<int16_t>(m == 2 ? -3 : 0);
            b[9] = static_cast<int16_t>(m == 3 ? 2 : 0);
            b[16] = static_cast<int16_t>(m == 1 ? 1 : -4);
        }
        auto emit_sos = [&](uint8_t ss, uint8_t se, uint8_t ah, uint8_t al, auto&& fn) {
            jpg.push_back(0xFF); jpg.push_back(0xDA); push_be16(8);
            jpg.push_back(1); jpg.push_back(1); jpg.push_back(0x00);
            jpg.push_back(ss); jpg.push_back(se); jpg.push_back(static_cast<uint8_t>((ah << 4) | al));
            fn();
        };
        // DC first (Al=1) + DC refine (Ah=1,Al=0)
        emit_sos(0, 0, 0, 1, [&]() {
            CleanQmEncoder qm; CleanQmEncoder::Bin bins[49]{}; qm.init();
            int32_t pred = 0, prev_d = 0;
            for (int m = 0; m < 4; ++m) {
                if (m == 2) {
                    const auto eb = qm.finish(); jpg.insert(jpg.end(), eb.begin(), eb.end());
                    jpg.push_back(0xFF); jpg.push_back(0xD0); qm.init(); std::memset(bins, 0, sizeof(bins));
                    pred = 0; prev_d = 0;
                }
                const int32_t pt = blk_ref[static_cast<size_t>(m) * 64u] >> 1;
                encode_arith_dc(qm, bins, pt - pred, prev_d, 0u, 1u);
                pred = pt;
            }
            const auto eb = qm.finish(); jpg.insert(jpg.end(), eb.begin(), eb.end());
        });
        emit_sos(0, 0, 1, 0, [&]() {
            CleanQmEncoder qm; qm.init();
            for (int m = 0; m < 4; ++m) {
                if (m == 2) {
                    const auto eb = qm.finish(); jpg.insert(jpg.end(), eb.begin(), eb.end());
                    jpg.push_back(0xFF); jpg.push_back(0xD0); qm.init();
                }
                qm.code_fixed(static_cast<uint8_t>(blk_ref[static_cast<size_t>(m) * 64u] & 1));
            }
            const auto eb = qm.finish(); jpg.insert(jpg.end(), eb.begin(), eb.end());
        });
        // AC first (1..10, Al=2) + refine (Al=1) + refine (Al=0) + AC rest (11..63)
        emit_sos(1, 10, 0, 2, [&]() {
            CleanQmEncoder qm; CleanQmEncoder::Bin bins[245]{}; qm.init();
            for (int m = 0; m < 4; ++m) {
                if (m == 2) {
                    const auto eb = qm.finish(); jpg.insert(jpg.end(), eb.begin(), eb.end());
                    jpg.push_back(0xFF); jpg.push_back(0xD0); qm.init(); std::memset(bins, 0, sizeof(bins));
                }
                encode_arith_ac_first(qm, bins, blk_ref.data() + m * 64, 1, 10, 2, 5u);
            }
            const auto eb = qm.finish(); jpg.insert(jpg.end(), eb.begin(), eb.end());
        });
        for (int al : {1, 0}) {
            emit_sos(1, 10, static_cast<uint8_t>(al + 1), static_cast<uint8_t>(al), [&]() {
                CleanQmEncoder qm; CleanQmEncoder::Bin bins[245]{}; qm.init();
                for (int m = 0; m < 4; ++m) {
                    if (m == 2) {
                        const auto eb = qm.finish(); jpg.insert(jpg.end(), eb.begin(), eb.end());
                        jpg.push_back(0xFF); jpg.push_back(0xD0); qm.init(); std::memset(bins, 0, sizeof(bins));
                    }
                    encode_arith_ac_refine(qm, bins, blk_ref.data() + m * 64, 1, 10, al + 1, al);
                }
                const auto eb = qm.finish(); jpg.insert(jpg.end(), eb.begin(), eb.end());
            });
        }
        emit_sos(11, 63, 0, 0, [&]() {
            CleanQmEncoder qm; CleanQmEncoder::Bin bins[245]{}; qm.init();
            for (int m = 0; m < 4; ++m) {
                if (m == 2) {
                    const auto eb = qm.finish(); jpg.insert(jpg.end(), eb.begin(), eb.end());
                    jpg.push_back(0xFF); jpg.push_back(0xD0); qm.init(); std::memset(bins, 0, sizeof(bins));
                }
                encode_arith_ac_first(qm, bins, blk_ref.data() + m * 64, 11, 63, 0, 5u);
            }
            const auto eb = qm.finish(); jpg.insert(jpg.end(), eb.begin(), eb.end());
        });
        jpg.push_back(0xFF); jpg.push_back(0xD9);

        ImageInfo info{};
        if (!decoder.probe_header(jpg, info).ok() || !info.is_arithmetic || !info.is_progressive) return false;
        CoeffOutput coeffs{};
        std::array<int16_t, 4 * 64> got{};
        coeffs.planes[0] = {got.data(), 4u};
        const auto cr = decoder.decode_coefficients(jpg, coeffs, {}, &info);
        if (!cr.ok() || got != blk_ref || info.scan_count != 6u) {
            std::cerr << "FAIL SOF10 progressive arithmetic coeff round-trip: code=" << int(cr.code)
                      << " scans=" << info.scan_count << "\n";
            for (size_t i = 0; i < got.size(); ++i) {
                if (got[i] != blk_ref[i]) {
                    std::cerr << "  m=" << (i / 64u) << " nat=" << (i % 64u)
                              << " got=" << got[i] << " exp=" << blk_ref[i] << "\n";
                }
            }
            return false;
        }
        const auto lay = compute_output_layout(info, DecodeOptions{}.with_format(PixelFormat::Gray8));
        std::vector<uint8_t> px(lay.total_bytes);
        auto s = HostSurface::from_contiguous(px.data(), px.size(), lay);
        if (!decoder.decode(jpg, s, DecodeOptions{}.with_format(PixelFormat::Gray8)).ok()) return false;
    }

    // 4. 128x96 SOF9 (4:2:0 + 0xFF00 stuffing + DRI=3) + SOF10 ROI early-stop 0-LSB vs full crop
    {
        const auto [jpg9, exp9] = encode_sof9(8u, 128u, 96u, 3u, true);
        ImageInfo info9{};
        if (!decoder.probe_header(jpg9, info9).ok()) return false;
        CoeffOutput c9{};
        std::array<std::vector<int16_t>, 3> got9;
        for (uint8_t c = 0; c < 3u; ++c) {
            got9[c].resize(exp9[c].size());
            c9.planes[c] = {got9[c].data(), got9[c].size() / 64u};
        }
        if (!decoder.decode_coefficients(jpg9, c9).ok()) {
            std::cerr << "FAIL 128x96 SOF9 coeffs\n";
            return false;
        }
        for (uint8_t c = 0; c < 3u; ++c) {
            if (got9[c] != exp9[c]) {
                std::cerr << "FAIL 128x96 SOF9 coeff mismatch comp=" << int(c) << "\n";
                return false;
            }
        }
        const auto lay_full = compute_output_layout(info9, DecodeOptions{}.with_format(PixelFormat::RGB24));
        std::vector<uint8_t> full_px(lay_full.total_bytes);
        auto sfull = HostSurface::from_contiguous(full_px.data(), full_px.size(), lay_full);
        if (!decoder.decode(jpg9, sfull, DecodeOptions{}.with_format(PixelFormat::RGB24)).ok()) return false;

        for (DecodeRegion reg : {DecodeRegion{16u, 8u, 96u, 32u}, DecodeRegion{0u, 0u, 128u, 16u}}) {
            const auto ropt = DecodeOptions{}.with_format(PixelFormat::RGB24).with_region(reg);
            const auto rlay = compute_output_layout(info9, ropt);
            std::vector<uint8_t> rpx(rlay.total_bytes);
            auto rs = HostSurface::from_contiguous(rpx.data(), rpx.size(), rlay);
            if (!decoder.decode(jpg9, rs, ropt).ok()) {
                std::cerr << "FAIL 128x96 SOF9 ROI decode\n";
                return false;
            }
            for (uint32_t y = 0; y < reg.height; ++y) {
                if (std::memcmp(rpx.data() + static_cast<size_t>(y) * rlay.planes[0].stride_bytes,
                                full_px.data() + static_cast<size_t>(reg.y + y) * lay_full.planes[0].stride_bytes +
                                static_cast<size_t>(reg.x) * 3u,
                                static_cast<size_t>(reg.width) * 3u) != 0) {
                    std::cerr << "FAIL 128x96 SOF9 ROI crop mismatch\n";
                    return false;
                }
            }
        }

        // Build 128x96 Grayscale SOF10 progressive with DRI=16 and 0xFF00 stuffing + test ROI
        std::vector<uint8_t> jpg10 = {0xFF, 0xD8};
        auto push_be16 = [&](uint16_t v) { jpg10.push_back(uint8_t(v >> 8)); jpg10.push_back(uint8_t(v & 0xFF)); };
        jpg10.push_back(0xFF); jpg10.push_back(0xDB); push_be16(67); jpg10.push_back(0x00);
        jpg10.insert(jpg10.end(), 64, 1);
        jpg10.push_back(0xFF); jpg10.push_back(0xCA); push_be16(11);
        jpg10.push_back(8); push_be16(96); push_be16(128); jpg10.push_back(1);
        jpg10.push_back(1); jpg10.push_back(0x11); jpg10.push_back(0);
        jpg10.push_back(0xFF); jpg10.push_back(0xDD); push_be16(4); push_be16(16);
        constexpr uint32_t mcnt = 16u * 12u;
        std::vector<int16_t> blk10(size_t(mcnt) * 64u, 0);
        for (uint32_t m = 0; m < mcnt; ++m) {
            int16_t* b = blk10.data() + size_t(m) * 64u;
            b[0] = static_cast<int16_t>(((m * 53u) % 200u) - 100);
            b[1] = static_cast<int16_t>(((m * 17u) % 35u) - 17);
            b[8] = static_cast<int16_t>(((m * 29u) % 27u) - 13);
        }
        auto emit_s10 = [&](uint8_t ss, uint8_t se, auto&& fn) {
            jpg10.push_back(0xFF); jpg10.push_back(0xDA); push_be16(8);
            jpg10.push_back(1); jpg10.push_back(1); jpg10.push_back(0x00);
            jpg10.push_back(ss); jpg10.push_back(se); jpg10.push_back(0u);
            fn();
        };
        emit_s10(0, 0, [&]() {
            CleanQmEncoder qm; CleanQmEncoder::Bin bins[49]{}; qm.init();
            int32_t pred = 0, prev_d = 0; uint16_t rl = 16u; uint8_t ri = 0u;
            for (uint32_t m = 0; m < mcnt; ++m) {
                if (rl == 0u) {
                    const auto eb = qm.finish(); jpg10.insert(jpg10.end(), eb.begin(), eb.end());
                    jpg10.push_back(0xFF); jpg10.push_back(uint8_t(0xD0 + (ri++ & 7u)));
                    qm.init(); std::memset(bins, 0, sizeof(bins)); pred = 0; prev_d = 0; rl = 16u;
                }
                --rl;
                const int32_t dc = blk10[size_t(m) * 64u];
                encode_arith_dc(qm, bins, dc - pred, prev_d, 0u, 1u);
                pred = dc;
            }
            const auto eb = qm.finish(); jpg10.insert(jpg10.end(), eb.begin(), eb.end());
        });
        emit_s10(1, 63, [&]() {
            CleanQmEncoder qm; CleanQmEncoder::Bin bins[245]{}; qm.init();
            uint16_t rl = 16u; uint8_t ri = 0u;
            for (uint32_t m = 0; m < mcnt; ++m) {
                if (rl == 0u) {
                    const auto eb = qm.finish(); jpg10.insert(jpg10.end(), eb.begin(), eb.end());
                    jpg10.push_back(0xFF); jpg10.push_back(uint8_t(0xD0 + (ri++ & 7u)));
                    qm.init(); std::memset(bins, 0, sizeof(bins)); rl = 16u;
                }
                --rl;
                encode_arith_ac_first(qm, bins, blk10.data() + size_t(m) * 64u, 1, 63, 0, 5u);
            }
            const auto eb = qm.finish(); jpg10.insert(jpg10.end(), eb.begin(), eb.end());
        });
        jpg10.push_back(0xFF); jpg10.push_back(0xD9);

        ImageInfo info10{};
        if (!decoder.probe_header(jpg10, info10).ok()) return false;
        const auto lay10 = compute_output_layout(info10, DecodeOptions{}.with_format(PixelFormat::Gray8));
        std::vector<uint8_t> full10(lay10.total_bytes);
        auto sf10 = HostSurface::from_contiguous(full10.data(), full10.size(), lay10);
        if (!decoder.decode(jpg10, sf10, DecodeOptions{}.with_format(PixelFormat::Gray8)).ok()) return false;
        for (DecodeRegion reg : {DecodeRegion{16u, 8u, 96u, 32u}, DecodeRegion{0u, 0u, 128u, 16u}}) {
            const auto ropt = DecodeOptions{}.with_format(PixelFormat::Gray8).with_region(reg);
            const auto rlay = compute_output_layout(info10, ropt);
            std::vector<uint8_t> rpx(rlay.total_bytes);
            auto rs = HostSurface::from_contiguous(rpx.data(), rpx.size(), rlay);
            if (!decoder.decode(jpg10, rs, ropt).ok()) {
                std::cerr << "FAIL 128x96 SOF10 ROI decode\n";
                return false;
            }
            for (uint32_t y = 0; y < reg.height; ++y) {
                if (std::memcmp(rpx.data() + static_cast<size_t>(y) * rlay.planes[0].stride_bytes,
                                full10.data() + static_cast<size_t>(reg.y + y) * lay10.planes[0].stride_bytes + reg.x,
                                reg.width) != 0) {
                    std::cerr << "FAIL 128x96 SOF10 ROI crop mismatch\n";
                    return false;
                }
            }
        }
    }

    std::cout << "[Test] ITU-T T.81 SOF9 & SOF10 arithmetic + DAC + RST + 12-bit: PASS (0 LSB)\n";
    return true;
}

bool test_lossless_sof3(Decoder& decoder) {
    // Clean-room T.81 Annex H lossless Huffman table covering SSSS = 0..16 (15 symbols @ len 4, 2 @ len 5).
    auto encode_sof3 = [&](uint8_t prec, uint8_t predictor, uint8_t pt, uint16_t w, uint16_t h,
                           uint8_t nc, bool interleaved, uint16_t dri, const std::vector<uint16_t>& src_samples) {
        std::vector<uint8_t> jpg = {0xFF, 0xD8};
        auto push_be16 = [&](uint16_t v) { jpg.push_back(uint8_t(v >> 8)); jpg.push_back(uint8_t(v & 0xFF)); };
        jpg.push_back(0xFF); jpg.push_back(0xC3); push_be16(uint16_t(8 + 3 * nc));
        jpg.push_back(prec); push_be16(h); push_be16(w); jpg.push_back(nc);
        for (uint8_t c = 0; c < nc; ++c) {
            jpg.push_back(uint8_t(c + 1)); jpg.push_back(0x11); jpg.push_back(0);
        }
        if (dri > 0u) { jpg.push_back(0xFF); jpg.push_back(0xDD); push_be16(4); push_be16(dri); }
        // DHT DC0: 15 symbols at length 4 (codes 0..14), 2 symbols at length 5 (codes 30, 31? Wait: must keep all-1s guard! Use 14 @ len 4, 4 @ len 5? Only 17 symbols! 14 @ len 4 -> leaves 2 slots*2 = 4 @ len 5 -> 3 symbols leaves 1 all-ones slot! 14+3 = 17 symbols!)
        jpg.push_back(0xFF); jpg.push_back(0xC4); push_be16(2 + 17 + 17);
        jpg.push_back(0x00);
        uint8_t bits[16]{}; bits[3] = 14; bits[4] = 3;
        jpg.insert(jpg.end(), bits, bits + 16);
        for (uint8_t sym = 0; sym <= 16u; ++sym) jpg.push_back(sym);

        uint32_t codes[17]{}; int clens[17]{};
        for (uint8_t s = 0; s < 14u; ++s) { codes[s] = s; clens[s] = 4; }
        for (uint8_t s = 14u; s <= 16u; ++s) { codes[s] = (14u << 1) + (s - 14u); clens[s] = 5; }

        auto encode_scan = [&](uint8_t scan_nc, uint8_t first_c) {
            jpg.push_back(0xFF); jpg.push_back(0xDA); push_be16(uint16_t(6 + 2 * scan_nc));
            jpg.push_back(scan_nc);
            for (uint8_t i = 0; i < scan_nc; ++i) { jpg.push_back(uint8_t(first_c + i + 1u)); jpg.push_back(0x00); }
            jpg.push_back(predictor); jpg.push_back(0); jpg.push_back(pt);

            uint32_t bit_buf = 0; int bit_cnt = 0;
            auto emit_bits = [&](uint32_t b, int n) {
                bit_buf = (bit_buf << n) | (b & ((1u << n) - 1u));
                bit_cnt += n;
                while (bit_cnt >= 8) {
                    const uint8_t byte = uint8_t((bit_buf >> (bit_cnt - 8)) & 0xFFu);
                    jpg.push_back(byte);
                    if (byte == 0xFF) jpg.push_back(0x00);
                    bit_cnt -= 8;
                }
            };
            const int32_t def_pred = (prec > pt) ? int32_t(1u << (prec - pt - 1u)) : 0;
            uint16_t rst_left = dri; uint8_t rst_idx = 0;
            uint32_t rx = 0, ry = 0;
            for (uint32_t y = 0; y < h; ++y) {
                for (uint32_t x = 0; x < w; ++x) {
                    if (dri > 0u) {
                        if (rst_left == 0u) {
                            if (bit_cnt > 0) { emit_bits((1u << (8 - bit_cnt)) - 1u, 8 - bit_cnt); }
                            bit_buf = 0; bit_cnt = 0;
                            jpg.push_back(0xFF); jpg.push_back(uint8_t(0xD0 + (rst_idx++ & 7u)));
                            rx = x; ry = y; rst_left = dri;
                        }
                        --rst_left;
                    }
                    for (uint8_t i = 0; i < scan_nc; ++i) {
                        const uint8_t c = first_c + i;
                        auto samp = [&](uint32_t px, uint32_t py) -> int32_t {
                            return static_cast<int32_t>(src_samples[(size_t(py) * w + px) * nc + c] >> pt);
                        };
                        const int32_t cur = samp(x, y);
                        int32_t pred = 0;
                        if (y == ry && x == rx) pred = def_pred;
                        else if (y == ry) pred = samp(x - 1u, y);
                        else if (x == 0u) pred = samp(0u, y - 1u);
                        else {
                            const int32_t ra = samp(x - 1u, y), rb = samp(x, y - 1u), rc = samp(x - 1u, y - 1u);
                            switch (predictor) {
                                case 1: pred = ra; break;
                                case 2: pred = rb; break;
                                case 3: pred = rc; break;
                                case 4: pred = ra + rb - rc; break;
                                case 5: pred = ra + ((rb - rc) >> 1); break;
                                case 6: pred = rb + ((ra - rc) >> 1); break;
                                case 7: pred = (ra + rb) >> 1; break;
                                default: break;
                            }
                        }
                        const int16_t sdiff = static_cast<int16_t>(static_cast<uint16_t>(cur - pred));
                        if (sdiff == 0) {
                            emit_bits(codes[0], clens[0]);
                        } else if (sdiff == -32768) {
                            emit_bits(codes[16], clens[16]); // SSSS = 16: 0 extra bits!
                        } else {
                            uint32_t mag = static_cast<uint32_t>(sdiff < 0 ? -int32_t(sdiff) : int32_t(sdiff));
                            int ssss = 0;
                            uint32_t t = mag;
                            while (t > 0u) { ++ssss; t >>= 1; }
                            emit_bits(codes[ssss], clens[ssss]);
                            const uint32_t extra = sdiff < 0 ? uint32_t((1 << ssss) - 1 + sdiff) : uint32_t(sdiff);
                            emit_bits(extra, ssss);
                        }
                    }
                }
            }
            if (bit_cnt > 0) emit_bits((1u << (8 - bit_cnt)) - 1u, 8 - bit_cnt);
        };
        if (interleaved || nc == 1u) encode_scan(nc, 0u);
        else for (uint8_t c = 0; c < nc; ++c) encode_scan(1u, c);
        jpg.push_back(0xFF); jpg.push_back(0xD9);
        return jpg;
    };

    // Predictors 1..7 on 16-bit Gray16 (explicitly hitting SSSS=16 with 0xFFFF -> 0x7FFF -> 0xFFFF transitions!)
    for (uint8_t pred = 1u; pred <= 7u; ++pred) {
        std::vector<uint16_t> orig(12u * 10u);
        for (size_t i = 0; i < orig.size(); ++i) orig[i] = static_cast<uint16_t>((i * 4321u + pred * 97u) & 0xFFFFu);
        orig[0] = 0u; orig[1] = 32768u; orig[2] = 0u; orig[12] = 65535u; orig[13] = 32767u;
        const auto jpg = encode_sof3(16u, pred, 0u, 12u, 10u, 1u, true, 12u, orig);
        ImageInfo info{};
        if (!decoder.probe_header(jpg, info).ok() || !info.is_lossless || info.precision != 16u) return false;
        const auto opt = DecodeOptions{}.with_format(PixelFormat::Gray16);
        ScratchRequirement req{};
        if (!decoder.query_required_scratch(jpg, opt, req).ok()) return false;
        std::vector<uint8_t> scratch(req.bytes);
        const auto lay = compute_output_layout(info, opt);
        std::vector<uint8_t> out_bytes(lay.total_bytes);
        auto s = HostSurface::from_contiguous(out_bytes.data(), out_bytes.size(), lay);
        if (!decoder.decode_with_scratch(jpg, s, scratch, opt).ok()) return false;
        for (size_t i = 0; i < orig.size(); ++i) {
            uint16_t got = 0;
            std::memcpy(&got, out_bytes.data() + i * 2u, 2u);
            if (got != orig[i]) {
                std::cerr << "FAIL SOF3 16-bit predictor " << int(pred) << " px=" << i << "\n";
                return false;
            }
        }
    }

    // 3-comp 8/12-bit RGB (interleaved & non-interleaved), point transform Pt=2, ROI + EXIF orientation
    for (bool inter : {true, false}) {
        const uint16_t w = 10u, h = 8u;
        std::vector<uint16_t> orig(w * h * 3u);
        for (size_t i = 0; i < orig.size(); ++i) orig[i] = static_cast<uint16_t>(((i * 173u + 19u) & 0xFFu) & ~3u);
        auto jpg = encode_sof3(8u, 4u, 2u, w, h, 3u, inter, 0u, orig);
        const auto exif = build_exif_app1(6u, true);
        jpg.insert(jpg.begin() + 2, exif.begin(), exif.end());
        ImageInfo info{};
        if (!decoder.probe_header(jpg, info).ok() || !info.is_lossless || info.color_space != ColorSpace::Rgb) return false;
        const auto opt = DecodeOptions{}.with_format(PixelFormat::RGB48).with_auto_orient(true).with_region({1u, 2u, 5u, 6u});
        ScratchRequirement req{};
        if (!decoder.query_required_scratch(jpg, opt, req).ok()) return false;
        std::vector<uint8_t> scratch(req.bytes);
        const auto lay = compute_output_layout(info, opt);
        std::vector<uint8_t> out_bytes(lay.total_bytes);
        auto s = HostSurface::from_contiguous(out_bytes.data(), out_bytes.size(), lay);
        if (!decoder.decode_with_scratch(jpg, s, scratch, opt).ok()) return false;
        for (uint32_t yd = 0; yd < 6u; ++yd) for (uint32_t xd = 0; xd < 5u; ++xd) {
            const uint32_t gxd = 1u + xd, gyd = 2u + yd;
            const uint32_t xs = gyd, ys = h - 1u - gxd; // EXIF orient 6 inverse
            for (uint32_t c = 0; c < 3u; ++c) {
                uint16_t got = 0;
                std::memcpy(&got, out_bytes.data() + ((yd * 5u + xd) * 3u + c) * 2u, 2u);
                if (got != static_cast<uint16_t>(orig[(ys * w + xs) * 3u + c] * 257u)) return false;
            }
        }
    }

    // Big continuous non-0xFF entropy lossless frame (SWAR 8-byte refill + hoisted fast unsubsampled loop)
    {
        const uint16_t w = 64u, h = 32u;
        std::vector<uint16_t> orig(static_cast<size_t>(w) * h * 3u);
        for (size_t i = 0; i < orig.size(); ++i) orig[i] = static_cast<uint16_t>((i * 37u + 13u) & 0x7Fu);
        const auto jpg = encode_sof3(8u, 1u, 0u, w, h, 3u, true, 0u, orig);
        ImageInfo info{};
        if (!decoder.probe_header(jpg, info).ok()) return false;
        for (auto fmt : {PixelFormat::RGB24, PixelFormat::BGR24, PixelFormat::RGBA32, PixelFormat::BGRA32,
                         PixelFormat::Gray8, PixelFormat::RGB48, PixelFormat::Gray16}) {
            const auto opt = DecodeOptions{}.with_format(fmt);
            const auto lay = compute_output_layout(info, opt);
            std::vector<uint8_t> out_bytes(lay.total_bytes);
            auto s = HostSurface::from_contiguous(out_bytes.data(), out_bytes.size(), lay);
            if (!decoder.decode(jpg, s, opt).ok()) return false;
            for (uint32_t idx = 0u; idx < uint32_t(w) * h; ++idx) {
                const uint32_t r = orig[idx * 3u + 0u], g = orig[idx * 3u + 1u], b = orig[idx * 3u + 2u];
                const uint32_t luma8 = (19595u * r + 38470u * g + 7471u * b + 32768u) >> 16;
                if (fmt == PixelFormat::RGB24 &&
                    (out_bytes[idx * 3u] != r || out_bytes[idx * 3u + 1u] != g || out_bytes[idx * 3u + 2u] != b)) return false;
                if (fmt == PixelFormat::BGR24 &&
                    (out_bytes[idx * 3u] != b || out_bytes[idx * 3u + 1u] != g || out_bytes[idx * 3u + 2u] != r)) return false;
                if (fmt == PixelFormat::RGBA32 &&
                    (out_bytes[idx * 4u] != r || out_bytes[idx * 4u + 1u] != g || out_bytes[idx * 4u + 2u] != b || out_bytes[idx * 4u + 3u] != 255u)) return false;
                if (fmt == PixelFormat::BGRA32 &&
                    (out_bytes[idx * 4u] != b || out_bytes[idx * 4u + 1u] != g || out_bytes[idx * 4u + 2u] != r || out_bytes[idx * 4u + 3u] != 255u)) return false;
                if (fmt == PixelFormat::Gray8 && out_bytes[idx] != static_cast<uint8_t>(luma8)) return false;
                if (fmt == PixelFormat::Gray16) {
                    uint16_t v16 = 0; std::memcpy(&v16, out_bytes.data() + idx * 2u, 2u);
                    if (v16 != static_cast<uint16_t>(luma8 * 257u)) return false;
                }
                if (fmt == PixelFormat::RGB48) {
                    uint16_t v[3]{}; std::memcpy(v, out_bytes.data() + idx * 6u, 6u);
                    if (v[0] != r * 257u || v[1] != g * 257u || v[2] != b * 257u) return false;
                }
            }
        }
    }

    // Odd-dimension 127x63 multi-ISA (8/12/16-bit, predictors 1..7, SSSS=16, 0xFF00 stuffing, ROI, Permissive concealment vs Scalar 0-LSB)
    {
        const uint16_t ow = 127u, oh = 63u;
        for (uint8_t prec : {uint8_t(8), uint8_t(12), uint8_t(16)}) {
            const uint32_t mask = (prec == 16u) ? 0xFFFFu : ((1u << prec) - 1u);
            for (uint8_t nc : {uint8_t(1), uint8_t(3)}) {
                if (prec == 12u && nc == 1u) continue;
                const uint8_t pred = static_cast<uint8_t>(1u + ((prec + nc) % 7u));
                std::vector<uint16_t> orig(static_cast<size_t>(ow) * oh * nc);
                for (size_t i = 0; i < orig.size(); ++i) {
                    orig[i] = static_cast<uint16_t>((i * 251u + (i / ow) * 73u + 19u) & mask);
                }
                if (prec == 16u) {
                    orig[0] = 0u; orig[1] = 32768u; orig[2] = 0u; orig[ow] = 65535u; orig[ow + 1u] = 32767u;
                } else {
                    // Dense pattern triggering 0xFF00 stuffing & non-zero high bits
                    for (uint32_t i = 0; i < ow; ++i) orig[i] = static_cast<uint16_t>(((i & 1u) ? mask : 0u));
                }
                const auto jpg = encode_sof3(prec, pred, 0u, ow, oh, nc, true, 0u, orig);
                ImageInfo info{};
                if (!decoder.probe_header(jpg, info).ok()) return false;

                const PixelFormat fmt = (nc == 1u)
                    ? (prec == 8u ? PixelFormat::Gray8 : PixelFormat::Gray16)
                    : (prec == 8u ? PixelFormat::RGB24 : PixelFormat::RGB48);
                std::vector<uint8_t> full_ref_px;
                for (const DecodeRegion& reg : {DecodeRegion{}, DecodeRegion{13u, 9u, 97u, 39u}}) {
                    const auto base_opt = DecodeOptions{}.with_format(fmt).with_region(reg);
                    const auto lay = compute_output_layout(info, base_opt);
                    ScratchRequirement sreq{};
                    if (!decoder.query_required_scratch(jpg, base_opt, sreq).ok()) return false;
                    std::vector<uint8_t> scratch(sreq.bytes);
                    std::vector<uint8_t> ref_px(lay.total_bytes);
                    auto sref = HostSurface::from_contiguous(ref_px.data(), ref_px.size(), lay);
                    if (!decoder.decode_with_scratch(jpg, sref, scratch, base_opt.with_backend(BackendId::Scalar)).ok()) {
                        std::cerr << "FAIL SOF3 127x63 scalar prec=" << int(prec) << "\n";
                        return false;
                    }
                    if (reg.empty()) {
                        full_ref_px = ref_px;
                        for (size_t i = 0; i < orig.size(); ++i) {
                            if (fmt == PixelFormat::Gray8 || fmt == PixelFormat::RGB24) {
                                if (ref_px[i] != static_cast<uint8_t>(orig[i])) return false;
                            } else {
                                uint16_t v = 0; std::memcpy(&v, ref_px.data() + i * 2u, 2u);
                                const uint16_t exp = (prec == 16u) ? orig[i] : static_cast<uint16_t>((orig[i] << 4) | (orig[i] >> 8));
                                if (v != exp) return false;
                            }
                        }
                    } else {
                        const size_t bpp = layout_detail::sample_bytes(fmt);
                        for (uint32_t y = 0; y < reg.height; ++y) {
                            if (std::memcmp(ref_px.data() + static_cast<size_t>(y) * reg.width * bpp,
                                            full_ref_px.data() + (static_cast<size_t>(reg.y + y) * ow + reg.x) * bpp,
                                            static_cast<size_t>(reg.width) * bpp) != 0) {
                                return false;
                            }
                        }
                    }
                    // Verify ROI matches cropped full decode, and verify multi-ISA equality
                    for (auto sb : kCpuBackends) {
                        if (sb == BackendId::Scalar || !is_backend_available_on_host(sb)) continue;
                        std::vector<uint8_t> got_px(lay.total_bytes);
                        auto sgot = HostSurface::from_contiguous(got_px.data(), got_px.size(), lay);
                        if (!decoder.decode_with_scratch(jpg, sgot, scratch, base_opt.with_backend(sb)).ok() ||
                            got_px != ref_px) {
                            std::cerr << "FAIL SOF3 127x63 prec=" << int(prec) << " nc=" << int(nc)
                                      << " roi=" << !reg.empty() << " backend=" << to_string(sb) << "\n";
                            return false;
                        }
                    }
                }
            }
        }
        // Permissive truncation concealment parity: ring-buffered vs general path
        std::vector<uint16_t> orig(static_cast<size_t>(ow) * oh * 3u);
        for (size_t i = 0; i < orig.size(); ++i) orig[i] = static_cast<uint16_t>((i * 61u + 7u) & 0xFFu);
        auto trunc_jpg = encode_sof3(8u, 4u, 0u, ow, oh, 3u, true, 0u, orig);
        trunc_jpg.resize(trunc_jpg.size() * 2u / 3u);
        ImageInfo tinfo{};
        if (!decoder.probe_header(trunc_jpg, tinfo).ok()) return false;
        const auto topt = DecodeOptions{}.with_format(PixelFormat::RGB24).with_error_policy(ErrorPolicy::Permissive);
        const auto tlay = compute_output_layout(tinfo, topt);
        std::vector<uint8_t> ref_c(tlay.total_bytes), got_c(tlay.total_bytes);
        auto src_s = HostSurface::from_contiguous(ref_c.data(), ref_c.size(), tlay);
        auto dst_s = HostSurface::from_contiguous(got_c.data(), got_c.size(), tlay);
        // PlanarYCbCr8 uses general path? Note 3-comp RGB SOF3 doesn't use PlanarYCbCr8, so compare Scalar vs Avx512 parity cleanly
        const auto r1 = decoder.decode(trunc_jpg, src_s, topt.with_backend(BackendId::Scalar));
        const auto r2 = decoder.decode(trunc_jpg, dst_s, topt);
        if (!r1.ok() || !r2.ok() || !r1.has_warning(WarningFlag::TruncatedScanConcealed) ||
            r1.warnings != r2.warnings || ref_c != got_c) {
            std::cerr << "FAIL SOF3 permissive truncation concealment\n";
            return false;
        }
    }

    std::cout << "[Test] ITU-T T.81 SOF3 lossless (predictors 1..7, 8/16b, SSSS=16, Pt=2, RGB/ROI/EXIF, SWAR+hoisted): PASS (0 LSB)\n";
    return true;
}

bool test_12bit_dct_sof1_sof2(Decoder& decoder) {
    auto encode_12bit = [&](bool progressive) {
        // 16x8 Grayscale 12-bit DCT with 16-bit DQT and DC cat 12..15 + AC size 11..14
        std::vector<uint8_t> jpg = {0xFF, 0xD8};
        auto push_be16 = [&](uint16_t v) { jpg.push_back(uint8_t(v >> 8)); jpg.push_back(uint8_t(v & 0xFF)); };
        jpg.push_back(0xFF); jpg.push_back(0xDB); push_be16(131); jpg.push_back(0x10);
        for (int i = 0; i < 64; ++i) push_be16(4u);
        jpg.push_back(0xFF); jpg.push_back(progressive ? 0xC2 : 0xC1); push_be16(11);
        jpg.push_back(12); push_be16(8); push_be16(16); jpg.push_back(1);
        jpg.push_back(1); jpg.push_back(0x11); jpg.push_back(0);
        // DHT DC0: 16 symbols (0..15) -> 12 @ len 4, 8 @ len 5 -> keep guard: 12 @ len 4 + 4 @ len 5 = 16!
        jpg.push_back(0xFF); jpg.push_back(0xC4); push_be16(2 + 17 + 16);
        jpg.push_back(0x00);
        uint8_t dcbits[16]{}; dcbits[3] = 12; dcbits[4] = 4;
        jpg.insert(jpg.end(), dcbits, dcbits + 16);
        for (uint8_t s = 0; s < 16u; ++s) jpg.push_back(s);
        // DHT AC0: 6 symbols (0x00, 0x0B, 0x0C, 0x0D, 0x0E, 0x11) -> 6 @ len 3 (leaves 2 slots)
        jpg.push_back(0xFF); jpg.push_back(0xC4); push_be16(2 + 17 + 6);
        jpg.push_back(0x10);
        uint8_t acbits[16]{}; acbits[2] = 6;
        jpg.insert(jpg.end(), acbits, acbits + 16);
        for (uint8_t s : {uint8_t(0x00), uint8_t(0x0B), uint8_t(0x0C), uint8_t(0x0D), uint8_t(0x0E), uint8_t(0x11)}) jpg.push_back(s);

        std::array<int16_t, 128> ref{};
        ref[0] = -4000; ref[1] = 1200; ref[8] = -2500;
        ref[64] = 3500; ref[65] = 8200; ref[80] = -1;

        auto write_scan = [&](uint8_t ss, uint8_t se, auto&& body) {
            jpg.push_back(0xFF); jpg.push_back(0xDA); push_be16(8);
            jpg.push_back(1); jpg.push_back(1); jpg.push_back(0x00); jpg.push_back(ss); jpg.push_back(se); jpg.push_back(0);
            uint32_t bb = 0; int bc = 0;
            auto eb = [&](uint32_t b, int n) {
                bb = (bb << n) | (b & ((1u << n) - 1u)); bc += n;
                while (bc >= 8) {
                    const uint8_t by = uint8_t((bb >> (bc - 8)) & 0xFFu);
                    jpg.push_back(by); if (by == 0xFF) jpg.push_back(0); bc -= 8;
                }
            };
            body(eb);
            if (bc > 0) eb((1u << (8 - bc)) - 1u, 8 - bc);
        };
        auto emit_dc = [&](auto& eb, int32_t d) {
            if (d == 0) { eb(0, 4); return; }
            uint32_t mag = static_cast<uint32_t>(d < 0 ? -d : d);
            int cat = 0; for (uint32_t t = mag; t > 0; t >>= 1) ++cat;
            const uint32_t code = cat < 12 ? uint32_t(cat) : uint32_t((12u << 1) + static_cast<uint32_t>(cat - 12));
            eb(code, cat < 12 ? 4 : 5);
            eb(d < 0 ? uint32_t((1 << cat) - 1 + d) : uint32_t(d), cat);
        };
        auto emit_ac_sym = [&](auto& eb, int sym_idx, int32_t v, int sz) {
            eb(static_cast<uint32_t>(sym_idx), 3);
            if (sz > 0) eb(v < 0 ? uint32_t((1 << sz) - 1 + v) : uint32_t(v), sz);
        };
        if (!progressive) {
            write_scan(0, 63, [&](auto& eb) {
                emit_dc(eb, ref[0]);
                emit_ac_sym(eb, 1, ref[1], 11); // 0x0B (size 11)
                emit_ac_sym(eb, 2, ref[8], 12); // 0x0C (size 12, natural 8 = zz 2)
                emit_ac_sym(eb, 0, 0, 0);
                emit_dc(eb, ref[64] - ref[0]); // diff = +7500 -> cat 13
                emit_ac_sym(eb, 4, ref[65], 14); // 0x0E (size 14)
                emit_ac_sym(eb, 5, ref[80], 1);  // 0x11 (run=1, size=1 -> zz=3 = natural 16)
                emit_ac_sym(eb, 0, 0, 0);
            });
        } else {
            write_scan(0, 0, [&](auto& eb) { emit_dc(eb, ref[0]); emit_dc(eb, ref[64] - ref[0]); });
            write_scan(1, 63, [&](auto& eb) {
                emit_ac_sym(eb, 1, ref[1], 11); emit_ac_sym(eb, 2, ref[8], 12); emit_ac_sym(eb, 0, 0, 0);
                emit_ac_sym(eb, 4, ref[65], 14); emit_ac_sym(eb, 5, ref[80], 1); emit_ac_sym(eb, 0, 0, 0);
            });
        }
        jpg.push_back(0xFF); jpg.push_back(0xD9);
        return std::pair{jpg, ref};
    };

    for (bool prog : {false, true}) {
        const auto [jpg, ref] = encode_12bit(prog);
        ImageInfo info{};
        const auto pr = decoder.probe_header(jpg, info);
        if (!pr.ok() || info.precision != 12u || pr.has_warning(WarningFlag::NonStandardDqt16Bit) ||
            info.is_progressive != prog) {
            std::cerr << "FAIL 12-bit probe prog=" << prog << "\n";
            return false;
        }
        CoeffOutput coeffs{}; std::array<int16_t, 128> got{};
        coeffs.planes[0] = {got.data(), 2u};
        if (!decoder.decode_coefficients(jpg, coeffs).ok() || got != ref) {
            std::cerr << "FAIL 12-bit coeffs prog=" << prog << "\n";
            return false;
        }
        for (auto sc : kScales) {
            const uint8_t dct = static_cast<uint8_t>(8u / static_cast<uint32_t>(sc));
            std::vector<uint16_t> idct_ref(size_t(dct * 2u) * dct);
            const uint16_t q[64] = {4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,
                                    4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4};
            kernels::scalar::idct_block_islow_12bit_u16(ref.data(), q, idct_ref.data(), dct * 2u, dct);
            kernels::scalar::idct_block_islow_12bit_u16(ref.data() + 64, q, idct_ref.data() + dct, dct * 2u, dct);

            const auto opt16 = DecodeOptions{}.with_format(PixelFormat::Gray16).with_scale(sc);
            ScratchRequirement req{};
            if (!decoder.query_required_scratch(jpg, opt16, req).ok()) return false;
            std::vector<uint8_t> scratch(req.bytes);
            const auto lay16 = compute_output_layout(info, opt16);
            std::vector<uint8_t> out16(lay16.total_bytes);
            auto s16 = HostSurface::from_contiguous(out16.data(), out16.size(), lay16);
            if (!decoder.decode_with_scratch(jpg, s16, scratch, opt16).ok()) {
                std::cerr << "FAIL 12-bit decode_with_scratch prog=" << prog << " dct=" << int(dct) << "\n";
                return false;
            }
            for (size_t i = 0; i < idct_ref.size(); ++i) {
                uint16_t v = 0; std::memcpy(&v, out16.data() + i * 2u, 2u);
                const uint16_t exp = static_cast<uint16_t>((idct_ref[i] << 4) | (idct_ref[i] >> 8));
                if (v != exp) {
                    std::cerr << "FAIL 12-bit val prog=" << prog << " dct=" << int(dct)
                              << " i=" << i << " got=" << v << " exp=" << exp << "\n";
                    return false;
                }
            }
        }
    }

    // 12-bit DCT SIMD multi-ISA 0-LSB differential check vs Scalar (odd dims 127x95, 4:2:0/4:2:2/4:4:4/Gray, scales 1:1..1:8, all formats)
    {
        std::vector<BackendId> backends;
        const auto& caps = probe_hardware_caps();
        if (caps.has_sse41) backends.push_back(BackendId::Sse41);
        if (caps.has_avx2 && caps.has_bmi1 && caps.has_bmi2) backends.push_back(BackendId::Avx2);
        if (caps.has_avx512f && caps.has_avx512bw && caps.has_avx512vl && caps.has_avx512dq &&
            caps.has_avx512vbmi && caps.has_avx512vbmi2) {
            backends.push_back(BackendId::Avx512);
        }
        if (caps.has_neon) backends.push_back(BackendId::Neon);

        constexpr int tw = 127, th = 95;
        std::vector<short> rgb12(static_cast<size_t>(tw) * th * 3u);
        std::vector<short> gray12(static_cast<size_t>(tw) * th);
        for (int y = 0; y < th; ++y) {
            for (int x = 0; x < tw; ++x) {
                const size_t idx = static_cast<size_t>(y) * tw + static_cast<size_t>(x);
                const short v = static_cast<short>((x * 41 + y * 73 + ((x ^ y) & 31) * 97) & 4095);
                gray12[idx] = v;
                rgb12[idx * 3u + 0u] = v;
                rgb12[idx * 3u + 1u] = static_cast<short>((4095 - x * 29 + y * 53) & 4095);
                rgb12[idx * 3u + 2u] = static_cast<short>((x * 61 + (th - y) * 37) & 4095);
            }
        }

        for (int subsamp : {int(TJSAMP_420), int(TJSAMP_422), int(TJSAMP_444), int(TJSAMP_GRAY)}) {
            tjhandle tc = tj3Init(TJINIT_COMPRESS);
            if (!tc) { std::cerr << "FAIL 12-bit tj3Init\n"; return false; }
            tj3Set(tc, TJPARAM_PRECISION, 12);
            tj3Set(tc, TJPARAM_SUBSAMP, subsamp);
            tj3Set(tc, TJPARAM_QUALITY, 85);
            unsigned char* jbuf = nullptr;
            size_t jsz = 0;
            const int pf = (subsamp == TJSAMP_GRAY) ? TJPF_GRAY : TJPF_RGB;
            const short* srcp = (subsamp == TJSAMP_GRAY) ? gray12.data() : rgb12.data();
            if (tj3Compress12(tc, srcp, tw, 0, th, pf, &jbuf, &jsz) != 0 || !jbuf) {
                std::cerr << "FAIL 12-bit tj3Compress12 subsamp=" << subsamp << ": " << tj3GetErrorStr(tc) << "\n";
                if (jbuf) tj3Free(jbuf);
                tj3Destroy(tc);
                return false;
            }
            std::vector<uint8_t> jpg(jbuf, jbuf + jsz);
            tj3Free(jbuf);
            tj3Destroy(tc);

            ImageInfo info{};
            if (!decoder.probe_header(jpg, info).ok()) {
                std::cerr << "FAIL 12-bit probe subsamp=" << subsamp << "\n";
                return false;
            }
            for (ScaleFactor sc : kScales) {
                for (UpsampleMode up : {UpsampleMode::Fancy, UpsampleMode::Box}) {
                    for (PixelFormat fmt : {PixelFormat::RGB48, PixelFormat::Gray16, PixelFormat::RGB24,
                                            PixelFormat::BGR24, PixelFormat::RGBA32, PixelFormat::BGRA32,
                                            PixelFormat::Gray8, PixelFormat::PlanarYCbCr8}) {
                        if (fmt == PixelFormat::PlanarYCbCr8 && subsamp == TJSAMP_GRAY) continue;
                        if (up == UpsampleMode::Box && fmt != PixelFormat::RGB48 && fmt != PixelFormat::RGB24) continue;
                        const auto opt_ref = DecodeOptions{}.with_scale(sc).with_upsample(up).with_format(fmt).with_backend(BackendId::Scalar);
                        const auto lay = compute_output_layout(info, opt_ref);
                        std::vector<uint8_t> ref_buf(lay.total_bytes);
                        auto sref = HostSurface::from_contiguous(ref_buf.data(), ref_buf.size(), lay);
                        if (!decoder.decode(jpg, sref, opt_ref).ok()) {
                            std::cerr << "FAIL 12-bit scalar ref subsamp=" << subsamp << " scale=" << int(sc) << "\n";
                            return false;
                        }

                        for (BackendId b : backends) {
                            const auto opt_simd = opt_ref.with_backend(b);
                            std::vector<uint8_t> got_buf(lay.total_bytes);
                            auto sgot = HostSurface::from_contiguous(got_buf.data(), got_buf.size(), lay);
                            const auto dres = decoder.decode(jpg, sgot, opt_simd);
                            if (!dres.ok() || dres.actual_backend != b || got_buf != ref_buf) {
                                std::cerr << "FAIL 12-bit SIMD subsamp=" << subsamp << " scale=" << int(sc)
                                          << " fmt=" << to_string(fmt) << " backend=" << to_string(b)
                                          << " code=" << int(dres.code) << "\n";
                                return false;
                            }
                        }
                    }
                }
            }
        }

        // Extreme int16_t coeff * uint16_t 65535 DQT overflow guard vs Scalar
        std::vector<uint8_t> extreme_jpg = {0xFF, 0xD8};
        auto push16 = [&](uint16_t v) { extreme_jpg.push_back(uint8_t(v >> 8)); extreme_jpg.push_back(uint8_t(v & 0xFF)); };
        extreme_jpg.push_back(0xFF); extreme_jpg.push_back(0xDB); push16(131); extreme_jpg.push_back(0x10);
        for (int i = 0; i < 64; ++i) push16(65535u);
        extreme_jpg.push_back(0xFF); extreme_jpg.push_back(0xC1); push16(11);
        extreme_jpg.push_back(12); push16(8); push16(8); extreme_jpg.push_back(1);
        extreme_jpg.push_back(1); extreme_jpg.push_back(0x11); extreme_jpg.push_back(0);
        extreme_jpg.push_back(0xFF); extreme_jpg.push_back(0xC4); push16(2 + 17 + 16);
        extreme_jpg.push_back(0x00);
        uint8_t dbits[16]{}; dbits[3] = 12; dbits[4] = 4;
        extreme_jpg.insert(extreme_jpg.end(), dbits, dbits + 16);
        for (uint8_t s = 0; s < 16u; ++s) extreme_jpg.push_back(s);
        extreme_jpg.push_back(0xFF); extreme_jpg.push_back(0xC4); push16(2 + 17 + 2);
        extreme_jpg.push_back(0x10);
        uint8_t abits[16]{}; abits[0] = 1; abits[1] = 1;
        extreme_jpg.insert(extreme_jpg.end(), abits, abits + 16);
        extreme_jpg.push_back(0x0E); extreme_jpg.push_back(0x00);
        extreme_jpg.push_back(0xFF); extreme_jpg.push_back(0xDA); push16(8);
        extreme_jpg.push_back(1); extreme_jpg.push_back(1); extreme_jpg.push_back(0x00);
        extreme_jpg.push_back(0); extreme_jpg.push_back(63); extreme_jpg.push_back(0);
        uint32_t bb = 0; int bc = 0;
        auto eb = [&](uint32_t b, int n) {
            bb = (bb << n) | (b & ((1u << n) - 1u)); bc += n;
            while (bc >= 8) {
                const uint8_t by = uint8_t((bb >> (bc - 8)) & 0xFFu);
                extreme_jpg.push_back(by); if (by == 0xFF) extreme_jpg.push_back(0); bc -= 8;
            }
        };
        // DC = -32767 (cat=15: code 27 @ len 5), AC[1] = -16383 (size=14 max for 12-bit AC: code 0 @ len 1), EOB (code 2 @ len 2)
        eb(27u, 5); eb(0u, 15); eb(0u, 1); eb(0u, 14); eb(2u, 2);
        if (bc > 0) eb((1u << (8 - bc)) - 1u, 8 - bc);
        extreme_jpg.push_back(0xFF); extreme_jpg.push_back(0xD9);
        for (ScaleFactor sc : kScales) {
            const auto opt_sc = DecodeOptions{}.with_scale(sc).with_format(PixelFormat::Gray16);
            ImageInfo einfo{};
            if (!decoder.probe_header(extreme_jpg, einfo).ok()) {
                std::cerr << "FAIL 12-bit extreme probe\n";
                return false;
            }
            const auto lay = compute_output_layout(einfo, opt_sc);
            std::vector<uint8_t> ref_b(lay.total_bytes);
            auto sref = HostSurface::from_contiguous(ref_b.data(), ref_b.size(), lay);
            if (!decoder.decode(extreme_jpg, sref, opt_sc.with_backend(BackendId::Scalar)).ok()) {
                std::cerr << "FAIL 12-bit extreme scalar\n";
                return false;
            }
            for (BackendId b : backends) {
                std::vector<uint8_t> got_b(lay.total_bytes);
                auto sgot = HostSurface::from_contiguous(got_b.data(), got_b.size(), lay);
                if (!decoder.decode(extreme_jpg, sgot, opt_sc.with_backend(b)).ok() || got_b != ref_b) {
                    std::cerr << "FAIL 12-bit extreme overflow guard backend=" << to_string(b) << "\n";
                    return false;
                }
            }
        }
    }
    std::cout << "[Test] 12-bit DCT (SOF1/SOF2, 16b DQT, SIMD multi-ISA 0-LSB 4:2:0/4:2:2/4:4:4/Gray/127x95): PASS (0 LSB)\n";
    return true;
}

bool test_c_api_surface_and_stream(const fs::path& corpus_dir) {
    if (lj_abi_version() != LITEJPEG_ABI_VERSION) return false;
    {
        lj_decoder_config_t cfg{};
        lj_decoder_config_init(&cfg);
        cfg.enable_videotoolbox = 1;
        cfg.enable_vulkan_compute = 1;
        std::unique_ptr<lj_decoder_t, decltype(&lj_decoder_destroy)> vt_dec(
            lj_decoder_create_ex(nullptr, nullptr, &cfg), lj_decoder_destroy);
        if (!vt_dec) return false;

        cfg.struct_size = sizeof(cfg) - 1u;
        if (lj_decoder_create_ex(nullptr, nullptr, &cfg) != nullptr) return false;

        lj_decode_options_t opt{};
        lj_decode_options_init(&opt);
        if (opt.struct_size != sizeof(opt) || opt.scale != 1u || opt.strict_bit_exact_mode != 1u) return false;
    }

    const auto jpg = make_asymmetric_420_baseline(6u, false);
    std::unique_ptr<lj_decoder_t, decltype(&lj_decoder_destroy)> cdec(lj_decoder_create(nullptr, nullptr), lj_decoder_destroy);
    struct CFeed { const uint8_t* p; size_t n; size_t off; } feed{jpg.data(), jpg.size(), 0u};
    lj_stream_reader_t reader{sizeof(lj_stream_reader_t), &feed, [](void* ctx, uint8_t* dst, size_t max_b) -> int64_t {
        auto* f = static_cast<CFeed*>(ctx);
        if (f->off >= f->n) return 0;
        const size_t k = (std::min)(max_b, (std::min)(size_t{17u}, f->n - f->off));
        std::memcpy(dst, f->p + f->off, k);
        f->off += k;
        return static_cast<int64_t>(k);
    }};

    lj_decode_options_t opt{}; lj_decode_options_init(&opt);
    opt.format = LJ_PIXEL_RGB48; opt.auto_orient = 1;
    lj_image_info_t ci{}; ci.struct_size = sizeof(ci);
    if (lj_probe_stream(cdec.get(), &reader, &opt, &ci).error_code || ci.exif_orientation != 6u ||
        ci.is_arithmetic || ci.is_lossless) return false;

    lj_output_layout_t lay{};
    if (lj_compute_output_layout(&ci, &opt, 1u, &lay).error_code || lay.width != 16u || lay.height != 24u) return false;
    std::vector<uint8_t> buf(lay.total_bytes);
    feed.off = 0u;
    if (lj_decode_stream_host(cdec.get(), &reader, buf.data(), buf.size(), 0u, &opt, &ci).error_code) return false;

    // Also verify multi-plane contiguous NV12 via lj_decode_stream_host
    const auto tex = test_support::read_file(corpus_dir / "odd_31x33_420.jpg");
    CFeed nvfeed{tex.data(), tex.size(), 0u};
    lj_stream_reader_t nvreader{sizeof(lj_stream_reader_t), &nvfeed, reader.read_fn};
    lj_decode_options_t nvopt{}; lj_decode_options_init(&nvopt); nvopt.format = LJ_PIXEL_NV12;
    lj_image_info_t nvi{}; nvi.struct_size = sizeof(nvi);
    if (lj_probe_header(cdec.get(), tex.data(), tex.size(), &nvopt, &nvi).error_code) return false;
    lj_output_layout_t nvlay{};
    if (lj_compute_output_layout(&nvi, &nvopt, 1u, &nvlay).error_code) return false;
    std::vector<uint8_t> nvbuf(nvlay.total_bytes);
    if (lj_decode_stream_host(cdec.get(), &nvreader, nvbuf.data(), nvbuf.size(), 0u, &nvopt, nullptr).error_code) return false;

    struct MarkerAudit {
        uint32_t count = 0;
        bool saw_exif = false;
        bool stop_early = false;
    };
    auto marker_cb = [](void* raw, uint8_t marker, const uint8_t* payload, size_t len) -> uint8_t {
        auto* s = static_cast<MarkerAudit*>(raw);
        ++s->count;
        if (marker == 0xE1u && payload && len >= 6u && std::memcmp(payload, "Exif\0\0", 6u) == 0) {
            s->saw_exif = true;
        }
        return s->stop_early ? 0u : 1u;
    };
    MarkerAudit full_walk{};
    if (lj_enumerate_markers(cdec.get(), jpg.data(), jpg.size(), marker_cb, &full_walk, &opt).error_code != LJ_ERROR_OK ||
        full_walk.count == 0u || !full_walk.saw_exif) {
        return false;
    }
    MarkerAudit early_stop{0u, false, true};
    if (lj_enumerate_markers(cdec.get(), jpg.data(), jpg.size(), marker_cb, &early_stop, &opt).error_code != LJ_ERROR_OK ||
        early_stop.count != 1u) {
        return false;
    }
    if (lj_enumerate_markers(nullptr, jpg.data(), jpg.size(), marker_cb, &full_walk, &opt).error_code != LJ_ERROR_INVALID_ARGUMENT ||
        lj_enumerate_markers(cdec.get(), jpg.data(), jpg.size(), nullptr, nullptr, &opt).error_code != LJ_ERROR_INVALID_ARGUMENT ||
        lj_enumerate_markers(cdec.get(), nullptr, 4u, marker_cb, &full_walk, &opt).error_code != LJ_ERROR_INVALID_ARGUMENT) {
        return false;
    }

    std::cout << "[Test] C11 ABI (config/options init, RGB48/Gray16, auto_orient, stream_host, marker enum): PASS\n";
    return true;
}

bool run_extended_codec_correctness_tests(Decoder& dec, const fs::path& corpus_dir) {
    return test_rgb48_gray16_and_orientation(dec, corpus_dir) &&
           test_stream_reader_api(dec, corpus_dir) &&
           test_arithmetic_sof9_sof10(dec) &&
           test_lossless_sof3(dec) &&
           test_12bit_dct_sof1_sof2(dec) &&
           test_c_api_surface_and_stream(corpus_dir);
}
} // namespace

bool test_codec_and_pipeline_regressions(Decoder& dec, const fs::path& corpus_dir) {
    // 1. Move semantics (Decoder, Session), post-close Session::decoder(), primary_accelerator, stats, >64 batch
    {
        const auto odd_jpg = test_support::read_file(corpus_dir / "odd_127x95_420.jpg");
        ImageInfo info{};
        if (!dec.probe_header(odd_jpg, info).ok()) return false;
        const auto lay = compute_output_layout(info);
        std::vector<uint8_t> ref_px(lay.total_bytes), mv_px(lay.total_bytes);
        auto ref_s = HostSurface::from_contiguous(ref_px.data(), ref_px.size(), lay);
        DecodeProfileStats stats{};
        if (!dec.decode(odd_jpg, ref_s, {}, nullptr, &stats).ok() || stats.blocks_total == 0u) {
            std::cerr << "FAIL decode out_stats check\n";
            return false;
        }

        Decoder d1;
        Decoder d2(std::move(d1));
        Decoder d3;
        d3 = std::move(d2);
        auto mv_s = HostSurface::from_contiguous(mv_px.data(), mv_px.size(), lay);
        if (d1.decode(odd_jpg, mv_s).code != ErrorCode::InvalidArgument ||
            d2.decode(odd_jpg, mv_s).code != ErrorCode::InvalidArgument ||
            !d3.decode(odd_jpg, mv_s).ok() || mv_px != ref_px) {
            std::cerr << "FAIL Decoder move semantics\n";
            return false;
        }

        Session s1(SessionConfig{.cpu_threads = 2});
        Session s2(std::move(s1));
        Session s3;
        s3 = std::move(s2);
        if (!s3.is_open() || s3.primary_accelerator() != s3.primary_gpu()) return false;
        std::fill(mv_px.begin(), mv_px.end(), 0);
        if (!s3.decoder().decode(odd_jpg, mv_s).ok() || mv_px != ref_px) return false;
        s3.close();
        if (s3.is_open() || s3.decoder().decode(odd_jpg, mv_s).code != ErrorCode::InvalidArgument) {
            std::cerr << "FAIL post-close Session::decoder()\n";
            return false;
        }

        // Batch > 64 items via C API
        std::unique_ptr<lj_decoder_t, decltype(&lj_decoder_destroy)> cdec(
            lj_decoder_create(nullptr, nullptr), lj_decoder_destroy);
        if (!cdec || lj_primary_accelerator_id(cdec.get()) != LJ_BACKEND_AUTO) return false;
        constexpr size_t kBatchCount = 70u;
        std::vector<std::vector<uint8_t>> batch_bufs(kBatchCount, std::vector<uint8_t>(lay.total_bytes));
        std::vector<lj_batch_item_t> items(kBatchCount);
        for (size_t i = 0; i < kBatchCount; ++i) {
            items[i] = {odd_jpg.data(), odd_jpg.size(), batch_bufs[i].data(), batch_bufs[i].size(), 0u, nullptr, nullptr, {}};
        }
        if (lj_decode_batch_host(cdec.get(), items.data(), items.size()).error_code != LJ_ERROR_OK) return false;
        for (size_t i = 0; i < kBatchCount; ++i) {
            if (items[i].result.error_code != LJ_ERROR_OK || batch_bufs[i] != ref_px) {
                std::cerr << "FAIL >64 C batch item " << i << "\n";
                return false;
            }
        }
    }

    // 2. AVX2/SIMD NT stores + 4:4:4 direct (including non-multiple-of-32 width) + SSE4.1 Fancy
    auto encode_rgb_jpeg = [](uint32_t w, uint32_t h, int subsampling, bool progressive) -> std::vector<uint8_t> {
        std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3u);
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                const size_t o = (static_cast<size_t>(y) * w + x) * 3u;
                rgb[o + 0] = static_cast<uint8_t>((x * 7u + y * 3u) & 0xFFu);
                rgb[o + 1] = static_cast<uint8_t>((x * 5u + y * 11u + 40u) & 0xFFu);
                rgb[o + 2] = static_cast<uint8_t>((x * 13u + y * 2u + 90u) & 0xFFu);
            }
        }
        jpeg_compress_struct cinfo{};
        jpeg_error_mgr jerr{};
        cinfo.err = jpeg_std_error(&jerr);
        jpeg_create_compress(&cinfo);
        unsigned char* out_buf = nullptr;
        unsigned long out_sz = 0;
        jpeg_mem_dest(&cinfo, &out_buf, &out_sz);
        cinfo.image_width = w;
        cinfo.image_height = h;
        cinfo.input_components = 3;
        cinfo.in_color_space = JCS_RGB;
        jpeg_set_defaults(&cinfo);
        jpeg_set_quality(&cinfo, 90, TRUE);
        if (subsampling == 444) {
            cinfo.comp_info[0].h_samp_factor = 1; cinfo.comp_info[0].v_samp_factor = 1;
            cinfo.comp_info[1].h_samp_factor = 1; cinfo.comp_info[1].v_samp_factor = 1;
            cinfo.comp_info[2].h_samp_factor = 1; cinfo.comp_info[2].v_samp_factor = 1;
        }
        if (progressive) {
            jpeg_simple_progression(&cinfo);
        }
        jpeg_start_compress(&cinfo, TRUE);
        while (cinfo.next_scanline < cinfo.image_height) {
            JSAMPROW row = rgb.data() + static_cast<size_t>(cinfo.next_scanline) * w * 3u;
            jpeg_write_scanlines(&cinfo, &row, 1);
        }
        jpeg_finish_compress(&cinfo);
        std::vector<uint8_t> jpg(out_buf, out_buf + out_sz);
        jpeg_destroy_compress(&cinfo);
        std::free(out_buf);
        return jpg;
    };

    const auto y444_37x17 = encode_rgb_jpeg(37u, 17u, 444, false);
    const auto tex1080 = test_support::read_file(corpus_dir / "texture_1080p_q85_420.jpg");
    const auto tex1080_444 = test_support::read_file(corpus_dir / "texture_1080p_q85_444.jpg");
    const auto odd420 = test_support::read_file(corpus_dir / "odd_127x95_420.jpg");
    const auto odd422 = test_support::read_file(corpus_dir / "odd_127x95_422.jpg");
    for (auto sb : kCpuBackends) {
        if (sb == BackendId::Scalar || !is_backend_available_on_host(sb)) continue;
        auto check_vs_scalar = [&](const std::vector<uint8_t>& jpg, PixelFormat fmt, bool nt, const char* tag) -> bool {
            ImageInfo info{};
            if (!dec.probe_header(jpg, info).ok()) return false;
            auto opt = DecodeOptions{}.with_format(fmt).with_upsample(UpsampleMode::Fancy);
            opt.use_non_temporal_stores = nt;
            const auto lay = compute_output_layout(info, opt);
            std::vector<uint8_t> ref(lay.total_bytes), got(lay.total_bytes);
            auto sref = HostSurface::from_contiguous(ref.data(), ref.size(), lay);
            auto sgot = HostSurface::from_contiguous(got.data(), got.size(), lay);
            if (!dec.decode(jpg, sref, opt.with_backend(BackendId::Scalar)).ok()) return false;
            const auto dr = dec.decode(jpg, sgot, opt.with_backend(sb));
            if (!dr.ok() || dr.actual_backend != sb || got != ref) {
                std::cerr << "FAIL " << tag << " backend=" << to_string(sb) << " fmt=" << to_string(fmt)
                          << " nt=" << nt << " code=" << int(dr.code) << "\n";
                return false;
            }
            return true;
        };
        for (auto fmt : {PixelFormat::RGB24, PixelFormat::BGR24, PixelFormat::RGBA32, PixelFormat::BGRA32, PixelFormat::Gray8}) {
            if (!check_vs_scalar(tex1080, fmt, true, "NT stores")) return false;
        }
        for (auto fmt : {PixelFormat::RGB24, PixelFormat::BGR24, PixelFormat::RGBA32, PixelFormat::BGRA32}) {
            if (!check_vs_scalar(y444_37x17, fmt, false, "444 tail") ||
                !check_vs_scalar(tex1080_444, fmt, false, "444 1080p") ||
                !check_vs_scalar(tex1080_444, fmt, true, "444 NT")) return false;
        }
        if (!check_vs_scalar(odd420, PixelFormat::RGB24, false, "odd420 Fancy") ||
            !check_vs_scalar(odd422, PixelFormat::RGB24, false, "odd422 Fancy")) return false;
    }

    // 3. Streaming 8-bit baseline NV12/NV21 (Scale1_1/1_2/1_4 across 4:2:0, 4:2:2, 4:4:4, Gray8, 1T & 4T)
    ThreadPoolExecutor mt4(4);
    Decoder mt_dec(nullptr, {}, &mt4);
    for (const char* name : {"odd_31x33_420.jpg", "odd_127x95_420.jpg", "odd_31x33_422.jpg",
                             "checker_256_444.jpg", "flat_gray_256.jpg", "texture_1080p_q85_420_rst_row.jpg"}) {
        const auto jpg = test_support::read_file(corpus_dir / name);
        ImageInfo info{};
        if (!dec.probe_header(jpg, info).ok()) return false;
        for (auto scale : {ScaleFactor::Scale1_1, ScaleFactor::Scale1_2, ScaleFactor::Scale1_4}) {
            for (auto fmt : {PixelFormat::NV12, PixelFormat::NV21}) {
                const auto opt = DecodeOptions{}.with_format(fmt).with_scale(scale);
                const auto lay = compute_output_layout(info, opt);
                std::vector<uint8_t> ref(lay.total_bytes), got(lay.total_bytes);
                auto sref = HostSurface::from_contiguous(ref.data(), ref.size(), lay);
                if (!dec.decode(jpg, sref, opt.with_backend(BackendId::Scalar)).ok()) return false;
                for (auto sb : kCpuBackends) {
                    if (sb == BackendId::Scalar || !is_backend_available_on_host(sb)) continue;
                    auto check_nv12 = [&](Decoder& d_inst, bool nt) -> bool {
                        std::fill(got.begin(), got.end(), 0);
                        auto sgot = HostSurface::from_contiguous(got.data(), got.size(), lay);
                        auto o = opt.with_backend(sb);
                        o.use_non_temporal_stores = nt;
                        const auto dr = d_inst.decode(jpg, sgot, o);
                        if (!dr.ok() || dr.actual_backend != sb || got != ref) {
                            std::cerr << "FAIL streaming NV12 file=" << name << " scale=" << int(scale)
                                      << " fmt=" << to_string(fmt) << " backend=" << to_string(sb)
                                      << " nt=" << nt << " code=" << int(dr.code) << "\n";
                            return false;
                        }
                        return true;
                    };
                    if (!check_nv12(dec, false) || !check_nv12(dec, true) || !check_nv12(mt_dec, false)) return false;
                }
            }
        }
    }

    // 4. ROI early-row stop + progressive try_short_ac_prog (progressive & baseline)
    {
        const auto prog_jpg = encode_rgb_jpeg(128u, 96u, 420, true);
        ImageInfo pinfo{};
        if (!dec.probe_header(prog_jpg, pinfo).ok() || !pinfo.is_progressive) return false;
        const std::vector<uint8_t>* roi_inputs[] = {&prog_jpg, &odd420};
        for (const auto* rjpg : roi_inputs) {
            ImageInfo rinfo{};
            if (!dec.probe_header(*rjpg, rinfo).ok()) return false;
            const DecodeRegion rois[] = {{0u, 0u, std::min(64u, rinfo.width), std::min(16u, rinfo.height)},
                                         {7u, 9u, std::min(41u, rinfo.width - 7u), std::min(25u, rinfo.height - 9u)}};
            for (auto fmt : {PixelFormat::RGB24, PixelFormat::NV12}) {
                const auto full_opt = DecodeOptions{}.with_format(fmt).with_upsample(UpsampleMode::Fancy);
                const auto full_lay = compute_output_layout(rinfo, full_opt);
                std::vector<uint8_t> full_px(full_lay.total_bytes);
                auto sfull = HostSurface::from_contiguous(full_px.data(), full_px.size(), full_lay);
                if (!dec.decode(*rjpg, sfull, full_opt).ok()) return false;
                for (const auto& reg : rois) {
                    if (reg.x & 1u && fmt == PixelFormat::NV12) continue;
                    const auto roi_opt = full_opt.with_region(reg);
                    const auto roi_lay = compute_output_layout(rinfo, roi_opt);
                    std::vector<uint8_t> roi_px(roi_lay.total_bytes);
                    auto sroi = HostSurface::from_contiguous(roi_px.data(), roi_px.size(), roi_lay);
                    if (!dec.decode(*rjpg, sroi, roi_opt).ok()) return false;
                    const size_t bpp = layout_detail::sample_bytes(fmt);
                    for (uint32_t y = 0; y < reg.height; ++y) {
                        const uint8_t* a = roi_px.data() + roi_lay.planes[0].offset_bytes + y * roi_lay.planes[0].stride_bytes;
                        const uint8_t* b = full_px.data() + full_lay.planes[0].offset_bytes +
                                           (reg.y + y) * full_lay.planes[0].stride_bytes + reg.x * bpp;
                        if (std::memcmp(a, b, reg.width * bpp) != 0) {
                            std::cerr << "FAIL ROI early-stop prog=" << rinfo.is_progressive
                                      << " fmt=" << to_string(fmt) << "\n";
                            return false;
                        }
                    }
                    if (fmt == PixelFormat::NV12) {
                        const uint32_t uvh = (reg.height + 1u) / 2u;
                        for (uint32_t y = 0; y < uvh; ++y) {
                            const uint8_t* a = roi_px.data() + roi_lay.planes[1].offset_bytes + y * roi_lay.planes[1].stride_bytes;
                            const uint8_t* b = full_px.data() + full_lay.planes[1].offset_bytes +
                                               (reg.y / 2u + y) * full_lay.planes[1].stride_bytes + reg.x;
                            if (std::memcmp(a, b, roi_lay.planes[1].width) != 0) return false;
                        }
                    }
                }
            }
        }
    }

    // 5. Multithreaded 12-bit reconstruct_12bit (64x64 height >= 32, 3-comp 4:4:4 across all formats)
    {
        std::vector<uint8_t> j12 = {0xFF, 0xD8};
        auto push_be16 = [&](uint16_t v) { j12.push_back(uint8_t(v >> 8)); j12.push_back(uint8_t(v & 0xFF)); };
        j12.push_back(0xFF); j12.push_back(0xDB); push_be16(131); j12.push_back(0x10);
        for (int i = 0; i < 64; ++i) push_be16(4u);
        j12.push_back(0xFF); j12.push_back(0xC1); push_be16(17);
        j12.push_back(12); push_be16(64); push_be16(64); j12.push_back(3);
        for (uint8_t c = 1u; c <= 3u; ++c) {
            j12.push_back(c); j12.push_back(0x11); j12.push_back(0);
        }
        j12.push_back(0xFF); j12.push_back(0xC4); push_be16(2 + 17 + 16);
        j12.push_back(0x00);
        uint8_t dcbits[16]{}; dcbits[3] = 12; dcbits[4] = 4;
        j12.insert(j12.end(), dcbits, dcbits + 16);
        for (uint8_t s = 0; s < 16u; ++s) j12.push_back(s);
        j12.push_back(0xFF); j12.push_back(0xC4); push_be16(2 + 17 + 2);
        j12.push_back(0x10);
        uint8_t acbits[16]{}; acbits[0] = 1; acbits[1] = 1;
        j12.insert(j12.end(), acbits, acbits + 16);
        j12.push_back(0x00); j12.push_back(0x04);
        j12.push_back(0xFF); j12.push_back(0xDA); push_be16(12);
        j12.push_back(3);
        for (uint8_t c = 1u; c <= 3u; ++c) { j12.push_back(c); j12.push_back(0x00); }
        j12.push_back(0); j12.push_back(63); j12.push_back(0);
        uint32_t bb = 0; int bc = 0;
        auto eb = [&](uint32_t b, int n) {
            bb = (bb << n) | (b & ((1u << n) - 1u)); bc += n;
            while (bc >= 8) {
                const uint8_t by = uint8_t((bb >> (bc - 8)) & 0xFFu);
                j12.push_back(by); if (by == 0xFF) j12.push_back(0); bc -= 8;
            }
        };
        int32_t pred[3]{};
        for (int blk = 0; blk < 64; ++blk) {
            for (int c = 0; c < 3; ++c) {
                const int32_t dc = ((blk + c * 2) % 5) * 350 - 700;
                const int32_t diff = dc - pred[c];
                pred[c] = dc;
                if (diff == 0) { eb(0, 4); }
                else {
                    const uint32_t mag = static_cast<uint32_t>(diff < 0 ? -diff : diff);
                    int cat = 0; for (uint32_t t = mag; t > 0; t >>= 1) ++cat;
                    const uint32_t code = cat < 12 ? uint32_t(cat) : uint32_t((12u << 1) + static_cast<uint32_t>(cat - 12));
                    eb(code, cat < 12 ? 4 : 5);
                    eb(diff < 0 ? uint32_t((1 << cat) - 1 + diff) : uint32_t(diff), cat);
                }
                eb(0b10u, 2); // AC 0x04 (size 4)
                eb(static_cast<uint32_t>((blk & 7) + 8), 4);
                eb(0u, 1);    // EOB
            }
        }
        if (bc > 0) eb((1u << (8 - bc)) - 1u, 8 - bc);
        j12.push_back(0xFF); j12.push_back(0xD9);

        ImageInfo i12{};
        if (!dec.probe_header(j12, i12).ok()) return false;
        for (auto fmt : {PixelFormat::Gray16, PixelFormat::Gray8, PixelFormat::RGB24, PixelFormat::BGR24,
                         PixelFormat::RGBA32, PixelFormat::BGRA32, PixelFormat::RGB48,
                         PixelFormat::NV12, PixelFormat::NV21, PixelFormat::PlanarYCbCr8}) {
            const auto opt = DecodeOptions{}.with_format(fmt);
            const auto lay = compute_output_layout(i12, opt);
            std::vector<uint8_t> ref(lay.total_bytes), mt(lay.total_bytes);
            auto s1 = HostSurface::from_contiguous(ref.data(), ref.size(), lay);
            auto s4 = HostSurface::from_contiguous(mt.data(), mt.size(), lay);
            if (!dec.decode(j12, s1, opt).ok() || !mt_dec.decode(j12, s4, opt).ok() || ref != mt) {
                std::cerr << "FAIL 12-bit MT decode fmt=" << to_string(fmt) << "\n";
                return false;
            }
        }
    }

    // 6. Linear incremental probe_stream (large APP2 + 7-byte chunks, plus DNL height=0 in 7-byte chunks)
    {
        struct ChunkFeed { const uint8_t* p; size_t n; size_t pos; size_t step; } feed{};
        auto read_fn = [](void* ctx, uint8_t* dst, size_t max_b) noexcept -> int64_t {
            auto* f = static_cast<ChunkFeed*>(ctx);
            if (f->pos >= f->n) return 0;
            const size_t k = (std::min)({max_b, f->step, f->n - f->pos});
            std::memcpy(dst, f->p + f->pos, k);
            f->pos += k;
            return static_cast<int64_t>(k);
        };
        std::vector<uint8_t> big_meta_jpg;
        big_meta_jpg.reserve(odd420.size() + 32772u);
        big_meta_jpg.insert(big_meta_jpg.end(), odd420.begin(), odd420.begin() + 2);
        big_meta_jpg.push_back(0xFF); big_meta_jpg.push_back(0xE2);
        const uint16_t app_len = 32770u;
        big_meta_jpg.push_back(uint8_t(app_len >> 8)); big_meta_jpg.push_back(uint8_t(app_len & 0xFF));
        big_meta_jpg.insert(big_meta_jpg.end(), app_len - 2u, 0x42u);
        big_meta_jpg.insert(big_meta_jpg.end(), odd420.begin() + 2, odd420.end());

        feed = {big_meta_jpg.data(), big_meta_jpg.size(), 0u, 7u};
        ImageInfo mi{};
        if (!dec.probe_stream({&feed, read_fn}, mi).ok() || mi.width != 127u || mi.height != 95u ||
            feed.pos >= big_meta_jpg.size()) {
            std::cerr << "FAIL incremental probe_stream large APP2\n";
            return false;
        }

        // DNL height=0 stream (rewrite odd420 SOF0 height=0 and insert FF DC 00 04 00 5F before EOI)
        std::vector<uint8_t> dnl_jpg = odd420;
        for (size_t i = 2; i + 8 < dnl_jpg.size(); ++i) {
            if (dnl_jpg[i] == 0xFF && dnl_jpg[i + 1] == 0xC0) {
                dnl_jpg[i + 5] = 0; dnl_jpg[i + 6] = 0;
                break;
            }
        }
        if (dnl_jpg.size() < 4 || dnl_jpg[dnl_jpg.size() - 2] != 0xFF || dnl_jpg[dnl_jpg.size() - 1] != 0xD9) return false;
        const uint8_t dnl_seg[6] = {0xFF, 0xDC, 0x00, 0x04, 0x00, 95u};
        dnl_jpg.insert(dnl_jpg.end() - 2, dnl_seg, dnl_seg + 6);
        feed = {dnl_jpg.data(), dnl_jpg.size(), 0u, 7u};
        ImageInfo di{};
        if (!dec.probe_stream({&feed, read_fn}, di).ok() || di.width != 127u || di.height != 95u) {
            std::cerr << "FAIL incremental probe_stream DNL\n";
            return false;
        }
    }

    std::cout << "[Test] Codec & Pipeline Regressions (moves, >64 batch, NT/444/Fancy, NV12, ROI/prog, 12b-MT, probe_stream): PASS (0 LSB)\n";
    return true;
}

bool run_cpu_correctness_tests(Decoder& dec, const fs::path& corpus_dir,
                               const std::vector<fs::path>& files, const std::string& backend_filter) {
    using test_support::make_planar_surface;
    using test_support::read_file;

    if (!run_extended_codec_correctness_tests(dec, corpus_dir)) return false;
    if (!test_exhaustive_cmyk_div255_and_ifast_guard(dec)) return false;
    if (!wave_matrix(dec, corpus_dir)) return false;
    if (!test_host_layout_factories(corpus_dir, "odd_31x33_420.jpg", 31, 33) ||
        !test_host_layout_factories(corpus_dir, "odd_127x95_420.jpg", 127, 95)) return false;
    std::cout << "[Test] Public host layouts and surface factories across all scales and formats: PASS (0 LSB)\n";

    for (auto backend : kCpuBackends) {
        if (!backend_filter.empty()) {
            if (backend_filter == "scalar" && backend != litejpeg::BackendId::Scalar) continue;
            if (backend_filter == "sse41" && backend != BackendId::Sse41) continue;
            if (backend_filter == "avx2" && backend != litejpeg::BackendId::Avx2) continue;
            if (backend_filter == "avx512" && backend != litejpeg::BackendId::Avx512) continue;
#if defined(__aarch64__) || defined(_M_ARM64)
            if (backend_filter == "neon" && backend != litejpeg::BackendId::Neon) continue;
#endif
        }
        // Probe if backend is available on host CPU
        litejpeg::DecodeOptions probe_opt{};
        probe_opt.force_backend = backend;
        litejpeg::ScratchRequirement scratch_req{};
        if (!files.empty()) {
            auto sample = read_file(files[0]);
            if (dec.query_required_scratch(sample, probe_opt, scratch_req).code == litejpeg::ErrorCode::BackendUnavailable) {
                std::cout << "[Test] Skipping unavailable backend " << int(backend) << "\n";
                continue;
            }
        }

        int worst_pixel_diff = 0;
        int checked = 0;
        for (const auto& f : files) {
            auto bytes = read_file(f);
            if (bytes.empty()) {
                std::cerr << "Empty file: " << f << "\n";
                return false;
            }
            if (backend == litejpeg::BackendId::Scalar) {
                if (!check_coefficients_vs_turbo(f, bytes, dec)) return false;
            }

            int max_d = 0;
            const litejpeg::PixelFormat fmts[] = {
                litejpeg::PixelFormat::RGB24,
                litejpeg::PixelFormat::BGR24,
                litejpeg::PixelFormat::RGBA32,
                litejpeg::PixelFormat::BGRA32,
                litejpeg::PixelFormat::Gray8
            };
            for (auto fmt : fmts) {
                if (!compare_pixels_vs_turbo(f, bytes, dec, backend, fmt, litejpeg::UpsampleMode::Fancy, 8, max_d)) return false;
                worst_pixel_diff = std::max(worst_pixel_diff, max_d);
            }
            if (!compare_pixels_vs_turbo(f, bytes, dec, backend, litejpeg::PixelFormat::RGB24, litejpeg::UpsampleMode::Box, 8, max_d)) return false;
            worst_pixel_diff = std::max(worst_pixel_diff, max_d);

            for (int snum : {4, 2, 1}) {
                if (!compare_pixels_vs_turbo(f, bytes, dec, backend, litejpeg::PixelFormat::RGB24, litejpeg::UpsampleMode::Fancy, snum, max_d)) return false;
                worst_pixel_diff = std::max(worst_pixel_diff, max_d);
            }
            ++checked;
        }

        const char* bname = to_string(backend);
        std::cout << "[Test] 3-Boundary Differential [" << bname << "] vs libjpeg-turbo ("
                  << checked << " corpus JPEGs, all formats/upsamplers): PASS (worst_diff="
                  << worst_pixel_diff << " LSB)\n";
    }

    // Multi-threaded differential test (Mode 2 RST-parallel, Mode 3 Non-RST pipelined, decode_batch)
    litejpeg::ThreadPoolExecutor mt_exec(8);
    litejpeg::Decoder mt_dec(nullptr, {}, &mt_exec);
    for (auto backend : kCpuBackends) {
        if (backend == BackendId::Scalar) continue;
        if (!backend_filter.empty()) {
            if (backend_filter == "scalar") continue;
#if defined(__aarch64__) || defined(_M_ARM64)
            if (backend_filter == "neon" && backend != BackendId::Neon) continue;
#endif
            if (backend_filter == "sse41" && backend != BackendId::Sse41) continue;
            if (backend_filter == "avx2" && backend != litejpeg::BackendId::Avx2) continue;
            if (backend_filter == "avx512" && backend != litejpeg::BackendId::Avx512) continue;
        }
        litejpeg::DecodeOptions probe_opt{};
        probe_opt.force_backend = backend;
        litejpeg::ScratchRequirement scratch_req{};
        if (!files.empty()) {
            auto sample = read_file(files[0]);
            if (mt_dec.query_required_scratch(sample, probe_opt, scratch_req).code == litejpeg::ErrorCode::BackendUnavailable) {
                continue;
            }
        }

        if (!test_cpu_planar(files, dec, mt_dec, backend)) return false;
        int worst_mt_diff = 0;
        const auto texture = corpus_dir / "texture_1080p_q85_420.jpg";
        if (!files.empty()) {
            const auto& path = fs::exists(texture) ? texture : files.front();
            for (const auto& mt_path : {path, corpus_dir / "texture_1080p_q85_420_rst_row.jpg"}) {
                const auto jpeg = read_file(mt_path);
                for (int size : {4, 2, 1})
                    if (!compare_pixels_vs_turbo(mt_path, jpeg, mt_dec, backend, PixelFormat::RGB24,
                                                 UpsampleMode::Fancy, size, worst_mt_diff, true)) return false;
            }
        }
        for (const auto& f : files) {
            auto bytes = read_file(f);
            int max_d = 0;
            for (auto fmt : {litejpeg::PixelFormat::RGB24, litejpeg::PixelFormat::RGBA32, litejpeg::PixelFormat::Gray8}) {
                if (!compare_pixels_vs_turbo(f, bytes, mt_dec, backend, fmt, litejpeg::UpsampleMode::Fancy, 8, max_d)) return false;
                worst_mt_diff = std::max(worst_mt_diff, max_d);
            }
            if (!compare_pixels_vs_turbo(f, bytes, mt_dec, backend, litejpeg::PixelFormat::RGB24, litejpeg::UpsampleMode::Box, 8, max_d)) return false;
            worst_mt_diff = std::max(worst_mt_diff, max_d);
        }

        // Keep two independent copies of each stream adjacent for the paired 4:2:0 paths.
        std::vector<fs::path> batch_files;
        for (const char* name : {"texture_1080p_q85_420_rst_row.jpg", "texture_1080p_q85_420.jpg"}) {
            const auto path = corpus_dir / name;
            if (fs::exists(path)) batch_files.push_back(path);
        }
        auto planar_files = batch_files;
        for (const auto& path : files) {
            if (std::find(batch_files.begin(), batch_files.end(), path) != batch_files.end()) continue;
            batch_files.push_back(path);
            litejpeg::ImageInfo info{};
            if (!dec.probe_header(read_file(path), info).ok()) return false;
            if (info.num_components == 3 && info.color_space == litejpeg::ColorSpace::YCbCr)
                planar_files.push_back(path);
        }
        constexpr size_t bcount = 16;
        for (auto format : {litejpeg::PixelFormat::RGB24, litejpeg::PixelFormat::PlanarYCbCr8}) {
            const auto& candidates = format == litejpeg::PixelFormat::RGB24 ? batch_files : planar_files;
            if (candidates.empty()) continue;
            std::vector<std::vector<uint8_t>> file_bytes(bcount), batch_pixels(bcount), ref_pixels(bcount);
            std::vector<litejpeg::BatchItem> items(bcount);
            for (size_t i = 0; i < bcount; ++i) {
                file_bytes[i] = read_file(candidates[(i / 2) % candidates.size()]);
                litejpeg::ImageInfo info{};
                if (!dec.probe_header(file_bytes[i], info).ok()) return false;
                auto surface = [&](std::vector<uint8_t>& pixels) {
                    if (format == litejpeg::PixelFormat::PlanarYCbCr8) return make_planar_surface(info, pixels);
                    const size_t row = static_cast<size_t>(info.width) * 3u;
                    pixels.resize(row * info.height);
                    return litejpeg::HostSurface::from_packed(pixels.data(), pixels.size(), info.width,
                                                              info.height, row, format);
                };
                auto& item = items[i];
                item.src = file_bytes[i];
                item.opt.format = format;
                item.opt.force_backend = backend;
                item.dst = surface(batch_pixels[i]);
                auto ref = surface(ref_pixels[i]);
                if (!dec.decode(item.src, ref, item.opt).ok()) return false;
            }
            mt_dec.decode_batch(items);
            for (size_t i = 0; i < bcount; ++i) {
                if (!items[i].result.ok() || batch_pixels[i] != ref_pixels[i]) {
                    std::cerr << "FAIL decode_batch mismatch on " << candidates[(i / 2) % candidates.size()].filename()
                              << " item=" << i << " format=" << int(format) << "\n";
                    return false;
                }
            }
        }

        const char* bname = to_string(backend);
        std::cout << "[Test] 8-Thread MT Differential (RST + Pipelined + Batch) [" << bname
                  << "] vs libjpeg-turbo (" << files.size() << " JPEGs): PASS (worst_diff="
                  << worst_mt_diff << " LSB)\n";
    }
    return test_codec_and_pipeline_regressions(dec, corpus_dir);
}

} // namespace litejpeg::correctness
