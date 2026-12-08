// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "litejpeg/export.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>

namespace litejpeg {

enum class ErrorCode : uint32_t {
    Ok = 0,
    InvalidArgument,
    InvalidHeader,
    InvalidMarker,
    InvalidHuffmanTable,
    InvalidQuantTable,
    UnsupportedFeature,
    TruncatedInput,
    NeedMoreInput,    // Reserved (ABI placeholder)
    CorruptEntropy,
    LimitExceeded,
    OutOfMemory,
    InsufficientScratch,
    OutputBufferTooSmall,
    BackendUnavailable,
    DeviceLost,
    Cancelled
};

enum class WarningFlag : uint32_t {
    None                  = 0,
    ExtraFillBytes        = 1u << 0,
    TrailingGarbage       = 1u << 1,
    MissingEoi            = 1u << 2,
    MissingDhtAnnexK      = 1u << 3,
    TruncatedScanConcealed= 1u << 4,
    RestartMarkerMismatch = 1u << 5,
    BackendFallback       = 1u << 6,
    NonStandardDqt16Bit   = 1u << 7,
    PaddingBitsInvalid    = 1u << 8
};

constexpr uint32_t operator|(WarningFlag a, WarningFlag b) noexcept {
    return static_cast<uint32_t>(a) | static_cast<uint32_t>(b);
}
constexpr uint32_t operator|(uint32_t a, WarningFlag b) noexcept {
    return a | static_cast<uint32_t>(b);
}

enum class PixelFormat : uint8_t {
    RGB24 = 0,
    BGR24,
    RGBA32,
    BGRA32,
    Gray8,
    PlanarYCbCr8,
    NV12 = 6,
    NV21 = 7,
    CMYK32 = 8,
    RGB48 = 9,
    Gray16 = 10
};

enum class UpsampleMode : uint8_t {
    Fancy = 0,
    Box
};

enum class IdctMode : uint8_t {
    ISlow = 0,
    IFast
};

enum class ScaleFactor : uint8_t {
    Scale1_1 = 1,
    Scale1_2 = 2,
    Scale1_4 = 4,
    Scale1_8 = 8
};

enum class ErrorPolicy : uint8_t {
    Strict = 0,
    Permissive
};

enum class BackendId : uint8_t {
    Auto = 0,         // Implemented
    Scalar,           // Implemented
    Sse41,            // Implemented
    Avx2,             // Implemented
    Avx512,           // Implemented
    Neon,             // Implemented
    Sve2,             // Implemented
    Rvv,              // Implemented
    Wasm128,          // Implemented
    VulkanCompute,    // Implemented
    HwVaApi,          // Reserved for future backends
    HwVideoToolbox,   // Implemented
    HwNvJpeg,         // Implemented
    HwAmf,            // Reserved for future backends
    HwOneVpl,         // Reserved for future backends
    CudaCompute       // Implemented
};

enum class BackendTier : uint8_t {
    CpuSimd = 0,
    HwFixedFunction,
    GpuCompute
};

enum class ColorSpace : uint8_t {
    Unknown = 0,
    Grayscale,
    YCbCr,
    Rgb,
    Cmyk,
    Ycck
};

enum class OutputValidity : uint8_t {
    None = 0,
    CompleteRowPrefix,    // Reserved (ABI placeholder)
    TileMask,             // Reserved (ABI placeholder)
    CompleteConcealedFrame,
    CompleteFullFrame
};

struct PublishedOutput {
    OutputValidity validity = OutputValidity::None;
    uint32_t valid_rows = 0;
    uint32_t total_rows = 0;
};

struct Diagnostic {
    uint64_t byte_offset = 0;
    uint8_t bit_offset = 0;
    uint8_t marker = 0;
    uint16_t scan_index = 0;
    uint16_t component_index = 0;
    uint16_t reserved = 0;
    uint32_t mcu_index = 0;
    BackendId backend = BackendId::Scalar;
};

struct DecodeResult {
    ErrorCode code = ErrorCode::Ok;
    uint32_t warnings = 0;
    BackendId actual_backend = BackendId::Scalar;
    PublishedOutput output{};
    Diagnostic diag{};

    constexpr bool ok() const noexcept { return code == ErrorCode::Ok; }
    constexpr bool has_warning(WarningFlag w) const noexcept {
        return (warnings & static_cast<uint32_t>(w)) != 0;
    }
};

struct DecodeLimits {
    uint32_t max_width = 65535;
    uint32_t max_height = 65535;
    uint64_t max_pixels = 256'000'000ULL;
    size_t   max_memory_bytes = 512ULL << 20;
    uint32_t max_scans = 64;
    uint64_t max_metadata_bytes = 64ULL << 20;
    uint64_t max_fill_bytes = 1ULL << 20;
    uint64_t max_block_visits = 64'000'000ULL;
};

struct MemoryPolicy {
    size_t soft_retain_bytes = 8ULL << 20;
    size_t hard_limit_bytes  = 512ULL << 20;
    bool   zero_on_reclaim   = false;
};

struct MemoryFootprint {
    size_t owned_in_use_bytes   = 0;
    size_t owned_retained_bytes = 0;
    size_t peak_owned_bytes     = 0;
    size_t pinned_host_bytes    = 0;
    size_t estimated_device_bytes = 0;
};

struct ScratchRequirement {
    size_t bytes     = 0;
    size_t alignment = 64;
};

struct ComponentInfo {
    uint8_t  id        = 0;
    uint8_t  h_samp    = 1;
    uint8_t  v_samp    = 1;
    uint8_t  qtable_id = 0;
    uint16_t blocks_h  = 0; // Active component blocks horizontally: ceil(comp_w / 8)
    uint16_t blocks_v  = 0; // Active component blocks vertically:   ceil(comp_h / 8)
    uint16_t mcu_blocks_h = 0; // Padded to MCU grid if interleaved
    uint16_t mcu_blocks_v = 0;
    uint32_t comp_width  = 0;
    uint32_t comp_height = 0;
};

// Returns bytes read (1..capacity), 0 on clean EOF, or < 0 on I/O error.
struct StreamReader {
    void* user_ctx = nullptr;
    int64_t (*read_fn)(void* user_ctx, uint8_t* dst, size_t capacity) noexcept = nullptr;
};

struct ImageInfo {
    uint32_t width  = 0;
    uint32_t height = 0;
    uint32_t scaled_width  = 0;
    uint32_t scaled_height = 0;
    uint8_t  num_components = 0;
    uint8_t  precision      = 8;
    uint8_t  max_h_samp     = 1;
    uint8_t  max_v_samp     = 1;
    uint16_t restart_interval = 0;
    uint16_t scan_count     = 0;
    bool     is_progressive = false;
    bool     is_baseline    = true;
    bool     has_adobe_app14 = false;
    uint8_t  adobe_transform = 0;
    ColorSpace color_space   = ColorSpace::Unknown;
    ComponentInfo components[4]{};
    uint8_t exif_orientation = 0; // IFD0 orientation, or zero when unavailable.
    bool is_arithmetic = false;
    bool is_lossless = false;
};

struct ExifInfo {
    bool present = false;
    bool big_endian = false;
    uint8_t orientation = 0;
};

struct MetadataSummary {
    bool has_jfif = false;
    bool has_adobe_app14 = false;
    uint8_t adobe_transform = 0;
    ExifInfo exif{};
    bool has_icc_profile = false;
    uint32_t icc_profile_bytes = 0;
    uint8_t icc_chunk_count = 0;
    bool has_xmp = false;
    uint32_t xmp_bytes = 0;
    bool has_comment = false;
    uint32_t comment_bytes = 0;
};

using MarkerCallback = bool (*)(void*, uint8_t, std::span<const uint8_t>) noexcept;

struct PlaneLayout {
    size_t offset_bytes = 0;
    size_t stride_bytes = 0;
    size_t size_bytes = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct OutputLayout {
    PixelFormat format = PixelFormat::RGB24;
    uint32_t width = 0;
    uint32_t height = 0;
    uint8_t num_planes = 0;
    size_t total_bytes = 0;
    PlaneLayout planes[3]{};
};

struct HostPlane {
    uint8_t* data       = nullptr;
    size_t   size_bytes = 0;
    size_t   stride_bytes = 0;
    uint32_t width      = 0;
    uint32_t height     = 0;
};

struct HostSurface {
    PixelFormat format = PixelFormat::RGB24;
    uint8_t     num_planes = 1;
    HostPlane   planes[3]{};

    static LITEJPEG_API HostSurface from_contiguous(uint8_t* data, size_t size_bytes,
                                                    const OutputLayout& layout) noexcept;
    // Each buffer must cover its active rows, including padding between rows.
    static LITEJPEG_API HostSurface from_planar(uint8_t* y, size_t y_stride, uint8_t* cb, size_t cb_stride,
                                                uint8_t* cr, size_t cr_stride, const ImageInfo& info,
                                                ScaleFactor scale = ScaleFactor::Scale1_1) noexcept;

    static LITEJPEG_API HostSurface from_semi_planar(uint8_t* y, size_t y_stride, uint8_t* uv, size_t uv_stride,
                                                     const ImageInfo& info, ScaleFactor scale = ScaleFactor::Scale1_1,
                                                     bool nv21 = false) noexcept;

    static HostSurface from_packed(uint8_t* data, size_t size_bytes, uint32_t w, uint32_t h,
                                   size_t stride_bytes, PixelFormat fmt) noexcept {
        HostSurface s;
        s.format = fmt;
        s.num_planes = 1;
        s.planes[0] = HostPlane{data, size_bytes, stride_bytes, w, h};
        return s;
    }
};

enum class DeviceHandleType : uint8_t {
    None = 0,         // Implemented
    VulkanBuffer,     // Implemented
    VulkanImage,      // Reserved for future backends
    CudaDevicePtr,    // Implemented
    MetalTexture,     // Reserved for future backends
    D3D12Resource,    // Reserved for future backends
    VaSurface,        // Reserved for future backends
    CvPixelBuffer     // Implemented (macOS VideoToolbox)
};

constexpr const char* to_string(ErrorCode value) noexcept {
    switch (value) {
        case ErrorCode::Ok: return "Ok";
        case ErrorCode::InvalidArgument: return "InvalidArgument";
        case ErrorCode::InvalidHeader: return "InvalidHeader";
        case ErrorCode::InvalidMarker: return "InvalidMarker";
        case ErrorCode::InvalidHuffmanTable: return "InvalidHuffmanTable";
        case ErrorCode::InvalidQuantTable: return "InvalidQuantTable";
        case ErrorCode::UnsupportedFeature: return "UnsupportedFeature";
        case ErrorCode::TruncatedInput: return "TruncatedInput";
        case ErrorCode::NeedMoreInput: return "NeedMoreInput";
        case ErrorCode::CorruptEntropy: return "CorruptEntropy";
        case ErrorCode::LimitExceeded: return "LimitExceeded";
        case ErrorCode::OutOfMemory: return "OutOfMemory";
        case ErrorCode::InsufficientScratch: return "InsufficientScratch";
        case ErrorCode::OutputBufferTooSmall: return "OutputBufferTooSmall";
        case ErrorCode::BackendUnavailable: return "BackendUnavailable";
        case ErrorCode::DeviceLost: return "DeviceLost";
        case ErrorCode::Cancelled: return "Cancelled";
    }
    return "Unknown";
}

constexpr const char* to_string(WarningFlag value) noexcept {
    switch (value) {
        case WarningFlag::None: return "None";
        case WarningFlag::ExtraFillBytes: return "ExtraFillBytes";
        case WarningFlag::TrailingGarbage: return "TrailingGarbage";
        case WarningFlag::MissingEoi: return "MissingEoi";
        case WarningFlag::MissingDhtAnnexK: return "MissingDhtAnnexK";
        case WarningFlag::TruncatedScanConcealed: return "TruncatedScanConcealed";
        case WarningFlag::RestartMarkerMismatch: return "RestartMarkerMismatch";
        case WarningFlag::BackendFallback: return "BackendFallback";
        case WarningFlag::NonStandardDqt16Bit: return "NonStandardDqt16Bit";
        case WarningFlag::PaddingBitsInvalid: return "PaddingBitsInvalid";
    }
    return "Unknown";
}

constexpr const char* to_string(PixelFormat value) noexcept {
    switch (value) {
        case PixelFormat::RGB24: return "RGB24";
        case PixelFormat::BGR24: return "BGR24";
        case PixelFormat::RGBA32: return "RGBA32";
        case PixelFormat::BGRA32: return "BGRA32";
        case PixelFormat::Gray8: return "Gray8";
        case PixelFormat::PlanarYCbCr8: return "PlanarYCbCr8";
        case PixelFormat::NV12: return "NV12";
        case PixelFormat::NV21: return "NV21";
        case PixelFormat::CMYK32: return "CMYK32";
        case PixelFormat::RGB48: return "RGB48";
        case PixelFormat::Gray16: return "Gray16";
    }
    return "Unknown";
}

constexpr const char* to_string(UpsampleMode value) noexcept {
    switch (value) {
        case UpsampleMode::Fancy: return "Fancy";
        case UpsampleMode::Box: return "Box";
    }
    return "Unknown";
}

constexpr const char* to_string(IdctMode value) noexcept {
    switch (value) {
        case IdctMode::ISlow: return "ISlow";
        case IdctMode::IFast: return "IFast";
    }
    return "Unknown";
}

constexpr const char* to_string(ScaleFactor value) noexcept {
    switch (value) {
        case ScaleFactor::Scale1_1: return "Scale1_1";
        case ScaleFactor::Scale1_2: return "Scale1_2";
        case ScaleFactor::Scale1_4: return "Scale1_4";
        case ScaleFactor::Scale1_8: return "Scale1_8";
    }
    return "Unknown";
}

constexpr const char* to_string(ErrorPolicy value) noexcept {
    switch (value) {
        case ErrorPolicy::Strict: return "Strict";
        case ErrorPolicy::Permissive: return "Permissive";
    }
    return "Unknown";
}

constexpr const char* to_string(BackendId value) noexcept {
    switch (value) {
        case BackendId::Auto: return "Auto";
        case BackendId::Scalar: return "Scalar";
        case BackendId::Sse41: return "Sse41";
        case BackendId::Avx2: return "Avx2";
        case BackendId::Avx512: return "Avx512";
        case BackendId::Neon: return "Neon";
        case BackendId::Sve2: return "Sve2";
        case BackendId::Rvv: return "Rvv";
        case BackendId::Wasm128: return "Wasm128";
        case BackendId::VulkanCompute: return "VulkanCompute";
        case BackendId::HwVaApi: return "HwVaApi";
        case BackendId::HwVideoToolbox: return "HwVideoToolbox";
        case BackendId::HwNvJpeg: return "HwNvJpeg";
        case BackendId::HwAmf: return "HwAmf";
        case BackendId::HwOneVpl: return "HwOneVpl";
        case BackendId::CudaCompute: return "CudaCompute";
    }
    return "Unknown";
}

constexpr const char* to_string(BackendTier value) noexcept {
    switch (value) {
        case BackendTier::CpuSimd: return "CpuSimd";
        case BackendTier::HwFixedFunction: return "HwFixedFunction";
        case BackendTier::GpuCompute: return "GpuCompute";
    }
    return "Unknown";
}

constexpr const char* to_string(ColorSpace value) noexcept {
    switch (value) {
        case ColorSpace::Unknown: return "Unknown";
        case ColorSpace::Grayscale: return "Grayscale";
        case ColorSpace::YCbCr: return "YCbCr";
        case ColorSpace::Rgb: return "Rgb";
        case ColorSpace::Cmyk: return "Cmyk";
        case ColorSpace::Ycck: return "Ycck";
    }
    return "Unknown";
}

constexpr const char* to_string(DeviceHandleType value) noexcept {
    switch (value) {
        case DeviceHandleType::None: return "None";
        case DeviceHandleType::VulkanBuffer: return "VulkanBuffer";
        case DeviceHandleType::VulkanImage: return "VulkanImage";
        case DeviceHandleType::CudaDevicePtr: return "CudaDevicePtr";
        case DeviceHandleType::MetalTexture: return "MetalTexture";
        case DeviceHandleType::D3D12Resource: return "D3D12Resource";
        case DeviceHandleType::VaSurface: return "VaSurface";
        case DeviceHandleType::CvPixelBuffer: return "CvPixelBuffer";
    }
    return "Unknown";
}

struct DeviceSurface {
    DeviceHandleType handle_type = DeviceHandleType::None;
    uint64_t handle = 0;
    uint64_t device_id = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t pitch_bytes = 0;
    PixelFormat format = PixelFormat::RGBA32;
    void* completion_fence = nullptr;

    // Use a layout returned by compute_device_layout.
    static LITEJPEG_API DeviceSurface from_cuda(uint64_t dev_ptr, const OutputLayout& layout, uint64_t device_id = 0,
                                                void* completion_fence = nullptr) noexcept;
    static LITEJPEG_API DeviceSurface from_vulkan_buffer(uint64_t vk_buffer, const OutputLayout& layout,
                                                         uint64_t device_id = 0,
                                                         void* completion_fence = nullptr) noexcept;

    static DeviceSurface from_cv_pixel_buffer(void* cv_pixel_buffer, PixelFormat format = PixelFormat::BGRA32,
                                              uint32_t width = 0, uint32_t height = 0) noexcept {
        return {DeviceHandleType::CvPixelBuffer,
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cv_pixel_buffer)),
                0u, width, height, 0u, format, nullptr};
    }
};

struct DeviceBufferView {
    DeviceHandleType handle_type = DeviceHandleType::None;
    uint64_t handle = 0;
    uint64_t device_id = 0;
    size_t   size_bytes = 0;

    static DeviceBufferView from_cuda(uint64_t dev_ptr, size_t size_bytes, uint64_t device_id = 0) noexcept {
        return {DeviceHandleType::CudaDevicePtr, dev_ptr, device_id, size_bytes};
    }
};

enum class OutputKind : uint8_t {
    Host = 0,
    Device
};

struct OutputSurface {
    OutputKind kind = OutputKind::Host;
    HostSurface host{};
    DeviceSurface device{};

    static constexpr OutputSurface from_host(const HostSurface& surface) noexcept {
        return {OutputKind::Host, surface, {}};
    }
    static constexpr OutputSurface from_device(const DeviceSurface& surface) noexcept {
        return {OutputKind::Device, {}, surface};
    }
};

struct DecodeRegion {
    uint32_t x = 0, y = 0, width = 0, height = 0;
    constexpr bool empty() const noexcept { return width == 0 && height == 0; }
};

struct DecodeOptions {
    PixelFormat  format = PixelFormat::RGB24;
    UpsampleMode upsample = UpsampleMode::Fancy;
    IdctMode     idct = IdctMode::ISlow;
    ScaleFactor  scale = ScaleFactor::Scale1_1;
    ErrorPolicy  error_policy = ErrorPolicy::Strict;
    BackendId    force_backend = BackendId::Auto;
    DecodeLimits limits{};
    bool         allow_annex_k_default_dht = false;
    bool         use_non_temporal_stores = false;
    bool         strict_bit_exact_mode = true;

    // Rectangle in scaled output coordinates. Four zeroes select the whole image.
    DecodeRegion region{};
    // Decode workers may poll concurrently. Keep the flag and context alive through decode.
    const std::atomic<bool>* cancel_flag = nullptr;
    bool (*cancel_callback)(void*) noexcept = nullptr;
    void* cancel_ctx = nullptr;
    bool auto_orient = false;

    bool is_cancelled() const noexcept {
        return (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) ||
               (cancel_callback && cancel_callback(cancel_ctx));
    }
    static constexpr DecodeOptions bit_exact_rgb(UpsampleMode u = UpsampleMode::Fancy) noexcept {
        return DecodeOptions{}.with_upsample(u);
    }
    static constexpr DecodeOptions bit_exact_rgba(UpsampleMode u = UpsampleMode::Fancy) noexcept {
        return bit_exact_rgb(u).with_format(PixelFormat::RGBA32);
    }
    static constexpr DecodeOptions fast_planar_yuv() noexcept {
        return DecodeOptions{}.with_format(PixelFormat::PlanarYCbCr8).with_upsample(UpsampleMode::Box);
    }
    static constexpr DecodeOptions fast_nv12(bool nv21 = false) noexcept {
        return fast_planar_yuv().with_format(nv21 ? PixelFormat::NV21 : PixelFormat::NV12);
    }
    static constexpr DecodeOptions fast_preview(ScaleFactor s = ScaleFactor::Scale1_2,
                                               PixelFormat fmt = PixelFormat::RGB24) noexcept {
        return DecodeOptions{}.with_scale(s).with_format(fmt).with_upsample(UpsampleMode::Box);
    }
    static constexpr DecodeOptions gpu_max_throughput(PixelFormat fmt = PixelFormat::RGB24) noexcept {
        return DecodeOptions{}.with_format(fmt).with_strict_bit_exact(false);
    }

    [[nodiscard]] constexpr DecodeOptions with_format(PixelFormat value) const noexcept {
        auto options = *this;
        options.format = value;
        return options;
    }
    [[nodiscard]] constexpr DecodeOptions with_upsample(UpsampleMode value) const noexcept {
        auto options = *this;
        options.upsample = value;
        return options;
    }
    [[nodiscard]] constexpr DecodeOptions with_scale(ScaleFactor value) const noexcept {
        auto options = *this;
        options.scale = value;
        return options;
    }
    [[nodiscard]] constexpr DecodeOptions with_idct(IdctMode value) const noexcept {
        auto options = *this;
        options.idct = value;
        return options;
    }
    [[nodiscard]] constexpr DecodeOptions with_error_policy(ErrorPolicy value) const noexcept {
        auto options = *this;
        options.error_policy = value;
        return options;
    }
    [[nodiscard]] constexpr DecodeOptions with_backend(BackendId value) const noexcept {
        auto options = *this;
        options.force_backend = value;
        return options;
    }
    [[nodiscard]] constexpr DecodeOptions with_strict_bit_exact(bool value) const noexcept {
        auto options = *this;
        options.strict_bit_exact_mode = value;
        return options;
    }
    [[nodiscard]] constexpr DecodeOptions with_non_temporal(bool value) const noexcept {
        auto options = *this;
        options.use_non_temporal_stores = value;
        return options;
    }
    [[nodiscard]] constexpr DecodeOptions with_annex_k_default_dht(bool value) const noexcept {
        auto options = *this;
        options.allow_annex_k_default_dht = value;
        return options;
    }
    [[nodiscard]] constexpr DecodeOptions with_limits(DecodeLimits value) const noexcept {
        auto options = *this;
        options.limits = value;
        return options;
    }
    [[nodiscard]] constexpr DecodeOptions with_region(DecodeRegion value) const noexcept {
        auto options = *this;
        options.region = value;
        return options;
    }
    [[nodiscard]] constexpr DecodeOptions with_cancel_flag(const std::atomic<bool>* flag) const noexcept {
        auto options = *this;
        options.cancel_flag = flag;
        return options;
    }
    [[nodiscard]] constexpr DecodeOptions with_cancel_callback(bool (*cb)(void*) noexcept,
                                                               void* ctx = nullptr) const noexcept {
        auto options = *this;
        options.cancel_callback = cb;
        options.cancel_ctx = ctx;
        return options;
    }
    [[nodiscard]] constexpr DecodeOptions with_auto_orient(bool value) const noexcept {
        auto options = *this;
        options.auto_orient = value;
        return options;
    }
};

constexpr bool is_semi_planar(PixelFormat format) noexcept {
    return format == PixelFormat::NV12 || format == PixelFormat::NV21;
}

constexpr uint8_t pixel_format_plane_count(PixelFormat format) noexcept {
    return format == PixelFormat::PlanarYCbCr8 ? 3u : is_semi_planar(format) ? 2u : 1u;
}

constexpr uint32_t pixel_format_sample_bytes(PixelFormat format) noexcept {
    switch (format) {
        case PixelFormat::RGB24:
        case PixelFormat::BGR24: return 3u;
        case PixelFormat::BGRA32:
        case PixelFormat::CMYK32:
        case PixelFormat::RGBA32: return 4u;
        case PixelFormat::RGB48:  return 6u;
        case PixelFormat::Gray16: return 2u;
        case PixelFormat::Gray8:
        case PixelFormat::NV12:
        case PixelFormat::NV21:
        case PixelFormat::PlanarYCbCr8: return 1u;
    }
    return 0u;
}

namespace layout_detail {

constexpr uint64_t ceil_div(uint64_t value, uint32_t divisor) noexcept {
    return value / divisor + (value % divisor != 0);
}

constexpr bool semi_planar(PixelFormat format) noexcept {
    return is_semi_planar(format);
}

constexpr uint8_t plane_count(PixelFormat format) noexcept {
    return pixel_format_plane_count(format);
}

constexpr uint32_t sample_bytes(PixelFormat format) noexcept {
    return pixel_format_sample_bytes(format);
}

// The CPU scales each component's IDCT independently. For example, half-scale
// 4:2:0 retains the original chroma samples and uses a 4x4 luma IDCT.
inline uint32_t component_extent(uint32_t dim, uint8_t samp, uint8_t max_samp,
                                 uint32_t dct_size) noexcept {
    const auto samples = ceil_div(uint64_t{dim} * samp, max_samp);
    return static_cast<uint32_t>(ceil_div(samples * dct_size, 8u));
}

} // namespace layout_detail

// A zero plane count indicates invalid geometry or a size that cannot be represented.
LITEJPEG_API OutputLayout compute_output_layout(const ImageInfo& info, const DecodeOptions& opt = {},
                                                size_t row_alignment = 1) noexcept;

LITEJPEG_API OutputLayout compute_device_layout(const ImageInfo& info, const DecodeOptions& opt = {},
                                                uint32_t y_pitch_bytes = 0) noexcept;

struct CoeffPlane {
    int16_t* data = nullptr;
    size_t   capacity_blocks = 0; // number of 64-int16 blocks
    uint16_t blocks_h = 0;
    uint16_t blocks_v = 0;
};

struct CoeffOutput {
    uint8_t    num_planes = 0;
    CoeffPlane planes[4]{};
};

struct DecodeProfileStats {
    uint64_t blocks_total   = 0;
    uint64_t blocks_dc_only = 0;
    uint64_t blocks_4x4     = 0;
    uint64_t ac_lookups     = 0;
    uint64_t ac_pair_hits   = 0;
};

} // namespace litejpeg
