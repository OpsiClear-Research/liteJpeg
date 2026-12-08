// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "litejpeg/nvjpeg_backend.hpp"

#include "backends/common/cuda_driver_api.hpp"

#if defined(LITEJPEG_ENABLE_NVJPEG) && defined(LITEJPEG_CUDA_DYNAMIC)
#include "platform/compiler.hpp"
#include "platform/dynlib.hpp"
#include "platform/fast_copy.hpp"
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable: 4324) // QuantTableData deliberately aligns its coefficient array to 64 bytes.
#endif
#include "core/parser.hpp"
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif
#include "litejpeg/litejpeg.hpp"

#include <algorithm>
#include <climits>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <utility>
#endif

namespace litejpeg {
namespace {

DecodeResult result_for(ErrorCode code, uint32_t height = 0) noexcept {
    DecodeResult result{};
    result.code = code;
    result.actual_backend = BackendId::HwNvJpeg;
    result.diag.backend = BackendId::HwNvJpeg;
    if (code == ErrorCode::Ok) {
        result.output = {OutputValidity::CompleteFullFrame, height, height};
    }
    return result;
}

#if defined(LITEJPEG_ENABLE_NVJPEG) && defined(LITEJPEG_CUDA_DYNAMIC)
// CUDA Toolkit 13.0, Win64 and Linux LP64 C ABI. Handles are opaque.
using nvjpegStatus_t = int32_t;
using nvjpegChromaSubsampling_t = int32_t;
using nvjpegOutputFormat_t = int32_t;
using nvjpegBackend_t = int32_t;
using cudaError_t = int32_t;
using cudaMemcpyKind = int32_t;

enum : nvjpegStatus_t {
    NVJPEG_STATUS_SUCCESS = 0, NVJPEG_STATUS_NOT_INITIALIZED = 1,
    NVJPEG_STATUS_INVALID_PARAMETER = 2, NVJPEG_STATUS_BAD_JPEG = 3,
    NVJPEG_STATUS_JPEG_NOT_SUPPORTED = 4, NVJPEG_STATUS_ALLOCATOR_FAILURE = 5,
    NVJPEG_STATUS_ARCH_MISMATCH = 7, NVJPEG_STATUS_IMPLEMENTATION_NOT_SUPPORTED = 9,
    NVJPEG_STATUS_INCOMPLETE_BITSTREAM = 10
};
enum : nvjpegChromaSubsampling_t {
    NVJPEG_CSS_444 = 0, NVJPEG_CSS_422 = 1, NVJPEG_CSS_420 = 2, NVJPEG_CSS_440 = 3,
    NVJPEG_CSS_411 = 4, NVJPEG_CSS_410 = 5, NVJPEG_CSS_GRAY = 6, NVJPEG_CSS_410V = 7,
    NVJPEG_CSS_UNKNOWN = -1
};
enum : nvjpegOutputFormat_t {
    NVJPEG_OUTPUT_YUV = 1, NVJPEG_OUTPUT_Y = 2, NVJPEG_OUTPUT_RGBI = 5, NVJPEG_OUTPUT_BGRI = 6
};
using nvjpegScaleFactor_t = int32_t;
enum : nvjpegScaleFactor_t {
    NVJPEG_SCALE_NONE = 0, NVJPEG_SCALE_1_BY_2 = 1, NVJPEG_SCALE_1_BY_4 = 2, NVJPEG_SCALE_1_BY_8 = 3
};
enum : nvjpegBackend_t {
    NVJPEG_BACKEND_DEFAULT = 0, NVJPEG_BACKEND_HYBRID = 1,
    NVJPEG_BACKEND_GPU_HYBRID = 2, NVJPEG_BACKEND_HARDWARE = 3
};
enum : cudaError_t { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
enum : cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
constexpr unsigned int cudaStreamNonBlocking = 1u, cudaHostAllocDefault = 0u;
constexpr unsigned int cudaDeviceScheduleBlockingSync = 0x04u;
constexpr unsigned int cudaEventBlockingSync = 0x01u, cudaEventDisableTiming = 0x02u;

struct NvJpegImage {
    unsigned char* channel[4];
    size_t pitch[4];
};
static_assert(sizeof(int) == 4 && sizeof(size_t) == 8 && sizeof(void*) == 8);
static_assert(sizeof(NvJpegImage) == 64 && alignof(NvJpegImage) == 8 && offsetof(NvJpegImage, pitch) == 32);

struct Api {
    detail::cuda::CudaPointerApi driver;
    detail::DynLib cuda, jpeg; // Unload nvJPEG before the CUDA runtime and driver.
    nvjpegStatus_t (*nvjpegCreateEx)(nvjpegBackend_t, void*, void*, unsigned int, void**) = nullptr;
    nvjpegStatus_t (*nvjpegDestroy)(void*) = nullptr;
    nvjpegStatus_t (*nvjpegGetHardwareDecoderInfo)(void*, unsigned int*, unsigned int*) = nullptr;
    nvjpegStatus_t (*nvjpegJpegStateCreate)(void*, void**) = nullptr;
    nvjpegStatus_t (*nvjpegJpegStateDestroy)(void*) = nullptr;
    nvjpegStatus_t (*nvjpegDecode)(void*, void*, const unsigned char*, size_t, nvjpegOutputFormat_t,
                                   NvJpegImage*, void*) = nullptr;
    nvjpegStatus_t (*nvjpegDecodeBatchedInitialize)(void*, void*, int, int, nvjpegOutputFormat_t) = nullptr;
    nvjpegStatus_t (*nvjpegDecodeBatchedPreAllocate)(void*, void*, int, int, int, nvjpegChromaSubsampling_t,
                                                     nvjpegOutputFormat_t) = nullptr;
    nvjpegStatus_t (*nvjpegDecodeBatched)(void*, void*, const unsigned char* const*, const size_t*,
                                          NvJpegImage*, void*) = nullptr;
    nvjpegStatus_t (*nvjpegDecodeBatchedSupportedEx)(void*, void*, void*, int*) = nullptr;
    nvjpegStatus_t (*nvjpegDecodeBatchedEx)(void*, void*, const unsigned char* const*, const size_t*,
                                            NvJpegImage*, void**, void*) = nullptr;
    // Optional decoupled v2 API for hardware downscaling, ROI crop, and hybrid fallback.
    nvjpegStatus_t (*nvjpegDecodeParamsCreate)(void*, void**) = nullptr;
    nvjpegStatus_t (*nvjpegDecodeParamsDestroy)(void*) = nullptr;
    nvjpegStatus_t (*nvjpegDecodeParamsSetOutputFormat)(void*, nvjpegOutputFormat_t) = nullptr;
    nvjpegStatus_t (*nvjpegDecodeParamsSetROI)(void*, int, int, int, int) = nullptr;
    nvjpegStatus_t (*nvjpegDecodeParamsSetScaleFactor)(void*, nvjpegScaleFactor_t) = nullptr;
    nvjpegStatus_t (*nvjpegDecodeParamsSetAllowCMYK)(void*, int) = nullptr;
    nvjpegStatus_t (*nvjpegJpegStreamCreate)(void*, void**) = nullptr;
    nvjpegStatus_t (*nvjpegJpegStreamDestroy)(void*) = nullptr;
    nvjpegStatus_t (*nvjpegJpegStreamParse)(void*, const unsigned char*, size_t, int, int, void*) = nullptr;
    nvjpegStatus_t (*nvjpegDecoderCreate)(void*, nvjpegBackend_t, void**) = nullptr;
    nvjpegStatus_t (*nvjpegDecoderDestroy)(void*) = nullptr;
    nvjpegStatus_t (*nvjpegDecoderStateCreate)(void*, void*, void**) = nullptr;
    nvjpegStatus_t (*nvjpegDecoderJpegSupported)(void*, void*, void*, int*) = nullptr;
    nvjpegStatus_t (*nvjpegDecodeJpeg)(void*, void*, void*, void*, NvJpegImage*, void*, void*) = nullptr;
    nvjpegStatus_t (*nvjpegBufferPinnedCreate)(void*, void*, void**) = nullptr;
    nvjpegStatus_t (*nvjpegBufferPinnedDestroy)(void*) = nullptr;
    nvjpegStatus_t (*nvjpegBufferDeviceCreate)(void*, void*, void**) = nullptr;
    nvjpegStatus_t (*nvjpegBufferDeviceDestroy)(void*) = nullptr;
    nvjpegStatus_t (*nvjpegStateAttachPinnedBuffer)(void*, void*) = nullptr;
    nvjpegStatus_t (*nvjpegStateAttachDeviceBuffer)(void*, void*) = nullptr;
    cudaError_t (*cudaGetDeviceCount)(int*) = nullptr;
    cudaError_t (*cudaSetDevice)(int) = nullptr;
    cudaError_t (*cudaSetDeviceFlags)(unsigned int) = nullptr;
    cudaError_t (*cudaStreamCreateWithFlags)(void**, unsigned int) = nullptr;
    cudaError_t (*cudaStreamDestroy)(void*) = nullptr;
    cudaError_t (*cudaStreamSynchronize)(void*) = nullptr;
    cudaError_t (*cudaStreamWaitEvent)(void*, void*, unsigned int) = nullptr;
    cudaError_t (*cudaEventCreateWithFlags)(void**, unsigned int) = nullptr;
    cudaError_t (*cudaEventDestroy)(void*) = nullptr;
    cudaError_t (*cudaEventRecord)(void*, void*) = nullptr;
    cudaError_t (*cudaEventSynchronize)(void*) = nullptr;
    cudaError_t (*cudaMalloc)(void**, size_t) = nullptr;
    cudaError_t (*cudaFree)(void*) = nullptr;
    cudaError_t (*cudaHostAlloc)(void**, size_t, unsigned int) = nullptr;
    cudaError_t (*cudaFreeHost)(void*) = nullptr;
    cudaError_t (*cudaMemcpyAsync)(void*, const void*, size_t, cudaMemcpyKind, void*) = nullptr;
    cudaError_t (*cudaMemcpy2DAsync)(void*, size_t, const void*, size_t, size_t, size_t,
                                     cudaMemcpyKind, void*) = nullptr;

    bool load(const char* cuda_path, const char* jpeg_path) noexcept {
        if (!cuda.open(cuda_path) || !jpeg.open(jpeg_path)) return false;
#define LJ_BIND(lib, symbol) lib.bind(symbol, #symbol)
        LJ_BIND(jpeg, nvjpegGetHardwareDecoderInfo);
        LJ_BIND(jpeg, nvjpegDecodeBatchedPreAllocate);
        LJ_BIND(jpeg, nvjpegDecodeBatchedSupportedEx);
        LJ_BIND(jpeg, nvjpegDecodeBatchedEx);
        LJ_BIND(jpeg, nvjpegDecodeParamsCreate);
        LJ_BIND(jpeg, nvjpegDecodeParamsDestroy);
        LJ_BIND(jpeg, nvjpegDecodeParamsSetOutputFormat);
        LJ_BIND(jpeg, nvjpegDecodeParamsSetROI);
        LJ_BIND(jpeg, nvjpegDecodeParamsSetScaleFactor);
        LJ_BIND(jpeg, nvjpegDecodeParamsSetAllowCMYK);
        LJ_BIND(jpeg, nvjpegJpegStreamCreate);
        LJ_BIND(jpeg, nvjpegJpegStreamDestroy);
        LJ_BIND(jpeg, nvjpegJpegStreamParse);
        LJ_BIND(jpeg, nvjpegDecoderCreate);
        LJ_BIND(jpeg, nvjpegDecoderDestroy);
        LJ_BIND(jpeg, nvjpegDecoderStateCreate);
        LJ_BIND(jpeg, nvjpegDecoderJpegSupported);
        LJ_BIND(jpeg, nvjpegDecodeJpeg);
        LJ_BIND(jpeg, nvjpegBufferPinnedCreate);
        LJ_BIND(jpeg, nvjpegBufferPinnedDestroy);
        LJ_BIND(jpeg, nvjpegBufferDeviceCreate);
        LJ_BIND(jpeg, nvjpegBufferDeviceDestroy);
        LJ_BIND(jpeg, nvjpegStateAttachPinnedBuffer);
        LJ_BIND(jpeg, nvjpegStateAttachDeviceBuffer);
        LJ_BIND(cuda, cudaSetDeviceFlags);
        LJ_BIND(cuda, cudaStreamWaitEvent);
        (void)driver.open(); // External pinned allocations are an optional fast path.
        return LJ_BIND(jpeg, nvjpegCreateEx) && LJ_BIND(jpeg, nvjpegDestroy) &&
               LJ_BIND(jpeg, nvjpegJpegStateCreate) && LJ_BIND(jpeg, nvjpegJpegStateDestroy) &&
               LJ_BIND(jpeg, nvjpegDecode) &&
               LJ_BIND(jpeg, nvjpegDecodeBatchedInitialize) && LJ_BIND(jpeg, nvjpegDecodeBatched) &&
               LJ_BIND(cuda, cudaGetDeviceCount) && LJ_BIND(cuda, cudaSetDevice) &&
               LJ_BIND(cuda, cudaStreamCreateWithFlags) && LJ_BIND(cuda, cudaStreamDestroy) &&
               LJ_BIND(cuda, cudaEventCreateWithFlags) && LJ_BIND(cuda, cudaEventDestroy) &&
               LJ_BIND(cuda, cudaEventRecord) && LJ_BIND(cuda, cudaEventSynchronize) &&
               LJ_BIND(cuda, cudaStreamSynchronize) && LJ_BIND(cuda, cudaMalloc) && LJ_BIND(cuda, cudaFree) &&
               LJ_BIND(cuda, cudaHostAlloc) && LJ_BIND(cuda, cudaFreeHost) &&
               LJ_BIND(cuda, cudaMemcpyAsync) && LJ_BIND(cuda, cudaMemcpy2DAsync);
#undef LJ_BIND
    }

    bool has_v2_api() const noexcept {
        return nvjpegDecodeParamsCreate && nvjpegDecodeParamsDestroy && nvjpegDecodeParamsSetOutputFormat &&
               nvjpegDecodeParamsSetROI && nvjpegDecodeParamsSetScaleFactor &&
               nvjpegJpegStreamCreate && nvjpegJpegStreamDestroy && nvjpegJpegStreamParse &&
               nvjpegDecoderCreate && nvjpegDecoderDestroy && nvjpegDecoderStateCreate &&
               nvjpegDecoderJpegSupported && nvjpegDecodeJpeg &&
               nvjpegBufferPinnedCreate && nvjpegBufferPinnedDestroy &&
               nvjpegBufferDeviceCreate && nvjpegBufferDeviceDestroy &&
               nvjpegStateAttachPinnedBuffer && nvjpegStateAttachDeviceBuffer;
    }
};

nvjpegOutputFormat_t output_format(PixelFormat format) noexcept {
    switch (format) {
        case PixelFormat::Gray8: return NVJPEG_OUTPUT_Y;
        case PixelFormat::RGB24: return NVJPEG_OUTPUT_RGBI;
        case PixelFormat::BGR24: return NVJPEG_OUTPUT_BGRI;
        case PixelFormat::PlanarYCbCr8: return NVJPEG_OUTPUT_YUV;
        case PixelFormat::RGBA32:
        case PixelFormat::NV12: case PixelFormat::NV21:
        case PixelFormat::CMYK32: case PixelFormat::BGRA32:
        case PixelFormat::RGB48: case PixelFormat::Gray16: return -1;
    }
    return -1;
}

nvjpegScaleFactor_t scale_factor_for(ScaleFactor scale) noexcept {
    switch (scale) {
        case ScaleFactor::Scale1_2: return NVJPEG_SCALE_1_BY_2;
        case ScaleFactor::Scale1_4: return NVJPEG_SCALE_1_BY_4;
        case ScaleFactor::Scale1_8: return NVJPEG_SCALE_1_BY_8;
        case ScaleFactor::Scale1_1: return NVJPEG_SCALE_NONE;
    }
    return NVJPEG_SCALE_NONE;
}

bool hw_css_supported(const ImageInfo& info) noexcept {
    if (info.num_components == 1u) return true;
    if (info.num_components != 3u) return false;
    for (unsigned int i = 0; i < 3; ++i) {
        if (info.components[i].h_samp == 4 || info.components[i].v_samp == 4) return false;
    }
    return true;
}

bool needs_hybrid_path(const NvJpegRuntimeInfo& runtime, const ImageInfo& info, const DecodeOptions& opt) noexcept {
    if (!runtime.hw_engine_active) return false;
    return !info.is_baseline || info.is_progressive || info.scan_count > 1u ||
           !hw_css_supported(info) || !opt.region.empty();
}

bool eligible(const NvJpegRuntimeInfo& runtime, bool has_v2, bool has_cmyk_v2, bool has_hybrid_fallback,
              const ImageInfo& info, const DecodeOptions& opt, OutputKind kind) noexcept {
    if (!runtime.available || (kind != OutputKind::Host && kind != OutputKind::Device) ||
        (opt.force_backend != BackendId::HwNvJpeg && opt.force_backend != BackendId::Auto) ||
        (opt.strict_bit_exact_mode && opt.force_backend == BackendId::Auto && kind == OutputKind::Host) ||
        opt.cancel_flag || opt.cancel_callback || opt.idct != IdctMode::ISlow ||
        (opt.auto_orient && info.exif_orientation >= 2u) ||
        info.is_arithmetic || info.is_lossless ||
        output_format(opt.format) < 0 || info.precision != 8) return false;
    const bool has_roi = !opt.region.empty() || opt.region.x != 0u || opt.region.y != 0u;
    if (has_roi && opt.scale != ScaleFactor::Scale1_1) return false;
    if (opt.scale != ScaleFactor::Scale1_1) {
        if (opt.scale != ScaleFactor::Scale1_2 && opt.scale != ScaleFactor::Scale1_4 &&
            opt.scale != ScaleFactor::Scale1_8) return false;
        if (!runtime.hw_engine_active || !has_v2 || opt.format == PixelFormat::PlanarYCbCr8) return false;
    }
    if (has_roi) {
        if (!has_v2 || opt.format == PixelFormat::PlanarYCbCr8) return false;
        if (compute_output_layout(info, opt).num_planes != 1u) return false;
    }
    const bool ycbcr = info.num_components == 3 && info.color_space == ColorSpace::YCbCr;
    const bool gray = info.num_components == 1 && info.color_space == ColorSpace::Grayscale;
    const bool cmyk = info.num_components == 4 && info.color_space == ColorSpace::Cmyk && info.has_adobe_app14;
    if (cmyk) {
        if (!has_cmyk_v2 || opt.scale != ScaleFactor::Scale1_1 || opt.format == PixelFormat::PlanarYCbCr8)
            return false;
        if (runtime.hw_engine_active && !has_hybrid_fallback) return false;
    } else if (!ycbcr && !gray) {
        return false;
    }
    if (opt.format == PixelFormat::PlanarYCbCr8) {
        if (!ycbcr) return false;
        // DeviceSurface has one shared chroma pitch and height.
        if (kind == OutputKind::Device && (info.components[1].comp_width != info.components[2].comp_width ||
            info.components[1].comp_height != info.components[2].comp_height)) return false;
    }
    if (runtime.hw_engine_active && !has_hybrid_fallback) {
        if (!info.is_baseline || info.is_progressive || info.scan_count > 1u || !hw_css_supported(info)) return false;
    } else if (runtime.hw_engine_active && opt.scale != ScaleFactor::Scale1_1) {
        // Hardware-only IDCT scaling cannot run on GPU_HYBRID fallback frames.
        if (!info.is_baseline || info.is_progressive || info.scan_count > 1u || !hw_css_supported(info)) return false;
    }
    return true;
}

ErrorCode jpeg_error(nvjpegStatus_t status, ErrorCode bitstream_error) noexcept {
    switch (status) {
        case NVJPEG_STATUS_SUCCESS: return ErrorCode::Ok;
        case NVJPEG_STATUS_INVALID_PARAMETER:
        case NVJPEG_STATUS_BAD_JPEG:
        case NVJPEG_STATUS_INCOMPLETE_BITSTREAM: return bitstream_error;
        case NVJPEG_STATUS_JPEG_NOT_SUPPORTED:
        case NVJPEG_STATUS_IMPLEMENTATION_NOT_SUPPORTED: return ErrorCode::UnsupportedFeature;
        case NVJPEG_STATUS_ALLOCATOR_FAILURE: return ErrorCode::OutOfMemory;
        default: return ErrorCode::BackendUnavailable;
    }
}

ErrorCode cuda_error(cudaError_t status) noexcept {
    if (status == cudaSuccess) return ErrorCode::Ok;
    return status == cudaErrorMemoryAllocation ? ErrorCode::OutOfMemory : ErrorCode::DeviceLost;
}

struct Frame {
    int width = 0, height = 0;
    int src_width = 0, src_height = 0;
    nvjpegChromaSubsampling_t css = NVJPEG_CSS_UNKNOWN;
    uint8_t num_planes = 1, bytes_per_pixel = 1;
    uint32_t plane_w[3]{}, plane_h[3]{};
    size_t dev_offset[3]{}, host_offset[3]{};
    size_t total_host_bytes = 0, total_dev_bytes = 0;
    HostPlane* host_planes[3]{};
    bool direct_pinned = false;
    DecodeResult* result = nullptr;
    ErrorCode item_err = ErrorCode::Ok;
    bool requires_hybrid = false;
    bool is_cmyk = false;
    DecodeOptions opt{};

    void set_geometry(const ImageInfo& info, const DecodeOptions& options) noexcept {
        const auto layout = compute_output_layout(info, options);
        const bool planar = options.format == PixelFormat::PlanarYCbCr8;
        num_planes = planar ? 3 : 1;
        bytes_per_pixel = options.format == PixelFormat::RGB24 || options.format == PixelFormat::BGR24 ? 3 : 1;
        for (uint8_t c = 0; c < num_planes; ++c) {
            plane_w[c] = planar ? info.components[c].comp_width : layout.width;
            plane_h[c] = planar ? info.components[c].comp_height : layout.height;
        }
    }

    size_t row_bytes(uint8_t c) const noexcept { return static_cast<size_t>(plane_w[c]) * bytes_per_pixel; }

    // Offsets are relative to this frame until stage() assigns its place in the batch.
    bool layout_staging(size_t alignment, NvJpegImage& image) noexcept {
        total_host_bytes = 0;
        total_dev_bytes = 0;
        for (uint8_t c = 0; c < num_planes; ++c) {
            const size_t row = row_bytes(c);
            host_offset[c] = total_host_bytes;
            dev_offset[c] = total_dev_bytes;
            size_t plane_bytes = 0;
            if (!detail::checked_mul_size(row, plane_h[c], plane_bytes) ||
                !detail::checked_add_size(total_host_bytes, plane_bytes, total_host_bytes) ||
                !detail::align_up_size(row, alignment, image.pitch[c]) ||
                !detail::checked_mul_size(image.pitch[c], plane_h[c], plane_bytes) ||
                !detail::checked_add_size(total_dev_bytes, plane_bytes, total_dev_bytes)) return false;
        }
        return true;
    }
};

void publish_host(const Frame& frame, const unsigned char* pinned, bool use_nt) noexcept {
    for (uint8_t c = 0; c < frame.num_planes; ++c) {
        HostPlane& plane = *frame.host_planes[c];
        plane.width = frame.plane_w[c];
        plane.height = frame.plane_h[c];
        if (frame.direct_pinned) continue;
        const size_t row = frame.row_bytes(c);
        const size_t stride = plane.stride_bytes ? plane.stride_bytes : row;
        const auto* source = pinned + frame.host_offset[c];
        detail::copy_rows_streaming(plane.data, stride, source, row, row, plane.height, use_nt);
    }
}

struct BatchBuffers {
    size_t capacity = 0;
    std::unique_ptr<const unsigned char*[]> ptrs;
    std::unique_ptr<size_t[]> lengths;
    std::unique_ptr<NvJpegImage[]> images;
    std::unique_ptr<Frame[]> frames;

    bool reserve(size_t n) noexcept {
        if (n <= capacity) return true;
        BatchBuffers next;
        next.ptrs.reset(new (std::nothrow) const unsigned char*[n]);
        next.lengths.reset(new (std::nothrow) size_t[n]);
        next.images.reset(new (std::nothrow) NvJpegImage[n]);
        next.frames.reset(new (std::nothrow) Frame[n]);
        if (!next.ptrs || !next.lengths || !next.images || !next.frames) return false;
        next.capacity = n;
        *this = std::move(next);
        return true;
    }
};

struct BatchInput {
    std::span<const uint8_t> src;
    const DecodeOptions& opt;
    HostSurface* host;
    DeviceSurface* device;
    ImageInfo* info;
    DecodeResult& result;

    PixelFormat destination_format() const noexcept { return host ? host->format : device->format; }
};

// These are the options consumed by the stack-only header probe.
bool same_header_options(const DecodeOptions& a, const DecodeOptions& b) noexcept {
    return a.scale == b.scale && a.idct == b.idct &&
           a.limits.max_width == b.limits.max_width && a.limits.max_height == b.limits.max_height &&
           a.limits.max_pixels == b.limits.max_pixels && a.limits.max_fill_bytes == b.limits.max_fill_bytes &&
           a.limits.max_metadata_bytes == b.limits.max_metadata_bytes;
}

uint8_t first_sos_num_components(std::span<const uint8_t> src,
                                 std::span<const uint8_t>* sof = nullptr) noexcept {
    if (src.size() < 4 || src[0] != 0xff || src[1] != 0xd8) return 0;
    size_t pos = 2;
    while (pos < src.size()) {
        if (src[pos] != 0xff) return 0;
        do { ++pos; } while (pos < src.size() && src[pos] == 0xff);
        if (pos == src.size()) return 0;
        const uint8_t marker = src[pos++];
        if (marker == 0x00 || marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
        if (marker == 0xd9 || src.size() - pos < 2) return 0;
        const size_t len = detail::load_u16_be(src.data() + pos);
        if (len < 2 || len > src.size() - pos) return 0;
        if (sof && marker >= 0xc0 && marker <= 0xcf && marker != 0xc4 && marker != 0xc8 && marker != 0xcc) {
            if (!sof->empty()) {
                *sof = {};
                return 0;
            }
            *sof = src.subspan(pos + 2, len - 2);
        }
        if (marker == 0xda) return len >= 3 ? src[pos + 2] : 0;
        pos += len;
    }
    return 0;
}

// A direct decode_surface caller supplies its own ImageInfo. Check it against the SOF
// from the same marker walk before handing nvJPEG buffers sized from that geometry.
bool matches_surface_geometry(std::span<const uint8_t> sof, const ImageInfo& info, PixelFormat format) noexcept {
    if (sof.size() < 6 || sof[5] != info.num_components || sof.size() != 6u + 3u * sof[5] ||
        detail::load_u16_be(sof.data() + 1) != info.height ||
        detail::load_u16_be(sof.data() + 3) != info.width) return false;
    uint32_t max_h = 0, max_v = 0;
    for (uint8_t c = 0; c < info.num_components; ++c) {
        const uint8_t hv = sof[7u + 3u * c];
        const auto& comp = info.components[c];
        if (!comp.h_samp || !comp.v_samp || comp.h_samp != (hv >> 4) || comp.v_samp != (hv & 15u)) return false;
        max_h = std::max<uint32_t>(max_h, comp.h_samp);
        max_v = std::max<uint32_t>(max_v, comp.v_samp);
    }
    if (format == PixelFormat::PlanarYCbCr8) {
        for (uint8_t c = 0; c < info.num_components; ++c) {
            const auto& comp = info.components[c];
            if (comp.comp_width != detail::ceil_div_u32(info.width * comp.h_samp, max_h) ||
                comp.comp_height != detail::ceil_div_u32(info.height * comp.v_samp, max_v)) return false;
        }
    }
    return true;
}

nvjpegChromaSubsampling_t chroma_subsampling(const ImageInfo& info) noexcept {
    if (info.num_components == 1) return NVJPEG_CSS_GRAY;
    if (info.num_components != 3) return NVJPEG_CSS_UNKNOWN;
    const auto& y = info.components[0];
    const auto& cb = info.components[1];
    const auto& cr = info.components[2];
    if (cb.h_samp != 1 || cb.v_samp != 1 || cr.h_samp != 1 || cr.v_samp != 1) return NVJPEG_CSS_UNKNOWN;
    if (y.v_samp == 1) {
        if (y.h_samp == 1) return NVJPEG_CSS_444;
        if (y.h_samp == 2) return NVJPEG_CSS_422;
        if (y.h_samp == 4) return NVJPEG_CSS_411;
    } else if (y.v_samp == 2) {
        if (y.h_samp == 1) return NVJPEG_CSS_440;
        if (y.h_samp == 2) return NVJPEG_CSS_420;
        if (y.h_samp == 4) return NVJPEG_CSS_410;
    } else if (y.v_samp == 4 && y.h_samp == 2) {
        return NVJPEG_CSS_410V;
    }
    return NVJPEG_CSS_UNKNOWN;
}
#endif
} // namespace

#if defined(LITEJPEG_ENABLE_NVJPEG) && defined(LITEJPEG_CUDA_DYNAMIC)
struct NvJpegBackend::Impl {
    static constexpr uint32_t kMaxRingSlots = 8u;
    struct RingSlot {
        void* stream = nullptr;
        void* event = nullptr;
        void* state = nullptr;
        int cached_count = 0, cached_format = -1;
        int cached_w = 0, cached_h = 0, cached_css = NVJPEG_CSS_UNKNOWN;
        bool cached_v2 = false;
    };
    struct PinnedSpan { uintptr_t begin, end; };
    struct StagingBank {
        BatchBuffers batch;
        void* device_staging = nullptr;
        void* pinned_staging = nullptr;
        size_t device_capacity = 0, pinned_capacity = 0;
        void* copy_event = nullptr;
        void** decode_params = nullptr;
        size_t decode_params_cap = 0;
        size_t valid = 0;
        nvjpegOutputFormat_t format = NVJPEG_OUTPUT_RGBI;
        bool packed = false;
        bool forced = false;
        bool use_v2_batch = false;
        bool use_v2_scale_loop = false;
        bool in_flight = false;
        bool needs_copy_wait = false;
        ErrorCode staged_err = ErrorCode::Ok;
        IExecutor* exec = nullptr;
    };
    struct SlotWork {
        size_t off = 0, count = 0;
        ErrorCode err = ErrorCode::Ok;
    };
    struct V2Exec {
        void* handle = nullptr;
        void* decoder = nullptr;
        void* state = nullptr;
        void* pinned = nullptr;
        void* dev = nullptr;
        void* params = nullptr;
        void* stream = nullptr;
    };
    struct AsyncDeviceState {
        bool in_flight = false;
        bool forced = false;
        size_t valid = 0;
        SlotWork pending[kMaxRingSlots]{};
    };

    Api api;
    NvJpegConfig config{};
    NvJpegRuntimeInfo runtime{};
    void* handle = nullptr;
    void* single_state = nullptr;
    void* hybrid_handle = nullptr;
    void* hybrid_single_state = nullptr;
    V2Exec primary_v2{};
    V2Exec hybrid_v2{};
    bool has_v2 = false;
    bool has_hybrid_fallback = false;
    RingSlot slots[kMaxRingSlots]{};
    uint32_t ring_count = 0;
    void* copy_stream = nullptr;
    void* copy_event = nullptr;
    StagingBank banks[2]{};
    AsyncDeviceState async_device{};
    uint32_t async_head = 0, async_count = 0;
    PinnedSpan* pinned_spans = nullptr;
    size_t pinned_span_count = 0, pinned_span_cap = 0;

    // Pin impl_ across calls (including concurrent close). Independent instances
    // take shared lifetime locks and serialize only their own work.
    static inline std::shared_mutex lifetime;
    std::mutex work;

    bool select_device() const noexcept { return api.cudaSetDevice(config.device_id) == cudaSuccess; }

    ErrorCode sync_stream(void* stream, ErrorCode prior = ErrorCode::Ok) const noexcept {
        const auto status = api.cudaStreamSynchronize(stream);
        return status == cudaSuccess ? prior : cuda_error(status);
    }

    ErrorCode record_event(void* stream, void* event) const noexcept {
        if (!event) return ErrorCode::Ok;
        const auto status = api.cudaEventRecord(event, stream);
        // A failed record leaves the previous event generation in place. Drain the stream itself.
        return status == cudaSuccess ? ErrorCode::Ok : sync_stream(stream, cuda_error(status));
    }

    ErrorCode drain_event(void* stream, void* event) const noexcept {
        if (!event) return sync_stream(stream);
        const auto status = api.cudaEventSynchronize(event);
        return status == cudaSuccess ? ErrorCode::Ok : sync_stream(stream, cuda_error(status));
    }

    ErrorCode wait_stream(void* stream, void* event) const noexcept {
        const ErrorCode recorded = record_event(stream, event);
        return recorded == ErrorCode::Ok ? drain_event(stream, event) : recorded;
    }

    ErrorCode wait_slot(const RingSlot& slot) const noexcept {
        return wait_stream(slot.stream, slot.event);
    }

    ErrorCode wait_copy_stream() const noexcept {
        return wait_stream(copy_stream, copy_event);
    }

    void destroy_v2(V2Exec& ctx) noexcept {
        if (ctx.state) api.nvjpegJpegStateDestroy(std::exchange(ctx.state, nullptr));
        if (ctx.decoder) api.nvjpegDecoderDestroy(std::exchange(ctx.decoder, nullptr));
        if (ctx.pinned) api.nvjpegBufferPinnedDestroy(std::exchange(ctx.pinned, nullptr));
        if (ctx.dev) api.nvjpegBufferDeviceDestroy(std::exchange(ctx.dev, nullptr));
        if (ctx.params) api.nvjpegDecodeParamsDestroy(std::exchange(ctx.params, nullptr));
        if (ctx.stream) api.nvjpegJpegStreamDestroy(std::exchange(ctx.stream, nullptr));
        ctx.handle = nullptr;
    }

    bool init_v2(V2Exec& ctx, void* h, nvjpegBackend_t backend) noexcept {
        ctx.handle = h;
        if (api.nvjpegDecoderCreate(h, backend, &ctx.decoder) != NVJPEG_STATUS_SUCCESS || !ctx.decoder ||
            api.nvjpegDecoderStateCreate(h, ctx.decoder, &ctx.state) != NVJPEG_STATUS_SUCCESS || !ctx.state ||
            api.nvjpegBufferPinnedCreate(h, nullptr, &ctx.pinned) != NVJPEG_STATUS_SUCCESS || !ctx.pinned ||
            api.nvjpegBufferDeviceCreate(h, nullptr, &ctx.dev) != NVJPEG_STATUS_SUCCESS || !ctx.dev ||
            api.nvjpegStateAttachPinnedBuffer(ctx.state, ctx.pinned) != NVJPEG_STATUS_SUCCESS ||
            api.nvjpegStateAttachDeviceBuffer(ctx.state, ctx.dev) != NVJPEG_STATUS_SUCCESS ||
            api.nvjpegDecodeParamsCreate(h, &ctx.params) != NVJPEG_STATUS_SUCCESS || !ctx.params ||
            api.nvjpegJpegStreamCreate(h, &ctx.stream) != NVJPEG_STATUS_SUCCESS || !ctx.stream) {
            destroy_v2(ctx);
            return false;
        }
        return true;
    }

    void release_decoder() noexcept {
        drain_all_async();
        for (uint32_t k = 0; k < ring_count; ++k) {
            if (slots[k].stream) wait_slot(slots[k]);
        }
        if (copy_stream) wait_copy_stream();
        destroy_v2(hybrid_v2);
        destroy_v2(primary_v2);
        if (hybrid_single_state) api.nvjpegJpegStateDestroy(std::exchange(hybrid_single_state, nullptr));
        if (hybrid_handle) api.nvjpegDestroy(std::exchange(hybrid_handle, nullptr));
        if (single_state) api.nvjpegJpegStateDestroy(std::exchange(single_state, nullptr));
        for (uint32_t k = 0; k < ring_count; ++k) {
            if (slots[k].state) api.nvjpegJpegStateDestroy(slots[k].state);
        }
        for (auto& bank : banks) {
            if (bank.copy_event) api.cudaEventDestroy(std::exchange(bank.copy_event, nullptr));
            if (bank.decode_params) {
                for (size_t i = 0; i < bank.decode_params_cap; ++i) {
                    if (bank.decode_params[i]) api.nvjpegDecodeParamsDestroy(bank.decode_params[i]);
                }
                delete[] std::exchange(bank.decode_params, nullptr);
                bank.decode_params_cap = 0;
            }
        }
        if (handle) api.nvjpegDestroy(std::exchange(handle, nullptr));
        has_v2 = false;
        has_hybrid_fallback = false;
        for (uint32_t k = 0; k < ring_count; ++k) {
            if (slots[k].event) api.cudaEventDestroy(slots[k].event);
            if (slots[k].stream) api.cudaStreamDestroy(slots[k].stream);
            slots[k] = {};
        }
        ring_count = 0;
        if (copy_event) api.cudaEventDestroy(std::exchange(copy_event, nullptr));
        if (copy_stream) api.cudaStreamDestroy(std::exchange(copy_stream, nullptr));
    }

    ~Impl() noexcept {
        if (handle) select_device();
        release_decoder();
        for (const auto& bank : banks) {
            if (bank.pinned_staging) api.cudaFreeHost(bank.pinned_staging);
            if (bank.device_staging) api.cudaFree(bank.device_staging);
        }
        delete[] pinned_spans;
    }

    bool create_slots(bool hw) noexcept {
        auto create_event = [&](void*& event, bool blocking) noexcept {
            const unsigned flags = cudaEventDisableTiming | (blocking ? cudaEventBlockingSync : 0u);
            return api.cudaEventCreateWithFlags(&event, flags) == cudaSuccess && event;
        };
        ring_count = hw ? std::clamp(config.hw_ring_slots, 1u, kMaxRingSlots) : 1u;
        for (uint32_t k = 0; k < ring_count; ++k) {
            RingSlot& slot = slots[k];
            if (api.nvjpegJpegStateCreate(handle, &slot.state) != NVJPEG_STATUS_SUCCESS || !slot.state ||
                api.cudaStreamCreateWithFlags(&slot.stream, cudaStreamNonBlocking) != cudaSuccess || !slot.stream ||
                !create_event(slot.event, config.blocking_sync)) return false;
        }
        for (auto& bank : banks) {
            if (!create_event(bank.copy_event, true)) return false;
        }
        return api.cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking) == cudaSuccess && copy_stream &&
               (!config.blocking_sync || create_event(copy_event, true));
    }

    bool try_mode(NvJpegMode mode, nvjpegBackend_t backend) noexcept {
        unsigned int engines = 0, cores = 0;
        const bool hw = mode == NvJpegMode::Hardware;
        if (api.nvjpegCreateEx(backend, nullptr, nullptr, 0, &handle) == NVJPEG_STATUS_SUCCESS && handle &&
            (!hw || !api.nvjpegGetHardwareDecoderInfo ||
             (api.nvjpegGetHardwareDecoderInfo(handle, &engines, &cores) == NVJPEG_STATUS_SUCCESS && engines)) &&
            api.nvjpegJpegStateCreate(handle, &single_state) == NVJPEG_STATUS_SUCCESS && single_state &&
            create_slots(hw)) {
            runtime = {true, hw, engines, cores, mode};
            has_v2 = api.has_v2_api() && init_v2(primary_v2, handle, backend);
            if (config.mode == NvJpegMode::Auto && hw) {
                if (api.nvjpegCreateEx(NVJPEG_BACKEND_GPU_HYBRID, nullptr, nullptr, 0, &hybrid_handle) == NVJPEG_STATUS_SUCCESS &&
                    hybrid_handle &&
                    api.nvjpegJpegStateCreate(hybrid_handle, &hybrid_single_state) == NVJPEG_STATUS_SUCCESS &&
                    hybrid_single_state) {
                    if (api.has_v2_api()) (void)init_v2(hybrid_v2, hybrid_handle, NVJPEG_BACKEND_GPU_HYBRID);
                    has_hybrid_fallback = true;
                } else {
                    if (hybrid_single_state) api.nvjpegJpegStateDestroy(std::exchange(hybrid_single_state, nullptr));
                    if (hybrid_handle) api.nvjpegDestroy(std::exchange(hybrid_handle, nullptr));
                }
            }
            return true;
        }
        release_decoder();
        return false;
    }

    bool initialize(NvJpegConfig cfg, const char* cuda_path, const char* jpeg_path) noexcept {
        config = cfg;
        if (!api.load(cuda_path, jpeg_path)) return false;
        int count = 0;
        if (api.cudaGetDeviceCount(&count) != cudaSuccess || cfg.device_id < 0 || cfg.device_id >= count ||
            !select_device()) return false;
        if (cfg.blocking_sync && api.cudaSetDeviceFlags) {
            api.cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync); // Best effort for an already active context.
        }
        const bool automatic = cfg.mode == NvJpegMode::Auto;
        if ((automatic || cfg.mode == NvJpegMode::Hardware) &&
            try_mode(NvJpegMode::Hardware, NVJPEG_BACKEND_HARDWARE)) return true;
        if ((automatic || cfg.mode == NvJpegMode::GpuHybrid) &&
            try_mode(NvJpegMode::GpuHybrid, NVJPEG_BACKEND_GPU_HYBRID)) return true;
        return (automatic || cfg.mode == NvJpegMode::Hybrid) && try_mode(NvJpegMode::Hybrid, NVJPEG_BACKEND_HYBRID);
    }

    static Impl* open(NvJpegConfig cfg) noexcept {
        if (cfg.device_id < 0 || cfg.max_cpu_threads > INT_MAX) return nullptr;
        struct Names { const char* cuda; const char* jpeg; };
        constexpr Names pairs[] = {
#if defined(_WIN32)
            {"cudart64_13.dll", "nvjpeg64_13.dll"}, {"cudart64_12.dll", "nvjpeg64_12.dll"}
#else
            {"libcudart.so.13", "libnvjpeg.so.13"}, {"libcudart.so.12", "libnvjpeg.so.12"},
            {"libcudart.so", "libnvjpeg.so"}
#endif
        };
        auto try_pair = [cfg](const char* cuda, const char* jpeg) noexcept -> Impl* {
            std::unique_ptr<Impl> candidate(new (std::nothrow) Impl{});
            if (!candidate || !candidate->initialize(cfg, cuda, jpeg)) return nullptr;
            return candidate.release();
        };
        for (const auto& pair : pairs) {
            if (Impl* impl = try_pair(pair.cuda, pair.jpeg)) return impl;
        }
#if defined(_WIN32)
        const DWORD needed = GetEnvironmentVariableA("CUDA_PATH", nullptr, 0);
        if (!needed || needed > 32768) return nullptr;
        // Room for either bin suffix, the longest DLL name above and its terminator.
        const size_t capacity = static_cast<size_t>(needed) + 64;
        std::unique_ptr<char[]> cuda(new (std::nothrow) char[capacity]);
        std::unique_ptr<char[]> jpeg(new (std::nothrow) char[capacity]);
        if (!cuda || !jpeg) return nullptr;
        const DWORD root = GetEnvironmentVariableA("CUDA_PATH", cuda.get(), needed);
        if (!root || root >= needed) return nullptr;
        for (const char* suffix : {"\\bin\\x64\\", "\\bin\\"}) {
            const size_t dir = root + std::strlen(suffix);
            std::memcpy(cuda.get() + root, suffix, dir - root);
            std::memcpy(jpeg.get(), cuda.get(), dir);
            for (const auto& pair : pairs) {
                std::memcpy(cuda.get() + dir, pair.cuda, std::strlen(pair.cuda) + 1);
                std::memcpy(jpeg.get() + dir, pair.jpeg, std::strlen(pair.jpeg) + 1);
                if (Impl* impl = try_pair(cuda.get(), jpeg.get())) return impl;
            }
        }
#endif
        return nullptr;
    }

    ErrorCode inspect(std::span<const uint8_t> src, const ImageInfo& info, const DecodeOptions& opt,
                      Frame& frame) const noexcept {
        if (src.empty()) return ErrorCode::InvalidHeader;
        if (!info.width || !info.height || info.width > INT_MAX || info.height > INT_MAX || !info.num_components) {
            return ErrorCode::InvalidHeader;
        }
        frame.opt = opt;
        frame.src_width = static_cast<int>(info.width);
        frame.src_height = static_cast<int>(info.height);
        frame.is_cmyk = info.num_components == 4u;
        frame.css = chroma_subsampling(info);
        if (!frame.is_cmyk && frame.css == NVJPEG_CSS_UNKNOWN) return ErrorCode::UnsupportedFeature;
        if (runtime.hw_engine_active &&
            (!info.is_baseline || info.is_progressive || info.scan_count > 1u || !hw_css_supported(info))) {
            if (!has_hybrid_fallback || opt.scale != ScaleFactor::Scale1_1) return ErrorCode::UnsupportedFeature;
            frame.requires_hybrid = true;
        } else {
            frame.requires_hybrid = false;
        }
        frame.set_geometry(info, opt);
        if (!frame.plane_w[0] || !frame.plane_h[0] || frame.plane_w[0] > INT_MAX || frame.plane_h[0] > INT_MAX) {
            return ErrorCode::InvalidArgument;
        }
        frame.width = static_cast<int>(frame.plane_w[0]);
        frame.height = static_cast<int>(frame.plane_h[0]);
        if (opt.format == PixelFormat::PlanarYCbCr8) {
            if (info.num_components != 3) return ErrorCode::UnsupportedFeature;
            for (uint8_t c = 0; c < frame.num_planes; ++c) {
                if (!frame.plane_w[c] || !frame.plane_h[c] || frame.plane_w[c] > INT_MAX ||
                    frame.plane_h[c] > INT_MAX) return ErrorCode::InvalidHeader;
            }
        }
        return ErrorCode::Ok;
    }

    static ErrorCode prepare_device(const Frame& frame, NvJpegImage& image, PixelFormat format,
                                    const DeviceSurface& device) noexcept {
        if (device.handle_type != DeviceHandleType::CudaDevicePtr || !device.handle || device.format != format ||
            device.width != static_cast<uint32_t>(frame.width) ||
            device.height != static_cast<uint32_t>(frame.height)) return ErrorCode::InvalidArgument;
        const size_t row = frame.row_bytes(0);
        image.pitch[0] = device.pitch_bytes ? device.pitch_bytes : row;
        if (image.pitch[0] < row) return ErrorCode::InvalidArgument;
        if (frame.num_planes == 3) {
            const size_t c_pitch = detail::cuda::planar_chroma_pitch(device.pitch_bytes, frame.plane_w[1],
                                                                     frame.plane_w[0]);
            image.pitch[1] = image.pitch[2] = c_pitch;
        }
        size_t offset = 0;
        const auto base = static_cast<uintptr_t>(device.handle);
        for (uint8_t c = 0; c < frame.num_planes; ++c) {
            size_t plane_bytes = 0, end = 0;
            if (!detail::checked_mul_size(image.pitch[c], frame.plane_h[c], plane_bytes) ||
                !detail::checked_add_size(offset, plane_bytes, end) || end - 1 > UINTPTR_MAX - base)
                return ErrorCode::InvalidArgument;
            image.channel[c] = reinterpret_cast<unsigned char*>(base + offset);
            offset = end;
        }
        return ErrorCode::Ok;
    }

    bool reserve_pinned_span() noexcept {
        if (pinned_span_count < pinned_span_cap) return true;
        size_t capacity = 8;
        if (pinned_span_cap && !detail::checked_mul_size(pinned_span_cap, 2, capacity)) return false;
        if (capacity > PTRDIFF_MAX / sizeof(PinnedSpan)) return false;
        auto* spans = new (std::nothrow) PinnedSpan[capacity];
        if (!spans) return false;
        if (pinned_span_count) std::copy_n(pinned_spans, pinned_span_count, spans);
        delete[] pinned_spans;
        pinned_spans = spans;
        pinned_span_cap = capacity;
        return true;
    }

    bool is_pinned_output(const void* data, size_t bytes) const noexcept {
        if (!data || !bytes) return false;
        const auto begin = reinterpret_cast<uintptr_t>(data);
        for (size_t i = 0; i < pinned_span_count; ++i) {
            const PinnedSpan& span = pinned_spans[i];
            if (begin >= span.begin && begin < span.end && bytes <= span.end - begin) return true;
        }
        return api.driver.is_pinned_range(data, bytes);
    }

    ErrorCode prepare_output(Frame& frame, NvJpegImage& image, const DecodeOptions& opt,
                             HostSurface* host, const DeviceSurface* device, size_t alignment) const noexcept {
        image = {};
        if (device) return prepare_device(frame, image, opt.format, *device);
        if (!host || host->format != opt.format || host->num_planes != frame.num_planes)
            return ErrorCode::InvalidArgument;
        size_t plane_needs[3]{};
        for (uint8_t c = 0; c < frame.num_planes; ++c) {
            HostPlane& plane = host->planes[c];
            const size_t row = frame.row_bytes(c);
            const size_t stride = plane.stride_bytes ? plane.stride_bytes : row;
            if (!plane.data || stride < row) return ErrorCode::InvalidArgument;
            size_t need = 0;
            if (!detail::cuda::rectangle_bounds(stride, row, frame.plane_h[c], need)) return ErrorCode::LimitExceeded;
            if (need > plane.size_bytes) return ErrorCode::OutputBufferTooSmall;
            frame.host_planes[c] = &plane;
            plane_needs[c] = need;
        }
        if (!frame.layout_staging(alignment, image)) return ErrorCode::LimitExceeded;
        frame.direct_pinned = true;
        for (uint8_t c = 0; c < frame.num_planes; ++c) {
            if (!is_pinned_output(frame.host_planes[c]->data, plane_needs[c])) {
                frame.direct_pinned = false;
                break;
            }
        }
        const size_t host_bytes_needed = frame.direct_pinned ? 0 : frame.total_host_bytes;
        size_t staging_bytes = 0;
        if (!detail::checked_add_size(host_bytes_needed, frame.total_dev_bytes, staging_bytes) ||
            staging_bytes > opt.limits.max_memory_bytes) return ErrorCode::LimitExceeded;
        return ErrorCode::Ok;
    }

    ErrorCode grow(void*& ptr, size_t& capacity, size_t bytes, bool pinned) noexcept {
        if (capacity >= bytes) return ErrorCode::Ok;
        if (ptr) {
            const auto status = pinned ? api.cudaFreeHost(ptr) : api.cudaFree(ptr);
            if (status != cudaSuccess) return cuda_error(status);
            ptr = nullptr;
            capacity = 0;
        }
        void* allocation = nullptr;
        const auto status = pinned ? api.cudaHostAlloc(&allocation, bytes, cudaHostAllocDefault)
                                   : api.cudaMalloc(&allocation, bytes);
        if (status != cudaSuccess) return cuda_error(status);
        if (!allocation) return ErrorCode::OutOfMemory;
        ptr = allocation;
        capacity = bytes;
        return ErrorCode::Ok;
    }

    ErrorCode stage(StagingBank& bank, std::span<Frame> frames, std::span<NvJpegImage> images) noexcept {
        // Each device pitch is at least its row size. Equal totals mean every plane is tight.
        bank.packed = std::all_of(frames.begin(), frames.end(), [](const Frame& f) noexcept {
            return f.total_dev_bytes == f.total_host_bytes;
        });
        size_t host_bytes = 0, device_bytes = 0;
        for (Frame& frame : frames) {
            if (!bank.packed && !detail::align_up_size(device_bytes, 256, device_bytes)) return ErrorCode::LimitExceeded;
            const size_t host_base = host_bytes, dev_base = device_bytes;
            if ((!frame.direct_pinned && !detail::checked_add_size(host_bytes, frame.total_host_bytes, host_bytes)) ||
                !detail::checked_add_size(device_bytes, frame.total_dev_bytes, device_bytes))
                return ErrorCode::LimitExceeded;
            for (uint8_t c = 0; c < frame.num_planes; ++c) {
                if (!frame.direct_pinned) frame.host_offset[c] += host_base;
                frame.dev_offset[c] += dev_base;
            }
        }
        ErrorCode err = grow(bank.device_staging, bank.device_capacity, device_bytes, false);
        if (err != ErrorCode::Ok) return err;
        if (host_bytes) {
            err = grow(bank.pinned_staging, bank.pinned_capacity, host_bytes, true);
            if (err != ErrorCode::Ok) return err;
        }
        for (size_t i = 0; i < frames.size(); ++i) {
            for (uint8_t c = 0; c < frames[i].num_planes; ++c) {
                images[i].channel[c] = reinterpret_cast<unsigned char*>(
                    reinterpret_cast<uintptr_t>(bank.device_staging) + frames[i].dev_offset[c]);
            }
        }
        return ErrorCode::Ok;
    }

    unsigned char* coalesced_destination(const StagingBank& bank, std::span<const Frame> frames,
                                         size_t& bytes) const noexcept {
        const Frame& first = frames.front();
        auto* dst = first.direct_pinned ? first.host_planes[0]->data :
                    static_cast<unsigned char*>(bank.pinned_staging) + first.host_offset[0];
        const auto base = reinterpret_cast<uintptr_t>(dst);
        bytes = 0;
        for (const Frame& frame : frames) {
            if (frame.direct_pinned != first.direct_pinned) return nullptr;
            if (!bank.packed && (frame.total_dev_bytes != frame.total_host_bytes ||
                                 frame.dev_offset[0] - first.dev_offset[0] != bytes)) return nullptr;
            if (frame.direct_pinned) {
                for (uint8_t c = 0; c < frame.num_planes; ++c) {
                    const HostPlane& plane = *frame.host_planes[c];
                    const auto addr = reinterpret_cast<uintptr_t>(plane.data);
                    if ((plane.stride_bytes && plane.stride_bytes != frame.row_bytes(c)) ||
                        addr < base || addr - base != frame.dev_offset[c] - first.dev_offset[0]) return nullptr;
                }
            } else if (frame.host_offset[0] - first.host_offset[0] != bytes) {
                return nullptr;
            }
            bytes += frame.total_dev_bytes; // Bounded by stage()'s checked device allocation size.
        }
        // Adjacent CUDA host allocations still require separate copies.
        if (first.direct_pinned && !is_pinned_output(dst, bytes)) return nullptr;
        return dst;
    }

    void copy_to_host(const StagingBank& bank, std::span<Frame> frames, const NvJpegImage* images) const noexcept {
        size_t bytes = 0;
        if (auto* dst = coalesced_destination(bank, frames, bytes)) {
            const auto err = cuda_error(api.cudaMemcpyAsync(dst, images[0].channel[0], bytes,
                                                            cudaMemcpyDeviceToHost, copy_stream));
            if (err != ErrorCode::Ok) {
                for (Frame& frame : frames) frame.item_err = err;
            }
            return;
        }
        for (size_t i = 0; i < frames.size(); ++i) {
            Frame& frame = frames[i];
            for (uint8_t c = 0; c < frame.num_planes; ++c) {
                const HostPlane& plane = *frame.host_planes[c];
                const size_t row = frame.row_bytes(c);
                const size_t stride = frame.direct_pinned && plane.stride_bytes ? plane.stride_bytes : row;
                auto* dst = frame.direct_pinned ? plane.data :
                            static_cast<unsigned char*>(bank.pinned_staging) + frame.host_offset[c];
                const auto* src = images[i].channel[c];
                const size_t pitch = images[i].pitch[c];
                const auto status = stride == row && pitch == row ?
                    api.cudaMemcpyAsync(dst, src, row * frame.plane_h[c], cudaMemcpyDeviceToHost, copy_stream) :
                    api.cudaMemcpy2DAsync(dst, stride, src, pitch, row, frame.plane_h[c], cudaMemcpyDeviceToHost,
                                          copy_stream);
                if (status != cudaSuccess) {
                    frame.item_err = cuda_error(status);
                    break;
                }
            }
        }
    }

    void queue_readback(StagingBank& bank, std::span<Frame> frames, const NvJpegImage* images,
                        void* event) const noexcept {
        bool wait_needed = false;
        for (size_t i = 0; i < frames.size();) {
            if (frames[i].item_err != ErrorCode::Ok) {
                ++i;
                continue;
            }
            const size_t begin = i;
            do { ++i; } while (i < frames.size() && frames[i].item_err == ErrorCode::Ok);
            copy_to_host(bank, frames.subspan(begin, i - begin), images + begin);
            wait_needed = true; // Even a failed run may have queued earlier planes.
        }
        if (!wait_needed) return;
        const ErrorCode recorded = record_event(copy_stream, event);
        bank.needs_copy_wait = recorded == ErrorCode::Ok;
        if (!bank.needs_copy_wait) {
            // record_event already drained the stream after the failed record.
            for (Frame& frame : frames) {
                if (frame.item_err == ErrorCode::Ok) frame.item_err = recorded;
            }
        }
    }

    void finish_readback(StagingBank& bank, std::span<Frame> frames, void* event) const noexcept {
        if (!bank.needs_copy_wait) return;
        const ErrorCode waited = drain_event(copy_stream, event);
        bank.needs_copy_wait = false;
        for (Frame& frame : frames) {
            if (frame.item_err == ErrorCode::Ok) frame.item_err = waited;
        }
        size_t total_pageable_bytes = 0;
        for (const Frame& frame : frames) {
            if (frame.item_err != ErrorCode::Ok || frame.direct_pinned || !frame.host_planes[0]) continue;
            total_pageable_bytes += frame.total_host_bytes;
        }
        const bool use_nt = total_pageable_bytes >= (4ULL << 20);
        const auto* base = static_cast<const unsigned char*>(bank.pinned_staging);
        detail::parallel_copy_items(bank.exec, frames.size(), total_pageable_bytes,
                                    [&](size_t first, size_t last) noexcept {
            for (size_t i = first; i < last; ++i) {
                if (frames[i].item_err == ErrorCode::Ok && frames[i].host_planes[0]) {
                    publish_host(frames[i], base, use_nt);
                }
            }
        });
    }

    ErrorCode configure_params(void* params, nvjpegOutputFormat_t format, const DecodeOptions& opt,
                               bool allow_cmyk) const noexcept {
        if (!params) return ErrorCode::UnsupportedFeature;
        nvjpegStatus_t st = api.nvjpegDecodeParamsSetOutputFormat(params, format);
        if (st != NVJPEG_STATUS_SUCCESS) return jpeg_error(st, ErrorCode::InvalidArgument);
        st = api.nvjpegDecodeParamsSetScaleFactor(params, scale_factor_for(opt.scale));
        if (st != NVJPEG_STATUS_SUCCESS) return jpeg_error(st, ErrorCode::UnsupportedFeature);
        const bool has_roi = !opt.region.empty();
        if (has_roi) {
            st = api.nvjpegDecodeParamsSetROI(params, static_cast<int>(opt.region.x),
                static_cast<int>(opt.region.y), static_cast<int>(opt.region.width),
                static_cast<int>(opt.region.height));
        } else {
            st = api.nvjpegDecodeParamsSetROI(params, 0, 0, -1, -1);
        }
        if (st != NVJPEG_STATUS_SUCCESS) return jpeg_error(st, ErrorCode::InvalidArgument);
        if (api.nvjpegDecodeParamsSetAllowCMYK) {
            st = api.nvjpegDecodeParamsSetAllowCMYK(params, allow_cmyk ? 1 : 0);
            if (st != NVJPEG_STATUS_SUCCESS) return jpeg_error(st, ErrorCode::UnsupportedFeature);
        } else if (allow_cmyk) {
            return ErrorCode::UnsupportedFeature;
        }
        return ErrorCode::Ok;
    }

    bool has_cmyk_v2() const noexcept {
        return has_v2 && api.nvjpegDecodeParamsSetAllowCMYK != nullptr;
    }

    ErrorCode decode_v2(V2Exec& ctx, std::span<const uint8_t> src, const DecodeOptions& opt,
                        nvjpegOutputFormat_t format, bool allow_cmyk, NvJpegImage& image, void* cuda_stream) noexcept {
        if (!ctx.handle || !ctx.decoder || !ctx.state || !ctx.params || !ctx.stream) {
            return ErrorCode::UnsupportedFeature;
        }
        nvjpegStatus_t st = api.nvjpegJpegStreamParse(ctx.handle, src.data(), src.size(), 0, 0, ctx.stream);
        if (st != NVJPEG_STATUS_SUCCESS) return jpeg_error(st, ErrorCode::CorruptEntropy);
        const ErrorCode param_err = configure_params(ctx.params, format, opt, allow_cmyk);
        if (param_err != ErrorCode::Ok) return param_err;
        int supported = 1;
        st = api.nvjpegDecoderJpegSupported(ctx.decoder, ctx.stream, ctx.params, &supported);
        if (st != NVJPEG_STATUS_SUCCESS) return jpeg_error(st, ErrorCode::CorruptEntropy);
        if (supported != 0) return ErrorCode::UnsupportedFeature;
        return jpeg_error(api.nvjpegDecodeJpeg(ctx.handle, ctx.decoder, ctx.state, ctx.stream, &image,
                                               ctx.params, cuda_stream), ErrorCode::CorruptEntropy);
    }

    ErrorCode decode_one(StagingBank& bank, std::span<const uint8_t> src, const DecodeOptions& opt,
                         nvjpegOutputFormat_t format, Frame& frame, NvJpegImage& image) noexcept {
        const RingSlot& slot = slots[0];
        const bool use_v2 = opt.scale != ScaleFactor::Scale1_1 || !opt.region.empty() || frame.is_cmyk;
        ErrorCode err = ErrorCode::Ok;
        if (use_v2) {
            if (frame.requires_hybrid) {
                err = (has_hybrid_fallback && opt.scale == ScaleFactor::Scale1_1)
                    ? decode_v2(hybrid_v2, src, opt, format, frame.is_cmyk, image, slot.stream)
                    : ErrorCode::UnsupportedFeature;
            } else {
                err = decode_v2(primary_v2, src, opt, format, frame.is_cmyk, image, slot.stream);
                if (err == ErrorCode::UnsupportedFeature && has_hybrid_fallback &&
                    opt.scale == ScaleFactor::Scale1_1) {
                    err = decode_v2(hybrid_v2, src, opt, format, frame.is_cmyk, image, slot.stream);
                }
            }
        } else if (frame.requires_hybrid) {
            err = has_hybrid_fallback
                ? jpeg_error(api.nvjpegDecode(hybrid_handle, hybrid_single_state, src.data(), src.size(),
                                              format, &image, slot.stream), ErrorCode::CorruptEntropy)
                : ErrorCode::UnsupportedFeature;
        } else {
            err = jpeg_error(api.nvjpegDecode(handle, single_state, src.data(), src.size(), format,
                                              &image, slot.stream), ErrorCode::CorruptEntropy);
        }
        const ErrorCode done = wait_slot(slot);
        if (done != ErrorCode::Ok) return done;
        if (err != ErrorCode::Ok || !frame.host_planes[0]) return err;
        frame.item_err = ErrorCode::Ok; // A forced batch can retry a failed frame here.
        queue_readback(bank, {&frame, 1}, &image, copy_event);
        finish_readback(bank, {&frame, 1}, copy_event);
        return frame.item_err;
    }

    bool ensure_bank_params(StagingBank& bank, size_t n) noexcept {
        if (n <= bank.decode_params_cap) return true;
        std::unique_ptr<void*[]> next(new (std::nothrow) void*[n]{});
        if (!next) return false;
        for (size_t i = 0; i < bank.decode_params_cap; ++i) next[i] = bank.decode_params[i];
        for (size_t i = bank.decode_params_cap; i < n; ++i) {
            if (api.nvjpegDecodeParamsCreate(handle, &next[i]) != NVJPEG_STATUS_SUCCESS || !next[i]) {
                for (size_t j = bank.decode_params_cap; j < i; ++j) api.nvjpegDecodeParamsDestroy(next[j]);
                return false;
            }
        }
        delete[] bank.decode_params;
        bank.decode_params = next.release();
        bank.decode_params_cap = n;
        return true;
    }

    ErrorCode setup_bank_v2(StagingBank& bank, nvjpegOutputFormat_t format, const DecodeOptions& first_opt,
                            size_t valid) noexcept {
        bank.use_v2_scale_loop = first_opt.scale != ScaleFactor::Scale1_1;
        if (bank.use_v2_scale_loop) {
            bank.use_v2_batch = false;
            return has_v2 ? ErrorCode::Ok : ErrorCode::UnsupportedFeature;
        }
        bool need_v2 = !first_opt.region.empty();
        for (size_t i = 0; !need_v2 && i < valid; ++i) {
            if (bank.batch.frames[i].is_cmyk) need_v2 = true;
        }
        bank.use_v2_batch = need_v2;
        if (!need_v2) return ErrorCode::Ok;
        if (!has_v2 || !api.nvjpegDecodeBatchedEx) return ErrorCode::UnsupportedFeature;
        if (!ensure_bank_params(bank, valid)) return ErrorCode::OutOfMemory;
        for (size_t i = 0; i < valid; ++i) {
            const Frame& f = bank.batch.frames[i];
            const ErrorCode err = configure_params(bank.decode_params[i], format, f.opt, f.is_cmyk);
            if (err != ErrorCode::Ok) return err;
        }
        return ErrorCode::Ok;
    }

    ErrorCode submit_slot(RingSlot& slot, const StagingBank& bank, size_t off, int count,
                          nvjpegOutputFormat_t format) noexcept {
        const BatchBuffers& batch = bank.batch;
        const bool use_v2 = bank.use_v2_batch;
        const bool init = slot.cached_count != count || slot.cached_format != format || slot.cached_v2 != use_v2;
        if (init) {
            if (slot.cached_count != 0 && slot.state) {
                api.nvjpegJpegStateDestroy(slot.state);
                slot.state = nullptr;
                if (api.nvjpegJpegStateCreate(handle, &slot.state) != NVJPEG_STATUS_SUCCESS || !slot.state) {
                    slot.cached_count = 0;
                    return ErrorCode::OutOfMemory;
                }
            }
            const int batch_threads = runtime.hw_engine_active ? 1 : static_cast<int>(config.max_cpu_threads);
            const auto status = api.nvjpegDecodeBatchedInitialize(handle, slot.state, count, batch_threads, format);
            if (status != NVJPEG_STATUS_SUCCESS) return jpeg_error(status, ErrorCode::CorruptEntropy);
            slot.cached_count = count;
            slot.cached_format = format;
            slot.cached_v2 = use_v2;
        }
        const Frame& first = batch.frames[off];
        if (!use_v2 && api.nvjpegDecodeBatchedPreAllocate && first.css != NVJPEG_CSS_UNKNOWN &&
            (init || first.src_width != slot.cached_w || first.src_height != slot.cached_h ||
             first.css != slot.cached_css)) {
            api.nvjpegDecodeBatchedPreAllocate(handle, slot.state, count, first.src_width, first.src_height,
                                               first.css, format);
            slot.cached_w = first.src_width;
            slot.cached_h = first.src_height;
            slot.cached_css = first.css;
        }
        const nvjpegStatus_t status = use_v2
            ? api.nvjpegDecodeBatchedEx(handle, slot.state, batch.ptrs.get() + off, batch.lengths.get() + off,
                                        batch.images.get() + off, bank.decode_params + off, slot.stream)
            : api.nvjpegDecodeBatched(handle, slot.state, batch.ptrs.get() + off, batch.lengths.get() + off,
                                      batch.images.get() + off, slot.stream);
        return jpeg_error(status, ErrorCode::CorruptEntropy);
    }

    uint32_t scan_cap(const DecodeOptions& opt) const noexcept {
        if (runtime.hw_engine_active && (!has_hybrid_fallback || opt.scale != ScaleFactor::Scale1_1)) return 2;
        return opt.limits.max_scans >= UINT16_MAX ? UINT16_MAX + 1u : opt.limits.max_scans + 1u;
    }

    uint32_t scan_count(std::span<const uint8_t> src, const ImageInfo& info, const DecodeOptions& opt,
                        uint8_t first_components) const noexcept {
        // In baseline sequential JPEG, each component appears in exactly one scan.
        if (info.is_baseline && !info.is_progressive && opt.limits.max_scans >= 1u &&
            first_components == info.num_components) return 1u;
        return count_jpeg_scans(src, scan_cap(opt));
    }

    ErrorCode check_scans(uint32_t scans, const DecodeOptions& opt, Frame& frame) const noexcept {
        if (scans > opt.limits.max_scans || scans > UINT16_MAX) return ErrorCode::LimitExceeded;
        if (runtime.hw_engine_active && scans > 1u) {
            if (!has_hybrid_fallback || opt.scale != ScaleFactor::Scale1_1) return ErrorCode::UnsupportedFeature;
            frame.requires_hybrid = true;
        }
        return ErrorCode::Ok;
    }

    DecodeResult single(std::span<const uint8_t> src, const ImageInfo& info, const DecodeOptions& opt,
                        OutputSurface& dst) noexcept {
        if (!eligible(runtime, has_v2, has_cmyk_v2(), has_hybrid_fallback, info, opt, dst.kind))
            return result_for(ErrorCode::UnsupportedFeature);
        if (!select_device()) return result_for(ErrorCode::DeviceLost);
        Frame frame{};
        NvJpegImage image{};
        ErrorCode err = inspect(src, info, opt, frame);
        if (err == ErrorCode::Ok) {
            std::span<const uint8_t> sof;
            const uint8_t first_components = first_sos_num_components(src, &sof);
            if (!matches_surface_geometry(sof, info, opt.format)) return result_for(ErrorCode::InvalidHeader);
            err = check_scans(scan_count(src, info, opt, first_components), opt, frame);
        }
        if (err == ErrorCode::Ok) {
            err = prepare_output(frame, image, opt, dst.kind == OutputKind::Host ? &dst.host : nullptr,
                                 dst.kind == OutputKind::Device ? &dst.device : nullptr, 256);
        }
        StagingBank& bank = banks[0];
        if (err == ErrorCode::Ok && frame.host_planes[0]) err = stage(bank, {&frame, 1}, {&image, 1});
        if (err == ErrorCode::Ok) err = decode_one(bank, src, opt, output_format(opt.format), frame, image);
        return result_for(err, static_cast<uint32_t>(frame.height));
    }

    template<class GetItem>
    bool accepts_batch(size_t n, OutputKind kind, GetItem get) const noexcept {
        if (!n || n > INT_MAX) return false;
        const BatchInput first = get(0);
        const auto format = output_format(first.opt.format);
        const bool forced = first.opt.force_backend == BackendId::HwNvJpeg;
        const bool host = kind == OutputKind::Host;
        const auto dst_format = first.destination_format();
        const bool v2_features = first.opt.scale != ScaleFactor::Scale1_1 || !first.opt.region.empty();
        if (format < 0 || output_format(dst_format) < 0 ||
            (!forced && first.opt.force_backend != BackendId::Auto)) return false;
        if (v2_features && (!has_v2 || !api.nvjpegDecodeBatchedEx || first.opt.format == PixelFormat::PlanarYCbCr8))
            return false;
        if (!first.opt.region.empty() && first.opt.scale != ScaleFactor::Scale1_1) return false;
        for (size_t i = 0; i < n; ++i) {
            const auto item = get(i);
            if (item.opt.format != first.opt.format || item.destination_format() != dst_format ||
                item.opt.scale != first.opt.scale || (item.opt.region.empty() != first.opt.region.empty()) ||
                item.opt.force_backend != first.opt.force_backend || (!forced && host && item.opt.strict_bit_exact_mode)) {
                return false;
            }
        }
        return true;
    }

    template<class GetItem>
    bool decode_batch(size_t n, OutputKind kind, GetItem get, bool async = false, IExecutor* exec = nullptr) noexcept {
        const BatchInput first = get(0); // accepts_batch checked the whole input before any split.
        const auto format = output_format(first.opt.format);
        const bool forced = first.opt.force_backend == BackendId::HwNvJpeg;
        const bool host = kind == OutputKind::Host;
        if (async_count == 2u && forced) finish_async_bank();
        StagingBank& bank = banks[async ? (async_head + async_count) & 1u : 0u];
        // A full FIFO must survive a declined Auto submission. Only that case needs temporary CPU metadata.
        BatchBuffers candidate;
        BatchBuffers& batch = bank.in_flight ? candidate : bank.batch;
        size_t valid = 0;
        if (!prepare_batch(batch, n, kind, get, first, forced, valid)) return false;
        if (bank.in_flight) {
            finish_async_bank();
            bank.batch = std::move(candidate);
        }
        bank.valid = valid;
        bank.format = format;
        bank.forced = forced;
        bank.use_v2_batch = false;
        bank.use_v2_scale_loop = false;
        bank.staged_err = ErrorCode::Ok;
        bank.exec = exec;
        void* event = async ? bank.copy_event : copy_event;
        if (valid) {
            std::span<Frame> frames(bank.batch.frames.get(), valid);
            if (host) bank.staged_err = stage(bank, frames, {bank.batch.images.get(), valid});
            if (bank.staged_err == ErrorCode::Ok) bank.staged_err = setup_bank_v2(bank, format, first.opt, valid);
            if (bank.staged_err == ErrorCode::Ok) {
                decode_ring(bank, frames);
                // Start D2H only after every NVJPG slot has drained.
                if (host) queue_readback(bank, frames, bank.batch.images.get(), event);
            }
        }
        if (!async) return finish_batch(bank, event);
        bank.in_flight = true;
        ++async_count;
        return true;
    }

    template<class GetItem>
    bool submit_batch_device(size_t n, GetItem get, void* user_cuda_stream) noexcept {
        drain_all_async();
        const BatchInput first = get(0);
        const auto format = output_format(first.opt.format);
        const bool forced = first.opt.force_backend == BackendId::HwNvJpeg;
        StagingBank& bank = banks[0];
        size_t valid = 0;
        if (!prepare_batch(bank.batch, n, OutputKind::Device, get, first, forced, valid)) return false;
        bank.valid = valid;
        bank.format = format;
        bank.forced = forced;
        bank.use_v2_batch = false;
        bank.use_v2_scale_loop = false;
        bank.staged_err = ErrorCode::Ok;
        bank.exec = nullptr;
        bank.needs_copy_wait = false;
        if (!valid) return forced;
        bank.staged_err = setup_bank_v2(bank, format, first.opt, valid);
        if (bank.staged_err != ErrorCode::Ok && !forced) return false;
        std::span<Frame> frames(bank.batch.frames.get(), valid);
        if (bank.staged_err == ErrorCode::Ok) {
            decode_ring_async_device(bank, frames, user_cuda_stream);
        } else {
            for (uint32_t k = 0; k < kMaxRingSlots; ++k) async_device.pending[k] = {};
            async_device.in_flight = true;
            async_device.forced = bank.forced;
            async_device.valid = valid;
        }
        return true;
    }

    template<class GetItem>
    bool prepare_batch(BatchBuffers& batch, size_t n, OutputKind kind, GetItem get, const BatchInput& first,
                       bool forced, size_t& valid) noexcept {
        auto fail_all = [&](ErrorCode err) noexcept {
            for (size_t i = 0; i < n; ++i) get(i).result = result_for(err);
            return forced;
        };
        if (!select_device()) return fail_all(ErrorCode::DeviceLost);
        if (!batch.reserve(n)) return fail_all(ErrorCode::OutOfMemory);

        valid = validate_batch(n, kind, get, first, &batch);
        return valid == n || forced;
    }

    template<class GetItem>
    size_t validate_batch(size_t n, OutputKind kind, GetItem get, const BatchInput& first,
                          BatchBuffers* batch) const noexcept {
        // The Auto preflight needs only diagnostics. Submission also compacts the valid frames.
        size_t valid = 0;
        ImageInfo first_info{};
        DecodeResult first_header{};
        uint32_t first_scans = 0;
        for (size_t i = 0; i < n; ++i) {
            auto item = get(i);
            ImageInfo local_info{};
            ImageInfo& info = item.info ? *item.info : local_info;
            const bool repeated = i > 0 && item.src.data() == first.src.data() && item.src.size() == first.src.size();
            DecodeResult header{};
            if (repeated && same_header_options(item.opt, first.opt)) {
                info = first_info;
                header = first_header;
            } else {
                header = probe_jpeg_header(item.src, item.opt, info);
                if (i == 0) {
                    first_info = info;
                    first_header = header;
                }
            }
            Frame frame{};
            ErrorCode err = inspect(item.src, info, item.opt, frame);
            if (!header.ok() && (err == ErrorCode::Ok || header.code == ErrorCode::UnsupportedFeature ||
                                 header.code == ErrorCode::LimitExceeded)) err = header.code;
            if (err == ErrorCode::Ok && !eligible(runtime, has_v2, has_cmyk_v2(), has_hybrid_fallback, info, item.opt, kind))
                err = ErrorCode::UnsupportedFeature;
            if (err == ErrorCode::Ok) {
                const bool reuse_scans = repeated && first_scans && scan_cap(item.opt) == scan_cap(first.opt) &&
                                         (item.opt.limits.max_scans == 0) == (first.opt.limits.max_scans == 0);
                const uint32_t scans = reuse_scans ? first_scans :
                    scan_count(item.src, info, item.opt, first_sos_num_components(item.src));
                if (i == 0) first_scans = scans;
                err = check_scans(scans, item.opt, frame);
                if (err == ErrorCode::Ok) info.scan_count = static_cast<uint16_t>(scans);
                if (err == ErrorCode::Ok && frame.requires_hybrid && item.opt.force_backend == BackendId::Auto)
                    err = ErrorCode::UnsupportedFeature;
            }
            if (err == ErrorCode::Ok) {
                NvJpegImage scratch{};
                err = prepare_output(frame, batch ? batch->images[valid] : scratch, item.opt, item.host, item.device, 64);
            }
            // A declined Auto batch has produced no output, including for its valid peers.
            item.result = result_for(err == ErrorCode::Ok ? ErrorCode::BackendUnavailable : err);
            item.result.warnings = header.warnings;
            if (err != ErrorCode::Ok) continue;
            if (batch) {
                frame.result = &item.result;
                batch->frames[valid] = frame;
                batch->ptrs[valid] = item.src.data();
                batch->lengths[valid] = item.src.size();
            }
            ++valid;
        }
        return valid;
    }

    void decode_v2_scale_batch(const StagingBank& bank, std::span<Frame> frames) noexcept {
        for (size_t i = 0; i < frames.size(); ++i) {
            Frame& frame = frames[i];
            if (frame.requires_hybrid) {
                frame.item_err = ErrorCode::UnsupportedFeature;
                continue;
            }
            const ErrorCode err = decode_v2(primary_v2, {bank.batch.ptrs[i], bank.batch.lengths[i]},
                                            frame.opt, bank.format, frame.is_cmyk,
                                            bank.batch.images[i], slots[0].stream);
            const ErrorCode waited = wait_slot(slots[0]);
            frame.item_err = waited == ErrorCode::Ok ? err : waited;
        }
    }

    void decode_ring(const StagingBank& bank, std::span<Frame> frames) noexcept {
        if (bank.use_v2_scale_loop) {
            decode_v2_scale_batch(bank, frames);
            return;
        }
        const size_t valid = frames.size();
        auto complete = [&](RingSlot& slot, size_t off, size_t count, ErrorCode submitted, ErrorCode waited) noexcept {
            const ErrorCode err = waited == ErrorCode::Ok ? submitted : waited;
            if (err != ErrorCode::Ok) slot.cached_count = 0;
            for (Frame& frame : frames.subspan(off, count)) frame.item_err = err;
        };

        size_t chunk = config.hw_chunk_size;
        if (runtime.hw_engine_active && runtime.hw_engines > 1u && chunk > 0u) {
            const size_t cores = static_cast<size_t>(runtime.hw_engines) *
                                 static_cast<size_t>(std::max(1u, runtime.hw_cores_per_engine));
            chunk = std::max(chunk, cores * 2u);
        }
        auto submit_range = [&](size_t begin, size_t end) noexcept {
            const size_t span_len = end - begin;
            if (!runtime.hw_engine_active || chunk == 0 || span_len <= chunk || ring_count <= 1u) {
                RingSlot& slot = slots[0];
                const ErrorCode err = submit_slot(slot, bank, begin, static_cast<int>(span_len), bank.format);
                complete(slot, begin, span_len, err, wait_slot(slot));
                return;
            }
            SlotWork pending[kMaxRingSlots]{};
            auto drain = [&](uint32_t s) noexcept {
                SlotWork& job = pending[s];
                if (job.count) {
                    RingSlot& slot = slots[s];
                    complete(slot, job.off, job.count, job.err, drain_event(slot.stream, slot.event));
                    job.count = 0;
                }
            };
            uint32_t s = 0;
            for (size_t off = begin; off < end; off += chunk) {
                drain(s);
                RingSlot& slot = slots[s];
                const size_t count = std::min(chunk, end - off);
                const ErrorCode err = submit_slot(slot, bank, off, static_cast<int>(count), bank.format);
                const ErrorCode recorded = record_event(slot.stream, slot.event);
                if (recorded == ErrorCode::Ok) pending[s] = {off, count, err};
                else complete(slot, off, count, err, recorded);
                s = (s + 1) % ring_count;
            }
            for (uint32_t k = 0; k < ring_count; ++k) drain(k);
        };
        for (size_t i = 0; i < valid;) {
            if (frames[i].requires_hybrid) {
                frames[i].item_err = ErrorCode::UnsupportedFeature;
                ++i;
                continue;
            }
            const size_t begin = i;
            while (i < valid && !frames[i].requires_hybrid) ++i;
            submit_range(begin, i);
        }
    }

    void decode_ring_async_device(const StagingBank& bank, std::span<Frame> frames, void* user_cuda_stream) noexcept {
        if (bank.use_v2_scale_loop) {
            for (uint32_t k = 0; k < kMaxRingSlots; ++k) async_device.pending[k] = {};
            decode_v2_scale_batch(bank, frames);
            if (user_cuda_stream && api.cudaStreamWaitEvent) {
                const ErrorCode rec = record_event(slots[0].stream, slots[0].event);
                if (rec == ErrorCode::Ok) (void)api.cudaStreamWaitEvent(user_cuda_stream, slots[0].event, 0);
            }
            async_device.in_flight = true;
            async_device.forced = bank.forced;
            async_device.valid = frames.size();
            return;
        }
        const size_t valid = frames.size();
        auto complete = [&](RingSlot& slot, size_t off, size_t count, ErrorCode submitted, ErrorCode waited) noexcept {
            const ErrorCode err = waited == ErrorCode::Ok ? submitted : waited;
            if (err != ErrorCode::Ok) slot.cached_count = 0;
            for (Frame& frame : frames.subspan(off, count)) frame.item_err = err;
        };
        size_t chunk = config.hw_chunk_size;
        if (runtime.hw_engine_active && runtime.hw_engines > 1u && chunk > 0u) {
            const size_t cores = static_cast<size_t>(runtime.hw_engines) *
                                 static_cast<size_t>(std::max(1u, runtime.hw_cores_per_engine));
            chunk = std::max(chunk, cores * 2u);
        }
        for (uint32_t k = 0; k < kMaxRingSlots; ++k) async_device.pending[k] = {};
        size_t hw_begin = 0;
        size_t hw_end = valid;
        bool has_hybrid_gap = false;
        for (size_t i = 0; i < valid; ++i) {
            if (frames[i].requires_hybrid) {
                frames[i].item_err = ErrorCode::UnsupportedFeature;
                has_hybrid_gap = true;
            }
        }
        if (has_hybrid_gap) {
            // Decode contiguous baseline segments synchronously so slot state stays clean, leaving requires_hybrid for finish_batch.
            for (size_t i = 0; i < valid;) {
                if (frames[i].requires_hybrid) { ++i; continue; }
                const size_t begin = i;
                while (i < valid && !frames[i].requires_hybrid) ++i;
                RingSlot& slot = slots[0];
                const ErrorCode err = submit_slot(slot, bank, begin, static_cast<int>(i - begin), bank.format);
                complete(slot, begin, i - begin, err, wait_slot(slot));
            }
            if (user_cuda_stream && api.cudaStreamWaitEvent) {
                const ErrorCode rec = record_event(slots[0].stream, slots[0].event);
                if (rec == ErrorCode::Ok) (void)api.cudaStreamWaitEvent(user_cuda_stream, slots[0].event, 0);
            }
            async_device.in_flight = true;
            async_device.forced = bank.forced;
            async_device.valid = valid;
            return;
        }
        (void)hw_begin;
        (void)hw_end;
        if (!runtime.hw_engine_active || chunk == 0 || valid <= chunk || ring_count <= 1u) {
            RingSlot& slot = slots[0];
            const ErrorCode err = submit_slot(slot, bank, 0, static_cast<int>(valid), bank.format);
            const ErrorCode recorded = record_event(slot.stream, slot.event);
            if (recorded == ErrorCode::Ok) {
                async_device.pending[0] = {0, valid, err};
                if (user_cuda_stream && api.cudaStreamWaitEvent) {
                    (void)api.cudaStreamWaitEvent(user_cuda_stream, slot.event, 0);
                }
            } else {
                complete(slot, 0, valid, err, recorded);
            }
        } else {
            auto drain_slot = [&](uint32_t s) noexcept {
                SlotWork& job = async_device.pending[s];
                if (job.count) {
                    RingSlot& slot = slots[s];
                    complete(slot, job.off, job.count, job.err, drain_event(slot.stream, slot.event));
                    job.count = 0;
                }
            };
            uint32_t s = 0;
            for (size_t off = 0; off < valid; off += chunk) {
                drain_slot(s);
                RingSlot& slot = slots[s];
                const size_t count = std::min(chunk, valid - off);
                const ErrorCode err = submit_slot(slot, bank, off, static_cast<int>(count), bank.format);
                const ErrorCode recorded = record_event(slot.stream, slot.event);
                if (recorded == ErrorCode::Ok) async_device.pending[s] = {off, count, err};
                else complete(slot, off, count, err, recorded);
                s = (s + 1) % ring_count;
            }
            if (user_cuda_stream && api.cudaStreamWaitEvent) {
                for (uint32_t k = 0; k < ring_count; ++k) {
                    if (async_device.pending[k].count) {
                        (void)api.cudaStreamWaitEvent(user_cuda_stream, slots[k].event, 0);
                    }
                }
            }
        }
        async_device.in_flight = true;
        async_device.forced = bank.forced;
        async_device.valid = valid;
    }

    bool finish_async_device() noexcept {
        if (!async_device.in_flight) return false;
        StagingBank& bank = banks[0];
        const bool dev_ok = select_device();
        std::span<Frame> frames(bank.batch.frames.get(), async_device.valid);
        for (uint32_t k = 0; k < ring_count; ++k) {
            SlotWork& job = async_device.pending[k];
            if (!job.count) continue;
            RingSlot& slot = slots[k];
            const ErrorCode waited = dev_ok ? drain_event(slot.stream, slot.event) : ErrorCode::DeviceLost;
            const ErrorCode err = waited == ErrorCode::Ok ? job.err : waited;
            if (err != ErrorCode::Ok) slot.cached_count = 0;
            for (Frame& frame : frames.subspan(job.off, job.count)) frame.item_err = err;
            job.count = 0;
        }
        async_device.in_flight = false;
        bank.valid = async_device.valid;
        bank.forced = async_device.forced;
        return finish_batch(bank, copy_event);
    }

    bool finish_batch(StagingBank& bank, void* event) noexcept {
        if (!bank.valid) {
            bank.exec = nullptr;
            return bank.forced;
        }
        const auto& batch = bank.batch;
        std::span<Frame> frames(batch.frames.get(), bank.valid);
        finish_readback(bank, frames, event);
        bool all_ok = true;
        for (size_t i = 0; i < frames.size(); ++i) {
            Frame& frame = frames[i];
            ErrorCode item_err = bank.staged_err == ErrorCode::Ok ? frame.item_err : bank.staged_err;
            if (bank.staged_err == ErrorCode::Ok && bank.forced && item_err != ErrorCode::Ok &&
                item_err != ErrorCode::DeviceLost && item_err != ErrorCode::OutOfMemory) {
                item_err = decode_one(bank, {batch.ptrs[i], batch.lengths[i]}, frame.opt,
                                      bank.format, frame, batch.images[i]);
            }
            if (item_err != ErrorCode::Ok) all_ok = false;
            const uint32_t warnings = frame.result->warnings;
            *frame.result = result_for(item_err, static_cast<uint32_t>(frame.height));
            frame.result->warnings = warnings;
        }
        bank.exec = nullptr;
        return bank.forced || all_ok;
    }

    bool finish_async_bank() noexcept {
        if (!async_count) return false;
        StagingBank& bank = banks[async_head];
        if (!select_device()) {
            bank.staged_err = ErrorCode::DeviceLost;
            if (bank.needs_copy_wait) {
                drain_event(copy_stream, bank.copy_event);
                bank.needs_copy_wait = false;
            }
        }
        const bool handled = finish_batch(bank, bank.copy_event);
        bank.in_flight = false;
        bank.exec = nullptr;
        async_head = (async_head + 1u) & 1u;
        --async_count;
        return handled;
    }

    void drain_all_async() noexcept {
        while (async_count) finish_async_bank();
        if (async_device.in_flight) finish_async_device();
    }

    bool host_batch(std::span<BatchItem> items, bool async, IExecutor* exec) noexcept {
        const auto get = [&items](size_t i) noexcept -> BatchInput {
            auto& item = items[i];
            return {item.src, item.opt, &item.dst, nullptr, &item.info, item.result};
        };
        if (!accepts_batch(items.size(), OutputKind::Host, get)) return false;
        if (!async && async_device.in_flight) finish_async_device();
        size_t sub = items.size();
        if (!async && runtime.hw_engine_active && items.size() >= 16u) {
            const size_t min_chunk = std::max<size_t>(8u, static_cast<size_t>(runtime.hw_engines) *
                static_cast<size_t>(std::max(1u, runtime.hw_cores_per_engine)) * 2u);
            sub = std::max(min_chunk, (items.size() + 3u) / 4u);
        }
        if (sub >= items.size()) return decode_batch(items.size(), OutputKind::Host, get, async, exec);

        const BatchInput first = get(0);
        const bool forced = first.opt.force_backend == BackendId::HwNvJpeg;
        // Auto must decline invalid input before the first bank can write a destination.
        if (!forced && validate_batch(items.size(), OutputKind::Host, get, first, nullptr) != items.size()) {
            return false;
        }

        bool all_ok = true;
        while (!items.empty()) {
            // Retire explicitly so an older Auto failure is included in the synchronous result.
            if (async_count == 2u && !finish_async_bank()) all_ok = false;
            const size_t count = std::min(sub, items.size());
            if (!decode_batch(count, OutputKind::Host, get, true, exec)) all_ok = false;
            items = items.subspan(count);
        }
        while (async_count) {
            if (!finish_async_bank()) all_ok = false;
        }
        return forced || all_ok;
    }
};

NvJpegBackend::NvJpegBackend(NvJpegConfig cfg) noexcept : impl_(Impl::open(cfg)) {}

void NvJpegBackend::close() noexcept {
    Impl* retired = nullptr;
    {
        std::unique_lock<std::shared_mutex> lock(Impl::lifetime);
        if (impl_) impl_->drain_all_async();
        retired = std::exchange(impl_, nullptr);
    }
    delete retired;
}

NvJpegRuntimeInfo NvJpegBackend::runtime_info() const noexcept {
    std::shared_lock<std::shared_mutex> lock(Impl::lifetime);
    return impl_ ? impl_->runtime : NvJpegRuntimeInfo{};
}

int NvJpegBackend::device_id() const noexcept {
    std::shared_lock<std::shared_mutex> lock(Impl::lifetime);
    return impl_ ? impl_->config.device_id : -1;
}

bool NvJpegBackend::supports(const ImageInfo& info, const DecodeOptions& opt, OutputKind kind) const noexcept {
    std::shared_lock<std::shared_mutex> lock(Impl::lifetime);
    if (!impl_) return false;
    return eligible(impl_->runtime, impl_->has_v2, impl_->has_cmyk_v2(), impl_->has_hybrid_fallback, info, opt, kind);
}

BackendCostEstimate NvJpegBackend::estimate_cost(const ImageInfo& info, const DecodeOptions& opt, OutputKind kind,
                                                size_t batch_size, RoutePolicy) const noexcept {
    std::shared_lock<std::shared_mutex> lock(Impl::lifetime);
    if (!impl_) return {};
    const NvJpegRuntimeInfo rt = impl_->runtime;
    if (!eligible(rt, impl_->has_v2, impl_->has_cmyk_v2(), impl_->has_hybrid_fallback, info, opt, kind)) return {};
    const size_t n = batch_size ? batch_size : 1;
    const auto out_layout = compute_output_layout(info, opt);
    const double mp = static_cast<double>(out_layout.width) * out_layout.height / 1e6;
    const double count = static_cast<double>(n);
    Frame frame{};
    NvJpegImage image{};
    frame.set_geometry(info, opt);
    const size_t alignment = kind == OutputKind::Device ? 1u : (n == 1 ? 256u : 64u);
    if (!frame.layout_staging(alignment, image)) return {};
    BackendCostEstimate cost{};
    const bool hybrid_frame = needs_hybrid_path(rt, info, opt);
    const double eng = (rt.hw_engine_active && !hybrid_frame)
        ? static_cast<double>(std::max(1u, rt.hw_engines)) : 1.0;
    const double mode_penalty = (hybrid_frame && rt.hw_engine_active) ? 1.5 : 1.0;
    if (kind == OutputKind::Host) {
        // Interpolate launch and transfer costs between a single image and a full batch.
        const double overhead = n >= 8 ? 0.0 : (8.0 / count - 1.0) / 7.0;
        const double host_per_mp = (opt.format == PixelFormat::PlanarYCbCr8 ? 360.0 : 480.0) /
                                   std::min(eng, 2.5);
        cost.estimated_microseconds = (40.0 + host_per_mp * mp + overhead * (1960.0 + 550.0 * mp)) * mode_penalty;
        if (!detail::checked_mul_size(frame.total_host_bytes, n, cost.required_host_bytes)) return {};
    } else {
        cost.estimated_microseconds = (150.0 / count + (540.0 / eng) * mp) * mode_penalty;
    }
    size_t step = frame.total_dev_bytes;
    if (step != frame.total_host_bytes && !detail::align_up_size(step, 256, step)) return {};
    if (!detail::checked_mul_size(step, n - 1, cost.required_device_bytes) ||
        !detail::checked_add_size(cost.required_device_bytes, frame.total_dev_bytes, cost.required_device_bytes)) return {};
    cost.supported = true;
    return cost;
}

DecodeResult NvJpegBackend::decode_surface(std::span<const uint8_t> src, const ImageInfo& info,
                                          const DecodeOptions& opt, OutputSurface& dst) noexcept {
    std::shared_lock<std::shared_mutex> live(Impl::lifetime);
    if (!impl_) return result_for(ErrorCode::BackendUnavailable);
    std::lock_guard<std::mutex> lock(impl_->work);
    impl_->drain_all_async();
    return impl_->single(src, info, opt, dst);
}

bool NvJpegBackend::decode_batch_host(std::span<BatchItem> items) noexcept {
    return decode_batch_host(items, nullptr);
}

bool NvJpegBackend::decode_batch_host(std::span<BatchItem> items, IExecutor* exec) noexcept {
    std::shared_lock<std::shared_mutex> live(Impl::lifetime);
    if (!impl_) return false;
    std::lock_guard<std::mutex> lock(impl_->work);
    impl_->drain_all_async();
    return impl_->host_batch(items, false, exec);
}

bool NvJpegBackend::submit_batch_host_async(std::span<BatchItem> items, IExecutor* exec) noexcept {
    std::shared_lock<std::shared_mutex> live(Impl::lifetime);
    if (!impl_ || items.empty() || items.size() > INT_MAX) return false;
    std::lock_guard<std::mutex> lock(impl_->work);
    return impl_->host_batch(items, true, exec);
}

bool NvJpegBackend::wait_batch_host_async() noexcept {
    std::shared_lock<std::shared_mutex> live(Impl::lifetime);
    if (!impl_) return false;
    std::lock_guard<std::mutex> lock(impl_->work);
    return impl_->finish_async_bank();
}

bool NvJpegBackend::decode_batch_device(std::span<const std::span<const uint8_t>> srcs,
                                        std::span<DeviceSurface> dsts, const DecodeOptions& opt,
                                        std::span<DecodeResult> results) noexcept {
    std::shared_lock<std::shared_mutex> live(Impl::lifetime);
    if (!impl_) return false;
    std::lock_guard<std::mutex> lock(impl_->work);
    impl_->drain_all_async();
    if (srcs.size() != dsts.size() || srcs.size() != results.size()) return false;
    const auto get = [&](size_t i) noexcept -> BatchInput {
        return {srcs[i], opt, nullptr, &dsts[i], nullptr, results[i]};
    };
    return impl_->accepts_batch(srcs.size(), OutputKind::Device, get) &&
           impl_->decode_batch(srcs.size(), OutputKind::Device, get);
}

bool NvJpegBackend::decode_batch_device(std::span<DeviceBatchItem> items) noexcept {
    std::shared_lock<std::shared_mutex> live(Impl::lifetime);
    if (!impl_) return false;
    std::lock_guard<std::mutex> lock(impl_->work);
    impl_->drain_all_async();
    const auto get = [&](size_t i) noexcept -> BatchInput {
        auto& item = items[i];
        return {item.src, item.opt, nullptr, &item.dst, &item.info, item.result};
    };
    return impl_->accepts_batch(items.size(), OutputKind::Device, get) &&
           impl_->decode_batch(items.size(), OutputKind::Device, get);
}

bool NvJpegBackend::submit_batch_device_async(std::span<const std::span<const uint8_t>> srcs,
                                              std::span<DeviceSurface> dsts, const DecodeOptions& opt,
                                              std::span<DecodeResult> results, void* cuda_stream) noexcept {
    std::shared_lock<std::shared_mutex> live(Impl::lifetime);
    if (!impl_) return false;
    std::lock_guard<std::mutex> lock(impl_->work);
    if (srcs.size() != dsts.size() || srcs.size() != results.size()) return false;
    const auto get = [&](size_t i) noexcept -> BatchInput {
        return {srcs[i], opt, nullptr, &dsts[i], nullptr, results[i]};
    };
    return impl_->accepts_batch(srcs.size(), OutputKind::Device, get) &&
           impl_->submit_batch_device(srcs.size(), get, cuda_stream);
}

bool NvJpegBackend::wait_batch_device_async() noexcept {
    std::shared_lock<std::shared_mutex> live(Impl::lifetime);
    if (!impl_) return false;
    std::lock_guard<std::mutex> lock(impl_->work);
    return impl_->finish_async_device();
}

uint64_t NvJpegBackend::alloc_device(size_t bytes) noexcept {
    std::shared_lock<std::shared_mutex> live(Impl::lifetime);
    if (!impl_ || !bytes) return 0;
    std::lock_guard<std::mutex> lock(impl_->work);
    void* ptr = nullptr;
    if (!impl_->select_device() || impl_->api.cudaMalloc(&ptr, bytes) != cudaSuccess) return 0;
    return reinterpret_cast<uintptr_t>(ptr);
}

void NvJpegBackend::free_device(uint64_t ptr) noexcept {
    std::shared_lock<std::shared_mutex> live(Impl::lifetime);
    if (!impl_ || !ptr) return;
    std::lock_guard<std::mutex> lock(impl_->work);
    impl_->drain_all_async();
    if (impl_->select_device()) impl_->api.cudaFree(reinterpret_cast<void*>(static_cast<uintptr_t>(ptr)));
}

void* NvJpegBackend::alloc_pinned_host(size_t bytes) noexcept {
    std::shared_lock<std::shared_mutex> live(Impl::lifetime);
    if (!impl_ || !bytes) return nullptr;
    std::lock_guard<std::mutex> lock(impl_->work);
    if (!impl_->reserve_pinned_span() || !impl_->select_device()) return nullptr;
    void* ptr = nullptr;
    if (impl_->api.cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault) != cudaSuccess || !ptr) return nullptr;
    const auto begin = reinterpret_cast<uintptr_t>(ptr);
    if (bytes > UINTPTR_MAX - begin) {
        impl_->api.cudaFreeHost(ptr);
        return nullptr;
    }
    impl_->pinned_spans[impl_->pinned_span_count++] = {begin, begin + bytes};
    return ptr;
}

void NvJpegBackend::free_pinned_host(void* host_ptr) noexcept {
    std::shared_lock<std::shared_mutex> live(Impl::lifetime);
    if (!impl_ || !host_ptr) return;
    std::lock_guard<std::mutex> lock(impl_->work);
    const auto begin = reinterpret_cast<uintptr_t>(host_ptr);
    for (size_t i = 0; i < impl_->pinned_span_count; ++i) {
        if (impl_->pinned_spans[i].begin != begin) continue;
        if (!impl_->select_device()) return;
        impl_->pinned_spans[i] = impl_->pinned_spans[--impl_->pinned_span_count];
        impl_->api.cudaFreeHost(host_ptr);
        return;
    }
}

bool NvJpegBackend::copy_device_to_host(void* host_dst, size_t host_pitch, uint64_t dev_src, size_t dev_pitch,
                                       size_t width_bytes, size_t height) noexcept {
    std::shared_lock<std::shared_mutex> live(Impl::lifetime);
    if (!impl_) return false;
    std::lock_guard<std::mutex> lock(impl_->work);
    impl_->drain_all_async();
    if (!host_dst || !dev_src || !width_bytes || !height ||
        host_pitch < width_bytes || dev_pitch < width_bytes) return false;
    if (!impl_->select_device()) return false;
    const auto status = impl_->api.cudaMemcpy2DAsync(host_dst, host_pitch,
                        reinterpret_cast<const void*>(static_cast<uintptr_t>(dev_src)), dev_pitch,
                        width_bytes, height, cudaMemcpyDeviceToHost, impl_->copy_stream);
    return impl_->wait_copy_stream() == ErrorCode::Ok && status == cudaSuccess;
}

bool NvJpegBackend::copy_host_to_device(uint64_t dev_dst, size_t dev_pitch, const void* host_src, size_t host_pitch,
                                        size_t width_bytes, size_t height, void* cuda_stream) noexcept {
    size_t dev_bytes = 0, host_bytes = 0;
    if (!dev_dst || !host_src || !detail::cuda::rectangle_bounds(dev_pitch, width_bytes, height, dev_bytes) ||
        !detail::cuda::rectangle_bounds(host_pitch, width_bytes, height, host_bytes) ||
        dev_bytes - 1u > UINT64_MAX - dev_dst ||
        host_bytes - 1u > UINTPTR_MAX - reinterpret_cast<uintptr_t>(host_src)) return false;

    std::shared_lock<std::shared_mutex> live(Impl::lifetime);
    if (!impl_) return false;
    std::lock_guard<std::mutex> lock(impl_->work);
    if (!cuda_stream) impl_->drain_all_async();
    if (!impl_->select_device()) return false;
    void* stream = cuda_stream ? cuda_stream : impl_->copy_stream;
    auto* dst = reinterpret_cast<void*>(static_cast<uintptr_t>(dev_dst));
    const auto status = (dev_pitch == width_bytes && host_pitch == width_bytes)
        ? impl_->api.cudaMemcpyAsync(dst, host_src, host_bytes, cudaMemcpyHostToDevice, stream)
        : impl_->api.cudaMemcpy2DAsync(dst, dev_pitch, host_src, host_pitch,
                                       width_bytes, height, cudaMemcpyHostToDevice, stream);
    return status == cudaSuccess && (cuda_stream || impl_->wait_copy_stream() == ErrorCode::Ok);
}

bool NvJpegBackend::copy_device_to_device(uint64_t dev_dst, size_t dst_pitch, uint64_t dev_src, size_t src_pitch,
                                         size_t width_bytes, size_t height, void* cuda_stream) noexcept {
    std::shared_lock<std::shared_mutex> live(Impl::lifetime);
    if (!impl_) return false;
    std::lock_guard<std::mutex> lock(impl_->work);
    if (!cuda_stream) impl_->drain_all_async();
    if (!dev_dst || !dev_src || !width_bytes || !height ||
        dst_pitch < width_bytes || src_pitch < width_bytes) return false;
    if (!impl_->select_device()) return false;
    void* target_stream = cuda_stream ? cuda_stream : impl_->copy_stream;
    const auto* src_ptr = reinterpret_cast<const void*>(static_cast<uintptr_t>(dev_src));
    auto* dst_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(dev_dst));
    const cudaError_t status = (dst_pitch == width_bytes && src_pitch == width_bytes)
        ? impl_->api.cudaMemcpyAsync(dst_ptr, src_ptr, width_bytes * height,
                                     cudaMemcpyDeviceToDevice, target_stream)
        : impl_->api.cudaMemcpy2DAsync(dst_ptr, dst_pitch, src_ptr, src_pitch,
                                       width_bytes, height, cudaMemcpyDeviceToDevice, target_stream);
    if (status != cudaSuccess) return false;
    return cuda_stream != nullptr || impl_->wait_copy_stream() == ErrorCode::Ok;
}

bool NvJpegBackend::synchronize() noexcept {
    std::shared_lock<std::shared_mutex> live(Impl::lifetime);
    if (!impl_) return false;
    std::lock_guard<std::mutex> lock(impl_->work);
    impl_->drain_all_async();
    if (!impl_->select_device()) return false;
    const auto& slot = impl_->slots[0];
    const bool decoded = !slot.stream || impl_->wait_slot(slot) == ErrorCode::Ok;
    const bool copied = !impl_->copy_stream || impl_->wait_copy_stream() == ErrorCode::Ok;
    return decoded && copied;
}

#else
NvJpegBackend::NvJpegBackend(NvJpegConfig) noexcept {}
NvJpegRuntimeInfo NvJpegBackend::runtime_info() const noexcept { return {}; }
int NvJpegBackend::device_id() const noexcept { return -1; }
bool NvJpegBackend::supports(const ImageInfo&, const DecodeOptions&, OutputKind) const noexcept { return false; }
BackendCostEstimate NvJpegBackend::estimate_cost(const ImageInfo&, const DecodeOptions&, OutputKind,
                                                size_t, RoutePolicy) const noexcept { return {}; }
DecodeResult NvJpegBackend::decode_surface(std::span<const uint8_t>, const ImageInfo&,
                                          const DecodeOptions&, OutputSurface&) noexcept {
    return result_for(ErrorCode::BackendUnavailable);
}
bool NvJpegBackend::decode_batch_host(std::span<BatchItem>) noexcept { return false; }
bool NvJpegBackend::decode_batch_host(std::span<BatchItem>, IExecutor*) noexcept { return false; }
bool NvJpegBackend::submit_batch_host_async(std::span<BatchItem>, IExecutor*) noexcept { return false; }
bool NvJpegBackend::wait_batch_host_async() noexcept { return false; }
bool NvJpegBackend::decode_batch_device(std::span<const std::span<const uint8_t>>, std::span<DeviceSurface>,
                                        const DecodeOptions&, std::span<DecodeResult>) noexcept { return false; }
bool NvJpegBackend::decode_batch_device(std::span<DeviceBatchItem>) noexcept { return false; }
bool NvJpegBackend::submit_batch_device_async(std::span<const std::span<const uint8_t>>, std::span<DeviceSurface>,
                                              const DecodeOptions&, std::span<DecodeResult>, void*) noexcept { return false; }
bool NvJpegBackend::wait_batch_device_async() noexcept { return false; }
uint64_t NvJpegBackend::alloc_device(size_t) noexcept { return 0; }
void NvJpegBackend::free_device(uint64_t) noexcept {}
void* NvJpegBackend::alloc_pinned_host(size_t) noexcept { return nullptr; }
void  NvJpegBackend::free_pinned_host(void*) noexcept {}
bool NvJpegBackend::copy_host_to_device(uint64_t, size_t, const void*, size_t, size_t, size_t, void*) noexcept { return false; }
bool NvJpegBackend::copy_device_to_host(void*, size_t, uint64_t, size_t, size_t, size_t) noexcept { return false; }
bool NvJpegBackend::copy_device_to_device(uint64_t, size_t, uint64_t, size_t, size_t, size_t, void*) noexcept { return false; }
bool NvJpegBackend::synchronize() noexcept { return false; }
void NvJpegBackend::close() noexcept { (void)impl_; }
#endif

NvJpegBackend::~NvJpegBackend() noexcept { close(); }
bool NvJpegBackend::is_available() const noexcept { return runtime_info().available; }
BackendId NvJpegBackend::id() const noexcept { return BackendId::HwNvJpeg; }
BackendTier NvJpegBackend::tier() const noexcept {
    const auto mode = runtime_info().active_mode;
    return mode == NvJpegMode::GpuHybrid || mode == NvJpegMode::Hybrid ?
           BackendTier::GpuCompute : BackendTier::HwFixedFunction;
}

} // namespace litejpeg
