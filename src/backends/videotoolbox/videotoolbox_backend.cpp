// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "litejpeg/videotoolbox_backend.hpp"

#if defined(LITEJPEG_ENABLE_VIDEOTOOLBOX) && defined(__APPLE__)
#include "platform/compiler.hpp"
#include "platform/dynlib.hpp"
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable: 4324)
#endif
#include "core/parser.hpp"
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif
#include "litejpeg/litejpeg.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <type_traits>
#include <utility>
#include <vector>
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#if defined(__SSSE3__)
#include <tmmintrin.h>
#endif
#endif
#endif

namespace litejpeg {
namespace {

DecodeResult result_for(ErrorCode code, uint32_t height = 0) noexcept {
    DecodeResult r{};
    r.code = code;
    r.actual_backend = BackendId::HwVideoToolbox;
    r.diag.backend = BackendId::HwVideoToolbox;
    if (code == ErrorCode::Ok && height) {
        r.output = {OutputValidity::CompleteFullFrame, height, height};
    }
    return r;
}

#if defined(LITEJPEG_ENABLE_VIDEOTOOLBOX) && defined(__APPLE__)
using CFIndex = ptrdiff_t;
using CFTypeRef = const void*;
using CFDataRef = const void*;
using CFDictionaryRef = const void*;
using CGImageSourceRef = const void*;
using CGImageRef = const void*;
using CGColorSpaceRef = const void*;
using CGContextRef = const void*;

struct CGPoint { double x, y; };
struct CGSize { double width, height; };
struct CGRect { CGPoint origin; CGSize size; };
static_assert(sizeof(void*) == 8 && sizeof(CGRect) == 32);

constexpr uint32_t kCGImageAlphaNone = 0u;
constexpr uint32_t kCGImageAlphaPremultipliedLast = 1u;
constexpr uint32_t kCGImageAlphaPremultipliedFirst = 2u;
constexpr uint32_t kCGBitmapByteOrder32Little = 2u << 12;
constexpr uint32_t kCGBitmapByteOrder32Big = 4u << 12;
constexpr int32_t kCGColorSpaceModelMonochrome = 0;
constexpr int32_t kCGColorSpaceModelRGB = 1;

struct Api {
    detail::DynLib cf, iio, cg, cv;
    CFDataRef (*CFDataCreate)(const void*, const uint8_t*, CFIndex) = nullptr;
    CFDataRef (*CFDataCreateWithBytesNoCopy)(const void*, const uint8_t*, CFIndex, const void*) = nullptr;
    const void* const* kCFAllocatorNull_sym = nullptr;
    void (*CFRelease)(CFTypeRef) = nullptr;
    CFDictionaryRef (*CFDictionaryCreate)(const void*, const void**, const void**, CFIndex, const void*, const void*) = nullptr;
    const void* (*CFNumberCreate)(const void*, CFIndex, const void*) = nullptr;
    const void* kCFTypeDictionaryKeyCallBacks_sym = nullptr;
    const void* kCFTypeDictionaryValueCallBacks_sym = nullptr;
    const void* const* kCFBooleanTrue_sym = nullptr;
    const void* const* kCFBooleanFalse_sym = nullptr;
    CGImageSourceRef (*CGImageSourceCreateWithData)(CFDataRef, CFDictionaryRef) = nullptr;
    CGImageRef (*CGImageSourceCreateImageAtIndex)(CGImageSourceRef, size_t, CFDictionaryRef) = nullptr;
    CGImageRef (*CGImageSourceCreateThumbnailAtIndex)(CGImageSourceRef, size_t, CFDictionaryRef) = nullptr;
    const void* const* kCGImageSourceCreateThumbnailFromImageAlways_sym = nullptr;
    const void* const* kCGImageSourceThumbnailMaxPixelSize_sym = nullptr;
    const void* const* kCGImageSourceCreateThumbnailWithTransform_sym = nullptr;
    size_t (*CGImageGetWidth)(CGImageRef) = nullptr;
    size_t (*CGImageGetHeight)(CGImageRef) = nullptr;
    CGColorSpaceRef (*CGImageGetColorSpace)(CGImageRef) = nullptr;
    int32_t (*CGColorSpaceGetModel)(CGColorSpaceRef) = nullptr;
    CGColorSpaceRef (*CGColorSpaceCreateDeviceRGB)() = nullptr;
    CGColorSpaceRef (*CGColorSpaceCreateDeviceGray)() = nullptr;
    void (*CGColorSpaceRelease)(CGColorSpaceRef) = nullptr;
    CGContextRef (*CGBitmapContextCreate)(void*, size_t, size_t, size_t, size_t, CGColorSpaceRef, uint32_t) = nullptr;
    void (*CGContextDrawImage)(CGContextRef, CGRect, CGImageRef) = nullptr;
    void (*CGContextRelease)(CGContextRef) = nullptr;

    int32_t (*CVPixelBufferLockBaseAddress)(const void*, uint64_t) = nullptr;
    int32_t (*CVPixelBufferUnlockBaseAddress)(const void*, uint64_t) = nullptr;
    size_t (*CVPixelBufferGetWidth)(const void*) = nullptr;
    size_t (*CVPixelBufferGetHeight)(const void*) = nullptr;
    uint32_t (*CVPixelBufferGetPixelFormatType)(const void*) = nullptr;
    uint8_t (*CVPixelBufferIsPlanar)(const void*) = nullptr;
    size_t (*CVPixelBufferGetPlaneCount)(const void*) = nullptr;
    void* (*CVPixelBufferGetBaseAddress)(const void*) = nullptr;
    size_t (*CVPixelBufferGetBytesPerRow)(const void*) = nullptr;
    void* (*CVPixelBufferGetBaseAddressOfPlane)(const void*, size_t) = nullptr;
    size_t (*CVPixelBufferGetBytesPerRowOfPlane)(const void*, size_t) = nullptr;
    size_t (*CVPixelBufferGetWidthOfPlane)(const void*, size_t) = nullptr;
    size_t (*CVPixelBufferGetHeightOfPlane)(const void*, size_t) = nullptr;
    bool thumb_ready = false;
    bool cv_ready = false;

    template <class Ptr>
    static bool bind_data(const detail::DynLib& lib, Ptr& out, const char* name) noexcept {
        static_assert(std::is_pointer_v<Ptr>);
        out = reinterpret_cast<Ptr>(lib.symbol(name));
        return out != nullptr;
    }

    bool can_thumbnail() const noexcept { return thumb_ready; }
    bool has_cv() const noexcept { return cv_ready; }

    bool load() noexcept {
        constexpr const char* cf_names[] = {
            "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation",
            "CoreFoundation"
        };
        constexpr const char* iio_names[] = {
            "/System/Library/Frameworks/ImageIO.framework/ImageIO",
            "ImageIO"
        };
        constexpr const char* cg_names[] = {
            "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics",
            "CoreGraphics"
        };
        constexpr const char* cv_names[] = {
            "/System/Library/Frameworks/CoreVideo.framework/CoreVideo",
            "CoreVideo"
        };
        if (!cf.try_open_any(cf_names) || !iio.try_open_any(iio_names) || !cg.try_open_any(cg_names)) {
            return false;
        }
#define LJ_BIND(lib, sym) lib.bind(sym, #sym)
        if (!(LJ_BIND(cf, CFDataCreate) && LJ_BIND(cf, CFRelease) &&
              LJ_BIND(iio, CGImageSourceCreateWithData) &&
              LJ_BIND(iio, CGImageSourceCreateImageAtIndex) &&
              LJ_BIND(cg, CGImageGetWidth) && LJ_BIND(cg, CGImageGetHeight) &&
              LJ_BIND(cg, CGImageGetColorSpace) && LJ_BIND(cg, CGColorSpaceGetModel) &&
              LJ_BIND(cg, CGColorSpaceCreateDeviceRGB) && LJ_BIND(cg, CGColorSpaceCreateDeviceGray) &&
              LJ_BIND(cg, CGColorSpaceRelease) && LJ_BIND(cg, CGBitmapContextCreate) &&
              LJ_BIND(cg, CGContextDrawImage) && LJ_BIND(cg, CGContextRelease))) {
            return false;
        }
        bind_data(cf, kCFAllocatorNull_sym, "kCFAllocatorNull");
        cf.bind(CFDataCreateWithBytesNoCopy, "CFDataCreateWithBytesNoCopy");

        thumb_ready = LJ_BIND(cf, CFDictionaryCreate) && LJ_BIND(cf, CFNumberCreate) &&
                      bind_data(cf, kCFTypeDictionaryKeyCallBacks_sym, "kCFTypeDictionaryKeyCallBacks") &&
                      bind_data(cf, kCFTypeDictionaryValueCallBacks_sym, "kCFTypeDictionaryValueCallBacks") &&
                      bind_data(cf, kCFBooleanTrue_sym, "kCFBooleanTrue") &&
                      bind_data(cf, kCFBooleanFalse_sym, "kCFBooleanFalse") &&
                      LJ_BIND(iio, CGImageSourceCreateThumbnailAtIndex) &&
                      bind_data(iio, kCGImageSourceCreateThumbnailFromImageAlways_sym, "kCGImageSourceCreateThumbnailFromImageAlways") &&
                      bind_data(iio, kCGImageSourceThumbnailMaxPixelSize_sym, "kCGImageSourceThumbnailMaxPixelSize") &&
                      bind_data(iio, kCGImageSourceCreateThumbnailWithTransform_sym, "kCGImageSourceCreateThumbnailWithTransform");

        if (cv.try_open_any(cv_names)) {
            cv_ready = LJ_BIND(cv, CVPixelBufferLockBaseAddress) &&
                       LJ_BIND(cv, CVPixelBufferUnlockBaseAddress) &&
                       LJ_BIND(cv, CVPixelBufferGetWidth) &&
                       LJ_BIND(cv, CVPixelBufferGetHeight) &&
                       LJ_BIND(cv, CVPixelBufferGetPixelFormatType) &&
                       LJ_BIND(cv, CVPixelBufferIsPlanar) &&
                       LJ_BIND(cv, CVPixelBufferGetPlaneCount) &&
                       LJ_BIND(cv, CVPixelBufferGetBaseAddress) &&
                       LJ_BIND(cv, CVPixelBufferGetBytesPerRow) &&
                       LJ_BIND(cv, CVPixelBufferGetBaseAddressOfPlane) &&
                       LJ_BIND(cv, CVPixelBufferGetBytesPerRowOfPlane) &&
                       LJ_BIND(cv, CVPixelBufferGetWidthOfPlane) &&
                       LJ_BIND(cv, CVPixelBufferGetHeightOfPlane);
        }
#undef LJ_BIND
        return true;
    }
};

struct CFGuard {
    void (*release)(CFTypeRef) = nullptr;
    CFTypeRef ref = nullptr;
    ~CFGuard() noexcept {
        if (ref && release) release(ref);
    }
    CFGuard(const CFGuard&) = delete;
    CFGuard& operator=(const CFGuard&) = delete;
    CFGuard(void (*fn)(CFTypeRef), CFTypeRef r) noexcept : release(fn), ref(r) {}
};

constexpr uint32_t fourcc(char a, char b, char c, char d) noexcept {
    return (static_cast<uint32_t>(static_cast<uint8_t>(a)) << 24) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 8) |
           static_cast<uint32_t>(static_cast<uint8_t>(d));
}

struct CVLockGuard {
    int32_t (*unlock)(const void*, uint64_t) = nullptr;
    const void* buf = nullptr;
    ~CVLockGuard() noexcept {
        if (buf && unlock) (void)unlock(buf, 0u);
    }
    CVLockGuard(const CVLockGuard&) = delete;
    CVLockGuard& operator=(const CVLockGuard&) = delete;
    CVLockGuard(int32_t (*fn)(const void*, uint64_t), const void* b) noexcept : unlock(fn), buf(b) {}
};

bool yuv_planar_sampling_ok(const ImageInfo& info) noexcept {
    if (info.num_components != 3u || info.color_space != ColorSpace::YCbCr) return false;
    const auto& y = info.components[0];
    return (y.h_samp == 1u || y.h_samp == 2u) && (y.v_samp == 1u || y.v_samp == 2u) &&
           info.components[1].h_samp == 1u && info.components[1].v_samp == 1u &&
           info.components[2].h_samp == 1u && info.components[2].v_samp == 1u;
}

bool supported_format(PixelFormat fmt) noexcept {
    switch (fmt) {
        case PixelFormat::RGB24:
        case PixelFormat::BGR24:
        case PixelFormat::RGBA32:
        case PixelFormat::BGRA32:
        case PixelFormat::Gray8:
        case PixelFormat::PlanarYCbCr8:
        case PixelFormat::NV12:
        case PixelFormat::NV21:
            return true;
        case PixelFormat::CMYK32:
        case PixelFormat::RGB48:
        case PixelFormat::Gray16:
            return false;
    }
    return false;
}

bool eligible(const VideoToolboxRuntimeInfo& rt, const Api& api, const ImageInfo& info,
              const DecodeOptions& opt, OutputKind kind) noexcept {
    if (!rt.available) return false;
    if (kind == OutputKind::Device && !api.has_cv()) return false;
    if (kind != OutputKind::Host && kind != OutputKind::Device) return false;
    if (opt.force_backend != BackendId::Auto && opt.force_backend != BackendId::HwVideoToolbox) return false;
    if (opt.strict_bit_exact_mode && opt.force_backend == BackendId::Auto) return false;
    if (opt.cancel_flag || opt.cancel_callback || opt.idct != IdctMode::ISlow ||
        (opt.auto_orient && info.exif_orientation >= 2u) ||
        info.is_arithmetic || info.is_lossless ||
        !opt.region.empty() || opt.region.x || opt.region.y) {
        return false;
    }
    if (opt.scale != ScaleFactor::Scale1_1 && !api.can_thumbnail()) return false;
    if (!supported_format(opt.format) || info.precision != 8 || !info.width || !info.height ||
        !info.is_baseline || info.is_progressive || info.scan_count > 1u) {
        return false;
    }
    if (opt.format == PixelFormat::PlanarYCbCr8) {
        return yuv_planar_sampling_ok(info);
    }
    if (info.num_components == 1u) return info.color_space == ColorSpace::Grayscale;
    if (info.num_components == 3u) {
        return info.color_space == ColorSpace::YCbCr || info.color_space == ColorSpace::Rgb;
    }
    return false;
}

size_t bytes_per_pixel(PixelFormat fmt) noexcept {
    if (fmt == PixelFormat::Gray8 || fmt == PixelFormat::PlanarYCbCr8 ||
        fmt == PixelFormat::NV12 || fmt == PixelFormat::NV21) {
        return 1u;
    }
    if (fmt == PixelFormat::RGB24 || fmt == PixelFormat::BGR24) return 3u;
    return 4u;
}

inline void convert_gray_to_rgb3_row(const uint8_t* src_row, uint8_t* dst_row, uint32_t width) noexcept {
    uint32_t x = 0u;
#if defined(__aarch64__) || defined(_M_ARM64)
    for (; x + 16u <= width; x += 16u) {
        const uint8x16_t v = vld1q_u8(src_row + x);
        const uint8x16x3_t p{{v, v, v}};
        vst3q_u8(dst_row + 3u * x, p);
    }
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__SSSE3__)
    const __m128i m0 = _mm_setr_epi8(0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5);
    const __m128i m1 = _mm_setr_epi8(5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10);
    const __m128i m2 = _mm_setr_epi8(10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15);
    for (; x + 16u <= width; x += 16u) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_row + x));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_row + 3u * x + 0u), _mm_shuffle_epi8(v, m0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_row + 3u * x + 16u), _mm_shuffle_epi8(v, m1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_row + 3u * x + 32u), _mm_shuffle_epi8(v, m2));
    }
#endif
    for (; x < width; ++x) {
        const uint8_t v = src_row[x];
        dst_row[3u * x + 0u] = v;
        dst_row[3u * x + 1u] = v;
        dst_row[3u * x + 2u] = v;
    }
}

inline void convert_gray_to_rgba4_row(const uint8_t* src_row, uint8_t* dst_row, uint32_t width) noexcept {
    uint32_t x = 0u;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t alpha = vdupq_n_u8(255u);
    for (; x + 16u <= width; x += 16u) {
        const uint8x16_t v = vld1q_u8(src_row + x);
        const uint8x16x4_t p{{v, v, v, alpha}};
        vst4q_u8(dst_row + 4u * x, p);
    }
#elif defined(__x86_64__) || defined(_M_X64)
    const __m128i alpha = _mm_set1_epi8(static_cast<char>(0xFF));
    for (; x + 16u <= width; x += 16u) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_row + x));
        const __m128i lo_vv = _mm_unpacklo_epi8(v, v);
        const __m128i lo_va = _mm_unpacklo_epi8(v, alpha);
        const __m128i hi_vv = _mm_unpackhi_epi8(v, v);
        const __m128i hi_va = _mm_unpackhi_epi8(v, alpha);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_row + 4u * x + 0u), _mm_unpacklo_epi16(lo_vv, lo_va));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_row + 4u * x + 16u), _mm_unpackhi_epi16(lo_vv, lo_va));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_row + 4u * x + 32u), _mm_unpacklo_epi16(hi_vv, hi_va));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_row + 4u * x + 48u), _mm_unpackhi_epi16(hi_vv, hi_va));
    }
#endif
    for (; x < width; ++x) {
        const uint8_t v = src_row[x];
        dst_row[4u * x + 0u] = v;
        dst_row[4u * x + 1u] = v;
        dst_row[4u * x + 2u] = v;
        dst_row[4u * x + 3u] = 255u;
    }
}

inline void convert_rgba4_to_rgb3_row(const uint8_t* src_row, uint8_t* dst_row, uint32_t width) noexcept {
    uint32_t x = 0u;
#if defined(__aarch64__) || defined(_M_ARM64)
    for (; x + 16u <= width; x += 16u) {
        const uint8x16x4_t s = vld4q_u8(src_row + 4u * x);
        const uint8x16x3_t d{{s.val[0], s.val[1], s.val[2]}};
        vst3q_u8(dst_row + 3u * x, d);
    }
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__SSSE3__)
    const __m128i sh = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    for (; x + 16u <= width; x += 16u) {
        const __m128i c0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_row + 4u * x + 0u)), sh);
        const __m128i c1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_row + 4u * x + 16u)), sh);
        const __m128i c2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_row + 4u * x + 32u)), sh);
        const __m128i c3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_row + 4u * x + 48u)), sh);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_row + 3u * x + 0u), _mm_or_si128(c0, _mm_slli_si128(c1, 12)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_row + 3u * x + 16u), _mm_or_si128(_mm_srli_si128(c1, 4), _mm_slli_si128(c2, 8)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_row + 3u * x + 32u), _mm_or_si128(_mm_srli_si128(c2, 8), _mm_slli_si128(c3, 4)));
    }
#endif
    for (; x < width; ++x) {
        dst_row[3u * x + 0u] = src_row[4u * x + 0u];
        dst_row[3u * x + 1u] = src_row[4u * x + 1u];
        dst_row[3u * x + 2u] = src_row[4u * x + 2u];
    }
}

inline void convert_rgba4_to_gray8_row(const uint8_t* src_row, uint8_t* dst_row, uint32_t width) noexcept {
    uint32_t x = 0u;
#if defined(__aarch64__) || defined(_M_ARM64)
    auto gray4 = [](uint16x4_t r, uint16x4_t g, uint16x4_t b) noexcept {
        uint32x4_t sum = vdupq_n_u32(32768u);
        sum = vmlal_n_u16(sum, r, 19595u);
        sum = vmlal_n_u16(sum, g, 38470u);
        sum = vmlal_n_u16(sum, b, 7471u);
        return vshrn_n_u32(sum, 16);
    };
    for (; x + 16u <= width; x += 16u) {
        const uint8x16x4_t s = vld4q_u8(src_row + 4u * x);
        const uint16x8_t r_lo = vmovl_u8(vget_low_u8(s.val[0])), r_hi = vmovl_u8(vget_high_u8(s.val[0]));
        const uint16x8_t g_lo = vmovl_u8(vget_low_u8(s.val[1])), g_hi = vmovl_u8(vget_high_u8(s.val[1]));
        const uint16x8_t b_lo = vmovl_u8(vget_low_u8(s.val[2])), b_hi = vmovl_u8(vget_high_u8(s.val[2]));
        const uint16x8_t lo16 = vcombine_u16(gray4(vget_low_u16(r_lo), vget_low_u16(g_lo), vget_low_u16(b_lo)),
                                             gray4(vget_high_u16(r_lo), vget_high_u16(g_lo), vget_high_u16(b_lo)));
        const uint16x8_t hi16 = vcombine_u16(gray4(vget_low_u16(r_hi), vget_low_u16(g_hi), vget_low_u16(b_hi)),
                                             gray4(vget_high_u16(r_hi), vget_high_u16(g_hi), vget_high_u16(b_hi)));
        vst1q_u8(dst_row + x, vcombine_u8(vmovn_u16(lo16), vmovn_u16(hi16)));
    }
#elif defined(__x86_64__) || defined(_M_X64)
    const __m128i mask_00ff = _mm_set1_epi16(0x00FF);
    const __m128i mask_lo32 = _mm_set1_epi32(0x0000FFFF);
    const __m128i coeff_rb = _mm_set1_epi32(19595 | (7471 << 16));
    const __m128i coeff_g = _mm_set1_epi16(19235);
    const __m128i bias = _mm_set1_epi32(32768);
    auto y4 = [&](__m128i px) noexcept {
        const __m128i rb = _mm_and_si128(px, mask_00ff);
        const __m128i g0 = _mm_and_si128(_mm_srli_epi16(px, 8), mask_lo32);
        const __m128i gg = _mm_or_si128(g0, _mm_slli_epi32(g0, 16));
        const __m128i sum = _mm_add_epi32(_mm_add_epi32(_mm_madd_epi16(rb, coeff_rb), _mm_madd_epi16(gg, coeff_g)), bias);
        return _mm_srli_epi32(sum, 16);
    };
    for (; x + 8u <= width; x += 8u) {
        const __m128i y03 = y4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_row + 4u * x)));
        const __m128i y47 = y4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_row + 4u * x + 16u)));
        const __m128i p16 = _mm_packs_epi32(y03, y47);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_row + x), _mm_packus_epi16(p16, p16));
    }
#endif
    for (; x < width; ++x) {
        const uint32_t r = src_row[4u * x + 0u];
        const uint32_t g = src_row[4u * x + 1u];
        const uint32_t b = src_row[4u * x + 2u];
        dst_row[x] = static_cast<uint8_t>((19595u * r + 38470u * g + 7471u * b + 32768u) >> 16);
    }
}

inline void rgb_to_cbcr(int32_t r, int32_t g, int32_t b, uint8_t& cb, uint8_t& cr) noexcept {
    cb = detail::clamp_u8((-11058 * r - 21710 * g + 32768 * b + 8421376) >> 16);
    cr = detail::clamp_u8((32768 * r - 27439 * g - 5329 * b + 8421376) >> 16);
}

inline void convert_rgba4_to_planar_or_nv(const uint8_t* rgba, size_t src_stride, uint32_t width, uint32_t height,
                                          PixelFormat fmt, const ImageInfo& info, HostSurface& dst) noexcept {
    for (uint32_t y = 0u; y < height; ++y) {
        const uint8_t* src_row = rgba + static_cast<size_t>(y) * src_stride;
        uint8_t* y_row = dst.planes[0].data + static_cast<size_t>(y) * dst.planes[0].stride_bytes;
        convert_rgba4_to_gray8_row(src_row, y_row, width);
    }

    const uint32_t h_shift = (fmt == PixelFormat::PlanarYCbCr8 && info.components[0].h_samp == 1u) ? 0u : 1u;
    const uint32_t v_shift = (fmt == PixelFormat::PlanarYCbCr8 && info.components[0].v_samp == 1u) ? 0u : 1u;
    const uint32_t cw = dst.planes[1].width >> ((fmt == PixelFormat::NV12 || fmt == PixelFormat::NV21) ? 1u : 0u);
    const uint32_t ch = dst.planes[1].height;
    const bool semi = (fmt == PixelFormat::NV12 || fmt == PixelFormat::NV21);
    const bool is_nv21 = (fmt == PixelFormat::NV21);

    for (uint32_t cy = 0u; cy < ch; ++cy) {
        const uint32_t y0 = cy << v_shift;
        const uint32_t y1 = (v_shift && (y0 + 1u < height)) ? (y0 + 1u) : y0;
        const uint8_t* r0 = rgba + static_cast<size_t>(y0) * src_stride;
        const uint8_t* r1 = rgba + static_cast<size_t>(y1) * src_stride;
        if (semi) {
            uint8_t* uv = dst.planes[1].data + static_cast<size_t>(cy) * dst.planes[1].stride_bytes;
            for (uint32_t cx = 0u; cx < cw; ++cx) {
                const uint32_t x0 = cx << h_shift;
                const uint32_t x1 = (h_shift && (x0 + 1u < width)) ? (x0 + 1u) : x0;
                const int32_t r = (static_cast<int32_t>(r0[4u * x0 + 0u]) + r0[4u * x1 + 0u] +
                                   r1[4u * x0 + 0u] + r1[4u * x1 + 0u] + 2) >> 2;
                const int32_t g = (static_cast<int32_t>(r0[4u * x0 + 1u]) + r0[4u * x1 + 1u] +
                                   r1[4u * x0 + 1u] + r1[4u * x1 + 1u] + 2) >> 2;
                const int32_t b = (static_cast<int32_t>(r0[4u * x0 + 2u]) + r0[4u * x1 + 2u] +
                                   r1[4u * x0 + 2u] + r1[4u * x1 + 2u] + 2) >> 2;
                uint8_t cb = 128u, cr = 128u;
                rgb_to_cbcr(r, g, b, cb, cr);
                uv[2u * cx + 0u] = is_nv21 ? cr : cb;
                uv[2u * cx + 1u] = is_nv21 ? cb : cr;
            }
        } else {
            uint8_t* cb_row = dst.planes[1].data + static_cast<size_t>(cy) * dst.planes[1].stride_bytes;
            uint8_t* cr_row = dst.planes[2].data + static_cast<size_t>(cy) * dst.planes[2].stride_bytes;
            for (uint32_t cx = 0u; cx < cw; ++cx) {
                const uint32_t x0 = cx << h_shift;
                const uint32_t x1 = (h_shift && (x0 + 1u < width)) ? (x0 + 1u) : x0;
                const int32_t r = (static_cast<int32_t>(r0[4u * x0 + 0u]) + r0[4u * x1 + 0u] +
                                   r1[4u * x0 + 0u] + r1[4u * x1 + 0u] + 2) >> 2;
                const int32_t g = (static_cast<int32_t>(r0[4u * x0 + 1u]) + r0[4u * x1 + 1u] +
                                   r1[4u * x0 + 1u] + r1[4u * x1 + 1u] + 2) >> 2;
                const int32_t b = (static_cast<int32_t>(r0[4u * x0 + 2u]) + r0[4u * x1 + 2u] +
                                   r1[4u * x0 + 2u] + r1[4u * x1 + 2u] + 2) >> 2;
                rgb_to_cbcr(r, g, b, cb_row[cx], cr_row[cx]);
            }
        }
    }
}
#endif

} // namespace

#if defined(LITEJPEG_ENABLE_VIDEOTOOLBOX) && defined(__APPLE__)
struct VideoToolboxBackend::Impl {
    Api api{};
    VideoToolboxConfig config{};
    VideoToolboxRuntimeInfo runtime{};
    mutable std::mutex scratch_mu{};
    mutable std::vector<std::pair<std::unique_ptr<uint8_t[]>, size_t>> scratch_pool{};
    static inline std::shared_mutex lifetime;

    struct ScratchLease {
        const Impl* owner = nullptr;
        std::unique_ptr<uint8_t[]> buf{};
        size_t cap = 0u;

        ScratchLease(const Impl* o, std::unique_ptr<uint8_t[]> b, size_t c) noexcept
            : owner(o), buf(std::move(b)), cap(c) {}
        ScratchLease(ScratchLease&& o) noexcept
            : owner(o.owner), buf(std::move(o.buf)), cap(o.cap) {
            o.owner = nullptr;
            o.cap = 0u;
        }
        ScratchLease(const ScratchLease&) = delete;
        ScratchLease& operator=(const ScratchLease&) = delete;
        ScratchLease& operator=(ScratchLease&&) = delete;

        ~ScratchLease() noexcept {
            if (!owner || !buf) return;
            std::lock_guard<std::mutex> lk(owner->scratch_mu);
            if (owner->scratch_pool.size() < 4u) {
                owner->scratch_pool.emplace_back(std::move(buf), cap);
            } else {
                auto smallest = std::min_element(owner->scratch_pool.begin(), owner->scratch_pool.end(),
                    [](const auto& a, const auto& b) { return a.second < b.second; });
                if (smallest != owner->scratch_pool.end() && smallest->second < cap) {
                    *smallest = {std::move(buf), cap};
                }
            }
        }
    };

    ScratchLease acquire_scratch(size_t need) const noexcept {
        ScratchLease lease{this, nullptr, 0u};
        {
            std::lock_guard<std::mutex> lk(scratch_mu);
            size_t best_idx = scratch_pool.size();
            for (size_t i = 0u; i < scratch_pool.size(); ++i) {
                if (scratch_pool[i].second >= need &&
                    (best_idx == scratch_pool.size() || scratch_pool[i].second < scratch_pool[best_idx].second)) {
                    best_idx = i;
                }
            }
            if (best_idx < scratch_pool.size()) {
                lease.buf = std::move(scratch_pool[best_idx].first);
                lease.cap = scratch_pool[best_idx].second;
                scratch_pool.erase(scratch_pool.begin() + static_cast<ptrdiff_t>(best_idx));
                return lease;
            }
        }
        lease.buf.reset(new (std::nothrow) uint8_t[need]);
        if (lease.buf) lease.cap = need;
        return lease;
    }

    static Impl* open(VideoToolboxConfig cfg) noexcept {
        std::unique_ptr<Impl> p(new (std::nothrow) Impl{});
        if (!p || !p->api.load()) return nullptr;
        p->config = cfg;
        p->runtime.available = true;
#if defined(__aarch64__) || defined(_M_ARM64)
        p->runtime.apple_silicon = true;
#else
        p->runtime.apple_silicon = false;
#endif
        return p.release();
    }

    DecodeResult decode_host(std::span<const uint8_t> src, const ImageInfo& info,
                             const DecodeOptions& opt, HostSurface& dst) const noexcept {
        if (!eligible(runtime, api, info, opt, OutputKind::Host)) return result_for(ErrorCode::UnsupportedFeature);
        if (src.empty()) return result_for(ErrorCode::InvalidHeader);
        const OutputLayout layout = compute_output_layout(info, opt);
        if (!layout.num_planes || dst.format != opt.format || dst.num_planes != layout.num_planes) {
            return result_for(ErrorCode::InvalidArgument);
        }
        const uint32_t out_w = layout.width;
        const uint32_t out_h = layout.height;
        const size_t bpp = bytes_per_pixel(opt.format);
        for (uint8_t p = 0u; p < layout.num_planes; ++p) {
            HostPlane& plane = dst.planes[p];
            const size_t row_bytes = static_cast<size_t>(layout.planes[p].width) * bpp;
            const size_t stride = plane.stride_bytes ? plane.stride_bytes : row_bytes;
            if (!plane.data || !layout.planes[p].height || stride < row_bytes) {
                return result_for(ErrorCode::InvalidArgument);
            }
            size_t need = 0;
            if (!detail::checked_mul_size(stride, layout.planes[p].height - 1u, need) ||
                !detail::checked_add_size(need, row_bytes, need)) {
                return result_for(ErrorCode::LimitExceeded);
            }
            if (need > plane.size_bytes) return result_for(ErrorCode::OutputBufferTooSmall);
        }
        if (opt.is_cancelled()) return result_for(ErrorCode::Cancelled);

        const CFDataRef raw_cf = (api.CFDataCreateWithBytesNoCopy && api.kCFAllocatorNull_sym)
            ? api.CFDataCreateWithBytesNoCopy(nullptr, src.data(), static_cast<CFIndex>(src.size()), *api.kCFAllocatorNull_sym)
            : api.CFDataCreate(nullptr, src.data(), static_cast<CFIndex>(src.size()));
        CFGuard cf_data(api.CFRelease, raw_cf);
        if (!cf_data.ref) return result_for(ErrorCode::OutOfMemory);
        CFGuard img_src(api.CFRelease, api.CGImageSourceCreateWithData(cf_data.ref, nullptr));
        if (!img_src.ref) return result_for(ErrorCode::CorruptEntropy);

        CGImageRef raw_img = nullptr;
        if (opt.scale == ScaleFactor::Scale1_1) {
            raw_img = api.CGImageSourceCreateImageAtIndex(img_src.ref, 0u, nullptr);
        } else {
            const int32_t max_px = static_cast<int32_t>((std::max)(out_w, out_h));
            CFGuard num_ref(api.CFRelease, api.CFNumberCreate(nullptr, 3, &max_px));
            if (!num_ref.ref) return result_for(ErrorCode::OutOfMemory);
            const void* keys[3]{
                *api.kCGImageSourceCreateThumbnailFromImageAlways_sym,
                *api.kCGImageSourceThumbnailMaxPixelSize_sym,
                *api.kCGImageSourceCreateThumbnailWithTransform_sym
            };
            const void* vals[3]{
                *api.kCFBooleanTrue_sym,
                num_ref.ref,
                *api.kCFBooleanFalse_sym
            };
            CFGuard thumb_opts(api.CFRelease, api.CFDictionaryCreate(
                nullptr, keys, vals, 3, api.kCFTypeDictionaryKeyCallBacks_sym, api.kCFTypeDictionaryValueCallBacks_sym));
            if (!thumb_opts.ref) return result_for(ErrorCode::OutOfMemory);
            raw_img = api.CGImageSourceCreateThumbnailAtIndex(img_src.ref, 0u, thumb_opts.ref);
        }
        CFGuard cg_img(api.CFRelease, raw_img);
        if (!cg_img.ref) return result_for(ErrorCode::CorruptEntropy);

        const size_t decoded_w = api.CGImageGetWidth(cg_img.ref);
        const size_t decoded_h = api.CGImageGetHeight(cg_img.ref);
        auto close_dim = [](size_t a, uint32_t b) noexcept {
            return (a >= b) ? (a - b <= 1u) : (b - a <= 1u);
        };
        if (opt.scale == ScaleFactor::Scale1_1) {
            if (decoded_w != info.width || decoded_h != info.height) {
                return result_for(ErrorCode::UnsupportedFeature);
            }
        } else if (!close_dim(decoded_w, out_w) || !close_dim(decoded_h, out_h)) {
            return result_for(ErrorCode::UnsupportedFeature);
        }
        if (opt.is_cancelled()) return result_for(ErrorCode::Cancelled);

        const bool src_gray = (info.num_components == 1u);
        CGColorSpaceRef img_cs = api.CGImageGetColorSpace(cg_img.ref);
        const int32_t want_model = src_gray ? kCGColorSpaceModelMonochrome : kCGColorSpaceModelRGB;
        CGColorSpaceRef fallback_cs = (img_cs && api.CGColorSpaceGetModel(img_cs) == want_model)
            ? nullptr
            : (src_gray ? api.CGColorSpaceCreateDeviceGray() : api.CGColorSpaceCreateDeviceRGB());
        CFGuard cs_guard(api.CGColorSpaceRelease, fallback_cs);
        CGColorSpaceRef use_cs = fallback_cs ? fallback_cs : img_cs;
        if (!use_cs) return result_for(ErrorCode::BackendUnavailable);

        const bool use_bgr = (opt.format == PixelFormat::BGR24 || opt.format == PixelFormat::BGRA32);
        const uint32_t bitmap_info = src_gray ? kCGImageAlphaNone
            : (use_bgr ? (kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little)
                       : (kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big));
        const size_t ctx_bpp = src_gray ? 1u : 4u;
        const size_t row0_bytes = static_cast<size_t>(layout.planes[0].width) * bpp;
        const size_t stride0 = dst.planes[0].stride_bytes ? dst.planes[0].stride_bytes : row0_bytes;
        const bool direct_target = src_gray
            ? (opt.format == PixelFormat::Gray8 || opt.format == PixelFormat::NV12 || opt.format == PixelFormat::NV21)
            : (opt.format == PixelFormat::RGBA32 || opt.format == PixelFormat::BGRA32);
        CGContextRef direct_ctx = direct_target
            ? api.CGBitmapContextCreate(dst.planes[0].data, out_w, out_h, 8u, stride0, use_cs, bitmap_info)
            : nullptr;
        const CGRect rect{{0.0, 0.0}, {static_cast<double>(out_w), static_cast<double>(out_h)}};
        if (direct_ctx) {
            {
                CFGuard ctx_guard(api.CGContextRelease, direct_ctx);
                api.CGContextDrawImage(direct_ctx, rect, cg_img.ref);
            }
            if (src_gray && (opt.format == PixelFormat::NV12 || opt.format == PixelFormat::NV21)) {
                const size_t uv_row = layout.planes[1].width;
                const size_t uv_stride = dst.planes[1].stride_bytes ? dst.planes[1].stride_bytes : uv_row;
                for (uint32_t y = 0u; y < layout.planes[1].height; ++y) {
                    std::memset(dst.planes[1].data + static_cast<size_t>(y) * uv_stride, 128, uv_row);
                }
            }
        } else {
            size_t scratch_stride = 0;
            size_t scratch_bytes = 0;
            if (!detail::checked_mul_size(static_cast<size_t>(out_w), ctx_bpp, scratch_stride) ||
                !detail::align_up_size(scratch_stride, 16u, scratch_stride) ||
                !detail::checked_mul_size(scratch_stride, out_h, scratch_bytes)) {
                return result_for(ErrorCode::LimitExceeded);
            }
            if (opt.limits.max_memory_bytes && scratch_bytes > opt.limits.max_memory_bytes) {
                return result_for(ErrorCode::LimitExceeded);
            }
            ScratchLease lease = acquire_scratch(scratch_bytes);
            if (!lease.buf) return result_for(ErrorCode::OutOfMemory);
            CGContextRef tmp_ctx = api.CGBitmapContextCreate(
                lease.buf.get(), out_w, out_h, 8u, scratch_stride, use_cs, bitmap_info);
            if (!tmp_ctx) return result_for(ErrorCode::BackendUnavailable);
            {
                CFGuard ctx_guard(api.CGContextRelease, tmp_ctx);
                api.CGContextDrawImage(tmp_ctx, rect, cg_img.ref);
            }
            if (!src_gray && (opt.format == PixelFormat::PlanarYCbCr8 ||
                              opt.format == PixelFormat::NV12 || opt.format == PixelFormat::NV21)) {
                HostSurface out_view = dst;
                for (uint8_t p = 0u; p < layout.num_planes; ++p) {
                    out_view.planes[p].width = layout.planes[p].width;
                    out_view.planes[p].height = layout.planes[p].height;
                    if (!out_view.planes[p].stride_bytes) out_view.planes[p].stride_bytes = layout.planes[p].width;
                }
                convert_rgba4_to_planar_or_nv(lease.buf.get(), scratch_stride, out_w, out_h, opt.format, info, out_view);
            } else {
                for (uint32_t y = 0; y < out_h; ++y) {
                    const uint8_t* src_row = lease.buf.get() + static_cast<size_t>(y) * scratch_stride;
                    uint8_t* dst_row = dst.planes[0].data + static_cast<size_t>(y) * stride0;
                    if (src_gray) {
                        if (opt.format == PixelFormat::Gray8 || opt.format == PixelFormat::NV12 ||
                            opt.format == PixelFormat::NV21) {
                            std::memcpy(dst_row, src_row, out_w);
                        } else if (opt.format == PixelFormat::RGB24 || opt.format == PixelFormat::BGR24) {
                            convert_gray_to_rgb3_row(src_row, dst_row, out_w);
                        } else {
                            convert_gray_to_rgba4_row(src_row, dst_row, out_w);
                        }
                    } else if (opt.format == PixelFormat::RGB24 || opt.format == PixelFormat::BGR24) {
                        convert_rgba4_to_rgb3_row(src_row, dst_row, out_w);
                    } else if (opt.format == PixelFormat::RGBA32 || opt.format == PixelFormat::BGRA32) {
                        std::memcpy(dst_row, src_row, static_cast<size_t>(out_w) * 4u);
                    } else {
                        convert_rgba4_to_gray8_row(src_row, dst_row, out_w);
                    }
                }
                if (src_gray && (opt.format == PixelFormat::NV12 || opt.format == PixelFormat::NV21)) {
                    const size_t uv_row = layout.planes[1].width;
                    const size_t uv_stride = dst.planes[1].stride_bytes ? dst.planes[1].stride_bytes : uv_row;
                    for (uint32_t y = 0u; y < layout.planes[1].height; ++y) {
                        std::memset(dst.planes[1].data + static_cast<size_t>(y) * uv_stride, 128, uv_row);
                    }
                }
            }
        }
        for (uint8_t p = 0u; p < layout.num_planes; ++p) {
            const size_t rbytes = static_cast<size_t>(layout.planes[p].width) * bpp;
            dst.planes[p].width = layout.planes[p].width;
            dst.planes[p].height = layout.planes[p].height;
            if (!dst.planes[p].stride_bytes) dst.planes[p].stride_bytes = rbytes;
        }
        return result_for(ErrorCode::Ok, out_h);
    }

    DecodeResult decode_device(std::span<const uint8_t> src, const ImageInfo& info,
                               const DecodeOptions& opt, DeviceSurface& dst) const noexcept {
        if (!eligible(runtime, api, info, opt, OutputKind::Device)) return result_for(ErrorCode::UnsupportedFeature);
        if (src.empty()) return result_for(ErrorCode::InvalidHeader);
        if (dst.handle_type != DeviceHandleType::CvPixelBuffer || dst.handle == 0u || dst.format != opt.format) {
            return result_for(ErrorCode::InvalidArgument);
        }
        const OutputLayout layout = compute_output_layout(info, opt);
        if (!layout.num_planes) return result_for(ErrorCode::InvalidArgument);

        const void* cv_buf = reinterpret_cast<const void*>(static_cast<uintptr_t>(dst.handle));
        const size_t w = api.CVPixelBufferGetWidth(cv_buf);
        const size_t h = api.CVPixelBufferGetHeight(cv_buf);
        if (w != layout.width || h != layout.height) return result_for(ErrorCode::InvalidArgument);

        const uint32_t cv_fmt = api.CVPixelBufferGetPixelFormatType(cv_buf);
        bool fmt_ok = false;
        switch (opt.format) {
            case PixelFormat::RGB24:  fmt_ok = (cv_fmt == 24u); break;
            case PixelFormat::BGR24:  fmt_ok = (cv_fmt == fourcc('2', '4', 'B', 'G')); break;
            case PixelFormat::RGBA32: fmt_ok = (cv_fmt == fourcc('R', 'G', 'B', 'A')); break;
            case PixelFormat::BGRA32: fmt_ok = (cv_fmt == fourcc('B', 'G', 'R', 'A')); break;
            case PixelFormat::Gray8:  fmt_ok = (cv_fmt == fourcc('L', '0', '0', '8')); break;
            case PixelFormat::NV12:
                fmt_ok = (cv_fmt == fourcc('4', '2', '0', 'f') || cv_fmt == fourcc('4', '2', '0', 'v'));
                break;
            case PixelFormat::PlanarYCbCr8:
                fmt_ok = (info.components[0].h_samp == 2u && info.components[0].v_samp == 2u) &&
                         (cv_fmt == fourcc('f', '4', '2', '0') || cv_fmt == fourcc('y', '4', '2', '0'));
                break;
            case PixelFormat::NV21:
            case PixelFormat::CMYK32:
            case PixelFormat::RGB48:
            case PixelFormat::Gray16:
                fmt_ok = false;
                break;
        }
        if (!fmt_ok) return result_for(ErrorCode::InvalidArgument);

        if (api.CVPixelBufferLockBaseAddress(cv_buf, 0u) != 0) return result_for(ErrorCode::BackendUnavailable);
        CVLockGuard lock_guard(api.CVPixelBufferUnlockBaseAddress, cv_buf);

        HostSurface view{};
        view.format = opt.format;
        view.num_planes = layout.num_planes;
        const size_t bpp = bytes_per_pixel(opt.format);
        if (layout.num_planes == 1u) {
            if (api.CVPixelBufferIsPlanar(cv_buf)) return result_for(ErrorCode::InvalidArgument);
            uint8_t* base = static_cast<uint8_t*>(api.CVPixelBufferGetBaseAddress(cv_buf));
            const size_t stride = api.CVPixelBufferGetBytesPerRow(cv_buf);
            const size_t row_bytes = static_cast<size_t>(layout.planes[0].width) * bpp;
            size_t need = 0;
            if (!base || stride < row_bytes ||
                !detail::checked_mul_size(stride, layout.planes[0].height, need)) {
                return result_for(ErrorCode::InvalidArgument);
            }
            view.planes[0] = {base, need, stride, layout.planes[0].width, layout.planes[0].height};
        } else {
            if (!api.CVPixelBufferIsPlanar(cv_buf) || api.CVPixelBufferGetPlaneCount(cv_buf) < layout.num_planes) {
                return result_for(ErrorCode::InvalidArgument);
            }
            for (uint8_t p = 0u; p < layout.num_planes; ++p) {
                uint8_t* base = static_cast<uint8_t*>(api.CVPixelBufferGetBaseAddressOfPlane(cv_buf, p));
                const size_t stride = api.CVPixelBufferGetBytesPerRowOfPlane(cv_buf, p);
                const size_t ph = api.CVPixelBufferGetHeightOfPlane(cv_buf, p);
                const size_t pw = api.CVPixelBufferGetWidthOfPlane(cv_buf, p);
                const size_t expected_pw = (opt.format == PixelFormat::NV12 && p == 1u)
                    ? (layout.planes[1].width / 2u) : layout.planes[p].width;
                const size_t row_bytes = static_cast<size_t>(layout.planes[p].width);
                size_t need = 0;
                if (!base || pw < expected_pw || ph != layout.planes[p].height || stride < row_bytes ||
                    !detail::checked_mul_size(stride, ph, need)) {
                    return result_for(ErrorCode::InvalidArgument);
                }
                view.planes[p] = {base, need, stride, layout.planes[p].width, layout.planes[p].height};
            }
        }
        const DecodeResult dr = decode_host(src, info, opt, view);
        if (dr.ok()) {
            dst.width = layout.width;
            dst.height = layout.height;
            dst.pitch_bytes = static_cast<uint32_t>(view.planes[0].stride_bytes);
        }
        return dr;
    }
};

VideoToolboxBackend::VideoToolboxBackend(VideoToolboxConfig cfg) noexcept : impl_(Impl::open(cfg)) {}

void VideoToolboxBackend::close() noexcept {
    std::unique_lock<std::shared_mutex> lock(Impl::lifetime);
    delete std::exchange(impl_, nullptr);
}

bool VideoToolboxBackend::is_available() const noexcept {
    return runtime_info().available;
}

VideoToolboxRuntimeInfo VideoToolboxBackend::runtime_info() const noexcept {
    std::shared_lock<std::shared_mutex> lock(Impl::lifetime);
    return impl_ ? impl_->runtime : VideoToolboxRuntimeInfo{};
}

bool VideoToolboxBackend::supports(const ImageInfo& info, const DecodeOptions& opt, OutputKind kind) const noexcept {
    std::shared_lock<std::shared_mutex> lock(Impl::lifetime);
    return impl_ && eligible(impl_->runtime, impl_->api, info, opt, kind);
}

BackendCostEstimate VideoToolboxBackend::estimate_cost(const ImageInfo& info, const DecodeOptions& opt,
                                                       OutputKind kind, size_t batch_size,
                                                       RoutePolicy) const noexcept {
    std::shared_lock<std::shared_mutex> lock(Impl::lifetime);
    if (!impl_ || !eligible(impl_->runtime, impl_->api, info, opt, kind)) return {};
    const size_t n = std::max<size_t>(batch_size, 1u);
    const double mp = (static_cast<double>(info.width) * info.height) / 1e6;
    BackendCostEstimate est{};
    est.supported = true;
    est.estimated_microseconds = 120.0 / static_cast<double>(n) + mp * (impl_->runtime.apple_silicon ? 650.0 : 1200.0);
    return est;
}

DecodeResult VideoToolboxBackend::decode_surface(std::span<const uint8_t> src, const ImageInfo& info,
                                                 const DecodeOptions& opt, OutputSurface& dst) noexcept {
    std::shared_lock<std::shared_mutex> lock(Impl::lifetime);
    if (!impl_) return result_for(ErrorCode::BackendUnavailable);
    if (dst.kind == OutputKind::Device) return impl_->decode_device(src, info, opt, dst.device);
    if (dst.kind != OutputKind::Host) return result_for(ErrorCode::UnsupportedFeature);
    return impl_->decode_host(src, info, opt, dst.host);
}

bool VideoToolboxBackend::decode_batch_host(std::span<BatchItem> items) noexcept {
    return decode_batch_host(items, nullptr);
}

bool VideoToolboxBackend::decode_batch_host(std::span<BatchItem> items, IExecutor* exec) noexcept {
    std::shared_lock<std::shared_mutex> lock(Impl::lifetime);
    if (!impl_ || items.empty()) return false;
    const bool forced = items.front().opt.force_backend == BackendId::HwVideoToolbox;
    for (const auto& item : items) {
        if ((item.opt.force_backend == BackendId::HwVideoToolbox) != forced) return false;
    }
    if (!forced) {
        for (auto& item : items) {
            const DecodeResult pr = probe_jpeg_header(item.src, item.opt, item.info);
            item.result.warnings = pr.warnings;
            if (!pr.ok() || !eligible(impl_->runtime, impl_->api, item.info, item.opt.with_format(item.dst.format), OutputKind::Host)) {
                return false;
            }
        }
    }
    auto run_range = [&](size_t first, size_t last) noexcept {
        for (size_t i = first; i < last; ++i) {
            auto& item = items[i];
            uint32_t probe_warnings = item.result.warnings;
            if (forced) {
                const DecodeResult pr = probe_jpeg_header(item.src, item.opt, item.info);
                probe_warnings = pr.warnings;
                if (!pr.ok()) {
                    item.result = pr;
                    item.result.actual_backend = BackendId::HwVideoToolbox;
                    continue;
                }
            }
            item.result = impl_->decode_host(item.src, item.info, item.opt.with_format(item.dst.format), item.dst);
            item.result.warnings |= probe_warnings;
        }
    };
    if (exec && items.size() > 1u && items.size() <= UINT32_MAX) {
        struct DispatchCtx {
            decltype(run_range)* run;
        } dctx{&run_range};
        exec->parallel_for(static_cast<uint32_t>(items.size()),
            [](void* raw, uint32_t begin, uint32_t end, uint32_t) noexcept {
                (*static_cast<DispatchCtx*>(raw)->run)(begin, end);
            }, &dctx);
    } else {
        run_range(0u, items.size());
    }
    if (forced) return true;
    for (const auto& item : items) {
        if (!item.result.ok()) return false;
    }
    return true;
}

#else
VideoToolboxBackend::VideoToolboxBackend(VideoToolboxConfig) noexcept {}
void VideoToolboxBackend::close() noexcept { (void)impl_; }
bool VideoToolboxBackend::is_available() const noexcept { return false; }
VideoToolboxRuntimeInfo VideoToolboxBackend::runtime_info() const noexcept { return {}; }
bool VideoToolboxBackend::supports(const ImageInfo&, const DecodeOptions&, OutputKind) const noexcept { return false; }
BackendCostEstimate VideoToolboxBackend::estimate_cost(const ImageInfo&, const DecodeOptions&, OutputKind,
                                                       size_t, RoutePolicy) const noexcept { return {}; }
DecodeResult VideoToolboxBackend::decode_surface(std::span<const uint8_t>, const ImageInfo&,
                                                 const DecodeOptions&, OutputSurface&) noexcept {
    return result_for(ErrorCode::BackendUnavailable);
}
bool VideoToolboxBackend::decode_batch_host(std::span<BatchItem>) noexcept { return false; }
bool VideoToolboxBackend::decode_batch_host(std::span<BatchItem>, IExecutor*) noexcept { return false; }
#endif

VideoToolboxBackend::~VideoToolboxBackend() noexcept { close(); }
BackendTier VideoToolboxBackend::tier() const noexcept { return BackendTier::HwFixedFunction; }
BackendId VideoToolboxBackend::id() const noexcept { return BackendId::HwVideoToolbox; }

} // namespace litejpeg
