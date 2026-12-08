// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "litejpeg/cuda_compute_backend.hpp"

#include "backends/common/cuda_driver_api.hpp"
#include "backends/cuda_compute/cuda_compute_internal.hpp"
#include "core/arena.hpp"

#ifdef LITEJPEG_CUDA_DYNAMIC
#include "platform/compiler.hpp"
#include "platform/fast_copy.hpp"
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable: 4324) // QuantTableData deliberately aligns its coefficient array to 64 bytes.
#endif
#include "core/parser.hpp"
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif
#include "backends/cuda_compute/generated/cuda_decode_ptx.hpp"
#include "litejpeg/litejpeg.hpp"

#define LITEJPEG_CUDA_ABI_ONLY
#include "backends/cuda_compute/kernels/cuda_decode_kernels.cu"
#undef LITEJPEG_CUDA_ABI_ONLY

#include <algorithm>
#include <climits>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <utility>
#endif

namespace litejpeg {
namespace {
DecodeResult result_for(ErrorCode code, uint32_t height = 0) noexcept {
    DecodeResult r{};
    r.code = code;
    r.actual_backend = r.diag.backend = BackendId::CudaCompute;
    if (code == ErrorCode::Ok && height) {
        r.output = {OutputValidity::CompleteFullFrame, height, height};
    }
    return r;
}

#ifdef LITEJPEG_CUDA_DYNAMIC
namespace gpu = litejpeg_cuda;
using gpu::CudaCtaGroup;
using gpu::CudaFrameDesc;
using gpu::CudaIntervalTask;
using gpu::CudaVramCounters;
using gpu::CudaVramInput;
using gpu::FrameStatus;

static_assert(offsetof(CudaFrameDesc, comp) == 32 && offsetof(CudaFrameDesc, roi_x) == 232 &&
              offsetof(CudaFrameDesc, color_flags) == 248 && offsetof(CudaFrameDesc, steps) == 256 &&
              offsetof(CudaFrameDesc, quant) == 336 && offsetof(CudaFrameDesc, huff) == 848);
static_assert(offsetof(CudaFrameDesc, bitstream_address) == 0);
static_assert(static_cast<unsigned>(PixelFormat::RGB24) == gpu::rgb24 &&
              static_cast<unsigned>(PixelFormat::BGR24) == gpu::bgr24 &&
              static_cast<unsigned>(PixelFormat::RGBA32) == gpu::rgba32 &&
              static_cast<unsigned>(PixelFormat::BGRA32) == gpu::bgra32 &&
              static_cast<unsigned>(PixelFormat::Gray8) == gpu::gray8 &&
              static_cast<unsigned>(PixelFormat::PlanarYCbCr8) == gpu::planar &&
              static_cast<unsigned>(PixelFormat::CMYK32) == gpu::cmyk32);
static_assert(static_cast<unsigned>(ErrorCode::CorruptEntropy) == gpu::corrupt &&
              static_cast<unsigned>(ErrorCode::TruncatedInput) == gpu::truncated &&
              static_cast<unsigned>(ErrorCode::OutputBufferTooSmall) == gpu::output_too_small &&
              static_cast<unsigned>(WarningFlag::TruncatedScanConcealed) == gpu::concealed &&
              static_cast<unsigned>(WarningFlag::PaddingBitsInvalid) == gpu::bad_padding);

using detail::cuda::Address;
using detail::cuda::Copy2D;
using detail::cuda::Driver;
using detail::cuda::Handle;
using detail::cuda::planar_chroma_pitch;
using detail::cuda::rectangle_bounds;

struct CurrentContext {
    const Driver& driver;
    bool current;
    CurrentContext(const Driver& d, Handle context) noexcept
        : driver(d), current(context && d.push(context) == 0) {}
    ~CurrentContext() {
        Handle previous = nullptr;
        if (current) driver.pop(&previous);
    }
    CurrentContext(const CurrentContext&) = delete;
    CurrentContext& operator=(const CurrentContext&) = delete;
};

ErrorCode driver_error(int status) noexcept {
    if (status == 0) return ErrorCode::Ok;
    return status == 2 ? ErrorCode::OutOfMemory : ErrorCode::DeviceLost;
}

bool valid_scale(ScaleFactor value) noexcept {
    return value == ScaleFactor::Scale1_1 || value == ScaleFactor::Scale1_2 ||
           value == ScaleFactor::Scale1_4 || value == ScaleFactor::Scale1_8;
}

bool quad_output(const CudaFrameDesc& f) noexcept {
    return f.roi_w == 0 && f.roi_h == 0 && f.num_components == 3 && f.color_flags == 0 &&
           f.chroma_h_ratio == 2 && f.chroma_v_ratio == 2 && f.format < gpu::gray8;
}

uint32_t frame_out_w(const CudaFrameDesc& f) noexcept { return f.roi_w ? f.roi_w : f.width; }
uint32_t frame_out_h(const CudaFrameDesc& f) noexcept { return f.roi_h ? f.roi_h : f.height; }

bool eligible(const ImageInfo& info, const DecodeOptions& opt, OutputKind kind) noexcept {
    if ((kind != OutputKind::Host && kind != OutputKind::Device) ||
        (opt.force_backend != BackendId::Auto && opt.force_backend != BackendId::CudaCompute) ||
        (opt.strict_bit_exact_mode && opt.force_backend == BackendId::Auto && kind == OutputKind::Host) ||
        opt.cancel_flag || opt.cancel_callback ||
        (opt.auto_orient && info.exif_orientation >= 2u) ||
        opt.idct != IdctMode::ISlow || !valid_scale(opt.scale) ||
        (opt.upsample != UpsampleMode::Box && opt.upsample != UpsampleMode::Fancy) ||
        (opt.error_policy != ErrorPolicy::Strict && opt.error_policy != ErrorPolicy::Permissive) ||
        (opt.format > PixelFormat::NV21 && opt.format != PixelFormat::CMYK32) ||
        !info.is_baseline || info.is_progressive || info.is_arithmetic || info.is_lossless ||
        info.scan_count > 1 || info.precision != 8 || !info.width || !info.height ||
        info.width > 65535 || info.height > 65535) return false;
    const bool has_roi = !opt.region.empty() || opt.region.x != 0 || opt.region.y != 0;
    if (has_roi) {
        if (opt.region.empty() || opt.scale != ScaleFactor::Scale1_1 ||
            opt.format == PixelFormat::PlanarYCbCr8 || compute_output_layout(info, opt).num_planes == 0) {
            return false;
        }
    }
    if (info.num_components == 1)
        return info.color_space == ColorSpace::Grayscale &&
               opt.format != PixelFormat::PlanarYCbCr8 && opt.format != PixelFormat::CMYK32;
    if (info.num_components == 3) {
        if (info.color_space == ColorSpace::Rgb) {
            if (opt.format == PixelFormat::PlanarYCbCr8 || opt.format == PixelFormat::CMYK32 ||
                layout_detail::semi_planar(opt.format)) return false;
            for (unsigned c = 0; c < 3; ++c) {
                if ((info.components[c].h_samp != 1 && info.components[c].h_samp != 2) ||
                    (info.components[c].v_samp != 1 && info.components[c].v_samp != 2)) return false;
            }
            return true;
        }
        if (info.color_space != ColorSpace::YCbCr || opt.format == PixelFormat::CMYK32) return false;
        const auto& y = info.components[0];
        // Device planar pitches describe native sampling. Scaled subsampled JPEGs use
        // the CPU's component-specific DCT layout only for host planar destinations.
        if (kind == OutputKind::Device && opt.format == PixelFormat::PlanarYCbCr8 &&
            opt.scale != ScaleFactor::Scale1_1 && (y.h_samp != 1 || y.v_samp != 1)) return false;
        return (y.h_samp == 1 || y.h_samp == 2) && (y.v_samp == 1 || y.v_samp == 2) &&
               info.components[1].h_samp == 1 && info.components[1].v_samp == 1 &&
               info.components[2].h_samp == 1 && info.components[2].v_samp == 1;
    }
    if (info.num_components == 4 &&
        (info.color_space == ColorSpace::Cmyk || info.color_space == ColorSpace::Ycck)) {
        if (opt.format == PixelFormat::PlanarYCbCr8 || layout_detail::semi_planar(opt.format)) return false;
        unsigned mcu_blocks = 0;
        for (unsigned c = 0; c < 4; ++c) {
            const auto& ci = info.components[c];
            if ((ci.h_samp != 1 && ci.h_samp != 2) || (ci.v_samp != 1 && ci.v_samp != 2)) return false;
            mcu_blocks += ci.h_samp * ci.v_samp;
        }
        return mcu_blocks > 0 && mcu_blocks <= 10;
    }
    return false;
}

unsigned channels(PixelFormat f) noexcept {
    if (f == PixelFormat::RGB24 || f == PixelFormat::BGR24) return 3;
    if (f == PixelFormat::RGBA32 || f == PixelFormat::BGRA32 || f == PixelFormat::CMYK32) return 4;
    return 1;
}

bool same_geometry(const ImageInfo& a, const ImageInfo& b) noexcept {
    if (a.width != b.width || a.height != b.height || a.num_components != b.num_components ||
        a.color_space != b.color_space) return false;
    for (unsigned i = 0; i < b.num_components; ++i) {
        const auto& x = a.components[i];
        const auto& y = b.components[i];
        if (x.h_samp != y.h_samp || x.v_samp != y.v_samp ||
            x.comp_width != y.comp_width || x.comp_height != y.comp_height) return false;
    }
    return true;
}

struct Input {
    std::span<const uint8_t> src;
    const DecodeOptions& opt;
    HostSurface* host;
    DeviceSurface* device;
    ImageInfo* info_out;
    const ImageInfo* expected;
    DecodeResult& result;
};

struct HostCopy {
    HostPlane* plane = nullptr;
    uint32_t width = 0, height = 0;
    size_t row = 0, stride = 0, staging_offset = 0;
    bool pinned = false;
};

struct Job {
    CudaFrameDesc desc{};
    std::span<const uint8_t> entropy;
    DecodeResult* result = nullptr;
    size_t task_offset = 0, task_count = 0, yuv_bytes = 0, packed_bytes = 0, staging_bytes = 0;
    HostCopy copies[3]{};
    unsigned copy_count = 0;
    bool device_planar = false;
    bool automatic = false;
    bool direct_pinned_entropy = false;
};

bool append(size_t bytes, size_t& used) noexcept {
    return detail::checked_add_size(used, bytes, used);
}

ErrorCode describe(const ParsedFrame& frame, const ScanDescription& scan, const DecodeOptions& opt,
                   CudaFrameDesc& f) noexcept {
    const ImageInfo& info = frame.info;
    if (!scan.mcu_blocks || scan.mcu_blocks > 10 || scan.num_components != info.num_components ||
        scan.total_mcus == 0 || scan.total_mcus > UINT32_MAX) return ErrorCode::UnsupportedFeature;
    const unsigned scale = static_cast<unsigned>(opt.scale);
    const unsigned base_dct = 8 / scale;
    const unsigned chroma_dct = std::min(8u, base_dct * unsigned(std::min(info.max_h_samp, info.max_v_samp)));
    f.chroma_h_ratio = info.max_h_samp * base_dct / chroma_dct;
    f.chroma_v_ratio = info.max_v_samp * base_dct / chroma_dct;
    f.width = detail::ceil_div_u32(info.width, scale);
    f.height = detail::ceil_div_u32(info.height, scale);
    if (!opt.region.empty()) {
        f.roi_x = opt.region.x;
        f.roi_y = opt.region.y;
        f.roi_w = opt.region.width;
        f.roi_h = opt.region.height;
    } else {
        f.roi_x = f.roi_y = f.roi_w = f.roi_h = 0;
    }
    f.color_flags = (info.color_space == ColorSpace::Ycck ? gpu::flag_ycck : 0u) |
                    (info.color_space == ColorSpace::Cmyk ? gpu::flag_cmyk : 0u) |
                    (info.has_adobe_app14 ? gpu::flag_adobe_app14 : 0u) |
                    (info.color_space == ColorSpace::Rgb ? gpu::flag_rgb_cs : 0u);
    f.comp_ratios = 0;
    f.num_components = info.num_components;
    f.blocks_per_mcu = scan.mcu_blocks;
    f.format = static_cast<unsigned>(opt.format);
    f.fancy = opt.upsample == UpsampleMode::Fancy && base_dct > 1;
    f.permissive = opt.error_policy == ErrorPolicy::Permissive;
    for (unsigned c = 0; c < info.num_components; ++c) {
        const auto& ci = info.components[c];
        const unsigned rh = std::max<unsigned>(1u, info.max_h_samp / std::max<unsigned>(1u, ci.h_samp));
        const unsigned rv = std::max<unsigned>(1u, info.max_v_samp / std::max<unsigned>(1u, ci.v_samp));
        const unsigned dct = std::min(8u, base_dct * std::min(rh, rv));
        const unsigned hr = (info.max_h_samp * base_dct) / (ci.h_samp * dct);
        const unsigned vr = (info.max_v_samp * base_dct) / (ci.v_samp * dct);
        f.comp_ratios |= (hr | (vr << 4u)) << (c * 8u);
        const unsigned w = detail::ceil_div_u32(ci.comp_width * dct, 8u);
        const unsigned h = detail::ceil_div_u32(ci.comp_height * dct, 8u);
        f.comp[c] = {0, w, w, h,
                     scan.is_interleaved ? unsigned(ci.h_samp) : 1u,
                     scan.is_interleaved ? unsigned(ci.v_samp) : 1u, dct};
        std::memcpy(f.quant[c], frame.comp_latched_q[c].values, sizeof(f.quant[c]));
        if (frame.comp_latched_q[c].max_val >= 32768u) f.wide_quant_mask |= 1u << c;
    }
    for (unsigned b = 0; b < scan.mcu_blocks; ++b) {
        const auto& s = scan.mcu_schedule[b];
        if (s.dc_table_id >= 2 || s.ac_table_id >= 2) return ErrorCode::InvalidHuffmanTable;
        f.steps[b] = {s.comp_index, s.dc_table_id, static_cast<uint8_t>(2 + s.ac_table_id),
                      s.sub_x, s.sub_y, {}};
    }
    for (unsigned i = 0; i < 4; ++i) {
        const auto& spec = i < 2 ? scan.dc_specs[i] : scan.ac_specs[i - 2];
        if (!spec.defined) continue;
        auto& h = f.huff[i];
        // The parser has validated the code lengths and symbol count. Undefined
        // prefixes keep the zero length from the value-initialized descriptor.
        std::memcpy(h.symbols, spec.huffval, spec.num_syms);
        unsigned code = 0, index = 0;
        for (unsigned k = 1; k <= 16; ++k) {
            const unsigned count = spec.bits[k];
            h.maxcode[k] = count ? static_cast<int32_t>(code + count - 1) : -1;
            h.valoffset[k] = static_cast<int32_t>(index) - static_cast<int32_t>(code);
            if (k <= 10) {
                const unsigned repeat = 1u << (10 - k);
                for (unsigned n = 0; n < count; ++n)
                    std::fill_n(h.lut + (code + n) * repeat, repeat,
                                static_cast<uint16_t>((k << 8) | h.symbols[index + n]));
            }
            index += count;
            code = (code + count) << 1;
        }
    }
    return ErrorCode::Ok;
}

struct ScanEnd {
    size_t entropy_size, next;
    uint8_t marker = 0;
    ErrorCode task_error = ErrorCode::Ok;
    uint32_t task_warnings = 0;
};

template <typename T>
struct NoThrowPodVec {
    T* data = nullptr;
    size_t count = 0;
    size_t capacity = 0;

    NoThrowPodVec() = default;
    ~NoThrowPodVec() noexcept { delete[] data; }
    NoThrowPodVec(const NoThrowPodVec&) = delete;
    NoThrowPodVec& operator=(const NoThrowPodVec&) = delete;

    size_t size() const noexcept { return count; }
    void clear() noexcept { count = 0; }
    void resize(size_t n) noexcept {
        if (n <= count) count = n;
    }
    bool push_back(const T& v) noexcept {
        if (count == capacity) {
            const size_t next_cap = capacity ? capacity * 2u : 64u;
            if (next_cap > SIZE_MAX / sizeof(T)) return false;
            T* next = new (std::nothrow) T[next_cap];
            if (!next) return false;
            if (count) std::memcpy(next, data, count * sizeof(T));
            delete[] data;
            data = next;
            capacity = next_cap;
        }
        data[count++] = v;
        return true;
    }
};

// Follow locate_entropy_end's stuffing/fill rules. Keep restart errors separate
// until header and output validation finish, preserving error precedence.
ScanEnd index_scan(std::span<const uint8_t> data, const ScanDescription& scan, const DecodeOptions& opt,
                   uint32_t frame, NoThrowPodVec<CudaIntervalTask>& tasks) noexcept {
    ScanEnd end{data.size(), data.size()};
    const size_t first = tasks.size();
    const auto total = static_cast<uint32_t>(scan.total_mcus);
    const uint32_t restart = scan.restart_interval;
    uint32_t mcu = 0;
    size_t begin = 0, pos = 0;
    auto emit = [&](size_t stop, uint32_t n) {
        if (tasks.size() >= UINT32_MAX || (opt.limits.max_memory_bytes &&
            tasks.size() - first >= opt.limits.max_memory_bytes / sizeof(CudaIntervalTask))) {
            end.task_error = ErrorCode::LimitExceeded;
            return;
        }
        if (!tasks.push_back({begin, stop, frame, mcu, n, scan.mcu_cols})) {
            end.task_error = ErrorCode::OutOfMemory;
            return;
        }
        mcu += n;
    };
    while (pos < data.size()) {
        const auto* ff = static_cast<const uint8_t*>(std::memchr(data.data() + pos, 0xff, data.size() - pos));
        if (!ff) break;
        const size_t mark = static_cast<size_t>(ff - data.data());
        pos = mark + 1;
        if (pos == data.size()) break;
        if (!data[pos]) { ++pos; continue; }
        while (pos < data.size() && data[pos] == 0xff) ++pos;
        if (pos == data.size()) break;
        const uint8_t code = data[pos++];
        if (code < 0xd0 || code > 0xd7) {
            end.entropy_size = mark;
            end.marker = code;
            end.next = code ? pos : data.size();
            break;
        }
        // Without DRI the marker stays in the entropy task for the device reader.
        if (!restart || end.task_error != ErrorCode::Ok) continue;
        if (total - mcu <= restart) {
            end.task_error = ErrorCode::CorruptEntropy;
            continue;
        }
        if (code != 0xd0u + ((tasks.size() - first) & 7u)) {
            if (opt.error_policy != ErrorPolicy::Permissive) {
                end.task_error = ErrorCode::TruncatedInput;
                continue;
            }
            end.task_warnings |= static_cast<uint32_t>(WarningFlag::RestartMarkerMismatch);
        }
        emit(mark, restart);
        begin = pos;
    }
    if (end.task_error == ErrorCode::Ok) {
        emit(end.entropy_size, restart ? std::min(restart, total - mcu) : total);
        if (end.task_error == ErrorCode::Ok && mcu < total) {
            if (opt.error_policy == ErrorPolicy::Permissive) {
                // No predictor is available for the rest of the image.
                begin = end.entropy_size;
                emit(begin, total - mcu);
            } else {
                end.task_error = ErrorCode::TruncatedInput;
            }
        }
    }
    return end;
}

ErrorCode output_layout(Job& j, const Input& item, const Driver& d, int device_id) noexcept {
    auto& f = j.desc;
    const uint32_t out_w = frame_out_w(f), out_h = frame_out_h(f);
    const bool planar = item.opt.format == PixelFormat::PlanarYCbCr8;
    const bool semi = layout_detail::semi_planar(item.opt.format);
    const unsigned planes = layout_detail::plane_count(item.opt.format);
    const unsigned bpp = channels(item.opt.format);
    j.device_planar = item.device && planar;
    if (item.host) {
        if (item.host->format != item.opt.format || item.host->num_planes != planes)
            return ErrorCode::InvalidArgument;
        j.copy_count = planes;
    } else {
        const DeviceSurface& s = *item.device;
        if (s.format != item.opt.format || s.handle_type != DeviceHandleType::CudaDevicePtr || !s.handle ||
            s.device_id != static_cast<uint64_t>(device_id) || s.width != out_w || s.height != out_h)
            return ErrorCode::InvalidArgument;
    }
    for (unsigned c = 0; c < f.num_components; ++c) {
        auto& p = f.comp[c];
        if (!j.device_planar) {
            p.address = j.yuv_bytes;
            if (!append(p.pitch * p.height, j.yuv_bytes)) return ErrorCode::LimitExceeded;
        }
    }
    f.out_pitch = size_t(out_w) * bpp;
    if (!planar && item.host) {
        j.packed_bytes = f.out_pitch * out_h;
        if (semi && !append(size_t((out_w + 1u) & ~1u) * ((out_h + 1u)/2u), j.packed_bytes))
            return ErrorCode::LimitExceeded;
    }
    size_t dev_offset = 0;
    for (unsigned c = 0; c < planes; ++c) {
        auto& p = f.comp[c];
        const uint32_t w = planar ? p.width : c ? (out_w + 1u) & ~1u : out_w;
        const uint32_t h = planar ? p.height : c ? (out_h + 1u)/2u : out_h;
        const size_t row = size_t(w) * bpp;
        if (item.host) {
            HostPlane& hp = item.host->planes[c];
            const size_t stride = hp.stride_bytes ? hp.stride_bytes : row;
            if (!hp.data || stride < row) return ErrorCode::InvalidArgument;
            size_t need = 0;
            if (!rectangle_bounds(stride, row, h, need) || need - 1 > UINTPTR_MAX - reinterpret_cast<uintptr_t>(hp.data))
                return ErrorCode::LimitExceeded;
            if (need > hp.size_bytes) return ErrorCode::OutputBufferTooSmall;
            const bool pinned = d.is_pinned_range(hp.data, need);
            j.copies[c] = {&hp, w, h, row, stride, j.staging_bytes, pinned};
            if (!pinned && !append(row * h, j.staging_bytes)) return ErrorCode::LimitExceeded;
        } else {
            const auto& s = *item.device;
            size_t pitch = s.pitch_bytes ? s.pitch_bytes : row;
            if (c) pitch = semi ? std::max(row, size_t(s.pitch_bytes)) : planar_chroma_pitch(s.pitch_bytes, w, out_w);
            if (pitch < row) return ErrorCode::InvalidArgument;
            size_t extent = 0;
            if (!rectangle_bounds(pitch, row, h, extent) || dev_offset > UINT64_MAX - s.handle ||
                extent - 1 > UINT64_MAX - (s.handle + dev_offset)) return ErrorCode::InvalidArgument;
            if (planar) {
                p.address = s.handle + dev_offset;
                p.pitch = pitch;
            } else if (!c) {
                f.out_address = s.handle;
                f.out_pitch = pitch;
            }
            // The last row may end exactly at the end of the allocation.
            if (!append(c + 1 == planes ? extent : pitch * h, dev_offset)) return ErrorCode::LimitExceeded;
        }
    }
    if (item.device && !d.is_device_range(item.device->handle, dev_offset, device_id))
        return ErrorCode::InvalidArgument;
    return ErrorCode::Ok;
}

struct UploadLayout {
    size_t tasks, groups, status, entropy, bytes;
};

size_t group_count(size_t tasks) noexcept {
    return tasks > 1 ? (tasks + 63) / 64 : 0;
}

struct Sizes {
    size_t frames = 0, tasks = 0, groups = 0, singles = 0, status = 0, entropy = 0;
    size_t yuv = 0, packed = 0, staging = 0;
    bool has_direct_pinned_entropy = false;

    bool add(const Job& j) noexcept {
        has_direct_pinned_entropy |= j.direct_pinned_entropy;
        return append(sizeof(CudaFrameDesc), frames) && append(j.task_count * sizeof(CudaIntervalTask), tasks) &&
               append(group_count(j.task_count) * sizeof(CudaCtaGroup), groups) &&
               append(j.task_count == 1 ? 1u : 0u, singles) &&
               append(sizeof(FrameStatus), status) && append(j.entropy.size(), entropy) &&
               append(j.yuv_bytes, yuv) && append(j.packed_bytes, packed) && append(j.staging_bytes, staging);
    }
    bool layout(UploadLayout& l) const noexcept {
        l.tasks = frames;
        return detail::checked_add_size(l.tasks, tasks, l.groups) &&
               detail::checked_add_size(l.groups, groups, l.status) &&
               detail::checked_add_size(l.status, status, l.entropy) &&
               detail::checked_add_size(l.entropy, entropy, l.bytes);
    }
};

struct DeviceBuffer {
    Address ptr = 0;
    size_t capacity = 0;
    int reserve(const Driver& d, size_t n) noexcept {
        if (n <= capacity) return 0;
        if (ptr) {
            const int err = d.free_device(ptr);
            if (err) return err;
            ptr = 0;
            capacity = 0;
        }
        Address next = 0;
        const int err = d.alloc(&next, n);
        if (!err) {
            ptr = next;
            capacity = n;
        }
        return err;
    }
};
#endif
} // namespace

#ifdef LITEJPEG_CUDA_DYNAMIC
struct CudaComputeBackend::Impl {
    struct Bank {
        DeviceBuffer upload_buffer, ycbcr, packed;
        void* pinned = nullptr;
        size_t pinned_capacity = 0;
        Handle decode_event = nullptr;
        Handle copy_event = nullptr;
        std::unique_ptr<Job[]> jobs;
        std::unique_ptr<FrameStatus[]> host_status;
        size_t job_cap = 0;
        size_t job_count = 0;
        size_t status_offset = 0;
        size_t total_pageable_bytes = 0;
        Sizes total{};
        UploadLayout layout{};
        bool in_flight = false;
        bool is_host = false;
        bool is_device_batch = false;
        bool needs_copy_wait = false;
        bool forced = false;
        IExecutor* exec = nullptr;
    };

    static inline std::shared_mutex lifetime;
    std::mutex work;
    Driver driver;
    CudaComputeRuntimeInfo info{};
    int device = 0;
    Handle context = nullptr, module = nullptr;
    Handle huff_idct = nullptr, huff_rst = nullptr, pack = nullptr;
    Handle vram_parse_scan = nullptr, huff_indirect = nullptr, huff_rst_indirect = nullptr;
    Handle decode_stream = nullptr, copy_stream = nullptr, sync_event = nullptr;
    Bank banks[2]{};
    uint32_t async_head = 0, async_count = 0;
    NoThrowPodVec<CudaIntervalTask> staged_tasks;
    // Dedicated buffers for zero-PCIe VRAM->VRAM, D2D conversion, and external YUV chaining.
    DeviceBuffer vram_inputs, vram_frames, vram_singles, vram_rst_tasks, vram_groups, vram_counters, vram_statuses, vram_ycbcr;
    DeviceBuffer chain_yuv_buf, chain_packed_buf;
    void* vram_pinned = nullptr;
    size_t vram_pinned_capacity = 0;
    Handle vram_event = nullptr;
    bool vram_in_flight = false;
    LeasedArena parser_arena{default_allocator(), {}};
    std::unique_ptr<void*[]> owned_pinned;
    size_t owned_pinned_count = 0, owned_pinned_cap = 0;
    std::unique_ptr<uint64_t[]> owned_device;
    size_t owned_device_count = 0, owned_device_cap = 0;

    bool initialize(CudaComputeConfig cfg) noexcept {
        int count = 0, sms = 0;
        info.device_id = cfg.device_id;
        if (cfg.device_id < 0 || !driver.open() || driver.init(0) ||
            driver.version(&info.driver_version) || driver.device_count(&count) || cfg.device_id >= count ||
            driver.device_get(&device, cfg.device_id) ||
            driver.device_name(info.device_name, static_cast<int>(sizeof(info.device_name)), device) ||
            driver.attribute(&sms, 16, device) || sms < 1 ||
            driver.attribute(&info.cc_major, 75, device) || driver.attribute(&info.cc_minor, 76, device) ||
            info.cc_major < 7 || (info.cc_major == 7 && info.cc_minor < 5) ||
            driver.retain(&context, device)) return false;
        info.device_name[sizeof(info.device_name) - 1] = 0;
        info.sm_count = static_cast<uint32_t>(sms);
        CurrentContext guard(driver, context);
        const unsigned ev_flags = cfg.blocking_sync ? 3u : 2u;
        if (!guard.current || driver.module_load(&module, detail::kCudaDecodePtx) ||
            driver.function(&huff_idct, module, "lj_huff_idct_kernel") ||
            driver.function(&huff_rst, module, "lj_huff_idct_rst_kernel") ||
            driver.function(&pack, module, "lj_yuv_to_packed_kernel") ||
            driver.function(&vram_parse_scan, module, "lj_vram_parse_scan_kernel") ||
            driver.function(&huff_indirect, module, "lj_huff_idct_indirect_kernel") ||
            driver.function(&huff_rst_indirect, module, "lj_huff_idct_rst_indirect_kernel") ||
            driver.stream_create(&decode_stream, 1u) || driver.stream_create(&copy_stream, 1u) ||
            driver.event_create(&sync_event, ev_flags) || driver.event_create(&vram_event, ev_flags) ||
            driver.event_create(&banks[0].decode_event, ev_flags) ||
            driver.event_create(&banks[0].copy_event, ev_flags) ||
            driver.event_create(&banks[1].decode_event, ev_flags) ||
            driver.event_create(&banks[1].copy_event, ev_flags))
            return false;
        info.available = true;
        return true;
    }

    ~Impl() {
        if (!context) return;
        {
            CurrentContext guard(driver, context);
            if (guard.current) {
                drain_all_async();
                drain_vram();
                if (decode_stream) driver.stream_sync(decode_stream);
                if (copy_stream) driver.stream_sync(copy_stream);
                for (auto& b : banks) {
                    for (auto* db : {&b.upload_buffer, &b.ycbcr, &b.packed})
                        if (db->ptr) driver.free_device(db->ptr);
                    if (b.pinned) driver.free_host(b.pinned);
                    if (b.decode_event) driver.event_destroy(b.decode_event);
                    if (b.copy_event) driver.event_destroy(b.copy_event);
                }
                for (auto* db : {&vram_inputs, &vram_frames, &vram_singles, &vram_rst_tasks,
                                 &vram_groups, &vram_counters, &vram_statuses, &vram_ycbcr,
                                 &chain_yuv_buf, &chain_packed_buf})
                    if (db->ptr) driver.free_device(db->ptr);
                if (vram_pinned) driver.free_host(vram_pinned);
                if (vram_event) driver.event_destroy(vram_event);
                if (sync_event) driver.event_destroy(sync_event);
                if (copy_stream) driver.stream_destroy(copy_stream);
                if (decode_stream) driver.stream_destroy(decode_stream);
                if (module) driver.module_unload(module);
            }
        }
        driver.release(device);
    }

    template<class T, class Fn>
    static T access(Impl* const& slot, T fallback, Fn fn) noexcept {
        std::shared_lock<std::shared_mutex> live(lifetime);
        if (!slot) return fallback;
        std::lock_guard<std::mutex> lock(slot->work);
        CurrentContext guard(slot->driver, slot->context);
        if (!guard.current) return fallback;
        return fn(*slot);
    }

    int wait_stream_event(Handle strm, Handle ev, int prior = 0) const noexcept {
        if (!prior) prior = driver.event_record(ev, strm);
        if (!prior) prior = driver.event_sync(ev);
        if (!prior) return 0;
        const int drained = driver.stream_sync(strm);
        return drained ? drained : prior;
    }

    int drain_recorded_event(Handle strm, Handle ev) const noexcept {
        const int rc = driver.event_sync(ev);
        if (!rc) return 0;
        const int drained = driver.stream_sync(strm);
        return drained ? drained : rc;
    }

    int reserve_host_pinned(void*& ptr, size_t& cap, size_t n) noexcept {
        if (n <= cap) return 0;
        if (ptr) {
            const int err = driver.free_host(ptr);
            if (err) return err;
            ptr = nullptr;
            cap = 0;
        }
        void* next = nullptr;
        const int err = driver.alloc_host(&next, n, 0);
        if (!err) {
            ptr = next;
            cap = n;
        }
        return err;
    }

    bool reserve_bank_jobs(Bank& b, size_t n) noexcept {
        if (n <= b.job_cap) return true;
        std::unique_ptr<Job[]> next_jobs(new (std::nothrow) Job[n]);
        std::unique_ptr<FrameStatus[]> next_status(new (std::nothrow) FrameStatus[n]);
        if (!next_jobs || !next_status) return false;
        b.jobs = std::move(next_jobs);
        b.host_status = std::move(next_status);
        b.job_cap = n;
        return true;
    }

    template<class T>
    static bool reserve_owned_array(std::unique_ptr<T[]>& arr, size_t count, size_t& cap) noexcept {
        if (count < cap) return true;
        if (cap > SIZE_MAX / 2u) return false;
        const size_t next_cap = cap ? cap * 2u : 16u;
        std::unique_ptr<T[]> next(new (std::nothrow) T[next_cap]);
        if (!next) return false;
        if (count > 0u) std::copy_n(arr.get(), count, next.get());
        arr = std::move(next);
        cap = next_cap;
        return true;
    }

    bool reserve_owned_pinned() noexcept {
        return reserve_owned_array(owned_pinned, owned_pinned_count, owned_pinned_cap);
    }

    bool reserve_owned_device() noexcept {
        return reserve_owned_array(owned_device, owned_device_count, owned_device_cap);
    }

    int reserve_bank(Bank& b, const Sizes& s, size_t upload_bytes) noexcept {
        size_t need_pinned = upload_bytes;
        size_t aligned_staging = 0;
        if (!detail::align_up_size(s.staging, 64u, aligned_staging) ||
            !append(s.status, aligned_staging)) return 2;
        need_pinned = std::max(need_pinned, aligned_staging);
        int err = b.upload_buffer.reserve(driver, upload_bytes);
        if (!err) err = b.ycbcr.reserve(driver, s.yuv);
        if (!err) err = b.packed.reserve(driver, s.packed);
        if (!err) err = reserve_host_pinned(b.pinned, b.pinned_capacity, need_pinned);
        b.status_offset = aligned_staging - s.status;
        return err;
    }

    ErrorCode prepare(Job& j, const Input& item, uint32_t frame_idx) noexcept {
        if (item.info_out) *item.info_out = {};
        if (item.src.empty()) return ErrorCode::InvalidHeader;
        if (!parser_arena.begin_managed_lease(item.opt.limits.max_memory_bytes)) return ErrorCode::OutOfMemory;
        ArenaLeaseGuard lease(parser_arena);
        ParsedFrame parsed;
        size_t entropy_start = 0;
        item.result = parse_jpeg_first_scan(item.src, item.opt, parser_arena, parsed, entropy_start);
        item.result.actual_backend = item.result.diag.backend = BackendId::CudaCompute;
        if (!item.result.ok()) return item.result.code;
        const auto tail = item.src.subspan(entropy_start);
        const auto end = index_scan(tail, *parsed.scans_head, item.opt, frame_idx, staged_tasks);
        if ((end.marker && end.marker != 0xd9) ||
            parsed.scans_head->num_components != parsed.info.num_components) {
            parser_arena.end_lease();
            if (!parser_arena.begin_managed_lease(item.opt.limits.max_memory_bytes)) return ErrorCode::OutOfMemory;
            item.result = parse_jpeg_frame(item.src, item.opt, parser_arena, parsed);
            item.result.actual_backend = item.result.diag.backend = BackendId::CudaCompute;
            if (!item.result.ok()) return item.result.code;
        } else if (!end.marker) {
            item.result.warnings |= static_cast<uint32_t>(WarningFlag::MissingEoi);
        } else if (end.next < tail.size()) {
            item.result.warnings |= static_cast<uint32_t>(WarningFlag::TrailingGarbage);
        }
        if (item.info_out) *item.info_out = parsed.info;
        if (item.expected && !same_geometry(*item.expected, parsed.info)) return ErrorCode::InvalidHeader;
        if (!eligible(parsed.info, item.opt, item.host ? OutputKind::Host : OutputKind::Device) ||
            !parsed.scans_head || parsed.scans_head->next) return ErrorCode::UnsupportedFeature;
        const ScanDescription& scan = *parsed.scans_head;
        ErrorCode err = describe(parsed, scan, item.opt, j.desc);
        if (err != ErrorCode::Ok) return err;
        j.entropy = tail.first(end.entropy_size);
        j.desc.bitstream_size = j.entropy.size();
        j.task_count = staged_tasks.size() - j.task_offset;
        j.automatic = item.opt.force_backend == BackendId::Auto;
        j.result = &item.result;
        j.direct_pinned_entropy = j.entropy.size() >= 65536u &&
                                  driver.is_pinned_range(j.entropy.data(), j.entropy.size());
        err = output_layout(j, item, driver, info.device_id);
        if (err != ErrorCode::Ok) return err;
        item.result.warnings |= end.task_warnings;
        if (end.task_error != ErrorCode::Ok) return end.task_error;

        Sizes size;
        UploadLayout layout{};
        if (!size.add(j) || !size.layout(layout)) return ErrorCode::LimitExceeded;
        size_t scratch = layout.bytes;
        if (!append(j.yuv_bytes, scratch) || !append(j.packed_bytes, scratch) ||
            !append(std::max(layout.bytes, j.staging_bytes), scratch) || !append(size.tasks, scratch) ||
            (item.opt.limits.max_memory_bytes && scratch > item.opt.limits.max_memory_bytes))
            return ErrorCode::LimitExceeded;
        return ErrorCode::Ok;
    }

    ErrorCode stage_bank(Bank& b, size_t n, const Sizes& s, const UploadLayout& l) noexcept {
        auto* base = static_cast<uint8_t*>(b.pinned);
        std::memset(base + l.status, 0, s.status);
        size_t single = 0, multi = s.singles, group = 0;
        size_t entropy_offset = 0, yuv_offset = 0, packed_offset = 0, staging_offset = 0;
        b.total_pageable_bytes = 0;
        for (size_t i = 0; i < n; ++i) {
            Job& j = b.jobs[i];
            auto& f = j.desc;
            f.bitstream_address = b.upload_buffer.ptr + l.entropy + entropy_offset;
            if (!j.device_planar) {
                for (unsigned c = 0; c < f.num_components; ++c) f.comp[c].address += b.ycbcr.ptr + yuv_offset;
            }
            if (j.packed_bytes) f.out_address = b.packed.ptr + packed_offset;
            for (unsigned c = 0; c < j.copy_count; ++c) {
                j.copies[c].staging_offset += staging_offset;
                if (!j.copies[c].pinned) b.total_pageable_bytes += j.copies[c].row * j.copies[c].height;
            }
            std::memcpy(base + i * sizeof(f), &f, sizeof(f));
            const size_t first = j.task_count == 1 ? single++ : multi;
            std::memcpy(base + l.tasks + first * sizeof(CudaIntervalTask), staged_tasks.data + j.task_offset,
                        j.task_count * sizeof(CudaIntervalTask));
            if (j.task_count > 1) {
                multi += j.task_count;
                for (size_t offset = first; offset < multi; offset += 64) {
                    const CudaCtaGroup g{static_cast<uint32_t>(i), static_cast<uint32_t>(offset),
                                         static_cast<uint32_t>(std::min<size_t>(64, multi - offset)), 0};
                    std::memcpy(base + l.groups + group++ * sizeof(g), &g, sizeof(g));
                }
            }
            if (!j.direct_pinned_entropy && !j.entropy.empty()) {
                std::memcpy(base + l.entropy + entropy_offset, j.entropy.data(), j.entropy.size());
            }
            entropy_offset += j.entropy.size();
            yuv_offset += j.yuv_bytes;
            packed_offset += j.packed_bytes;
            staging_offset += j.staging_bytes;
        }
        if (!s.has_direct_pinned_entropy) {
            const int rc = driver.upload(b.upload_buffer.ptr, base, l.bytes, decode_stream);
            return rc ? driver_error(wait_stream_event(decode_stream, sync_event, rc)) : ErrorCode::Ok;
        }
        int rc = driver.upload(b.upload_buffer.ptr, base, l.entropy, decode_stream);
        if (rc) return driver_error(wait_stream_event(decode_stream, sync_event, rc));
        size_t pos = 0;
        for (size_t i = 0; i < n;) {
            const Job& j = b.jobs[i];
            if (j.direct_pinned_entropy) {
                if (!j.entropy.empty()) {
                    rc = driver.upload(b.upload_buffer.ptr + l.entropy + pos, j.entropy.data(),
                                       j.entropy.size(), decode_stream);
                    if (rc) return driver_error(wait_stream_event(decode_stream, sync_event, rc));
                }
                pos += j.entropy.size();
                ++i;
            } else {
                const size_t start = pos;
                while (i < n && !b.jobs[i].direct_pinned_entropy) {
                    pos += b.jobs[i].entropy.size();
                    ++i;
                }
                if (pos > start) {
                    rc = driver.upload(b.upload_buffer.ptr + l.entropy + start, base + l.entropy + start,
                                       pos - start, decode_stream);
                    if (rc) return driver_error(wait_stream_event(decode_stream, sync_event, rc));
                }
            }
        }
        return ErrorCode::Ok;
    }

    int launch_kernels(const Bank& b, const Sizes& s, const UploadLayout& l) const noexcept {
        Address frame = b.upload_buffer.ptr, task = frame + l.tasks;
        Address status = frame + l.status;
        for (size_t off = 0; off < s.singles;) {
            auto count = static_cast<unsigned>(std::min<size_t>(s.singles - off, INT_MAX));
            Address first = task + off * sizeof(CudaIntervalTask);
            void* params[] = {&frame, &first, &count, &status};
            const int rc = driver.launch(huff_idct, count, 1, 1, 64, 1, 1, 0, decode_stream, params, nullptr);
            if (rc) return rc;
            off += count;
        }
        const size_t groups = s.groups / sizeof(CudaCtaGroup);
        for (size_t off = 0; off < groups;) {
            auto count = static_cast<unsigned>(std::min<size_t>(groups - off, INT_MAX));
            Address first = frame + l.groups + off * sizeof(CudaCtaGroup);
            void* params[] = {&frame, &task, &first, &count, &status};
            const int rc = driver.launch(huff_rst, count, 1, 1, 64, 1, 1, 0, decode_stream, params, nullptr);
            if (rc) return rc;
            off += count;
        }
        for (size_t off = 0; off < b.job_count;) {
            auto count = static_cast<unsigned>(std::min<size_t>(b.job_count - off, 65535));
            uint32_t width = 0, height = 0;
            for (size_t k = 0; k < count; ++k) {
                const auto& f = b.jobs[off + k].desc;
                if (f.format == gpu::planar) continue;
                const bool quad = quad_output(f);
                width = std::max(width, quad ? (f.width + 1u) / 2u : frame_out_w(f));
                height = std::max(height, quad ? (f.height + 1u) / 2u : frame_out_h(f));
            }
            if (width) {
                Address first_frame = frame + off * sizeof(CudaFrameDesc);
                Address first_status = status + off * sizeof(FrameStatus);
                void* params[] = {&first_frame, &count, &first_status};
                const int rc = driver.launch(pack, (width + 15) / 16, (height + 15) / 16, count,
                                             16, 16, 1, 0, decode_stream, params, nullptr);
                if (rc) return rc;
            }
            off += count;
        }
        return 0;
    }

    int read_rect(void* dst, size_t dst_pitch, Address src, size_t src_pitch,
                  size_t row, size_t height, Handle strm, bool async) const noexcept {
        if (row == dst_pitch && row == src_pitch) {
            return async ? driver.download(dst, src, row * height, strm) :
                           driver.download_sync(dst, src, row * height);
        }
        Copy2D copy{};
        copy.src_type = 2; // CU_MEMORYTYPE_DEVICE
        copy.src_device = src;
        copy.src_pitch = src_pitch;
        copy.dst_type = 1; // CU_MEMORYTYPE_HOST
        copy.dst_host = dst;
        copy.dst_pitch = dst_pitch;
        copy.width = row;
        copy.height = height;
        return async ? driver.copy_rect(&copy, strm) : driver.copy_rect_sync(&copy);
    }

    static Address src_plane_address(const Job& j, unsigned c) noexcept {
        return j.desc.format == gpu::planar
            ? j.desc.comp[c].address
            : j.desc.out_address + (c ? j.desc.out_pitch * frame_out_h(j.desc) : 0);
    }

    static size_t src_plane_pitch(const Job& j, unsigned c) noexcept {
        return j.desc.format == gpu::planar ? j.desc.comp[c].pitch :
               c ? std::max(j.desc.out_pitch, uint64_t((frame_out_w(j.desc) + 1u) & ~1u)) : j.desc.out_pitch;
    }

    void* coalesced_d2h_run(const Bank& b, size_t begin, size_t end,
                            Address& src_addr, size_t& total_bytes) const noexcept {
        const Job& first = b.jobs[begin];
        const auto& f0 = first.copies[0];
        const bool all_pinned = f0.pinned;
        auto* dst0 = all_pinned ? f0.plane->data : static_cast<uint8_t*>(b.pinned) + f0.staging_offset;
        const auto host_base = reinterpret_cast<uintptr_t>(dst0);
        src_addr = src_plane_address(first, 0);
        Address expected_dev = src_addr;
        total_bytes = 0;
        const Job* last_job = nullptr;
        for (size_t i = begin; i < end; ++i) {
            const Job& j = b.jobs[i];
            if (!j.copy_count) return nullptr;
            for (unsigned c = 0; c < j.copy_count; ++c) {
                const auto& cp = j.copies[c];
                if (cp.pinned != all_pinned) return nullptr;
                const Address paddr = src_plane_address(j, c);
                const size_t ppitch = src_plane_pitch(j, c);
                const size_t pbytes = cp.row * cp.height;
                if (ppitch != cp.row || paddr != expected_dev) return nullptr;
                if (all_pinned) {
                    if (cp.stride != cp.row) return nullptr;
                    const auto haddr = reinterpret_cast<uintptr_t>(cp.plane->data);
                    if (haddr < host_base || haddr - host_base != total_bytes) return nullptr;
                } else if (cp.staging_offset != f0.staging_offset + total_bytes) {
                    return nullptr;
                }
                expected_dev += pbytes;
                total_bytes += pbytes;
            }
            last_job = &j;
        }
        if (all_pinned) {
            const auto& last_cp = last_job->copies[last_job->copy_count - 1u];
            if (!driver.same_pinned_range(dst0, last_cp.plane->data, last_cp.row * last_cp.height)) {
                return nullptr;
            }
        }
        return dst0;
    }

    ErrorCode queue_d2h(Bank& b, bool check_ok_only) noexcept {
        auto* base = static_cast<uint8_t*>(b.pinned);
        bool copying = false;
        for (size_t i = 0; i < b.job_count;) {
            if (check_ok_only && !b.jobs[i].result->ok()) {
                ++i;
                continue;
            }
            const size_t begin = i;
            do { ++i; } while (i < b.job_count && (!check_ok_only || b.jobs[i].result->ok()));
            Address coalesced_src = 0;
            size_t coalesced_bytes = 0;
            if (void* coalesced_dst = coalesced_d2h_run(b, begin, i, coalesced_src, coalesced_bytes)) {
                const int rc = driver.download(coalesced_dst, coalesced_src, coalesced_bytes, copy_stream);
                if (rc) return driver_error(wait_stream_event(copy_stream, b.copy_event, rc));
                copying = true;
                continue;
            }
            for (size_t k = begin; k < i; ++k) {
                const Job& j = b.jobs[k];
                for (unsigned c = 0; c < j.copy_count; ++c) {
                    const auto& cp = j.copies[c];
                    const int rc = read_rect(cp.pinned ? cp.plane->data : base + cp.staging_offset,
                                             cp.pinned ? cp.stride : cp.row,
                                             src_plane_address(j, c), src_plane_pitch(j, c),
                                             cp.row, cp.height, copy_stream, true);
                    if (rc) return driver_error(wait_stream_event(copy_stream, b.copy_event, rc));
                    copying = true;
                }
            }
        }
        if (copying) {
            const int rc = driver.event_record(b.copy_event, copy_stream);
            if (rc) {
                driver.stream_sync(copy_stream);
                return driver_error(rc);
            }
            b.needs_copy_wait = true;
        }
        return ErrorCode::Ok;
    }

    bool collect_bank_statuses(Bank& b, bool require_sync) noexcept {
        if (require_sync) {
            const int rc = drain_recorded_event(decode_stream, b.decode_event);
            if (rc) {
                const ErrorCode err = driver_error(rc);
                for (size_t i = 0; i < b.job_count; ++i) b.jobs[i].result->code = err;
                return false;
            }
        }
        const auto* st = reinterpret_cast<const FrameStatus*>(static_cast<const uint8_t*>(b.pinned) + b.status_offset);
        bool decline = false;
        for (size_t i = 0; i < b.job_count; ++i) {
            b.host_status[i] = st[i];
            auto& j = b.jobs[i];
            j.result->warnings |= st[i].warnings;
            j.result->code = static_cast<ErrorCode>(st[i].error);
            if (st[i].error && j.automatic) decline = true;
            if (!b.is_host && j.result->ok()) {
                const auto validity = j.result->has_warning(WarningFlag::TruncatedScanConcealed)
                    ? OutputValidity::CompleteConcealedFrame : OutputValidity::CompleteFullFrame;
                const uint32_t out_h = frame_out_h(j.desc);
                j.result->output = {validity, out_h, out_h};
            }
        }
        return !decline;
    }

    ErrorCode finish_host_bank(Bank& b, bool collect_status_now) noexcept {
        if (b.needs_copy_wait) {
            const int rc = drain_recorded_event(copy_stream, b.copy_event);
            b.needs_copy_wait = false;
            if (rc) {
                if (collect_status_now) drain_recorded_event(decode_stream, b.decode_event);
                return driver_error(rc);
            }
        }
        if (collect_status_now && !collect_bank_statuses(b, true)) {
            b.in_flight = false;
            b.exec = nullptr;
            return ErrorCode::BackendUnavailable;
        }
        auto* base = static_cast<uint8_t*>(b.pinned);
        const bool use_nt = b.total_pageable_bytes >= (4ULL << 20);
        detail::parallel_copy_items(b.exec, b.job_count, b.total_pageable_bytes, [&](size_t first, size_t last) noexcept {
            for (size_t i = first; i < last; ++i) {
                auto& j = b.jobs[i];
                if (!j.result->ok()) continue;
                for (unsigned c = 0; c < j.copy_count; ++c) {
                    const auto& cp = j.copies[c];
                    if (!cp.pinned) {
                        detail::copy_rows_streaming(cp.plane->data, cp.stride, base + cp.staging_offset,
                                                    cp.row, cp.row, cp.height, use_nt);
                    }
                    cp.plane->width = cp.width;
                    cp.plane->height = cp.height;
                }
                const auto validity = j.result->has_warning(WarningFlag::TruncatedScanConcealed)
                    ? OutputValidity::CompleteConcealedFrame : OutputValidity::CompleteFullFrame;
                const uint32_t out_h = frame_out_h(j.desc);
                j.result->output = {validity, out_h, out_h};
            }
        });
        b.in_flight = false;
        b.exec = nullptr;
        return ErrorCode::Ok;
    }

    ErrorCode submit_decode_bank(Bank& b, size_t n, const Sizes& s, bool host,
                                 bool forced, IExecutor* exec) noexcept {
        UploadLayout layout{};
        if (!s.layout(layout)) return ErrorCode::LimitExceeded;
        const int rc_res = reserve_bank(b, s, layout.bytes);
        if (rc_res) return driver_error(rc_res);
        b.job_count = n;
        b.total = s;
        b.layout = layout;
        b.is_host = host;
        b.is_device_batch = !host;
        b.forced = forced;
        b.exec = exec;
        b.needs_copy_wait = false;
        const ErrorCode staged = stage_bank(b, n, s, layout);
        if (staged != ErrorCode::Ok) return staged;
        int rc = launch_kernels(b, s, layout);
        auto* status_host_dst = static_cast<uint8_t*>(b.pinned) + b.status_offset;
        if (!rc) rc = driver.download(status_host_dst, b.upload_buffer.ptr + layout.status, s.status, decode_stream);
        if (!rc) rc = driver.event_record(b.decode_event, decode_stream);
        if (rc) return driver_error(wait_stream_event(decode_stream, sync_event, rc));
        return ErrorCode::Ok;
    }

    bool finish_oldest_async_bank() noexcept {
        if (!async_count) return false;
        Bank& b = banks[async_head];
        bool ok = true;
        if (b.is_host) {
            const ErrorCode err = finish_host_bank(b, true);
            if (err != ErrorCode::Ok) {
                for (size_t i = 0; i < b.job_count; ++i) {
                    if (b.jobs[i].result->ok()) b.jobs[i].result->code = err;
                }
                ok = false;
            }
            for (size_t i = 0; i < b.job_count; ++i) {
                if (!b.jobs[i].result->ok() && b.jobs[i].automatic) ok = false;
            }
        } else {
            ok = collect_bank_statuses(b, true);
            b.in_flight = false;
        }
        async_head = (async_head + 1u) & 1u;
        --async_count;
        return b.forced || ok;
    }

    void drain_all_async() noexcept {
        while (async_count) finish_oldest_async_bank();
    }

    void drain_vram() noexcept {
        if (!vram_in_flight) return;
        drain_recorded_event(decode_stream, vram_event);
        vram_in_flight = false;
    }

    template<class Get>
    bool prepare_range(Bank& b, size_t n, Get get, Sizes& total, size_t& valid, bool& any_bad_auto) noexcept {
        if (!reserve_bank_jobs(b, n)) {
            for (size_t i = 0; i < n; ++i) get(i).result = result_for(ErrorCode::OutOfMemory);
            any_bad_auto = true;
            return false;
        }
        staged_tasks.clear();
        total = {};
        valid = 0;
        any_bad_auto = false;
        for (size_t i = 0; i < n; ++i) {
            auto item = get(i);
            item.result = result_for(ErrorCode::OutOfMemory);
            auto& j = b.jobs[valid];
            j = Job{};
            j.task_offset = staged_tasks.size();
            item.result.code = prepare(j, item, static_cast<uint32_t>(valid));
            if (item.result.ok()) {
                auto next = total;
                if (next.add(j)) {
                    total = next;
                    ++valid;
                } else {
                    item.result.code = ErrorCode::LimitExceeded;
                }
            }
            if (!item.result.ok()) {
                staged_tasks.resize(j.task_offset);
                j = Job{};
                if (item.opt.force_backend != BackendId::CudaCompute) any_bad_auto = true;
            }
        }
        return !any_bad_auto;
    }

    template<class Get>
    bool batch(size_t n, Get get, bool is_host, bool async, void* user_cuda_stream, IExecutor* exec) noexcept {
        if (!n || n > UINT32_MAX || n > PTRDIFF_MAX / sizeof(Job)) return false;
        if (!async) {
            drain_all_async();
        } else if (async_count == 2u) {
            finish_oldest_async_bank();
        }

        const bool use_ping_pong = is_host && !async && n >= 16u;
        if (!use_ping_pong) {
            Bank& b = banks[async ? ((async_head + async_count) & 1u) : 0u];
            Sizes total{};
            size_t valid = 0;
            bool decline = false;
            prepare_range(b, n, get, total, valid, decline);
            if (decline) {
                for (size_t i = 0; i < valid; ++i) b.jobs[i].result->code = ErrorCode::BackendUnavailable;
                return false;
            }
            if (!valid) return true;
            const bool forced = !b.jobs[0].automatic;
            ErrorCode err = submit_decode_bank(b, valid, total, is_host, forced, exec);
            if (err == ErrorCode::Ok) {
                if (!async) {
                    if (!collect_bank_statuses(b, true)) {
                        for (size_t i = 0; i < valid; ++i) {
                            if (b.jobs[i].automatic) b.jobs[i].result->code = ErrorCode::BackendUnavailable;
                        }
                        return false;
                    }
                    if (is_host) {
                        err = queue_d2h(b, true);
                        if (err == ErrorCode::Ok) err = finish_host_bank(b, false);
                    }
                } else {
                    if (is_host) {
                        const int rc = driver.stream_wait_event(copy_stream, b.decode_event, 0);
                        if (rc) {
                            err = driver_error(wait_stream_event(decode_stream, sync_event, rc));
                        } else {
                            // CPU preparation already validated headers and bounds. D2H writes only
                            // pinned surfaces or internal staging; host publish checks FrameStatus.
                            err = queue_d2h(b, false);
                        }
                    } else if (user_cuda_stream && driver.stream_wait_event) {
                        const int rc = driver.stream_wait_event(user_cuda_stream, b.decode_event, 0);
                        if (rc) err = driver_error(wait_stream_event(decode_stream, sync_event, rc));
                    }
                    if (err == ErrorCode::Ok) {
                        b.in_flight = true;
                        ++async_count;
                        return true;
                    }
                }
            }
            for (size_t i = 0; i < valid; ++i) {
                Job& j = b.jobs[i];
                if (j.result->ok() && err != ErrorCode::Ok) j.result->code = err;
                if (!j.result->ok() && j.automatic) decline = true;
            }
            return !decline;
        }

        // Synchronous >=16-frame host ping-pong: pre-validate Auto inputs before touching caller surfaces,
        // then overlap bank k's D2H + CPU publish with bank k+1's prepare + H2D + GPU decode.
        const bool any_forced = get(0).opt.force_backend == BackendId::CudaCompute;
        const size_t sub = std::max<size_t>(8u, (n + 3u) / 4u);
        if (!any_forced) {
            Bank& pre = banks[0];
            Sizes dummy{};
            size_t dummy_valid = 0;
            bool pre_decline = false;
            prepare_range(pre, n, get, dummy, dummy_valid, pre_decline);
            staged_tasks.clear();
            if (pre_decline) {
                for (size_t i = 0; i < n; ++i) {
                    auto item = get(i);
                    if (item.result.ok()) item.result.code = ErrorCode::BackendUnavailable;
                }
                return false;
            }
        }

        bool any_auto_fail = false;
        size_t offset = 0;
        uint32_t cur = 0;
        Bank* pending_d2h = nullptr;
        while (offset < n) {
            const size_t count = std::min(sub, n - offset);
            Bank& b = banks[cur];
            auto slice_get = [&](size_t idx) noexcept { return get(offset + idx); };
            Sizes total{};
            size_t valid = 0;
            bool slice_decline = false;
            prepare_range(b, count, slice_get, total, valid, slice_decline);
            offset += count;
            if (slice_decline) any_auto_fail = true;
            if (!valid) continue;

            const bool forced = !b.jobs[0].automatic;
            ErrorCode err = submit_decode_bank(b, valid, total, true, forced, exec);
            if (err == ErrorCode::Ok) {
                if (!collect_bank_statuses(b, true)) {
                    for (size_t i = 0; i < valid; ++i) {
                        if (b.jobs[i].automatic) {
                            b.jobs[i].result->code = ErrorCode::BackendUnavailable;
                            any_auto_fail = true;
                        }
                    }
                    continue;
                }
                // Drain prior bank's D2H + publish before enqueueing this bank onto copy_stream and flipping banks.
                if (pending_d2h) {
                    const ErrorCode perr = finish_host_bank(*pending_d2h, false);
                    if (perr != ErrorCode::Ok) {
                        for (size_t i = 0; i < pending_d2h->job_count; ++i) {
                            if (pending_d2h->jobs[i].result->ok()) pending_d2h->jobs[i].result->code = perr;
                            if (pending_d2h->jobs[i].automatic) any_auto_fail = true;
                        }
                    }
                    pending_d2h = nullptr;
                }
                err = queue_d2h(b, true);
                if (err == ErrorCode::Ok) {
                    pending_d2h = &b;
                    cur ^= 1u;
                    continue;
                }
            }
            for (size_t i = 0; i < valid; ++i) {
                if (b.jobs[i].result->ok() && err != ErrorCode::Ok) b.jobs[i].result->code = err;
                if (!b.jobs[i].result->ok() && b.jobs[i].automatic) any_auto_fail = true;
            }
        }
        if (pending_d2h) {
            const ErrorCode perr = finish_host_bank(*pending_d2h, false);
            if (perr != ErrorCode::Ok) {
                for (size_t i = 0; i < pending_d2h->job_count; ++i) {
                    if (pending_d2h->jobs[i].result->ok()) pending_d2h->jobs[i].result->code = perr;
                    if (pending_d2h->jobs[i].automatic) any_auto_fail = true;
                }
            }
        }
        return !any_auto_fail;
    }

    bool vram_batch(std::span<const DeviceBufferView> srcs, std::span<DeviceSurface> dsts,
                    const DecodeOptions& opt, std::span<DecodeResult> results,
                    void* user_cuda_stream, bool validate_expected_dims) noexcept {
        const size_t n = srcs.size();
        if (!n || n != dsts.size() || n != results.size() || n > UINT32_MAX) return false;
        drain_all_async();
        drain_vram();

        auto mark_all = [&](ErrorCode c) {
            for (size_t i = 0; i < n; ++i) results[i] = result_for(c);
            return false;
        };
        if (opt.idct == IdctMode::IFast || !opt.region.empty() || opt.auto_orient || opt.cancel_callback || opt.cancel_flag)
            return mark_all(ErrorCode::UnsupportedFeature);
        if (opt.idct != IdctMode::ISlow || !valid_scale(opt.scale) || opt.region.x || opt.region.y ||
            (opt.upsample != UpsampleMode::Box && opt.upsample != UpsampleMode::Fancy) ||
            (opt.format > PixelFormat::NV21 && opt.format != PixelFormat::CMYK32) ||
            (opt.force_backend != BackendId::Auto && opt.force_backend != BackendId::CudaCompute)) {
            return mark_all(ErrorCode::InvalidArgument);
        }

        const bool planar = opt.format == PixelFormat::PlanarYCbCr8;
        const unsigned bpp = channels(opt.format);
        std::unique_ptr<CudaVramInput[]> host_inputs(new (std::nothrow) CudaVramInput[n]{});
        std::unique_ptr<size_t[]> valid_idx(new (std::nothrow) size_t[n]{});
        if (!host_inputs || !valid_idx) {
            return mark_all(ErrorCode::OutOfMemory);
        }
        size_t vn = 0;
        size_t total_ycbcr = 0;
        size_t max_rst_tasks = 0, max_groups = 0;
        uint32_t max_w = 0, max_h = 0;
        bool decline = false;

        for (size_t i = 0; i < n; ++i) {
            const auto& src = srcs[i];
            const auto& dst = dsts[i];
            results[i] = result_for(ErrorCode::InvalidArgument);
            if (src.handle_type != DeviceHandleType::CudaDevicePtr || !src.handle || !src.size_bytes ||
                src.device_id != static_cast<uint64_t>(info.device_id) ||
                dst.handle_type != DeviceHandleType::CudaDevicePtr || !dst.handle ||
                dst.device_id != static_cast<uint64_t>(info.device_id) ||
                dst.format != opt.format || !dst.width || !dst.height ||
                dst.width > 65535u || dst.height > 65535u) {
                if (opt.force_backend == BackendId::Auto) decline = true;
                continue;
            }
            const size_t min_row = planar ? size_t(dst.width) : size_t(dst.width) * bpp;
            if (dst.pitch_bytes && dst.pitch_bytes < min_row) {
                if (opt.force_backend == BackendId::Auto) decline = true;
                continue;
            }
            size_t src_avail = 0, dst_avail = 0;
            if (!driver.device_range_capacity(src.handle, src.size_bytes, info.device_id, src_avail) ||
                !driver.device_range_capacity(dst.handle, 1u, info.device_id, dst_avail)) {
                if (opt.force_backend == BackendId::Auto) decline = true;
                continue;
            }

            const size_t yuv_worst = planar ? 0 : size_t(dst.width) * dst.height * 4u;
            const unsigned block = 8u / static_cast<unsigned>(opt.scale);
            const size_t max_mcus = size_t(detail::ceil_div_u32(dst.width, block)) *
                                    detail::ceil_div_u32(dst.height, block);
            const size_t frame_tasks = std::min(max_mcus, src.size_bytes / 2u + 1u);
            const size_t frame_groups = (frame_tasks + 63u) / 64u;
            const size_t scratch_check = total_ycbcr + yuv_worst;
            if (opt.limits.max_memory_bytes &&
                (scratch_check + (max_rst_tasks + frame_tasks) * sizeof(CudaIntervalTask)) > opt.limits.max_memory_bytes * 4u) {
                results[i].code = ErrorCode::LimitExceeded;
                if (opt.force_backend == BackendId::Auto) decline = true;
                continue;
            }

            auto& in = host_inputs[vn];
            in.src_address = src.handle;
            in.src_size = src.size_bytes;
            in.dst_address = dst.handle;
            in.dst_capacity_bytes = dst_avail;
            in.dst_pitch = dst.pitch_bytes;
            in.scratch_ycbcr_address = total_ycbcr;
            in.scratch_ycbcr_bytes = yuv_worst;
            in.max_pixels = opt.limits.max_pixels;
            in.expected_width = dst.width;
            in.expected_height = dst.height;
            in.format = static_cast<uint32_t>(opt.format);
            in.scale = static_cast<unsigned>(opt.scale);
            in.fancy = opt.upsample == UpsampleMode::Fancy && block > 1;
            in.permissive = opt.error_policy == ErrorPolicy::Permissive ? 1u : 0u;
            in.max_fill_bytes = static_cast<uint32_t>(std::min<uint64_t>(opt.limits.max_fill_bytes, UINT32_MAX));
            in.max_metadata_bytes = static_cast<uint32_t>(std::min<uint64_t>(opt.limits.max_metadata_bytes, UINT32_MAX));
            in.max_scans = opt.limits.max_scans;
            in.validate_expected_dims = validate_expected_dims ? 1u : 0u;
            in.max_width = std::min<uint32_t>(opt.limits.max_width, 65535u);
            in.max_height = std::min<uint32_t>(opt.limits.max_height, 65535u);
            in.max_tasks_per_frame = static_cast<uint32_t>(frame_tasks);

            total_ycbcr += yuv_worst;
            max_rst_tasks += frame_tasks;
            max_groups += frame_groups;
            max_w = std::max(max_w, dst.width);
            max_h = std::max(max_h, dst.height);
            results[i] = result_for(ErrorCode::Ok, dst.height);
            valid_idx[vn++] = i;
        }

        if (decline) {
            for (size_t k = 0; k < vn; ++k) results[valid_idx[k]] = result_for(ErrorCode::BackendUnavailable);
            return false;
        }
        if (!vn) return opt.force_backend == BackendId::CudaCompute;

        const size_t bytes_inputs = vn * sizeof(CudaVramInput);
        const size_t bytes_frames = vn * sizeof(CudaFrameDesc);
        const size_t bytes_singles = vn * sizeof(CudaIntervalTask);
        const size_t bytes_rst = std::max<size_t>(1u, max_rst_tasks) * sizeof(CudaIntervalTask);
        const size_t bytes_groups = std::max<size_t>(1u, max_groups) * sizeof(CudaCtaGroup);
        const size_t bytes_counters = sizeof(CudaVramCounters);
        const size_t bytes_statuses = vn * sizeof(FrameStatus);
        const size_t host_pin_need = std::max(bytes_inputs + bytes_counters, bytes_statuses);

        int rc = vram_inputs.reserve(driver, bytes_inputs);
        if (!rc) rc = vram_frames.reserve(driver, bytes_frames);
        if (!rc) rc = vram_singles.reserve(driver, bytes_singles);
        if (!rc) rc = vram_rst_tasks.reserve(driver, bytes_rst);
        if (!rc) rc = vram_groups.reserve(driver, bytes_groups);
        if (!rc) rc = vram_counters.reserve(driver, bytes_counters);
        if (!rc) rc = vram_statuses.reserve(driver, bytes_statuses);
        if (!rc && total_ycbcr) rc = vram_ycbcr.reserve(driver, total_ycbcr);
        if (!rc) rc = reserve_host_pinned(vram_pinned, vram_pinned_capacity, host_pin_need);
        if (rc) {
            const ErrorCode derr = driver_error(rc);
            for (size_t k = 0; k < vn; ++k) results[valid_idx[k]] = result_for(derr);
            return false;
        }

        for (size_t k = 0; k < vn; ++k) host_inputs[k].scratch_ycbcr_address += vram_ycbcr.ptr;
        CudaVramCounters init_cnt{0u, 0u, 0u, 0u, static_cast<uint32_t>(vn),
                                  static_cast<uint32_t>(max_rst_tasks),
                                  static_cast<uint32_t>(max_groups), 0u};
        auto* pbase = static_cast<uint8_t*>(vram_pinned);
        std::memcpy(pbase, host_inputs.get(), bytes_inputs);
        std::memcpy(pbase + bytes_inputs, &init_cnt, bytes_counters);

        rc = driver.upload(vram_inputs.ptr, pbase, bytes_inputs, decode_stream);
        if (!rc) rc = driver.upload(vram_counters.ptr, pbase + bytes_inputs, bytes_counters, decode_stream);
        if (!rc) rc = driver.memset_d32(vram_statuses.ptr, 0u, bytes_statuses / 4u, decode_stream);

        unsigned u_vn = static_cast<unsigned>(vn);
        void* scan_params[] = {&vram_inputs.ptr, &u_vn, &vram_frames.ptr, &vram_singles.ptr,
                               &vram_rst_tasks.ptr, &vram_groups.ptr, &vram_counters.ptr, &vram_statuses.ptr};
        if (!rc) rc = driver.launch(vram_parse_scan, u_vn, 1, 1, 64, 1, 1, 0, decode_stream, scan_params, nullptr);

        void* ind_params[] = {&vram_frames.ptr, &vram_singles.ptr, &vram_counters.ptr, &vram_statuses.ptr};
        if (!rc) rc = driver.launch(huff_indirect, u_vn, 1, 1, 64, 1, 1, 0, decode_stream, ind_params, nullptr);

        if (!rc && max_groups > 0) {
            const unsigned rst_grid = static_cast<unsigned>(std::min<size_t>(max_groups, size_t(info.sm_count) * 8u));
            void* rst_params[] = {&vram_frames.ptr, &vram_rst_tasks.ptr, &vram_groups.ptr,
                                  &vram_counters.ptr, &vram_statuses.ptr};
            rc = driver.launch(huff_rst_indirect, rst_grid, 1, 1, 64, 1, 1, 0, decode_stream, rst_params, nullptr);
        }

        if (!rc && !planar) {
            for (size_t off = 0; off < vn;) {
                auto count = static_cast<unsigned>(std::min<size_t>(vn - off, 65535u));
                Address f_ptr = vram_frames.ptr + off * sizeof(CudaFrameDesc);
                Address st_ptr = vram_statuses.ptr + off * sizeof(FrameStatus);
                void* p_params[] = {&f_ptr, &count, &st_ptr};
                rc = driver.launch(pack, (max_w + 15u) / 16u, (max_h + 15u) / 16u, count,
                                   16, 16, 1, 0, decode_stream, p_params, nullptr);
                if (rc) break;
                off += count;
            }
        }

        if (user_cuda_stream && driver.stream_wait_event) {
            if (!rc) rc = driver.event_record(vram_event, decode_stream);
            if (!rc) rc = driver.stream_wait_event(user_cuda_stream, vram_event, 0);
            if (rc) {
                const ErrorCode derr = driver_error(wait_stream_event(decode_stream, sync_event, rc));
                for (size_t k = 0; k < vn; ++k) results[valid_idx[k]] = result_for(derr);
                return false;
            }
            vram_in_flight = true;
            return true;
        }

        if (!rc) rc = driver.download(pbase, vram_statuses.ptr, bytes_statuses, decode_stream);
        rc = wait_stream_event(decode_stream, vram_event, rc);
        if (rc) {
            const ErrorCode derr = driver_error(rc);
            for (size_t k = 0; k < vn; ++k) results[valid_idx[k]] = result_for(derr);
            return false;
        }
        bool any_err = false;
        for (size_t k = 0; k < vn; ++k) {
            FrameStatus st{};
            std::memcpy(&st, pbase + k * sizeof(st), sizeof(st));
            const size_t dst_idx = valid_idx[k];
            results[dst_idx] = result_for(static_cast<ErrorCode>(st.error), dsts[dst_idx].height);
            results[dst_idx].warnings = st.warnings;
            if (st.error) {
                results[dst_idx].output = {};
                any_err = true;
            } else if (results[dst_idx].has_warning(WarningFlag::TruncatedScanConcealed)) {
                results[dst_idx].output.validity = OutputValidity::CompleteConcealedFrame;
            }
        }
        return opt.force_backend == BackendId::CudaCompute || !any_err;
    }

    bool build_yuv_packed_desc(const DeviceSurface& yuv_src, const ImageInfo& img,
                               const DeviceSurface& packed_dst, UpsampleMode upsample,
                               CudaFrameDesc& f) const noexcept {
        if (yuv_src.handle_type != DeviceHandleType::CudaDevicePtr || !yuv_src.handle ||
            yuv_src.device_id != static_cast<uint64_t>(info.device_id) ||
            (yuv_src.format != PixelFormat::PlanarYCbCr8 &&
             !(img.num_components == 1 && yuv_src.format == PixelFormat::Gray8)) ||
            packed_dst.handle_type != DeviceHandleType::CudaDevicePtr || !packed_dst.handle ||
            packed_dst.device_id != static_cast<uint64_t>(info.device_id) ||
            packed_dst.format == PixelFormat::PlanarYCbCr8 || packed_dst.format > PixelFormat::NV21 ||
            !img.width || !img.height || img.width > 65535u || img.height > 65535u ||
            yuv_src.width != img.width || yuv_src.height != img.height ||
            packed_dst.width != img.width || packed_dst.height != img.height ||
            (upsample != UpsampleMode::Fancy && upsample != UpsampleMode::Box)) {
            return false;
        }
        if (img.num_components == 1) {
            if (img.color_space != ColorSpace::Grayscale) return false;
        } else {
            if (img.num_components != 3 || img.color_space != ColorSpace::YCbCr) return false;
            const auto& y = img.components[0];
            if ((y.h_samp != 1 && y.h_samp != 2) || (y.v_samp != 1 && y.v_samp != 2) ||
                img.components[1].h_samp != 1 || img.components[1].v_samp != 1 ||
                img.components[2].h_samp != 1 || img.components[2].v_samp != 1) {
                return false;
            }
        }
        f = {};
        f.chroma_h_ratio = img.components[0].h_samp;
        f.chroma_v_ratio = img.components[0].v_samp;
        f.width = img.width;
        f.height = img.height;
        f.num_components = img.num_components;
        f.format = static_cast<uint32_t>(packed_dst.format);
        f.fancy = upsample == UpsampleMode::Fancy ? 1u : 0u;
        size_t yuv_extent = 0;
        const size_t y_pitch = yuv_src.pitch_bytes ? yuv_src.pitch_bytes : size_t(img.components[0].comp_width);
        if (y_pitch < img.components[0].comp_width) return false;
        for (unsigned c = 0; c < img.num_components; ++c) {
            const auto& ci = img.components[c];
            const unsigned hr = c ? f.chroma_h_ratio : 1u, vr = c ? f.chroma_v_ratio : 1u;
            f.comp_ratios |= (hr | (vr << 4u)) << (c * 8u);
            if (ci.comp_width != detail::ceil_div_u32(img.width, hr) ||
                ci.comp_height != detail::ceil_div_u32(img.height, vr)) return false;
            const size_t p_pitch = c == 0 ? y_pitch :
                planar_chroma_pitch(yuv_src.pitch_bytes, ci.comp_width, img.width);
            if (p_pitch < ci.comp_width) return false;
            size_t plane_ext = 0;
            if (!rectangle_bounds(p_pitch, ci.comp_width, ci.comp_height, plane_ext) ||
                yuv_extent > UINT64_MAX - yuv_src.handle || plane_ext - 1u > UINT64_MAX - (yuv_src.handle + yuv_extent)) {
                return false;
            }
            f.comp[c] = {yuv_src.handle + yuv_extent, p_pitch, ci.comp_width, ci.comp_height, ci.h_samp, ci.v_samp, 8};
            if (!append(c + 1 == img.num_components ? plane_ext : p_pitch * ci.comp_height, yuv_extent)) return false;
        }
        const unsigned bpp = channels(packed_dst.format);
        const size_t out_row = size_t(img.width) * bpp;
        const size_t out_pitch = packed_dst.pitch_bytes ? packed_dst.pitch_bytes : out_row;
        size_t out_extent = 0;
        if (!rectangle_bounds(out_pitch, out_row, img.height, out_extent)) return false;
        if (layout_detail::semi_planar(packed_dst.format)) {
            const size_t uv_row = (img.width + 1u) & ~1u;
            out_extent = out_pitch * img.height + std::max(out_pitch, uv_row) * ((img.height - 1u) / 2u) + uv_row;
        }
        if (out_extent - 1u > UINT64_MAX - packed_dst.handle ||
            !driver.is_device_range(yuv_src.handle, yuv_extent, info.device_id) ||
            !driver.is_device_range(packed_dst.handle, out_extent, info.device_id)) {
            return false;
        }
        f.out_address = packed_dst.handle;
        f.out_pitch = out_pitch;
        return true;
    }

    bool convert_yuv_packed(const DeviceSurface& yuv_src, const ImageInfo& img, DeviceSurface& packed_dst,
                            UpsampleMode upsample, void* user_cuda_stream) noexcept {
        drain_all_async();
        drain_vram();
        CudaFrameDesc f{};
        if (!build_yuv_packed_desc(yuv_src, img, packed_dst, upsample, f)) return false;

        int rc = vram_frames.reserve(driver, sizeof(CudaFrameDesc));
        if (!rc) rc = vram_statuses.reserve(driver, sizeof(FrameStatus));
        if (!rc) rc = reserve_host_pinned(vram_pinned, vram_pinned_capacity, sizeof(CudaFrameDesc) + sizeof(FrameStatus));
        if (rc) return false;
        auto* base = static_cast<uint8_t*>(vram_pinned);
        std::memcpy(base, &f, sizeof(f));
        std::memset(base + sizeof(f), 0, sizeof(FrameStatus));
        rc = driver.upload(vram_frames.ptr, base, sizeof(f), decode_stream);
        if (!rc) rc = driver.upload(vram_statuses.ptr, base + sizeof(f), sizeof(FrameStatus), decode_stream);
        const bool quad = quad_output(f);
        const unsigned gw = detail::ceil_div_u32(quad ? (f.width + 1u) / 2u : f.width, 16u);
        const unsigned gh = detail::ceil_div_u32(quad ? (f.height + 1u) / 2u : f.height, 16u);
        unsigned count = 1u;
        void* params[] = {&vram_frames.ptr, &count, &vram_statuses.ptr};
        if (!rc) rc = driver.launch(pack, gw, gh, 1u, 16u, 16u, 1u, 0, decode_stream, params, nullptr);
        if (user_cuda_stream && driver.stream_wait_event) {
            if (!rc) rc = driver.event_record(vram_event, decode_stream);
            if (!rc) rc = driver.stream_wait_event(user_cuda_stream, vram_event, 0);
            if (rc) {
                wait_stream_event(decode_stream, sync_event, rc);
                return false;
            }
            vram_in_flight = true;
            return true;
        }
        rc = wait_stream_event(decode_stream, sync_event, rc);
        return rc == 0;
    }

    DecodeResult pack_external_yuv_impl(
        const ImageInfo& img_info, const DecodeOptions& opt, OutputSurface& dst,
        DecodeResult (*decode_yuv_fn)(void* ctx, DeviceSurface& yuv_dst) noexcept, void* ctx) noexcept {
        if (!decode_yuv_fn || opt.scale != ScaleFactor::Scale1_1 || !opt.region.empty() ||
            (opt.auto_orient && img_info.exif_orientation >= 2u) ||
            img_info.is_arithmetic || img_info.is_lossless ||
            (opt.upsample != UpsampleMode::Fancy && opt.upsample != UpsampleMode::Box) ||
            (opt.format != PixelFormat::RGBA32 && opt.format != PixelFormat::BGRA32 &&
             opt.format != PixelFormat::NV12 && opt.format != PixelFormat::NV21) ||
            (dst.kind != OutputKind::Host && dst.kind != OutputKind::Device) ||
            img_info.precision != 8 || !img_info.width || !img_info.height ||
            img_info.width > 65535u || img_info.height > 65535u) {
            return result_for(ErrorCode::UnsupportedFeature);
        }
        if (img_info.num_components == 1u) {
            if (img_info.color_space != ColorSpace::Grayscale) return result_for(ErrorCode::UnsupportedFeature);
        } else if (img_info.num_components == 3u && img_info.color_space == ColorSpace::YCbCr) {
            const auto& y = img_info.components[0];
            if ((y.h_samp != 1u && y.h_samp != 2u) || (y.v_samp != 1u && y.v_samp != 2u) ||
                img_info.components[1].h_samp != 1u || img_info.components[1].v_samp != 1u ||
                img_info.components[2].h_samp != 1u || img_info.components[2].v_samp != 1u ||
                img_info.components[1].comp_width != img_info.components[2].comp_width ||
                img_info.components[1].comp_height != img_info.components[2].comp_height) {
                return result_for(ErrorCode::UnsupportedFeature);
            }
        } else {
            return result_for(ErrorCode::UnsupportedFeature);
        }

        const PixelFormat yuv_fmt = img_info.num_components == 1u ? PixelFormat::Gray8 : PixelFormat::PlanarYCbCr8;
        const DecodeOptions yuv_opt = DecodeOptions{}.with_format(yuv_fmt).with_upsample(opt.upsample);
        const auto yuv_layout = compute_device_layout(img_info, yuv_opt, 0u);
        const auto packed_dev_layout = compute_device_layout(img_info, opt, 0u);
        const auto host_layout = compute_output_layout(img_info, opt);
        if (!yuv_layout.num_planes || !packed_dev_layout.num_planes || !host_layout.num_planes) {
            return result_for(ErrorCode::UnsupportedFeature);
        }

        if (dst.kind == OutputKind::Device) {
            const DeviceSurface& ds = dst.device;
            if (ds.handle_type != DeviceHandleType::CudaDevicePtr || !ds.handle ||
                ds.device_id != static_cast<uint64_t>(info.device_id) ||
                ds.format != opt.format || ds.width != img_info.width || ds.height != img_info.height) {
                return result_for(ErrorCode::InvalidArgument);
            }
            const auto out_dev_layout = compute_device_layout(img_info, opt, ds.pitch_bytes);
            if (!out_dev_layout.num_planes || !driver.is_device_range(ds.handle, out_dev_layout.total_bytes, info.device_id)) {
                return result_for(ErrorCode::InvalidArgument);
            }
        } else {
            HostSurface& hs = dst.host;
            if (hs.format != opt.format || hs.num_planes != host_layout.num_planes) {
                return result_for(ErrorCode::InvalidArgument);
            }
            for (uint8_t c = 0; c < host_layout.num_planes; ++c) {
                const auto& expected = host_layout.planes[c];
                const auto& hp = hs.planes[c];
                const size_t stride = hp.stride_bytes ? hp.stride_bytes : expected.stride_bytes;
                size_t need = 0;
                if (!hp.data || stride < expected.stride_bytes ||
                    !rectangle_bounds(stride, expected.stride_bytes, expected.height, need) ||
                    need - 1u > UINTPTR_MAX - reinterpret_cast<uintptr_t>(hp.data)) {
                    return result_for(ErrorCode::InvalidArgument);
                }
                if (need > hp.size_bytes) return result_for(ErrorCode::OutputBufferTooSmall);
            }
        }

        const size_t temp_dev = yuv_layout.total_bytes +
            (dst.kind == OutputKind::Host ? packed_dev_layout.total_bytes : 0u);
        if (opt.limits.max_memory_bytes && temp_dev > opt.limits.max_memory_bytes) {
            return result_for(ErrorCode::LimitExceeded);
        }

        drain_all_async();
        drain_vram();
        int rc = chain_yuv_buf.reserve(driver, yuv_layout.total_bytes);
        if (!rc && dst.kind == OutputKind::Host) rc = chain_packed_buf.reserve(driver, packed_dev_layout.total_bytes);
        if (rc) return result_for(driver_error(rc));

        DeviceSurface yuv_dst = DeviceSurface::from_cuda(chain_yuv_buf.ptr, yuv_layout, static_cast<uint64_t>(info.device_id));
        const DecodeResult yuv_res = decode_yuv_fn(ctx, yuv_dst);
        if (!yuv_res.ok()) return yuv_res;

        if (dst.kind == OutputKind::Device) {
            if (!convert_yuv_packed(yuv_dst, img_info, dst.device, opt.upsample, nullptr)) {
                return result_for(ErrorCode::DeviceLost);
            }
            DecodeResult res = result_for(ErrorCode::Ok, img_info.height);
            res.actual_backend = yuv_res.actual_backend;
            res.diag.backend = yuv_res.actual_backend;
            res.warnings = yuv_res.warnings;
            return res;
        }

        DeviceSurface packed_dev = DeviceSurface::from_cuda(chain_packed_buf.ptr, packed_dev_layout,
                                                            static_cast<uint64_t>(info.device_id));
        if (!convert_yuv_packed(yuv_dst, img_info, packed_dev, opt.upsample, nullptr)) {
            return result_for(ErrorCode::DeviceLost);
        }

        HostSurface& hs = dst.host;
        bool all_pinned = true;
        for (uint8_t c = 0; c < packed_dev_layout.num_planes; ++c) {
            const auto& dp = packed_dev_layout.planes[c];
            auto& hp = hs.planes[c];
            const size_t stride = hp.stride_bytes ? hp.stride_bytes : dp.stride_bytes;
            size_t need = 0;
            if (!rectangle_bounds(stride, dp.stride_bytes, dp.height, need) ||
                !driver.is_pinned_range(hp.data, need)) {
                all_pinned = false;
                break;
            }
        }
        if (all_pinned) {
            rc = 0;
            for (uint8_t c = 0; c < packed_dev_layout.num_planes; ++c) {
                const auto& dp = packed_dev_layout.planes[c];
                auto& hp = hs.planes[c];
                const size_t stride = hp.stride_bytes ? hp.stride_bytes : dp.stride_bytes;
                rc = read_rect(hp.data, stride, packed_dev.handle + dp.offset_bytes, dp.stride_bytes,
                               dp.stride_bytes, dp.height, copy_stream, true);
                if (rc) break;
                hp.width = dp.width;
                hp.height = dp.height;
                hp.stride_bytes = stride;
            }
            rc = wait_stream_event(copy_stream, sync_event, rc);
            if (rc) return result_for(driver_error(rc));
        } else {
            Bank& b = banks[0];
            rc = reserve_host_pinned(b.pinned, b.pinned_capacity, packed_dev_layout.total_bytes);
            if (!rc) rc = driver.download(b.pinned, packed_dev.handle, packed_dev_layout.total_bytes, copy_stream);
            rc = wait_stream_event(copy_stream, sync_event, rc);
            if (rc) return result_for(driver_error(rc));
            const auto* src_base = static_cast<const uint8_t*>(b.pinned);
            const bool use_nt = packed_dev_layout.total_bytes >= (4ULL << 20);
            for (uint8_t c = 0; c < packed_dev_layout.num_planes; ++c) {
                const auto& dp = packed_dev_layout.planes[c];
                auto& hp = hs.planes[c];
                const size_t stride = hp.stride_bytes ? hp.stride_bytes : dp.stride_bytes;
                detail::copy_rows_streaming(hp.data, stride, src_base + dp.offset_bytes, dp.stride_bytes,
                                            dp.stride_bytes, dp.height, use_nt);
                hp.width = dp.width;
                hp.height = dp.height;
                hp.stride_bytes = stride;
            }
        }
        DecodeResult res = result_for(ErrorCode::Ok, img_info.height);
        res.actual_backend = yuv_res.actual_backend;
        res.diag.backend = yuv_res.actual_backend;
        res.warnings = yuv_res.warnings;
        return res;
    }

    bool pack_external_yuv_batch_impl(
        std::span<const ImageInfo> infos, std::span<const DecodeOptions> opts, std::span<OutputSurface> dsts,
        bool (*decode_yuv_batch_fn)(void* ctx, std::span<DeviceSurface> yuv_dsts, std::span<DecodeResult> yuv_results) noexcept,
        void* ctx, std::span<DecodeResult> out_results) noexcept {
        const size_t n = infos.size();
        if (!decode_yuv_batch_fn || !n || opts.size() != n || dsts.size() != n ||
            out_results.size() != n || n > 65535u) return false;
        const OutputKind kind = dsts[0].kind;
        if (kind != OutputKind::Host && kind != OutputKind::Device) return false;

        std::unique_ptr<OutputLayout[]> yuv_layouts(new (std::nothrow) OutputLayout[n]{});
        std::unique_ptr<OutputLayout[]> packed_layouts(new (std::nothrow) OutputLayout[n]{});
        std::unique_ptr<OutputLayout[]> host_layouts(new (std::nothrow) OutputLayout[n]{});
        std::unique_ptr<size_t[]> yuv_offsets(new (std::nothrow) size_t[n]{});
        std::unique_ptr<size_t[]> packed_offsets(new (std::nothrow) size_t[n]{});
        std::unique_ptr<size_t[]> host_offsets(new (std::nothrow) size_t[n]{});
        std::unique_ptr<uint8_t[]> item_pinned(new (std::nothrow) uint8_t[n]{});
        std::unique_ptr<DeviceSurface[]> yuv_dsts(new (std::nothrow) DeviceSurface[n]{});
        std::unique_ptr<DecodeResult[]> yuv_results(new (std::nothrow) DecodeResult[n]{});
        if (!yuv_layouts || !packed_layouts || !host_layouts || !yuv_offsets ||
            !packed_offsets || !host_offsets || !item_pinned || !yuv_dsts || !yuv_results) {
            return false;
        }
        size_t total_yuv = 0, total_packed = 0, total_pageable = 0;

        for (size_t i = 0; i < n; ++i) {
            const ImageInfo& img = infos[i];
            const DecodeOptions& opt = opts[i];
            OutputSurface& dst = dsts[i];
            out_results[i] = result_for(ErrorCode::BackendUnavailable);
            if (dst.kind != kind || opt.scale != ScaleFactor::Scale1_1 || !opt.region.empty() ||
                opt.region.x || opt.region.y ||
                (opt.auto_orient && img.exif_orientation >= 2u) ||
                img.is_arithmetic || img.is_lossless ||
                (opt.upsample != UpsampleMode::Fancy && opt.upsample != UpsampleMode::Box) ||
                (opt.format != PixelFormat::RGBA32 && opt.format != PixelFormat::BGRA32 &&
                 opt.format != PixelFormat::NV12 && opt.format != PixelFormat::NV21) ||
                img.precision != 8 || !img.width || !img.height ||
                img.width > 65535u || img.height > 65535u) {
                return false;
            }
            if (img.num_components == 1u) {
                if (img.color_space != ColorSpace::Grayscale) return false;
            } else if (img.num_components == 3u && img.color_space == ColorSpace::YCbCr) {
                const auto& y = img.components[0];
                if ((y.h_samp != 1u && y.h_samp != 2u) || (y.v_samp != 1u && y.v_samp != 2u) ||
                    img.components[1].h_samp != 1u || img.components[1].v_samp != 1u ||
                    img.components[2].h_samp != 1u || img.components[2].v_samp != 1u ||
                    img.components[1].comp_width != img.components[2].comp_width ||
                    img.components[1].comp_height != img.components[2].comp_height) {
                    return false;
                }
            } else {
                return false;
            }

            const PixelFormat yuv_fmt = img.num_components == 1u ? PixelFormat::Gray8 : PixelFormat::PlanarYCbCr8;
            const DecodeOptions yuv_opt = DecodeOptions{}.with_format(yuv_fmt).with_upsample(opt.upsample);
            yuv_layouts[i] = compute_device_layout(img, yuv_opt, 0u);
            packed_layouts[i] = compute_device_layout(img, opt, 0u);
            host_layouts[i] = compute_output_layout(img, opt);
            if (!yuv_layouts[i].num_planes || !packed_layouts[i].num_planes || !host_layouts[i].num_planes) {
                return false;
            }

            if (kind == OutputKind::Device) {
                const DeviceSurface& ds = dst.device;
                if (ds.handle_type != DeviceHandleType::CudaDevicePtr || !ds.handle ||
                    ds.device_id != static_cast<uint64_t>(info.device_id) ||
                    ds.format != opt.format || ds.width != img.width || ds.height != img.height) {
                    return false;
                }
                const auto out_dev_layout = compute_device_layout(img, opt, ds.pitch_bytes);
                if (!out_dev_layout.num_planes ||
                    !driver.is_device_range(ds.handle, out_dev_layout.total_bytes, info.device_id)) {
                    return false;
                }
            } else {
                const HostSurface& hs = dst.host;
                if (hs.format != opt.format || hs.num_planes != host_layouts[i].num_planes) return false;
                bool all_pin = true;
                for (uint8_t c = 0; c < host_layouts[i].num_planes; ++c) {
                    const auto& expected = host_layouts[i].planes[c];
                    const auto& hp = hs.planes[c];
                    const size_t stride = hp.stride_bytes ? hp.stride_bytes : expected.stride_bytes;
                    size_t need = 0;
                    if (!hp.data || stride < expected.stride_bytes ||
                        !rectangle_bounds(stride, expected.stride_bytes, expected.height, need) ||
                        need - 1u > UINTPTR_MAX - reinterpret_cast<uintptr_t>(hp.data) || need > hp.size_bytes) {
                        return false;
                    }
                    all_pin &= driver.is_pinned_range(hp.data, need);
                }
                item_pinned[i] = all_pin ? 1u : 0u;
                if (!all_pin) {
                    host_offsets[i] = total_pageable;
                    if (!append(packed_layouts[i].total_bytes, total_pageable)) return false;
                }
            }

            if (!detail::align_up_size(total_yuv, 256u, total_yuv)) return false;
            yuv_offsets[i] = total_yuv;
            if (!append(yuv_layouts[i].total_bytes, total_yuv)) return false;
            if (kind == OutputKind::Host) {
                if (!detail::align_up_size(total_packed, 256u, total_packed)) return false;
                packed_offsets[i] = total_packed;
                if (!append(packed_layouts[i].total_bytes, total_packed)) return false;
            }
            if (opt.limits.max_memory_bytes &&
                yuv_layouts[i].total_bytes + (kind == OutputKind::Host ? packed_layouts[i].total_bytes : 0u) >
                    opt.limits.max_memory_bytes) {
                return false;
            }
        }

        drain_all_async();
        drain_vram();
        const size_t upload_bytes = n * (sizeof(CudaFrameDesc) + sizeof(FrameStatus));
        int rc = chain_yuv_buf.reserve(driver, total_yuv);
        if (!rc && kind == OutputKind::Host) rc = chain_packed_buf.reserve(driver, total_packed);
        if (!rc) rc = vram_frames.reserve(driver, n * sizeof(CudaFrameDesc));
        if (!rc) rc = vram_statuses.reserve(driver, n * sizeof(FrameStatus));
        if (!rc) rc = reserve_host_pinned(vram_pinned, vram_pinned_capacity, upload_bytes);
        if (!rc && total_pageable) rc = reserve_host_pinned(banks[0].pinned, banks[0].pinned_capacity, total_pageable);
        if (rc) return false;

        for (size_t i = 0; i < n; ++i) {
            yuv_dsts[i] = DeviceSurface::from_cuda(chain_yuv_buf.ptr + yuv_offsets[i], yuv_layouts[i],
                                                   static_cast<uint64_t>(info.device_id));
        }
        if (!decode_yuv_batch_fn(ctx, {yuv_dsts.get(), n}, {yuv_results.get(), n})) return false;

        auto* up_base = static_cast<uint8_t*>(vram_pinned);
        uint32_t max_w = 0, max_h = 0;
        size_t ok_count = 0;
        for (size_t i = 0; i < n; ++i) {
            CudaFrameDesc desc{};
            FrameStatus st{};
            if (yuv_results[i].ok()) {
                DeviceSurface packed_target = kind == OutputKind::Device
                    ? dsts[i].device
                    : DeviceSurface::from_cuda(chain_packed_buf.ptr + packed_offsets[i], packed_layouts[i],
                                               static_cast<uint64_t>(info.device_id));
                if (build_yuv_packed_desc(yuv_dsts[i], infos[i], packed_target, opts[i].upsample, desc)) {
                    const bool quad = quad_output(desc);
                    max_w = std::max(max_w, quad ? (desc.width + 1u) / 2u : desc.width);
                    max_h = std::max(max_h, quad ? (desc.height + 1u) / 2u : desc.height);
                    ++ok_count;
                } else {
                    st.error = static_cast<uint32_t>(ErrorCode::InvalidArgument);
                }
            } else {
                st.error = static_cast<uint32_t>(ErrorCode::UnsupportedFeature);
            }
            std::memcpy(up_base + i * sizeof(desc), &desc, sizeof(desc));
            std::memcpy(up_base + n * sizeof(desc) + i * sizeof(st), &st, sizeof(st));
        }

        if (ok_count) {
            rc = driver.upload(vram_frames.ptr, up_base, n * sizeof(CudaFrameDesc), decode_stream);
            if (!rc) rc = driver.upload(vram_statuses.ptr, up_base + n * sizeof(CudaFrameDesc),
                                        n * sizeof(FrameStatus), decode_stream);
            if (!rc) {
                auto count = static_cast<unsigned>(n);
                void* params[] = {&vram_frames.ptr, &count, &vram_statuses.ptr};
                rc = driver.launch(pack, (max_w + 15u) / 16u, (max_h + 15u) / 16u, count,
                                   16u, 16u, 1u, 0, decode_stream, params, nullptr);
            }
            rc = wait_stream_event(decode_stream, sync_event, rc);
            if (rc) {
                const ErrorCode derr = driver_error(rc);
                for (size_t i = 0; i < n; ++i) out_results[i] = result_for(derr);
                return false;
            }
        }

        if (kind == OutputKind::Host && ok_count) {
            bool queued = false;
            auto* stage_base = static_cast<uint8_t*>(banks[0].pinned);
            for (size_t i = 0; i < n; ++i) {
                if (!yuv_results[i].ok()) continue;
                const auto& pdl = packed_layouts[i];
                HostSurface& hs = dsts[i].host;
                const Address src_dev = chain_packed_buf.ptr + packed_offsets[i];
                if (item_pinned[i]) {
                    for (uint8_t c = 0; c < pdl.num_planes; ++c) {
                        const auto& dp = pdl.planes[c];
                        auto& hp = hs.planes[c];
                        const size_t stride = hp.stride_bytes ? hp.stride_bytes : dp.stride_bytes;
                        rc = read_rect(hp.data, stride, src_dev + dp.offset_bytes, dp.stride_bytes,
                                       dp.stride_bytes, dp.height, copy_stream, true);
                        if (rc) break;
                        queued = true;
                    }
                } else {
                    rc = driver.download(stage_base + host_offsets[i], src_dev, pdl.total_bytes, copy_stream);
                    queued = true;
                }
                if (rc) break;
            }
            if (queued) rc = wait_stream_event(copy_stream, sync_event, rc);
            if (rc) {
                const ErrorCode derr = driver_error(rc);
                for (size_t i = 0; i < n; ++i) out_results[i] = result_for(derr);
                return false;
            }
            const bool use_nt = total_pageable >= (4ULL << 20);
            for (size_t i = 0; i < n; ++i) {
                if (!yuv_results[i].ok()) continue;
                const auto& pdl = packed_layouts[i];
                HostSurface& hs = dsts[i].host;
                const auto* src_base = static_cast<const uint8_t*>(banks[0].pinned) + host_offsets[i];
                for (uint8_t c = 0; c < pdl.num_planes; ++c) {
                    const auto& dp = pdl.planes[c];
                    auto& hp = hs.planes[c];
                    const size_t stride = hp.stride_bytes ? hp.stride_bytes : dp.stride_bytes;
                    if (!item_pinned[i]) {
                        detail::copy_rows_streaming(hp.data, stride, src_base + dp.offset_bytes, dp.stride_bytes,
                                                    dp.stride_bytes, dp.height, use_nt);
                    }
                    hp.width = dp.width;
                    hp.height = dp.height;
                    hp.stride_bytes = stride;
                }
            }
        }

        bool all_ok = true;
        for (size_t i = 0; i < n; ++i) {
            if (!yuv_results[i].ok()) {
                out_results[i] = yuv_results[i];
                all_ok = false;
                continue;
            }
            DecodeResult res = result_for(ErrorCode::Ok, infos[i].height);
            res.actual_backend = yuv_results[i].actual_backend;
            res.diag.backend = yuv_results[i].actual_backend;
            res.warnings = yuv_results[i].warnings;
            out_results[i] = res;
        }
        return all_ok;
    }
};

CudaComputeBackend::CudaComputeBackend(CudaComputeConfig cfg) noexcept {
    std::unique_ptr<Impl> p(new (std::nothrow) Impl);
    if (p && p->initialize(cfg)) impl_ = p.release();
}

void CudaComputeBackend::close() noexcept {
    Impl* retired;
    {
        std::unique_lock<std::shared_mutex> lock(Impl::lifetime);
        retired = std::exchange(impl_, nullptr);
    }
    delete retired;
}

CudaComputeRuntimeInfo CudaComputeBackend::runtime_info() const noexcept {
    std::shared_lock<std::shared_mutex> lock(Impl::lifetime);
    return impl_ ? impl_->info : CudaComputeRuntimeInfo{};
}

bool CudaComputeBackend::supports(const ImageInfo& info, const DecodeOptions& opt, OutputKind kind) const noexcept {
    return is_available() && eligible(info, opt, kind);
}

BackendCostEstimate CudaComputeBackend::estimate_cost(const ImageInfo& info, const DecodeOptions& opt,
                                                     OutputKind kind, size_t batch_size, RoutePolicy) const noexcept {
    const auto rt = runtime_info();
    if (!rt.available || !eligible(info, opt, kind)) return {};
    const size_t n = std::max<size_t>(batch_size, 1);
    const size_t pixels = size_t(info.width) * info.height;
    size_t planes = 0;
    for (unsigned c = 0; c < info.num_components; ++c) {
        const auto& p = info.components[c];
        if (!append(size_t(p.comp_width) * p.comp_height, planes)) return {};
    }
    const bool planar = opt.format == PixelFormat::PlanarYCbCr8;
    const size_t out = compute_output_layout(info, opt).total_bytes;
    const uint32_t h = info.num_components == 1 ? 1u : info.components[0].h_samp;
    const uint32_t v = info.num_components == 1 ? 1u : info.components[0].v_samp;
    const size_t mcus = size_t(detail::ceil_div_u32(info.width, h * 8)) * detail::ceil_div_u32(info.height, v * 8);
    const size_t intervals_per_frame = info.restart_interval ? (mcus + info.restart_interval - 1) / info.restart_interval : 1;
    const size_t task_bytes = intervals_per_frame * sizeof(CudaIntervalTask);
    const size_t upload_bytes = sizeof(CudaFrameDesc) + sizeof(FrameStatus) + task_bytes +
                                group_count(intervals_per_frame) * sizeof(CudaCtaGroup);
    size_t device_bytes = upload_bytes;
    if ((!planar || kind == OutputKind::Host) && !append(planes, device_bytes)) return {};
    if (!planar && kind == OutputKind::Host && !append(out, device_bytes)) return {};
    BackendCostEstimate cost{};
    size_t host_bytes = std::max(kind == OutputKind::Host ? out : size_t{0}, upload_bytes);
    if (!append(task_bytes, host_bytes) ||
        !detail::checked_mul_size(n, device_bytes, cost.required_device_bytes) ||
        !detail::checked_mul_size(n, host_bytes, cost.required_host_bytes)) return {};
    const double count = static_cast<double>(n);
    const double concurrency = std::min(count * static_cast<double>(intervals_per_frame), 3.0 * rt.sm_count);
    const double mp = static_cast<double>(pixels) / 1e6;
    cost.estimated_microseconds = 110.0 / count + mp * (180.0 + 20000.0 / concurrency);
    if (kind == OutputKind::Host) cost.estimated_microseconds += static_cast<double>(out) / 12000.0;
    cost.supported = true;
    return cost;
}

DecodeResult CudaComputeBackend::decode_surface(std::span<const uint8_t> src, const ImageInfo& info,
                                                const DecodeOptions& opt, OutputSurface& dst) noexcept {
    if (dst.kind != OutputKind::Device && dst.kind != OutputKind::Host) return result_for(ErrorCode::InvalidArgument);
    return Impl::access(impl_, result_for(ErrorCode::BackendUnavailable), [&](Impl& p) {
        auto result = result_for(ErrorCode::BackendUnavailable);
        p.batch(1, [&](size_t) -> Input {
            return {src, opt, dst.kind == OutputKind::Host ? &dst.host : nullptr,
                    dst.kind == OutputKind::Device ? &dst.device : nullptr, nullptr, &info, result};
        }, dst.kind == OutputKind::Host, false, nullptr, nullptr);
        return result;
    });
}

bool CudaComputeBackend::decode_batch_host(std::span<BatchItem> items) noexcept {
    return decode_batch_host(items, nullptr);
}

bool CudaComputeBackend::decode_batch_host(std::span<BatchItem> items, IExecutor* exec) noexcept {
    return Impl::access(impl_, false, [&](Impl& p) {
        return p.batch(items.size(), [&](size_t i) -> Input {
            auto& item = items[i];
            return {item.src, item.opt, &item.dst, nullptr, &item.info, nullptr, item.result};
        }, true, false, nullptr, exec);
    });
}

bool CudaComputeBackend::submit_batch_host_async(std::span<BatchItem> items, IExecutor* exec) noexcept {
    return Impl::access(impl_, false, [&](Impl& p) {
        return p.batch(items.size(), [&](size_t i) -> Input {
            auto& item = items[i];
            return {item.src, item.opt, &item.dst, nullptr, &item.info, nullptr, item.result};
        }, true, true, nullptr, exec);
    });
}

bool CudaComputeBackend::wait_batch_host_async() noexcept {
    return Impl::access(impl_, false, [&](Impl& p) {
        return p.async_count && p.banks[p.async_head].is_host ? p.finish_oldest_async_bank() : false;
    });
}

bool CudaComputeBackend::decode_batch_device(std::span<const std::span<const uint8_t>> srcs,
                                            std::span<DeviceSurface> dsts, const DecodeOptions& opt,
                                            std::span<DecodeResult> results) noexcept {
    if (srcs.size() != dsts.size() || srcs.size() != results.size()) return false;
    return Impl::access(impl_, false, [&](Impl& p) {
        return p.batch(srcs.size(), [&](size_t i) -> Input {
            return {srcs[i], opt, nullptr, &dsts[i], nullptr, nullptr, results[i]};
        }, false, false, nullptr, nullptr);
    });
}

bool CudaComputeBackend::decode_batch_device(std::span<DeviceBatchItem> items) noexcept {
    return Impl::access(impl_, false, [&](Impl& p) {
        return p.batch(items.size(), [&](size_t i) -> Input {
            auto& item = items[i];
            return {item.src, item.opt, nullptr, &item.dst, &item.info, nullptr, item.result};
        }, false, false, nullptr, nullptr);
    });
}

bool CudaComputeBackend::submit_batch_device_async(std::span<const std::span<const uint8_t>> srcs,
                                                   std::span<DeviceSurface> dsts, const DecodeOptions& opt,
                                                   std::span<DecodeResult> results, void* cuda_stream) noexcept {
    if (srcs.size() != dsts.size() || srcs.size() != results.size()) return false;
    return Impl::access(impl_, false, [&](Impl& p) {
        return p.batch(srcs.size(), [&](size_t i) -> Input {
            return {srcs[i], opt, nullptr, &dsts[i], nullptr, nullptr, results[i]};
        }, false, true, cuda_stream, nullptr);
    });
}

bool CudaComputeBackend::wait_batch_device_async() noexcept {
    return Impl::access(impl_, false, [&](Impl& p) {
        return p.async_count && p.banks[p.async_head].is_device_batch ? p.finish_oldest_async_bank() : false;
    });
}

DecodeResult CudaComputeBackend::decode_vram_to_vram(const DeviceBufferView& src, DeviceSurface& dst,
                                                     const DecodeOptions& opt, void* cuda_stream) noexcept {
    return Impl::access(impl_, result_for(ErrorCode::BackendUnavailable), [&](Impl& p) {
        DecodeResult res = result_for(ErrorCode::BackendUnavailable);
        DeviceBufferView s_arr[1]{src};
        DeviceSurface d_arr[1]{dst};
        DecodeResult r_arr[1]{res};
        p.vram_batch(s_arr, d_arr, opt, r_arr, cuda_stream, true);
        dst = d_arr[0];
        return r_arr[0];
    });
}

bool CudaComputeBackend::decode_batch_vram_to_vram(std::span<const DeviceBufferView> srcs,
                                                   std::span<DeviceSurface> dsts, const DecodeOptions& opt,
                                                   std::span<DecodeResult> results, void* cuda_stream) noexcept {
    return Impl::access(impl_, false, [&](Impl& p) {
        return p.vram_batch(srcs, dsts, opt, results, cuda_stream, true);
    });
}

bool CudaComputeBackend::convert_yuv_to_packed_device(const DeviceSurface& yuv_src, const ImageInfo& info,
                                                      DeviceSurface& packed_dst, UpsampleMode upsample,
                                                      void* cuda_stream) noexcept {
    return Impl::access(impl_, false, [&](Impl& p) {
        return p.convert_yuv_packed(yuv_src, info, packed_dst, upsample, cuda_stream);
    });
}

namespace runtime_detail {

DecodeResult CudaBackendAccess::pack_external_yuv(
    CudaComputeBackend& cuda,
    const ImageInfo& info, const DecodeOptions& opt, OutputSurface& dst,
    DecodeResult (*decode_yuv_fn)(void* ctx, DeviceSurface& yuv_dst) noexcept, void* ctx) noexcept {
    return CudaComputeBackend::Impl::access(cuda.impl_, result_for(ErrorCode::BackendUnavailable),
        [&](CudaComputeBackend::Impl& p) {
            return p.pack_external_yuv_impl(info, opt, dst, decode_yuv_fn, ctx);
        });
}

bool CudaBackendAccess::pack_external_yuv_batch(
    CudaComputeBackend& cuda,
    std::span<const ImageInfo> infos, std::span<const DecodeOptions> opts, std::span<OutputSurface> dsts,
    bool (*decode_yuv_batch_fn)(void* ctx, std::span<DeviceSurface> yuv_dsts, std::span<DecodeResult> yuv_results) noexcept,
    void* ctx, std::span<DecodeResult> out_results) noexcept {
    return CudaComputeBackend::Impl::access(cuda.impl_, false, [&](CudaComputeBackend::Impl& p) {
        return p.pack_external_yuv_batch_impl(infos, opts, dsts, decode_yuv_batch_fn, ctx, out_results);
    });
}

} // namespace runtime_detail

uint64_t CudaComputeBackend::alloc_device(size_t bytes) noexcept {
    return Impl::access(impl_, uint64_t{0}, [&](Impl& p) -> uint64_t {
        if (!bytes || !p.reserve_owned_device()) return 0;
        Address ptr = 0;
        if (p.driver.alloc(&ptr, bytes) || !ptr) return 0;
        const uint64_t addr = static_cast<uint64_t>(ptr);
        p.owned_device[p.owned_device_count++] = addr;
        return addr;
    });
}

void CudaComputeBackend::free_device(uint64_t ptr) noexcept {
    if (ptr) {
        Impl::access(impl_, false, [&](Impl& p) {
            for (size_t i = 0; i < p.owned_device_count; ++i) {
                if (p.owned_device[i] != ptr) continue;
                p.owned_device[i] = p.owned_device[--p.owned_device_count];
                p.drain_all_async();
                p.drain_vram();
                return p.driver.free_device(ptr) == 0;
            }
            return false;
        });
    }
}

void* CudaComputeBackend::alloc_pinned_host(size_t bytes) noexcept {
    return Impl::access(impl_, static_cast<void*>(nullptr), [&](Impl& p) -> void* {
        if (!bytes || !p.reserve_owned_pinned()) return nullptr;
        void* ptr = nullptr;
        if (p.driver.alloc_host(&ptr, bytes, 0) || !ptr) return nullptr;
        p.owned_pinned[p.owned_pinned_count++] = ptr;
        return ptr;
    });
}

void CudaComputeBackend::free_pinned_host(void* ptr) noexcept {
    if (ptr) {
        Impl::access(impl_, false, [&](Impl& p) {
            for (size_t i = 0; i < p.owned_pinned_count; ++i) {
                if (p.owned_pinned[i] != ptr) continue;
                p.owned_pinned[i] = p.owned_pinned[--p.owned_pinned_count];
                p.drain_all_async();
                p.drain_vram();
                return p.driver.free_host(ptr) == 0;
            }
            return false;
        });
    }
}

bool CudaComputeBackend::copy_device_to_host(void* dst, size_t host_pitch, uint64_t src, size_t dev_pitch,
                                            size_t width, size_t height) noexcept {
    size_t host_bytes = 0, dev_bytes = 0;
    if (!dst || !src || !rectangle_bounds(host_pitch, width, height, host_bytes) ||
        !rectangle_bounds(dev_pitch, width, height, dev_bytes) || dev_bytes - 1 > UINT64_MAX - src ||
        host_bytes - 1 > UINTPTR_MAX - reinterpret_cast<uintptr_t>(dst)) return false;
    return Impl::access(impl_, false, [&](Impl& p) {
        p.drain_all_async();
        p.drain_vram();
        if (!p.driver.is_device_range(src, dev_bytes, p.info.device_id)) return false;
        if (p.driver.is_pinned_range(dst, host_bytes)) {
            return p.wait_stream_event(p.copy_stream, p.sync_event,
                                       p.read_rect(dst, host_pitch, src, dev_pitch, width, height, p.copy_stream, true)) == 0;
        }
        Impl::Bank& b = p.banks[0];
        if (p.reserve_host_pinned(b.pinned, b.pinned_capacity, width * height)) {
            return p.read_rect(dst, host_pitch, src, dev_pitch, width, height, p.copy_stream, false) == 0;
        }
        if (p.wait_stream_event(p.copy_stream, p.sync_event,
                                p.read_rect(b.pinned, width, src, dev_pitch, width, height, p.copy_stream, true))) {
            return false;
        }
        detail::copy_rows_streaming(static_cast<uint8_t*>(dst), host_pitch,
                                    static_cast<const uint8_t*>(b.pinned), width, width, height,
                                    width * height >= (4ULL << 20));
        return true;
    });
}

bool CudaComputeBackend::copy_host_to_device(uint64_t dev_dst, size_t dev_pitch, const void* host_src,
                                            size_t host_pitch, size_t width, size_t height,
                                            void* cuda_stream) noexcept {
    size_t host_bytes = 0, dev_bytes = 0;
    if (!dev_dst || !host_src || !rectangle_bounds(dev_pitch, width, height, dev_bytes) ||
        !rectangle_bounds(host_pitch, width, height, host_bytes) || dev_bytes - 1 > UINT64_MAX - dev_dst ||
        host_bytes - 1 > UINTPTR_MAX - reinterpret_cast<uintptr_t>(host_src)) return false;
    return Impl::access(impl_, false, [&](Impl& p) {
        if (!cuda_stream) {
            p.drain_all_async();
            p.drain_vram();
        }
        if (!p.driver.is_device_range(dev_dst, dev_bytes, p.info.device_id)) return false;
        Handle target = cuda_stream ? cuda_stream : p.decode_stream;
        const bool is_pinned = p.driver.is_pinned_range(host_src, host_bytes);
        if (width == dev_pitch && width == host_pitch && is_pinned) {
            const int rc = p.driver.upload(dev_dst, host_src, width * height, target);
            return rc == 0 && (cuda_stream != nullptr || p.wait_stream_event(target, p.sync_event) == 0);
        }
        Impl::Bank& b = p.banks[0];
        if (is_pinned) {
            Copy2D cp{};
            cp.src_type = 1;
            cp.src_host = host_src;
            cp.src_pitch = host_pitch;
            cp.dst_type = 2;
            cp.dst_device = dev_dst;
            cp.dst_pitch = dev_pitch;
            cp.width = width;
            cp.height = height;
            const int rc = p.driver.copy_rect(&cp, target);
            return rc == 0 && (cuda_stream != nullptr || p.wait_stream_event(target, p.sync_event) == 0);
        }
        if (cuda_stream) {
            // Host pointer may go out of scope if pageable; stage synchronously cleanly if needed, or copy via bank.
            p.drain_all_async();
        }
        if (p.reserve_host_pinned(b.pinned, b.pinned_capacity, width * height)) return false;
        detail::copy_rows_streaming(static_cast<uint8_t*>(b.pinned), width,
                                    static_cast<const uint8_t*>(host_src), host_pitch, width, height, false);
        int rc = 0;
        if (dev_pitch == width) {
            rc = p.driver.upload(dev_dst, b.pinned, width * height, target);
        } else {
            Copy2D cp{};
            cp.src_type = 1;
            cp.src_host = b.pinned;
            cp.src_pitch = width;
            cp.dst_type = 2;
            cp.dst_device = dev_dst;
            cp.dst_pitch = dev_pitch;
            cp.width = width;
            cp.height = height;
            rc = p.driver.copy_rect(&cp, target);
        }
        return p.wait_stream_event(target, p.sync_event, rc) == 0;
    });
}

bool CudaComputeBackend::copy_device_to_device(uint64_t dev_dst, size_t dst_pitch, uint64_t dev_src,
                                              size_t src_pitch, size_t width, size_t height,
                                              void* cuda_stream) noexcept {
    size_t dst_bytes = 0, src_bytes = 0;
    if (!dev_dst || !dev_src || !rectangle_bounds(dst_pitch, width, height, dst_bytes) ||
        !rectangle_bounds(src_pitch, width, height, src_bytes) || dst_bytes - 1 > UINT64_MAX - dev_dst ||
        src_bytes - 1 > UINT64_MAX - dev_src) return false;
    return Impl::access(impl_, false, [&](Impl& p) {
        if (!cuda_stream) {
            p.drain_all_async();
            p.drain_vram();
        }
        if (!p.driver.is_device_range(dev_dst, dst_bytes, p.info.device_id) ||
            !p.driver.is_device_range(dev_src, src_bytes, p.info.device_id)) return false;
        Handle target = cuda_stream ? cuda_stream : p.decode_stream;
        int rc = 0;
        if (dst_pitch == width && src_pitch == width) {
            rc = p.driver.copy_d2d(dev_dst, dev_src, width * height, target);
        } else {
            Copy2D cp{};
            cp.src_type = 2;
            cp.src_device = dev_src;
            cp.src_pitch = src_pitch;
            cp.dst_type = 2;
            cp.dst_device = dev_dst;
            cp.dst_pitch = dst_pitch;
            cp.width = width;
            cp.height = height;
            rc = p.driver.copy_rect(&cp, target);
        }
        if (rc) return false;
        return cuda_stream != nullptr || p.wait_stream_event(target, p.sync_event) == 0;
    });
}

bool CudaComputeBackend::synchronize() noexcept {
    return Impl::access(impl_, false, [](Impl& p) {
        p.drain_all_async();
        p.drain_vram();
        return p.wait_stream_event(p.decode_stream, p.sync_event) == 0 &&
               p.wait_stream_event(p.copy_stream, p.sync_event) == 0;
    });
}

#else
CudaComputeBackend::CudaComputeBackend(CudaComputeConfig) noexcept {}
CudaComputeRuntimeInfo CudaComputeBackend::runtime_info() const noexcept { return {}; }
bool CudaComputeBackend::supports(const ImageInfo&, const DecodeOptions&, OutputKind) const noexcept { return false; }
BackendCostEstimate CudaComputeBackend::estimate_cost(const ImageInfo&, const DecodeOptions&, OutputKind,
                                                     size_t, RoutePolicy) const noexcept { return {}; }
DecodeResult CudaComputeBackend::decode_surface(std::span<const uint8_t>, const ImageInfo&,
                                                const DecodeOptions&, OutputSurface&) noexcept {
    return result_for(ErrorCode::BackendUnavailable);
}
bool CudaComputeBackend::decode_batch_host(std::span<BatchItem>) noexcept { return false; }
bool CudaComputeBackend::decode_batch_host(std::span<BatchItem>, IExecutor*) noexcept { return false; }
bool CudaComputeBackend::submit_batch_host_async(std::span<BatchItem>, IExecutor*) noexcept { return false; }
bool CudaComputeBackend::wait_batch_host_async() noexcept { return false; }
bool CudaComputeBackend::decode_batch_device(std::span<const std::span<const uint8_t>>, std::span<DeviceSurface>,
                                            const DecodeOptions&, std::span<DecodeResult>) noexcept { return false; }
bool CudaComputeBackend::decode_batch_device(std::span<DeviceBatchItem>) noexcept { return false; }
bool CudaComputeBackend::submit_batch_device_async(std::span<const std::span<const uint8_t>>, std::span<DeviceSurface>,
                                                   const DecodeOptions&, std::span<DecodeResult>, void*) noexcept { return false; }
bool CudaComputeBackend::wait_batch_device_async() noexcept { return false; }
DecodeResult CudaComputeBackend::decode_vram_to_vram(const DeviceBufferView&, DeviceSurface&,
                                                     const DecodeOptions&, void*) noexcept {
    return result_for(ErrorCode::BackendUnavailable);
}
bool CudaComputeBackend::decode_batch_vram_to_vram(std::span<const DeviceBufferView>, std::span<DeviceSurface>,
                                                   const DecodeOptions&, std::span<DecodeResult>, void*) noexcept {
    return false;
}
bool CudaComputeBackend::convert_yuv_to_packed_device(const DeviceSurface&, const ImageInfo&, DeviceSurface&,
                                                      UpsampleMode, void*) noexcept { return false; }
namespace runtime_detail {

DecodeResult CudaBackendAccess::pack_external_yuv(
    CudaComputeBackend&, const ImageInfo&, const DecodeOptions&, OutputSurface&,
    DecodeResult (*)(void*, DeviceSurface&) noexcept, void*) noexcept {
    return result_for(ErrorCode::BackendUnavailable);
}
bool CudaBackendAccess::pack_external_yuv_batch(
    CudaComputeBackend&, std::span<const ImageInfo>, std::span<const DecodeOptions>, std::span<OutputSurface>,
    bool (*)(void*, std::span<DeviceSurface>, std::span<DecodeResult>) noexcept, void*,
    std::span<DecodeResult>) noexcept {
    return false;
}

} // namespace runtime_detail
uint64_t CudaComputeBackend::alloc_device(size_t) noexcept { return 0; }
void CudaComputeBackend::free_device(uint64_t) noexcept {}
void* CudaComputeBackend::alloc_pinned_host(size_t) noexcept { return nullptr; }
void CudaComputeBackend::free_pinned_host(void*) noexcept {}
bool CudaComputeBackend::copy_device_to_host(void*, size_t, uint64_t, size_t, size_t, size_t) noexcept { return false; }
bool CudaComputeBackend::copy_host_to_device(uint64_t, size_t, const void*, size_t, size_t, size_t, void*) noexcept { return false; }
bool CudaComputeBackend::copy_device_to_device(uint64_t, size_t, uint64_t, size_t, size_t, size_t, void*) noexcept { return false; }
bool CudaComputeBackend::synchronize() noexcept { return false; }
void CudaComputeBackend::close() noexcept { (void)impl_; }
#endif

CudaComputeBackend::~CudaComputeBackend() noexcept { close(); }
bool CudaComputeBackend::is_available() const noexcept { return runtime_info().available; }
BackendTier CudaComputeBackend::tier() const noexcept { return BackendTier::GpuCompute; }
BackendId CudaComputeBackend::id() const noexcept { return BackendId::CudaCompute; }

} // namespace litejpeg
