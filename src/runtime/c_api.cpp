// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "litejpeg/c_api.h"
#include "litejpeg/cuda_compute_backend.hpp"
#include "litejpeg/session.hpp"
#include "runtime/decoder_internal.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <new>
#include <optional>

namespace {

class CAllocatorBridge final : public litejpeg::IAllocator {
public:
    explicit CAllocatorBridge(const lj_allocator_t& c_alloc) noexcept : c_(c_alloc) {}

    const lj_allocator_t& callbacks() const noexcept { return c_; }

    void* allocate(size_t bytes, size_t alignment) noexcept override {
        return c_.alloc_fn(c_.user_ctx, bytes, alignment);
    }

    void deallocate(void* ptr, size_t bytes, size_t alignment) noexcept override {
        c_.free_fn(c_.user_ctx, ptr, bytes, alignment);
    }

private:
    lj_allocator_t c_;
};

} // namespace

struct lj_decoder {
    std::optional<CAllocatorBridge> bridge;
    litejpeg::Session session;

    lj_decoder(const lj_allocator_t* alloc, litejpeg::SessionConfig config) noexcept
        : bridge(alloc ? std::optional<CAllocatorBridge>{*alloc} : std::nullopt),
          session([&]() noexcept {
              config.allocator = bridge ? &*bridge : nullptr;
              return config;
          }()) {}
};

namespace {

// Lock C11 ABI struct sizes and enum values to their C++20 counterparts at compile time.
static_assert(sizeof(lj_decoder_config_t) == 20);
static_assert(sizeof(lj_image_info_t) == 44);
static_assert(sizeof(void*) != 8 || sizeof(size_t) != 8 || sizeof(lj_decode_options_t) == 104);

// Lock C11 ABI enum values to their C++20 counterparts.
static_assert(LJ_ERROR_OK == static_cast<uint32_t>(litejpeg::ErrorCode::Ok));
static_assert(LJ_ERROR_CANCELLED == static_cast<uint32_t>(litejpeg::ErrorCode::Cancelled));
static_assert(LJ_WARNING_PADDING_BITS_INVALID == static_cast<uint32_t>(litejpeg::WarningFlag::PaddingBitsInvalid));
static_assert(LJ_PIXEL_RGB24 == static_cast<uint8_t>(litejpeg::PixelFormat::RGB24));
static_assert(LJ_PIXEL_GRAY16 == static_cast<uint8_t>(litejpeg::PixelFormat::Gray16));
static_assert(LJ_UPSAMPLE_BOX == static_cast<uint8_t>(litejpeg::UpsampleMode::Box));
static_assert(LJ_IDCT_IFAST == static_cast<uint8_t>(litejpeg::IdctMode::IFast));
static_assert(LJ_SCALE_1_8 == static_cast<uint8_t>(litejpeg::ScaleFactor::Scale1_8));
static_assert(LJ_POLICY_PERMISSIVE == static_cast<uint8_t>(litejpeg::ErrorPolicy::Permissive));
static_assert(LJ_BACKEND_CUDA_COMPUTE == static_cast<uint8_t>(litejpeg::BackendId::CudaCompute));
static_assert(LJ_COLOR_YCCK == static_cast<uint8_t>(litejpeg::ColorSpace::Ycck));
static_assert(LJ_ROUTE_MIN_POWER == static_cast<uint8_t>(litejpeg::RoutePolicy::MinPower));
static_assert(LJ_TIER_GPU_COMPUTE == static_cast<uint8_t>(litejpeg::BackendTier::GpuCompute));
static_assert(LJ_HANDLE_D3D12_RESOURCE == static_cast<uint8_t>(litejpeg::DeviceHandleType::D3D12Resource));
static_assert(LJ_HANDLE_CV_PIXEL_BUFFER == static_cast<uint8_t>(litejpeg::DeviceHandleType::CvPixelBuffer));
static_assert(LJ_VALIDITY_COMPLETE_FULL_FRAME == static_cast<uint8_t>(litejpeg::OutputValidity::CompleteFullFrame));
static_assert(LJ_NVJPEG_HYBRID == static_cast<uint8_t>(litejpeg::NvJpegMode::Hybrid));

litejpeg::DecodeOptions translate_options(const lj_decode_options_t* c_opt) noexcept {
    litejpeg::DecodeOptions opt{};
    if (!c_opt || c_opt->struct_size < sizeof(*c_opt)) {
        return opt;
    }
    if (c_opt->format <= static_cast<uint8_t>(litejpeg::PixelFormat::Gray16)) {
        opt.format = static_cast<litejpeg::PixelFormat>(c_opt->format);
    }
    if (c_opt->upsample <= static_cast<uint8_t>(litejpeg::UpsampleMode::Box)) {
        opt.upsample = static_cast<litejpeg::UpsampleMode>(c_opt->upsample);
    }
    if (c_opt->idct <= static_cast<uint8_t>(litejpeg::IdctMode::IFast)) {
        opt.idct = static_cast<litejpeg::IdctMode>(c_opt->idct);
    }
    if (c_opt->scale == 1 || c_opt->scale == 2 || c_opt->scale == 4 || c_opt->scale == 8) {
        opt.scale = static_cast<litejpeg::ScaleFactor>(c_opt->scale);
    }
    if (c_opt->error_policy <= static_cast<uint8_t>(litejpeg::ErrorPolicy::Permissive)) {
        opt.error_policy = static_cast<litejpeg::ErrorPolicy>(c_opt->error_policy);
    }
    if (c_opt->force_backend <= static_cast<uint8_t>(litejpeg::BackendId::CudaCompute)) {
        opt.force_backend = static_cast<litejpeg::BackendId>(c_opt->force_backend);
    }
    opt.allow_annex_k_default_dht = c_opt->allow_annex_k_default_dht != 0;
    opt.use_non_temporal_stores = c_opt->use_non_temporal_stores != 0;
    opt.strict_bit_exact_mode = c_opt->strict_bit_exact_mode != 0;
    if (c_opt->max_width > 0) opt.limits.max_width = c_opt->max_width;
    if (c_opt->max_height > 0) opt.limits.max_height = c_opt->max_height;
    if (c_opt->max_pixels > 0) opt.limits.max_pixels = c_opt->max_pixels;
    if (c_opt->max_memory_bytes > 0) opt.limits.max_memory_bytes = c_opt->max_memory_bytes;
    if (c_opt->max_scans > 0) opt.limits.max_scans = c_opt->max_scans;
    opt.limits.max_metadata_bytes = c_opt->max_metadata_bytes;
    opt.limits.max_fill_bytes = c_opt->max_fill_bytes;
    opt.limits.max_block_visits = c_opt->max_block_visits;
    opt.region.x = c_opt->crop_x;
    opt.region.y = c_opt->crop_y;
    opt.region.width = c_opt->crop_width;
    opt.region.height = c_opt->crop_height;
    if (c_opt->cancel_fn) {
        opt.cancel_ctx = const_cast<lj_decode_options_t*>(c_opt);
        opt.cancel_callback = [](void* ctx) noexcept {
            const auto* options = static_cast<const lj_decode_options_t*>(ctx);
            return options->cancel_fn(options->cancel_ctx) != 0;
        };
    }
    opt.auto_orient = c_opt->auto_orient != 0;
    return opt;
}

void fill_c_info(const litejpeg::ImageInfo& src, lj_image_info_t* dst) noexcept {
    if (!dst || dst->struct_size < sizeof(*dst)) return;
    dst->width            = src.width;
    dst->height           = src.height;
    dst->scaled_width     = src.scaled_width;
    dst->scaled_height    = src.scaled_height;
    dst->restart_interval = src.restart_interval;
    dst->scan_count       = src.scan_count;
    dst->num_components   = src.num_components;
    dst->precision        = src.precision;
    dst->color_space      = static_cast<uint8_t>(src.color_space);
    dst->is_progressive   = src.is_progressive ? 1 : 0;
    dst->is_arithmetic    = src.is_arithmetic ? 1 : 0;
    dst->is_lossless      = src.is_lossless ? 1 : 0;
    dst->exif_orientation = src.exif_orientation;
    dst->max_h_samp       = src.max_h_samp;
    dst->max_v_samp       = src.max_v_samp;
    for (size_t i = 0; i < 4; ++i) {
        dst->h_samp[i] = src.components[i].h_samp;
        dst->v_samp[i] = src.components[i].v_samp;
    }
}

litejpeg::ImageInfo import_image(const lj_image_info_t& src) noexcept {
    litejpeg::ImageInfo image{};
    image.width = src.width;
    image.height = src.height;
    image.precision = src.precision ? src.precision : 8u;
    image.num_components = src.num_components;
    image.color_space = static_cast<litejpeg::ColorSpace>(src.color_space);
    image.exif_orientation = src.exif_orientation;
    image.is_arithmetic = src.is_arithmetic != 0;
    image.is_lossless = src.is_lossless != 0;
    image.max_h_samp = src.max_h_samp;
    image.max_v_samp = src.max_v_samp;
    for (unsigned i = 0; i < 4; ++i) {
        image.components[i].h_samp = src.h_samp[i];
        image.components[i].v_samp = src.v_samp[i];
    }
    if (image.max_h_samp && image.max_v_samp) {
        for (auto& c : image.components) {
            c.comp_width = litejpeg::layout_detail::component_extent(image.width, c.h_samp, image.max_h_samp, 8);
            c.comp_height = litejpeg::layout_detail::component_extent(image.height, c.v_samp, image.max_v_samp, 8);
        }
    }
    return image;
}

litejpeg::DeviceSurface import_surface(const lj_device_surface_t& s) noexcept {
    return {static_cast<litejpeg::DeviceHandleType>(s.handle_type), s.handle, s.device_id,
            s.width, s.height, s.pitch_bytes, static_cast<litejpeg::PixelFormat>(s.format), s.completion_fence};
}

litejpeg::StreamReader import_reader(const lj_stream_reader_t& reader) noexcept {
    return {
        const_cast<lj_stream_reader_t*>(&reader),
        [](void* ctx, uint8_t* dst, size_t max_bytes) noexcept -> int64_t {
            const auto* cr = static_cast<const lj_stream_reader_t*>(ctx);
            return cr->read_fn(cr->user_ctx, dst, max_bytes);
        }
    };
}

lj_decode_result_t translate_result(const litejpeg::DecodeResult& r) noexcept {
    lj_decode_result_t out{};
    out.struct_size     = sizeof(lj_decode_result_t);
    out.error_code      = static_cast<uint32_t>(r.code);
    out.warnings        = r.warnings;
    out.actual_backend  = static_cast<uint8_t>(r.actual_backend);
    out.output_validity = static_cast<uint8_t>(r.output.validity);
    out.valid_rows      = r.output.valid_rows;
    out.total_rows      = r.output.total_rows;
    out.diag_byte_offset = r.diag.byte_offset;
    out.diag_mcu_index  = r.diag.mcu_index;
    return out;
}

lj_decode_result_t result_with_code(litejpeg::ErrorCode code) noexcept {
    litejpeg::DecodeResult result{};
    result.code = code;
    return translate_result(result);
}

litejpeg::DecodeResult contiguous_surface(const litejpeg::Decoder& decoder, std::span<const uint8_t> src,
    uint8_t* dst, size_t len, size_t stride, const litejpeg::DecodeOptions& opt, litejpeg::HostSurface& surface,
    litejpeg::ImageInfo& info) noexcept {
    if (litejpeg::layout_detail::plane_count(opt.format) == 1) {
        surface = litejpeg::HostSurface::from_packed(dst, len, 0, 0, stride, opt.format);
        return {};
    }
    const auto probe = decoder.probe_header(src, info, opt);
    if (!probe.ok()) return probe;
    const auto layout = litejpeg::compute_output_layout(info, opt);
    if (!layout.num_planes) {
        if (opt.format == litejpeg::PixelFormat::PlanarYCbCr8 && info.num_components != 3)
            return {litejpeg::ErrorCode::UnsupportedFeature};
        return {litejpeg::ErrorCode::InvalidArgument};
    }
    if (len < layout.total_bytes) return {litejpeg::ErrorCode::OutputBufferTooSmall};
    surface = litejpeg::HostSurface::from_contiguous(dst, len, layout);
    return {};
}

bool equal_vram_options(const litejpeg::DecodeOptions& a, const litejpeg::DecodeOptions& b) noexcept {
    return a.format == b.format && a.upsample == b.upsample && a.idct == b.idct && a.scale == b.scale &&
           a.error_policy == b.error_policy && a.force_backend == b.force_backend &&
           a.allow_annex_k_default_dht == b.allow_annex_k_default_dht &&
           a.use_non_temporal_stores == b.use_non_temporal_stores &&
           a.strict_bit_exact_mode == b.strict_bit_exact_mode && a.auto_orient == b.auto_orient &&
           a.region.x == b.region.x && a.region.y == b.region.y &&
           a.region.width == b.region.width && a.region.height == b.region.height &&
           a.cancel_flag == b.cancel_flag && a.cancel_callback == b.cancel_callback &&
           a.cancel_ctx == b.cancel_ctx &&
           a.limits.max_width == b.limits.max_width && a.limits.max_height == b.limits.max_height &&
           a.limits.max_pixels == b.limits.max_pixels &&
           a.limits.max_memory_bytes == b.limits.max_memory_bytes &&
           a.limits.max_fill_bytes == b.limits.max_fill_bytes &&
           a.limits.max_metadata_bytes == b.limits.max_metadata_bytes &&
           a.limits.max_scans == b.limits.max_scans;
}

template <typename T, size_t StackCap>
struct BatchBuffer {
    T stack[StackCap]{};
    std::unique_ptr<T[]> heap;
    T* data = stack;
    size_t cap = StackCap;

    void reserve_or_fallback(size_t want) noexcept {
        if (want <= StackCap) return;
        std::unique_ptr<T[]> next(new (std::nothrow) T[want]{});
        if (next) {
            heap = std::move(next);
            data = heap.get();
            cap = want;
        }
    }
};

} // namespace

extern "C" {

uint32_t lj_abi_version(void) {
    return LITEJPEG_ABI_VERSION;
}

const char* lj_error_string(uint32_t error_code) {
    return litejpeg::to_string(static_cast<litejpeg::ErrorCode>(error_code));
}

const char* lj_backend_name(uint8_t backend_id) {
    return litejpeg::to_string(static_cast<litejpeg::BackendId>(backend_id));
}

void lj_decoder_config_init(lj_decoder_config_t* config) {
    if (!config) return;
    std::memset(config, 0, sizeof(*config));
    config->struct_size = sizeof(*config);
    config->gpu_device_id = -1;
    config->gpu_blocking_sync = 1;
    config->vulkan_prefer_discrete = 1;
}

void lj_decode_options_init(lj_decode_options_t* opt) {
    if (!opt) return;
    std::memset(opt, 0, sizeof(*opt));
    opt->struct_size = sizeof(lj_decode_options_t);
    opt->scale = 1;
    litejpeg::DecodeLimits def_lim{};
    opt->max_width        = def_lim.max_width;
    opt->max_height       = def_lim.max_height;
    opt->max_pixels       = def_lim.max_pixels;
    opt->max_memory_bytes = def_lim.max_memory_bytes;
    opt->max_scans        = def_lim.max_scans;
    opt->strict_bit_exact_mode = 1;
    opt->max_metadata_bytes = def_lim.max_metadata_bytes;
    opt->max_fill_bytes = def_lim.max_fill_bytes;
    opt->max_block_visits = def_lim.max_block_visits;
}

void lj_memory_policy_init(lj_memory_policy_t* policy) {
    if (!policy) return;
    std::memset(policy, 0, sizeof(*policy));
    policy->struct_size = sizeof(lj_memory_policy_t);
    litejpeg::MemoryPolicy def_pol{};
    policy->soft_retain_bytes = def_pol.soft_retain_bytes;
    policy->hard_limit_bytes  = def_pol.hard_limit_bytes;
    policy->zero_on_reclaim   = def_pol.zero_on_reclaim ? 1 : 0;
}

lj_decoder_t* lj_decoder_create(const lj_allocator_t* alloc, const lj_memory_policy_t* policy) {
    lj_decoder_config_t config{};
    lj_decoder_config_init(&config);
    config.cpu_threads = 1;
    return lj_decoder_create_ex(alloc, policy, &config);
}

lj_decoder_t* lj_decoder_create_ex(const lj_allocator_t* alloc, const lj_memory_policy_t* policy,
                                   const lj_decoder_config_t* config) {
    litejpeg::SessionConfig cfg{};
    if (config) {
        if (config->struct_size < sizeof(*config) || config->route_policy > LJ_ROUTE_MIN_POWER ||
            config->nvjpeg_mode > LJ_NVJPEG_HYBRID) {
            return nullptr;
        }
        cfg.cpu_threads = config->cpu_threads;
        cfg.route_policy = static_cast<litejpeg::RoutePolicy>(config->route_policy);
        cfg.enable_nvjpeg = config->enable_nvjpeg != 0;
        cfg.enable_cuda_compute = config->enable_cuda_compute != 0;
        cfg.enable_vulkan_compute = config->enable_vulkan_compute != 0;
        cfg.enable_videotoolbox = config->enable_videotoolbox != 0;
        cfg.nvjpeg.mode = static_cast<litejpeg::NvJpegMode>(config->nvjpeg_mode);
        const int cuda_dev = (config->gpu_device_id >= 0) ? config->gpu_device_id : 0;
        cfg.nvjpeg.device_id = cfg.cuda_compute.device_id = cuda_dev;
        cfg.nvjpeg.blocking_sync = cfg.cuda_compute.blocking_sync = (config->gpu_blocking_sync != 0);
        cfg.vulkan_compute.device_id = config->gpu_device_id;
        cfg.vulkan_compute.prefer_discrete = config->vulkan_prefer_discrete != 0;
    }
    if (policy) {
        if (policy->struct_size < sizeof(*policy)) return nullptr;
        cfg.memory_policy = {policy->soft_retain_bytes, policy->hard_limit_bytes, policy->zero_on_reclaim != 0};
    }
    if (alloc && (alloc->struct_size < sizeof(*alloc) || !alloc->alloc_fn || !alloc->free_fn)) return nullptr;
    void* mem = alloc ? alloc->alloc_fn(alloc->user_ctx, sizeof(lj_decoder_t), alignof(lj_decoder_t))
                      : litejpeg::default_allocator()->allocate(sizeof(lj_decoder_t), alignof(lj_decoder_t));
    return mem ? new (mem) lj_decoder_t(alloc, cfg) : nullptr;
}

void lj_decoder_destroy(lj_decoder_t* dec) {
    if (!dec) return;
    const lj_allocator_t alloc = dec->bridge ? dec->bridge->callbacks() : lj_allocator_t{};
    dec->~lj_decoder();
    if (alloc.free_fn) alloc.free_fn(alloc.user_ctx, dec, sizeof(lj_decoder_t), alignof(lj_decoder_t));
    else litejpeg::default_allocator()->deallocate(dec, sizeof(lj_decoder_t), alignof(lj_decoder_t));
}

void lj_decoder_reclaim(lj_decoder_t* dec) {
    if (dec) {
        dec->session.decoder().reclaim();
    }
}

lj_decode_result_t lj_probe_header(
    const lj_decoder_t* dec,
    const uint8_t* src,
    size_t src_len,
    const lj_decode_options_t* opt,
    lj_image_info_t* out_info) {
    if (!dec || (!src && src_len > 0)) {
        litejpeg::DecodeResult err{};
        err.code = litejpeg::ErrorCode::InvalidArgument;
        return translate_result(err);
    }
    litejpeg::ImageInfo info{};
    litejpeg::DecodeOptions cpp_opt = translate_options(opt);
    litejpeg::DecodeResult r = dec->session.decoder().probe_header(std::span<const uint8_t>(src, src_len), info, cpp_opt);
    if (r.ok()) {
        fill_c_info(info, out_info);
    }
    return translate_result(r);
}

lj_decode_result_t lj_probe_stream(
    const lj_decoder_t* dec,
    const lj_stream_reader_t* reader,
    const lj_decode_options_t* opt,
    lj_image_info_t* out_info) {
    if (!dec || !reader || reader->struct_size < sizeof(lj_stream_reader_t) || !reader->read_fn) {
        return result_with_code(litejpeg::ErrorCode::InvalidArgument);
    }
    litejpeg::ImageInfo info{};
    const litejpeg::DecodeOptions cpp_opt = translate_options(opt);
    const litejpeg::DecodeResult r = dec->session.decoder().probe_stream(import_reader(*reader), info, cpp_opt);
    if (r.ok()) {
        fill_c_info(info, out_info);
    }
    return translate_result(r);
}

lj_decode_result_t lj_decode_stream_host(
    lj_decoder_t* dec,
    const lj_stream_reader_t* reader,
    uint8_t* dst,
    size_t dst_len,
    size_t dst_stride,
    const lj_decode_options_t* opt,
    lj_image_info_t* out_info) {
    if (!dec || !reader || reader->struct_size < sizeof(lj_stream_reader_t) || !reader->read_fn || !dst) {
        return result_with_code(litejpeg::ErrorCode::InvalidArgument);
    }
    const litejpeg::DecodeOptions cpp_opt = translate_options(opt);
    if (litejpeg::layout_detail::plane_count(cpp_opt.format) == 1u) {
        litejpeg::HostSurface surf = litejpeg::HostSurface::from_packed(dst, dst_len, 0, 0, dst_stride, cpp_opt.format);
        litejpeg::ImageInfo info{};
        const litejpeg::DecodeResult r = dec->session.decoder().decode_stream(import_reader(*reader), surf, cpp_opt, &info);
        if (out_info && (r.ok() || info.width > 0u)) {
            fill_c_info(info, out_info);
        }
        return translate_result(r);
    }

    // Multi-plane contiguous host formats need probe_header before setting plane offsets, so pull once.
    litejpeg::IAllocator* alloc = dec->bridge ? static_cast<litejpeg::IAllocator*>(&*dec->bridge)
                                              : litejpeg::default_allocator();
    litejpeg::runtime_detail::ScopedAllocBuffer buf;
    const auto pull = litejpeg::runtime_detail::pull_stream_to_eof(*alloc, import_reader(*reader), cpp_opt, buf);
    if (!pull.ok()) {
        return translate_result(pull);
    }

    litejpeg::ImageInfo info{};
    litejpeg::HostSurface host{};
    const auto prepared = contiguous_surface(dec->session.decoder(), {buf.data, buf.len}, dst, dst_len, dst_stride,
                                             cpp_opt, host, info);
    if (!prepared.ok()) {
        return translate_result(prepared);
    }
    const auto r = dec->session.decoder().decode({buf.data, buf.len}, host, cpp_opt, &info);
    if (out_info && (r.ok() || info.width > 0u)) {
        fill_c_info(info, out_info);
    }
    return translate_result(r);
}

lj_decode_result_t lj_query_required_scratch(
    const lj_decoder_t* dec,
    const uint8_t* src,
    size_t src_len,
    const lj_decode_options_t* opt,
    size_t* out_bytes,
    size_t* out_alignment) {
    if (!dec || (!src && src_len > 0) || !out_bytes || !out_alignment) {
        litejpeg::DecodeResult err{};
        err.code = litejpeg::ErrorCode::InvalidArgument;
        return translate_result(err);
    }
    litejpeg::ScratchRequirement req{};
    litejpeg::DecodeOptions cpp_opt = translate_options(opt);
    litejpeg::DecodeResult r = dec->session.decoder().query_required_scratch(
        std::span<const uint8_t>(src, src_len), cpp_opt, req);
    *out_bytes = req.bytes;
    *out_alignment = req.alignment;
    return translate_result(r);
}

lj_decode_result_t lj_query_memory_footprint(
    const lj_decoder_t* dec,
    lj_memory_footprint_t* out_footprint) {
    if (!dec || !out_footprint || out_footprint->struct_size < sizeof(lj_memory_footprint_t)) {
        litejpeg::DecodeResult err{};
        err.code = litejpeg::ErrorCode::InvalidArgument;
        return translate_result(err);
    }
    litejpeg::MemoryFootprint fp = dec->session.decoder().query_memory_footprint();
    out_footprint->owned_in_use_bytes   = fp.owned_in_use_bytes;
    out_footprint->owned_retained_bytes = fp.owned_retained_bytes;
    out_footprint->peak_owned_bytes     = fp.peak_owned_bytes;
    out_footprint->pinned_host_bytes    = fp.pinned_host_bytes;
    out_footprint->estimated_device_bytes = fp.estimated_device_bytes;
    litejpeg::DecodeResult ok{};
    return translate_result(ok);
}

lj_decode_result_t lj_decode_host(
    lj_decoder_t* dec,
    const uint8_t* src,
    size_t src_len,
    uint8_t* dst,
    size_t dst_len,
    size_t dst_stride,
    const lj_decode_options_t* opt,
    lj_image_info_t* out_info) {
    if (!dec || (!src && src_len > 0) || !dst) {
        litejpeg::DecodeResult err{};
        err.code = litejpeg::ErrorCode::InvalidArgument;
        return translate_result(err);
    }
    litejpeg::DecodeOptions cpp_opt = translate_options(opt);
    litejpeg::ImageInfo info{};
    litejpeg::HostSurface host{};
    const auto prepared = contiguous_surface(dec->session.decoder(), {src, src_len}, dst, dst_len, dst_stride,
                                             cpp_opt, host, info);
    if (!prepared.ok()) return translate_result(prepared);
    const auto r = dec->session.decoder().decode({src, src_len}, host, cpp_opt, &info);
    if (out_info && (r.ok() || info.width > 0)) {
        fill_c_info(info, out_info);
    }
    return translate_result(r);
}

static lj_decode_result_t compute_layout(const lj_image_info_t* info, const lj_decode_options_t* opt,
                                         size_t alignment, bool device, uint32_t pitch, lj_output_layout_t* out_layout) {
    if (!out_layout) return result_with_code(litejpeg::ErrorCode::InvalidArgument);
    *out_layout = {};
    if (!info || info->struct_size < sizeof(*info)) return result_with_code(litejpeg::ErrorCode::InvalidArgument);
    const auto options = translate_options(opt);
    const auto image = import_image(*info);
    const auto layout = device ? litejpeg::compute_device_layout(image, options, pitch) :
                                 litejpeg::compute_output_layout(image, options, alignment);
    if (!layout.num_planes) return result_with_code(litejpeg::ErrorCode::InvalidArgument);
    out_layout->format = static_cast<uint8_t>(layout.format);
    out_layout->width = layout.width;
    out_layout->height = layout.height;
    out_layout->num_planes = layout.num_planes;
    out_layout->total_bytes = layout.total_bytes;
    for (size_t i = 0; i < layout.num_planes; ++i) {
        const auto& p = layout.planes[i];
        out_layout->planes[i] = {p.offset_bytes, p.stride_bytes, p.size_bytes, p.width, p.height};
    }
    return result_with_code(litejpeg::ErrorCode::Ok);
}

lj_decode_result_t lj_compute_output_layout(const lj_image_info_t* info, const lj_decode_options_t* opt,
                                            size_t row_alignment, lj_output_layout_t* out_layout) {
    return compute_layout(info, opt, row_alignment, false, 0, out_layout);
}

lj_decode_result_t lj_compute_device_layout(const lj_image_info_t* info, const lj_decode_options_t* opt,
                                            uint32_t pitch, lj_output_layout_t* out_layout) {
    return compute_layout(info, opt, 1, true, pitch, out_layout);
}

lj_decode_result_t lj_decode_planar_host(
    lj_decoder_t* dec, const uint8_t* src, size_t src_len,
    uint8_t* y, size_t y_size, size_t y_stride,
    uint8_t* cb, size_t cb_size, size_t cb_stride,
    uint8_t* cr, size_t cr_size, size_t cr_stride,
    const lj_decode_options_t* opt, lj_image_info_t* out_info) {
    if (!dec || (!src && src_len) || !y || !cb || !cr) return result_with_code(litejpeg::ErrorCode::InvalidArgument);
    const auto options = translate_options(opt).with_format(litejpeg::PixelFormat::PlanarYCbCr8);
    litejpeg::HostSurface surface{options.format, 3, {{y, y_size, y_stride, 0, 0},
                                                      {cb, cb_size, cb_stride, 0, 0},
                                                      {cr, cr_size, cr_stride, 0, 0}}};
    litejpeg::ImageInfo info{};
    const auto result = dec->session.decoder().decode({src, src_len}, surface, options, &info);
    if (info.width) fill_c_info(info, out_info);
    return translate_result(result);
}

lj_decode_result_t lj_decode_batch_host(lj_decoder_t* dec, lj_batch_item_t* items, size_t count) {
    using namespace litejpeg;
    if (!dec || (!items && count)) return result_with_code(ErrorCode::InvalidArgument);
    auto first = result_with_code(ErrorCode::Ok);
    constexpr size_t stack_cap = ThreadPoolExecutor::kMaxThreads;
    BatchBuffer<BatchItem, stack_cap> batch;
    BatchBuffer<size_t, stack_cap> indices;
    if (count > stack_cap) {
        batch.reserve_or_fallback(count);
        indices.reserve_or_fallback(count);
    }
    const size_t capacity = std::min(batch.cap, indices.cap);
    while (count) {
        const size_t n = std::min(count, capacity);
        size_t used = 0;
        for (size_t i = 0; i < n; ++i) {
            auto& item = items[i];
            if ((!item.src && item.src_len) || !item.dst) {
                item.result = result_with_code(ErrorCode::InvalidArgument);
                continue;
            }
            auto& b = batch.data[used];
            b.src = {item.src, item.src_len};
            b.opt = translate_options(item.opt);
            const auto prepared = contiguous_surface(dec->session.decoder(), b.src, item.dst, item.dst_len,
                                                     item.dst_stride, b.opt, b.dst, b.info);
            if (b.info.width) fill_c_info(b.info, item.out_info);
            if (!prepared.ok()) {
                item.result = translate_result(prepared);
                continue;
            }
            indices.data[used++] = i;
        }
        dec->session.decoder().decode_batch({batch.data, used});
        for (size_t j = 0; j < used; ++j) {
            auto& item = items[indices.data[j]];
            item.result = translate_result(batch.data[j].result);
            if (batch.data[j].info.width) fill_c_info(batch.data[j].info, item.out_info);
        }
        for (size_t i = 0; i < n && first.error_code == LJ_ERROR_OK; ++i) first = items[i].result;
        items += n;
        count -= n;
    }
    return first;
}

lj_decode_result_t lj_decode_host_with_scratch(
    lj_decoder_t* dec,
    const uint8_t* src,
    size_t src_len,
    uint8_t* dst,
    size_t dst_len,
    size_t dst_stride,
    uint8_t* scratch,
    size_t scratch_len,
    const lj_decode_options_t* opt,
    lj_image_info_t* out_info) {
    if (!dec || (!src && src_len > 0) || !dst || (!scratch && scratch_len > 0)) {
        litejpeg::DecodeResult err{};
        err.code = litejpeg::ErrorCode::InvalidArgument;
        return translate_result(err);
    }
    litejpeg::DecodeOptions cpp_opt = translate_options(opt);
    litejpeg::HostSurface surf{};
    litejpeg::ImageInfo info{};
    const auto prepared = contiguous_surface(dec->session.decoder(), {src, src_len}, dst, dst_len, dst_stride,
                                             cpp_opt, surf, info);
    if (!prepared.ok()) return translate_result(prepared);
    litejpeg::DecodeResult r = dec->session.decoder().decode_with_scratch(
        std::span<const uint8_t>(src, src_len), surf,
        std::span<uint8_t>(scratch, scratch_len), cpp_opt, &info);
    if (out_info && (r.ok() || info.width > 0)) {
        fill_c_info(info, out_info);
    }
    return translate_result(r);
}

lj_decode_result_t lj_probe_capabilities(lj_runtime_capabilities_t* out) {
    if (!out || out->struct_size < sizeof(*out)) return result_with_code(litejpeg::ErrorCode::InvalidArgument);
    const auto& caps = litejpeg::probe_runtime_capabilities();
    const auto& d = caps.device;
    out->best_cpu_backend = static_cast<uint8_t>(caps.best_cpu_backend);
    out->logical_cores = caps.logical_cores;
    out->has_sse41 = caps.has_sse41;
    out->has_avx2 = caps.has_avx2;
    out->has_avx512 = caps.has_avx512;
    out->has_neon = caps.has_neon;
    out->has_vulkan_runtime = d.has_vulkan_runtime;
    out->has_d3d12_runtime = d.has_d3d12_runtime;
    out->has_cuda_runtime = d.has_cuda_runtime;
    out->has_nvjpeg_runtime = d.has_nvjpeg_runtime;
    out->has_vaapi_runtime = d.has_vaapi_runtime;
    out->has_videotoolbox_runtime = d.has_videotoolbox_runtime;
    out->vulkan_device_count = d.vulkan_device_count;
    std::memcpy(out->primary_gpu_name, d.primary_gpu_name, sizeof(out->primary_gpu_name));
    return result_with_code(litejpeg::ErrorCode::Ok);
}

uint8_t lj_is_backend_available(uint8_t id) {
    return litejpeg::is_backend_available_on_host(static_cast<litejpeg::BackendId>(id));
}

lj_decode_result_t lj_probe_metadata(const lj_decoder_t* dec, const uint8_t* src, size_t len,
    const lj_decode_options_t* opt, lj_metadata_summary_t* out, uint8_t* icc, size_t capacity) {
    if (!dec || (!src && len) || !out || out->struct_size < sizeof(*out) || (!icc && capacity))
        return result_with_code(litejpeg::ErrorCode::InvalidArgument);
    litejpeg::MetadataSummary m{};
    const auto r = dec->session.decoder().probe_metadata({src,len}, m, {icc,capacity}, translate_options(opt));
    *out = {out->struct_size, m.has_jfif, m.has_adobe_app14, m.adobe_transform,
            m.exif.present, m.exif.big_endian, m.exif.orientation, m.has_icc_profile, m.icc_chunk_count,
            m.icc_profile_bytes, m.has_xmp, m.xmp_bytes, m.has_comment, m.comment_bytes};
    return translate_result(r);
}

lj_decode_result_t lj_enumerate_markers(const lj_decoder_t* dec, const uint8_t* src, size_t len,
    lj_marker_cb cb, void* user_ctx, const lj_decode_options_t* opt) {
    if (!dec || (!src && len) || !cb) return result_with_code(litejpeg::ErrorCode::InvalidArgument);
    struct MarkerBridge {
        lj_marker_cb cb;
        void* ctx;
    } bridge{cb, user_ctx};
    auto forward = [](void* raw, uint8_t marker, std::span<const uint8_t> payload) noexcept -> bool {
        const auto* b = static_cast<const MarkerBridge*>(raw);
        return b->cb(b->ctx, marker, payload.data(), payload.size()) != 0;
    };
    const auto r = dec->session.decoder().enumerate_markers({src, len}, forward, &bridge, translate_options(opt));
    return translate_result(r);
}

lj_decode_result_t lj_decoder_set_memory_policy(lj_decoder_t* dec, const lj_memory_policy_t* policy) {
    if (!dec || !policy || policy->struct_size < sizeof(*policy)) return result_with_code(litejpeg::ErrorCode::InvalidArgument);
    dec->session.decoder().set_memory_policy({policy->soft_retain_bytes, policy->hard_limit_bytes, policy->zero_on_reclaim != 0});
    return result_with_code(litejpeg::ErrorCode::Ok);
}

lj_decode_result_t lj_decoder_set_route_policy(lj_decoder_t* dec, uint8_t policy) {
    if (!dec || policy > LJ_ROUTE_MIN_POWER) return result_with_code(litejpeg::ErrorCode::InvalidArgument);
    dec->session.decoder().set_route_policy(static_cast<litejpeg::RoutePolicy>(policy));
    return result_with_code(litejpeg::ErrorCode::Ok);
}

lj_decode_result_t lj_decode_nv12_host(lj_decoder_t* dec, const uint8_t* src, size_t len, uint8_t nv21,
    uint8_t* y, size_t y_size, size_t y_stride, uint8_t* uv, size_t uv_size, size_t uv_stride,
    const lj_decode_options_t* opt, lj_image_info_t* out_info) {
    if (!dec || (!src && len) || !y || !uv) return result_with_code(litejpeg::ErrorCode::InvalidArgument);
    const auto options = translate_options(opt).with_format(nv21 ? litejpeg::PixelFormat::NV21 : litejpeg::PixelFormat::NV12);
    litejpeg::HostSurface dst{options.format, 2, {{y, y_size, y_stride, 0, 0}, {uv, uv_size, uv_stride, 0, 0}}};
    litejpeg::ImageInfo info{};
    const auto r = dec->session.decoder().decode({src, len}, dst, options, &info);
    if (info.width) fill_c_info(info, out_info);
    return translate_result(r);
}

lj_decode_result_t lj_decode_nv12_host_with_scratch(lj_decoder_t* dec, const uint8_t* src, size_t len, uint8_t nv21,
    uint8_t* y, size_t y_size, size_t y_stride, uint8_t* uv, size_t uv_size, size_t uv_stride,
    uint8_t* scratch, size_t scratch_len, const lj_decode_options_t* opt, lj_image_info_t* out_info) {
    if (!dec || (!src && len) || (!scratch && scratch_len) || !y || !uv)
        return result_with_code(litejpeg::ErrorCode::InvalidArgument);
    const auto options = translate_options(opt).with_format(nv21 ? litejpeg::PixelFormat::NV21 : litejpeg::PixelFormat::NV12);
    litejpeg::HostSurface dst{options.format, 2, {{y, y_size, y_stride, 0, 0}, {uv, uv_size, uv_stride, 0, 0}}};
    litejpeg::ImageInfo info{};
    const auto r = dec->session.decoder().decode_with_scratch({src, len}, dst, {scratch, scratch_len}, options, &info);
    if (info.width) fill_c_info(info, out_info);
    return translate_result(r);
}

lj_decode_result_t lj_decode_planar_host_with_scratch(lj_decoder_t* dec, const uint8_t* src, size_t len,
    uint8_t* y, size_t y_size, size_t y_stride, uint8_t* cb, size_t cb_size, size_t cb_stride,
    uint8_t* cr, size_t cr_size, size_t cr_stride, uint8_t* scratch, size_t scratch_len,
    const lj_decode_options_t* opt, lj_image_info_t* out_info) {
    if (!dec || (!src && len) || (!scratch && scratch_len) || !y || !cb || !cr)
        return result_with_code(litejpeg::ErrorCode::InvalidArgument);
    const auto options = translate_options(opt).with_format(litejpeg::PixelFormat::PlanarYCbCr8);
    litejpeg::HostSurface dst{options.format, 3, {{y, y_size, y_stride, 0, 0},
                                                  {cb, cb_size, cb_stride, 0, 0}, {cr, cr_size, cr_stride, 0, 0}}};
    litejpeg::ImageInfo info{};
    const auto r = dec->session.decoder().decode_with_scratch({src, len}, dst, {scratch, scratch_len}, options, &info);
    if (info.width) fill_c_info(info, out_info);
    return translate_result(r);
}

lj_decode_result_t lj_decode_coefficients(lj_decoder_t* dec, const uint8_t* src, size_t len,
    lj_coeff_output_t* out, const lj_decode_options_t* opt, lj_image_info_t* out_info) {
    if (!dec || (!src && len) || !out) return result_with_code(litejpeg::ErrorCode::InvalidArgument);
    litejpeg::CoeffOutput coeff{};
    coeff.num_planes = out->num_planes;
    for (unsigned i = 0; i < 4; ++i)
        coeff.planes[i] = {out->planes[i].data, out->planes[i].capacity_blocks};
    litejpeg::ImageInfo info{};
    const auto r = dec->session.decoder().decode_coefficients({src, len}, coeff, translate_options(opt), &info);
    out->num_planes = coeff.num_planes;
    for (unsigned i = 0; i < 4; ++i) {
        out->planes[i].blocks_h = coeff.planes[i].blocks_h;
        out->planes[i].blocks_v = coeff.planes[i].blocks_v;
    }
    if (info.width) fill_c_info(info, out_info);
    return translate_result(r);
}

uint8_t lj_has_gpu(const lj_decoder_t* dec) {
    return dec && dec->session.primary_accelerator();
}

uint8_t lj_primary_accelerator_id(const lj_decoder_t* dec) {
    const auto* accel = dec ? dec->session.primary_accelerator() : nullptr;
    return static_cast<uint8_t>(accel ? accel->id() : litejpeg::BackendId::Auto);
}

uint8_t lj_primary_gpu_id(const lj_decoder_t* dec) {
    return lj_primary_accelerator_id(dec);
}

uint64_t lj_gpu_alloc_device(lj_decoder_t* dec, size_t bytes) {
    auto* gpu = dec ? dec->session.primary_gpu() : nullptr;
    return gpu ? gpu->alloc_device(bytes) : 0;
}

void lj_gpu_free_device(lj_decoder_t* dec, uint64_t ptr) {
    auto* gpu = dec ? dec->session.primary_gpu() : nullptr;
    if (gpu) gpu->free_device(ptr);
}

void* lj_gpu_alloc_pinned_host(lj_decoder_t* dec, size_t bytes) {
    auto* gpu = dec ? dec->session.primary_gpu() : nullptr;
    return gpu ? gpu->alloc_pinned_host(bytes) : nullptr;
}

void lj_gpu_free_pinned_host(lj_decoder_t* dec, void* ptr) {
    auto* gpu = dec ? dec->session.primary_gpu() : nullptr;
    if (gpu) gpu->free_pinned_host(ptr);
}

uint8_t lj_gpu_copy_h2d(lj_decoder_t* dec, uint64_t dst, size_t dst_pitch,
                        const void* src, size_t src_pitch, size_t width, size_t height, void* stream) {
    auto* gpu = dec ? dec->session.primary_gpu() : nullptr;
    return gpu && gpu->copy_host_to_device(dst, dst_pitch, src, src_pitch, width, height, stream);
}

uint8_t lj_gpu_copy_d2h(lj_decoder_t* dec, void* dst, size_t dst_pitch,
                        uint64_t src, size_t src_pitch, size_t width, size_t height) {
    auto* gpu = dec ? dec->session.primary_gpu() : nullptr;
    return gpu && gpu->copy_device_to_host(dst, dst_pitch, src, src_pitch, width, height);
}

uint8_t lj_gpu_copy_d2d(lj_decoder_t* dec, uint64_t dst, size_t dst_pitch,
                        uint64_t src, size_t src_pitch, size_t width, size_t height, void* stream) {
    auto* gpu = dec ? dec->session.primary_gpu() : nullptr;
    return gpu && gpu->copy_device_to_device(dst, dst_pitch, src, src_pitch, width, height, stream);
}

uint8_t lj_gpu_synchronize(lj_decoder_t* dec) {
    auto* gpu = dec ? dec->session.primary_gpu() : nullptr;
    return gpu && gpu->synchronize();
}

lj_decode_result_t lj_decode_device(lj_decoder_t* dec, const uint8_t* src, size_t len,
    lj_device_surface_t* dst, const lj_decode_options_t* opt, lj_image_info_t* out_info) {
    if (!dec || (!src && len) || !dst) return result_with_code(litejpeg::ErrorCode::InvalidArgument);
    litejpeg::OutputSurface output{};
    output.kind = litejpeg::OutputKind::Device;
    output.device = import_surface(*dst);
    litejpeg::ImageInfo info{};
    const auto r = dec->session.decoder().decode_surface(
        {src, len}, output, translate_options(opt).with_format(output.device.format), &info);
    dst->completion_fence = output.device.completion_fence;
    if (info.width) fill_c_info(info, out_info);
    return translate_result(r);
}

lj_decode_result_t lj_decode_batch_device(lj_decoder_t* dec, lj_device_batch_item_t* items, size_t count) {
    if (!dec || (!items && count)) return result_with_code(litejpeg::ErrorCode::InvalidArgument);
    auto first = result_with_code(litejpeg::ErrorCode::Ok);
    constexpr size_t stack_cap = litejpeg::ThreadPoolExecutor::kMaxThreads;
    BatchBuffer<litejpeg::DeviceBatchItem, stack_cap> batch;
    BatchBuffer<size_t, stack_cap> indices;
    if (count > stack_cap) {
        batch.reserve_or_fallback(count);
        indices.reserve_or_fallback(count);
    }
    const size_t capacity = std::min(batch.cap, indices.cap);
    while (count) {
        size_t used = 0;
        const size_t n = std::min(capacity, count);
        for (size_t i = 0; i < n; ++i) {
            auto& item = items[i];
            if (!item.src && item.src_len) {
                item.result = result_with_code(litejpeg::ErrorCode::InvalidArgument);
                continue;
            }
            const auto dev_surf = import_surface(item.dst);
            batch.data[used] = {{item.src, item.src_len}, dev_surf, translate_options(item.opt).with_format(dev_surf.format), {}, {}};
            indices.data[used++] = i;
        }
        dec->session.decoder().decode_batch_device({batch.data, used});
        for (size_t j = 0; j < used; ++j) {
            auto& item = items[indices.data[j]];
            item.result = translate_result(batch.data[j].result);
            item.dst.completion_fence = batch.data[j].dst.completion_fence;
            if (batch.data[j].info.width) fill_c_info(batch.data[j].info, item.out_info);
        }
        for (size_t i = 0; i < n && !first.error_code; ++i) first = items[i].result;
        items += n;
        count -= n;
    }
    return first;
}

lj_decode_result_t lj_decode_vram_to_vram(lj_decoder_t* dec, const lj_device_buffer_view_t* src,
    lj_device_surface_t* dst, const lj_decode_options_t* opt, void* stream) {
    if (!dec || !src || !dst) return result_with_code(litejpeg::ErrorCode::InvalidArgument);
    const auto options = translate_options(opt);
    auto* gpu = dec->session.primary_gpu();
    if (options.force_backend == litejpeg::BackendId::CudaCompute ||
        (options.force_backend == litejpeg::BackendId::Auto && dec->session.cuda_compute()))
        gpu = dec->session.cuda_compute();
    if (!gpu || (options.force_backend != litejpeg::BackendId::Auto && options.force_backend != gpu->id()))
        return result_with_code(litejpeg::ErrorCode::BackendUnavailable);
    auto output = import_surface(*dst);
    const litejpeg::DeviceBufferView view{static_cast<litejpeg::DeviceHandleType>(src->handle_type),
                                          src->handle, src->device_id, src->size_bytes};
    const auto r = gpu->decode_vram_to_vram(view, output, options.with_format(output.format), stream);
    dst->completion_fence = output.completion_fence;
    return translate_result(r);
}

lj_decode_result_t lj_decode_batch_vram_to_vram(lj_decoder_t* dec, lj_vram_batch_item_t* items,
    size_t count, void* stream) {
    if (!dec || (!items && count)) return result_with_code(litejpeg::ErrorCode::InvalidArgument);
    if (count == 0u) return result_with_code(litejpeg::ErrorCode::Ok);
    auto* cuda = dec->session.cuda_compute();
    if (!cuda) {
        const auto unavail = result_with_code(litejpeg::ErrorCode::BackendUnavailable);
        for (size_t i = 0; i < count; ++i) items[i].result = unavail;
        return unavail;
    }
    constexpr size_t stack_cap = litejpeg::ThreadPoolExecutor::kMaxThreads;
    BatchBuffer<litejpeg::DeviceBufferView, stack_cap> views;
    BatchBuffer<litejpeg::DeviceSurface, stack_cap> dsts;
    BatchBuffer<litejpeg::DecodeResult, stack_cap> results;
    if (count > stack_cap) {
        views.reserve_or_fallback(count);
        dsts.reserve_or_fallback(count);
        results.reserve_or_fallback(count);
    }
    const size_t capacity = std::min({views.cap, dsts.cap, results.cap});
    for (size_t off = 0; off < count;) {
        const auto first_surf = import_surface(items[off].dst);
        const auto group_opt = translate_options(items[off].opt).with_format(first_surf.format);
        if (group_opt.force_backend != litejpeg::BackendId::Auto &&
            group_opt.force_backend != litejpeg::BackendId::CudaCompute) {
            items[off].result = result_with_code(litejpeg::ErrorCode::BackendUnavailable);
            ++off;
            continue;
        }
        size_t end = off + 1u;
        const size_t max_end = std::min(count, off + capacity);
        while (end < max_end) {
            const auto ds = import_surface(items[end].dst);
            const auto opt_n = translate_options(items[end].opt).with_format(ds.format);
            if (!equal_vram_options(group_opt, opt_n)) break;
            ++end;
        }
        const size_t n = end - off;
        for (size_t i = 0; i < n; ++i) {
            const auto& src = items[off + i].src;
            views.data[i] = {static_cast<litejpeg::DeviceHandleType>(src.handle_type),
                             src.handle, src.device_id, src.size_bytes};
            dsts.data[i] = import_surface(items[off + i].dst);
            results.data[i] = {};
        }
        (void)cuda->decode_batch_vram_to_vram({views.data, n}, {dsts.data, n}, group_opt, {results.data, n}, stream);
        for (size_t i = 0; i < n; ++i) {
            items[off + i].dst.completion_fence = dsts.data[i].completion_fence;
            items[off + i].result = translate_result(results.data[i]);
        }
        off = end;
    }
    for (size_t i = 0; i < count; ++i) {
        if (items[i].result.error_code != LJ_ERROR_OK) return items[i].result;
    }
    return result_with_code(litejpeg::ErrorCode::Ok);
}

uint8_t lj_convert_yuv_to_packed_device(lj_decoder_t* dec, const lj_device_surface_t* src,
    const lj_image_info_t* info, lj_device_surface_t* dst, uint8_t upsample, void* stream) {
    if (!dec || !src || !info || info->struct_size < sizeof(*info) || !dst || !dec->session.cuda_compute())
        return 0;
    auto output = import_surface(*dst);
    const bool ok = dec->session.cuda_compute()->convert_yuv_to_packed_device(import_surface(*src), import_image(*info),
        output, static_cast<litejpeg::UpsampleMode>(upsample), stream);
    dst->completion_fence = output.completion_fence;
    return ok;
}

} // extern "C"
