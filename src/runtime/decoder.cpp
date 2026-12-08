// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "runtime/decoder_internal.hpp"
#include "runtime/orientation.hpp"

#include "core/parser.hpp"
#include "core/scan_description.hpp"
#include "entropy/fast_huffman.hpp"
#include "kernels/common/streaming_driver.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <new>
#include <utility>

namespace litejpeg::runtime_detail {

void release_huff_cache(DecoderImpl& st) noexcept {
    if (!st.huff_cache) return;
    CustomHuffCache* p = st.huff_cache;
    st.huff_cache = nullptr;
    const bool zero = st.arena.policy().zero_on_reclaim;
    std::destroy_at(p);
    if (zero) {
        std::memset(p, 0, sizeof(CustomHuffCache));
    }
    st.alloc->deallocate(p, sizeof(CustomHuffCache), alignof(CustomHuffCache));
    st.arena.set_reserved_retain_bytes(0);
}

CustomHuffCache* ensure_huff_cache(DecoderImpl& st) noexcept {
    if (st.huff_cache) return st.huff_cache;
    if (!st.alloc || st.arena.is_external_lease()) return nullptr;
    const MemoryPolicy pol = st.arena.policy();
    constexpr size_t kMinSoftForCache = sizeof(CustomHuffCache) + 512ULL * 1024ULL;
    if (pol.soft_retain_bytes < kMinSoftForCache) return nullptr;
    if (pol.hard_limit_bytes > 0 && pol.hard_limit_bytes < kMinSoftForCache) return nullptr;
    const size_t retained = st.arena.footprint().owned_retained_bytes;
    if (retained + sizeof(CustomHuffCache) > pol.soft_retain_bytes) return nullptr;
    void* mem = st.alloc->allocate(sizeof(CustomHuffCache), alignof(CustomHuffCache));
    if (!mem) return nullptr;
    st.huff_cache = std::construct_at(static_cast<CustomHuffCache*>(mem));
    st.arena.set_reserved_retain_bytes(sizeof(CustomHuffCache));
    return st.huff_cache;
}

DecodeResult validate_decode_options(const DecodeOptions& opt) noexcept {
    DecodeResult r{};
    const uint32_t d = static_cast<uint32_t>(opt.scale);
    if (d != 1u && d != 2u && d != 4u && d != 8u) {
        r.code = ErrorCode::InvalidArgument;
        return r;
    }
    if (opt.idct != IdctMode::ISlow && opt.idct != IdctMode::IFast) {
        r.code = ErrorCode::InvalidArgument;
        return r;
    }
    r.code = ErrorCode::Ok;
    return r;
}

DecodeResult validate_output_geometry(const ImageInfo& info, const CompScalePlan plan[4],
                                      ScaleFactor scale, const HostSurface* dst) noexcept {
    DecodeResult r{};
    if (info.is_lossless) {
        r.code = (scale == ScaleFactor::Scale1_1) ? ErrorCode::Ok : ErrorCode::UnsupportedFeature;
        return r;
    }
    const uint32_t base_dct = 8u / static_cast<uint32_t>(scale);
    for (uint8_t c = 0; c < info.num_components; ++c) {
        const uint8_t ds = plan[c].dct_size;
        if (ds != 1u && ds != 2u && ds != 4u && ds != 8u) {
            r.code = ErrorCode::UnsupportedFeature;
            return r;
        }
    }
    if (dst && dst->format != PixelFormat::PlanarYCbCr8 && info.num_components >= 3) {
        if (info.num_components == 3 && (info.components[0].h_samp != info.max_h_samp ||
            info.components[0].v_samp != info.max_v_samp)) {
            r.code = ErrorCode::UnsupportedFeature;
            return r;
        }
        for (uint8_t c = 0; c < info.num_components; ++c) {
            const auto& comp = info.components[c];
            const auto& cp   = plan[c];
            if (cp.eff_h_upsample == 0u || cp.eff_v_upsample == 0u ||
                static_cast<uint32_t>(info.max_h_samp) * base_dct !=
                    static_cast<uint32_t>(comp.h_samp) * cp.dct_size * cp.eff_h_upsample ||
                static_cast<uint32_t>(info.max_v_samp) * base_dct !=
                    static_cast<uint32_t>(comp.v_samp) * cp.dct_size * cp.eff_v_upsample ||
                info.max_v_samp * base_dct != cp.strip_h * cp.eff_v_upsample ||
                static_cast<uint64_t>(cp.strip_w) * cp.eff_h_upsample < info.scaled_width ||
                static_cast<uint64_t>(cp.comp_out_w) * cp.eff_h_upsample < info.scaled_width) {
                r.code = ErrorCode::UnsupportedFeature;
                return r;
            }
        }
    }
    r.code = ErrorCode::Ok;
    return r;
}

DecodeResult validate_host_surface(const ImageInfo& info, const CompScalePlan plan[4],
                                   const DecodeOptions& opt, HostSurface& dst) noexcept {
    DecodeResult err{};
    err.code = ErrorCode::InvalidArgument;

    (void)plan;
    const auto format = dst.format;
    if ((format == PixelFormat::PlanarYCbCr8 && (info.color_space != ColorSpace::YCbCr ||
                                                 (opt.auto_orient && info.exif_orientation >= 2u && info.exif_orientation <= 8u))) ||
        (layout_detail::semi_planar(format) && info.color_space != ColorSpace::YCbCr &&
         info.color_space != ColorSpace::Grayscale) ||
        (format == PixelFormat::CMYK32 && info.num_components != 4)) return {ErrorCode::UnsupportedFeature};
    const auto layout = compute_output_layout(info, opt.with_format(format));
    if (!layout.num_planes || layout.num_planes != dst.num_planes) return err;
    for (uint8_t i = 0; i < dst.num_planes; ++i) {
        auto& p = dst.planes[i];
        const auto& expected = layout.planes[i];
        const auto row = expected.stride_bytes;
        const auto stride = p.stride_bytes ? p.stride_bytes : row;
        if (!p.data || stride < row) return err;
        if (expected.height - 1u > (SIZE_MAX - row) / stride) return {ErrorCode::LimitExceeded};
        if (p.size_bytes < (expected.height - 1u) * stride + row) return {ErrorCode::OutputBufferTooSmall};
        p.width = expected.width;
        p.height = expected.height;
        p.stride_bytes = stride;
    }
    err.code = ErrorCode::Ok;
    return err;
}

void CpuBatchContext::release_workers() const noexcept {
    if (!workers) return;
    peak_before_release = decoder.query_memory_footprint().peak_owned_bytes;
    for (uint32_t w = capacity; w > 0; --w) {
        workers[w - 1u].~Decoder();
    }
    alloc.deallocate(workers, static_cast<size_t>(capacity) * sizeof(Decoder), alignof(Decoder));
    workers = nullptr;
    capacity = 0;
}

bool SplitWorker::start(IDecodeBackend& plugin, std::span<BatchItem> hw_span) noexcept {
    if (stop_) return false;
    if (!started_) {
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
        try {
#endif
            thread_ = std::thread(&SplitWorker::worker_loop, this);
            started_ = true;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
        } catch (...) {
            return false;
        }
#endif
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        plugin_ = &plugin;
        hw_span_ = hw_span;
        hw_ok_ = false;
        has_job_ = true;
    }
    cv_work_.notify_one();
    return true;
}

bool SplitWorker::wait() noexcept {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&]() noexcept { return !has_job_; });
    return hw_ok_;
}

void SplitWorker::shutdown() noexcept {
    if (!started_) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_work_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
    started_ = false;
    stop_ = false;
    plugin_ = nullptr;
    hw_span_ = {};
    has_job_ = false;
    hw_ok_ = false;
}

void SplitWorker::worker_loop() noexcept {
    for (;;) {
        IDecodeBackend* plugin = nullptr;
        std::span<BatchItem> hw_span{};
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [&]() noexcept { return has_job_ || stop_; });
            if (stop_ && !has_job_) return;
            plugin = plugin_;
            hw_span = hw_span_;
        }
        const bool ok = plugin ? plugin->decode_batch_host(hw_span) : false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            hw_ok_ = ok;
            has_job_ = false;
            plugin_ = nullptr;
            hw_span_ = {};
        }
        cv_done_.notify_one();
    }
}

SplitWorker* DecoderAccess::ensure_split_worker(Decoder& d) noexcept {
    auto& st = d.impl();
    if (st.closed || !st.alloc) return nullptr;
    if (st.split_worker) return st.split_worker;
    void* mem = st.alloc->allocate(sizeof(SplitWorker), alignof(SplitWorker));
    if (!mem) return nullptr;
    st.split_worker = std::construct_at(static_cast<SplitWorker*>(mem));
    return st.split_worker;
}

void DecoderAccess::release_split_worker(Decoder& d) noexcept {
    auto& st = d.impl();
    if (!st.split_worker) return;
    st.split_worker->shutdown();
    std::destroy_at(st.split_worker);
    if (st.alloc) {
        st.alloc->deallocate(st.split_worker, sizeof(SplitWorker), alignof(SplitWorker));
    }
    st.split_worker = nullptr;
}

DecodeResult DecoderAccess::decode_internal(Decoder& d, std::span<const uint8_t> src, HostSurface* dst,
                                            CoeffOutput* coeffs_out, std::span<uint8_t> external_scratch,
                                            bool use_external_scratch, const DecodeOptions& opt,
                                            ImageInfo* out_info, DecodeProfileStats* out_stats) noexcept {
    DecodeResult res{};
    auto& st = d.impl();
    if (st.closed) {
        res.code = ErrorCode::InvalidArgument;
        return res;
    }
    res = validate_decode_options(opt);
    if (!res.ok()) {
        return res;
    }
    if (!dst && !coeffs_out) {
        res.code = ErrorCode::InvalidArgument;
        return res;
    }

    const BackendId selected = resolve_cpu_backend(opt.force_backend);
    if (selected == BackendId::Auto) {
        res.code = ErrorCode::BackendUnavailable;
        return res;
    }

    if (opt.is_cancelled()) return {ErrorCode::Cancelled};
    const DecodeScratch scratch{external_scratch, use_external_scratch};
    if (!scratch.begin(st.arena, opt)) {
        res.code = ErrorCode::InvalidArgument;
        return res;
    }
    ArenaLeaseGuard lease_guard(st.arena);
    return decode_cpu(src, dst, coeffs_out, scratch, st.arena, st.exec, selected,
                      dst ? opt.with_format(dst->format) : opt, out_info, out_stats, &st);
}

DecodeResult DecoderAccess::decode_surface_internal(Decoder& d, std::span<const uint8_t> src, OutputSurface& dst,
                                                    const DecodeOptions& opt, ImageInfo* out_info,
                                                    DecodeProfileStats* out_stats) noexcept {
    auto& st = d.impl();
    if (st.closed || (dst.kind != OutputKind::Host && dst.kind != OutputKind::Device)) {
        DecodeResult r{};
        r.code = ErrorCode::InvalidArgument;
        return r;
    }
    const DecodeOptions eff_opt = opt.with_format(
        dst.kind == OutputKind::Device ? dst.device.format : dst.host.format);

    if (dst.kind == OutputKind::Host) {
        const bool route_through_plugins =
            (eff_opt.force_backend != BackendId::Auto && resolve_cpu_backend(eff_opt.force_backend) == BackendId::Auto) ||
            (st.backend_count > 0u && eff_opt.force_backend == BackendId::Auto && !eff_opt.strict_bit_exact_mode);
        if (!route_through_plugins) {
            return decode_internal(d, src, &dst.host, nullptr, {}, false, eff_opt, out_info, out_stats);
        }
    }

    if (out_stats) *out_stats = DecodeProfileStats{};

    DecodeResult ov = validate_decode_options(eff_opt);
    if (!ov.ok()) return ov;

    ImageInfo info{};
    DecodeResult pr = d.probe_header(src, info, eff_opt);
    if (!pr.ok()) {
        return pr;
    }

    if (dst.kind == OutputKind::Host) {
        CompScalePlan plan[4]{};
        compute_scale_plan(info, eff_opt.scale, plan);
        DecodeResult gr = validate_output_geometry(info, plan, eff_opt.scale, &dst.host);
        if (!gr.ok()) return gr;
        DecodeResult vr = validate_host_surface(info, plan, eff_opt, dst.host);
        if (!vr.ok()) return vr;
    } else {
        const auto layout = compute_device_layout(info, eff_opt);
        if (!layout.num_planes || dst.device.handle_type == DeviceHandleType::None || dst.device.handle == 0 ||
            dst.device.width != layout.width || dst.device.height != layout.height) {
            DecodeResult r{};
            r.code = ErrorCode::InvalidArgument;
            return r;
        }
    }

    auto cpu_fallback = [](void* ctx, std::span<const uint8_t> s, HostSurface& h,
                           const DecodeOptions& o, ImageInfo* oi, DecodeProfileStats* stats) noexcept -> DecodeResult {
        return DecoderAccess::decode_internal(*static_cast<Decoder*>(ctx), s, &h, nullptr, {}, false, o, oi, stats);
    };
    return route_single(d, {st.backends, st.backend_count}, src, info, dst, eff_opt, out_info,
                        cpu_fallback, &d, out_stats);
}

} // namespace litejpeg::runtime_detail

namespace litejpeg {

using namespace runtime_detail;

namespace {

bool is_non_cpu_backend_id(BackendId id) noexcept {
    return id == BackendId::HwNvJpeg || id == BackendId::CudaCompute ||
           id == BackendId::VulkanCompute || id == BackendId::HwVaApi ||
           id == BackendId::HwVideoToolbox || id == BackendId::HwAmf ||
           id == BackendId::HwOneVpl;
}

bool first_scan_covers_frame(std::span<const uint8_t> src, const DecodeOptions& opt) noexcept {
    // The first-scan parser takes one ScanDescription. Use the same SOS schedule
    // as decode_internal without allocating or walking the entropy data.
    alignas(64) uint8_t storage[sizeof(ScanDescription)];
    LeasedArena headers(nullptr, {});
    ParsedFrame frame{};
    size_t entropy_start = 0;
    return headers.begin_external_lease(storage) &&
           parse_jpeg_first_scan(src, opt, headers, frame, entropy_start).ok() &&
           !frame.deferred_height && !(frame.warnings & static_cast<uint32_t>(WarningFlag::NonStandardDqt16Bit)) &&
           frame.scans_head && frame.scans_head->num_components == frame.info.num_components;
}

} // namespace

namespace runtime_detail {

DecodeResult pull_stream_to_eof(IAllocator& alloc, StreamReader reader, const DecodeOptions& opt,
                                ScopedAllocBuffer& out_buf) noexcept {
    if (!reader.read_fn) return {ErrorCode::InvalidArgument};
    const size_t max_bytes = opt.limits.max_memory_bytes;
    if (max_bytes < 2u) return {ErrorCode::LimitExceeded};
    if (!out_buf.init(&alloc, (std::min)(size_t{65536u}, max_bytes))) {
        return {ErrorCode::OutOfMemory};
    }
    for (;;) {
        if (opt.is_cancelled()) return {ErrorCode::Cancelled};
        if (out_buf.len == out_buf.cap) {
            if (out_buf.cap >= max_bytes) {
                uint8_t extra = 0;
                const int64_t more = reader.read_fn(reader.user_ctx, &extra, 1u);
                if (more < 0) return {ErrorCode::TruncatedInput};
                if (more > 0) return {ErrorCode::LimitExceeded};
                break;
            }
            const size_t next_cap = (out_buf.cap <= max_bytes / 2u) ? (out_buf.cap * 2u) : max_bytes;
            if (!out_buf.grow(next_cap)) return {ErrorCode::OutOfMemory};
        }
        const size_t space = out_buf.cap - out_buf.len;
        const int64_t got = reader.read_fn(reader.user_ctx, out_buf.data + out_buf.len, space);
        if (got < 0) return {ErrorCode::TruncatedInput};
        if (static_cast<uint64_t>(got) > space) return {ErrorCode::InvalidArgument};
        if (got == 0) break;
        out_buf.len += static_cast<size_t>(got);
    }
    return {ErrorCode::Ok};
}

} // namespace runtime_detail

DecoderImpl& Decoder::impl() noexcept {
    return *std::launder(reinterpret_cast<DecoderImpl*>(storage_));
}

const DecoderImpl& Decoder::impl() const noexcept {
    return *std::launder(reinterpret_cast<const DecoderImpl*>(storage_));
}

Decoder::Decoder(IAllocator* allocator, MemoryPolicy mem_policy, IExecutor* executor) noexcept {
    static_assert(sizeof(DecoderImpl) <= kStorageBytes, "DecoderImpl exceeds Decoder::kStorageBytes");
    static_assert(alignof(DecoderImpl) <= kStorageAlign, "DecoderImpl exceeds Decoder::kStorageAlign");
    std::construct_at(
        reinterpret_cast<DecoderImpl*>(storage_),
        allocator ? allocator : default_allocator(),
        executor ? executor : inline_executor(),
        mem_policy);
}

Decoder::Decoder(Decoder&& other) noexcept {
    auto& src = other.impl();
    auto* dst = std::construct_at(
        reinterpret_cast<DecoderImpl*>(storage_),
        src.alloc,
        src.exec,
        src.arena.policy());
    dst->arena = std::move(src.arena);
    dst->batch_workers = std::exchange(src.batch_workers, nullptr);
    dst->batch_worker_cap = std::exchange(src.batch_worker_cap, 0u);
    dst->peak_before_batch_release = std::exchange(src.peak_before_batch_release, size_t{0});
    dst->split_worker = std::exchange(src.split_worker, nullptr);
    for (uint32_t i = 0; i < src.backend_count; ++i) {
        dst->backends[i] = src.backends[i];
        src.backends[i] = nullptr;
    }
    dst->backend_count = std::exchange(src.backend_count, 0u);
    dst->route_policy = src.route_policy;
    dst->closed = src.closed;
    dst->huff_cache = std::exchange(src.huff_cache, nullptr);
    src.closed = true;
}

Decoder& Decoder::operator=(Decoder&& other) noexcept {
    if (this == &other) return *this;
    close();
    auto& dst = impl();
    auto& src = other.impl();
    dst.alloc = src.alloc;
    dst.exec = src.exec;
    dst.arena = std::move(src.arena);
    dst.batch_workers = std::exchange(src.batch_workers, nullptr);
    dst.batch_worker_cap = std::exchange(src.batch_worker_cap, 0u);
    dst.peak_before_batch_release = std::exchange(src.peak_before_batch_release, size_t{0});
    dst.split_worker = std::exchange(src.split_worker, nullptr);
    for (uint32_t i = 0; i < src.backend_count; ++i) {
        dst.backends[i] = src.backends[i];
        src.backends[i] = nullptr;
    }
    for (uint32_t i = src.backend_count; i < kMaxBackends; ++i) {
        dst.backends[i] = nullptr;
    }
    dst.backend_count = std::exchange(src.backend_count, 0u);
    dst.route_policy = src.route_policy;
    dst.closed = src.closed;
    dst.huff_cache = std::exchange(src.huff_cache, nullptr);
    src.closed = true;
    return *this;
}

Decoder::~Decoder() noexcept {
    close();
    std::destroy_at(&impl());
}

void Decoder::set_memory_policy(MemoryPolicy policy) noexcept {
    auto& st = impl();
    if (st.huff_cache) {
        constexpr size_t kMinSoftForCache = sizeof(CustomHuffCache) + 512ULL * 1024ULL;
        const size_t arena_retained = st.arena.footprint().owned_retained_bytes;
        if (policy.soft_retain_bytes < kMinSoftForCache ||
            (policy.hard_limit_bytes > 0 && policy.hard_limit_bytes < kMinSoftForCache) ||
            arena_retained + sizeof(CustomHuffCache) > policy.soft_retain_bytes) {
            runtime_detail::release_huff_cache(st);
        }
    }
    st.arena.set_policy(policy);
    for (uint32_t w = 0; w < st.batch_worker_cap; ++w) {
        st.batch_workers[w].set_memory_policy(policy);
    }
}

MemoryFootprint Decoder::query_memory_footprint() const noexcept {
    const auto& st = impl();
    MemoryFootprint fp = st.arena.footprint();
    const size_t worker_bytes = static_cast<size_t>(st.batch_worker_cap) * sizeof(Decoder);
    const size_t huff_cache_bytes = st.huff_cache ? sizeof(CustomHuffCache) : 0u;
    fp.owned_retained_bytes += worker_bytes + huff_cache_bytes;
    fp.peak_owned_bytes += worker_bytes + huff_cache_bytes;
    for (uint32_t w = 0; w < st.batch_worker_cap; ++w) {
        const MemoryFootprint worker = st.batch_workers[w].query_memory_footprint();
        fp.owned_in_use_bytes += worker.owned_in_use_bytes;
        fp.owned_retained_bytes += worker.owned_retained_bytes;
        fp.peak_owned_bytes += worker.peak_owned_bytes;
        fp.pinned_host_bytes += worker.pinned_host_bytes;
        fp.estimated_device_bytes += worker.estimated_device_bytes;
    }
    if (fp.peak_owned_bytes < st.peak_before_batch_release) {
        fp.peak_owned_bytes = st.peak_before_batch_release;
    }
    return fp;
}

void Decoder::reclaim() noexcept {
    auto& st = impl();
    CpuBatchContext{*this, *st.alloc, *st.exec, st.arena, st.batch_workers, st.batch_worker_cap,
                    st.peak_before_batch_release}.release_workers();
    DecoderAccess::release_split_worker(*this);
    runtime_detail::release_huff_cache(st);
    st.arena.reclaim();
}

void Decoder::close() noexcept {
    auto& st = impl();
    if (!st.closed) {
        CpuBatchContext{*this, *st.alloc, *st.exec, st.arena, st.batch_workers, st.batch_worker_cap,
                        st.peak_before_batch_release}.release_workers();
        DecoderAccess::release_split_worker(*this);
        runtime_detail::release_huff_cache(st);
        st.arena.end_lease();
        st.arena.reclaim();
        st.closed = true;
    }
}

void Decoder::set_route_policy(RoutePolicy policy) noexcept {
    impl().route_policy = policy;
}

RoutePolicy Decoder::route_policy() const noexcept {
    return impl().route_policy;
}

bool Decoder::register_backend(IDecodeBackend* backend) noexcept {
    auto& st = impl();
    if (!backend || st.closed || st.backend_count >= kMaxBackends) {
        return false;
    }
    for (uint32_t i = 0; i < st.backend_count; ++i) {
        if (st.backends[i] == backend) return true;
    }
    st.backends[st.backend_count++] = backend;
    return true;
}

DecodeResult Decoder::probe_header(std::span<const uint8_t> src, ImageInfo& out_info,
                                   const DecodeOptions& opt) const noexcept {
    if (impl().closed) {
        DecodeResult r{};
        r.code = ErrorCode::InvalidArgument;
        return r;
    }
    DecodeResult ov = validate_decode_options(opt);
    if (!ov.ok()) return ov;
    return probe_jpeg_header(src, opt, out_info);
}

DecodeResult Decoder::probe_stream(StreamReader reader, ImageInfo& out_info,
                                   const DecodeOptions& opt) const noexcept {
    const auto& st = impl();
    out_info = ImageInfo{};
    if (st.closed || !reader.read_fn) {
        return {ErrorCode::InvalidArgument};
    }
    const DecodeResult ov = validate_decode_options(opt);
    if (!ov.ok()) return ov;

    const size_t max_bytes = opt.limits.max_memory_bytes;
    if (max_bytes < 2u) {
        return {ErrorCode::LimitExceeded};
    }

    ScopedAllocBuffer buf;
    if (!buf.init(st.alloc, (std::min)(size_t{4096u}, max_bytes))) {
        return {ErrorCode::OutOfMemory};
    }

    bool saw_soi = false;
    bool in_fill = false;
    bool reached_sos = false;
    size_t scan_pos = 0u;
    uint64_t fill_bytes = 0u;
    uint64_t meta_bytes = 0u;

    auto advance_incremental = [&]() noexcept -> bool {
        if (!saw_soi) {
            if (buf.len < 2u) return false;
            if (buf.data[0] != 0xFFu || buf.data[1] != 0xD8u) return true;
            saw_soi = true;
            scan_pos = 2u;
        }
        if (!reached_sos) {
            while (scan_pos < buf.len) {
                if (!in_fill) {
                    if (buf.data[scan_pos] != 0xFFu) return true;
                    in_fill = true;
                    ++scan_pos;
                }
                while (scan_pos < buf.len && buf.data[scan_pos] == 0xFFu) {
                    ++scan_pos;
                    ++fill_bytes;
                    if (fill_bytes > opt.limits.max_fill_bytes) return true;
                }
                if (scan_pos >= buf.len) return false;
                const uint8_t marker = buf.data[scan_pos];
                if (marker == 0x00u || marker == 0xD9u || marker == 0xDCu) return true;
                if (marker == 0x01u || (marker >= 0xD0u && marker <= 0xD7u)) {
                    ++scan_pos;
                    in_fill = false;
                    continue;
                }
                if (scan_pos + 3u > buf.len) return false;
                const uint16_t seg_len = static_cast<uint16_t>(
                    (uint16_t{buf.data[scan_pos + 1u]} << 8) | buf.data[scan_pos + 2u]);
                if (seg_len < 2u) return true;
                const size_t seg_end = scan_pos + 1u + static_cast<size_t>(seg_len);
                if (seg_end > buf.len) return false;
                if ((marker >= 0xE0u && marker <= 0xEFu) || marker == 0xFEu) {
                    meta_bytes += static_cast<uint64_t>(seg_len - 2u);
                    if (meta_bytes > opt.limits.max_metadata_bytes) return true;
                }
                if ((marker >= 0xC5u && marker <= 0xC7u) || (marker >= 0xCDu && marker <= 0xCFu)) {
                    return true;
                }
                scan_pos = seg_end;
                in_fill = false;
                if (marker == 0xDAu) {
                    reached_sos = true;
                    return true;
                }
            }
            return false;
        }
        while (scan_pos < buf.len) {
            if (buf.data[scan_pos] != 0xFFu) {
                ++scan_pos;
                continue;
            }
            size_t m = scan_pos + 1u;
            while (m < buf.len && buf.data[m] == 0xFFu) ++m;
            if (m >= buf.len) return false;
            const uint8_t next = buf.data[m];
            if (next == 0x00u || (next >= 0xD0u && next <= 0xD7u)) {
                scan_pos = m + 1u;
                continue;
            }
            if (next == 0xDCu && m + 5u > buf.len) return false;
            return true;
        }
        return false;
    };

    for (;;) {
        if (opt.is_cancelled()) {
            return {ErrorCode::Cancelled};
        }
        if (buf.len == buf.cap) {
            if (buf.cap >= max_bytes) {
                uint8_t extra = 0;
                const int64_t more = reader.read_fn(reader.user_ctx, &extra, 1u);
                if (more < 0) return {ErrorCode::TruncatedInput};
                if (more > 0) return {ErrorCode::LimitExceeded};
                return probe_jpeg_header({buf.data, buf.len}, opt, out_info);
            }
            const size_t next_cap = (buf.cap <= max_bytes / 2u) ? (buf.cap * 2u) : max_bytes;
            if (!buf.grow(next_cap)) {
                return {ErrorCode::OutOfMemory};
            }
        }
        const size_t space = buf.cap - buf.len;
        const int64_t got = reader.read_fn(reader.user_ctx, buf.data + buf.len, space);
        if (got < 0) {
            return {ErrorCode::TruncatedInput};
        }
        if (static_cast<uint64_t>(got) > space) {
            return {ErrorCode::InvalidArgument};
        }
        if (got == 0) {
            return probe_jpeg_header({buf.data, buf.len}, opt, out_info);
        }
        buf.len += static_cast<size_t>(got);
        if (advance_incremental()) {
            const DecodeResult pr = probe_jpeg_header({buf.data, buf.len}, opt, out_info);
            if (pr.ok() || pr.code != ErrorCode::TruncatedInput) {
                return pr;
            }
        }
    }
}

DecodeResult Decoder::decode_stream(StreamReader reader, HostSurface& dst,
                                    const DecodeOptions& opt, ImageInfo* out_info,
                                    DecodeProfileStats* out_stats) noexcept {
    const auto& st = impl();
    if (st.closed || !reader.read_fn) {
        return {ErrorCode::InvalidArgument};
    }
    const DecodeResult ov = validate_decode_options(opt);
    if (!ov.ok()) return ov;

    ScopedAllocBuffer buf;
    const DecodeResult pull = pull_stream_to_eof(*st.alloc, reader, opt, buf);
    if (!pull.ok()) return pull;

    return decode({buf.data, buf.len}, dst, opt, out_info, out_stats);
}

DecodeResult Decoder::probe_metadata(std::span<const uint8_t> src, MetadataSummary& out_meta,
                                     std::span<uint8_t> icc_out, const DecodeOptions& opt) const noexcept {
    out_meta = {};
    if (impl().closed) return {ErrorCode::InvalidArgument};
    const auto valid = validate_decode_options(opt);
    if (!valid.ok()) return valid;
    return inspect_markers(src, opt, &out_meta, icc_out, nullptr, nullptr);
}

DecodeResult Decoder::enumerate_markers(std::span<const uint8_t> src, MarkerCallback cb,
                                        void* user_ctx, const DecodeOptions& opt) const noexcept {
    if (impl().closed || !cb) return {ErrorCode::InvalidArgument};
    const auto valid = validate_decode_options(opt);
    if (!valid.ok()) return valid;
    return inspect_markers(src, opt, nullptr, {}, cb, user_ctx);
}

DecodeResult Decoder::query_required_scratch(std::span<const uint8_t> src,
                                             const DecodeOptions& opt,
                                             ScratchRequirement& out_req) const noexcept {
    out_req = ScratchRequirement{0, 64};
    if (impl().closed) {
        DecodeResult r{};
        r.code = ErrorCode::InvalidArgument;
        return r;
    }
    DecodeResult ov = validate_decode_options(opt);
    if (!ov.ok()) return ov;

    ImageInfo info{};
    DecodeResult pr = probe_jpeg_header(src, opt, info);
    if (!pr.ok()) return pr;

    const BackendId selected = resolve_cpu_backend(opt.force_backend);
    if (selected == BackendId::Auto) {
        pr.code = ErrorCode::BackendUnavailable;
        return pr;
    }

    CompScalePlan plan[4]{};
    compute_scale_plan(info, opt.scale, plan);

    size_t total = 63u; // worst-case initial unaligned external pointer alignment padding
    auto add_aligned_alloc = [&](size_t bytes) noexcept -> bool {
        size_t padded = 0;
        if (!detail::align_up_size(bytes, 64u, padded)) return false;
        return detail::checked_add_size(total, padded, total);
    };

    if (opt.format == PixelFormat::PlanarYCbCr8 && opt.auto_orient &&
        info.exif_orientation >= 2u && info.exif_orientation <= 8u) {
        return {ErrorCode::UnsupportedFeature};
    }

    const bool use_streaming = supports_streaming(selected, opt) && !info.is_arithmetic &&
                               !info.is_lossless && info.precision == 8u &&
                               is_supported_streaming_sampling(info) &&
                               first_scan_covers_frame(src, opt);

    if (use_streaming) {
        // Each scan component can require a distinct DC/AC pair and AC table.
        const uint32_t max_tbls = info.num_components;
        if (!add_aligned_alloc(sizeof(ScanDescription))) {
            pr.code = ErrorCode::LimitExceeded;
            return pr;
        }
        for (uint32_t t = 0; t < max_tbls; ++t) {
            if (!add_aligned_alloc(sizeof(FastDcTable)) || !add_aligned_alloc(sizeof(FastAcTable))) {
                pr.code = ErrorCode::LimitExceeded;
                return pr;
            }
        }
        if (!add_aligned_alloc(kernels::common::kStreamingSlabBytes) ||
            !add_aligned_alloc(kernels::common::kStreamingMcuCoefficients * sizeof(int16_t))) {
            pr.code = ErrorCode::LimitExceeded;
            return pr;
        }
        const size_t y_sz = static_cast<size_t>(plan[0].strip_w) * plan[0].strip_h + 64u;
        if (!add_aligned_alloc(y_sz)) {
            pr.code = ErrorCode::LimitExceeded;
            return pr;
        }
        if (info.num_components == 3) {
            // Cover packed and planar destinations with the same public requirement.
            const bool vertical_halo = plan[1].eff_v_upsample == 2 && opt.upsample == UpsampleMode::Fancy &&
                                       plan[1].comp_out_w > 2u;
            for (uint8_t c = 1; c < 3; ++c) {
                const size_t c_sz = static_cast<size_t>(plan[c].strip_w) * plan[c].strip_h + 64u;
                if (!add_aligned_alloc(c_sz) ||
                    (vertical_halo && !add_aligned_alloc(plan[c].strip_w + 64u))) {
                    pr.code = ErrorCode::LimitExceeded;
                    return pr;
                }
            }
            if (vertical_halo && !add_aligned_alloc(static_cast<size_t>(plan[0].strip_w) + 64u)) {
                pr.code = ErrorCode::LimitExceeded;
                return pr;
            }
        }
        if (opt.auto_orient && info.exif_orientation >= 2u && info.exif_orientation <= 8u) {
            const OrientationPlan oplan = make_orientation_plan(
                info, opt, layout_detail::semi_planar(opt.format));
            DecodeOptions work_opt = opt;
            work_opt.auto_orient = false;
            work_opt.region = oplan.src_region;
            work_opt.use_non_temporal_stores = false;
            const OutputLayout tmp_layout = compute_output_layout(info, work_opt);
            if (tmp_layout.num_planes == 0u || tmp_layout.total_bytes == 0u) {
                return {ErrorCode::InvalidArgument};
            }
            if (!add_aligned_alloc(tmp_layout.total_bytes)) {
                return {ErrorCode::LimitExceeded};
            }
        }
        out_req.bytes = total;
        out_req.alignment = 64;
        return pr;
    }

    const uint32_t scan_cnt = count_jpeg_scans(src, opt.limits.max_scans);
    for (uint32_t s = 0; s < scan_cnt; ++s) {
        if (!add_aligned_alloc(sizeof(ScanDescription))) {
            pr.code = ErrorCode::LimitExceeded;
            return pr;
        }
    }

    DecodeOptions work_opt = opt;
    if (opt.auto_orient && info.exif_orientation >= 2u && info.exif_orientation <= 8u) {
        const OrientationPlan oplan = make_orientation_plan(
            info, opt, layout_detail::semi_planar(opt.format));
        work_opt.auto_orient = false;
        work_opt.region = oplan.src_region;
        const OutputLayout tmp_layout = compute_output_layout(info, work_opt);
        if (tmp_layout.num_planes == 0u || tmp_layout.total_bytes == 0u) {
            return {ErrorCode::InvalidArgument};
        }
        if (!add_aligned_alloc(tmp_layout.total_bytes)) {
            return {ErrorCode::LimitExceeded};
        }
    }

    if (info.is_lossless) {
        const uint32_t base_cols = detail::ceil_div_u32(info.width, info.max_h_samp);
        const uint32_t base_rows = detail::ceil_div_u32(info.height, info.max_v_samp);
        for (uint8_t c = 0; c < info.num_components; ++c) {
            const auto& comp = info.components[c];
            const uint32_t pw = (std::max)(base_cols * comp.h_samp, comp.comp_width);
            const uint32_t ph = (std::max)(base_rows * comp.v_samp, comp.comp_height);
            size_t cnt = 0;
            size_t bytes = 0;
            if (!detail::checked_mul_size(pw, ph, cnt) ||
                !detail::checked_mul_size(cnt, sizeof(uint16_t), bytes) ||
                !add_aligned_alloc(bytes)) {
                return {ErrorCode::LimitExceeded};
            }
        }
        out_req.bytes = total;
        out_req.alignment = 64;
        return pr;
    }

    // Component coefficient blocks
    for (uint8_t c = 0; c < info.num_components; ++c) {
        const auto& comp = info.components[c];
        size_t blk_cnt = 0;
        size_t blk_bytes = 0;
        if (!detail::checked_mul_size(comp.mcu_blocks_h, comp.mcu_blocks_v, blk_cnt) ||
            !detail::checked_mul_size(blk_cnt, 64u * sizeof(int16_t), blk_bytes) ||
            !add_aligned_alloc(blk_bytes)) {
            pr.code = ErrorCode::LimitExceeded;
            return pr;
        }
    }

    // Sample strips matching decode_internal / ComponentRows / BufferedReconstruction
    if (info.precision == 12u) {
        for (uint8_t c = 0; c < info.num_components; ++c) {
            const size_t strip_bytes = static_cast<size_t>(plan[c].strip_w) * plan[c].dct_size * 2u * sizeof(uint16_t);
            if (!add_aligned_alloc(strip_bytes)) return {ErrorCode::LimitExceeded};
            if (!layout_detail::semi_planar(work_opt.format) && work_opt.format != PixelFormat::PlanarYCbCr8 &&
                (plan[c].eff_h_upsample > 1u || plan[c].eff_v_upsample > 1u)) {
                if (!add_aligned_alloc(static_cast<size_t>(info.scaled_width) * sizeof(uint16_t)))
                    return {ErrorCode::LimitExceeded};
            }
        }
    } else if (selected == BackendId::Scalar || use_component_rows(info, work_opt)) {
        for (uint8_t c = 0; c < info.num_components; ++c) {
            if (!add_aligned_alloc(static_cast<size_t>(plan[c].strip_w) * plan[c].dct_size * 2u))
                return {ErrorCode::LimitExceeded};
            if (!layout_detail::semi_planar(work_opt.format) && work_opt.format != PixelFormat::PlanarYCbCr8 &&
                (plan[c].eff_h_upsample > 1u || plan[c].eff_v_upsample > 1u)) {
                if (!add_aligned_alloc(info.scaled_width)) return {ErrorCode::LimitExceeded};
            }
        }
        if (work_opt.format == PixelFormat::RGB48 || work_opt.format == PixelFormat::Gray16) {
            if (!add_aligned_alloc(static_cast<size_t>(info.scaled_width) * 3u)) return {ErrorCode::LimitExceeded};
        }
    } else {
        // Reserve enough scratch for both BufferedReconstruction and a ComponentRows fallback.
        const uint32_t out_w = info.scaled_width;
        size_t strip0 = 0;
        if (!detail::checked_mul_size(plan[0].strip_w, plan[0].strip_h, strip0)) return {ErrorCode::LimitExceeded};
        strip0 = (std::max)(strip0, static_cast<size_t>(plan[0].strip_w) * plan[0].dct_size * 2u);
        if (work_opt.format == PixelFormat::PlanarYCbCr8 && info.num_components == 3u) {
            for (uint8_t c = 1u; c < 3u; ++c) {
                size_t strip_c = 0;
                if (!detail::checked_mul_size(plan[c].strip_w, plan[c].strip_h, strip_c)) return {ErrorCode::LimitExceeded};
                strip0 = (std::max)(strip0, strip_c);
            }
        }
        if (!add_aligned_alloc(strip0)) return {ErrorCode::LimitExceeded};
        if (info.num_components == 3u) {
            for (uint8_t c = 1u; c < 3u; ++c) {
                size_t strip_c = 0;
                if (!detail::checked_mul_size(plan[c].strip_w, plan[c].strip_h, strip_c)) return {ErrorCode::LimitExceeded};
                const size_t dbl_c = (std::max)(strip_c * 2u, static_cast<size_t>(plan[c].strip_w) * plan[c].dct_size * 2u);
                if (!add_aligned_alloc(dbl_c) ||
                    !add_aligned_alloc((std::max)(static_cast<size_t>(plan[c].strip_w), static_cast<size_t>(out_w)))) {
                    return {ErrorCode::LimitExceeded};
                }
            }
        }
        if (work_opt.format == PixelFormat::RGB48 || work_opt.format == PixelFormat::Gray16) {
            if (!add_aligned_alloc(static_cast<size_t>(out_w) * 3u)) return {ErrorCode::LimitExceeded};
        }
    }

    out_req.bytes = total;
    out_req.alignment = 64;
    return pr;
}

DecodeResult Decoder::decode(std::span<const uint8_t> src, HostSurface& dst,
                             const DecodeOptions& opt, ImageInfo* out_info,
                             DecodeProfileStats* out_stats) noexcept {
    const auto& st = impl();
    if (!st.closed &&
        (is_non_cpu_backend_id(opt.force_backend) ||
         (st.backend_count > 0u && opt.force_backend == BackendId::Auto && !opt.strict_bit_exact_mode))) {
        OutputSurface out{};
        out.kind = OutputKind::Host;
        out.host = dst;
        const DecodeResult r = DecoderAccess::decode_surface_internal(
            *this, src, out, opt.with_format(dst.format), out_info, out_stats);
        dst = out.host;
        return r;
    }
    return DecoderAccess::decode_internal(*this, src, &dst, nullptr, {}, false, opt, out_info, out_stats);
}

void Decoder::decode_batch(std::span<BatchItem> items) noexcept {
    if (items.empty()) return;
    auto& st = impl();
    if (st.closed) {
        for (auto& item : items) {
            item.result = DecodeResult{};
            item.result.code = ErrorCode::InvalidArgument;
        }
        return;
    }

    auto cpu_direct = [](void* raw, std::span<const uint8_t> s, HostSurface& h,
                         const DecodeOptions& o, ImageInfo* oi, DecodeProfileStats* stats) noexcept -> DecodeResult {
        return DecoderAccess::decode_internal(*static_cast<Decoder*>(raw), s, &h, nullptr, {}, false, o, oi, stats);
    };
    const CpuBatchContext ctx{*this, *st.alloc, *st.exec, st.arena, st.batch_workers, st.batch_worker_cap,
                              st.peak_before_batch_release, cpu_direct};
    route_batch(ctx, {st.backends, st.backend_count}, items);
}

void Decoder::decode_batch_device(std::span<DeviceBatchItem> items) noexcept {
    if (items.empty()) return;
    auto& st = impl();
    if (st.closed) {
        for (auto& item : items) {
            item.result = DecodeResult{};
            item.result.code = ErrorCode::InvalidArgument;
        }
        return;
    }

    route_batch(*this, {st.backends, st.backend_count}, items);
}

DecodeResult Decoder::decode_with_scratch(std::span<const uint8_t> src, HostSurface& dst,
                                          std::span<uint8_t> scratch,
                                          const DecodeOptions& opt, ImageInfo* out_info) noexcept {
    return DecoderAccess::decode_internal(*this, src, &dst, nullptr, scratch, true, opt, out_info, nullptr);
}

DecodeResult Decoder::decode_surface(std::span<const uint8_t> src, OutputSurface& dst,
                                     const DecodeOptions& opt, ImageInfo* out_info) noexcept {
    return DecoderAccess::decode_surface_internal(*this, src, dst, opt, out_info, nullptr);
}

DecodeResult Decoder::decode_coefficients(std::span<const uint8_t> src, CoeffOutput& out_coeffs,
                                          const DecodeOptions& opt, ImageInfo* out_info) noexcept {
    return DecoderAccess::decode_internal(*this, src, nullptr, &out_coeffs, {}, false, opt, out_info, nullptr);
}

} // namespace litejpeg
