// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "core/arena.hpp"
#include "litejpeg/litejpeg.hpp"
#include "platform/hardware_caps.hpp"

#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>

namespace litejpeg {
struct CustomHuffCache;
}

namespace litejpeg::kernels::common {
struct CompScalePlan;
}

namespace litejpeg::runtime_detail {

using kernels::common::CompScalePlan;

DecodeResult validate_decode_options(const DecodeOptions& opt) noexcept;
DecodeResult validate_output_geometry(const ImageInfo& info, const CompScalePlan plan[4],
                                      ScaleFactor scale, const HostSurface* dst) noexcept;
DecodeResult validate_host_surface(const ImageInfo& info, const CompScalePlan plan[4],
                                   const DecodeOptions& opt, HostSurface& dst) noexcept;

inline uint32_t pixel_format_bpp(PixelFormat fmt) noexcept {
    switch (fmt) {
        case PixelFormat::RGB24:
        case PixelFormat::BGR24:  return 3;
        case PixelFormat::RGBA32:
        case PixelFormat::CMYK32:
        case PixelFormat::BGRA32: return 4;
        case PixelFormat::RGB48:  return 6;
        case PixelFormat::Gray16: return 2;
        case PixelFormat::Gray8:  return 1;
        case PixelFormat::NV12:
        case PixelFormat::NV21:
        case PixelFormat::PlanarYCbCr8: return 0;
    }
    return 0;
}

inline bool use_component_rows(const ImageInfo& info, const DecodeOptions& opt) noexcept {
    return info.num_components == 4 || info.color_space == ColorSpace::Rgb ||
           opt.format == PixelFormat::RGB48 || opt.format == PixelFormat::Gray16 ||
           !opt.region.empty() || layout_detail::semi_planar(opt.format) ||
           (info.num_components == 3 &&
            (info.components[1].h_samp != info.components[2].h_samp ||
             info.components[1].v_samp != info.components[2].v_samp ||
             info.components[0].h_samp != info.max_h_samp ||
             info.components[0].v_samp != info.max_v_samp ||
             info.max_h_samp > 2 || info.max_v_samp > 2 ||
             (info.components[0].h_samp == 1 && info.components[0].v_samp == 2)));
}

BackendId resolve_cpu_backend(BackendId requested, const HardwareCaps& caps = probe_hardware_caps()) noexcept;
bool supports_streaming(BackendId selected, const DecodeOptions& opt) noexcept;
bool is_supported_streaming_sampling(const ImageInfo& info) noexcept;

struct DecodeScratch {
    std::span<uint8_t> buffer;
    bool external;

    bool begin(LeasedArena& arena, const DecodeOptions& opt) const noexcept {
        if (external) return arena.begin_external_lease(buffer);
        return arena.begin_managed_lease(opt.limits.max_memory_bytes);
    }
};

struct ScopedAllocBuffer {
    IAllocator* alloc = nullptr;
    uint8_t* data = nullptr;
    size_t cap = 0;
    size_t len = 0;

    ScopedAllocBuffer() = default;
    ScopedAllocBuffer(const ScopedAllocBuffer&) = delete;
    ScopedAllocBuffer& operator=(const ScopedAllocBuffer&) = delete;

    ~ScopedAllocBuffer() noexcept {
        if (alloc && data) {
            alloc->deallocate(data, cap, 64u);
        }
    }

    bool init(IAllocator* a, size_t initial_cap) noexcept {
        alloc = a;
        cap = initial_cap;
        data = static_cast<uint8_t*>(alloc->allocate(cap, 64u));
        return data != nullptr;
    }

    bool grow(size_t new_cap) noexcept {
        uint8_t* next = static_cast<uint8_t*>(alloc->allocate(new_cap, 64u));
        if (!next) return false;
        if (len > 0u) std::memcpy(next, data, len);
        alloc->deallocate(data, cap, 64u);
        data = next;
        cap = new_cap;
        return true;
    }
};

DecodeResult pull_stream_to_eof(IAllocator& alloc, StreamReader reader, const DecodeOptions& opt,
                                ScopedAllocBuffer& out_buf) noexcept;

struct DecoderImpl;

DecodeResult decode_cpu(std::span<const uint8_t> src, HostSurface* dst, CoeffOutput* coeffs_out,
                        DecodeScratch scratch, LeasedArena& arena, IExecutor* exec, BackendId selected,
                        const DecodeOptions& opt, ImageInfo* out_info, DecodeProfileStats* out_stats,
                        DecoderImpl* owner = nullptr) noexcept;

CustomHuffCache* ensure_huff_cache(DecoderImpl& st) noexcept;
void release_huff_cache(DecoderImpl& st) noexcept;

using CpuHostDecodeFn = DecodeResult (*)(void* ctx, std::span<const uint8_t> src, HostSurface& dst,
                                         const DecodeOptions& opt, ImageInfo* out_info,
                                         DecodeProfileStats* out_stats) noexcept;

class SplitWorker {
public:
    ~SplitWorker() noexcept { shutdown(); }
    bool start(IDecodeBackend& plugin, std::span<BatchItem> hw_span) noexcept;
    bool wait() noexcept;
    void shutdown() noexcept;

private:
    void worker_loop() noexcept;

    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::thread thread_;
    IDecodeBackend* plugin_ = nullptr;
    std::span<BatchItem> hw_span_{};
    bool started_ = false;
    bool has_job_ = false;
    bool stop_ = false;
    bool hw_ok_ = false;
};

struct DecoderImpl {
    IAllocator*     alloc = nullptr;
    IExecutor*      exec  = nullptr;
    LeasedArena     arena;
    Decoder*        batch_workers = nullptr;
    uint32_t        batch_worker_cap = 0;
    size_t          peak_before_batch_release = 0;
    SplitWorker*    split_worker = nullptr;
    IDecodeBackend* backends[Decoder::kMaxBackends]{};
    uint32_t        backend_count = 0;
    RoutePolicy     route_policy = RoutePolicy::Balanced;
    bool            closed = false;
    CustomHuffCache* huff_cache = nullptr;

    DecoderImpl(IAllocator* a, IExecutor* e, MemoryPolicy policy) noexcept
        : alloc(a), exec(e), arena(a, policy) {}
};

struct DecoderAccess {
    static DecoderImpl& impl(Decoder& d) noexcept { return d.impl(); }
    static const DecoderImpl& impl(const Decoder& d) noexcept { return d.impl(); }
    static DecodeResult decode_internal(Decoder& d, std::span<const uint8_t> src, HostSurface* dst,
                                        CoeffOutput* coeffs_out, std::span<uint8_t> external_scratch,
                                        bool use_external_scratch, const DecodeOptions& opt,
                                        ImageInfo* out_info, DecodeProfileStats* out_stats) noexcept;
    static DecodeResult decode_surface_internal(Decoder& d, std::span<const uint8_t> src, OutputSurface& dst,
                                                const DecodeOptions& opt, ImageInfo* out_info,
                                                DecodeProfileStats* out_stats) noexcept;
    static SplitWorker* ensure_split_worker(Decoder& d) noexcept;
    static void release_split_worker(Decoder& d) noexcept;
};

// Borrow the decoder's pool so growth, reclamation and footprint accounting use the same storage.
struct CpuBatchContext {
    Decoder& decoder;
    IAllocator& alloc;
    IExecutor& exec;
    LeasedArena& arena;
    Decoder*& workers;
    uint32_t& capacity;
    size_t& peak_before_release;
    CpuHostDecodeFn cpu_decode = nullptr;

    void release_workers() const noexcept;
};

void decode_cpu_batch_or_single(const CpuBatchContext& ctx, std::span<BatchItem> items,
                                uint32_t concurrency, bool large_batch) noexcept;

void route_batch(const CpuBatchContext& ctx, std::span<IDecodeBackend* const> backends,
                 std::span<BatchItem> items) noexcept;
void route_batch(Decoder& decoder, std::span<IDecodeBackend* const> backends,
                 std::span<DeviceBatchItem> items) noexcept;
DecodeResult route_single(Decoder& decoder, std::span<IDecodeBackend* const> backends,
                          std::span<const uint8_t> src, const ImageInfo& info, OutputSurface& dst,
                          const DecodeOptions& opt, ImageInfo* out_info,
                          CpuHostDecodeFn cpu_decode = nullptr, void* cpu_ctx = nullptr,
                          DecodeProfileStats* out_stats = nullptr) noexcept;

} // namespace litejpeg::runtime_detail
