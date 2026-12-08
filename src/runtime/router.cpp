// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "runtime/decoder_internal.hpp"

#include "backends/cuda_compute/cuda_compute_internal.hpp"
#include "litejpeg/cuda_compute_backend.hpp"
#include "litejpeg/nvjpeg_backend.hpp"

#include <algorithm>
#include <memory>
#include <new>
#include <type_traits>

namespace litejpeg::runtime_detail {

namespace {

bool forced_gpu(BackendId id) noexcept {
    return id == BackendId::HwNvJpeg || id == BackendId::CudaCompute ||
           id == BackendId::VulkanCompute || id == BackendId::HwVideoToolbox;
}

bool plugin_is_available(const IDecodeBackend* b) noexcept {
    if (!b) return false;
#if defined(__cpp_rtti) || defined(_CPPRTTI) || defined(__GXX_RTTI)
    if (const auto* gpu = dynamic_cast<const IGpuBackend*>(b)) {
        return gpu->is_available();
    }
#endif
    return true;
}

bool is_hw_chain_format(PixelFormat fmt) noexcept {
    return fmt == PixelFormat::RGBA32 || fmt == PixelFormat::BGRA32 ||
           fmt == PixelFormat::NV12 || fmt == PixelFormat::NV21;
}

bool hw_chain_sampling_ok(const ImageInfo& info) noexcept {
    if (info.num_components == 1u) return info.color_space == ColorSpace::Grayscale;
    if (info.num_components != 3u || info.color_space != ColorSpace::YCbCr) return false;
    const auto& y = info.components[0];
    return (y.h_samp == 1u || y.h_samp == 2u) && (y.v_samp == 1u || y.v_samp == 2u) &&
           info.components[1].h_samp == 1u && info.components[1].v_samp == 1u &&
           info.components[2].h_samp == 1u && info.components[2].v_samp == 1u;
}

bool find_chain_backends(std::span<IDecodeBackend* const> backends,
                         NvJpegBackend*& nv,
                         CudaComputeBackend*& cuda,
                         OutputKind kind,
                         uint64_t device_id) noexcept {
    nv = nullptr;
    cuda = nullptr;
    for (IDecodeBackend* b : backends) {
        if (!b || !plugin_is_available(b)) continue;
        if (b->id() == BackendId::HwNvJpeg && b->tier() == BackendTier::HwFixedFunction && !nv) {
#if defined(__cpp_rtti) || defined(_CPPRTTI) || defined(__GXX_RTTI)
            nv = dynamic_cast<NvJpegBackend*>(b);
#else
            nv = static_cast<NvJpegBackend*>(b);
#endif
        } else if (b->id() == BackendId::CudaCompute && !cuda) {
#if defined(__cpp_rtti) || defined(_CPPRTTI) || defined(__GXX_RTTI)
            cuda = dynamic_cast<CudaComputeBackend*>(b);
#else
            cuda = static_cast<CudaComputeBackend*>(b);
#endif
        }
    }
    if (!nv || !cuda) return false;
    const int nv_dev = nv->device_id();
    const int cu_dev = cuda->runtime_info().device_id;
    return nv_dev >= 0 && nv_dev == cu_dev &&
           (kind != OutputKind::Device || device_id == static_cast<uint64_t>(nv_dev));
}

bool chain_preferred(NvJpegBackend& nv,
                     CudaComputeBackend& cuda,
                     const ImageInfo& info,
                     const DecodeOptions& opt,
                     OutputKind kind,
                     size_t batch_size,
                     RoutePolicy policy) noexcept {
    const PixelFormat yuv_fmt = info.num_components == 1u ? PixelFormat::Gray8 : PixelFormat::PlanarYCbCr8;
    const DecodeOptions yuv_opt = DecodeOptions{}.with_format(yuv_fmt).with_upsample(opt.upsample).with_backend(BackendId::Auto);
    const auto nv_est = nv.estimate_cost(info, yuv_opt, OutputKind::Device, batch_size, policy);
    if (!nv_est.supported) return false;

    const double mp = (static_cast<double>(info.width) * info.height) / 1e6;
    const double n = static_cast<double>(std::max<size_t>(batch_size, 1u));
    double chain_us = nv_est.estimated_microseconds + 25.0 / n + 90.0 * mp;
    if (kind == OutputKind::Host) {
        const double out_bytes = (opt.format == PixelFormat::NV12 || opt.format == PixelFormat::NV21)
            ? mp * 1.5e6 : mp * 4.0e6;
        chain_us += out_bytes / 12000.0;
    }
    if (policy == RoutePolicy::MinPower) chain_us *= 0.25;
    else if (policy == RoutePolicy::MinLatency && kind == OutputKind::Host) chain_us *= 1.25;

    if (kind == OutputKind::Host) {
        const double cpu_est_us = mp > 0.0 ? mp * 2800.0 : 50.0;
        if (chain_us >= cpu_est_us) return false;
    }
    if (cuda.supports(info, opt, kind)) {
        const auto cu_est = cuda.estimate_cost(info, opt, kind, batch_size, policy);
        double cu_score = cu_est.estimated_microseconds;
        if (policy == RoutePolicy::MinLatency && kind == OutputKind::Host) cu_score *= 1.25;
        if (cu_est.supported && cu_score < chain_us) return false;
    }
    return true;
}

DecodeResult try_nvjpeg_cuda_chain(std::span<IDecodeBackend* const> backends,
                                   std::span<const uint8_t> src,
                                   const ImageInfo& info,
                                   OutputSurface& dst,
                                   const DecodeOptions& opt,
                                   RoutePolicy policy,
                                   ImageInfo* out_info,
                                   bool* attempted) noexcept {
    if (attempted) *attempted = false;
    if (opt.force_backend != BackendId::Auto || !is_hw_chain_format(opt.format) ||
        opt.scale != ScaleFactor::Scale1_1 || opt.idct != IdctMode::ISlow ||
        !opt.region.empty() || opt.cancel_flag || opt.cancel_callback ||
        (dst.kind == OutputKind::Host && opt.strict_bit_exact_mode) ||
        !info.is_baseline || info.is_progressive || info.scan_count > 1u ||
        !hw_chain_sampling_ok(info)) {
        return {ErrorCode::UnsupportedFeature};
    }

    NvJpegBackend* nv = nullptr;
    CudaComputeBackend* cuda = nullptr;
    if (!find_chain_backends(backends, nv, cuda, dst.kind, dst.device.device_id) ||
        !chain_preferred(*nv, *cuda, info, opt, dst.kind, 1u, policy)) {
        return {ErrorCode::UnsupportedFeature};
    }

    const PixelFormat yuv_fmt = info.num_components == 1u ? PixelFormat::Gray8 : PixelFormat::PlanarYCbCr8;
    const DecodeOptions yuv_opt = DecodeOptions{}.with_format(yuv_fmt).with_upsample(opt.upsample).with_backend(BackendId::Auto);

    struct ChainCtx {
        NvJpegBackend* nv;
        std::span<const uint8_t> src;
        const ImageInfo* info;
        DecodeOptions yuv_opt;
    } ctx{nv, src, &info, yuv_opt.with_backend(BackendId::HwNvJpeg)};

    auto decode_yuv = [](void* raw, DeviceSurface& yuv_dst) noexcept -> DecodeResult {
        auto* c = static_cast<ChainCtx*>(raw);
        OutputSurface tmp{};
        tmp.kind = OutputKind::Device;
        tmp.device = yuv_dst;
        return c->nv->decode_surface(c->src, *c->info, c->yuv_opt, tmp);
    };

    if (attempted) *attempted = true;
    DecodeResult res = CudaBackendAccess::pack_external_yuv(*cuda, info, opt, dst, decode_yuv, &ctx);
    if (res.ok() && out_info) *out_info = info;
    return res;
}

template<class BatchItemT>
bool try_nvjpeg_cuda_chain_batch(Decoder& decoder,
                                 std::span<IDecodeBackend* const> backends,
                                 std::span<BatchItemT> batch,
                                 OutputKind kind,
                                 RoutePolicy policy) noexcept {
    const size_t n = batch.size();
    if (!n || n > 65535u) return false;
    const auto& first = batch.front();
    if (first.opt.force_backend != BackendId::Auto || !is_hw_chain_format(first.dst.format)) return false;

    NvJpegBackend* nv = nullptr;
    CudaComputeBackend* cuda = nullptr;
    uint64_t dev_id = 0u;
    if constexpr (!std::is_same_v<BatchItemT, BatchItem>) {
        dev_id = first.dst.device_id;
    }
    if (!find_chain_backends(backends, nv, cuda, kind, dev_id)) return false;

    std::unique_ptr<ImageInfo[]> infos(new (std::nothrow) ImageInfo[n]{});
    std::unique_ptr<DecodeOptions[]> opts(new (std::nothrow) DecodeOptions[n]{});
    std::unique_ptr<OutputSurface[]> outs(new (std::nothrow) OutputSurface[n]{});
    std::unique_ptr<std::span<const uint8_t>[]> srcs(new (std::nothrow) std::span<const uint8_t>[n]{});
    std::unique_ptr<DecodeResult[]> out_results(new (std::nothrow) DecodeResult[n]{});
    if (!infos || !opts || !outs || !srcs || !out_results) return false;
    bool any_preferred = false;

    for (size_t i = 0; i < n; ++i) {
        const auto& item = batch[i];
        if (item.opt.force_backend != BackendId::Auto || !is_hw_chain_format(item.dst.format) ||
            item.opt.scale != ScaleFactor::Scale1_1 || item.opt.idct != IdctMode::ISlow ||
            !item.opt.region.empty() || item.opt.region.x || item.opt.region.y ||
            item.opt.cancel_flag || item.opt.cancel_callback ||
            (kind == OutputKind::Host && item.opt.strict_bit_exact_mode)) {
            return false;
        }
        if constexpr (!std::is_same_v<BatchItemT, BatchItem>) {
            if (item.dst.device_id != static_cast<uint64_t>(nv->device_id())) return false;
        }
        const DecodeOptions norm = item.opt.with_format(item.dst.format);
        if (!decoder.probe_header(item.src, infos[i], norm).ok()) return false;
        if (!infos[i].is_baseline || infos[i].is_progressive || infos[i].scan_count > 1u ||
            !hw_chain_sampling_ok(infos[i])) {
            return false;
        }
        opts[i] = norm;
        srcs[i] = item.src;
        outs[i].kind = kind;
        if constexpr (std::is_same_v<BatchItemT, BatchItem>) {
            outs[i].host = item.dst;
        } else {
            outs[i].device = item.dst;
        }
        if (chain_preferred(*nv, *cuda, infos[i], norm, kind, n, policy)) any_preferred = true;
    }
    if (!any_preferred) return false;

    struct BatchChainCtx {
        NvJpegBackend* nv;
        std::span<const std::span<const uint8_t>> srcs;
        std::span<const DecodeOptions> opts;
    } ctx{nv, {srcs.get(), n}, {opts.get(), n}};

    auto decode_yuv_batch = [](void* raw, std::span<DeviceSurface> yuv_dsts,
                               std::span<DecodeResult> yuv_results) noexcept -> bool {
        auto* c = static_cast<BatchChainCtx*>(raw);
        for (size_t off = 0; off < yuv_dsts.size();) {
            const PixelFormat fmt = yuv_dsts[off].format;
            const UpsampleMode up = c->opts[off].upsample;
            size_t end = off + 1u;
            while (end < yuv_dsts.size() && yuv_dsts[end].format == fmt) ++end;
            const DecodeOptions yopt = DecodeOptions{}.with_format(fmt).with_upsample(up)
                                                      .with_backend(BackendId::HwNvJpeg);
            if (!c->nv->decode_batch_device(c->srcs.subspan(off, end - off), yuv_dsts.subspan(off, end - off),
                                            yopt, yuv_results.subspan(off, end - off))) {
                return false;
            }
            off = end;
        }
        return true;
    };

    if (!CudaBackendAccess::pack_external_yuv_batch(
            *cuda, {infos.get(), n}, {opts.get(), n}, {outs.get(), n},
            decode_yuv_batch, &ctx, {out_results.get(), n})) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!out_results[i].ok()) return false;
    }
    for (size_t i = 0; i < n; ++i) {
        batch[i].info = infos[i];
        batch[i].result = out_results[i];
    }
    return true;
}

size_t filter_candidates(std::span<IDecodeBackend* const> backends,
                         const bool (&skipped)[Decoder::kMaxBackends],
                         IDecodeBackend* (&out)[Decoder::kMaxBackends]) noexcept {
    size_t count = 0;
    const size_t limit = (std::min)(backends.size(), size_t{Decoder::kMaxBackends});
    for (size_t i = 0; i < limit; ++i) {
        if (!skipped[i] && backends[i]) out[count++] = backends[i];
    }
    return count;
}

void mark_skipped(std::span<IDecodeBackend* const> backends, const IDecodeBackend* target,
                  bool (&skipped)[Decoder::kMaxBackends]) noexcept {
    const size_t limit = (std::min)(backends.size(), size_t{Decoder::kMaxBackends});
    for (size_t i = 0; i < limit; ++i) {
        if (backends[i] == target) {
            skipped[i] = true;
            return;
        }
    }
}

} // namespace

void route_batch(const CpuBatchContext& ctx, std::span<IDecodeBackend* const> backends,
                 std::span<BatchItem> items) noexcept {
    constexpr uint64_t nt_threshold = 96ULL << 20;
    uint64_t total_bytes = 0;
    bool large_batch = false;
    for (const auto& item : items) {
        const uint8_t planes_to_sum = item.dst.format == PixelFormat::PlanarYCbCr8
            ? std::min<uint8_t>(item.dst.num_planes, 3u)
            : (is_semi_planar(item.dst.format) ? std::min<uint8_t>(item.dst.num_planes, 2u) : uint8_t{1});
        for (uint8_t p = 0; p < planes_to_sum; ++p) {
            const uint64_t bytes = item.dst.planes[p].size_bytes;
            if (bytes > nt_threshold - total_bytes) {
                large_batch = true;
                break;
            }
            total_bytes += bytes;
        }
        if (large_batch) break;
    }

    const uint32_t conc = std::max(1u, ctx.exec.max_concurrency());
    auto decode_cpu_items = [&](std::span<BatchItem> batch) noexcept {
        decode_cpu_batch_or_single(ctx, batch, conc, large_batch);
    };
    if (backends.empty() && std::none_of(items.begin(), items.end(), [&](const BatchItem& item) {
            return forced_gpu(item.opt.force_backend);
        })) {
        decode_cpu_items(items);
        return;
    }

    auto try_split = [&](IDecodeBackend& plugin, const ImageInfo& info, const DecodeOptions& opt) noexcept {
        if (ctx.decoder.route_policy() != RoutePolicy::MaxThroughput || conc <= 1u || items.size() < 8u ||
            plugin.tier() != BackendTier::HwFixedFunction) return false;
        const auto cost = plugin.estimate_cost(info, opt, OutputKind::Host, items.size(), ctx.decoder.route_policy());
        if (!cost.supported || !(cost.estimated_microseconds >= 0.0)) return false;

        const double mp = static_cast<double>(info.width) * info.height / 1e6;
        const BackendId cpu_isa = resolve_cpu_backend(BackendId::Auto);
        const double us_per_mp_1t = (cpu_isa == BackendId::Avx512) ? 1650.0 :
                                    (cpu_isa == BackendId::Avx2 || cpu_isa == BackendId::Neon) ? 4000.0 : 12000.0;
        const double eff_workers = static_cast<double>(std::min<size_t>(conc, items.size() - 2u)) * 0.52;
        const double cpu_us = (20.0 + us_per_mp_1t * mp) / std::max(1.0, eff_workers);
        const double share = std::clamp(cpu_us / (cpu_us + cost.estimated_microseconds), 0.08, 0.85);
        const size_t rounded = static_cast<size_t>(static_cast<double>(items.size()) * share + 0.5);
        const size_t hw_count = std::clamp<size_t>(rounded, 2u, items.size() - 2u);
        const auto hw_span = items.first(hw_count);
        SplitWorker* worker = DecoderAccess::ensure_split_worker(ctx.decoder);
        if (!worker || !worker->start(plugin, hw_span)) return false;
        decode_cpu_items(items.subspan(hw_count));
        const bool hw_ok = worker->wait();
        if (!hw_ok) decode_cpu_items(hw_span);
        return true;
    };

    auto decode_items_via_single = [&](std::span<BatchItem> batch) noexcept {
        for (auto& item : batch) {
            item.result = ctx.decoder.decode(item.src, item.dst, item.opt, &item.info);
        }
    };

    auto route_group = [&](std::span<BatchItem> batch) noexcept {
        const BackendId requested = batch.front().opt.force_backend;
        if (forced_gpu(requested)) {
            for (auto* plugin : backends) {
                if (plugin && plugin->id() == requested) {
                    if (plugin->decode_batch_host(batch, &ctx.exec)) return;
                    if (plugin_is_available(plugin)) {
                        decode_items_via_single(batch);
                        return;
                    }
                }
            }
            for (auto& item : batch) {
                item.result = DecodeResult{};
                item.result.code = ErrorCode::BackendUnavailable;
            }
            return;
        }
        if (requested != BackendId::Auto || !batch.front().opt.strict_bit_exact_mode) {
            const BackendId cpu_best = resolve_cpu_backend(requested);
            ImageInfo info{};
            DecodeOptions probe_opt{};
            bool has_probe = false;
            for (const auto& item : batch) {
                if (ctx.decoder.probe_header(item.src, info, item.opt).ok()) {
                    probe_opt = item.opt.with_format(item.dst.format);
                    has_probe = true;
                    break;
                }
            }
            if (has_probe) {
                if (requested == BackendId::Auto &&
                    try_nvjpeg_cuda_chain_batch(ctx.decoder, backends, batch, OutputKind::Host,
                                                ctx.decoder.route_policy())) {
                    return;
                }
                bool skipped[Decoder::kMaxBackends]{};
                IDecodeBackend* candidates[Decoder::kMaxBackends]{};
                while (const size_t cand_count = filter_candidates(backends, skipped, candidates)) {
                    const auto decision = AutoRouter::select({candidates, cand_count}, cpu_best, info, probe_opt,
                                                             OutputKind::Host, ctx.decoder.route_policy(), batch.size());
                    if (!decision.plugin) break;
                    if (requested == BackendId::Auto && batch.size() == items.size() &&
                        try_split(*decision.plugin, info, probe_opt)) return;
                    if (decision.plugin->decode_batch_host(batch, &ctx.exec)) return;
                    mark_skipped(backends, decision.plugin, skipped);
                }
                if (requested == BackendId::Auto &&
                    std::any_of(batch.begin(), batch.end(), [](const BatchItem& it) {
                        return is_hw_chain_format(it.dst.format) && !it.opt.strict_bit_exact_mode;
                    })) {
                    decode_items_via_single(batch);
                    return;
                }
            }
        }
        decode_cpu_items(batch);
    };

    // A plugin must never receive a peer's strict Auto or differently forced item.
    for (auto remaining = items; !remaining.empty();) {
        const BatchItem& first = remaining.front();
        const auto requested = first.opt.force_backend;
        const bool split_hw = forced_gpu(requested) ||
            (requested == BackendId::Auto && !first.opt.strict_bit_exact_mode);
        const auto end = std::find_if(remaining.begin() + 1, remaining.end(), [&](const BatchItem& item) {
            if (item.opt.force_backend != requested) return true;
            if (requested == BackendId::Auto && item.opt.strict_bit_exact_mode != first.opt.strict_bit_exact_mode) return true;
            if (split_hw && (item.opt.format != first.opt.format || item.dst.format != first.dst.format ||
                             item.opt.scale != first.opt.scale || item.opt.region.empty() != first.opt.region.empty())) {
                return true;
            }
            return false;
        });
        const size_t count = static_cast<size_t>(end - remaining.begin());
        route_group(remaining.first(count));
        remaining = remaining.subspan(count);
    }
}

void route_batch(Decoder& decoder, std::span<IDecodeBackend* const> backends,
                 std::span<DeviceBatchItem> items) noexcept {
    auto mark_unhandled = [&](std::span<DeviceBatchItem> batch) noexcept {
        for (auto& item : batch) {
            item.result = DecodeResult{};
            const DecodeResult ov = validate_decode_options(item.opt);
            if (!ov.ok()) {
                item.result = ov;
                continue;
            }
            if (item.dst.handle_type == DeviceHandleType::None || item.dst.handle == 0) {
                item.result.code = ErrorCode::InvalidArgument;
                continue;
            }
            ImageInfo info{};
            const DecodeResult pr = decoder.probe_header(item.src, info, item.opt);
            if (!pr.ok()) {
                item.result = pr;
                continue;
            }
            item.info = info;
            const auto layout = compute_device_layout(info, item.opt.with_format(item.dst.format));
            if (!layout.num_planes || item.dst.width != layout.width || item.dst.height != layout.height) {
                item.result.code = ErrorCode::InvalidArgument;
                continue;
            }
            item.result.code = ErrorCode::BackendUnavailable;
        }
    };

    auto decode_items_via_single = [&](std::span<DeviceBatchItem> batch) noexcept {
        for (auto& item : batch) {
            OutputSurface out{};
            out.kind = OutputKind::Device;
            out.device = item.dst;
            item.result = decoder.decode_surface(item.src, out, item.opt.with_format(item.dst.format), &item.info);
            item.dst = out.device;
        }
    };

    auto route_group = [&](std::span<DeviceBatchItem> batch) noexcept {
        const BackendId requested = batch.front().opt.force_backend;
        if (forced_gpu(requested)) {
            for (auto* plugin : backends) {
                if (plugin && plugin->id() == requested) {
                    if (plugin->decode_batch_device(batch)) return;
                    if (plugin_is_available(plugin)) {
                        decode_items_via_single(batch);
                        return;
                    }
                }
            }
            mark_unhandled(batch);
            return;
        }
        if (requested != BackendId::Auto) {
            mark_unhandled(batch);
            return;
        }
        const BackendId cpu_best = resolve_cpu_backend(BackendId::Auto);
        ImageInfo info{};
        DecodeOptions probe_opt{};
        bool has_probe = false;
        for (const auto& item : batch) {
            if (decoder.probe_header(item.src, info, item.opt).ok()) {
                probe_opt = item.opt.with_format(item.dst.format);
                has_probe = true;
                break;
            }
        }
        if (has_probe) {
            if (try_nvjpeg_cuda_chain_batch(decoder, backends, batch, OutputKind::Device,
                                            decoder.route_policy())) {
                return;
            }
            bool skipped[Decoder::kMaxBackends]{};
            IDecodeBackend* candidates[Decoder::kMaxBackends]{};
            while (const size_t cand_count = filter_candidates(backends, skipped, candidates)) {
                const auto decision = AutoRouter::select({candidates, cand_count}, cpu_best, info, probe_opt,
                                                         OutputKind::Device, decoder.route_policy(), batch.size());
                if (!decision.plugin) break;
                if (decision.plugin->decode_batch_device(batch)) return;
                mark_skipped(backends, decision.plugin, skipped);
            }
        }
        decode_items_via_single(batch);
    };

    for (auto remaining = items; !remaining.empty();) {
        const DeviceBatchItem& first = remaining.front();
        const auto end = std::find_if(remaining.begin() + 1, remaining.end(), [&](const DeviceBatchItem& item) {
            const auto requested = first.opt.force_backend;
            return item.opt.force_backend != requested ||
                   item.opt.format != first.opt.format ||
                   item.dst.format != first.dst.format ||
                   item.opt.scale != first.opt.scale ||
                   item.opt.region.empty() != first.opt.region.empty();
        });
        const size_t count = static_cast<size_t>(end - remaining.begin());
        route_group(remaining.first(count));
        remaining = remaining.subspan(count);
    }
}

DecodeResult route_single(Decoder& decoder, std::span<IDecodeBackend* const> backends,
                          std::span<const uint8_t> src, const ImageInfo& info, OutputSurface& dst,
                          const DecodeOptions& opt, ImageInfo* out_info,
                          CpuHostDecodeFn cpu_decode, void* cpu_ctx,
                          DecodeProfileStats* out_stats) noexcept {
    const BackendId cpu_best = resolve_cpu_backend(opt.force_backend);
    bool had_device_lost = false;
    bool skipped[Decoder::kMaxBackends]{};
    IDecodeBackend* candidates[Decoder::kMaxBackends]{};

    if (opt.force_backend == BackendId::Auto) {
        bool chained = false;
        DecodeResult chain_res = try_nvjpeg_cuda_chain(
            backends, src, info, dst, opt, decoder.route_policy(), out_info, &chained);
        if (chained) {
            if (chain_res.ok()) return chain_res;
            if (chain_res.code == ErrorCode::DeviceLost && dst.kind == OutputKind::Host) {
                had_device_lost = true;
            } else if (chain_res.code != ErrorCode::UnsupportedFeature) {
                chain_res.output = PublishedOutput{};
                return chain_res;
            }
        }

        while (const size_t cand_count = filter_candidates(backends, skipped, candidates)) {
            const RouteDecision decision = AutoRouter::select(
                {candidates, cand_count}, cpu_best, info, opt, dst.kind, decoder.route_policy());
            if (!decision.plugin) break;
            DecodeResult dr = decision.plugin->decode_surface(src, info, opt, dst);
            if (dr.ok()) {
                if (out_info) *out_info = info;
                if (had_device_lost) dr.warnings |= static_cast<uint32_t>(WarningFlag::BackendFallback);
                return dr;
            }
            if (dr.code == ErrorCode::UnsupportedFeature ||
                (dr.code == ErrorCode::DeviceLost && dst.kind == OutputKind::Host)) {
                if (dr.code == ErrorCode::DeviceLost) had_device_lost = true;
                mark_skipped(backends, decision.plugin, skipped);
                continue;
            }
            dr.output = PublishedOutput{};
            return dr;
        }

        if (dst.kind == OutputKind::Device) {
            return {had_device_lost ? ErrorCode::DeviceLost : ErrorCode::BackendUnavailable};
        }
        DecodeResult cr = cpu_decode ? cpu_decode(cpu_ctx, src, dst.host, opt, out_info, out_stats)
                                     : decoder.decode(src, dst.host, opt, out_info, out_stats);
        if (cr.ok() && had_device_lost) {
            cr.warnings |= static_cast<uint32_t>(WarningFlag::BackendFallback);
        }
        return cr;
    }

    const RouteDecision decision = AutoRouter::select(
        backends, cpu_best, info, opt, dst.kind, decoder.route_policy());

    if (decision.plugin) {
        DecodeResult dr = decision.plugin->decode_surface(src, info, opt, dst);
        if (dr.ok()) {
            if (out_info) *out_info = info;
            return dr;
        }
        if (dr.code == ErrorCode::DeviceLost && dst.kind == OutputKind::Host) {
            DecodeOptions fallback_opt = opt;
            if (fallback_opt.force_backend == decision.plugin->id()) {
                fallback_opt.force_backend = BackendId::Auto;
            }
            DecodeResult cr = cpu_decode ? cpu_decode(cpu_ctx, src, dst.host, fallback_opt, out_info, out_stats)
                                         : decoder.decode(src, dst.host, fallback_opt, out_info, out_stats);
            if (cr.ok()) {
                cr.warnings |= static_cast<uint32_t>(WarningFlag::BackendFallback);
            }
            return cr;
        }
        dr.output = PublishedOutput{};
        return dr;
    }

    if (forced_gpu(opt.force_backend)) {
        for (const auto* b : backends) {
            if (b && b->id() == opt.force_backend) {
                return {plugin_is_available(b) ? ErrorCode::UnsupportedFeature : ErrorCode::BackendUnavailable};
            }
        }
    }

    if (dst.kind == OutputKind::Device || decision.selected_id == BackendId::Auto) {
        DecodeResult r{};
        r.code = ErrorCode::BackendUnavailable;
        return r;
    }

    return cpu_decode ? cpu_decode(cpu_ctx, src, dst.host, opt, out_info, out_stats)
                      : decoder.decode(src, dst.host, opt, out_info, out_stats);
}

} // namespace litejpeg::runtime_detail
