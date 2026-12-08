// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "kernels/common/rst_driver_inl.hpp"

namespace litejpeg::kernels::common {

namespace detail {

template <typename IsaTraits, unsigned Size, typename T>
LJ_FORCE_INLINE void emit_reduced_run(const int16_t* const* ptrs, const BlockSparsity* sps, uint32_t n,
                                      const QuantTableData& q, T* dst, size_t stride) noexcept {
    uint32_t i = 0;
    if constexpr (IsaTraits::kHasReduced4Blocks) {
        while (i + 4u <= n) {
            IsaTraits::template reduced_4blocks<Size>(
                ptrs[i], ptrs[i + 1u], ptrs[i + 2u], ptrs[i + 3u],
                q, dst + static_cast<size_t>(i) * Size, stride,
                sps[i], sps[i + 1u], sps[i + 2u], sps[i + 3u]);
            i += 4u;
        }
    }
    if constexpr (IsaTraits::kHasReduced2Blocks) {
        while (i + 2u <= n) {
            IsaTraits::template reduced_2blocks<Size>(
                ptrs[i], ptrs[i + 1u], q, dst + static_cast<size_t>(i) * Size, stride, sps[i], sps[i + 1u]);
            i += 2u;
        }
    }
    while (i < n) {
        IsaTraits::template reduced<Size>(ptrs[i], q, dst + static_cast<size_t>(i) * Size, stride, sps[i]);
        ++i;
    }
}

// Both planar and packed reduced scans reconstruct into these strips before row emission.
template <typename IsaTraits, unsigned Dct>
inline void reconstruct_reduced_mcus(const int16_t* blocks, const BlockSparsity* sp, size_t block_stride,
                                  const ParsedFrame& frame, const ScanDescription* scan, uint32_t first_mx,
                                  uint32_t count, uint8_t y_hs, uint8_t y_vs, uint32_t y_stride,
                                  const uint32_t c_stride[3], uint8_t* y, int8_t* cb, int8_t* cr) noexcept {
    // In the supported schedules both chroma components contain one block per MCU.
    // A 4:2:0 chroma block spans twice as many output samples along each axis.
    const bool double_chroma = y_hs == 2 && y_vs == 2;
    if constexpr (Dct == 1) {
        const size_t step = block_stride * scan->mcu_blocks;
        for (uint8_t b = 0; b < scan->mcu_blocks; ++b) {
            const auto& slot = scan->mcu_schedule[b];
            const uint8_t c = slot.comp_index;
            const int16_t* coeff = blocks + b * block_stride;
            const auto& q = frame.comp_latched_q[c];
            if (c == 0) {
                auto* out = y + static_cast<size_t>(slot.sub_y) * y_stride + first_mx * y_hs + slot.sub_x;
                IsaTraits::dc_line(coeff, step, q, out, y_hs, count);
            } else {
                auto* out = c == 1 ? cb : cr;
                if (double_chroma) {
                    for (uint32_t base = 0; base < count; ) {
                        const uint32_t n = (count - base < 4u) ? (count - base) : 4u;
                        const int16_t* ptrs[4];
                        BlockSparsity sps[4];
                        for (uint32_t i = 0; i < n; ++i) {
                            const size_t idx = base + i;
                            ptrs[i] = coeff + idx * step;
                            sps[i]  = sp[b + idx * scan->mcu_blocks];
                        }
                        emit_reduced_run<IsaTraits, 2>(
                            ptrs, sps, n, q, out + static_cast<size_t>(first_mx + base) * 2u, c_stride[c]);
                        base += n;
                    }
                } else {
                    IsaTraits::dc_line(coeff, step, q, out + first_mx, 1, count);
                }
            }
        }
    } else {
        const size_t mcu_step = block_stride * scan->mcu_blocks;
        const bool std_schedule =
            (frame.info.num_components == 1 && y_hs == 1 && y_vs == 1 && scan->mcu_blocks == 1 &&
             scan->mcu_schedule[0].comp_index == 0) ||
            (frame.info.num_components == 3 && (y_hs == 1u || y_hs == 2u) &&
             (y_vs == 1u || (y_hs == 2u && y_vs == 2u)) &&
             scan->mcu_blocks == static_cast<uint8_t>(y_hs * y_vs + 2u) &&
             [&]() noexcept {
                 for (uint8_t b = 0; b < static_cast<uint8_t>(y_hs * y_vs); ++b) {
                     const auto& s = scan->mcu_schedule[b];
                     if (s.comp_index != 0 || s.sub_x != (b % y_hs) || s.sub_y != (b / y_hs)) return false;
                 }
                 return scan->mcu_schedule[y_hs * y_vs].comp_index == 1 &&
                        scan->mcu_schedule[y_hs * y_vs + 1u].comp_index == 2;
             }());

        if (std_schedule) {
            const uint8_t y_per_mcu = static_cast<uint8_t>(y_hs * y_vs);
            const QuantTableData& qy = frame.comp_latched_q[0];
            for (uint32_t base = 0; base < count; ) {
                const uint32_t n = (count - base < 4u) ? (count - base) : 4u;
                const uint32_t mx0 = first_mx + base;
                for (uint8_t r = 0; r < y_vs; ++r) {
                    const int16_t* yp[8];
                    BlockSparsity  ys[8];
                    for (uint32_t m = 0; m < n; ++m) {
                        const int16_t* mb = blocks + static_cast<size_t>(base + m) * mcu_step;
                        const BlockSparsity* ms = sp + static_cast<size_t>(base + m) * scan->mcu_blocks;
                        for (uint8_t sx = 0; sx < y_hs; ++sx) {
                            const uint32_t b = static_cast<uint32_t>(r) * y_hs + sx;
                            yp[m * y_hs + sx] = mb + static_cast<size_t>(b) * block_stride;
                            ys[m * y_hs + sx] = ms[b];
                        }
                    }
                    uint8_t* dst_y = y + static_cast<size_t>(r) * Dct * y_stride +
                                     static_cast<size_t>(mx0) * y_hs * Dct;
                    emit_reduced_run<IsaTraits, Dct>(yp, ys, n * y_hs, qy, dst_y, y_stride);
                }
                if (scan->mcu_blocks > y_per_mcu) {
                    const int16_t* cbp[4]; const int16_t* crp[4];
                    BlockSparsity  cbs[4]; BlockSparsity  crs[4];
                    for (uint32_t m = 0; m < n; ++m) {
                        const int16_t* mb = blocks + static_cast<size_t>(base + m) * mcu_step;
                        const BlockSparsity* ms = sp + static_cast<size_t>(base + m) * scan->mcu_blocks;
                        cbp[m] = mb + static_cast<size_t>(y_per_mcu) * block_stride;
                        cbs[m] = ms[y_per_mcu];
                        crp[m] = mb + static_cast<size_t>(y_per_mcu + 1u) * block_stride;
                        crs[m] = ms[y_per_mcu + 1u];
                    }
                    const QuantTableData& qcb = frame.comp_latched_q[1];
                    const QuantTableData& qcr = frame.comp_latched_q[2];
                    if (double_chroma) {
                        emit_reduced_run<IsaTraits, 2u * Dct>(
                            cbp, cbs, n, qcb, cb + static_cast<size_t>(mx0) * (2u * Dct), c_stride[1]);
                        emit_reduced_run<IsaTraits, 2u * Dct>(
                            crp, crs, n, qcr, cr + static_cast<size_t>(mx0) * (2u * Dct), c_stride[2]);
                    } else {
                        emit_reduced_run<IsaTraits, Dct>(
                            cbp, cbs, n, qcb, cb + static_cast<size_t>(mx0) * Dct, c_stride[1]);
                        emit_reduced_run<IsaTraits, Dct>(
                            crp, crs, n, qcr, cr + static_cast<size_t>(mx0) * Dct, c_stride[2]);
                    }
                }
                base += n;
            }
        } else {
            for (uint32_t mx = first_mx; mx < first_mx + count; ++mx) {
                for (uint8_t b = 0; b < scan->mcu_blocks; ++b, blocks += block_stride, ++sp) {
                    const auto& step = scan->mcu_schedule[b];
                    const uint8_t c = step.comp_index;
                    if (c == 0) {
                        uint8_t* out = y + Dct * (static_cast<size_t>(step.sub_y) * y_stride + mx * y_hs + step.sub_x);
                        IsaTraits::template reduced<Dct>(blocks, frame.comp_latched_q[0], out, y_stride, *sp);
                    } else {
                        int8_t* out = c == 1 ? cb : cr;
                        if (double_chroma) {
                            IsaTraits::template reduced<2 * Dct>(blocks, frame.comp_latched_q[c], out + mx * (2 * Dct), c_stride[c], *sp);
                        } else {
                            IsaTraits::template reduced<Dct>(blocks, frame.comp_latched_q[c], out + mx * Dct, c_stride[c], *sp);
                        }
                    }
                }
            }
        }
    }
}

} // namespace detail

// Shared streaming single-scan baseline decoder template instantiated inside each ISA TU
// with automatic dispatch between 1T, RST-parallel, and pipelined parallel modes.
template <typename IsaTraits, bool CollectStats, unsigned Dct>
DecodeResult decode_single_scan_streaming_impl(std::span<const uint8_t> src,
                                               const ParsedFrame& frame,
                                               size_t entropy_start,
                                               const DecodeOptions& opt,
                                               LeasedArena& arena,
                                               HostSurface& dst,
                                               EntropyStats* stats,
                                               IExecutor* exec,
                                               CustomHuffCache* huff_cache = nullptr) noexcept {
    DecodeResult res{};
    res.actual_backend = IsaTraits::kBackendId;
    uint32_t warnings = frame.warnings;

    const ScanDescription* scan = frame.scans_head;
    if (!scan) {
        res.code = ErrorCode::InvalidHeader;
        return res;
    }

    const uint32_t out_w = frame.info.scaled_width;
    const uint32_t out_h = frame.info.scaled_height;
    const uint8_t  num_comp = frame.info.num_components;
    const uint32_t bpp = (dst.format == PixelFormat::RGB24 || dst.format == PixelFormat::BGR24) ? 3u
                       : (dst.format == PixelFormat::RGBA32 || dst.format == PixelFormat::BGRA32) ? 4u
                       : 1u;
    const size_t row_bytes = static_cast<size_t>(out_w) * bpp;
    const size_t dst_stride = (dst.planes[0].stride_bytes == 0) ? row_bytes : dst.planes[0].stride_bytes;

    const FastDcTable* comp_dc[4]{};
    const FastAcTable* ac_tables[4]{};
    const size_t entropy_bytes = src.size() > entropy_start ? src.size() - entropy_start : 0u;
    res.code = detail::bind_streaming_tables(scan, entropy_bytes, arena, comp_dc, ac_tables, huff_cache);
    if (!res.ok()) return res;

    // Attempt Mode 2 (RST-parallel) or Mode 3 (bounded non-RST pipelined parallel) when concurrency > 1.
    // Always restore arena checkpoint on decline/OOM so 1T fallback retains the full scratch budget.
    if (exec && !arena.is_external_lease() && exec->max_concurrency() > 1u) {
        const LeasedArena::Checkpoint mt_cp = arena.save_checkpoint();
        if (scan->restart_interval > 0u) {
            if (detail::try_decode_rst_parallel<IsaTraits, CollectStats, Dct>(
                    src, frame, scan, entropy_start, opt, arena, *exec,
                    comp_dc, ac_tables, dst, dst_stride, stats, res)) {
                return res;
            }
            arena.restore_checkpoint(mt_cp);
        } else if (!opt.cancel_flag && !opt.cancel_callback && exec->supports_concurrent_workers()) {
            if (detail::try_decode_speculative_parallel<IsaTraits, CollectStats, Dct>(
                    src, frame, scan, entropy_start, opt, arena, mt_cp, *exec,
                    comp_dc, ac_tables, dst, dst_stride, stats, res)) {
                return res;
            }
            arena.restore_checkpoint(mt_cp);
            if (detail::try_decode_pipelined_parallel<IsaTraits, CollectStats, Dct>(
                    src, frame, scan, entropy_start, opt, arena, *exec,
                    comp_dc, ac_tables, dst, dst_stride, stats, res)) {
                return res;
            }
            arena.restore_checkpoint(mt_cp);
        }
    }

    // 2. Single-threaded streaming fast path (and exact fallback on parallel decline/error)
    uint8_t* slab_mem = arena.alloc_array<uint8_t>(kStreamingSlabBytes, 64);
    int16_t* mcu_blocks_buf = arena.alloc_array<int16_t>(kStreamingMcuCoefficients, 64);
    if (!slab_mem || !mcu_blocks_buf) {
        res.code = arena.is_external_lease() ? ErrorCode::InsufficientScratch : ErrorCode::OutOfMemory;
        return res;
    }

    const uint32_t mcu_cols = scan->mcu_cols;
    const uint32_t mcu_rows = scan->mcu_rows;

    const uint8_t y_hs = frame.info.components[0].h_samp;
    const uint8_t y_vs = frame.info.components[0].v_samp;
    const auto [y_strip_w, y_strip_h, c_strip_w, c_strip_h, cw, ch, eff_h, eff_v, use_fancy] =
        detail::streaming_geometry(frame.info, opt, dst.format);
    uint8_t* y_strip = arena.alloc_array<uint8_t>(static_cast<size_t>(y_strip_w) * y_strip_h + 64u, 64);
    if (!y_strip) {
        res.code = arena.is_external_lease() ? ErrorCode::InsufficientScratch : ErrorCode::OutOfMemory;
        return res;
    }

    int8_t* c_cur[3]{nullptr, nullptr, nullptr};
    int8_t* c_prev_row[3]{nullptr, nullptr, nullptr};

    const bool vertical_halo = eff_v == 2 && use_fancy;
    if (num_comp == 3) {
        for (uint8_t c = 1; c < 3; ++c) {
            const size_t c_sz = static_cast<size_t>(c_strip_w[c]) * c_strip_h[c] + 64u;
            c_cur[c] = arena.alloc_array<int8_t>(c_sz, 64);
            if (vertical_halo) c_prev_row[c] = arena.alloc_array<int8_t>(c_strip_w[c] + 64u, 64);
            if (!c_cur[c] || (vertical_halo && !c_prev_row[c])) {
                res.code = arena.is_external_lease() ? ErrorCode::InsufficientScratch : ErrorCode::OutOfMemory;
                return res;
            }
        }
    }

    SlabBitReader<IsaTraits> reader(slab_mem, src.data(), entropy_start, src.size());
    int32_t dc_pred[4]{0, 0, 0, 0};
    uint16_t restarts_left = scan->restart_interval;
    uint8_t next_rst_idx = 0;

    bool scan_aborted = false;
    bool concealed = false;
    ErrorCode abort_err = ErrorCode::Ok;
    uint32_t abort_mcu = 0;
    uint16_t abort_comp = 0;

    const detail::BatchKind batch_kind = detail::classify_batch_kind(num_comp, y_hs, y_vs, scan);
    const bool is_planar = dst.format == PixelFormat::PlanarYCbCr8;
    const bool is_semi = detail::is_semi_planar_fmt(dst.format);
    const bool is_multi = is_planar || is_semi;
    const bool enable_tiling = Dct == 8 && (batch_kind != detail::BatchKind::None) &&
                               (mcu_cols >= detail::kTileThresholdMcuCols) && !is_multi;
    const bool direct_444    = Dct == 8 && IsaTraits::kSupportsDirect444 &&
                               (batch_kind == detail::BatchKind::Y444) && !is_multi &&
                               (dst.format != PixelFormat::Gray8);
    const bool pass_tile_ctx = enable_tiling || direct_444;

    bool partial_mcu_recovered = false;
    bool* const recover_partial = (Dct != 8 || is_multi) && opt.error_policy == ErrorPolicy::Permissive
        ? &partial_mcu_recovered : nullptr;
    const detail::WorkerStoreFence<IsaTraits> fence{opt, dst.format};
    auto decode_one_mcu_row = [&](uint32_t my, uint8_t* y_out, int8_t* cb_out, int8_t* cr_out,
                                  detail::TileEmitCtx* tc) noexcept -> bool {
        return detail::decode_mcu_row_batched<IsaTraits, CollectStats, Dct>(
            reader, frame, scan, opt, comp_dc, ac_tables, mcu_blocks_buf,
            my, mcu_cols, num_comp, y_hs, y_vs, y_strip_w, c_strip_w,
            batch_kind, dc_pred, restarts_left, next_rst_idx,
            warnings, opt.error_policy, y_out, cb_out, cr_out, stats,
            abort_err, abort_mcu, abort_comp, tc, recover_partial);
    };

    auto conceal_from_current_mcu = [&](uint32_t abort_my, uint8_t* y_out, int8_t* cb_out, int8_t* cr_out) noexcept {
        const uint32_t start_mx = abort_mcu - abort_my * mcu_cols + (partial_mcu_recovered ? 1u : 0u);
        detail::conceal_mcu_row_range<IsaTraits, Dct>(
            frame, scan, start_mx, mcu_cols, y_hs, y_strip_w, c_strip_w, y_out, cb_out, cr_out);
    };

    if (num_comp == 1) {
        for (uint32_t my = 0; my < mcu_rows; ++my) {
            if (opt.is_cancelled()) return {ErrorCode::Cancelled, res.warnings};
            const uint32_t y_base  = my * y_strip_h;
            const uint32_t avail_h = (out_h > y_base) ? (out_h - y_base) : 0u;
            const uint32_t raw_h   = (avail_h < y_strip_h) ? avail_h : y_strip_h;
            detail::TileEmitCtx tile_ctx{
                my, 0u, raw_h, y_base, false,
                nullptr, y_strip, c_cur, c_prev_row,
                dst.planes[0].data, dst_stride, y_strip_w,
                num_comp, 1u, 1u, false, opt.use_non_temporal_stores,
                0u, 0u, out_w, c_strip_w, c_strip_h, dst.format,
                mcu_cols, 0u, enable_tiling ? detail::kTileStepMcus : 0u
            };
            if (!scan_aborted) {
                if (!decode_one_mcu_row(my, y_strip, nullptr, nullptr, enable_tiling ? &tile_ctx : nullptr)) {
                    if (opt.error_policy == ErrorPolicy::Strict) {
                        res.code = abort_err;
                        res.warnings = warnings;
                        res.diag.byte_offset = reader.current_src_offset();
                        res.diag.mcu_index = abort_mcu;
                        res.diag.component_index = abort_comp;
                        res.diag.backend = IsaTraits::kBackendId;
                        return res;
                    }
                    scan_aborted = true;
                    concealed = true;
                    warnings |= static_cast<uint32_t>(WarningFlag::TruncatedScanConcealed);
                    conceal_from_current_mcu(my, y_strip, nullptr, nullptr);
                }
            } else {
                detail::conceal_mcu_row_range<IsaTraits, Dct>(
                    frame, scan, 0, mcu_cols, y_hs, y_strip_w, c_strip_w, y_strip, nullptr, nullptr);
            }

            if (is_semi) {
                detail::emit_nv12_mcu_row<IsaTraits>(my, y_strip, y_strip_w, y_strip_h, c_cur,
                                                     c_strip_w, 1u, 1u, 1u, dst, opt.use_non_temporal_stores);
                continue;
            }
            detail::flush_tile_tail<IsaTraits>(tile_ctx);
        }
        if (!scan_aborted) {
            reader.check_trailing_eoi(warnings);
        }
        res.code = ErrorCode::Ok;
        res.warnings = warnings;
        res.output.validity = concealed ? OutputValidity::CompleteConcealedFrame : OutputValidity::CompleteFullFrame;
        res.output.valid_rows = out_h;
        res.output.total_rows = out_h;
        return res;
    }

    uint8_t* y_prev_row = nullptr;
    if (vertical_halo) {
        y_prev_row = arena.alloc_array<uint8_t>(static_cast<size_t>(y_strip_w) + 64u, 64);
        if (!y_prev_row) {
            res.code = arena.is_external_lease() ? ErrorCode::InsufficientScratch : ErrorCode::OutOfMemory;
            return res;
        }
    }

    bool has_deferred = false;
    for (uint32_t my = 0; my < mcu_rows; ++my) {
        if (opt.is_cancelled()) return {ErrorCode::Cancelled, res.warnings};
        const uint32_t y_base   = my * y_strip_h;
        const bool defer_last   = vertical_halo && my + 1u < mcu_rows;
        const uint32_t avail_h  = (out_h > y_base) ? (out_h - y_base) : 0u;
        const uint32_t raw_h    = (avail_h < y_strip_h) ? avail_h : y_strip_h;
        const uint32_t emit_end = defer_last ? (y_strip_h - 1u) : raw_h;

        detail::TileEmitCtx tile_ctx{
            my, 0u, emit_end, y_base, has_deferred,
            y_prev_row, y_strip, c_cur, c_prev_row,
            dst.planes[0].data, dst_stride, y_strip_w,
            num_comp, eff_h, eff_v, use_fancy, opt.use_non_temporal_stores,
            cw, ch, out_w, c_strip_w, c_strip_h, dst.format,
            mcu_cols, 0u, (enable_tiling && !direct_444) ? detail::kTileStepMcus : 0u
        };

        if (!scan_aborted) {
            if (!decode_one_mcu_row(my, y_strip, c_cur[1], c_cur[2], pass_tile_ctx ? &tile_ctx : nullptr)) {
                if (opt.error_policy == ErrorPolicy::Strict) {
                    res.code = abort_err;
                    res.warnings = warnings;
                    res.diag.byte_offset = reader.current_src_offset();
                    res.diag.mcu_index = abort_mcu;
                    res.diag.component_index = abort_comp;
                    res.diag.backend = IsaTraits::kBackendId;
                    return res;
                }
                scan_aborted = true;
                concealed = true;
                warnings |= static_cast<uint32_t>(WarningFlag::TruncatedScanConcealed);
                conceal_from_current_mcu(my, y_strip, c_cur[1], c_cur[2]);
            }
        } else {
            detail::conceal_mcu_row_range<IsaTraits, Dct>(
                frame, scan, 0, mcu_cols, y_hs, y_strip_w, c_strip_w, y_strip, c_cur[1], c_cur[2]);
        }

        if (is_planar) {
            detail::emit_planar_mcu_row<IsaTraits>(my, y_strip, y_strip_w, y_strip_h, c_cur,
                                        c_strip_w, c_strip_h, dst, opt.use_non_temporal_stores);
            continue;
        }
        if (is_semi) {
            detail::emit_nv12_mcu_row<IsaTraits>(my, y_strip, y_strip_w, y_strip_h, c_cur,
                                                 c_strip_w, 3u, eff_h, eff_v, dst, opt.use_non_temporal_stores);
            continue;
        }
        detail::flush_tile_tail<IsaTraits>(tile_ctx);
        has_deferred = false;

        if (defer_last) {
            std::memcpy(y_prev_row, y_strip + static_cast<size_t>(y_strip_h - 1u) * y_strip_w, out_w);
            for (uint8_t c = 1; c < 3; ++c) {
                std::memcpy(c_prev_row[c],
                            c_cur[c] + static_cast<size_t>(c_strip_h[c] - 1u) * c_strip_w[c],
                            c_strip_w[c]);
            }
            has_deferred = true;
        }
    }

    if (!scan_aborted) {
        reader.check_trailing_eoi(warnings);
    }

    res.code = ErrorCode::Ok;
    res.warnings = warnings;
    res.output.validity = concealed ? OutputValidity::CompleteConcealedFrame : OutputValidity::CompleteFullFrame;
    res.output.valid_rows = out_h;
    res.output.total_rows = out_h;
    return res;
}

template <typename IsaTraits>
DecodeResult decode_single_scan_streaming(std::span<const uint8_t> src,
                                          const ParsedFrame& frame,
                                          size_t entropy_start,
                                          const DecodeOptions& opt,
                                          LeasedArena& arena,
                                          HostSurface& dst,
                                          EntropyStats* stats,
                                          IExecutor* exec = nullptr,
                                          CustomHuffCache* huff_cache = nullptr) noexcept {
    const auto run = [&]<unsigned Dct>() {
        if (stats) return decode_single_scan_streaming_impl<IsaTraits, true, Dct>(
            src, frame, entropy_start, opt, arena, dst, stats, exec, huff_cache);
        return decode_single_scan_streaming_impl<IsaTraits, false, Dct>(
            src, frame, entropy_start, opt, arena, dst, nullptr, exec, huff_cache);
    };
    switch (opt.scale) {
        case ScaleFactor::Scale1_1: return run.template operator()<8>();
        case ScaleFactor::Scale1_2: return run.template operator()<4>();
        case ScaleFactor::Scale1_4: return run.template operator()<2>();
        case ScaleFactor::Scale1_8: return run.template operator()<1>();
    }
    return {ErrorCode::InvalidArgument};
}

} // namespace litejpeg::kernels::common
