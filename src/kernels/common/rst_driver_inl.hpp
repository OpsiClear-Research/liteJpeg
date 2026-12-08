// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "kernels/common/mcu_driver_inl.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <span>
#include <thread>
#include <utility>

namespace litejpeg::kernels::common::detail {

template <typename IsaTraits>
inline size_t unstuff_slice(UnstuffState& st, uint8_t* dst) noexcept {
    const size_t capacity = st.src_end - st.src_pos;
    size_t len = 0;
    while (!st.hit_marker && st.src_pos < st.src_end && len < capacity) {
        size_t written = 0;
        const size_t before = st.src_pos;
        IsaTraits::unstuff(st, dst + len, capacity - len, written);
        len += written;
        if (st.src_pos == before && written == 0u) break;
    }
    return len;
}

// A false result requests serial unstuffing. The caller checks the first marker in either mode.
template <typename IsaTraits>
LJ_NOINLINE bool parallel_unstuff_scan(std::span<const uint8_t> src, size_t start,
                                       uint32_t stripes, LeasedArena& arena, IExecutor& exec,
                                       uint8_t* u_buf, size_t& u_len, UnstuffState& final_state) noexcept {
    const size_t len = src.size() - start;
    const uint32_t count = static_cast<uint32_t>((std::min<size_t>)(stripes, len / 32768u));
    size_t cuts[kMaxEntropySlices + 1u];
    if (!split_entropy_slices(src, start, count, cuts)) return false;
    auto* u_tmp = arena.alloc_array<uint8_t>(len + 128u, 64);
    if (!u_tmp) return false;

    struct Slice {
        UnstuffState state;
        size_t len;
        size_t out_off;
    } slices[kMaxEntropySlices]{};
    parallel_for_slices(exec, count, [&](uint32_t i) noexcept {
        auto& slice = slices[i];
        slice.state = UnstuffState{src.data(), cuts[i], cuts[i + 1u]};
        slice.len = unstuff_slice<IsaTraits>(slice.state, u_tmp + (cuts[i] - start));
    });

    uint32_t active = 0;
    u_len = 0;
    do {
        auto& slice = slices[active++];
        slice.out_off = u_len;
        u_len += slice.len;
        final_state = slice.state;
    } while (!final_state.hit_marker && active < count);
    if (final_state.hit_marker && final_state.pending_marker != 0xD9u) return true;

    const auto copy_slice = [&](uint32_t i) noexcept {
        std::memcpy(u_buf + slices[i].out_off, u_tmp + (cuts[i] - start), slices[i].len);
    };
    if (active >= 2u && u_len >= 131072u) {
        parallel_for_slices(exec, active, copy_slice);
    } else {
        for (uint32_t i = 0; i < active; ++i) copy_slice(i);
    }
    return true;
}

template <typename ISA>
inline void stitch_fancy_seam(Halo420 prev, Halo420 next, uint32_t seam_y, uint32_t cw, uint32_t out_w,
                              HostSurface& dst, size_t stride, const DecodeOptions& opt) noexcept {
    ISA::fused_h2v2_fancy_to_packed(prev.y, prev.cb, next.cb, prev.cr, next.cr,
        dst.planes[0].data + static_cast<size_t>(seam_y - 1u) * stride, cw, out_w, dst.format,
        opt.use_non_temporal_stores);
    ISA::fused_h2v2_fancy_to_packed(next.y, next.cb, prev.cb, next.cr, prev.cr,
        dst.planes[0].data + static_cast<size_t>(seam_y) * stride, cw, out_w, dst.format,
        opt.use_non_temporal_stores);
}

template <typename IsaTraits>
inline void stitch_fancy_seams(const SeamHalos& halos,
                               uint32_t count,
                               const uint32_t* unit_row_ends,
                               uint32_t y_strip_h,
                               uint32_t cw,
                               uint32_t out_w,
                               HostSurface& dst,
                               size_t dst_stride, const DecodeOptions& opt) noexcept {
    const WorkerStoreFence<IsaTraits> fence{opt, dst.format};
    for (uint32_t i = 0; i + 1u < count; ++i) {
        const uint32_t seam_y = unit_row_ends[i] * y_strip_h;
        stitch_fancy_seam<IsaTraits>({halos.y_bot[i], halos.cb_bot[i], halos.cr_bot[i]},
            {halos.y_top[i + 1u], halos.cb_top[i + 1u], halos.cr_top[i + 1u]}, seam_y, cw, out_w, dst, dst_stride, opt);
    }
}

struct RstPairStrip {
    WorkerStrip second;
    Halo420 top;
};

template <typename ISA, bool CollectStats, typename Context>
bool decode_rst_pairs_420(Context& c, uint32_t s, RstPairStrip& extra) noexcept {
    using Reader = SlabBitReader<ISA>;
    WorkerStrip& ws = c.workers[s];
    OutputRow420 first{c.frame, c.opt, c.dst, ws, c.dst_stride};
    const uint32_t begin = c.iv_start[s], end = c.iv_end[s];
    const uint32_t cols = c.mcu_cols, interval = c.scan->restart_interval;
    const uint32_t first_row = c.my_start[s], end_row = c.my_end[s];
    const Halo420 top = first.fancy && s > 0
        ? Halo420{c.halos.y_top[s], c.halos.cb_top[s], c.halos.cr_top[s]} : Halo420{};
    const Halo420 bottom = first.fancy && s + 1u < c.S
        ? Halo420{c.halos.y_bot[s], c.halos.cb_bot[s], c.halos.cr_bot[s]} : Halo420{};

    auto stream = [&](uint32_t iv, OutputRow420& out, WorkerStrip& scratch) noexcept {
        return Stream420<ISA>{out, c.comp_dc, c.ac_tables,
            Reader(scratch.slab_mem, c.src.data(), c.iv_starts[iv], c.iv_ends[iv]),
            CollectStats ? &ws.stats : nullptr, ws.warnings};
    };
    auto finish_interval = [&](Stream420<ISA>& lane, uint32_t iv) noexcept {
        // The single-stripe path checks interior RST boundaries strictly, then
        // applies the requested policy at the end of the stripe.
        return lane.error == ErrorCode::Ok && lane.reader.finish_interval(
            iv + 1u == end ? c.opt.error_policy : ErrorPolicy::Strict, ws.warnings);
    };

    if (interval < cols) {
        // Each interval is an independent horizontal segment of the same strip.
        // Publish after both segments have filled it, including their tile halos.
        uint32_t iv = begin;
        for (uint32_t my = first_row; my < end_row; ++my) {
            const Halo420 row_top = my == first_row ? top : Halo420{};
            TileEmitCtx tile = first.begin(my, row_top.y != nullptr);
            tile.next_tile_mx = 0;
            for (uint32_t x = 0; x < cols;) {
                auto a = stream(iv, first, ws);
                a.mx = x;
                x += interval;
                if (x < cols) {
                    auto b = stream(iv + 1u, first, extra.second);
                    b.mx = x;
                    decode_pair_prefix_420<ISA, CollectStats>(a, tile, x, b, tile, x + interval);
                    a.template finish<CollectStats>(tile, x, ErrorPolicy::Strict);
                    b.template finish<CollectStats>(tile, x + interval, ErrorPolicy::Strict);
                    if (!finish_interval(a, iv) || !finish_interval(b, iv + 1u)) return false;
                    x += interval;
                    iv += 2u;
                } else {
                    a.template finish<CollectStats>(tile, x, ErrorPolicy::Strict);
                    if (!finish_interval(a, iv)) return false;
                    ++iv;
                }
            }
            first.template publish<ISA>(tile, row_top, my + 1u == end_row ? bottom : Halo420{});
        }
        return true;
    }

    OutputRow420 second{c.frame, c.opt, c.dst, extra.second, c.dst_stride};
    const uint32_t rows_per_iv = interval / cols;
    for (uint32_t iv = begin; iv < end; iv += 2u) {
        auto a = stream(iv, first, ws);
        const bool paired = iv + 1u < end;
        // The odd last interval only needs the first reader.
        Stream420<ISA> b{second, c.comp_dc, c.ac_tables, {}, CollectStats ? &ws.stats : nullptr, ws.warnings};
        if (paired) b.reader = Reader(extra.second.slab_mem, c.src.data(), c.iv_starts[iv + 1u], c.iv_ends[iv + 1u]);
        second.pending = false;
        const uint32_t row_a = iv * rows_per_iv;
        const uint32_t row_b = row_a + rows_per_iv;
        for (uint32_t r = 0; r < rows_per_iv && row_a + r < end_row; ++r) {
            const uint32_t my = row_a + r;
            const Halo420 row_top = my == first_row ? top : Halo420{};
            TileEmitCtx ta = first.begin(my, row_top.y != nullptr);
            a.mx = 0;
            if (paired && row_b + r < end_row) {
                const Halo420 inner_top = r == 0 ? extra.top : Halo420{};
                TileEmitCtx tb = second.begin(row_b + r, inner_top.y != nullptr);
                b.mx = 0;
                decode_pair_prefix_420<ISA, CollectStats>(a, ta, cols, b, tb, cols);
                a.template finish<CollectStats>(ta, cols, ErrorPolicy::Strict);
                if (a.error != ErrorCode::Ok) return false;
                b.template finish<CollectStats>(tb, cols, ErrorPolicy::Strict);
                if (b.error != ErrorCode::Ok) return false;
                second.template publish<ISA>(tb, inner_top, row_b + r + 1u == end_row ? bottom : Halo420{});
            } else {
                a.template finish<CollectStats>(ta, cols, ErrorPolicy::Strict);
                if (a.error != ErrorCode::Ok) return false;
            }
            first.template publish<ISA>(ta, row_top, my + 1u == end_row ? bottom : Halo420{});
        }
        if (!finish_interval(a, iv)) return false;
        if (paired) {
            if (!finish_interval(b, iv + 1u)) return false;
            if (first.fancy) {
                // Both sides of the inner seam are now available, even when
                // the second interval contained only one partial image row.
                stitch_fancy_seam<ISA>(first.previous(), extra.top, row_b * 16u, c.cw, c.out_w,
                                       c.dst, c.dst_stride, c.opt);
                std::swap(ws.y_prev_row, extra.second.y_prev_row);
                std::swap(ws.c_prev_row[1], extra.second.c_prev_row[1]);
                std::swap(ws.c_prev_row[2], extra.second.c_prev_row[2]);
                first.pending = second.pending;
            }
        }
    }
    return true;
}

// Mode 2: Exact single-image RST restart-interval parallel decode across stripes.
template <typename IsaTraits, bool CollectStats, unsigned Dct>
LJ_NOINLINE bool try_decode_rst_parallel(std::span<const uint8_t> src,
                             const ParsedFrame& frame,
                             const ScanDescription* scan,
                             size_t entropy_start,
                             const DecodeOptions& opt,
                             LeasedArena& arena,
                             IExecutor& exec,
                             const FastDcTable* const comp_dc[4],
                             const FastAcTable* const ac_tables[4],
                             HostSurface& dst,
                             size_t dst_stride,
                             EntropyStats* out_stats,
                             DecodeResult& out_res) noexcept {
    const uint32_t mcu_cols = scan->mcu_cols;
    const uint32_t mcu_rows = scan->mcu_rows;
    const uint32_t rst_iv   = scan->restart_interval;
    if (rst_iv == 0 || mcu_rows < 4u || (rst_iv % mcu_cols != 0u && mcu_cols % rst_iv != 0u)) {
        return false;
    }

    const uint64_t raw_intervals      = (scan->total_mcus + rst_iv - 1u) / rst_iv;
    if (raw_intervals == 0 || raw_intervals > 0xFFFFFFFFULL) {
        return false;
    }
    const uint32_t expected_intervals = static_cast<uint32_t>(raw_intervals);
    const uint32_t rows_per_group     = (rst_iv >= mcu_cols) ? (rst_iv / mcu_cols) : 1u;
    const uint32_t ivs_per_group      = (rst_iv >= mcu_cols) ? 1u : (mcu_cols / rst_iv);
    const uint32_t num_groups         = (mcu_rows + rows_per_group - 1u) / rows_per_group;
    if (num_groups < 2u || expected_intervals == 0) {
        return false;
    }

    size_t* iv_starts = arena.alloc_array<size_t>(expected_intervals, 64);
    size_t* iv_ends   = arena.alloc_array<size_t>(expected_intervals, 64);
    if (!iv_starts || !iv_ends) return false;

    uint32_t conc = exec.max_concurrency();
    if (conc > 64u) conc = 64u;
    const uint32_t S = (num_groups < conc) ? num_groups : conc;
    if (S < 2u) return false;

    const uint32_t out_w = frame.info.scaled_width;
    const uint32_t out_h = frame.info.scaled_height;
    const uint8_t  num_comp = frame.info.num_components;
    const uint8_t  y_hs = frame.info.components[0].h_samp;
    const uint8_t  y_vs = frame.info.components[0].v_samp;
    const auto [y_strip_w, y_strip_h, c_strip_w, c_strip_h, cw, ch, eff_h, eff_v, use_fancy] =
        streaming_geometry(frame.info, opt, dst.format);
    const bool need_seam_halos = eff_h == 2 && eff_v == 2 && use_fancy;

    uint32_t* stripe_my_start = arena.alloc_array<uint32_t>(S, 64);
    uint32_t* stripe_my_end   = arena.alloc_array<uint32_t>(S, 64);
    uint32_t* stripe_iv_start = arena.alloc_array<uint32_t>(S, 64);
    uint32_t* stripe_iv_end   = arena.alloc_array<uint32_t>(S, 64);
    uint8_t*  stripe_failed   = arena.alloc_array<uint8_t>(S, 64);
    WorkerStrip* workers      = arena.alloc_array<WorkerStrip>(S, 64);
    if (!stripe_my_start || !stripe_my_end || !stripe_iv_start || !stripe_iv_end || !stripe_failed || !workers) {
        return false;
    }

    for (uint32_t s = 0; s < S; ++s) {
        const uint32_t g0 = (s * num_groups) / S;
        const uint32_t g1 = ((s + 1u) * num_groups) / S;
        stripe_my_start[s] = g0 * rows_per_group;
        const uint32_t raw_end = g1 * rows_per_group;
        stripe_my_end[s]   = (raw_end < mcu_rows) ? raw_end : mcu_rows;
        stripe_iv_start[s] = g0 * ivs_per_group;
        const uint32_t iv1 = g1 * ivs_per_group;
        stripe_iv_end[s]   = (iv1 < expected_intervals) ? iv1 : expected_intervals;
        stripe_failed[s]   = 0;

        WorkerStrip& ws = workers[s];
        ws = WorkerStrip{};
        ws.slab_mem       = arena.alloc_array<uint8_t>(kStreamingSlabBytes, 64);
        ws.mcu_blocks_buf = arena.alloc_array<int16_t>(kStreamingMcuCoefficients, 64);
        ws.y_strip        = arena.alloc_array<uint8_t>(static_cast<size_t>(y_strip_w) * y_strip_h + 64u, 64);
        if (!ws.slab_mem || !ws.mcu_blocks_buf || !ws.y_strip) return false;
        if (num_comp == 3) {
            if (eff_v == 2 && use_fancy) {
                ws.y_prev_row = arena.alloc_array<uint8_t>(static_cast<size_t>(y_strip_w) + 64u, 64);
                if (!ws.y_prev_row) return false;
            }
            for (uint8_t c = 1; c < 3; ++c) {
                const size_t c_sz = static_cast<size_t>(c_strip_w[c]) * c_strip_h[c] + 64u;
                ws.c_cur[c]      = arena.alloc_array<int8_t>(c_sz, 64);
                if (!ws.c_cur[c]) return false;
                if (need_seam_halos) {
                    ws.c_prev_row[c] = arena.alloc_array<int8_t>(c_strip_w[c] + 64u, 64);
                    if (!ws.c_prev_row[c]) return false;
                }
            }
        }
    }

    SeamHalos halos{};
    if (need_seam_halos) {
        if (!alloc_seam_halos(arena, S, y_strip_w, c_strip_w[1], halos)) {
            return false;
        }
    }

    // Reserve worker storage first, so scanner scratch cannot crowd out the serial fallback.
    size_t scan_end = 0;
    bool eoi_found = false;
    size_t after_marker = 0;
    const bool scanned = src.size() > entropy_start && src.size() - entropy_start >= 131072u &&
        conc >= 2u && scan_rst_intervals_parallel(src, entropy_start, expected_intervals, arena, exec,
            iv_starts, iv_ends, scan_end, eoi_found, after_marker);
    if (!scanned && !scan_rst_intervals(src, entropy_start, expected_intervals,
            iv_starts, iv_ends, scan_end, eoi_found, after_marker)) return false;

    std::array<RstPairStrip, Dct != 8 ? 0u : 64u> pair_strips{};
    const bool pair_restart_intervals = !opt.cancel_flag && !opt.cancel_callback && Dct == 8 && is_baseline_420(frame);
    if (pair_restart_intervals) {
        using Reader = SlabBitReader<IsaTraits>;
        constexpr size_t margin = static_cast<size_t>(Reader::k420McuMargin);
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t iv = stripe_iv_start[s]; iv + 1u < stripe_iv_end[s]; ++iv) {
                if (iv_ends[iv] - iv_starts[iv] < margin || iv_ends[iv + 1u] - iv_starts[iv + 1u] < margin)
                    continue;
                // Sub-row intervals share one output strip. A failed optional
                // allocation leaves the stripe on its original reader.
                if (rst_iv < mcu_cols) {
                    pair_strips[s].second.slab_mem = arena.alloc_array<uint8_t>(kStreamingSlabBytes, 64);
                } else {
                    alloc_strip_420<IsaTraits>(arena, mcu_cols, use_fancy, pair_strips[s].second, &pair_strips[s].top);
                }
                break;
            }
        }
    }

    struct RstCtx {
        std::span<const uint8_t> src;
        const ParsedFrame& frame;
        const ScanDescription* scan;
        const DecodeOptions& opt;
        const FastDcTable* const* comp_dc;
        const FastAcTable* const* ac_tables;
        HostSurface& dst;
        size_t dst_stride;
        uint32_t out_w, out_h, mcu_cols, mcu_rows;
        uint8_t num_comp, y_hs, y_vs, eff_h, eff_v;
        uint32_t y_strip_w, y_strip_h, cw, ch;
        uint32_t c_strip_w[3];
        uint32_t c_strip_h[3];
        bool use_fancy, need_seam_halos;
        uint32_t S;
        const size_t* iv_starts;
        const size_t* iv_ends;
        const uint32_t* my_start;
        const uint32_t* my_end;
        const uint32_t* iv_start;
        const uint32_t* iv_end;
        uint8_t* failed;
        WorkerStrip* workers;
        RstPairStrip* pair_strips;
        SeamHalos halos;
    } ctx{
        src, frame, scan, opt, comp_dc, ac_tables, dst, dst_stride,
        out_w, out_h, mcu_cols, mcu_rows, num_comp, y_hs, y_vs, eff_h, eff_v,
        y_strip_w, y_strip_h, cw, ch,
        {c_strip_w[0], c_strip_w[1], c_strip_w[2]},
        {c_strip_h[0], c_strip_h[1], c_strip_h[2]},
        use_fancy, need_seam_halos, S,
        iv_starts, iv_ends, stripe_my_start, stripe_my_end, stripe_iv_start, stripe_iv_end,
        stripe_failed, workers, pair_strips.data(), halos
    };

    auto run_stripes = [](void* p, uint32_t begin, uint32_t end, uint32_t /*worker_idx*/) noexcept {
        auto* c = static_cast<RstCtx*>(p);
        for (uint32_t s = begin; s < end; ++s) {
            const WorkerStoreFence<IsaTraits> fence{c->opt, c->dst.format};
            WorkerStrip& ws = c->workers[s];
            if constexpr (Dct == 8) {
                RstPairStrip& pair = c->pair_strips[s];
                if (pair.second.slab_mem) {
                    if (!decode_rst_pairs_420<IsaTraits, CollectStats>(*c, s, pair)) {
                        c->failed[s] = 1;
                        return;
                    }
                    continue;
                }
            }
            const size_t byte_beg = c->iv_starts[c->iv_start[s]];
            const size_t byte_end = c->iv_ends[c->iv_end[s] - 1u];
            SlabBitReader<IsaTraits> reader(ws.slab_mem, c->src.data(), byte_beg, byte_end);

            int32_t  dc_pred[4]{0, 0, 0, 0};
            uint16_t restarts_left = c->scan->restart_interval;
            uint8_t  next_rst_idx  = static_cast<uint8_t>(c->iv_start[s] & 7u);
            bool     has_deferred  = false;

            const uint32_t my0 = c->my_start[s];
            const uint32_t my1 = c->my_end[s];

            const BatchKind batch_kind = classify_batch_kind(c->num_comp, c->y_hs, c->y_vs, c->scan);
            const bool is_planar = c->dst.format == PixelFormat::PlanarYCbCr8;
            const bool is_semi = is_semi_planar_fmt(c->dst.format);
            const bool is_multi = is_planar || is_semi;
            const bool enable_tiling = Dct == 8 && (batch_kind != BatchKind::None) &&
                                       (c->mcu_cols >= kTileThresholdMcuCols) && !is_multi;
            const bool direct_444    = Dct == 8 && IsaTraits::kSupportsDirect444 &&
                                       (batch_kind == BatchKind::Y444) && !is_multi &&
                                       (c->dst.format != PixelFormat::Gray8);
            const bool pass_tile_ctx = enable_tiling || direct_444;

            for (uint32_t my = my0; my < my1; ++my) {
                if (c->opt.is_cancelled()) {
                    c->failed[s] = 2;
                    return;
                }
                const uint32_t y_base  = my * c->y_strip_h;
                const uint32_t avail_h = (c->out_h > y_base) ? (c->out_h - y_base) : 0u;
                const uint32_t raw_h   = (avail_h < c->y_strip_h) ? avail_h : c->y_strip_h;
                const bool defer_top_seam     = (c->num_comp == 3u) && c->need_seam_halos && (s > 0) && (my == my0);
                const bool defer_bot_internal = (c->num_comp == 3u) && c->need_seam_halos && (my + 1u < my1);
                const bool defer_bot_seam     = (c->num_comp == 3u) && c->need_seam_halos && (my + 1u == my1) && (s + 1u < c->S);
                const uint32_t r_begin = defer_top_seam ? 1u : 0u;
                const uint32_t r_end   = (defer_bot_internal || defer_bot_seam) ? (c->y_strip_h - 1u) : raw_h;

                TileEmitCtx tile_ctx{
                    my, r_begin, r_end, y_base, has_deferred,
                    ws.y_prev_row, ws.y_strip, ws.c_cur, ws.c_prev_row,
                    c->dst.planes[0].data, c->dst_stride, c->y_strip_w,
                    c->num_comp, c->eff_h, c->eff_v, c->use_fancy, c->opt.use_non_temporal_stores,
                    c->cw, c->ch, c->out_w, c->c_strip_w, c->c_strip_h, c->dst.format,
                    c->mcu_cols, 0u, (enable_tiling && !direct_444) ? kTileStepMcus : 0u
                };

                ErrorCode row_err = ErrorCode::Ok;
                uint32_t  row_mcu = 0;
                uint16_t  row_comp = 0;
                if (!decode_mcu_row_batched<IsaTraits, CollectStats, Dct>(
                        reader, c->frame, c->scan, c->opt, c->comp_dc, c->ac_tables,
                        ws.mcu_blocks_buf, my, c->mcu_cols, c->num_comp, c->y_hs, c->y_vs,
                        c->y_strip_w, c->c_strip_w, batch_kind,
                        dc_pred, restarts_left, next_rst_idx, ws.warnings, ErrorPolicy::Strict,
                        ws.y_strip, ws.c_cur[1], ws.c_cur[2],
                        CollectStats ? &ws.stats : nullptr,
                        row_err, row_mcu, row_comp,
                        pass_tile_ctx ? &tile_ctx : nullptr)) {
                    c->failed[s] = 1;
                    return;
                }

                if (is_planar) {
                    emit_planar_mcu_row<IsaTraits>(my, ws.y_strip, c->y_strip_w, c->y_strip_h, ws.c_cur,
                                        c->c_strip_w, c->c_strip_h, c->dst, c->opt.use_non_temporal_stores);
                    continue;
                }
                if (is_semi) {
                    emit_nv12_mcu_row<IsaTraits>(my, ws.y_strip, c->y_strip_w, c->y_strip_h, ws.c_cur,
                                                 c->c_strip_w, c->num_comp, c->eff_h, c->eff_v,
                                                 c->dst, c->opt.use_non_temporal_stores);
                    continue;
                }
                flush_tile_tail<IsaTraits>(tile_ctx);
                has_deferred = false;

                if (c->num_comp == 1u) {
                    continue;
                }

                if (defer_top_seam) {
                    std::memcpy(c->halos.y_top[s], ws.y_strip, c->out_w);
                    std::memcpy(c->halos.cb_top[s], ws.c_cur[1], c->c_strip_w[1]);
                    std::memcpy(c->halos.cr_top[s], ws.c_cur[2], c->c_strip_w[2]);
                }

                if (defer_bot_internal) {
                    std::memcpy(ws.y_prev_row, ws.y_strip + static_cast<size_t>(c->y_strip_h - 1u) * c->y_strip_w, c->out_w);
                    for (uint8_t comp = 1; comp < 3; ++comp) {
                        std::memcpy(ws.c_prev_row[comp],
                                    ws.c_cur[comp] + static_cast<size_t>(c->c_strip_h[comp] - 1u) * c->c_strip_w[comp],
                                    c->c_strip_w[comp]);
                    }
                    has_deferred = true;
                } else if (defer_bot_seam) {
                    std::memcpy(c->halos.y_bot[s],
                                ws.y_strip + static_cast<size_t>(c->y_strip_h - 1u) * c->y_strip_w, c->out_w);
                    std::memcpy(c->halos.cb_bot[s],
                                ws.c_cur[1] + static_cast<size_t>(c->c_strip_h[1] - 1u) * c->c_strip_w[1], c->c_strip_w[1]);
                    std::memcpy(c->halos.cr_bot[s],
                                ws.c_cur[2] + static_cast<size_t>(c->c_strip_h[2] - 1u) * c->c_strip_w[2], c->c_strip_w[2]);
                }
            }

            if (!reader.finish_interval(c->opt.error_policy, ws.warnings)) {
                c->failed[s] = 1;
                return;
            }
        }
    };

    exec.parallel_for(S, run_stripes, &ctx);

    for (uint32_t s = 0; s < S; ++s) {
        if (stripe_failed[s] == 2) {
            out_res = {ErrorCode::Cancelled, frame.warnings};
            return true;
        }
    }
    for (uint32_t s = 0; s < S; ++s) {
        if (stripe_failed[s]) {
            return false;
        }
    }

    if (need_seam_halos) {
        stitch_fancy_seams<IsaTraits>(halos, S, stripe_my_end, y_strip_h, cw, out_w, dst, dst_stride, opt);
    }

    uint32_t warnings = frame.warnings;
    for (uint32_t s = 0; s < S; ++s) {
        warnings |= workers[s].warnings;
    }
    if (eoi_found) {
        if (after_marker < src.size()) {
            warnings |= static_cast<uint32_t>(WarningFlag::TrailingGarbage);
        }
    } else {
        check_trailing_eoi_from_offset(src, scan_end, warnings);
    }

    if constexpr (CollectStats) {
        for (uint32_t s = 0; s < S; ++s) {
            out_stats->blocks_total   += workers[s].stats.blocks_total;
            out_stats->blocks_dc_only += workers[s].stats.blocks_dc_only;
            out_stats->blocks_4x4     += workers[s].stats.blocks_4x4;
            out_stats->ac_lookups     += workers[s].stats.ac_lookups;
            out_stats->ac_pair_hits   += workers[s].stats.ac_pair_hits;
        }
    }

    out_res = DecodeResult{};
    out_res.actual_backend     = IsaTraits::kBackendId;
    out_res.code               = ErrorCode::Ok;
    out_res.warnings           = warnings;
    out_res.output.validity    = OutputValidity::CompleteFullFrame;
    out_res.output.valid_rows  = out_h;
    out_res.output.total_rows  = out_h;
    return true;
}

struct McuSkipSpec {
    const FastDcTable* dc[6]{};
    const FastAcTable* ac[6]{};
    uint8_t comp[6]{};
    uint8_t num_blocks = 0;
};

static inline McuSkipSpec make_mcu_skip_spec(BatchKind kind,
                                      const ScanDescription* scan,
                                      const FastDcTable* const comp_dc[4],
                                      const FastAcTable* const ac_tables[4]) noexcept {
    McuSkipSpec s{};
    if (kind == BatchKind::Y420) {
        s.num_blocks = 6u;
        const uint8_t yt  = scan->mcu_schedule[0].ac_table_id;
        const uint8_t cbt = scan->mcu_schedule[4].ac_table_id;
        const uint8_t crt = scan->mcu_schedule[5].ac_table_id;
        for (uint32_t b = 0; b < 4u; ++b) {
            s.dc[b] = comp_dc[0]; s.ac[b] = ac_tables[yt]; s.comp[b] = 0u;
        }
        s.dc[4] = comp_dc[1]; s.ac[4] = ac_tables[cbt]; s.comp[4] = 1u;
        s.dc[5] = comp_dc[2]; s.ac[5] = ac_tables[crt]; s.comp[5] = 2u;
    } else if (kind == BatchKind::Y422) {
        s.num_blocks = 4u;
        const uint8_t yt  = scan->mcu_schedule[0].ac_table_id;
        const uint8_t cbt = scan->mcu_schedule[2].ac_table_id;
        const uint8_t crt = scan->mcu_schedule[3].ac_table_id;
        for (uint32_t b = 0; b < 2u; ++b) {
            s.dc[b] = comp_dc[0]; s.ac[b] = ac_tables[yt]; s.comp[b] = 0u;
        }
        s.dc[2] = comp_dc[1]; s.ac[2] = ac_tables[cbt]; s.comp[2] = 1u;
        s.dc[3] = comp_dc[2]; s.ac[3] = ac_tables[crt]; s.comp[3] = 2u;
    } else if (kind == BatchKind::Y444) {
        s.num_blocks = 3u;
        for (uint32_t b = 0; b < 3u; ++b) {
            s.dc[b] = comp_dc[b];
            s.ac[b] = ac_tables[scan->mcu_schedule[b].ac_table_id];
            s.comp[b] = static_cast<uint8_t>(b);
        }
    } else if (kind == BatchKind::Gray) {
        s.num_blocks = 1u;
        s.dc[0] = comp_dc[0];
        s.ac[0] = ac_tables[scan->mcu_schedule[0].ac_table_id];
        s.comp[0] = 0u;
    }
    return s;
}

template <typename IsaTraits>
LJ_FORCE_INLINE bool skip_one_mcu_at(const uint8_t* u_buf,
                                     size_t u_len,
                                     uint64_t& bit_pos,
                                     const McuSkipSpec& spec,
                                     int32_t dc_delta[3],
                                     ErrorPolicy policy) noexcept {
    const size_t byte_off = static_cast<size_t>(bit_pos >> 3);
    const size_t fast_margin = static_cast<size_t>(spec.num_blocks) * SlabBitReader<IsaTraits>::kFastThreshold + 16u;
    if (u_len > byte_off && (u_len - byte_off) >= fast_margin) [[likely]] {
        const uint8_t* ptr = u_buf + byte_off;
        uint32_t bc = static_cast<uint32_t>(bit_pos & 7u);
        uint64_t bb = ::litejpeg::detail::load_u64_be(ptr) << bc;
        for (uint8_t b = 0; b < spec.num_blocks; ++b) {
            int32_t diff = 0;
            if (!SlabBitReader<IsaTraits>::skip_block_dc_fast_regs(
                    ptr, bb, bc, *spec.dc[b], *spec.ac[b], diff, policy)) [[unlikely]] {
                return false;
            }
            dc_delta[spec.comp[b]] += diff;
        }
        SlabBitReader<IsaTraits>::refill_bits_regs(ptr, bb, bc);
        bit_pos = static_cast<uint64_t>(ptr - u_buf) * 8ULL + static_cast<uint64_t>(bc);
        return true;
    }
    uint64_t cur = bit_pos;
    for (uint8_t b = 0; b < spec.num_blocks; ++b) {
        int32_t diff = 0;
        if (!SlabBitReader<IsaTraits>::skip_block_dc_checked(
                u_buf, u_len, cur, *spec.dc[b], *spec.ac[b], diff, policy)) [[unlikely]] {
            return false;
        }
        dc_delta[spec.comp[b]] += diff;
    }
    bit_pos = cur;
    return true;
}

template <typename IsaTraits>
bool find_sync_point(const uint8_t* u_buf,
                     size_t u_len,
                     uint64_t cut_bit,
                     uint64_t limit_bit,
                     const McuSkipSpec& spec,
                     ErrorPolicy policy,
                     uint64_t& out_sync_bit) noexcept {
    uint64_t posA = cut_bit;
    uint64_t posB = cut_bit + 257ULL;
    if (posB >= limit_bit) return false;

    uint32_t validA = 0u;
    uint32_t validB = 0u;
    constexpr uint32_t kMaxSteps = 1024u;

    for (uint32_t step = 0u; step < kMaxSteps && posA < limit_bit && posB < limit_bit; ++step) {
        if (posA == posB) {
            if (validA >= 2u && validB >= 2u) {
                out_sync_bit = posA;
                return true;
            }
            posB += 137ULL;
            validB = 0u;
            continue;
        }
        if (posA < posB) {
            uint64_t next = posA;
            int32_t dummy[3]{0, 0, 0};
            if (skip_one_mcu_at<IsaTraits>(u_buf, u_len, next, spec, dummy, policy)) {
                posA = next;
                ++validA;
            } else {
                ++posA;
                validA = 0u;
            }
        } else {
            uint64_t next = posB;
            int32_t dummy[3]{0, 0, 0};
            if (skip_one_mcu_at<IsaTraits>(u_buf, u_len, next, spec, dummy, policy)) {
                posB = next;
                ++validB;
            } else {
                ++posB;
                validB = 0u;
            }
        }
    }
    return false;
}

struct SpeculativeEntropy {
    const uint8_t* data;
    size_t size;
    const uint64_t* cuts;
    uint32_t stripes;
    const McuSkipSpec& spec;
    BatchKind kind;
    ErrorPolicy policy;
};

struct CoeffSegment {
    uint32_t abs_mcu, count;
    int16_t* blocks;
    const BlockSparsity* sp;
    int32_t base_dc[3];
};

struct StitchedCoefficients {
    // At most one accepted suffix per chunk, separated by contiguous runs of gap MCUs.
    CoeffSegment segs[2u * kMaxEntropySlices + 1u];
    uint32_t count = 0;
    uint32_t warnings = 0;
};

#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4324) // Keep parallel decode chunks on separate cache lines.
#endif
struct alignas(64) DecodedChunk {
    int16_t* blocks;
    BlockSparsity* sp;
    uint64_t head_bits[16];
    int32_t head_dc[16][3];
    uint32_t head_cnt, mcu_count;
    uint64_t end_bit;
    int32_t dc_delta[3];
    bool hit_error;
};
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

template <typename IsaTraits>
inline uint32_t decode_speculative_batch(SlabBitReader<IsaTraits>& reader, const SpeculativeEntropy& in,
                                         int32_t* dc, int16_t* blocks, BlockSparsity* sp,
                                         uint32_t n, ErrorCode& ec) noexcept {
    const auto& t = in.spec;
    if (in.kind == BatchKind::Gray) {
        return reader.template decode_gray_batch_fast<false>(*t.dc[0], *t.ac[0], dc[0],
            blocks, sp, n, in.policy, nullptr, ec);
    }
    const uint32_t cb = t.num_blocks - 2u;
    const uint32_t cr = cb + 1u;
    uint16_t error_comp = 0;
    if (in.kind == BatchKind::Y420) {
        return reader.template decode_420_batch_fast<false>(*t.dc[0], *t.ac[0], *t.dc[cb], *t.ac[cb],
            *t.dc[cr], *t.ac[cr], dc, blocks, sp, n, in.policy, nullptr, ec, error_comp);
    }
    if (in.kind == BatchKind::Y422) {
        return reader.template decode_422_batch_fast<false>(*t.dc[0], *t.ac[0], *t.dc[cb], *t.ac[cb],
            *t.dc[cr], *t.ac[cr], dc, blocks, sp, n, in.policy, nullptr, ec, error_comp);
    }
    return reader.template decode_444_batch_fast<false>(*t.dc[0], *t.ac[0], *t.dc[cb], *t.ac[cb],
        *t.dc[cr], *t.ac[cr], dc, blocks, sp, n, in.policy, nullptr, ec, error_comp);
}

template <typename IsaTraits>
LJ_NOINLINE void decode_speculative_chunk(const SpeculativeEntropy& in, uint32_t s,
                                          uint32_t cap, DecodedChunk& chunk) noexcept {
    const uint64_t stop = in.cuts[s + 1u];
    uint64_t pos = in.cuts[s];
    if (s != 0u && !find_sync_point<IsaTraits>(in.data, in.size, pos,
            (std::min<uint64_t>)(pos + 131072u, stop - 1024u), in.spec, in.policy, pos)) {
        chunk.hit_error = true;
        return;
    }

    auto reader = SlabBitReader<IsaTraits>::from_preunstuffed(in.data, in.size, pos);
    int32_t dc[4]{};
    const auto& spec = in.spec;
    while (pos < stop) {
        // The last seven bits may be pad or a short final MCU. Stitch knows the
        // absolute count and decodes any such MCU before checking the actual padding.
        if (s + 1u == in.stripes && stop - pos <= 7u) break;
        const uint32_t rel = chunk.mcu_count;
        if (rel == cap) {
            chunk.hit_error = true;
            break;
        }
        const size_t off = static_cast<size_t>(rel) * spec.num_blocks;
        int16_t* blocks = chunk.blocks + off * 64u;
        BlockSparsity* sp = chunk.sp + off;
        uint32_t done = 0;
        ErrorCode ec = ErrorCode::Ok;
        if (rel < 16u) {
            chunk.head_bits[rel] = pos;
            std::copy_n(dc, 3u, chunk.head_dc[rel]);
        } else if (stop - pos > 4096u && cap - rel >= 16u) {
            done = decode_speculative_batch(reader, in, dc, blocks, sp, 4u, ec);
        }
        if (done == 0u && ec == ErrorCode::Ok) {
            ec = reader.decode_preunstuffed_mcu(spec.dc, spec.ac, spec.comp, spec.num_blocks,
                                                dc, blocks, sp, in.policy);
            done = 1u;
        }
        if (ec != ErrorCode::Ok) {
            chunk.hit_error = true;
            break;
        }
        chunk.mcu_count += done;
        pos = reader.current_bit_offset(in.data);
    }
    chunk.head_cnt = (std::min)(chunk.mcu_count, 16u);
    chunk.end_bit = pos;
    std::copy_n(dc, 3u, chunk.dc_delta);
}

constexpr size_t kSpecCoeffBudget = 16u << 20;

template <typename IsaTraits>
LJ_NOINLINE bool try_decode_speculative_1pass(const SpeculativeEntropy& in, uint32_t total_mcus,
                                              uint32_t chunk_mcu_cap, LeasedArena& arena, IExecutor& exec,
                                              StitchedCoefficients& out) noexcept {
    const auto& spec = in.spec;
    const size_t chunk_blocks = static_cast<size_t>(chunk_mcu_cap) * spec.num_blocks;
    // A private cache line after each chunk accommodates the fast decoder's dummy store.
    const size_t stride = chunk_blocks * 64u + 32u;
    const size_t elements = stride * in.stripes;
    if (elements > kSpecCoeffBudget / sizeof(int16_t)) return false;
    auto* coeff = arena.alloc_array<int16_t>(elements, 64);
    auto* sparse = arena.alloc_array<BlockSparsity>(chunk_blocks * in.stripes, 64);
    auto* chunks = arena.alloc_array<DecodedChunk>(in.stripes, 64);
    if (!coeff || !sparse || !chunks) return false;
    parallel_for_slices(exec, in.stripes, [&](uint32_t s) noexcept {
        auto* chunk = new (&chunks[s]) DecodedChunk{};
        chunk->blocks = coeff + s * stride;
        chunk->sp = sparse + s * chunk_blocks;
        decode_speculative_chunk<IsaTraits>(in, s, chunk_mcu_cap, *chunk);
    });

    const auto& first = chunks[0];
    if (first.hit_error || first.mcu_count == 0u || first.mcu_count > total_mcus) return false;
    out.segs[out.count++] = {0u, first.mcu_count, first.blocks, first.sp, {}};
    uint64_t gt_bit = first.end_bit;
    uint32_t gt_mcu = first.mcu_count;
    int32_t gt_dc[3];
    std::copy_n(first.dc_delta, 3u, gt_dc);

    const size_t available = kSpecCoeffBudget / sizeof(int16_t) - elements;
    const uint32_t gap_cap = static_cast<uint32_t>((std::min<size_t>)(
        (std::min)(8192u, total_mcus - gt_mcu),
        available == 0u ? 0u : (available - 1u) / (spec.num_blocks * 64u)));
    const size_t gap_nblocks = static_cast<size_t>(gap_cap) * spec.num_blocks;
    int16_t* gap_blocks = nullptr;
    BlockSparsity* gap_sp = nullptr;
    uint32_t gap_used = 0;
    bool gap_open = false;
    auto decode_gap_mcu = [&]() noexcept {
        if (gap_used == gap_cap || gt_mcu == total_mcus) return false;
        if (!gap_blocks) {
            gap_blocks = arena.alloc_array<int16_t>(gap_nblocks * 64u + 1u, 64);
            gap_sp = arena.alloc_array<BlockSparsity>(gap_nblocks, 64);
            if (!gap_blocks || !gap_sp) return false;
        }
        const size_t off = static_cast<size_t>(gap_used) * spec.num_blocks;
        auto* blocks = gap_blocks + off * 64u;
        auto* sp = gap_sp + off;
        auto reader = SlabBitReader<IsaTraits>::from_preunstuffed(in.data, in.size, gt_bit);
        if (reader.decode_preunstuffed_mcu(spec.dc, spec.ac, spec.comp, spec.num_blocks,
                                           gt_dc, blocks, sp, in.policy) != ErrorCode::Ok) return false;
        if (!gap_open) {
            out.segs[out.count++] = {gt_mcu, 0u, blocks, sp, {}};
            gap_open = true;
        }
        ++out.segs[out.count - 1u].count;
        ++gap_used;
        ++gt_mcu;
        gt_bit = reader.current_bit_offset(in.data);
        return true;
    };

    uint32_t misses = 0;
    for (uint32_t s = 1u; s < in.stripes && gt_mcu < total_mcus; ++s) {
        const auto& chunk = chunks[s];
        uint32_t h = 0;
        if (!chunk.hit_error) {
            // head_bits[0] is the sync point. Compare only absolute MCU boundaries
            // reached from the preceding accepted segment, including after an overshoot.
            for (; h < chunk.head_cnt; ++h) {
                while (gt_bit < chunk.head_bits[h] && gt_mcu < total_mcus) {
                    if (!decode_gap_mcu()) return false;
                }
                if (gt_bit == chunk.head_bits[h]) break;
            }
        }
        if (!chunk.hit_error && h < chunk.head_cnt && chunk.mcu_count - h <= total_mcus - gt_mcu) {
            const size_t off = static_cast<size_t>(h) * spec.num_blocks;
            CoeffSegment& seg = out.segs[out.count++];
            seg = {gt_mcu, chunk.mcu_count - h, chunk.blocks + off * 64u, chunk.sp + off, {}};
            for (uint32_t c = 0; c < 3u; ++c) {
                seg.base_dc[c] = gt_dc[c] - chunk.head_dc[h][c];
                gt_dc[c] = seg.base_dc[c] + chunk.dc_delta[c];
                if (gt_dc[c] < -32768 || gt_dc[c] > 32767) return false;
            }
            gt_mcu += seg.count;
            gt_bit = chunk.end_bit;
            gap_open = false;
        } else {
            if (++misses > in.stripes / 4u) return false;
            while (gt_bit < in.cuts[s + 1u] && gt_mcu < total_mcus) {
                if (!decode_gap_mcu()) return false;
            }
        }
    }
    while (gt_mcu < total_mcus) {
        if (!decode_gap_mcu()) return false;
    }
    auto tail = SlabBitReader<IsaTraits>::from_preunstuffed(in.data, in.size, gt_bit);
    tail.align_and_check_pad(out.warnings);
    return gt_mcu == total_mcus && tail.current_bit_offset(in.data) <= in.cuts[in.stripes];
}

template <typename IsaTraits>
inline bool render_coefficient_row(const StitchedCoefficients& plan, uint32_t& seg_index,
                                   const McuSkipSpec& spec, BatchKind kind, const ParsedFrame& frame,
                                   WorkerStrip& ws, TileEmitCtx& tile) noexcept {
    const uint32_t first = tile.my * tile.mcu_cols;
    const auto& q = frame.comp_latched_q;
    for (uint32_t mx = 0; mx < tile.mcu_cols;) {
        const uint32_t abs = first + mx;
        while (seg_index < plan.count && abs >= plan.segs[seg_index].abs_mcu + plan.segs[seg_index].count) {
            ++seg_index;
        }
        if (seg_index == plan.count) return false;
        const auto& seg = plan.segs[seg_index];
        if (abs < seg.abs_mcu) return false;
        const uint32_t rel = abs - seg.abs_mcu;
        const uint32_t n = (std::min)({seg.count - rel, tile.mcu_cols - mx, 64u});
        const size_t off = static_cast<size_t>(rel) * spec.num_blocks;
        int16_t* blocks = seg.blocks + off * 64u;
        const BlockSparsity* sp = seg.sp + off;
        // Segments are appended at the running absolute MCU count. Row stripes own
        // disjoint subranges, so only this worker can patch these DC coefficients.
        if (seg.base_dc[0] || seg.base_dc[1] || seg.base_dc[2]) {
            int16_t* block = blocks;
            for (uint32_t m = 0; m < n; ++m) {
                for (uint8_t b = 0; b < spec.num_blocks; ++b, block += 64u) {
                    const int32_t dc = block[0] + seg.base_dc[spec.comp[b]];
                    if (dc < -32768 || dc > 32767) return false;
                    block[0] = static_cast<int16_t>(dc);
                }
            }
        }

        const size_t x = static_cast<size_t>(mx) * 8u;
        if (kind == BatchKind::Gray) {
            IsaTraits::idct_gray_batch(blocks, sp, q[0], ws.y_strip + x, tile.y_strip_w, n);
        } else {
            int8_t* cb = ws.c_cur[1] + x;
            int8_t* cr = ws.c_cur[2] + x;
            const uint32_t cw = tile.c_strip_w[1];
            if (kind == BatchKind::Y420) {
                IsaTraits::idct_420_batch(blocks, sp, q[0], q[1], q[2],
                                          ws.y_strip + x * 2u, cb, cr, tile.y_strip_w, cw, n);
            } else if (kind == BatchKind::Y422) {
                IsaTraits::idct_422_batch(blocks, sp, q[0], q[1], q[2],
                                          ws.y_strip + x * 2u, cb, cr, tile.y_strip_w, cw, n);
            } else {
                IsaTraits::idct_444_batch(blocks, sp, q[0], q[1], q[2],
                                          ws.y_strip + x, cb, cr, tile.y_strip_w, cw, n);
            }
        }
        mx += n;
        check_emit_tile<IsaTraits>(&tile, mx);
    }
    return true;
}

struct StripeCheckpoint {
    uint64_t bit;
    int32_t dc[3];
    uint32_t skip;
};

#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4324) // Keep parallel scan results on separate cache lines.
#endif
struct alignas(64) ChunkScanResult {
    bool     synced    = false;
    bool     hit_error = false;
    uint64_t sync_bit  = 0;
    uint64_t end_bit   = 0;
    uint32_t mcu_count = 0;
    int32_t  dc_delta[3]{0, 0, 0};
    uint32_t cp_count  = 0;
    uint32_t head_cnt  = 0;
    uint64_t head_bits[16]{};
    int32_t  head_dc[16][3]{};
};
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

template <typename IsaTraits>
LJ_NOINLINE bool make_speculative_checkpoints(const SpeculativeEntropy& in, uint32_t total_mcus,
                                              uint32_t mcu_cols, uint32_t mcu_rows, LeasedArena& arena,
                                              IExecutor& exec, StripeCheckpoint* checkpoints) noexcept {
    const uint8_t* u_buf = in.data;
    const size_t u_len = in.size;
    const uint64_t* cut_bit = in.cuts;
    const uint32_t S = in.stripes;
    const auto& spec = in.spec;
    const ErrorPolicy policy = in.policy;
    struct ChunkCp {
        uint32_t rel_mcu = 0;
        uint32_t pad     = 0;
        uint64_t bit_pos = 0;
        int32_t  dc_acc[3]{};
    };

    uint32_t cp_stride = 64u;
    while (static_cast<uint64_t>(S) * (total_mcus / cp_stride + 4u) * sizeof(ChunkCp) > (2ULL * 1024ULL * 1024ULL)) {
        cp_stride <<= 1u;
    }
    const uint32_t cp_mask       = cp_stride - 1u;
    const uint32_t per_chunk_cap = total_mcus / cp_stride + 4u;

    ChunkCp*         chunk_cps = arena.alloc_array<ChunkCp>(static_cast<size_t>(S) * per_chunk_cap, 64);
    ChunkScanResult* chunks    = arena.alloc_array<ChunkScanResult>(S, 64);
    if (!chunk_cps || !chunks) return false;
    for (uint32_t s = 0; s < S; ++s) {
        new (&chunks[s]) ChunkScanResult{};
    }

    struct Pass1Ctx {
        const uint8_t*   u_buf;
        size_t           u_len;
        const uint64_t*  cut_bit;
        uint32_t         S;
        McuSkipSpec      spec;
        ErrorPolicy      policy;
        uint32_t         cp_mask;
        uint32_t         per_chunk_cap;
        ChunkCp*         chunk_cps;
        ChunkScanResult* chunks;
    } p1_ctx{
        u_buf, u_len, cut_bit, S, spec, policy, cp_mask, per_chunk_cap, chunk_cps, chunks
    };

    auto run_pass1 = [](void* p, uint32_t begin, uint32_t end, uint32_t /*worker_idx*/) noexcept {
        const auto* ctx = static_cast<const Pass1Ctx*>(p);
        const ptrdiff_t fast_margin = static_cast<ptrdiff_t>(
            static_cast<size_t>(ctx->spec.num_blocks) * SlabBitReader<IsaTraits>::kFastThreshold + 16u);

        for (uint32_t s = begin; s < end; ++s) {
            ChunkScanResult& cr = ctx->chunks[s];
            uint64_t start_bit = ctx->cut_bit[s];
            if (s == 0u) {
                cr.synced = true;
                cr.sync_bit = 0ULL;
            } else {
                const uint64_t max_lim = (ctx->cut_bit[s + 1u] > 1024ULL) ? (ctx->cut_bit[s + 1u] - 1024ULL) : ctx->cut_bit[s + 1u];
                const uint64_t lim     = ((ctx->cut_bit[s] + 131072ULL) < max_lim) ? (ctx->cut_bit[s] + 131072ULL) : max_lim;
                if (!find_sync_point<IsaTraits>(ctx->u_buf, ctx->u_len, ctx->cut_bit[s], lim,
                                                ctx->spec, ctx->policy, start_bit)) {
                    cr.synced = false;
                    cr.hit_error = true;
                    continue;
                }
                cr.synced = true;
                cr.sync_bit = start_bit;
            }

            const uint64_t stop_bit = ctx->cut_bit[s + 1u];
            const uint8_t* ptr      = ctx->u_buf + static_cast<size_t>(start_bit >> 3);
            const uint8_t* end_p    = ctx->u_buf + ctx->u_len;

            uint32_t bc = static_cast<uint32_t>(start_bit & 7u);
            uint64_t bb = (ptr < end_p) ? (::litejpeg::detail::load_u64_be(ptr) << bc) : 0ULL;

            int32_t  dc_acc[3]{0, 0, 0};
            uint32_t rel_mcu = 0u;
            ChunkCp* my_cps = ctx->chunk_cps + static_cast<size_t>(s) * ctx->per_chunk_cap;
            uint32_t cp_cnt = 0u;

            for (;;) {
                const uint64_t pos = static_cast<uint64_t>(ptr - ctx->u_buf) * 8ULL + static_cast<uint64_t>(bc);
                if (pos >= stop_bit) {
                    cr.end_bit = pos;
                    break;
                }
                if (rel_mcu < 16u) {
                    cr.head_bits[rel_mcu] = pos;
                    cr.head_dc[rel_mcu][0] = dc_acc[0];
                    cr.head_dc[rel_mcu][1] = dc_acc[1];
                    cr.head_dc[rel_mcu][2] = dc_acc[2];
                    cr.head_cnt = rel_mcu + 1u;
                }
                if ((rel_mcu & ctx->cp_mask) == 0u && cp_cnt < ctx->per_chunk_cap) {
                    my_cps[cp_cnt++] = ChunkCp{ rel_mcu, 0u, pos, { dc_acc[0], dc_acc[1], dc_acc[2] } };
                }

                if ((end_p - ptr) >= fast_margin) [[likely]] {
                    bool ok = true;
                    for (uint8_t b = 0; b < ctx->spec.num_blocks; ++b) {
                        int32_t diff = 0;
                        if (!SlabBitReader<IsaTraits>::skip_block_dc_fast_regs(
                                ptr, bb, bc, *ctx->spec.dc[b], *ctx->spec.ac[b], diff, ctx->policy)) [[unlikely]] {
                            ok = false;
                            break;
                        }
                        dc_acc[ctx->spec.comp[b]] += diff;
                    }
                    if (!ok) [[unlikely]] {
                        cr.hit_error = true;
                        cr.end_bit = pos;
                        break;
                    }
                    SlabBitReader<IsaTraits>::refill_bits_regs(ptr, bb, bc);
                    ++rel_mcu;
                } else {
                    uint64_t cur = pos;
                    bool ok = true;
                    for (uint8_t b = 0; b < ctx->spec.num_blocks; ++b) {
                        int32_t diff = 0;
                        if (!SlabBitReader<IsaTraits>::skip_block_dc_checked(
                                ctx->u_buf, ctx->u_len, cur, *ctx->spec.dc[b], *ctx->spec.ac[b], diff, ctx->policy)) [[unlikely]] {
                            ok = false;
                            break;
                        }
                        dc_acc[ctx->spec.comp[b]] += diff;
                    }
                    if (!ok) {
                        // In the final chunk at EOF, bit padding can trigger cleanly at the very end; preserve prior checkpoints.
                        if (s + 1u < ctx->S) cr.hit_error = true;
                        cr.end_bit = pos;
                        break;
                    }
                    const size_t byte_next = static_cast<size_t>(cur >> 3);
                    ptr = (byte_next < ctx->u_len) ? (ctx->u_buf + byte_next) : end_p;
                    bc  = (byte_next < ctx->u_len) ? static_cast<uint32_t>(cur & 7u) : 0u;
                    bb  = (ptr < end_p) ? (::litejpeg::detail::load_u64_be(ptr) << bc) : 0ULL;
                    ++rel_mcu;
                }
            }

            cr.mcu_count   = rel_mcu;
            cr.dc_delta[0] = dc_acc[0];
            cr.dc_delta[1] = dc_acc[1];
            cr.dc_delta[2] = dc_acc[2];
            cr.cp_count    = cp_cnt;
        }
    };

    exec.parallel_for(S, run_pass1, &p1_ctx);

    if (chunks[0].hit_error) {
        return false;
    }

    struct MergedCp {
        uint32_t abs_mcu = 0;
        uint32_t pad     = 0;
        uint64_t bit_pos = 0;
        int32_t  dc_pred[3]{};
    };

    const uint32_t merged_cap = per_chunk_cap + 2u * S + 64u;
    MergedCp* merged_cps = arena.alloc_array<MergedCp>(merged_cap, 64);
    if (!merged_cps) return false;
    uint32_t merged_cnt = 0u;

    auto push_merged = [&](uint32_t abs_mcu, uint64_t bit_pos, const int32_t dc[3]) noexcept -> bool {
        if (merged_cnt >= merged_cap) return false;
        if (merged_cnt > 0u && merged_cps[merged_cnt - 1u].abs_mcu >= abs_mcu) {
            return true;
        }
        merged_cps[merged_cnt++] = MergedCp{ abs_mcu, 0u, bit_pos, { dc[0], dc[1], dc[2] } };
        return true;
    };

    for (uint32_t c = 0; c < chunks[0].cp_count; ++c) {
        const ChunkCp& cp = chunk_cps[c];
        if (!push_merged(cp.rel_mcu, cp.bit_pos, cp.dc_acc)) return false;
    }

    uint64_t gt_bit = chunks[0].end_bit;
    uint32_t gt_mcu = chunks[0].mcu_count;
    int32_t  gt_dc[3]{ chunks[0].dc_delta[0], chunks[0].dc_delta[1], chunks[0].dc_delta[2] };

    const uint32_t last_stripe_start_row = ((S - 1u) * mcu_rows) / S;
    const uint32_t last_stripe_start_mcu = last_stripe_start_row * mcu_cols;
    uint32_t miss_count = 0u;

    for (uint32_t s = 1u; s < S; ++s) {
        if (gt_mcu >= last_stripe_start_mcu) break;

        const ChunkScanResult& ch_r = chunks[s];
        const ChunkCp* my_cps = chunk_cps + static_cast<size_t>(s) * per_chunk_cap;
        const uint64_t next_cut_bit = cut_bit[s + 1u];
        bool stitched = false;

        if (ch_r.synced && !ch_r.hit_error) {
            while (gt_bit < ch_r.sync_bit && gt_mcu < total_mcus) {
                if ((gt_mcu & cp_mask) == 0u) {
                    if (!push_merged(gt_mcu, gt_bit, gt_dc)) return false;
                }
                if (!skip_one_mcu_at<IsaTraits>(u_buf, u_len, gt_bit, spec, gt_dc, policy)) {
                    return false;
                }
                ++gt_mcu;
            }
            if (gt_bit == ch_r.sync_bit) {
                for (uint32_t c = 0; c < ch_r.cp_count; ++c) {
                    const ChunkCp& cp = my_cps[c];
                    const int32_t dc_sum[3]{ gt_dc[0] + cp.dc_acc[0], gt_dc[1] + cp.dc_acc[1], gt_dc[2] + cp.dc_acc[2] };
                    if (!push_merged(gt_mcu + cp.rel_mcu, cp.bit_pos, dc_sum)) return false;
                }
                gt_bit   = ch_r.end_bit;
                gt_mcu  += ch_r.mcu_count;
                gt_dc[0] += ch_r.dc_delta[0];
                gt_dc[1] += ch_r.dc_delta[1];
                gt_dc[2] += ch_r.dc_delta[2];
                stitched = true;
            } else if (ch_r.head_cnt > 1u && gt_bit <= ch_r.head_bits[ch_r.head_cnt - 1u]) {
                uint32_t h = 1u;
                while (h < ch_r.head_cnt && gt_bit > ch_r.head_bits[h]) ++h;
                while (h < ch_r.head_cnt && gt_bit < ch_r.head_bits[h] && gt_mcu < total_mcus) {
                    if ((gt_mcu & cp_mask) == 0u) {
                        if (!push_merged(gt_mcu, gt_bit, gt_dc)) return false;
                    }
                    if (!skip_one_mcu_at<IsaTraits>(u_buf, u_len, gt_bit, spec, gt_dc, policy)) {
                        return false;
                    }
                    ++gt_mcu;
                    while (h < ch_r.head_cnt && gt_bit > ch_r.head_bits[h]) ++h;
                }
                if (h < ch_r.head_cnt && gt_bit == ch_r.head_bits[h]) {
                    if (!push_merged(gt_mcu, gt_bit, gt_dc)) return false;
                    const int32_t base_dc[3]{
                        gt_dc[0] - ch_r.head_dc[h][0],
                        gt_dc[1] - ch_r.head_dc[h][1],
                        gt_dc[2] - ch_r.head_dc[h][2]
                    };
                    const uint32_t base_mcu = gt_mcu - h;
                    for (uint32_t c = 0; c < ch_r.cp_count; ++c) {
                        const ChunkCp& cp = my_cps[c];
                        if (cp.rel_mcu < h) continue;
                        const int32_t dc_sum[3]{ base_dc[0] + cp.dc_acc[0], base_dc[1] + cp.dc_acc[1], base_dc[2] + cp.dc_acc[2] };
                        if (!push_merged(base_mcu + cp.rel_mcu, cp.bit_pos, dc_sum)) return false;
                    }
                    gt_bit   = ch_r.end_bit;
                    gt_mcu   = base_mcu + ch_r.mcu_count;
                    gt_dc[0] = base_dc[0] + ch_r.dc_delta[0];
                    gt_dc[1] = base_dc[1] + ch_r.dc_delta[1];
                    gt_dc[2] = base_dc[2] + ch_r.dc_delta[2];
                    stitched = true;
                }
            }
        }

        if (!stitched) {
            ++miss_count;
            if (miss_count > (S / 2u)) {
                return false;
            }
            const uint32_t scan_lim_mcu = (gt_mcu < last_stripe_start_mcu) ? last_stripe_start_mcu : total_mcus;
            while (gt_bit < next_cut_bit && gt_mcu < scan_lim_mcu) {
                if ((gt_mcu & cp_mask) == 0u) {
                    if (!push_merged(gt_mcu, gt_bit, gt_dc)) return false;
                }
                if (!skip_one_mcu_at<IsaTraits>(u_buf, u_len, gt_bit, spec, gt_dc, policy)) {
                    return false;
                }
                ++gt_mcu;
            }
        }
    }

    if (merged_cnt == 0u) {
        return false;
    }

    for (uint32_t s = 0; s < S; ++s) {
        const uint32_t target_mcu = ((s * mcu_rows) / S) * mcu_cols;
        uint32_t lo = 0u;
        uint32_t hi = merged_cnt;
        while (lo + 1u < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            if (merged_cps[mid].abs_mcu <= target_mcu) lo = mid;
            else hi = mid;
        }
        const MergedCp& cp = merged_cps[lo];
        if (cp.abs_mcu > target_mcu || (target_mcu - cp.abs_mcu) > 4096u) {
            return false;
        }
        checkpoints[s].bit = cp.bit_pos;
        std::copy_n(cp.dc_pred, 3u, checkpoints[s].dc);
        checkpoints[s].skip = target_mcu - cp.abs_mcu;
    }
    return true;
}

template <typename IsaTraits, bool CollectStats, bool Buffered, unsigned Dct>
LJ_NOINLINE bool render_speculative_stripes(const SpeculativeEntropy& in, const StripeCheckpoint* checkpoints,
                                            const StitchedCoefficients* buffered, const ParsedFrame& frame,
                                            const ScanDescription* scan, const DecodeOptions& opt, LeasedArena& arena,
                                            IExecutor& exec, const FastDcTable* const comp_dc[4],
                                            const FastAcTable* const ac_tables[4], HostSurface& dst, size_t dst_stride,
                                            EntropyStats* out_stats, uint32_t entropy_warnings, DecodeResult& out_res) noexcept {
    const uint32_t S = in.stripes;
    const uint32_t mcu_cols = scan->mcu_cols;
    const uint32_t mcu_rows = scan->mcu_rows;
    const uint8_t num_comp = frame.info.num_components;
    const uint8_t y_hs = frame.info.components[0].h_samp;
    const uint8_t y_vs = frame.info.components[0].v_samp;
    uint32_t* stripe_my_start  = arena.alloc_array<uint32_t>(S, 64);
    uint32_t* stripe_my_end    = arena.alloc_array<uint32_t>(S, 64);
    uint8_t*  stripe_failed    = arena.alloc_array<uint8_t>(S, 64);
    WorkerStrip* workers       = arena.alloc_array<WorkerStrip>(S, 64);
    if (!stripe_my_start || !stripe_my_end || !stripe_failed || !workers) {
        return false;
    }

    const uint32_t out_w = frame.info.scaled_width;
    const uint32_t out_h = frame.info.scaled_height;
    const auto [y_strip_w, y_strip_h, c_strip_w, c_strip_h, cw, ch, eff_h, eff_v, use_fancy] =
        streaming_geometry(frame.info, opt, dst.format);
    const bool need_seam_halos = eff_h == 2 && eff_v == 2 && use_fancy;

    for (uint32_t s = 0; s < S; ++s) {
        stripe_my_start[s] = (s * mcu_rows) / S;
        stripe_my_end[s]   = ((s + 1u) * mcu_rows) / S;
        stripe_failed[s]   = 0u;

        WorkerStrip& ws = workers[s];
        ws = WorkerStrip{};
        if constexpr (!Buffered) {
            ws.mcu_blocks_buf = arena.alloc_array<int16_t>(kStreamingMcuCoefficients, 64);
            if (!ws.mcu_blocks_buf) return false;
        }
        ws.y_strip        = arena.alloc_array<uint8_t>(static_cast<size_t>(y_strip_w) * y_strip_h + 64u, 64);
        if (!ws.y_strip) return false;
        if (num_comp == 3u) {
            if (eff_v == 2u && use_fancy) {
                ws.y_prev_row = arena.alloc_array<uint8_t>(static_cast<size_t>(y_strip_w) + 64u, 64);
                if (!ws.y_prev_row) return false;
            }
            for (uint8_t c = 1; c < 3; ++c) {
                const size_t c_sz = static_cast<size_t>(c_strip_w[c]) * c_strip_h[c] + 64u;
                ws.c_cur[c]      = arena.alloc_array<int8_t>(c_sz, 64);
                if (!ws.c_cur[c]) return false;
                if (need_seam_halos) {
                    ws.c_prev_row[c] = arena.alloc_array<int8_t>(c_strip_w[c] + 64u, 64);
                    if (!ws.c_prev_row[c]) return false;
                }
            }
        }
    }

    SeamHalos halos{};
    if (need_seam_halos) {
        if (!alloc_seam_halos(arena, S, out_w, c_strip_w[1], halos)) {
            return false;
        }
    }

    struct SpecPass2Ctx {
        const uint8_t* u_buf;
        size_t u_len;
        const ParsedFrame& frame;
        const ScanDescription* scan;
        const DecodeOptions& opt;
        const FastDcTable* const* comp_dc;
        const FastAcTable* const* ac_tables;
        McuSkipSpec spec;
        BatchKind batch_kind;
        HostSurface& dst;
        size_t dst_stride;
        uint32_t out_w, out_h, mcu_cols, mcu_rows;
        uint8_t num_comp, y_hs, y_vs, eff_h, eff_v;
        uint32_t y_strip_w, y_strip_h, cw, ch;
        uint32_t c_strip_w[3];
        uint32_t c_strip_h[3];
        bool use_fancy, need_seam_halos;
        uint32_t S;
        const uint32_t* my_start;
        const uint32_t* my_end;
        const StripeCheckpoint* checkpoints;
        const StitchedCoefficients* buffered;
        uint8_t* failed;
        WorkerStrip* workers;
        SeamHalos halos;
    } p2_ctx{
        in.data, in.size, frame, scan, opt, comp_dc, ac_tables, in.spec, in.kind,
        dst, dst_stride, out_w, out_h, mcu_cols, mcu_rows, num_comp, y_hs, y_vs, eff_h, eff_v,
        y_strip_w, y_strip_h, cw, ch,
        {c_strip_w[0], c_strip_w[1], c_strip_w[2]},
        {c_strip_h[0], c_strip_h[1], c_strip_h[2]},
        use_fancy, need_seam_halos, S,
        stripe_my_start, stripe_my_end, checkpoints, buffered,
        stripe_failed, workers, halos
    };

    auto run_pass2 = [](void* p, uint32_t begin, uint32_t end, uint32_t /*worker_idx*/) noexcept {
        auto* c = static_cast<SpecPass2Ctx*>(p);
        for (uint32_t s = begin; s < end; ++s) {
            const uint32_t my0 = c->my_start[s];
            const uint32_t my1 = c->my_end[s];
            if (my0 >= my1) continue;

            const WorkerStoreFence<IsaTraits> fence{c->opt, c->dst.format};
            WorkerStrip& ws = c->workers[s];
            SlabBitReader<IsaTraits> reader;
            int32_t dc_pred[4]{};
            uint32_t seg_index = 0;
            if constexpr (!Buffered) {
                const auto& checkpoint = c->checkpoints[s];
                reader = SlabBitReader<IsaTraits>::from_preunstuffed(c->u_buf, c->u_len, checkpoint.bit);
                std::copy_n(checkpoint.dc, 3u, dc_pred);
                if (checkpoint.skip && !reader.skip_mcus_preunstuffed(
                        c->u_buf, c->u_len, c->spec.dc, c->spec.ac, c->spec.comp, c->spec.num_blocks,
                        checkpoint.skip, dc_pred, c->opt.error_policy)) {
                    c->failed[s] = 1u;
                    return;
                }
            }

            uint16_t dummy_restarts_left = 0u;
            uint8_t  dummy_next_rst      = 0u;
            bool     has_deferred        = false;

            const bool is_planar = c->dst.format == PixelFormat::PlanarYCbCr8;
            const bool is_semi = is_semi_planar_fmt(c->dst.format);
            const bool is_multi = is_planar || is_semi;
            const bool enable_tiling = Dct == 8 && (c->batch_kind != BatchKind::None) &&
                                       (c->mcu_cols >= kTileThresholdMcuCols) && !is_multi;
            const bool direct_444    = Dct == 8 && !Buffered && IsaTraits::kSupportsDirect444 &&
                                       (c->batch_kind == BatchKind::Y444) && !is_multi &&
                                       (c->dst.format != PixelFormat::Gray8);
            const bool pass_tile_ctx = enable_tiling || direct_444;

            for (uint32_t my = my0; my < my1; ++my) {
                const uint32_t y_base  = my * c->y_strip_h;
                const uint32_t avail_h = (c->out_h > y_base) ? (c->out_h - y_base) : 0u;
                const uint32_t raw_h   = (avail_h < c->y_strip_h) ? avail_h : c->y_strip_h;
                const bool defer_top_seam     = (c->num_comp == 3u) && c->need_seam_halos && (s > 0u) && (my == my0);
                const bool defer_bot_internal = (c->num_comp == 3u) && c->need_seam_halos && (my + 1u < my1);
                const bool defer_bot_seam     = (c->num_comp == 3u) && c->need_seam_halos && (my + 1u == my1) && (s + 1u < c->S);
                const uint32_t r_begin = defer_top_seam ? 1u : 0u;
                const uint32_t r_end   = (defer_bot_internal || defer_bot_seam) ? (c->y_strip_h - 1u) : raw_h;

                TileEmitCtx tile_ctx{
                    my, r_begin, r_end, y_base, has_deferred,
                    ws.y_prev_row, ws.y_strip, ws.c_cur, ws.c_prev_row,
                    c->dst.planes[0].data, c->dst_stride, c->y_strip_w,
                    c->num_comp, c->eff_h, c->eff_v, c->use_fancy, c->opt.use_non_temporal_stores,
                    c->cw, c->ch, c->out_w, c->c_strip_w, c->c_strip_h, c->dst.format,
                    c->mcu_cols, 0u, (enable_tiling && !direct_444) ? kTileStepMcus : 0u
                };

                ErrorCode row_err = ErrorCode::Ok;
                uint32_t  row_mcu = 0u;
                uint16_t  row_comp = 0u;
                if constexpr (Buffered) {
                    if (!render_coefficient_row<IsaTraits>(*c->buffered, seg_index, c->spec, c->batch_kind,
                                                           c->frame, ws, tile_ctx)) {
                        c->failed[s] = 1u;
                        return;
                    }
                } else if (!decode_mcu_row_batched<IsaTraits, CollectStats, Dct>(
                        reader, c->frame, c->scan, c->opt, c->comp_dc, c->ac_tables,
                        ws.mcu_blocks_buf, my, c->mcu_cols, c->num_comp, c->y_hs, c->y_vs,
                        c->y_strip_w, c->c_strip_w, c->batch_kind,
                        dc_pred, dummy_restarts_left, dummy_next_rst, ws.warnings, ErrorPolicy::Strict,
                        ws.y_strip, ws.c_cur[1], ws.c_cur[2],
                        CollectStats ? &ws.stats : nullptr,
                        row_err, row_mcu, row_comp,
                        pass_tile_ctx ? &tile_ctx : nullptr)) {
                    c->failed[s] = 1u;
                    return;
                }

                if (is_planar) {
                    emit_planar_mcu_row<IsaTraits>(my, ws.y_strip, c->y_strip_w, c->y_strip_h, ws.c_cur,
                                        c->c_strip_w, c->c_strip_h, c->dst, c->opt.use_non_temporal_stores);
                    continue;
                }
                if (is_semi) {
                    emit_nv12_mcu_row<IsaTraits>(my, ws.y_strip, c->y_strip_w, c->y_strip_h, ws.c_cur,
                                                 c->c_strip_w, c->num_comp, c->eff_h, c->eff_v,
                                                 c->dst, c->opt.use_non_temporal_stores);
                    continue;
                }
                flush_tile_tail<IsaTraits>(tile_ctx);
                has_deferred = false;

                if (c->num_comp == 1u) {
                    continue;
                }

                if (defer_top_seam) {
                    std::memcpy(c->halos.y_top[s], ws.y_strip, c->out_w);
                    std::memcpy(c->halos.cb_top[s], ws.c_cur[1], c->c_strip_w[1]);
                    std::memcpy(c->halos.cr_top[s], ws.c_cur[2], c->c_strip_w[2]);
                }

                if (defer_bot_internal) {
                    std::memcpy(ws.y_prev_row, ws.y_strip + static_cast<size_t>(c->y_strip_h - 1u) * c->y_strip_w, c->out_w);
                    for (uint8_t comp = 1; comp < 3; ++comp) {
                        std::memcpy(ws.c_prev_row[comp],
                                    ws.c_cur[comp] + static_cast<size_t>(c->c_strip_h[comp] - 1u) * c->c_strip_w[comp],
                                    c->c_strip_w[comp]);
                    }
                    has_deferred = true;
                } else if (defer_bot_seam) {
                    std::memcpy(c->halos.y_bot[s],
                                ws.y_strip + static_cast<size_t>(c->y_strip_h - 1u) * c->y_strip_w, c->out_w);
                    std::memcpy(c->halos.cb_bot[s],
                                ws.c_cur[1] + static_cast<size_t>(c->c_strip_h[1] - 1u) * c->c_strip_w[1], c->c_strip_w[1]);
                    std::memcpy(c->halos.cr_bot[s],
                                ws.c_cur[2] + static_cast<size_t>(c->c_strip_h[2] - 1u) * c->c_strip_w[2], c->c_strip_w[2]);
                }
            }

            if constexpr (!Buffered) {
                if (s + 1u == c->S) {
                    reader.align_and_check_pad(ws.warnings);
                }
            }
        }
    };

    exec.parallel_for(S, run_pass2, &p2_ctx);

    for (uint32_t s = 0; s < S; ++s) {
        if (stripe_failed[s]) {
            return false;
        }
    }

    if (need_seam_halos) {
        stitch_fancy_seams<IsaTraits>(halos, S, stripe_my_end, y_strip_h, cw, out_w, dst, dst_stride, opt);
    }

    uint32_t warnings = frame.warnings | entropy_warnings;
    for (uint32_t s = 0; s < S; ++s) {
        warnings |= workers[s].warnings;
    }
    if constexpr (CollectStats) {
        for (uint32_t s = 0; s < S; ++s) {
            out_stats->blocks_total   += workers[s].stats.blocks_total;
            out_stats->blocks_dc_only += workers[s].stats.blocks_dc_only;
            out_stats->blocks_4x4     += workers[s].stats.blocks_4x4;
            out_stats->ac_lookups     += workers[s].stats.ac_lookups;
            out_stats->ac_pair_hits   += workers[s].stats.ac_pair_hits;
        }
    }

    out_res = DecodeResult{};
    out_res.actual_backend    = IsaTraits::kBackendId;
    out_res.code              = ErrorCode::Ok;
    out_res.warnings          = warnings;
    out_res.output.validity   = OutputValidity::CompleteFullFrame;
    out_res.output.valid_rows = out_h;
    out_res.output.total_rows = out_h;
    return true;
}

// Mode 2b: self-synchronizing non-RST decode, with checkpoint replay as the bounded-memory fallback.
template <typename IsaTraits, bool CollectStats, unsigned Dct>
LJ_NOINLINE bool try_decode_speculative_parallel(std::span<const uint8_t> src,
                                     const ParsedFrame& frame,
                                     const ScanDescription* scan,
                                     size_t entropy_start,
                                     const DecodeOptions& opt,
                                     LeasedArena& arena,
                                     const LeasedArena::Checkpoint& mt_cp,
                                     IExecutor& exec,
                                     const FastDcTable* const comp_dc[4],
                                     const FastAcTable* const ac_tables[4],
                                     HostSurface& dst,
                                     size_t dst_stride,
                                     EntropyStats* out_stats,
                                     DecodeResult& out_res) noexcept {
    if (scan->restart_interval != 0u || !exec.supports_concurrent_workers() || exec.max_concurrency() < 2u) {
        return false;
    }

    const uint32_t mcu_cols = scan->mcu_cols;
    const uint32_t mcu_rows = scan->mcu_rows;
    if (mcu_rows < 16u || scan->total_mcus < 1024u || src.size() <= entropy_start) {
        return false;
    }
    const size_t raw_entropy_len = src.size() - entropy_start;
    if (raw_entropy_len < 32768u || raw_entropy_len > SIZE_MAX - 128u || raw_entropy_len > UINT64_MAX / 8u) {
        return false;
    }

    const uint64_t total_mcus_u64 = static_cast<uint64_t>(mcu_cols) * mcu_rows;
    if (total_mcus_u64 == 0ULL || total_mcus_u64 > 0xFFFFFFFFULL || total_mcus_u64 != scan->total_mcus) {
        return false;
    }
    const uint32_t total_mcus = static_cast<uint32_t>(total_mcus_u64);

    const uint8_t num_comp = frame.info.num_components;
    const uint8_t y_hs = frame.info.components[0].h_samp;
    const uint8_t y_vs = frame.info.components[0].v_samp;
    const BatchKind batch_kind = classify_batch_kind(num_comp, y_hs, y_vs, scan);
    if (batch_kind == BatchKind::None) {
        return false;
    }

    const McuSkipSpec spec = make_mcu_skip_spec(batch_kind, scan, comp_dc, ac_tables);
    if (spec.num_blocks > 1u) {
        const uint32_t cb_b = (batch_kind == BatchKind::Y420) ? 4u : (batch_kind == BatchKind::Y422 ? 2u : 1u);
        const uint32_t cr_b = cb_b + 1u;
        if (spec.dc[0] == spec.dc[cb_b] && spec.dc[0] == spec.dc[cr_b] &&
            spec.ac[0] == spec.ac[cb_b] && spec.ac[0] == spec.ac[cr_b]) {
            return false;
        }
    }

    const uint32_t max_c = (std::min)(exec.max_concurrency(), kMaxEntropySlices);
    const uint32_t raw_stripes = static_cast<uint32_t>((std::min<size_t>)(
        (std::min)(max_c, mcu_rows / 2u), raw_entropy_len / 16384u));
    if (raw_stripes < 2u) return false;

    bool retry = false;
    for (;;) {
        auto* u_buf = arena.alloc_array<uint8_t>(raw_entropy_len + 128u, 64);
        if (!u_buf) return false;
        UnstuffState u_st{src.data(), entropy_start, src.size()};
        size_t u_len = 0;
        if (retry || raw_entropy_len < 2097152u || raw_entropy_len > (16ULL << 20) ||
            !parallel_unstuff_scan<IsaTraits>(src, entropy_start, raw_stripes, arena, exec, u_buf, u_len, u_st)) {
            u_len = unstuff_slice<IsaTraits>(u_st, u_buf);
        }
        if (u_st.hit_marker && u_st.pending_marker != 0xD9u) return false;
        std::memset(u_buf + u_len, 0, 128u);
        const uint32_t S = static_cast<uint32_t>((std::min<size_t>)(raw_stripes, u_len / 16384u));
        if (S < 2u) return false;
        uint64_t cut_bit[kMaxEntropySlices + 1u]{};
        for (uint32_t s = 1; s < S; ++s) {
            cut_bit[s] = ((u_len / S) * s + ((u_len % S) * s) / S) * 8ULL;
        }
        cut_bit[S] = u_len * 8ULL;
        const SpeculativeEntropy in{u_buf, u_len, cut_bit, S, spec, batch_kind, opt.error_policy};
        uint32_t warnings = 0;
        if (!u_st.hit_marker) {
            warnings |= static_cast<uint32_t>(WarningFlag::MissingEoi);
        } else if (u_st.after_marker_src_pos < src.size()) {
            warnings |= static_cast<uint32_t>(WarningFlag::TrailingGarbage);
        }

        if constexpr (!CollectStats && Dct == 8) {
            const uint32_t avg = total_mcus / S;
            const uint32_t chunk_mcu_cap = avg + (avg >> 2) + 64u;
            const uint64_t coeff_bytes = static_cast<uint64_t>(S) * chunk_mcu_cap * spec.num_blocks *
                                         64u * sizeof(int16_t);
            const uint64_t total_retain_need = coeff_bytes + static_cast<uint64_t>(raw_entropy_len) + (2ULL << 20);
            if (!retry && coeff_bytes <= kSpecCoeffBudget &&
                !arena.is_external_lease() && total_retain_need <= arena.policy().soft_retain_bytes) {
                StitchedCoefficients buffered;
                if (try_decode_speculative_1pass<IsaTraits>(in, total_mcus, chunk_mcu_cap, arena, exec, buffered) &&
                    render_speculative_stripes<IsaTraits, false, true, 8>(in, nullptr, &buffered, frame, scan, opt, arena, exec,
                        comp_dc, ac_tables, dst, dst_stride, nullptr, warnings | buffered.warnings, out_res)) return true;

                // Managed slabs have a single checkpoint slot. Rewind to the caller's MT checkpoint
                // and recreate the input with one buffer so the replay path regains its full budget.
                arena.restore_checkpoint(mt_cp);
                retry = true;
                continue;
            }
        }

        StripeCheckpoint checkpoints[kMaxEntropySlices];
        if (!make_speculative_checkpoints<IsaTraits>(in, total_mcus, mcu_cols, mcu_rows,
                                                     arena, exec, checkpoints)) return false;
        return render_speculative_stripes<IsaTraits, CollectStats, false, Dct>(in, checkpoints, nullptr, frame, scan, opt,
            arena, exec, comp_dc, ac_tables, dst, dst_stride, out_stats, warnings, out_res);
    }
}

// Mode 3: Cache-line-isolated 2-worker SPSC lock-free ring pipelined parallel decode
// for non-RST single-scan baseline images.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4324) // Keep the ring atomics on separate cache lines.
#endif
template <typename IsaTraits, bool CollectStats, unsigned Dct>
LJ_NOINLINE bool try_decode_pipelined_parallel(std::span<const uint8_t> src,
                                   const ParsedFrame& frame,
                                   const ScanDescription* scan,
                                   size_t entropy_start,
                                   const DecodeOptions& opt,
                                   LeasedArena& arena,
                                   IExecutor& exec,
                                   const FastDcTable* const comp_dc[4],
                                   const FastAcTable* const ac_tables[4],
                                   HostSurface& dst,
                                   size_t dst_stride,
                                   EntropyStats* out_stats,
                                   DecodeResult& out_res) noexcept {
    if (!exec.supports_concurrent_workers() || scan->restart_interval != 0 || exec.max_concurrency() < 2u) {
        return false;
    }

    const uint32_t mcu_cols = scan->mcu_cols;
    const uint32_t mcu_rows = scan->mcu_rows;
    if (mcu_rows < 16u) {
        return false;
    }

    constexpr uint32_t kRingSlots = 4u;
    constexpr uint32_t kRingMask  = kRingSlots - 1u;
    const uint32_t rows_per_chunk = (mcu_cols <= 160u) ? 2u : 1u;
    const uint32_t num_chunks     = (mcu_rows + rows_per_chunk - 1u) / rows_per_chunk;
    if (num_chunks < 2u) {
        return false;
    }

    const uint32_t out_w = frame.info.scaled_width;
    const uint32_t out_h = frame.info.scaled_height;
    const uint8_t  num_comp = frame.info.num_components;
    const uint8_t  y_hs = frame.info.components[0].h_samp;
    const uint8_t  y_vs = frame.info.components[0].v_samp;
    const auto [y_strip_w, y_strip_h, c_strip_w, c_strip_h, cw, ch, eff_h, eff_v, use_fancy] =
        streaming_geometry(frame.info, opt, dst.format);
    const bool need_defer = eff_h == 2 && eff_v == 2 && use_fancy;

    const size_t blocks_per_row   = static_cast<size_t>(mcu_cols) * scan->mcu_blocks;
    const size_t blocks_per_chunk = blocks_per_row * rows_per_chunk;
    if (blocks_per_chunk > (static_cast<size_t>(-1) / (kRingSlots * 256u))) {
        return false;
    }

    const auto align_up64 = [](size_t v) noexcept -> size_t {
        return (v + 63u) & ~static_cast<size_t>(63u);
    };
    const size_t coeff_bytes = align_up64(blocks_per_chunk * 64u * sizeof(int16_t) + 64u);
    const size_t sp_bytes    = align_up64(blocks_per_chunk * sizeof(BlockSparsity));
    const size_t slab_bytes  = align_up64(kStreamingSlabBytes);
    const size_t y_str_bytes = align_up64(static_cast<size_t>(y_strip_w) * y_strip_h + 64u);
    const size_t y_prv_bytes = (num_comp == 3 && eff_v == 2 && use_fancy)
        ? align_up64(static_cast<size_t>(y_strip_w) + 64u) : 0u;
    size_t c_cur_bytes[3]{0, 0, 0};
    size_t c_prv_bytes[3]{0, 0, 0};
    if (num_comp == 3) {
        for (uint8_t c = 1; c < 3; ++c) {
            c_cur_bytes[c] = align_up64(static_cast<size_t>(c_strip_w[c]) * c_strip_h[c] + 64u);
            if (need_defer) c_prv_bytes[c] = align_up64(static_cast<size_t>(c_strip_w[c]) + 64u);
        }
    }
    const size_t total_mt_bytes =
        kRingSlots * (coeff_bytes + sp_bytes) + slab_bytes + y_str_bytes + y_prv_bytes +
        c_cur_bytes[1] + c_cur_bytes[2] + c_prv_bytes[1] + c_prv_bytes[2];

    uint8_t* raw_mt = static_cast<uint8_t*>(arena.alloc(total_mt_bytes, 64));
    if (!raw_mt) return false;

    struct RingSlot {
        int16_t*       coeffs = nullptr;
        BlockSparsity* sparsities = nullptr;
    };
    RingSlot slots[kRingSlots]{};
    size_t off = 0;
    for (uint32_t s = 0; s < kRingSlots; ++s) {
        slots[s].coeffs = reinterpret_cast<int16_t*>(raw_mt + off);
        off += coeff_bytes;
        slots[s].sparsities = reinterpret_cast<BlockSparsity*>(raw_mt + off);
        off += sp_bytes;
    }
    uint8_t* prod_slab = raw_mt + off;
    off += slab_bytes;

    WorkerStrip ws{};
    ws.y_strip = raw_mt + off;
    off += y_str_bytes;
    if (y_prv_bytes > 0) {
        ws.y_prev_row = raw_mt + off;
        off += y_prv_bytes;
    }
    if (num_comp == 3) {
        for (uint8_t c = 1; c < 3; ++c) {
            ws.c_cur[c] = reinterpret_cast<int8_t*>(raw_mt + off);
            off += c_cur_bytes[c];
            if (need_defer) {
                ws.c_prev_row[c] = reinterpret_cast<int8_t*>(raw_mt + off);
                off += c_prv_bytes[c];
            }
        }
    }

    struct PipeCtx {
        std::span<const uint8_t> src;
        size_t entropy_start;
        const ParsedFrame& frame;
        const ScanDescription* scan;
        const DecodeOptions& opt;
        const FastDcTable* const* comp_dc;
        const FastAcTable* const* ac_tables;
        HostSurface& dst;
        size_t dst_stride;
        uint32_t out_w, out_h, mcu_cols, mcu_rows, rows_per_chunk;
        uint8_t num_comp, y_hs, y_vs, eff_h, eff_v;
        uint32_t y_strip_w, y_strip_h, cw, ch;
        uint32_t c_strip_w[3];
        uint32_t c_strip_h[3];
        bool use_fancy, need_defer;
        uint32_t num_chunks;
        size_t blocks_per_row;
        RingSlot ring[kRingSlots];
        uint8_t* prod_slab;
        WorkerStrip ws;

        alignas(64) std::atomic<uint32_t> head{0};
        alignas(64) std::atomic<uint32_t> tail{0};
        alignas(64) std::atomic<bool>     prod_failed{false};
        bool                              inline_fallback = false;
        uint32_t                          final_warnings = 0;
        EntropyStats                      prod_stats{};
    } ctx{
        src, entropy_start, frame, scan, opt, comp_dc, ac_tables, dst, dst_stride,
        out_w, out_h, mcu_cols, mcu_rows, rows_per_chunk, num_comp, y_hs, y_vs, eff_h, eff_v,
        y_strip_w, y_strip_h, cw, ch,
        {c_strip_w[0], c_strip_w[1], c_strip_w[2]},
        {c_strip_h[0], c_strip_h[1], c_strip_h[2]},
        use_fancy, need_defer, num_chunks, blocks_per_row,
        {slots[0], slots[1], slots[2], slots[3]}, prod_slab, ws
    };
    ctx.final_warnings = frame.warnings;

    auto worker_fn = [](void* p, uint32_t begin, uint32_t end, uint32_t worker_idx) noexcept {
        (void)worker_idx;
        auto* c = static_cast<PipeCtx*>(p);
        if (begin >= end) return;
        if (begin == 0 && end >= 2u) {
            c->inline_fallback = true;
            return;
        }

        const BatchKind batch_kind = classify_batch_kind(c->num_comp, c->y_hs, c->y_vs, c->scan);

        if (begin == 0) {
            SlabBitReader<IsaTraits> reader(c->prod_slab, c->src.data(), c->entropy_start, c->src.size());
            int32_t dc_pred[4]{0, 0, 0, 0};
            uint32_t cached_tail = 0;

            const uint8_t yt_ac_id = c->scan->mcu_schedule[0].ac_table_id;

            for (uint32_t ch_idx = 0; ch_idx < c->num_chunks; ++ch_idx) {
                uint32_t spins = 0;
                while ((ch_idx - cached_tail) >= kRingSlots) {
                    cached_tail = c->tail.load(std::memory_order_acquire);
                    if ((ch_idx - cached_tail) < kRingSlots) break;
                    if (++spins >= 4096u) {
                        std::this_thread::yield();
                    } else {
                        IsaTraits::cpu_relax();
                    }
                }

                const RingSlot& rs = c->ring[ch_idx & kRingMask];
                const uint32_t my0 = ch_idx * c->rows_per_chunk;
                const uint32_t raw_my1 = my0 + c->rows_per_chunk;
                const uint32_t my1 = (raw_my1 < c->mcu_rows) ? raw_my1 : c->mcu_rows;

                for (uint32_t my = my0; my < my1; ++my) {
                    const uint32_t local_row = my - my0;
                    int16_t* row_coeffs = rs.coeffs + static_cast<size_t>(local_row) * c->blocks_per_row * 64u;
                    BlockSparsity* row_sp = rs.sparsities + static_cast<size_t>(local_row) * c->blocks_per_row;
                    uint32_t mx = 0;
                    ErrorCode batch_err = ErrorCode::Ok;
                    uint16_t  batch_comp = 0;
                    if (batch_kind == BatchKind::Y420) {
                        const uint8_t cbt_ac_id = c->scan->mcu_schedule[4].ac_table_id;
                        const uint8_t crt_ac_id = c->scan->mcu_schedule[5].ac_table_id;
                        mx = reader.template decode_420_batch_fast<CollectStats>(
                            *c->comp_dc[0], *c->ac_tables[yt_ac_id],
                            *c->comp_dc[1], *c->ac_tables[cbt_ac_id],
                            *c->comp_dc[2], *c->ac_tables[crt_ac_id],
                            dc_pred, row_coeffs, row_sp, c->mcu_cols,
                            c->opt.error_policy, CollectStats ? &c->prod_stats : nullptr,
                            batch_err, batch_comp);
                    } else if (batch_kind == BatchKind::Y422) {
                        const uint8_t cbt_ac_id = c->scan->mcu_schedule[2].ac_table_id;
                        const uint8_t crt_ac_id = c->scan->mcu_schedule[3].ac_table_id;
                        mx = reader.template decode_422_batch_fast<CollectStats>(
                            *c->comp_dc[0], *c->ac_tables[yt_ac_id],
                            *c->comp_dc[1], *c->ac_tables[cbt_ac_id],
                            *c->comp_dc[2], *c->ac_tables[crt_ac_id],
                            dc_pred, row_coeffs, row_sp, c->mcu_cols,
                            c->opt.error_policy, CollectStats ? &c->prod_stats : nullptr,
                            batch_err, batch_comp);
                    } else if (batch_kind == BatchKind::Y444) {
                        const uint8_t cbt_ac_id = c->scan->mcu_schedule[1].ac_table_id;
                        const uint8_t crt_ac_id = c->scan->mcu_schedule[2].ac_table_id;
                        mx = reader.template decode_444_batch_fast<CollectStats>(
                            *c->comp_dc[0], *c->ac_tables[yt_ac_id],
                            *c->comp_dc[1], *c->ac_tables[cbt_ac_id],
                            *c->comp_dc[2], *c->ac_tables[crt_ac_id],
                            dc_pred, row_coeffs, row_sp, c->mcu_cols,
                            c->opt.error_policy, CollectStats ? &c->prod_stats : nullptr,
                            batch_err, batch_comp);
                    } else if (batch_kind == BatchKind::Gray) {
                        mx = reader.template decode_gray_batch_fast<CollectStats>(
                            *c->comp_dc[0], *c->ac_tables[yt_ac_id],
                            dc_pred[0], row_coeffs, row_sp, c->mcu_cols,
                            c->opt.error_policy, CollectStats ? &c->prod_stats : nullptr,
                            batch_err);
                    }
                    if (batch_err != ErrorCode::Ok) {
                        c->prod_failed.store(true, std::memory_order_release);
                        c->head.store(c->num_chunks, std::memory_order_release);
                        return;
                    }

                    for (; mx < c->mcu_cols; ++mx) {
                        const size_t blk_off = static_cast<size_t>(mx) * c->scan->mcu_blocks;
                        for (uint8_t b = 0; b < c->scan->mcu_blocks; ++b) {
                            reader.ensure_block_slab();
                            const bool use_fast = reader.has_fast_block_margin();
                            const ScanBlockStep& step = c->scan->mcu_schedule[b];
                            const uint8_t ci = step.comp_index;
                            int16_t* blk = row_coeffs + (blk_off + b) * 64u;
                            ErrorCode dec_ec = use_fast
                                ? reader.template decode_block_fast<CollectStats>(
                                    *c->comp_dc[ci], *c->ac_tables[step.ac_table_id],
                                    dc_pred[ci], blk, row_sp[blk_off + b], c->opt.error_policy,
                                    CollectStats ? &c->prod_stats : nullptr)
                                : reader.template decode_block_checked<CollectStats>(
                                    *c->comp_dc[ci], *c->ac_tables[step.ac_table_id],
                                    dc_pred[ci], blk, row_sp[blk_off + b], c->opt.error_policy,
                                    CollectStats ? &c->prod_stats : nullptr);
                            if (dec_ec != ErrorCode::Ok) {
                                c->prod_failed.store(true, std::memory_order_release);
                                c->head.store(c->num_chunks, std::memory_order_release);
                                return;
                            }
                        }
                    }
                }

                c->head.store(ch_idx + 1u, std::memory_order_release);
            }

            reader.check_trailing_eoi(c->final_warnings);
            return;
        }

        const WorkerStoreFence<IsaTraits> fence{c->opt, c->dst.format};
        WorkerStrip& strip = c->ws;
        const bool is_planar = c->dst.format == PixelFormat::PlanarYCbCr8;
        const bool is_semi = is_semi_planar_fmt(c->dst.format);
        const bool is_multi = is_planar || is_semi;
        uint32_t cached_head = 0;
        bool has_deferred = false;

        for (uint32_t ch_idx = 0; ch_idx < c->num_chunks; ++ch_idx) {
            uint32_t spins = 0;
            while (ch_idx >= cached_head) {
                if (c->prod_failed.load(std::memory_order_acquire)) return;
                cached_head = c->head.load(std::memory_order_acquire);
                if (ch_idx < cached_head) break;
                if (++spins >= 4096u) {
                    std::this_thread::yield();
                } else {
                    IsaTraits::cpu_relax();
                }
            }
            if (c->prod_failed.load(std::memory_order_acquire)) return;

            const RingSlot& rs = c->ring[ch_idx & kRingMask];
            const uint32_t my0 = ch_idx * c->rows_per_chunk;
            const uint32_t raw_my1 = my0 + c->rows_per_chunk;
            const uint32_t my1 = (raw_my1 < c->mcu_rows) ? raw_my1 : c->mcu_rows;

            for (uint32_t my = my0; my < my1; ++my) {
                const uint32_t local_row = my - my0;
                const int16_t* row_coeffs = rs.coeffs + static_cast<size_t>(local_row) * c->blocks_per_row * 64u;
                const BlockSparsity* row_sp = rs.sparsities + static_cast<size_t>(local_row) * c->blocks_per_row;

                const uint32_t y_base  = my * c->y_strip_h;
                const uint32_t avail_h = (c->out_h > y_base) ? (c->out_h - y_base) : 0u;
                const uint32_t raw_h   = (avail_h < c->y_strip_h) ? avail_h : c->y_strip_h;
                const bool defer_bot   = (c->num_comp == 3u) && c->need_defer && (my + 1u < c->mcu_rows);
                const uint32_t r_end   = defer_bot ? (c->y_strip_h - 1u) : raw_h;

                const bool direct_444 = IsaTraits::kSupportsDirect444 &&
                                        (batch_kind == BatchKind::Y444) && !is_multi &&
                                        (c->dst.format != PixelFormat::Gray8);
                const bool emit_tiles = Dct == 8 && !is_multi && batch_kind != BatchKind::None &&
                                        (c->mcu_cols >= kTileThresholdMcuCols || direct_444);
                if (emit_tiles) {
                    TileEmitCtx tile_ctx{
                        my, 0u, r_end, y_base, has_deferred,
                        strip.y_prev_row, strip.y_strip, strip.c_cur, strip.c_prev_row,
                        c->dst.planes[0].data, c->dst_stride, c->y_strip_w,
                        c->num_comp, c->eff_h, c->eff_v, c->use_fancy, c->opt.use_non_temporal_stores,
                        c->cw, c->ch, c->out_w, c->c_strip_w, c->c_strip_h, c->dst.format,
                        c->mcu_cols, 0u, direct_444 ? 0u : kTileStepMcus
                    };
                    for (uint32_t mx = 0; mx < c->mcu_cols; mx += kTileStepMcus) {
                        const uint32_t rem = c->mcu_cols - mx;
                        const uint32_t n   = (rem < kTileStepMcus) ? rem : kTileStepMcus;
                        if (batch_kind == BatchKind::Y420) {
                            IsaTraits::idct_420_batch(
                                row_coeffs + static_cast<size_t>(mx) * 6u * 64u, row_sp + static_cast<size_t>(mx) * 6u,
                                c->frame.comp_latched_q[0], c->frame.comp_latched_q[1], c->frame.comp_latched_q[2],
                                strip.y_strip + static_cast<size_t>(mx) * 16u,
                                strip.c_cur[1] + static_cast<size_t>(mx) * 8u,
                                strip.c_cur[2] + static_cast<size_t>(mx) * 8u,
                                c->y_strip_w, c->c_strip_w[1], n);
                        } else if (batch_kind == BatchKind::Y422) {
                            IsaTraits::idct_422_batch(
                                row_coeffs + static_cast<size_t>(mx) * 4u * 64u, row_sp + static_cast<size_t>(mx) * 4u,
                                c->frame.comp_latched_q[0], c->frame.comp_latched_q[1], c->frame.comp_latched_q[2],
                                strip.y_strip + static_cast<size_t>(mx) * 16u,
                                strip.c_cur[1] + static_cast<size_t>(mx) * 8u,
                                strip.c_cur[2] + static_cast<size_t>(mx) * 8u,
                                c->y_strip_w, c->c_strip_w[1], n);
                        } else if (batch_kind == BatchKind::Y444) {
                            uint32_t k = 0;
                            if constexpr (IsaTraits::kSupportsDirect444) {
                                if (r_end == 8u && IsaTraits::supports_direct_packed_fmt(c->dst.format) &&
                                    tile_ctx.x_emitted == mx * 8u) {
                                    const uint32_t bpp = (c->dst.format == PixelFormat::RGB24 ||
                                                          c->dst.format == PixelFormat::BGR24) ? 3u : 4u;
                                    while (k + 4u <= n && ((mx + k) * 8u + 32u) <= c->out_w) {
                                        uint8_t* dst_p = c->dst.planes[0].data +
                                            static_cast<size_t>(y_base) * c->dst_stride +
                                            static_cast<size_t>(tile_ctx.x_emitted) * bpp;
                                        IsaTraits::idct_444_direct_packed(
                                            row_coeffs + static_cast<size_t>(mx + k) * 3u * 64u,
                                            row_sp + static_cast<size_t>(mx + k) * 3u,
                                            c->frame.comp_latched_q[0], c->frame.comp_latched_q[1], c->frame.comp_latched_q[2],
                                            dst_p, c->dst_stride, c->dst.format, tile_ctx.use_nt);
                                        tile_ctx.x_emitted += 32u;
                                        k += 4u;
                                    }
                                }
                            }
                            if (k < n) {
                                const size_t tail_off = static_cast<size_t>(mx + k) * 8u;
                                IsaTraits::idct_444_batch(
                                    row_coeffs + static_cast<size_t>(mx + k) * 3u * 64u,
                                    row_sp + static_cast<size_t>(mx + k) * 3u,
                                    c->frame.comp_latched_q[0], c->frame.comp_latched_q[1], c->frame.comp_latched_q[2],
                                    strip.y_strip + tail_off, strip.c_cur[1] + tail_off, strip.c_cur[2] + tail_off,
                                    c->y_strip_w, c->c_strip_w[1], n - k);
                            }
                        } else {
                            IsaTraits::idct_gray_batch(
                                row_coeffs + static_cast<size_t>(mx) * 64u, row_sp + mx,
                                c->frame.comp_latched_q[0],
                                strip.y_strip + static_cast<size_t>(mx) * 8u, c->y_strip_w, n);
                        }
                        check_emit_tile<IsaTraits>(&tile_ctx, mx + n);
                    }
                    flush_tile_tail<IsaTraits>(tile_ctx);
                    has_deferred = false;
                } else {
                    if constexpr (Dct != 8) {
                        reconstruct_reduced_mcus<IsaTraits, Dct>(row_coeffs, row_sp, 64u, c->frame, c->scan, 0u, c->mcu_cols,
                            c->y_hs, c->y_vs, c->y_strip_w, c->c_strip_w, strip.y_strip, strip.c_cur[1], strip.c_cur[2]);
                    } else if (batch_kind == BatchKind::Y420) {
                        IsaTraits::idct_420_batch(
                            row_coeffs, row_sp,
                            c->frame.comp_latched_q[0], c->frame.comp_latched_q[1], c->frame.comp_latched_q[2],
                            strip.y_strip, strip.c_cur[1], strip.c_cur[2],
                            c->y_strip_w, c->c_strip_w[1], c->mcu_cols);
                    } else if (batch_kind == BatchKind::Y422) {
                        IsaTraits::idct_422_batch(
                            row_coeffs, row_sp,
                            c->frame.comp_latched_q[0], c->frame.comp_latched_q[1], c->frame.comp_latched_q[2],
                            strip.y_strip, strip.c_cur[1], strip.c_cur[2],
                            c->y_strip_w, c->c_strip_w[1], c->mcu_cols);
                    } else if (batch_kind == BatchKind::Y444) {
                        IsaTraits::idct_444_batch(
                            row_coeffs, row_sp,
                            c->frame.comp_latched_q[0], c->frame.comp_latched_q[1], c->frame.comp_latched_q[2],
                            strip.y_strip, strip.c_cur[1], strip.c_cur[2],
                            c->y_strip_w, c->c_strip_w[1], c->mcu_cols);
                    } else if (batch_kind == BatchKind::Gray) {
                        IsaTraits::idct_gray_batch(
                            row_coeffs, row_sp,
                            c->frame.comp_latched_q[0],
                            strip.y_strip, c->y_strip_w, c->mcu_cols);
                    } else {
                        for (uint32_t mx = 0; mx < c->mcu_cols; ++mx) {
                            const size_t blk_off = static_cast<size_t>(mx) * c->scan->mcu_blocks;
                            reconstruct_mcu_blocks<IsaTraits>(
                                row_coeffs + blk_off * 64u, row_sp + blk_off, c->frame, c->scan, mx,
                                c->num_comp, c->y_hs, c->y_vs, c->y_strip_w, c->c_strip_w,
                                strip.y_strip, strip.c_cur[1], strip.c_cur[2], 64u);
                        }
                    }

                    if (is_planar) {
                        emit_planar_mcu_row<IsaTraits>(my, strip.y_strip, c->y_strip_w, c->y_strip_h, strip.c_cur,
                                            c->c_strip_w, c->c_strip_h, c->dst, c->opt.use_non_temporal_stores);
                        continue;
                    }
                    if (is_semi) {
                        emit_nv12_mcu_row<IsaTraits>(my, strip.y_strip, c->y_strip_w, c->y_strip_h, strip.c_cur,
                                                     c->c_strip_w, c->num_comp, c->eff_h, c->eff_v,
                                                     c->dst, c->opt.use_non_temporal_stores);
                        continue;
                    }
                    if (c->num_comp == 1u) {
                        for (uint32_t r = 0; r < raw_h; ++r) {
                            uint8_t* dst_row = c->dst.planes[0].data + static_cast<size_t>(y_base + r) * c->dst_stride;
                            IsaTraits::gray_to_packed_row(
                                strip.y_strip + static_cast<size_t>(r) * c->y_strip_w,
                                dst_row, c->out_w, c->dst.format, c->opt.use_non_temporal_stores);
                        }
                        continue;
                    }

                    if (has_deferred) {
                        const uint32_t y_def = y_base - 1u;
                        uint8_t* dst_def = c->dst.planes[0].data + static_cast<size_t>(y_def) * c->dst_stride;
                        IsaTraits::fused_h2v2_fancy_to_packed(
                            strip.y_prev_row, strip.c_prev_row[1], strip.c_cur[1],
                            strip.c_prev_row[2], strip.c_cur[2], dst_def, c->cw, c->out_w, c->dst.format, c->opt.use_non_temporal_stores);
                        has_deferred = false;
                    }

                    emit_scanline_strip<IsaTraits>(
                        my, 0u, r_end, strip.y_strip, strip.c_cur, strip.c_prev_row,
                        c->dst.planes[0].data, c->dst_stride, y_base, c->y_strip_w,
                        c->eff_h, c->eff_v, c->use_fancy, c->cw, c->ch, c->out_w,
                        c->c_strip_w, c->c_strip_h, c->dst.format, c->opt.use_non_temporal_stores);
                }

                if (defer_bot) {
                    std::memcpy(strip.y_prev_row,
                                strip.y_strip + static_cast<size_t>(c->y_strip_h - 1u) * c->y_strip_w,
                                c->out_w);
                    for (uint8_t comp = 1; comp < 3; ++comp) {
                        std::memcpy(strip.c_prev_row[comp],
                                    strip.c_cur[comp] + static_cast<size_t>(c->c_strip_h[comp] - 1u) * c->c_strip_w[comp],
                                    c->c_strip_w[comp]);
                    }
                    has_deferred = true;
                }
            }

            c->tail.store(ch_idx + 1u, std::memory_order_release);
        }
    };

    exec.parallel_for(2u, worker_fn, &ctx);

    if (ctx.inline_fallback || ctx.prod_failed.load(std::memory_order_acquire)) {
        return false;
    }

    if constexpr (CollectStats) {
        out_stats->blocks_total   += ctx.prod_stats.blocks_total;
        out_stats->blocks_dc_only += ctx.prod_stats.blocks_dc_only;
        out_stats->blocks_4x4     += ctx.prod_stats.blocks_4x4;
        out_stats->ac_lookups     += ctx.prod_stats.ac_lookups;
        out_stats->ac_pair_hits   += ctx.prod_stats.ac_pair_hits;
    }

    out_res = DecodeResult{};
    out_res.actual_backend    = IsaTraits::kBackendId;
    out_res.code              = ErrorCode::Ok;
    out_res.warnings          = ctx.final_warnings;
    out_res.output.validity   = OutputValidity::CompleteFullFrame;
    out_res.output.valid_rows = out_h;
    out_res.output.total_rows = out_h;
    return true;
}

#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

} // namespace litejpeg::kernels::common::detail
