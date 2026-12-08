// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "core/scan_description.hpp"
#include "entropy/fast_huffman.hpp"
#include "kernels/kernel_table.hpp"
#include "core/arena.hpp"
#include "litejpeg/executor.hpp"
#include "litejpeg/types.hpp"
#include "platform/compiler.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace litejpeg::kernels::common {

inline constexpr size_t kStreamingSlabBytes = SlabBitReader<void>::kSlabCap + 64u;
inline constexpr size_t kStreamingMcuCoefficients = 10u * 96u;

struct CompScalePlan {
    uint8_t  dct_size = 8;
    uint8_t  eff_h_upsample = 1;
    uint8_t  eff_v_upsample = 1;
    uint32_t comp_out_w = 0;
    uint32_t comp_out_h = 0;
    uint32_t strip_w = 0; // mcu_blocks_h * dct_size (stride of IDCT strip)
    uint32_t strip_h = 0; // v_samp * dct_size (rows per MCU row)
};

static inline void compute_scale_plan(const ImageInfo& info, ScaleFactor scale, CompScalePlan plan[4]) noexcept {
    const uint32_t scale_den = static_cast<uint32_t>(scale);
    const uint32_t base_dct  = 8u / scale_den; // 8, 4, 2, or 1

    for (uint8_t c = 0; c < info.num_components; ++c) {
        const auto& comp = info.components[c];
        const uint32_t ratio_h = info.max_h_samp / comp.h_samp;
        const uint32_t ratio_v = info.max_v_samp / comp.v_samp;
        const uint32_t ratio   = (ratio_h < ratio_v) ? ratio_h : ratio_v;
        uint32_t dct = base_dct * ratio;
        if (dct > 8u) dct = 8u;

        plan[c].dct_size       = static_cast<uint8_t>(dct);
        plan[c].eff_h_upsample = static_cast<uint8_t>((info.max_h_samp * base_dct) / (comp.h_samp * dct));
        plan[c].eff_v_upsample = static_cast<uint8_t>((info.max_v_samp * base_dct) / (comp.v_samp * dct));
        plan[c].comp_out_w     = ::litejpeg::detail::ceil_div_u32(comp.comp_width * dct, 8u);
        plan[c].comp_out_h     = ::litejpeg::detail::ceil_div_u32(comp.comp_height * dct, 8u);
        plan[c].strip_w        = static_cast<uint32_t>(comp.mcu_blocks_h) * dct;
        plan[c].strip_h        = static_cast<uint32_t>(comp.v_samp) * dct;
    }
}

namespace detail {

inline constexpr uint32_t kTileThresholdMcuCols = 160u;
inline constexpr uint32_t kTileStepMcus         = 64u;

inline constexpr bool is_semi_planar_fmt(PixelFormat fmt) noexcept {
    return fmt == PixelFormat::NV12 || fmt == PixelFormat::NV21;
}

// Only single-scan Gray, 4:4:4, 4:2:2 and 4:2:0 reach the streaming driver.
struct StreamingGeometry {
    uint32_t y_strip_w, y_strip_h;
    uint32_t c_strip_w[3], c_strip_h[3];
    uint32_t cw, ch;
    uint8_t eff_h, eff_v;
    bool use_fancy;
};

static inline StreamingGeometry streaming_geometry(const ImageInfo& info, const DecodeOptions& opt,
                                            PixelFormat format) noexcept {
    CompScalePlan p[4]{};
    compute_scale_plan(info, opt.scale, p);
    return {p[0].strip_w, p[0].strip_h, {0, p[1].strip_w, p[2].strip_w}, {0, p[1].strip_h, p[2].strip_h},
            p[1].comp_out_w, p[1].comp_out_h, p[1].eff_h_upsample, p[1].eff_v_upsample,
            format != PixelFormat::PlanarYCbCr8 && !is_semi_planar_fmt(format) &&
                p[1].eff_h_upsample == 2 && opt.scale != ScaleFactor::Scale1_8 &&
                opt.upsample == UpsampleMode::Fancy && p[1].comp_out_w > 2u};
}

template <typename IsaTraits>
struct WorkerStoreFence {
    const DecodeOptions& opt;
    PixelFormat format;
    ~WorkerStoreFence() noexcept {
        if (!opt.use_non_temporal_stores) return;
        if (format == PixelFormat::PlanarYCbCr8 || is_semi_planar_fmt(format)) {
            IsaTraits::planar_fence();
            return;
        }
        IsaTraits::nt_fence();
    }
};

struct TileEmitCtx {
    uint32_t my = 0;
    uint32_t r_begin = 0;
    uint32_t r_end = 0;
    uint32_t y_base = 0;
    bool     has_deferred = false;
    const uint8_t* y_prev_row = nullptr;
    const uint8_t* y_strip = nullptr;
    int8_t* const* c_cur = nullptr;
    int8_t* const* c_prev_row = nullptr;
    uint8_t* dst_base = nullptr;
    size_t   dst_stride = 0;
    uint32_t y_strip_w = 0;
    uint8_t  num_comp = 3;
    uint8_t  eff_h = 1;
    uint8_t  eff_v = 1;
    bool     use_fancy = false;
    bool     use_nt = false;
    uint32_t cw = 0;
    uint32_t ch = 0;
    uint32_t out_w = 0;
    const uint32_t* c_strip_w = nullptr;
    const uint32_t* c_strip_h = nullptr;
    PixelFormat fmt = PixelFormat::RGB24;
    uint32_t mcu_cols = 0;
    uint32_t x_emitted = 0;
    uint32_t next_tile_mx = 0;
};

// Fast SIMD-memchr RST marker scanner for Mode 2 single-image RST parallelism.
static inline bool scan_rst_intervals(std::span<const uint8_t> src,
                               size_t entropy_start,
                               uint32_t expected_intervals,
                               size_t* out_starts,
                               size_t* out_ends,
                               size_t& out_scan_end,
                               bool& out_eoi_found,
                               size_t& out_after_marker) noexcept {
    if (expected_intervals == 0 || entropy_start >= src.size()) return false;
    const uint8_t* s = src.data();
    const size_t n = src.size();
    size_t p = entropy_start;
    uint32_t iv = 0;
    out_starts[0] = p;

    while (p < n) {
        const void* found = std::memchr(s + p, 0xFFu, n - p);
        if (!found) {
            return false;
        }
        const size_t ff_pos = static_cast<size_t>(static_cast<const uint8_t*>(found) - s);
        if (ff_pos + 1u >= n) {
            return false;
        }
        if (s[ff_pos + 1u] == 0x00u) {
            p = ff_pos + 2u;
            continue;
        }
        size_t m_pos = ff_pos + 1u;
        while (m_pos < n && s[m_pos] == 0xFFu) ++m_pos;
        if (m_pos >= n) {
            return false;
        }
        const uint8_t marker = s[m_pos];
        if (marker == 0x00u) {
            return false;
        }
        if (marker >= 0xD0u && marker <= 0xD7u) {
            const uint8_t expected_m = static_cast<uint8_t>(0xD0u + (iv & 7u));
            if (marker != expected_m || iv + 1u >= expected_intervals) {
                return false;
            }
            out_ends[iv] = ff_pos;
            ++iv;
            p = m_pos + 1u;
            out_starts[iv] = p;
            continue;
        }
        // Non-RST marker (EOI or trailing marker): must finish on last expected interval!
        if (iv != expected_intervals - 1u) {
            return false;
        }
        out_ends[iv] = ff_pos;
        out_scan_end = ff_pos;
        out_eoi_found = (marker == 0xD9u);
        out_after_marker = m_pos + 1u;
        return true;
    }
    return false;
}

// IExecutor joins the range callbacks before returning. Each index owns its slice's state.
template <typename Fn>
static inline void parallel_for_slices(IExecutor& exec, uint32_t count, Fn fn) noexcept {
    exec.parallel_for(count, [](void* ctx, uint32_t begin, uint32_t end, uint32_t) noexcept {
        const auto& run = *static_cast<const Fn*>(ctx);
        for (uint32_t i = begin; i < end; ++i) run(i);
    }, &fn);
}

constexpr uint32_t kMaxEntropySlices = 32u;

static inline bool split_entropy_slices(std::span<const uint8_t> src, size_t start,
                                 uint32_t count, size_t* cuts) noexcept {
    if (count < 2u || count > kMaxEntropySlices || start >= src.size()) return false;
    const size_t len = src.size() - start;
    cuts[0] = start;
    for (uint32_t i = 1; i < count; ++i) {
        size_t cut = start + (len / count) * i + ((len % count) * i) / count;
        while (cut > cuts[i - 1u] && src[cut - 1u] == 0xFFu) --cut;
        if (cut == cuts[i - 1u]) return false;
        cuts[i] = cut;
    }
    cuts[count] = src.size();
    return cuts[count - 1u] < src.size();
}

static LJ_NOINLINE inline bool scan_rst_intervals_parallel(std::span<const uint8_t> src, size_t start,
                                                    uint32_t expected, LeasedArena& arena, IExecutor& exec,
                                                    size_t* starts, size_t* ends, size_t& scan_end,
                                                    bool& eoi_found, size_t& after_marker) noexcept {
    if (expected == 0u || start >= src.size()) return false;
    const size_t len = src.size() - start;
    const uint32_t count = static_cast<uint32_t>((std::min<size_t>)(
        (std::min)(exec.max_concurrency(), kMaxEntropySlices), len / 65536u));
    size_t cuts[kMaxEntropySlices + 1u];
    if (!split_entropy_slices(src, start, count, cuts)) return false;

    struct MarkerRec { size_t ff_pos, after_pos; uint8_t marker; };
    // Allow uneven marker density while bounding storage even for very frequent restarts.
    const size_t cap = (std::min)(static_cast<size_t>(expected) + 32u,
                                  2u * (static_cast<size_t>(expected) / count) + 32u);
    auto* records = arena.alloc_array<MarkerRec>(cap * count, 64);
    if (!records) return false;
    size_t sizes[kMaxEntropySlices]{};
    bool invalid[kMaxEntropySlices]{};
    parallel_for_slices(exec, count, [&](uint32_t i) noexcept {
        const size_t end = cuts[i + 1u];
        for (size_t pos = cuts[i]; pos < end;) {
            const auto* ff = static_cast<const uint8_t*>(std::memchr(src.data() + pos, 0xFF, end - pos));
            if (!ff) break;
            const size_t first = static_cast<size_t>(ff - src.data());
            pos = first + 1u;
            if (pos < end && src[pos] == 0u) {
                ++pos;
                continue;
            }
            while (pos < end && src[pos] == 0xFFu) ++pos;
            if (pos == end || src[pos] == 0u || pos - first >= 65536u || sizes[i] == cap) {
                invalid[i] = true;
                break;
            }
            records[i * cap + sizes[i]++] = {first, pos + 1u, src[pos]};
            ++pos;
        }
    });

    for (uint32_t i = 0; i < count; ++i) {
        if (invalid[i]) return false;
    }
    uint32_t iv = 0;
    starts[0] = start;
    for (uint32_t i = 0; i < count; ++i) {
        for (size_t j = 0; j < sizes[i]; ++j) {
            const auto& rec = records[i * cap + j];
            ends[iv] = rec.ff_pos;
            if (rec.marker < 0xD0u || rec.marker > 0xD7u) {
                if (iv != expected - 1u) return false;
                scan_end = rec.ff_pos;
                eoi_found = rec.marker == 0xD9u;
                after_marker = rec.after_pos;
                return true;
            }
            if (rec.marker != 0xD0u + (iv & 7u) || iv + 1u >= expected) return false;
            starts[++iv] = rec.after_pos;
        }
    }
    return false;
}

static inline void check_trailing_eoi_from_offset(std::span<const uint8_t> src,
                                           size_t scan_end,
                                           uint32_t& warnings) noexcept {
    const uint8_t* s = src.data();
    const size_t n = src.size();
    size_t p = scan_end;
    if (p < n && s[p] == 0xFFu) {
        while (p < n && s[p] == 0xFFu) ++p;
        if (p < n && s[p] == 0xD9u) {
            if (p + 1u < n) {
                warnings |= static_cast<uint32_t>(WarningFlag::TrailingGarbage);
            }
            return;
        }
    }
    warnings |= static_cast<uint32_t>(WarningFlag::MissingEoi);
}

struct Halo420 {
    uint8_t* y = nullptr;
    int8_t* cb = nullptr;
    int8_t* cr = nullptr;
};

struct SeamHalos {
    uint8_t** y_top = nullptr;
    uint8_t** y_bot = nullptr;
    int8_t**  cb_top = nullptr;
    int8_t**  cr_top = nullptr;
    int8_t**  cb_bot = nullptr;
    int8_t**  cr_bot = nullptr;
};

static inline bool alloc_seam_halos(LeasedArena& arena, uint32_t count,
                             uint32_t y_w, uint32_t c_w, SeamHalos& halos) noexcept {
    halos.y_top  = arena.alloc_array<uint8_t*>(count, 64);
    halos.y_bot  = arena.alloc_array<uint8_t*>(count, 64);
    halos.cb_top = arena.alloc_array<int8_t*>(count, 64);
    halos.cr_top = arena.alloc_array<int8_t*>(count, 64);
    halos.cb_bot = arena.alloc_array<int8_t*>(count, 64);
    halos.cr_bot = arena.alloc_array<int8_t*>(count, 64);
    if (!halos.y_top || !halos.y_bot || !halos.cb_top || !halos.cr_top || !halos.cb_bot || !halos.cr_bot) {
        return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
        halos.y_top[i]  = arena.alloc_array<uint8_t>(y_w + 64u, 64);
        halos.y_bot[i]  = arena.alloc_array<uint8_t>(y_w + 64u, 64);
        halos.cb_top[i] = arena.alloc_array<int8_t>(c_w + 64u, 64);
        halos.cr_top[i] = arena.alloc_array<int8_t>(c_w + 64u, 64);
        halos.cb_bot[i] = arena.alloc_array<int8_t>(c_w + 64u, 64);
        halos.cr_bot[i] = arena.alloc_array<int8_t>(c_w + 64u, 64);
        if (!halos.y_top[i] || !halos.y_bot[i] ||
            !halos.cb_top[i] || !halos.cr_top[i] ||
            !halos.cb_bot[i] || !halos.cr_bot[i]) {
            return false;
        }
    }
    return true;
}

template <typename Arena>
static inline ErrorCode bind_streaming_tables(const ScanDescription* scan, size_t entropy_bytes, Arena& arena,
                                              const FastDcTable* comp_dc[4], const FastAcTable* ac_tables[4],
                                              CustomHuffCache* huff_cache = nullptr) noexcept {
    uint8_t built_dc_td[4]{};
    uint8_t built_dc_ta[4]{};
    const FastDcTable* built_dc_ptr[4]{};
    uint32_t built_dc_cnt = 0;

    const uint64_t total_blocks  = scan->total_mcus * scan->mcu_blocks;
    const bool     use_2sym      = (total_blocks >= 2048u) && (entropy_bytes >= total_blocks * 2u);

    for (uint8_t s = 0; s < scan->num_components; ++s) {
        const uint8_t ci = scan->comps[s].comp_index;
        const uint8_t td = scan->comps[s].dc_table_id;
        const uint8_t ta = scan->comps[s].ac_table_id;

        for (uint32_t prev = 0; prev < built_dc_cnt; ++prev) {
            if (built_dc_td[prev] == td && built_dc_ta[prev] == ta) {
                comp_dc[ci] = built_dc_ptr[prev];
                break;
            }
        }
        if (!comp_dc[ci]) {
            comp_dc[ci] = get_cached_annex_k_dc(scan->dc_specs[td], &scan->ac_specs[ta]);
            if (!comp_dc[ci]) {
                if (huff_cache) {
                    comp_dc[ci] = lookup_or_build_custom_dc(*huff_cache, scan->dc_specs[td], &scan->ac_specs[ta]);
                    if (!comp_dc[ci]) {
                        return ErrorCode::InvalidHuffmanTable;
                    }
                } else {
                    FastDcTable* dyn = arena.template alloc_array<FastDcTable>(1, 64);
                    if (!dyn) {
                        return arena.is_external_lease() ? ErrorCode::InsufficientScratch : ErrorCode::OutOfMemory;
                    }
                    if (!build_fast_dc_table(scan->dc_specs[td], *dyn, &scan->ac_specs[ta])) {
                        return ErrorCode::InvalidHuffmanTable;
                    }
                    comp_dc[ci] = dyn;
                }
            }
            built_dc_td[built_dc_cnt]  = td;
            built_dc_ta[built_dc_cnt]  = ta;
            built_dc_ptr[built_dc_cnt] = comp_dc[ci];
            ++built_dc_cnt;
        }

        if (!ac_tables[ta]) {
            ac_tables[ta] = get_cached_annex_k_ac(scan->ac_specs[ta]);
            if (!ac_tables[ta]) {
                if (huff_cache) {
                    ac_tables[ta] = lookup_or_build_custom_ac(*huff_cache, scan->ac_specs[ta], use_2sym);
                    if (!ac_tables[ta]) {
                        return ErrorCode::InvalidHuffmanTable;
                    }
                } else {
                    FastAcTable* dyn = arena.template alloc_array<FastAcTable>(1, 64);
                    if (!dyn) {
                        return arena.is_external_lease() ? ErrorCode::InsufficientScratch : ErrorCode::OutOfMemory;
                    }
                    if (!build_fast_ac_table(scan->ac_specs[ta], use_2sym, *dyn)) {
                        return ErrorCode::InvalidHuffmanTable;
                    }
                    ac_tables[ta] = dyn;
                }
            }
        }
    }

    return ErrorCode::Ok;
}

struct WorkerStrip {
    uint8_t* slab_mem = nullptr;
    int16_t* mcu_blocks_buf = nullptr;
    uint8_t* y_strip = nullptr;
    uint8_t* y_prev_row = nullptr;
    int8_t*  c_cur[3]{nullptr, nullptr, nullptr};
    int8_t*  c_prev_row[3]{nullptr, nullptr, nullptr};
    uint32_t warnings = 0;
    EntropyStats stats{};
};

// One allocation makes the optional second restart strip all-or-nothing. The
// padded widths are bounded by a baseline JPEG's 16-bit SOF dimensions.
template <typename ISA, typename Arena>
bool alloc_strip_420(Arena& arena, uint32_t cols, bool fancy, WorkerStrip& ws,
                     Halo420* seam = nullptr) noexcept {
    const size_t yw = static_cast<size_t>(cols) * 16u, cw = yw / 2u;
    auto padded = [](size_t n) noexcept { return (n + 63u) & ~size_t{63}; };
    const size_t slab = SlabBitReader<ISA>::kSlabCap + 64u;
    constexpr size_t blocks = kStreamingMcuCoefficients * sizeof(int16_t);
    const size_t y = padded(yw * 16u + 64u), c = padded(cw * 8u + 64u);
    const size_t hy = padded(yw + 64u), hc = padded(cw + 64u);
    const size_t halo = fancy ? hy + 2u * hc : 0u;
    uint8_t* p = arena.template alloc_array<uint8_t>(slab + blocks + y + 2u * c + halo + (seam && fancy ? halo : 0u), 64);
    if (!p) return false;
    auto take = [&p](size_t n) noexcept { uint8_t* start = p; p += n; return start; };
    ws.slab_mem = take(slab);
    ws.mcu_blocks_buf = reinterpret_cast<int16_t*>(take(blocks));
    ws.y_strip = take(y);
    ws.c_cur[1] = reinterpret_cast<int8_t*>(take(c));
    ws.c_cur[2] = reinterpret_cast<int8_t*>(take(c));
    if (fancy) {
        ws.c_prev_row[1] = reinterpret_cast<int8_t*>(take(hc));
        ws.c_prev_row[2] = reinterpret_cast<int8_t*>(take(hc));
        ws.y_prev_row = take(hy);
    }
    if (fancy && seam) {
        *seam = {take(hy), reinterpret_cast<int8_t*>(take(hc)), reinterpret_cast<int8_t*>(take(hc))};
    }
    return true;
}

// A shared lease uses the larger frame limit. Charge this frame's allocations
// separately, including worst-case alignment, before requesting any storage.
struct FrameScratch420 {
    LeasedArena& arena;
    size_t remaining;

    template <typename T>
    T* alloc_array(size_t count, size_t alignment = 64) noexcept {
        const size_t pad = (std::max)(size_t{64}, alignment) - 1u;
        if (remaining < pad || count > (remaining - pad) / sizeof(T)) return nullptr;
        remaining -= count * sizeof(T) + pad;
        return arena.alloc_array<T>(count, alignment);
    }

    bool is_external_lease() const noexcept { return false; }
};

} // namespace detail

} // namespace litejpeg::kernels::common
