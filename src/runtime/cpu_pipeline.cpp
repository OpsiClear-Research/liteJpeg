// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "runtime/decoder_internal.hpp"
#include "runtime/orientation.hpp"
#include "platform/compiler.hpp"
#include "platform/hardware_caps.hpp"
#include "core/parser.hpp"
#include "core/scan_description.hpp"
#include "entropy/arith_decode.hpp"
#include "entropy/fast_huffman.hpp"
#include "entropy/lossless_decode.hpp"
#include "entropy/scalar_decode.hpp"
#include "kernels/common/streaming_driver.hpp"
#include "kernels/scalar/scalar_kernels.hpp"
#if defined(LITEJPEG_HAS_X86_SIMD)
#include "kernels/x86/avx2_kernels.hpp"
#include "kernels/x86/avx512_kernels.hpp"
#include "kernels/x86/sse41_kernels.hpp"
#endif
#if defined(LITEJPEG_HAS_ARM_NEON)
#include "kernels/arm/neon_kernels.hpp"
#if defined(LITEJPEG_HAS_ARM_SVE2)
#include "kernels/arm/sve2_kernels.hpp"
#endif
#include "kernels/x86/avx2_kernels.hpp" // common buffered kernel interface
#endif
#if defined(LITEJPEG_HAS_WASM_SIMD128)
#include "kernels/wasm/wasm128_kernels.hpp"
#include "kernels/x86/avx2_kernels.hpp" // common buffered kernel interface
#endif
#if defined(LITEJPEG_HAS_RISCV_RVV)
#include "kernels/riscv/rvv_kernels.hpp"
#include "kernels/x86/avx2_kernels.hpp" // common buffered kernel interface
#endif
#if defined(LITEJPEG_HAS_X86_SIMD) || defined(LITEJPEG_HAS_ARM_NEON) || \
    defined(LITEJPEG_HAS_WASM_SIMD128) || defined(LITEJPEG_HAS_RISCV_RVV)
namespace litejpeg::runtime_detail {
namespace {
const kernels::common::BufferedKernels* select_buffered_kernels(BackendId selected) noexcept {
#if defined(LITEJPEG_HAS_X86_SIMD)
    if (selected == BackendId::Avx512) return &kernels::x86::buffered_kernels_avx512();
    if (selected == BackendId::Avx2)   return &kernels::x86::buffered_kernels_avx2();
    if (selected == BackendId::Sse41)  return &kernels::x86::buffered_kernels_sse41();
#elif defined(LITEJPEG_HAS_ARM_NEON)
#if defined(LITEJPEG_HAS_ARM_SVE2)
    if (selected == BackendId::Sve2)   return &kernels::arm::buffered_kernels_sve2();
#endif
    if (selected == BackendId::Neon)   return &kernels::arm::buffered_kernels_neon();
#elif defined(LITEJPEG_HAS_WASM_SIMD128)
    if (selected == BackendId::Wasm128) return &kernels::wasm::buffered_kernels_wasm128();
#elif defined(LITEJPEG_HAS_RISCV_RVV)
    if (selected == BackendId::Rvv)    return &kernels::riscv::buffered_kernels_rvv();
#endif
    (void)selected;
    return nullptr;
}
} // namespace
} // namespace litejpeg::runtime_detail
#else
namespace litejpeg::runtime_detail {
namespace {
const kernels::common::BufferedKernels* select_buffered_kernels(BackendId) noexcept { return nullptr; }
} // namespace
} // namespace litejpeg::runtime_detail
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <memory>
#include <new>
#include <type_traits>

namespace litejpeg::runtime_detail {

BackendId resolve_cpu_backend(BackendId requested, const HardwareCaps& caps) noexcept {
#if defined(LITEJPEG_HAS_X86_SIMD)
    const bool has_bitops = caps.has_bmi1 && caps.has_bmi2 && caps.has_movbe && caps.has_popcnt;
    const bool has_avx512 = caps.has_avx512f && caps.has_avx512bw && caps.has_avx512vl &&
                            caps.has_avx512dq && caps.has_avx512vbmi && caps.has_avx512vbmi2 &&
                            has_bitops;
    const bool has_avx2   = caps.has_avx2 && has_bitops;
    switch (requested) {
        case BackendId::Auto:
            if (has_avx512) return BackendId::Avx512;
            if (has_avx2)   return BackendId::Avx2;
            return caps.has_sse41 ? BackendId::Sse41 : BackendId::Scalar;
        case BackendId::Avx512:
            return has_avx512 ? BackendId::Avx512 : BackendId::Auto;
        case BackendId::Avx2:
            return has_avx2 ? BackendId::Avx2 : BackendId::Auto;
        case BackendId::Scalar:
            return BackendId::Scalar;
        case BackendId::Sse41:
            return caps.has_sse41 ? BackendId::Sse41 : BackendId::Auto;
        case BackendId::Neon:
        case BackendId::Sve2:
        case BackendId::Rvv:
        case BackendId::Wasm128:
        case BackendId::VulkanCompute:
        case BackendId::HwVaApi:
        case BackendId::HwVideoToolbox:
        case BackendId::HwNvJpeg:
        case BackendId::HwAmf:
        case BackendId::HwOneVpl:
        case BackendId::CudaCompute:
            return BackendId::Auto;
    }
    return BackendId::Auto;
#elif defined(LITEJPEG_HAS_ARM_NEON)
#if defined(LITEJPEG_HAS_ARM_SVE2)
    if (requested == BackendId::Auto) return caps.has_sve2 ? BackendId::Sve2 : (caps.has_neon ? BackendId::Neon : BackendId::Scalar);
    if (requested == BackendId::Sve2) return caps.has_sve2 ? BackendId::Sve2 : BackendId::Auto;
#else
    if (requested == BackendId::Auto) return caps.has_neon ? BackendId::Neon : BackendId::Scalar;
#endif
    if (requested == BackendId::Neon) return caps.has_neon ? BackendId::Neon : BackendId::Auto;
    if (requested == BackendId::Scalar) return BackendId::Scalar;
    return BackendId::Auto;
#elif defined(LITEJPEG_HAS_WASM_SIMD128)
    if (requested == BackendId::Auto) return caps.has_wasm128 ? BackendId::Wasm128 : BackendId::Scalar;
    if (requested == BackendId::Wasm128) return caps.has_wasm128 ? BackendId::Wasm128 : BackendId::Auto;
    if (requested == BackendId::Scalar) return BackendId::Scalar;
    return BackendId::Auto;
#elif defined(LITEJPEG_HAS_RISCV_RVV)
    if (requested == BackendId::Auto) return caps.has_rvv ? BackendId::Rvv : BackendId::Scalar;
    if (requested == BackendId::Rvv) return caps.has_rvv ? BackendId::Rvv : BackendId::Auto;
    if (requested == BackendId::Scalar) return BackendId::Scalar;
    return BackendId::Auto;
#else
    (void)caps;
    if (requested == BackendId::Auto || requested == BackendId::Scalar) return BackendId::Scalar;
    return BackendId::Auto;
#endif
}

bool supports_streaming(BackendId selected, const DecodeOptions& opt) noexcept {
    return (selected == BackendId::Avx512 || selected == BackendId::Avx2 || selected == BackendId::Sse41 ||
            selected == BackendId::Neon || selected == BackendId::Sve2 || selected == BackendId::Rvv ||
            selected == BackendId::Wasm128) &&
           (opt.scale == ScaleFactor::Scale1_1 || opt.scale == ScaleFactor::Scale1_2 ||
            opt.scale == ScaleFactor::Scale1_4 || opt.scale == ScaleFactor::Scale1_8) &&
           opt.region.empty() &&
           (!layout_detail::semi_planar(opt.format) || opt.scale != ScaleFactor::Scale1_8) &&
           opt.format != PixelFormat::CMYK32 && opt.format != PixelFormat::RGB48 &&
           opt.format != PixelFormat::Gray16 && opt.idct == IdctMode::ISlow;
}

bool is_supported_streaming_sampling(const ImageInfo& info) noexcept {
    if (info.is_progressive || info.color_space == ColorSpace::Rgb) return false;
    if (info.num_components == 1) {
        return info.components[0].h_samp == 1 && info.components[0].v_samp == 1;
    }
    if (info.num_components == 3) {
        const auto& c0 = info.components[0];
        const auto& c1 = info.components[1];
        const auto& c2 = info.components[2];
        if (c1.h_samp != 1 || c1.v_samp != 1 || c2.h_samp != 1 || c2.v_samp != 1) return false;
        // Support 4:2:0, 4:2:2, and 4:4:4 cleanly
        return (c0.h_samp == 2 && c0.v_samp == 2) ||
               (c0.h_samp == 2 && c0.v_samp == 1) ||
               (c0.h_samp == 1 && c0.v_samp == 1);
    }
    return false;
}

namespace {

// Adjacent block rows cover the vertical interpolation footprint. Cache by
// component coordinate so a crop can start inside any scaled MCU row.
struct ComponentRows {
    const ComponentCoeffs* coeffs{};
    const QuantTableData* quant{};
    using TransformRow = void (*)(const int16_t*, uint32_t, const QuantTableData&, uint8_t*, size_t) noexcept;
    TransformRow simd{};
    CompScalePlan plan{};
    uint8_t* storage{};
    uint32_t tags[2]{UINT32_MAX, UINT32_MAX};
    bool fast{};

    const uint8_t* row(uint32_t y) noexcept {
        const uint32_t block_y = y / plan.dct_size;
        const auto slot = block_y % 2;
        auto* data = storage + static_cast<size_t>(slot) * plan.strip_w * plan.dct_size;
        if (tags[slot] != block_y) {
            const auto* blocks = coeffs->blocks + static_cast<size_t>(block_y) * coeffs->mcu_blocks_h * 64;
            if (simd) {
                simd(blocks, coeffs->blocks_h, *quant, data, plan.strip_w);
            } else {
                const auto transform = fast ? kernels::scalar::idct_block_ifast_u8 : kernels::scalar::idct_block_islow_u8;
                for (unsigned x = 0; x < coeffs->blocks_h; ++x)
                    transform(blocks + 64u * x, quant->values, data + x * plan.dct_size, plan.strip_w, plan.dct_size);
            }
            tags[slot] = block_y;
        }
        return data + static_cast<size_t>(y % plan.dct_size) * plan.strip_w;
    }

    uint8_t sample(uint32_t x, uint32_t y, bool fancy) noexcept {
        const auto h = plan.eff_h_upsample, v = plan.eff_v_upsample;
        const uint32_t cx = x / h, cy = y / v;
        const auto* cur = row(cy);
        if (!fancy || h > 2 || v > 2 || (h == 2 && plan.comp_out_w <= 2)) return cur[cx];
        const auto nx = (x & 1u) ? std::min(cx + 1, plan.comp_out_w - 1) : cx - (cx != 0);
        if (v == 1) {
            if (h == 1) return cur[cx];
            return static_cast<uint8_t>((3 * cur[cx] + cur[nx] + 1u + (x & 1u)) >> 2);
        }
        const auto ny = (y & 1u) ? std::min(cy + 1, plan.comp_out_h - 1) : cy - (cy != 0);
        const auto* neighbor = row(ny);
        const int center = 3 * cur[cx] + neighbor[cx];
        if (h == 1) return static_cast<uint8_t>((center + 1 + static_cast<int>(y & 1u)) >> 2);
        const int side = 3 * cur[nx] + neighbor[nx];
        return static_cast<uint8_t>((3 * center + side + 8 - static_cast<int>(x & 1u)) >> 4);
    }
};

struct RowWorkspace {
    ComponentRows samples[4]{};
    uint8_t* row_buf[4]{};
    uint8_t* pack_buf = nullptr;

    bool allocate(LeasedArena& arena, const ParsedFrame& frame, const ComponentCoeffs coeffs[4],
                  const CompScalePlan plan[4], const DecodeOptions& opt, const HostSurface& dst,
                  const kernels::common::BufferedKernels* kernels, uint8_t active_comps,
                  bool semi, bool expand16) noexcept {
        const auto& info = frame.info;
        if (expand16) {
            const size_t pb_bytes = static_cast<size_t>(dst.planes[0].width) *
                                    (dst.format == PixelFormat::RGB48 ? 3u : 1u);
            pack_buf = arena.alloc_array<uint8_t>(pb_bytes, 64);
            if (!pack_buf) return false;
        }
        for (uint8_t c = 0; c < active_comps; ++c) {
            auto& plane = samples[c];
            plane.coeffs = coeffs + c;
            plane.quant = &frame.comp_latched_q[c];
            if (kernels) {
                plane.simd = (opt.idct == IdctMode::IFast && plan[c].dct_size == 8u)
                    ? kernels->idct_ifast_u8
                    : kernels->idct_u8[std::countr_zero(static_cast<unsigned>(plan[c].dct_size))];
            }
            plane.plan = plan[c];
            plane.fast = opt.idct == IdctMode::IFast;
            plane.storage = arena.alloc_array<uint8_t>(static_cast<size_t>(plan[c].strip_w) * plan[c].dct_size * 2u, 64);
            if (!plane.storage) return false;
            if (!semi && dst.format != PixelFormat::PlanarYCbCr8 &&
                (plan[c].eff_h_upsample > 1u || plan[c].eff_v_upsample > 1u)) {
                row_buf[c] = arena.alloc_array<uint8_t>(info.scaled_width, 64);
                if (!row_buf[c]) return false;
            }
        }
        return true;
    }
};

ErrorCode reconstruct_component_rows(const ParsedFrame& frame, const ComponentCoeffs coeffs[4],
                                     const CompScalePlan plan[4], const DecodeOptions& opt,
                                     LeasedArena& arena, HostSurface& dst,
                                     const kernels::common::BufferedKernels* kernels = nullptr,
                                     IExecutor* exec = nullptr) noexcept {
    const auto& info = frame.info;
    const auto& r = opt.region;
    const bool semi = layout_detail::semi_planar(dst.format);
    const bool expand16 = (dst.format == PixelFormat::RGB48 || dst.format == PixelFormat::Gray16);
    const PixelFormat pack_fmt = expand16
        ? (dst.format == PixelFormat::RGB48 ? PixelFormat::RGB24 : PixelFormat::Gray8)
        : dst.format;
    const bool skip_chroma_for_gray = !semi && dst.format != PixelFormat::PlanarYCbCr8 &&
        info.num_components == 3u && info.color_space == ColorSpace::YCbCr && pack_fmt == PixelFormat::Gray8;
    const uint8_t active_comps = skip_chroma_for_gray ? 1u : info.num_components;

    RowWorkspace single{};
    if (!single.allocate(arena, frame, coeffs, plan, opt, dst, kernels, active_comps, semi, expand16)) {
        return arena.is_external_lease() ? ErrorCode::InsufficientScratch : ErrorCode::OutOfMemory;
    }

    const uint32_t full_h = dst.planes[0].height;
    const uint32_t units = semi ? (full_h + 1u) / 2u : full_h;
    uint32_t stripes = 1u;
    if (!arena.is_external_lease() && exec && exec->max_concurrency() > 1u && full_h >= 64u) {
        const uint32_t max_from_units = (dst.format == PixelFormat::PlanarYCbCr8) ? (full_h / 32u) : (units / 16u);
        stripes = (std::max)(1u, (std::min)({exec->max_concurrency(), max_from_units, ThreadPoolExecutor::kMaxThreads}));
    }

    RowWorkspace* workers = &single;
    if (stripes > 1u) {
        const auto after_single = arena.save_checkpoint();
        RowWorkspace* pool_ws = arena.alloc_array<RowWorkspace>(stripes);
        bool ready = pool_ws != nullptr;
        if (pool_ws) {
            std::construct_at(pool_ws, single);
            for (uint32_t i = 1u; i < stripes && ready; ++i) {
                ready = std::construct_at(pool_ws + i)->allocate(
                    arena, frame, coeffs, plan, opt, dst, kernels, active_comps, semi, expand16);
            }
        }
        if (ready) {
            workers = pool_ws;
        } else {
            arena.restore_checkpoint(after_single);
            stripes = 1u;
        }
    }

    std::atomic<bool> stopped{false};
    auto cancelled = [&]() noexcept {
        if (stopped.load(std::memory_order_relaxed)) return true;
        if (!opt.is_cancelled()) return false;
        stopped.store(true, std::memory_order_relaxed);
        return true;
    };

    if (dst.format == PixelFormat::PlanarYCbCr8) {
        const auto base = 8u / static_cast<uint32_t>(opt.scale);
        for (uint8_t c = 0; c < 3u; ++c) {
            const auto& p = dst.planes[c];
            const auto dx = uint32_t{info.components[c].h_samp} * plan[c].dct_size;
            const auto dy = uint32_t{info.components[c].v_samp} * plan[c].dct_size;
            const auto x0 = r.x * dx / (base * info.max_h_samp);
            const auto y0 = r.y * dy / (base * info.max_v_samp);
            auto run_comp = [&](uint32_t first, uint32_t last) noexcept {
                for (uint32_t i = first; i < last; ++i) {
                    const uint32_t yb = p.height * i / stripes;
                    const uint32_t ye = p.height * (i + 1u) / stripes;
                    auto& comp_rows = workers[i].samples[c];
                    for (uint32_t y = yb; y < ye; ++y) {
                        if (cancelled()) return;
                        std::memcpy(p.data + static_cast<size_t>(y) * p.stride_bytes, comp_rows.row(y0 + y) + x0, p.width);
                    }
                }
            };
            if (stripes == 1u) run_comp(0u, 1u);
            else exec->parallel_for(stripes, [](void* ctx, uint32_t first, uint32_t last, uint32_t) noexcept {
                (*static_cast<decltype(run_comp)*>(ctx))(first, last);
            }, &run_comp);
            if (stopped.load(std::memory_order_relaxed)) return ErrorCode::Cancelled;
        }
        return ErrorCode::Ok;
    }

    const auto& p = dst.planes[0];
    const bool fancy = opt.upsample == UpsampleMode::Fancy && opt.scale != ScaleFactor::Scale1_8;

    auto upsample_row = [&](RowWorkspace& ws, uint8_t c, uint32_t gy) noexcept -> const uint8_t* {
        auto& s = ws.samples[c];
        const uint8_t h = s.plan.eff_h_upsample;
        const uint8_t v = s.plan.eff_v_upsample;
        if (h == 1u && v == 1u) {
            return s.row(gy) + r.x;
        }
        uint8_t* tmp = ws.row_buf[c];
        if (h <= 2u && v <= 2u) {
            const uint32_t cy = gy / v;
            const uint8_t* cur = s.row(cy);
            const bool do_fancy = fancy && !(h == 2u && s.plan.comp_out_w <= 2u);
            if (!do_fancy || (h == 1u && v == 1u)) {
                if (kernels) kernels->upsample_box_u8(cur, tmp, s.plan.comp_out_w, info.scaled_width, h);
                else kernels::scalar::upsample_box_row_u8(cur, tmp, s.plan.comp_out_w, info.scaled_width, h);
            } else if (v == 1u) {
                if (kernels) kernels->upsample_h2v1_fancy_u8(cur, tmp, s.plan.comp_out_w, info.scaled_width);
                else kernels::scalar::upsample_h2v1_fancy_row_u8(cur, tmp, s.plan.comp_out_w, info.scaled_width);
            } else {
                const uint32_t ny = (gy & 1u) ? (std::min)(cy + 1u, s.plan.comp_out_h - 1u)
                                              : cy - (cy != 0u);
                const uint8_t* nbr = s.row(ny);
                if (h == 1u) {
                    const uint32_t cw = (std::min)(s.plan.comp_out_w, info.scaled_width);
                    if (kernels) kernels->upsample_h1v2_fancy_u8(cur, nbr, tmp, cw, (gy & 1u) != 0u);
                    else kernels::scalar::upsample_h1v2_fancy_row_u8(cur, nbr, tmp, cw, (gy & 1u) != 0u);
                    if (cw < info.scaled_width && cw > 0u) {
                        std::memset(tmp + cw, tmp[cw - 1u], info.scaled_width - cw);
                    }
                } else {
                    if (kernels) kernels->upsample_h2v2_fancy_u8(cur, nbr, tmp, s.plan.comp_out_w, info.scaled_width);
                    else kernels::scalar::upsample_h2v2_fancy_row_u8(cur, nbr, tmp, s.plan.comp_out_w, info.scaled_width);
                }
            }
            return tmp + r.x;
        }
        for (uint32_t x = 0u; x < p.width; ++x) tmp[x] = s.sample(r.x + x, gy, fancy);
        return tmp;
    };

    auto run_stripe = [&](uint32_t first, uint32_t last) noexcept {
        for (uint32_t i = first; i < last; ++i) {
            RowWorkspace& ws = workers[i];
            const uint32_t y_begin = (semi ? 2u : 1u) * (units * i / stripes);
            const uint32_t y_end = (std::min)(p.height, (semi ? 2u : 1u) * (units * (i + 1u) / stripes));
            for (uint32_t y = y_begin; y < y_end; ++y) {
                if (cancelled()) return;
                const auto gy = r.y + y;
                auto* out = p.data + static_cast<size_t>(y) * p.stride_bytes;
                if (semi) {
                    std::memcpy(out, ws.samples[0].row(gy) + r.x, p.width);
                    if (y & 1u) continue;
                    const auto& uv = dst.planes[1];
                    out = uv.data + static_cast<size_t>(y / 2u) * uv.stride_bytes;
                    if (info.num_components == 1) {
                        std::memset(out, 128, uv.width);
                        continue;
                    }
                    const auto& cp1 = ws.samples[1].plan;
                    const auto& cp2 = ws.samples[2].plan;
                    if (kernels && cp1.eff_h_upsample == cp2.eff_h_upsample && cp1.eff_v_upsample == cp2.eff_v_upsample &&
                        (cp1.eff_h_upsample == 1u || cp1.eff_h_upsample == 2u) &&
                        (cp1.eff_v_upsample == 1u || cp1.eff_v_upsample == 2u)) {
                        const uint8_t h = cp1.eff_h_upsample;
                        const uint8_t v = cp1.eff_v_upsample;
                        const uint32_t bottom_gy = (std::min)(gy + 1u, info.scaled_height - 1u);
                        const uint32_t cy0 = gy / v;
                        const uint32_t cy1 = bottom_gy / v;
                        const uint32_t cx0 = r.x / h;
                        const uint8_t* cb0 = ws.samples[1].row(cy0) + cx0;
                        const uint8_t* cb1 = (cy1 == cy0) ? cb0 : ws.samples[1].row(cy1) + cx0;
                        const uint8_t* cr0 = ws.samples[2].row(cy0) + cx0;
                        const uint8_t* cr1 = (cy1 == cy0) ? cr0 : ws.samples[2].row(cy1) + cx0;
                        const uint32_t pairs = (p.width + 1u) / 2u;
                        const uint32_t rem_w = info.scaled_width - r.x;
                        kernels->nv12_chroma(cb0, cb1, cr0, cr1, out, pairs, rem_w, h, dst.format == PixelFormat::NV21);
                        continue;
                    }
                    for (uint32_t x = 0u; x < p.width; x += 2u) {
                        const auto gx = r.x + x;
                        const auto right = std::min(gx + 1u, info.scaled_width - 1u);
                        const auto bottom = std::min(gy + 1u, info.scaled_height - 1u);
                        for (unsigned c = 1u; c <= 2u; ++c) {
                            auto& cp = ws.samples[c];
                            const int sum = cp.sample(gx, gy, false) + cp.sample(right, gy, false) +
                                            cp.sample(gx, bottom, false) + cp.sample(right, bottom, false);
                            out[x + ((c - 1u) ^ (dst.format == PixelFormat::NV21))] = static_cast<uint8_t>((sum + 2) / 4);
                        }
                    }
                    continue;
                }

                const uint8_t* ptr[4]{};
                for (uint8_t c = 0u; c < active_comps; ++c) ptr[c] = upsample_row(ws, c, gy);
                uint8_t* pack_dst = expand16 ? ws.pack_buf : out;
                if (skip_chroma_for_gray) {
                    std::memcpy(pack_dst, ptr[0], p.width);
                } else if (info.num_components == 1u) {
                    if (kernels) kernels->gray(ptr[0], pack_dst, p.width, pack_fmt, 0u, p.width, !expand16 && opt.use_non_temporal_stores);
                    else kernels::scalar::gray_to_packed_row(ptr[0], pack_dst, p.width, pack_fmt);
                } else if (info.color_space == ColorSpace::Rgb) {
                    if (kernels) kernels->rgb_to_packed(ptr[0], ptr[1], ptr[2], pack_dst, p.width, pack_fmt);
                    else kernels::scalar::rgb_to_packed_row(ptr[0], ptr[1], ptr[2], pack_dst, p.width, pack_fmt);
                } else if (info.num_components == 3u) {
                    if (kernels) {
                        kernels->ycbcr_u8_to_packed(ptr[0], ptr[1], ptr[2], pack_dst, p.width, pack_fmt);
                    } else {
                        const uint32_t bpp = layout_detail::sample_bytes(pack_fmt);
                        for (uint32_t x = 0u; x < p.width; x += 64u) {
                            int8_t cb_i8[64], cr_i8[64];
                            const uint32_t cnt = (std::min)(p.width - x, 64u);
                            for (uint32_t j = 0u; j < cnt; ++j) {
                                cb_i8[j] = static_cast<int8_t>(static_cast<int>(ptr[1][x + j]) - 128);
                                cr_i8[j] = static_cast<int8_t>(static_cast<int>(ptr[2][x + j]) - 128);
                            }
                            kernels::scalar::ycbcr_to_packed_row(ptr[0] + x, cb_i8, cr_i8,
                                                                 pack_dst + static_cast<size_t>(x) * bpp, cnt, pack_fmt);
                        }
                    }
                } else {
                    if (kernels) {
                        kernels->cmyk_to_packed(ptr[0], ptr[1], ptr[2], ptr[3], pack_dst, p.width, pack_fmt,
                                                info.color_space == ColorSpace::Ycck, info.has_adobe_app14);
                    } else {
                        kernels::scalar::cmyk_to_packed_row(ptr[0], ptr[1], ptr[2], ptr[3], pack_dst, p.width, pack_fmt,
                                                            info.color_space == ColorSpace::Ycck, info.has_adobe_app14);
                    }
                }
                if (expand16) {
                    const uint32_t elems = p.width * (dst.format == PixelFormat::RGB48 ? 3u : 1u);
                    if (kernels) {
                        kernels->expand_u8_to_u16(ws.pack_buf, out, elems);
                    } else {
                        for (uint32_t j = 0u; j < elems; ++j) {
                            const uint16_t v16 = static_cast<uint16_t>(ws.pack_buf[j]) * 257u;
                            std::memcpy(out + static_cast<size_t>(j) * 2u, &v16, 2u);
                        }
                    }
                }
            }
            if (kernels && !expand16 && opt.use_non_temporal_stores && info.num_components == 1u) {
                kernels->nt_fence();
            }
        }
    };

    if (stripes == 1u) run_stripe(0u, 1u);
    else exec->parallel_for(stripes, [](void* ctx, uint32_t first, uint32_t last, uint32_t) noexcept {
        (*static_cast<decltype(run_stripe)*>(ctx))(first, last);
    }, &run_stripe);

    return stopped.load(std::memory_order_relaxed) ? ErrorCode::Cancelled : ErrorCode::Ok;
}

struct ComponentRows16 {
    using TransformRow16 = void (*)(const int16_t*, uint32_t, const QuantTableData&, uint16_t*, size_t) noexcept;
    const ComponentCoeffs* coeffs{};
    const QuantTableData* quant{};
    TransformRow16 simd{};
    CompScalePlan plan{};
    uint16_t* storage{};
    uint32_t tags[2]{UINT32_MAX, UINT32_MAX};

    const uint16_t* row(uint32_t y) noexcept {
        const uint32_t block_y = y / plan.dct_size;
        const auto slot = block_y % 2u;
        uint16_t* data = storage + static_cast<size_t>(slot) * plan.strip_w * plan.dct_size;
        if (tags[slot] != block_y) {
            const auto* blocks = coeffs->blocks + static_cast<size_t>(block_y) * coeffs->mcu_blocks_h * 64u;
            if (simd) {
                simd(blocks, coeffs->blocks_h, *quant, data, plan.strip_w);
            } else {
                for (unsigned x = 0; x < coeffs->blocks_h; ++x) {
                    kernels::scalar::idct_block_islow_12bit_u16(
                        blocks + 64u * x, quant->values, data + static_cast<size_t>(x) * plan.dct_size,
                        plan.strip_w, plan.dct_size);
                }
            }
            tags[slot] = block_y;
        }
        return data + static_cast<size_t>(y % plan.dct_size) * plan.strip_w;
    }

    uint16_t sample(uint32_t x, uint32_t y, bool fancy) noexcept {
        const auto h = plan.eff_h_upsample, v = plan.eff_v_upsample;
        const uint32_t cx = x / h, cy = y / v;
        const uint16_t* cur = row(cy);
        if (!fancy || h > 2u || v > 2u || (h == 2u && plan.comp_out_w <= 2u)) return cur[cx];
        const auto nx = (x & 1u) ? (std::min)(cx + 1u, plan.comp_out_w - 1u) : cx - (cx != 0u);
        if (v == 1u) {
            if (h == 1u) return cur[cx];
            return static_cast<uint16_t>((3 * int32_t{cur[cx]} + int32_t{cur[nx]} + 1 + static_cast<int32_t>(x & 1u)) >> 2);
        }
        const auto ny = (y & 1u) ? (std::min)(cy + 1u, plan.comp_out_h - 1u) : cy - (cy != 0u);
        const uint16_t* neighbor = row(ny);
        const int32_t center = 3 * int32_t{cur[cx]} + int32_t{neighbor[cx]};
        if (h == 1u) return static_cast<uint16_t>((center + 1 + static_cast<int32_t>(y & 1u)) >> 2);
        const int32_t side = 3 * int32_t{cur[nx]} + int32_t{neighbor[nx]};
        return static_cast<uint16_t>((3 * center + side + 8 - static_cast<int32_t>(x & 1u)) >> 4);
    }
};

struct RowWorkspace16 {
    ComponentRows16 samples[4]{};
    uint16_t* row_buf[4]{};

    bool allocate(LeasedArena& arena, const ParsedFrame& frame, const ComponentCoeffs coeffs[4],
                  const CompScalePlan plan[4], const HostSurface& dst,
                  const kernels::common::BufferedKernels* kernels, uint8_t active_comps, bool semi) noexcept {
        const auto& info = frame.info;
        for (uint8_t c = 0; c < active_comps; ++c) {
            auto& plane = samples[c];
            plane.coeffs = coeffs + c;
            plane.quant = &frame.comp_latched_q[c];
            plane.simd = kernels ? kernels->idct_u12[std::countr_zero(static_cast<unsigned>(plan[c].dct_size))] : nullptr;
            plane.plan = plan[c];
            plane.storage = arena.alloc_array<uint16_t>(static_cast<size_t>(plan[c].strip_w) * plan[c].dct_size * 2u, 64);
            if (!plane.storage) return false;
            if (!semi && dst.format != PixelFormat::PlanarYCbCr8 &&
                (plan[c].eff_h_upsample > 1u || plan[c].eff_v_upsample > 1u)) {
                row_buf[c] = arena.alloc_array<uint16_t>(info.scaled_width, 64);
                if (!row_buf[c]) return false;
            }
        }
        return true;
    }
};

inline uint16_t expand_u12_to_u16(int32_t v12) noexcept {
    const uint32_t c = static_cast<uint32_t>(std::clamp<int32_t>(v12, 0, 4095));
    return static_cast<uint16_t>((c << 4) | (c >> 8));
}

inline uint8_t shrink_u12_to_u8(int32_t v12) noexcept {
    const int32_t c = std::clamp<int32_t>(v12, 0, 4095);
    return static_cast<uint8_t>(c >> 4);
}

ErrorCode reconstruct_12bit(const ParsedFrame& frame, const ComponentCoeffs coeffs[4],
                            const CompScalePlan plan[4], const DecodeOptions& opt,
                            LeasedArena& arena, HostSurface& dst,
                            const kernels::common::BufferedKernels* kernels = nullptr,
                            IExecutor* exec = nullptr) noexcept {
    const auto& info = frame.info;
    const auto& r = opt.region;
    const bool semi = layout_detail::semi_planar(dst.format);
    const bool skip_chroma_for_gray = !semi && dst.format != PixelFormat::PlanarYCbCr8 &&
        info.num_components == 3u && info.color_space == ColorSpace::YCbCr &&
        (dst.format == PixelFormat::Gray8 || dst.format == PixelFormat::Gray16);
    const uint8_t active_comps = skip_chroma_for_gray ? 1u : info.num_components;

    RowWorkspace16 single{};
    if (!single.allocate(arena, frame, coeffs, plan, dst, kernels, active_comps, semi)) {
        return arena.is_external_lease() ? ErrorCode::InsufficientScratch : ErrorCode::OutOfMemory;
    }

    const uint32_t full_h = dst.planes[0].height;
    const uint32_t units = semi ? (full_h + 1u) / 2u : full_h;
    uint32_t stripes = 1u;
    if (exec && exec->max_concurrency() > 1u && full_h >= 32u) {
        const uint32_t max_from_units = (dst.format == PixelFormat::PlanarYCbCr8) ? (full_h / 16u) : (units / 8u);
        stripes = (std::max)(1u, (std::min)({exec->max_concurrency(), (std::max)(1u, max_from_units), ThreadPoolExecutor::kMaxThreads}));
    }

    RowWorkspace16* workers = &single;
    if (stripes > 1u) {
        const auto after_single = arena.save_checkpoint();
        RowWorkspace16* pool_ws = arena.alloc_array<RowWorkspace16>(stripes);
        bool ready = pool_ws != nullptr;
        if (pool_ws) {
            std::construct_at(pool_ws, single);
            for (uint32_t i = 1u; i < stripes && ready; ++i) {
                ready = std::construct_at(pool_ws + i)->allocate(arena, frame, coeffs, plan, dst, kernels, active_comps, semi);
            }
        }
        if (ready) {
            workers = pool_ws;
        } else {
            arena.restore_checkpoint(after_single);
            stripes = 1u;
        }
    }

    std::atomic<bool> stopped{false};
    auto cancelled = [&]() noexcept {
        if (stopped.load(std::memory_order_relaxed)) return true;
        if (!opt.is_cancelled()) return false;
        stopped.store(true, std::memory_order_relaxed);
        return true;
    };

    if (dst.format == PixelFormat::PlanarYCbCr8) {
        const auto base = 8u / static_cast<uint32_t>(opt.scale);
        for (uint8_t c = 0; c < 3u; ++c) {
            const auto& p = dst.planes[c];
            const auto dx = uint32_t{info.components[c].h_samp} * plan[c].dct_size;
            const auto dy = uint32_t{info.components[c].v_samp} * plan[c].dct_size;
            const auto x0 = r.x * dx / (base * info.max_h_samp);
            const auto y0 = r.y * dy / (base * info.max_v_samp);
            auto run_comp = [&](uint32_t first, uint32_t last) noexcept {
                for (uint32_t i = first; i < last; ++i) {
                    const uint32_t yb = p.height * i / stripes;
                    const uint32_t ye = p.height * (i + 1u) / stripes;
                    auto& comp_rows = workers[i].samples[c];
                    for (uint32_t y = yb; y < ye; ++y) {
                        if (cancelled()) return;
                        const uint16_t* srow = comp_rows.row(y0 + y) + x0;
                        uint8_t* out = p.data + static_cast<size_t>(y) * p.stride_bytes;
                        if (kernels) kernels->shrink_u12_to_u8_row(srow, out, p.width);
                        else for (uint32_t x = 0; x < p.width; ++x) out[x] = shrink_u12_to_u8(srow[x]);
                    }
                }
            };
            if (stripes == 1u) run_comp(0u, 1u);
            else exec->parallel_for(stripes, [](void* ctx, uint32_t first, uint32_t last, uint32_t) noexcept {
                (*static_cast<decltype(run_comp)*>(ctx))(first, last);
            }, &run_comp);
            if (stopped.load(std::memory_order_relaxed)) return ErrorCode::Cancelled;
        }
        return ErrorCode::Ok;
    }

    const auto& p = dst.planes[0];
    const bool fancy = opt.upsample == UpsampleMode::Fancy && opt.scale != ScaleFactor::Scale1_8;

    auto upsample_row16 = [&](RowWorkspace16& ws, uint8_t c, uint32_t gy) noexcept -> const uint16_t* {
        auto& s = ws.samples[c];
        const uint8_t h = s.plan.eff_h_upsample;
        const uint8_t v = s.plan.eff_v_upsample;
        if (h == 1u && v == 1u) {
            return s.row(gy) + r.x;
        }
        uint16_t* tmp = ws.row_buf[c];
        const uint32_t out_w = info.scaled_width;
        const uint32_t in_w = s.plan.comp_out_w;
        const uint32_t cy = gy / v;
        const uint16_t* cur = s.row(cy);
        const bool do_fancy = fancy && h <= 2u && v <= 2u && !(h == 2u && in_w <= 2u);
        if (h <= 2u && v <= 2u && !do_fancy) {
            if (kernels) {
                kernels->upsample_box_u16(cur, tmp, in_w, out_w, h);
            } else if (h == 1u) {
                const uint32_t copy_w = (std::min)(in_w, out_w);
                std::memcpy(tmp, cur, static_cast<size_t>(copy_w) * sizeof(uint16_t));
                for (uint32_t x = copy_w; x < out_w; ++x) tmp[x] = cur[in_w - 1u];
            } else {
                uint32_t ox = 0;
                for (uint32_t x = 0; x < in_w && ox < out_w; ++x) {
                    const uint16_t val = cur[x];
                    for (uint8_t rep = 0; rep < h && ox < out_w; ++rep) tmp[ox++] = val;
                }
            }
            return tmp + r.x;
        }
        if (do_fancy && v == 1u) {
            if (kernels) {
                kernels->upsample_h2v1_fancy_u16(cur, tmp, in_w, out_w);
            } else if (in_w == 1u) {
                tmp[0] = cur[0];
                if (out_w > 1u) tmp[1] = cur[0];
            } else {
                tmp[0] = cur[0];
                if (out_w > 1u) tmp[1] = static_cast<uint16_t>((3 * int32_t{cur[0]} + int32_t{cur[1]} + 2) >> 2);
                for (uint32_t x = 1u; x + 1u < in_w; ++x) {
                    const int32_t cv = cur[x];
                    const uint32_t ox = x * 2u;
                    if (ox < out_w) tmp[ox] = static_cast<uint16_t>((3 * cv + int32_t{cur[x - 1u]} + 1) >> 2);
                    if (ox + 1u < out_w) tmp[ox + 1u] = static_cast<uint16_t>((3 * cv + int32_t{cur[x + 1u]} + 2) >> 2);
                }
                const uint32_t lx = in_w - 1u;
                const uint32_t lox = lx * 2u;
                if (lox < out_w) tmp[lox] = static_cast<uint16_t>((3 * int32_t{cur[lx]} + int32_t{cur[lx - 1u]} + 1) >> 2);
                if (lox + 1u < out_w) tmp[lox + 1u] = cur[lx];
            }
            return tmp + r.x;
        }
        if (do_fancy && v == 2u) {
            const uint32_t ny = (gy & 1u) ? (std::min)(cy + 1u, s.plan.comp_out_h - 1u) : cy - (cy != 0u);
            const uint16_t* nbr = s.row(ny);
            if (h == 1u) {
                const uint32_t cw = (std::min)(in_w, out_w);
                if (kernels) {
                    kernels->upsample_h1v2_fancy_u16(cur, nbr, tmp, cw, (gy & 1u) != 0u);
                } else {
                    const int32_t bias = (gy & 1u) ? 2 : 1;
                    for (uint32_t x = 0; x < cw; ++x) {
                        tmp[x] = static_cast<uint16_t>((3 * int32_t{cur[x]} + int32_t{nbr[x]} + bias) >> 2);
                    }
                }
                for (uint32_t x = cw; x < out_w && cw > 0u; ++x) tmp[x] = tmp[cw - 1u];
            } else {
                if (kernels) {
                    kernels->upsample_h2v2_fancy_u16(cur, nbr, tmp, in_w, out_w);
                } else {
                    int32_t s_prev = 3 * int32_t{cur[0]} + int32_t{nbr[0]};
                    int32_t s_cur = s_prev;
                    int32_t s_next = 3 * int32_t{cur[1]} + int32_t{nbr[1]};
                    tmp[0] = static_cast<uint16_t>((3 * s_cur + s_prev + 8) >> 4);
                    if (out_w > 1u) tmp[1] = static_cast<uint16_t>((3 * s_cur + s_next + 7) >> 4);
                    for (uint32_t x = 1u; x + 1u < in_w; ++x) {
                        s_prev = s_cur;
                        s_cur = s_next;
                        s_next = 3 * int32_t{cur[x + 1u]} + int32_t{nbr[x + 1u]};
                        const uint32_t ox = x * 2u;
                        if (ox < out_w) tmp[ox] = static_cast<uint16_t>((3 * s_cur + s_prev + 8) >> 4);
                        if (ox + 1u < out_w) tmp[ox + 1u] = static_cast<uint16_t>((3 * s_cur + s_next + 7) >> 4);
                    }
                    const uint32_t lx = in_w - 1u;
                    s_prev = s_cur;
                    s_cur = s_next;
                    const uint32_t lox = lx * 2u;
                    if (lox < out_w) tmp[lox] = static_cast<uint16_t>((3 * s_cur + s_prev + 8) >> 4);
                    if (lox + 1u < out_w) tmp[lox + 1u] = static_cast<uint16_t>((3 * s_cur + s_cur + 7) >> 4);
                }
            }
            return tmp + r.x;
        }
        for (uint32_t x = 0; x < p.width; ++x) tmp[x] = s.sample(r.x + x, gy, fancy);
        return tmp;
    };

    auto ycbcr12_to_rgb12 = [](int32_t y_v, int32_t cb_v, int32_t cr_v,
                               int32_t& r_o, int32_t& g_o, int32_t& b_o) noexcept {
        const int64_t yy = y_v;
        const int64_t cbb = cb_v - 2048;
        const int64_t crr = cr_v - 2048;
        r_o = static_cast<int32_t>(std::clamp<int64_t>(yy + ((91881 * crr + 32768) >> 16), 0, 4095));
        g_o = static_cast<int32_t>(std::clamp<int64_t>(yy + ((-22554 * cbb - 46802 * crr + 32768) >> 16), 0, 4095));
        b_o = static_cast<int32_t>(std::clamp<int64_t>(yy + ((116130 * cbb + 32768) >> 16), 0, 4095));
    };

    auto run_stripe = [&](uint32_t first, uint32_t last) noexcept {
        for (uint32_t i = first; i < last; ++i) {
            RowWorkspace16& ws = workers[i];
            const uint32_t y_begin = (semi ? 2u : 1u) * (units * i / stripes);
            const uint32_t y_end = (std::min)(p.height, (semi ? 2u : 1u) * (units * (i + 1u) / stripes));
            for (uint32_t y = y_begin; y < y_end; ++y) {
                if (cancelled()) return;
                const uint32_t gy = r.y + y;
                uint8_t* out = p.data + static_cast<size_t>(y) * p.stride_bytes;
                if (semi) {
                    const uint16_t* yr = ws.samples[0].row(gy) + r.x;
                    if (kernels) kernels->shrink_u12_to_u8_row(yr, out, p.width);
                    else for (uint32_t x = 0; x < p.width; ++x) out[x] = shrink_u12_to_u8(yr[x]);
                    if (y & 1u) continue;
                    const auto& uv = dst.planes[1];
                    uint8_t* uv_out = uv.data + static_cast<size_t>(y / 2u) * uv.stride_bytes;
                    if (info.num_components == 1u || skip_chroma_for_gray) {
                        std::memset(uv_out, 128, uv.width);
                        continue;
                    }
                    for (uint32_t x = 0; x < p.width; x += 2u) {
                        const uint32_t gx = r.x + x;
                        const uint32_t right = (std::min)(gx + 1u, info.scaled_width - 1u);
                        const uint32_t bottom = (std::min)(gy + 1u, info.scaled_height - 1u);
                        for (unsigned c = 1u; c <= 2u; ++c) {
                            auto& cp = ws.samples[c];
                            const int32_t sum = shrink_u12_to_u8(cp.sample(gx, gy, false)) +
                                                shrink_u12_to_u8(cp.sample(right, gy, false)) +
                                                shrink_u12_to_u8(cp.sample(gx, bottom, false)) +
                                                shrink_u12_to_u8(cp.sample(right, bottom, false));
                            uv_out[x + ((c - 1u) ^ static_cast<uint32_t>(dst.format == PixelFormat::NV21))] =
                                static_cast<uint8_t>((sum + 2) >> 2);
                        }
                    }
                    continue;
                }

                const uint16_t* ptr[4]{};
                for (uint8_t c = 0; c < active_comps; ++c) ptr[c] = upsample_row16(ws, c, gy);

                if (kernels && info.num_components != 4u && dst.format != PixelFormat::CMYK32) {
                    if (skip_chroma_for_gray || (info.num_components == 1u &&
                        (dst.format == PixelFormat::Gray8 || dst.format == PixelFormat::Gray16))) {
                        if (dst.format == PixelFormat::Gray16) {
                            kernels->expand_u12_to_u16_row(ptr[0], out, p.width);
                        } else {
                            kernels->shrink_u12_to_u8_row(ptr[0], out, p.width);
                        }
                    } else if (info.num_components == 1u || info.color_space == ColorSpace::Rgb) {
                        const uint16_t* p1 = (info.num_components == 1u) ? ptr[0] : ptr[1];
                        const uint16_t* p2 = (info.num_components == 1u) ? ptr[0] : ptr[2];
                        kernels->rgb12_to_packed(ptr[0], p1, p2, out, p.width, dst.format);
                    } else {
                        kernels->ycbcr12_to_packed(ptr[0], ptr[1], ptr[2], out, p.width, dst.format);
                    }
                    continue;
                }

                for (uint32_t x = 0; x < p.width; ++x) {
                    int32_t rgb[3]{};
                    if (info.num_components == 1u || skip_chroma_for_gray) {
                        rgb[0] = rgb[1] = rgb[2] = ptr[0][x];
                    } else if (info.color_space == ColorSpace::Rgb) {
                        rgb[0] = ptr[0][x]; rgb[1] = ptr[1][x]; rgb[2] = ptr[2][x];
                    } else if (info.num_components == 3u) {
                        ycbcr12_to_rgb12(ptr[0][x], ptr[1][x], ptr[2][x], rgb[0], rgb[1], rgb[2]);
                    } else {
                        uint8_t ink8[4]{
                            shrink_u12_to_u8(ptr[0][x]), shrink_u12_to_u8(ptr[1][x]),
                            shrink_u12_to_u8(ptr[2][x]), shrink_u12_to_u8(ptr[3][x])
                        };
                        if (info.color_space == ColorSpace::Ycck) {
                            int32_t r0 = 0, g0 = 0, b0 = 0;
                            ycbcr12_to_rgb12(ptr[0][x], ptr[1][x], ptr[2][x], r0, g0, b0);
                            ink8[0] = static_cast<uint8_t>(255u - shrink_u12_to_u8(r0));
                            ink8[1] = static_cast<uint8_t>(255u - shrink_u12_to_u8(g0));
                            ink8[2] = static_cast<uint8_t>(255u - shrink_u12_to_u8(b0));
                        }
                        if (dst.format == PixelFormat::CMYK32) {
                            std::memcpy(out + static_cast<size_t>(x) * 4u, ink8, 4u);
                            continue;
                        }
                        const uint32_t k = info.has_adobe_app14 ? ink8[3] : (255u - ink8[3]);
                        for (unsigned i2 = 0; i2 < 3u; ++i2) {
                            const uint32_t cval = info.has_adobe_app14 ? ink8[i2] : (255u - ink8[i2]);
                            const uint8_t u8 = static_cast<uint8_t>((cval * k + 127u) / 255u);
                            rgb[i2] = (static_cast<int32_t>(u8) * 4095 + 127) / 255;
                        }
                    }

                    switch (dst.format) {
                        case PixelFormat::RGB48: {
                            const uint16_t out16[3]{
                                expand_u12_to_u16(rgb[0]), expand_u12_to_u16(rgb[1]), expand_u12_to_u16(rgb[2])
                            };
                            std::memcpy(out + static_cast<size_t>(x) * 6u, out16, 6u);
                            break;
                        }
                        case PixelFormat::Gray16: {
                            const int32_t luma = (info.num_components == 1u) ? rgb[0]
                                : ((info.color_space == ColorSpace::YCbCr) ? static_cast<int32_t>(ptr[0][x])
                                   : static_cast<int32_t>((19595LL * rgb[0] + 38470LL * rgb[1] + 7471LL * rgb[2] + 32768LL) >> 16));
                            const uint16_t v16 = expand_u12_to_u16(luma);
                            std::memcpy(out + static_cast<size_t>(x) * 2u, &v16, 2u);
                            break;
                        }
                        case PixelFormat::Gray8: {
                            const int32_t luma = (info.num_components == 1u) ? rgb[0]
                                : ((info.color_space == ColorSpace::YCbCr) ? static_cast<int32_t>(ptr[0][x])
                                   : static_cast<int32_t>((19595LL * rgb[0] + 38470LL * rgb[1] + 7471LL * rgb[2] + 32768LL) >> 16));
                            out[x] = shrink_u12_to_u8(luma);
                            break;
                        }
                        case PixelFormat::RGB24: {
                            uint8_t* dp = out + static_cast<size_t>(x) * 3u;
                            dp[0] = shrink_u12_to_u8(rgb[0]); dp[1] = shrink_u12_to_u8(rgb[1]); dp[2] = shrink_u12_to_u8(rgb[2]);
                            break;
                        }
                        case PixelFormat::BGR24: {
                            uint8_t* dp = out + static_cast<size_t>(x) * 3u;
                            dp[0] = shrink_u12_to_u8(rgb[2]); dp[1] = shrink_u12_to_u8(rgb[1]); dp[2] = shrink_u12_to_u8(rgb[0]);
                            break;
                        }
                        case PixelFormat::RGBA32: {
                            uint8_t* dp = out + static_cast<size_t>(x) * 4u;
                            dp[0] = shrink_u12_to_u8(rgb[0]); dp[1] = shrink_u12_to_u8(rgb[1]); dp[2] = shrink_u12_to_u8(rgb[2]); dp[3] = 255u;
                            break;
                        }
                        case PixelFormat::BGRA32: {
                            uint8_t* dp = out + static_cast<size_t>(x) * 4u;
                            dp[0] = shrink_u12_to_u8(rgb[2]); dp[1] = shrink_u12_to_u8(rgb[1]); dp[2] = shrink_u12_to_u8(rgb[0]); dp[3] = 255u;
                            break;
                        }
                        case PixelFormat::CMYK32:
                        case PixelFormat::PlanarYCbCr8:
                        case PixelFormat::NV12:
                        case PixelFormat::NV21:
                            break;
                    }
                }
            }
        }
    };

    if (stripes == 1u) run_stripe(0u, 1u);
    else exec->parallel_for(stripes, [](void* ctx, uint32_t first, uint32_t last, uint32_t) noexcept {
        (*static_cast<decltype(run_stripe)*>(ctx))(first, last);
    }, &run_stripe);

    return stopped.load(std::memory_order_relaxed) ? ErrorCode::Cancelled : ErrorCode::Ok;
}

#if defined(LITEJPEG_HAS_X86_SIMD) || defined(LITEJPEG_HAS_ARM_NEON) || defined(LITEJPEG_HAS_ARM_SVE2) || \
    defined(LITEJPEG_HAS_WASM_SIMD128) || defined(LITEJPEG_HAS_RISCV_RVV)
struct BufferedWorkspace {
    uint8_t* samples = nullptr;
    int8_t* cur[3]{};
    int8_t* next[3]{};
    int8_t* prev_row[3]{};
};

struct BufferedReconstruction {
    const kernels::common::BufferedKernels& isa;
    const ParsedFrame& frame;
    const ComponentCoeffs* coeffs;
    const DecodeOptions& opt;
    HostSurface& dst;
    CompScalePlan plan[4]{};
    bool fancy = false;
    bool vertical_halo = false;
    size_t packed_stride = 0;
    mutable std::atomic<bool> stopped{false};

    bool cancelled() const noexcept {
        if (stopped.load(std::memory_order_relaxed)) return true;
        if (!opt.is_cancelled()) return false;
        stopped.store(true, std::memory_order_relaxed);
        return true;
    }

    bool planar() const noexcept { return dst.format == PixelFormat::PlanarYCbCr8; }
    bool packed_color() const noexcept {
        return !planar() && frame.info.num_components == 3 && dst.format != PixelFormat::Gray8;
    }

    bool prepare() noexcept {
        const ImageInfo& info = frame.info;
        if ((info.num_components != 1 && info.num_components != 3) ||
            info.color_space == ColorSpace::Rgb ||
            (planar() && (info.num_components != 3 || info.color_space != ColorSpace::YCbCr))) {
            return false;
        }
        compute_scale_plan(info, opt.scale, plan);
        if (!planar() && info.num_components == 3) {
            const auto& cb = plan[1];
            const auto& cr = plan[2];
            const uint32_t h = cb.eff_h_upsample;
            const uint32_t v = cb.eff_v_upsample;
            if (h != cr.eff_h_upsample || v != cr.eff_v_upsample ||
                cb.comp_out_w != cr.comp_out_w || cb.comp_out_h != cr.comp_out_h ||
                (h != 1 && h != 2) || (v != 1 && v != 2) || (h == 1 && v == 2) ||
                cb.comp_out_w * h < info.scaled_width || cb.comp_out_h * v < info.scaled_height) {
                return false;
            }
            fancy = h == 2 && opt.upsample == UpsampleMode::Fancy &&
                    8u / static_cast<uint32_t>(opt.scale) > 1u && cb.comp_out_w > 2u;
            vertical_halo = fancy && v == 2;
        }
        packed_stride = dst.planes[0].stride_bytes ? dst.planes[0].stride_bytes :
            static_cast<size_t>(info.scaled_width) * pixel_format_bpp(dst.format);
        return true;
    }

    bool allocate(LeasedArena& arena, BufferedWorkspace& work) const noexcept {
        auto strip_bytes = [&](uint8_t c) noexcept {
            return static_cast<size_t>(plan[c].strip_w) * plan[c].strip_h;
        };
        size_t bytes = strip_bytes(0);
        if (planar()) bytes = std::max({bytes, strip_bytes(1), strip_bytes(2)});
        work.samples = arena.alloc_array<uint8_t>(bytes);
        if (!work.samples) return false;
        if (packed_color()) {
            for (uint8_t c = 1; c < 3; ++c) {
                work.cur[c] = arena.alloc_array<int8_t>(strip_bytes(c));
                if (!work.cur[c]) return false;
                if (vertical_halo) {
                    work.next[c] = arena.alloc_array<int8_t>(strip_bytes(c));
                    work.prev_row[c] = arena.alloc_array<int8_t>(plan[c].strip_w);
                    if (!work.next[c] || !work.prev_row[c]) return false;
                }
            }
        }
        return true;
    }

    template <typename T>
    void reconstruct_strip(uint8_t c, uint32_t my, T* out) const noexcept {
        const auto& cc = coeffs[c];
        const auto& cp = plan[c];
        const auto& qt = frame.comp_latched_q[c];
        const uint8_t vs = frame.info.components[c].v_samp;
        const uint32_t first_by = my * vs;
        constexpr bool signed_chroma = std::is_same_v<T, int8_t>;
        const bool use_ifast = (opt.idct == IdctMode::IFast && cp.dct_size == 8u);
        for (uint32_t sy = 0; sy < vs && first_by + sy < cc.mcu_blocks_v; ++sy) {
            const int16_t* blocks = cc.blocks + static_cast<size_t>(first_by + sy) * cc.mcu_blocks_h * 64u;
            T* row = out + static_cast<size_t>(sy) * cp.dct_size * cp.strip_w;
            if constexpr (signed_chroma) {
                const auto fn = use_ifast ? isa.idct_ifast_i8 : isa.idct_i8[std::countr_zero(static_cast<unsigned>(cp.dct_size))];
                fn(blocks, cc.mcu_blocks_h, qt, row, cp.strip_w);
            } else {
                const auto fn = use_ifast ? isa.idct_ifast_u8 : isa.idct_u8[std::countr_zero(static_cast<unsigned>(cp.dct_size))];
                fn(blocks, cc.mcu_blocks_h, qt, row, cp.strip_w);
            }
        }
    }

    void emit_plane(uint8_t c, uint32_t my, const uint8_t* strip) const noexcept {
        const auto& cp = plan[c];
        const uint32_t y = my * cp.strip_h;
        const uint32_t width = planar() ? cp.comp_out_w : frame.info.scaled_width;
        const uint32_t height = planar() ? cp.comp_out_h : frame.info.scaled_height;
        if (y >= height) return;
        const HostPlane& plane = dst.planes[c];
        const size_t stride = planar() ? (plane.stride_bytes ? plane.stride_bytes : width) : packed_stride;
        const uint32_t rows = std::min(cp.strip_h, height - y);
        for (uint32_t r = 0; r < rows; ++r) {
            uint8_t* out = plane.data + static_cast<size_t>(y + r) * stride;
            const uint8_t* samples = strip + static_cast<size_t>(r) * cp.strip_w;
            if (planar()) std::memcpy(out, samples, width);
            else isa.gray(samples, out, width, dst.format, 0u, width, opt.use_non_temporal_stores);
        }
    }

    void emit_color(uint32_t my, const BufferedWorkspace& work) const noexcept {
        const uint32_t y_base = my * plan[0].strip_h;
        const uint32_t rows = std::min(plan[0].strip_h, frame.info.scaled_height - y_base);
        const auto& cp = plan[1];
        const uint32_t strides[3]{0, cp.strip_w, plan[2].strip_w};
        const uint32_t heights[3]{0, cp.strip_h, plan[2].strip_h};
        // Only the bottom (odd-phase) scanline can need a sample from the next strip.
        const bool cross_strip = vertical_halo && rows == plan[0].strip_h &&
                                 (my + 1u) * cp.strip_h < cp.comp_out_h;
        const uint32_t end = rows - static_cast<uint32_t>(cross_strip);
        isa.emit_strip(my, 0, end, work.samples, work.cur, work.prev_row, dst.planes[0].data,
                       packed_stride, y_base, plan[0].strip_w, cp.eff_h_upsample, cp.eff_v_upsample,
                       fancy, cp.comp_out_w, cp.comp_out_h, frame.info.scaled_width,
                       strides, heights, dst.format, opt.use_non_temporal_stores);
        if (cross_strip) {
            const int8_t* cb = work.cur[1] + static_cast<size_t>(heights[1] - 1u) * strides[1];
            const int8_t* cr = work.cur[2] + static_cast<size_t>(heights[2] - 1u) * strides[2];
            isa.h2v2_fancy(work.samples + static_cast<size_t>(end) * plan[0].strip_w,
                           cb, work.next[1], cr, work.next[2],
                           dst.planes[0].data + static_cast<size_t>(y_base + end) * packed_stride,
                           cp.comp_out_w, frame.info.scaled_width, dst.format,
                           0u, cp.comp_out_w, opt.use_non_temporal_stores);
        }
    }

    void run(uint8_t plane, uint32_t begin, uint32_t end, uint32_t mcu_rows,
             BufferedWorkspace& work) const noexcept {
        if (!packed_color()) {
            for (uint32_t my = begin; my < end; ++my) {
                if (cancelled()) return;
                reconstruct_strip(plane, my, work.samples);
                emit_plane(plane, my, work.samples);
            }
            return;
        }
        auto save_last_row = [&](uint8_t c) noexcept {
            const auto& cp = plan[c];
            std::memcpy(work.prev_row[c], work.cur[c] + static_cast<size_t>(cp.strip_h - 1) * cp.strip_w,
                        cp.strip_w);
        };
        if (vertical_halo) {
            for (uint8_t c = 1; c < 3; ++c) {
                if (begin) {
                    reconstruct_strip(c, begin - 1u, work.cur[c]);
                    save_last_row(c);
                }
                reconstruct_strip(c, begin, work.cur[c]);
            }
        }
        for (uint32_t my = begin; my < end; ++my) {
            if (cancelled()) return;
            reconstruct_strip(0, my, work.samples);
            for (uint8_t c = 1; c < 3; ++c) {
                if (!vertical_halo) reconstruct_strip(c, my, work.cur[c]);
                else if (my + 1 < mcu_rows) reconstruct_strip(c, my + 1u, work.next[c]);
            }
            emit_color(my, work);
            if (vertical_halo && my + 1 < end) {
                for (uint8_t c = 1; c < 3; ++c) {
                    save_last_row(c);
                    std::swap(work.cur[c], work.next[c]);
                }
            }
        }
    }
};
#endif

} // namespace

} // namespace litejpeg::runtime_detail

namespace litejpeg {

#if defined(LITEJPEG_HAS_X86_SIMD) || defined(LITEJPEG_HAS_ARM_NEON) || defined(LITEJPEG_HAS_ARM_SVE2) || \
    defined(LITEJPEG_HAS_WASM_SIMD128) || defined(LITEJPEG_HAS_RISCV_RVV)
ErrorCode kernels::common::reconstruct_buffered(const BufferedKernels& kernels, const ParsedFrame& frame,
                                           const ComponentCoeffs comp_coeffs[4], const DecodeOptions& opt,
                                           LeasedArena& arena, HostSurface& dst, IExecutor* exec) noexcept {
    using runtime_detail::BufferedReconstruction;
    using runtime_detail::BufferedWorkspace;
    if (frame.warnings & static_cast<uint32_t>(WarningFlag::NonStandardDqt16Bit)) return ErrorCode::UnsupportedFeature;
    if (runtime_detail::use_component_rows(frame.info, opt)) {
        CompScalePlan plan[4]{};
        compute_scale_plan(frame.info, opt.scale, plan);
        return runtime_detail::reconstruct_component_rows(frame, comp_coeffs, plan, opt, arena, dst, &kernels, exec);
    }
    BufferedReconstruction job{kernels, frame, comp_coeffs, opt, dst};
    if (!job.prepare()) {
        CompScalePlan plan[4]{};
        compute_scale_plan(frame.info, opt.scale, plan);
        return runtime_detail::reconstruct_component_rows(frame, comp_coeffs, plan, opt, arena, dst, &kernels, exec);
    }
    const auto& y = frame.info.components[0];
    const uint32_t rows = static_cast<uint32_t>(y.mcu_blocks_v) / y.v_samp;
    uint32_t stripes = 1;
    if (!arena.is_external_lease() && exec && rows >= 4u) {
        stripes = std::max(1u, std::min({exec->max_concurrency(), rows / 2u, ThreadPoolExecutor::kMaxThreads}));
    }
    BufferedWorkspace single{};
    BufferedWorkspace* work = &single;
    const auto before_strips = arena.save_checkpoint();
    if (!job.allocate(arena, single)) {
        arena.restore_checkpoint(before_strips);
        return ErrorCode::UnsupportedFeature;
    }
    if (stripes > 1) {
        // Retain the first complete workspace even if further allocations fail permanently.
        const auto after_single = arena.save_checkpoint();
        auto* workers = arena.alloc_array<BufferedWorkspace>(stripes);
        bool ready = workers != nullptr;
        if (workers) {
            std::construct_at(workers, single);
            for (uint32_t i = 1; i < stripes && ready; ++i) {
                ready = job.allocate(arena, *std::construct_at(workers + i));
            }
        }
        if (ready) work = workers;
        else {
            arena.restore_checkpoint(after_single);
            stripes = 1;
        }
    }
    const uint8_t planes = job.planar() ? 3u : 1u;
    for (uint8_t c = 0; c < planes; ++c) {
        auto run_stripes = [&](uint32_t first, uint32_t last) noexcept {
            for (uint32_t i = first; i < last; ++i) {
                job.run(c, rows * i / stripes, rows * (i + 1u) / stripes, rows, work[i]);
            }
            if (opt.use_non_temporal_stores) kernels.nt_fence();
        };
        if (stripes == 1) run_stripes(0, 1);
        else exec->parallel_for(stripes, [](void* ctx, uint32_t first, uint32_t last, uint32_t) noexcept {
            (*static_cast<decltype(run_stripes)*>(ctx))(first, last);
        }, &run_stripes);
    }
    return job.stopped.load(std::memory_order_relaxed) ? ErrorCode::Cancelled : ErrorCode::Ok;
}
#endif

} // namespace litejpeg

namespace litejpeg::runtime_detail {

void decode_cpu_batch_or_single(const CpuBatchContext& ctx, std::span<BatchItem> items,
                                uint32_t concurrency, bool large_batch) noexcept {
    auto options_for = [large_batch](const BatchItem& item) noexcept {
        DecodeOptions opt = item.opt;
        if (large_batch) opt.use_non_temporal_stores = true;
        return opt;
    };

    uint32_t workers = static_cast<uint32_t>(std::min<size_t>(items.size(), concurrency));
    if (workers > 1u && ctx.capacity < workers) {
        ctx.release_workers();
        size_t bytes = 0;
        if (detail::checked_mul_size(workers, sizeof(Decoder), bytes)) {
            ctx.workers = static_cast<Decoder*>(ctx.alloc.allocate(bytes, alignof(Decoder)));
        }
        if (ctx.workers) {
            for (uint32_t w = 0; w < workers; ++w) {
                new (ctx.workers + w) Decoder(&ctx.alloc, ctx.arena.policy(), inline_executor());
            }
            ctx.capacity = workers;
        }
    }
    if (!ctx.workers) workers = 1u;
    std::atomic<size_t> next_idx{0};
    auto run_worker = [&](uint32_t w) noexcept {
        Decoder& decoder = workers > 1u ? ctx.workers[w] : ctx.decoder;
        for (;;) {
            const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= items.size()) break;
            BatchItem& item = items[idx];
            const DecodeOptions item_opt = options_for(item);
            item.result = ctx.cpu_decode
                ? ctx.cpu_decode(&decoder, item.src, item.dst, item_opt, &item.info, nullptr)
                : decoder.decode(item.src, item.dst, item_opt, &item.info);
        }
    };
    if (workers <= 1u) {
        run_worker(0u);
    } else {
        ctx.exec.parallel_for(workers, [](void* p, uint32_t begin, uint32_t end, uint32_t) noexcept {
            if (begin < end) (*static_cast<decltype(run_worker)*>(p))(begin);
        }, &run_worker);
    }
}

namespace {

DecodeResult decode_cpu_body(std::span<const uint8_t> src, const ParsedFrame& frame,
                             const CompScalePlan plan[4], HostSurface* dst,
                             CoeffOutput* coeffs_out, DecodeScratch scratch,
                             LeasedArena& arena, IExecutor* exec,
                             BackendId selected, const DecodeOptions& opt) noexcept {
    DecodeResult res{};
    if (frame.info.is_lossless) {
        if (coeffs_out || !dst) {
            return {ErrorCode::UnsupportedFeature, frame.warnings};
        }
        bool concealed = false;
        return decode_lossless_frame(src, frame, opt, arena, *dst, concealed, select_buffered_kernels(selected));
    }

    const uint8_t num_comp = frame.info.num_components;
    ComponentCoeffs comp_coeffs[4]{};

    if (coeffs_out) {
        if (coeffs_out->num_planes != 0 && coeffs_out->num_planes < num_comp) {
            res.code = ErrorCode::InvalidArgument;
            return res;
        }
        coeffs_out->num_planes = num_comp;
        for (uint8_t c = 0; c < num_comp; ++c) {
            const auto& comp = frame.info.components[c];
            size_t blk_cnt = static_cast<size_t>(comp.mcu_blocks_h) * comp.mcu_blocks_v;
            if (!coeffs_out->planes[c].data || coeffs_out->planes[c].capacity_blocks < blk_cnt) {
                res.code = ErrorCode::OutputBufferTooSmall;
                return res;
            }
            std::memset(coeffs_out->planes[c].data, 0, blk_cnt * 64u * sizeof(int16_t));
            coeffs_out->planes[c].blocks_h = comp.blocks_h;
            coeffs_out->planes[c].blocks_v = comp.blocks_v;
            comp_coeffs[c].blocks       = coeffs_out->planes[c].data;
            comp_coeffs[c].blocks_h     = comp.blocks_h;
            comp_coeffs[c].blocks_v     = comp.blocks_v;
            comp_coeffs[c].mcu_blocks_h = comp.mcu_blocks_h;
            comp_coeffs[c].mcu_blocks_v = comp.mcu_blocks_v;
        }
    } else {
        for (uint8_t c = 0; c < num_comp; ++c) {
            const auto& comp = frame.info.components[c];
            size_t blk_cnt = 0;
            size_t ints_cnt = 0;
            if (!detail::checked_mul_size(comp.mcu_blocks_h, comp.mcu_blocks_v, blk_cnt) ||
                !detail::checked_mul_size(blk_cnt, 64u, ints_cnt)) {
                res.code = ErrorCode::LimitExceeded;
                return res;
            }
            int16_t* buf = arena.alloc_array<int16_t>(ints_cnt, 64);
            if (!buf) {
                res.code = scratch.external ? ErrorCode::InsufficientScratch : ErrorCode::OutOfMemory;
                return res;
            }
            std::memset(buf, 0, ints_cnt * sizeof(int16_t));
            comp_coeffs[c].blocks       = buf;
            comp_coeffs[c].blocks_h     = comp.blocks_h;
            comp_coeffs[c].blocks_v     = comp.blocks_v;
            comp_coeffs[c].mcu_blocks_h = comp.mcu_blocks_h;
            comp_coeffs[c].mcu_blocks_v = comp.mcu_blocks_v;
        }
    }

    uint32_t max_block_y[4]{};
    const uint32_t* stop_by = nullptr;
    if (!coeffs_out && !opt.region.empty() && frame.info.scaled_height > 0u) {
        const uint32_t max_scaled_y =
            (std::min)(opt.region.y + opt.region.height + 1u, frame.info.scaled_height) - 1u;
        for (uint8_t c = 0; c < num_comp; ++c) {
            const uint32_t max_cy = max_scaled_y / plan[c].eff_v_upsample + 1u;
            const uint32_t max_bv = comp_coeffs[c].blocks_v > 0u ? (comp_coeffs[c].blocks_v - 1u) : 0u;
            max_block_y[c] = (std::min)(max_cy / plan[c].dct_size, max_bv);
        }
        stop_by = max_block_y;
    }

    bool concealed = false;
    res = frame.info.is_arithmetic
        ? decode_scans_arithmetic(src, frame, opt, comp_coeffs, concealed, stop_by)
        : decode_scans_scalar(src, frame, opt, comp_coeffs, concealed, stop_by);
    res.actual_backend = BackendId::Scalar;
    if (!res.ok()) {
        res.output = PublishedOutput{};
        return res;
    }

    if (coeffs_out) {
        res.output.validity   = concealed ? OutputValidity::CompleteConcealedFrame : OutputValidity::CompleteFullFrame;
        res.output.valid_rows = frame.info.height;
        res.output.total_rows = frame.info.height;
        return res;
    }

    if (frame.info.precision == 12u) {
        const auto* kernels = select_buffered_kernels(selected);
        res.code = reconstruct_12bit(frame, comp_coeffs, plan, opt, arena, *dst, kernels, exec);
        if (res.ok()) {
            if (kernels) res.actual_backend = selected;
            const auto rows = dst->planes[0].height;
            res.output = {concealed ? OutputValidity::CompleteConcealedFrame : OutputValidity::CompleteFullFrame, rows, rows};
        }
        return res;
    }

#if defined(LITEJPEG_HAS_X86_SIMD) || defined(LITEJPEG_HAS_ARM_NEON) || \
    defined(LITEJPEG_HAS_WASM_SIMD128) || defined(LITEJPEG_HAS_RISCV_RVV)
    ErrorCode reconstructed = ErrorCode::UnsupportedFeature;
#if defined(LITEJPEG_HAS_X86_SIMD)
    if (selected == BackendId::Avx512) {
        reconstructed = kernels::x86::reconstruct_buffered_avx512(frame, comp_coeffs, opt, arena, *dst, exec);
    } else if (selected == BackendId::Sse41) {
        reconstructed = kernels::x86::reconstruct_buffered_sse41(frame, comp_coeffs, opt, arena, *dst, exec);
    } else if (selected == BackendId::Avx2) {
        reconstructed = kernels::x86::reconstruct_buffered_avx2(frame, comp_coeffs, opt, arena, *dst, exec);
    }
#elif defined(LITEJPEG_HAS_ARM_NEON)
#if defined(LITEJPEG_HAS_ARM_SVE2)
    if (selected == BackendId::Sve2) {
        reconstructed = kernels::arm::reconstruct_buffered_sve2(frame, comp_coeffs, opt, arena, *dst, exec);
    } else
#endif
    if (selected == BackendId::Neon) {
        reconstructed = kernels::arm::reconstruct_buffered_neon(frame, comp_coeffs, opt, arena, *dst, exec);
    }
#elif defined(LITEJPEG_HAS_WASM_SIMD128)
    if (selected == BackendId::Wasm128) {
        reconstructed = kernels::wasm::reconstruct_buffered_wasm128(frame, comp_coeffs, opt, arena, *dst, exec);
    }
#elif defined(LITEJPEG_HAS_RISCV_RVV)
    if (selected == BackendId::Rvv) {
        reconstructed = kernels::riscv::reconstruct_buffered_rvv(frame, comp_coeffs, opt, arena, *dst, exec);
    }
#endif
    if (reconstructed != ErrorCode::UnsupportedFeature && reconstructed != ErrorCode::Ok) return {reconstructed, res.warnings};
    if (reconstructed == ErrorCode::Ok) {
        res.actual_backend = selected;
        res.output.validity = concealed ? OutputValidity::CompleteConcealedFrame : OutputValidity::CompleteFullFrame;
        res.output.valid_rows = dst->planes[0].height;
        res.output.total_rows = dst->planes[0].height;
        return res;
    }
#endif

    res.code = reconstruct_component_rows(frame, comp_coeffs, plan, opt, arena, *dst, nullptr, exec);
    if (res.ok()) {
        const auto rows = dst->planes[0].height;
        res.output = {concealed ? OutputValidity::CompleteConcealedFrame : OutputValidity::CompleteFullFrame, rows, rows};
    }
    return res;
}

} // anonymous namespace

DecodeResult decode_cpu(std::span<const uint8_t> src, HostSurface* dst, CoeffOutput* coeffs_out,
                        DecodeScratch scratch, LeasedArena& arena, IExecutor* exec, BackendId selected,
                        const DecodeOptions& opt, ImageInfo* out_info, DecodeProfileStats* out_stats,
                        DecoderImpl* owner) noexcept {
    DecodeResult res{};
    const bool try_streaming = dst != nullptr && supports_streaming(selected, opt);

    ParsedFrame frame{};
    if (try_streaming) {
        size_t entropy_start = 0;
        FirstScanParseState first_state{};
        res = parse_jpeg_first_scan(src, opt, arena, frame, entropy_start, &first_state);
        if (!res.ok()) {
            return res;
        }
        if (!frame.deferred_height && frame.scans_head &&
            frame.scans_head->num_components == frame.info.num_components &&
            !frame.info.is_arithmetic && !frame.info.is_lossless &&
            frame.info.precision == 8u &&
            !(frame.warnings & static_cast<uint32_t>(WarningFlag::NonStandardDqt16Bit)) &&
            is_supported_streaming_sampling(frame.info) &&
            (dst->format != PixelFormat::PlanarYCbCr8 ||
             (frame.info.num_components == 3 && frame.info.color_space == ColorSpace::YCbCr))) {
            if (out_info) {
                *out_info = frame.info;
            }
            CompScalePlan plan[4]{};
            compute_scale_plan(frame.info, opt.scale, plan);
            DecodeResult gr = validate_output_geometry(frame.info, plan, opt.scale, dst);
            if (!gr.ok()) {
                return gr;
            }
            DecodeResult vr = validate_host_surface(frame.info, plan, opt, *dst);
            if (!vr.ok()) {
                return vr;
            }

            const bool need_orient = opt.auto_orient && frame.info.exif_orientation >= 2u &&
                                     frame.info.exif_orientation <= 8u;
            OrientationPlan oplan{};
            DecodeOptions work_opt = opt;
            HostSurface tmp_surf{};
            HostSurface* stream_dst = dst;
            if (need_orient) {
                oplan = make_orientation_plan(frame.info, opt, layout_detail::semi_planar(dst->format));
                work_opt.auto_orient = false;
                work_opt.region = oplan.src_region;
                work_opt.use_non_temporal_stores = false;
                const OutputLayout tmp_layout = compute_output_layout(frame.info, work_opt.with_format(dst->format));
                if (tmp_layout.num_planes == 0u || tmp_layout.total_bytes == 0u) {
                    return {ErrorCode::InvalidArgument, frame.warnings};
                }
                uint8_t* tmp_buf = arena.alloc_array<uint8_t>(tmp_layout.total_bytes, 64);
                if (!tmp_buf) {
                    return {scratch.external ? ErrorCode::InsufficientScratch : ErrorCode::OutOfMemory, frame.warnings};
                }
                tmp_surf = HostSurface::from_contiguous(tmp_buf, tmp_layout.total_bytes, tmp_layout);
                stream_dst = &tmp_surf;
            }

            CustomHuffCache* huff_cache = nullptr;
            if (owner && !arena.is_external_lease()) {
                if (owner->huff_cache) {
                    huff_cache = owner->huff_cache;
                } else {
                    const ScanDescription* scan = frame.scans_head;
                    bool need_custom = false;
                    for (uint8_t s = 0; s < scan->num_components; ++s) {
                        const uint8_t td = scan->comps[s].dc_table_id;
                        const uint8_t ta = scan->comps[s].ac_table_id;
                        if (!get_cached_annex_k_dc(scan->dc_specs[td], &scan->ac_specs[ta]) ||
                            !get_cached_annex_k_ac(scan->ac_specs[ta])) {
                            need_custom = true;
                            break;
                        }
                    }
                    if (need_custom) {
                        huff_cache = ensure_huff_cache(*owner);
                    }
                }
            }

            EntropyStats estats{};
            [[maybe_unused]] EntropyStats* estats_ptr = out_stats ? &estats : nullptr;
#if defined(LITEJPEG_HAS_X86_SIMD)
            if (selected == BackendId::Avx512) {
                res = kernels::x86::decode_single_scan_avx512(
                    src, frame, entropy_start, work_opt, arena, *stream_dst, estats_ptr, exec, huff_cache);
            } else if (selected == BackendId::Sse41) {
                res = kernels::x86::decode_single_scan_sse41(
                    src, frame, entropy_start, work_opt, arena, *stream_dst, estats_ptr, exec, huff_cache);
            } else {
                res = kernels::x86::decode_single_scan_avx2(
                    src, frame, entropy_start, work_opt, arena, *stream_dst, estats_ptr, exec, huff_cache);
            }
#elif defined(LITEJPEG_HAS_ARM_NEON)
#if defined(LITEJPEG_HAS_ARM_SVE2)
            if (selected == BackendId::Sve2) {
                res = kernels::arm::decode_single_scan_sve2(
                    src, frame, entropy_start, work_opt, arena, *stream_dst, estats_ptr, exec, huff_cache);
            } else
#endif
            if (selected == BackendId::Neon) {
                res = kernels::arm::decode_single_scan_neon(
                    src, frame, entropy_start, work_opt, arena, *stream_dst, estats_ptr, exec, huff_cache);
            }
#elif defined(LITEJPEG_HAS_WASM_SIMD128)
            if (selected == BackendId::Wasm128) {
                res = kernels::wasm::decode_single_scan_wasm128(
                    src, frame, entropy_start, work_opt, arena, *stream_dst, estats_ptr, exec, huff_cache);
            }
#elif defined(LITEJPEG_HAS_RISCV_RVV)
            if (selected == BackendId::Rvv) {
                res = kernels::riscv::decode_single_scan_rvv(
                    src, frame, entropy_start, work_opt, arena, *stream_dst, estats_ptr, exec, huff_cache);
            }
#endif
            if (need_orient && res.ok()) {
                apply_orientation(tmp_surf, oplan, *dst, exec, select_buffered_kernels(selected));
                res.output.valid_rows = dst->planes[0].height;
                res.output.total_rows = dst->planes[0].height;
            }
            if (out_stats) {
                out_stats->blocks_total   = estats.blocks_total;
                out_stats->blocks_dc_only = estats.blocks_dc_only;
                out_stats->blocks_4x4     = estats.blocks_4x4;
                out_stats->ac_lookups     = estats.ac_lookups;
                out_stats->ac_pair_hits   = estats.ac_pair_hits;
            }
            return res;
        }
        // Continue parsing remaining scans/markers directly from first SOS without re-parsing from SOI.
        res = continue_parse_jpeg_frame(src, opt, arena, frame, first_state);
    } else {
        res = parse_jpeg_frame(src, opt, arena, frame);
    }
    if (!res.ok()) {
        return res;
    }

    if (out_info) {
        *out_info = frame.info;
    }

    CompScalePlan plan[4]{};
    compute_scale_plan(frame.info, opt.scale, plan);
    DecodeResult gr = validate_output_geometry(frame.info, plan, opt.scale, dst);
    if (!gr.ok()) {
        return gr;
    }

    if (dst) {
        DecodeResult vr = validate_host_surface(frame.info, plan, opt, *dst);
        if (!vr.ok()) {
            return vr;
        }
        if (opt.auto_orient && frame.info.exif_orientation >= 2u && frame.info.exif_orientation <= 8u) {
            const OrientationPlan oplan = make_orientation_plan(
                frame.info, opt, layout_detail::semi_planar(dst->format));
            DecodeOptions work_opt = opt;
            work_opt.auto_orient = false;
            work_opt.region = oplan.src_region;
            const OutputLayout tmp_layout = compute_output_layout(frame.info, work_opt.with_format(dst->format));
            if (tmp_layout.num_planes == 0u || tmp_layout.total_bytes == 0u) {
                return {ErrorCode::InvalidArgument, frame.warnings};
            }
            uint8_t* tmp_buf = arena.alloc_array<uint8_t>(tmp_layout.total_bytes, 64);
            if (!tmp_buf) {
                return {scratch.external ? ErrorCode::InsufficientScratch : ErrorCode::OutOfMemory, frame.warnings};
            }
            HostSurface tmp_surf = HostSurface::from_contiguous(tmp_buf, tmp_layout.total_bytes, tmp_layout);
            res = decode_cpu_body(src, frame, plan, &tmp_surf, coeffs_out, scratch, arena, exec, selected, work_opt);
            if (res.ok()) {
                apply_orientation(tmp_surf, oplan, *dst, exec, select_buffered_kernels(selected));
                res.output.valid_rows = dst->planes[0].height;
                res.output.total_rows = dst->planes[0].height;
            }
            return res;
        }
    }

    return decode_cpu_body(src, frame, plan, dst, coeffs_out, scratch, arena, exec, selected, opt);
}

} // namespace litejpeg::runtime_detail
