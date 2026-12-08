// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "core/scan_description.hpp"
#include "entropy/fast_huffman_types.hpp"
#include "entropy/scalar_decode.hpp"
#include "core/arena.hpp"
#include "litejpeg/executor.hpp"
#include "litejpeg/types.hpp"

#include <cstddef>
#include <span>

namespace litejpeg::kernels::common { struct BufferedKernels; }

namespace litejpeg::kernels::x86 {

void idct_4x4_avx2(const int16_t* c, const QuantTableData& q, uint8_t* out,
                   size_t stride, BlockSparsity sp) noexcept;
void idct_4x4_avx2(const int16_t* c, const QuantTableData& q, int8_t* out,
                   size_t stride, BlockSparsity sp) noexcept;

ErrorCode reconstruct_buffered_avx2(const ParsedFrame& frame,
                               const ComponentCoeffs comp_coeffs[4],
                               const DecodeOptions& opt, LeasedArena& arena,
                               HostSurface& dst, IExecutor* exec = nullptr) noexcept;

const common::BufferedKernels& buffered_kernels_avx2() noexcept;

DecodeResult decode_single_scan_avx2(std::span<const uint8_t> src,
                                     const ParsedFrame& frame,
                                     size_t entropy_start,
                                     const DecodeOptions& opt,
                                     LeasedArena& arena,
                                     HostSurface& dst,
                                     EntropyStats* stats,
                                     IExecutor* exec = nullptr,
                                     CustomHuffCache* huff_cache = nullptr) noexcept;

} // namespace litejpeg::kernels::x86

namespace litejpeg::kernels::common {

// The buffered scheduler in decoder.cpp calls kernels at block-row or scanline
// granularity. This interface is independent of the target's intrinsic types.
struct BufferedKernels {
    template <typename T>
    using IdctRow = void (*)(const int16_t*, uint32_t, const QuantTableData&, T*, size_t) noexcept;
    using EmitStrip = void (*)(uint32_t my, uint32_t first, uint32_t end, const uint8_t* y,
                               int8_t* const cur[3], int8_t* const prev[3], uint8_t* dst, size_t stride,
                               uint32_t y_base, uint32_t y_stride, uint8_t h, uint8_t v, bool fancy,
                               uint32_t cw, uint32_t ch, uint32_t width, const uint32_t c_stride[3],
                               const uint32_t c_height[3], PixelFormat format, bool nt) noexcept;

    IdctRow<uint8_t> idct_u8[4];
    IdctRow<int8_t> idct_i8[4];
    IdctRow<uint8_t> idct_ifast_u8;
    IdctRow<int8_t> idct_ifast_i8;
    void (*gray)(const uint8_t*, uint8_t*, uint32_t, PixelFormat, uint32_t, uint32_t, bool) noexcept;
    EmitStrip emit_strip;
    void (*h2v2_fancy)(const uint8_t*, const int8_t*, const int8_t*, const int8_t*, const int8_t*,
                       uint8_t*, uint32_t, uint32_t, PixelFormat, uint32_t, uint32_t, bool) noexcept;
    void (*upsample_h1v2_fancy_u8)(const uint8_t*, const uint8_t*, uint8_t*, uint32_t, bool) noexcept;
    void (*upsample_h2v1_fancy_u8)(const uint8_t*, uint8_t*, uint32_t, uint32_t) noexcept;
    void (*upsample_h2v2_fancy_u8)(const uint8_t*, const uint8_t*, uint8_t*, uint32_t, uint32_t) noexcept;
    void (*upsample_box_u8)(const uint8_t*, uint8_t*, uint32_t, uint32_t, uint8_t) noexcept;
    void (*ycbcr_u8_to_packed)(const uint8_t*, const uint8_t*, const uint8_t*, uint8_t*, uint32_t, PixelFormat) noexcept;
    void (*rgb_to_packed)(const uint8_t*, const uint8_t*, const uint8_t*, uint8_t*, uint32_t, PixelFormat) noexcept;
    void (*cmyk_to_packed)(const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, uint8_t*, uint32_t,
                           PixelFormat, bool, bool) noexcept;
    void (*nv12_chroma)(const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, uint8_t*, uint32_t,
                        uint32_t, uint8_t, bool) noexcept;
    void (*expand_u8_to_u16)(const uint8_t*, uint8_t*, uint32_t) noexcept;
    void (*nt_fence)() noexcept;
    void (*idct_u12[4])(const int16_t*, uint32_t, const QuantTableData&, uint16_t*, size_t) noexcept;
    void (*upsample_h1v2_fancy_u16)(const uint16_t*, const uint16_t*, uint16_t*, uint32_t, bool) noexcept;
    void (*upsample_h2v1_fancy_u16)(const uint16_t*, uint16_t*, uint32_t, uint32_t) noexcept;
    void (*upsample_h2v2_fancy_u16)(const uint16_t*, const uint16_t*, uint16_t*, uint32_t, uint32_t) noexcept;
    void (*upsample_box_u16)(const uint16_t*, uint16_t*, uint32_t, uint32_t, uint8_t) noexcept;
    void (*ycbcr12_to_packed)(const uint16_t*, const uint16_t*, const uint16_t*, uint8_t*, uint32_t, PixelFormat) noexcept;
    void (*rgb12_to_packed)(const uint16_t*, const uint16_t*, const uint16_t*, uint8_t*, uint32_t, PixelFormat) noexcept;
    void (*expand_u12_to_u16_row)(const uint16_t*, uint8_t*, uint32_t) noexcept;
    void (*shrink_u12_to_u8_row)(const uint16_t*, uint8_t*, uint32_t) noexcept;
    void (*orient_reverse_row)(const uint8_t*, uint8_t*, uint32_t, size_t) noexcept;
    void (*orient_transpose_8x8)(const uint8_t*, ptrdiff_t, uint8_t*, ptrdiff_t, size_t) noexcept;
    void (*orient_transpose_16x16_u8)(const uint8_t*, ptrdiff_t, uint8_t*, ptrdiff_t) noexcept;
    void (*lossless_pack_rgb_u16)(const uint16_t*, const uint16_t*, const uint16_t*, uint8_t*, uint32_t, uint8_t, PixelFormat) noexcept;
    void (*lossless_pack_gray_u16)(const uint16_t*, uint8_t*, uint32_t, uint8_t, bool) noexcept;
};

template <typename T, auto Single, auto Pair>
void buffered_idct_row(const int16_t* block, uint32_t count, const QuantTableData& quant,
                       T* out, size_t stride) noexcept {
    auto classify_block_sparsity = [](const int16_t* coeff) noexcept {
        uint16_t ac = 0;
        // The overlapping halves cover coefficients 1..63 with no vector tail.
        for (unsigned i = 0; i < 32; ++i) ac |= static_cast<uint16_t>(coeff[1 + i] | coeff[32 + i]);
        return ac == 0 ? BlockSparsity::DcOnly : BlockSparsity::Full8x8Wide;
    };
    while (count >= 2u) {
        Pair(block, block + 64, quant, quant, out, out + 8, stride,
             classify_block_sparsity(block), classify_block_sparsity(block + 64));
        count -= 2u;
        block += 128;
        out += 16;
    }
    if (count) Single(block, quant, out, stride, classify_block_sparsity(block));
}

template <unsigned Size, typename Sample, typename Traits>
void buffered_reduced_row(const int16_t* blocks, uint32_t count, const QuantTableData& quant,
                          Sample* out, size_t stride) noexcept {
    uint32_t x = 0;
    if constexpr (Traits::kHasReduced4Blocks) {
        while (x + 4u <= count) {
            const int16_t* b = blocks + static_cast<size_t>(x) * 64u;
            Traits::template reduced_4blocks<Size>(
                b + 0, b + 64, b + 128, b + 192, quant, out + static_cast<size_t>(x) * Size, stride,
                BlockSparsity::Full8x8Wide, BlockSparsity::Full8x8Wide,
                BlockSparsity::Full8x8Wide, BlockSparsity::Full8x8Wide);
            x += 4u;
        }
    }
    if constexpr (Traits::kHasReduced2Blocks) {
        while (x + 2u <= count) {
            const int16_t* b = blocks + static_cast<size_t>(x) * 64u;
            Traits::template reduced_2blocks<Size>(
                b, b + 64, quant, out + static_cast<size_t>(x) * Size, stride,
                BlockSparsity::Full8x8Wide, BlockSparsity::Full8x8Wide);
            x += 2u;
        }
    }
    for (; x < count; ++x) {
        Traits::template reduced<Size>(blocks + 64u * x, quant, out + Size * x, stride, BlockSparsity::Full8x8Wide);
    }
}

template <typename Traits>
constexpr BufferedKernels buffered_kernels(BufferedKernels::EmitStrip emit_strip) noexcept {
    constexpr auto pick_idct_u8 = []() noexcept -> BufferedKernels::IdctRow<uint8_t> {
        if constexpr (requires { Traits::idct_row_u8; }) return Traits::idct_row_u8;
        else return buffered_idct_row<uint8_t, Traits::idct_1block_u8, Traits::idct_2blocks_u8>;
    }();
    constexpr auto pick_idct_i8 = []() noexcept -> BufferedKernels::IdctRow<int8_t> {
        if constexpr (requires { Traits::idct_row_i8; }) return Traits::idct_row_i8;
        else return buffered_idct_row<int8_t, Traits::idct_1block_i8, Traits::idct_2blocks_i8>;
    }();
    return {{Traits::template dc_row<uint8_t>, buffered_reduced_row<2, uint8_t, Traits>, buffered_reduced_row<4, uint8_t, Traits>,
             pick_idct_u8},
            {Traits::template dc_row<int8_t>, buffered_reduced_row<2, int8_t, Traits>, buffered_reduced_row<4, int8_t, Traits>,
             pick_idct_i8},
            Traits::idct_ifast_u8, Traits::idct_ifast_i8,
            Traits::gray_to_packed_range, emit_strip, Traits::fused_h2v2_fancy_range,
            Traits::upsample_h1v2_fancy_u8, Traits::upsample_h2v1_fancy_u8, Traits::upsample_h2v2_fancy_u8,
            Traits::upsample_box_u8, Traits::ycbcr_u8_to_packed, Traits::rgb_to_packed,
            Traits::cmyk_to_packed, Traits::nv12_chroma, Traits::expand_u8_to_u16, Traits::nt_fence,
            {Traits::idct_1x1_u12_row, Traits::idct_2x2_u12_row, Traits::idct_4x4_u12_row, Traits::idct_8x8_u12_row},
            Traits::upsample_h1v2_fancy_u16, Traits::upsample_h2v1_fancy_u16, Traits::upsample_h2v2_fancy_u16,
            Traits::upsample_box_u16, Traits::ycbcr12_to_packed, Traits::rgb12_to_packed,
            Traits::expand_u12_to_u16_row, Traits::shrink_u12_to_u8_row,
            Traits::orient_reverse_row, Traits::orient_transpose_8x8, Traits::orient_transpose_16x16_u8,
            Traits::lossless_pack_rgb_u16, Traits::lossless_pack_gray_u16};
}

ErrorCode reconstruct_buffered(const BufferedKernels& kernels, const ParsedFrame& frame,
                          const ComponentCoeffs comp_coeffs[4], const DecodeOptions& opt,
                          LeasedArena& arena, HostSurface& dst, IExecutor* exec) noexcept;

} // namespace litejpeg::kernels::common
