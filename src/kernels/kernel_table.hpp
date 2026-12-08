// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "litejpeg/types.hpp"
#include "core/scan_description.hpp"

#include <cstdint>

namespace litejpeg {

struct CpuKernelTable {
    BackendId id = BackendId::Scalar;

    void (*idct_block_islow_u8)(const int16_t* coeffs, const uint16_t* quant,
                                uint8_t* out, size_t out_stride, uint8_t dct_size) noexcept = nullptr;

    void (*idct_block_islow_i8)(const int16_t* coeffs, const uint16_t* quant,
                                int8_t* out, size_t out_stride, uint8_t dct_size) noexcept = nullptr;

    void (*upsample_h2v2_fancy_row_i8)(const int8_t* cur, const int8_t* neighbor,
                                       int8_t* out, uint32_t in_w, uint32_t out_w) noexcept = nullptr;

    void (*upsample_h2v1_fancy_row_i8)(const int8_t* cur, int8_t* out,
                                       uint32_t in_w, uint32_t out_w) noexcept = nullptr;

    void (*ycbcr_to_packed_row)(const uint8_t* y, const int8_t* cb, const int8_t* cr,
                                uint8_t* dst, uint32_t width, PixelFormat fmt) noexcept = nullptr;
};

const CpuKernelTable& get_scalar_kernel_table() noexcept;

} // namespace litejpeg
