// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "kernels/kernel_table.hpp"
#include "litejpeg/types.hpp"

#include <cstdint>

namespace litejpeg::kernels::scalar {

void idct_8x8_islow_u8(const int16_t* coeffs, const uint16_t* quant,
                       uint8_t* out, size_t out_stride) noexcept;
void idct_8x8_islow_i8(const int16_t* coeffs, const uint16_t* quant,
                       int8_t* out, size_t out_stride) noexcept;

void idct_4x4_islow_u8(const int16_t* coeffs, const uint16_t* quant,
                       uint8_t* out, size_t out_stride) noexcept;
void idct_4x4_islow_i8(const int16_t* coeffs, const uint16_t* quant,
                       int8_t* out, size_t out_stride) noexcept;

void idct_2x2_islow_u8(const int16_t* coeffs, const uint16_t* quant,
                       uint8_t* out, size_t out_stride) noexcept;
void idct_2x2_islow_i8(const int16_t* coeffs, const uint16_t* quant,
                       int8_t* out, size_t out_stride) noexcept;

void idct_1x1_islow_u8(const int16_t* coeffs, const uint16_t* quant,
                       uint8_t* out, size_t out_stride) noexcept;
void idct_1x1_islow_i8(const int16_t* coeffs, const uint16_t* quant,
                       int8_t* out, size_t out_stride) noexcept;

void idct_block_ifast_u8(const int16_t* coeffs, const uint16_t* quant,
                         uint8_t* out, size_t out_stride, uint8_t dct_size) noexcept;
void idct_block_ifast_i8(const int16_t* coeffs, const uint16_t* quant,
                         int8_t* out, size_t out_stride, uint8_t dct_size) noexcept;
void idct_block_islow_u8(const int16_t* coeffs, const uint16_t* quant,
                         uint8_t* out, size_t out_stride, uint8_t dct_size) noexcept;
void idct_block_islow_i8(const int16_t* coeffs, const uint16_t* quant,
                         int8_t* out, size_t out_stride, uint8_t dct_size) noexcept;
void idct_block_islow_12bit_u16(const int16_t* coeffs, const uint16_t* quant,
                                uint16_t* out, size_t out_stride, uint8_t dct_size) noexcept;

void upsample_h2v2_fancy_row_i8(const int8_t* cur, const int8_t* neighbor,
                                int8_t* out, uint32_t in_w, uint32_t out_w) noexcept;
void upsample_h2v2_fancy_row_u8(const uint8_t* cur, const uint8_t* neighbor,
                                uint8_t* out, uint32_t in_w, uint32_t out_w) noexcept;

void upsample_h2v1_fancy_row_i8(const int8_t* cur, int8_t* out,
                                uint32_t in_w, uint32_t out_w) noexcept;
void upsample_h2v1_fancy_row_u8(const uint8_t* cur, uint8_t* out,
                                uint32_t in_w, uint32_t out_w) noexcept;

void upsample_h1v2_fancy_row_i8(const int8_t* cur, const int8_t* neighbor,
                                int8_t* out, uint32_t w, bool lower_phase) noexcept;
void upsample_h1v2_fancy_row_u8(const uint8_t* cur, const uint8_t* neighbor,
                                uint8_t* out, uint32_t w, bool lower_phase) noexcept;

void upsample_box_row_i8(const int8_t* cur, int8_t* out, uint32_t in_w, uint32_t out_w,
                         uint8_t h_ratio) noexcept;
void upsample_box_row_u8(const uint8_t* cur, uint8_t* out, uint32_t in_w, uint32_t out_w,
                         uint8_t h_ratio) noexcept;

void ycbcr_to_packed_row(const uint8_t* y, const int8_t* cb, const int8_t* cr,
                         uint8_t* dst, uint32_t width, PixelFormat fmt) noexcept;

void rgb_to_packed_row(const uint8_t* r, const uint8_t* g, const uint8_t* b,
                       uint8_t* dst, uint32_t width, PixelFormat fmt) noexcept;

void gray_to_packed_row(const uint8_t* y, uint8_t* dst, uint32_t width, PixelFormat fmt) noexcept;

void cmyk_to_packed_row(const uint8_t* c0, const uint8_t* c1, const uint8_t* c2, const uint8_t* c3,
                        uint8_t* dst, uint32_t width, PixelFormat fmt,
                        bool is_ycck, bool adobe_app14) noexcept;

} // namespace litejpeg::kernels::scalar
