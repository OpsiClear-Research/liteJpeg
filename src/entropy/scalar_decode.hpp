// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "core/arena.hpp"
#include "core/scan_description.hpp"
#include "litejpeg/types.hpp"

#include <span>

namespace litejpeg {

struct ComponentCoeffs {
    int16_t* blocks = nullptr; // mcu_blocks_h * mcu_blocks_v * 64 quantized int16_t (natural 8x8)
    uint16_t blocks_h = 0;
    uint16_t blocks_v = 0;
    uint16_t mcu_blocks_h = 0;
    uint16_t mcu_blocks_v = 0;
};

// Decode all scans in ParsedFrame into quantized natural-order int16_t coefficient blocks.
// Note: comp_coeffs[c].blocks must be pre-zeroed before calling (done by caller / allocator).
DecodeResult decode_scans_scalar(std::span<const uint8_t> src,
                                 const ParsedFrame& frame,
                                 const DecodeOptions& opt,
                                 ComponentCoeffs comp_coeffs[4],
                                 bool& out_concealed,
                                 const uint32_t* max_block_y = nullptr) noexcept;

} // namespace litejpeg
