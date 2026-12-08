// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "core/scan_description.hpp"

#include <cstdint>

namespace litejpeg {

struct ScalarHuffTable {
    static constexpr int kFastBits = 9;
    static constexpr int kFastSize = 1 << kFastBits;

    bool     valid = false;
    uint16_t num_syms = 0;

    // 9-bit direct LUT: bits [0..7] = symbol, bits [8..12] = code length (0 => slow path/invalid)
    uint16_t lut[kFastSize]{};

    // Canonical T.81 decoding arrays (1-indexed [1..16])
    int32_t  maxcode[17]{};
    int32_t  valoffset[17]{};
    uint8_t  huffval[256]{};
};

bool build_scalar_huff_table(const RawHuffSpec& spec, ScalarHuffTable& out) noexcept;

} // namespace litejpeg
