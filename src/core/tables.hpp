// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include <cstdint>

namespace litejpeg::tables {

// Converts zigzag index [0..63] -> natural 8x8 row-major index [0..63].
extern const uint8_t ZIGZAG_TO_NATURAL[64];

// [0..63] = 64 (dummy sink index when has_sym2 == 0), [64..127] = ZIGZAG_TO_NATURAL[0..63].
// Enables single-base-register branchless lookup for nat1 ([64 + k]) and nat2 (idx2 | (has_sym2 << 6)).
alignas(64) inline constexpr uint8_t ZIGZAG_TO_NATURAL_COND[128] = {
    64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64,
    64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64,
    64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64,
    64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64,
     0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63
};

// Converts natural 8x8 index [0..63] -> zigzag index [0..63].
extern const uint8_t NATURAL_TO_ZIGZAG[64];

// ITU-T T.81 Annex K.3 standard Huffman table definitions (used ONLY when allow_annex_k_default_dht == true).
extern const uint8_t STD_DC_LUMA_BITS[17];
extern const uint8_t STD_DC_LUMA_VALS[12];
extern const uint8_t STD_DC_CHROMA_BITS[17];
extern const uint8_t STD_DC_CHROMA_VALS[12];

extern const uint8_t STD_AC_LUMA_BITS[17];
extern const uint8_t STD_AC_LUMA_VALS[162];
extern const uint8_t STD_AC_CHROMA_BITS[17];
extern const uint8_t STD_AC_CHROMA_VALS[162];

} // namespace litejpeg::tables
