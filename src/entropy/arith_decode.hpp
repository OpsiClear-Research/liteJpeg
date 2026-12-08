// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "entropy/scalar_decode.hpp"

#include <span>

namespace litejpeg {

// Decode all sequential (SOF9) or progressive (SOF10) arithmetic-coded scans
// into quantized natural-order int16_t coefficient blocks (pre-zeroed by caller).
DecodeResult decode_scans_arithmetic(std::span<const uint8_t> src,
                                     const ParsedFrame& frame,
                                     const DecodeOptions& opt,
                                     ComponentCoeffs comp_coeffs[4],
                                     bool& out_concealed,
                                     const uint32_t* max_block_y = nullptr) noexcept;

} // namespace litejpeg
