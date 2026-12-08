// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "core/arena.hpp"
#include "core/scan_description.hpp"
#include "litejpeg/types.hpp"

#include <span>

namespace litejpeg::kernels::common { struct BufferedKernels; }

namespace litejpeg {

// Decode a sequential lossless (SOF3, ITU-T T.81 Annex H) JPEG directly into dst.
DecodeResult decode_lossless_frame(std::span<const uint8_t> src,
                                   const ParsedFrame& frame,
                                   const DecodeOptions& opt,
                                   LeasedArena& arena,
                                   HostSurface& dst,
                                   bool& out_concealed,
                                   const kernels::common::BufferedKernels* kernels = nullptr) noexcept;

} // namespace litejpeg
