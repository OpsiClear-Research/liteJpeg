// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "core/scan_description.hpp"
#include "entropy/fast_huffman_types.hpp"
#include "entropy/scalar_decode.hpp"
#include "core/arena.hpp"
#include "litejpeg/executor.hpp"
#include "litejpeg/types.hpp"

#include <span>

namespace litejpeg::kernels::common { struct BufferedKernels; }

namespace litejpeg::kernels::x86 {

const common::BufferedKernels& buffered_kernels_avx512() noexcept;

ErrorCode reconstruct_buffered_avx512(const ParsedFrame& frame,
                                 const ComponentCoeffs comp_coeffs[4],
                                 const DecodeOptions& opt, LeasedArena& arena,
                                 HostSurface& dst, IExecutor* exec = nullptr) noexcept;

DecodeResult decode_single_scan_avx512(std::span<const uint8_t> src,
                                       const ParsedFrame& frame,
                                       size_t entropy_start,
                                       const DecodeOptions& opt,
                                       LeasedArena& arena,
                                       HostSurface& dst,
                                       EntropyStats* stats,
                                       IExecutor* exec = nullptr,
                                       CustomHuffCache* huff_cache = nullptr) noexcept;

} // namespace litejpeg::kernels::x86
