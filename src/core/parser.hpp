// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "core/arena.hpp"
#include "litejpeg/types.hpp"
#include "core/scan_description.hpp"

#include <span>

namespace litejpeg {

// Walk marker payloads, including those between entropy-coded scans.
DecodeResult inspect_markers(std::span<const uint8_t> src, const DecodeOptions& opt,
                             MetadataSummary* summary, std::span<uint8_t> icc,
                             MarkerCallback callback, void* context) noexcept;

DecodeResult probe_jpeg_header(std::span<const uint8_t> src, const DecodeOptions& opt,
                               ImageInfo& out_info) noexcept;

// Zero-allocation scan counter for exact scratch requirement sizing.
uint32_t count_jpeg_scans(std::span<const uint8_t> src, uint32_t max_scans) noexcept;

// Build scan descriptions with the tables active at each SOS.
DecodeResult parse_jpeg_frame(std::span<const uint8_t> src, const DecodeOptions& opt,
                              LeasedArena& arena, ParsedFrame& out_frame) noexcept;

struct FirstScanParseState {
    size_t   pos = 0;
    uint64_t total_meta_bytes = 0;
    uint64_t total_fill_bytes = 0;
    bool     seen_jfif = false;
    bool     expect_dnl = false;
    uint8_t  seen_comp_mask = 0;
};

// Zero-pass-overhead parser: parses SOI through first SOS header and stops immediately at entropy_start.
DecodeResult parse_jpeg_first_scan(std::span<const uint8_t> src, const DecodeOptions& opt,
                                   LeasedArena& arena, ParsedFrame& out_frame,
                                   size_t& out_entropy_start,
                                   FirstScanParseState* out_state = nullptr) noexcept;

// Continue parsing remaining scans and markers from parse_jpeg_first_scan without re-parsing from SOI.
DecodeResult continue_parse_jpeg_frame(std::span<const uint8_t> src, const DecodeOptions& opt,
                                       LeasedArena& arena, ParsedFrame& out_frame,
                                       const FirstScanParseState& state) noexcept;

} // namespace litejpeg
