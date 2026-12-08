// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "litejpeg/types.hpp"

#include <cstdint>

namespace litejpeg {

#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4324) // Align the quantization values for SIMD loads.
#endif
struct QuantTableData {
    bool     defined          = false;
    uint8_t  precision        = 0; // 0 = 8-bit
    bool     ac_i8_safe       = false; // true iff q[0] in [1..16383] and max(q[1..63]) <= 129 (127 * 129 = 16383)
    bool     ac_i8_safe_32k   = false; // true iff q[0] in [1..32767] and max(q[1..63]) <= 258 (127 * 258 = 32766)
    uint16_t max_val          = 0;
    uint16_t safe_c_limit     = 0; // largest |c| such that |c| * max_val <= 16383
    uint16_t dc_safe_limit    = 0; // largest |dc| such that |dc| * q[0] <= 16383
    uint16_t safe_c_limit_32k = 0; // largest |c| such that |c| * max_val <= 32767
    uint16_t dc_safe_limit_32k = 0; // largest |dc| such that |dc| * q[0] <= 32767
    alignas(64) uint16_t values[64]{}; // stored in natural 8x8 order
};
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

struct RawHuffSpec {
    bool     defined    = false;
    uint16_t num_syms   = 0;
    uint8_t  bits[17]{};     // bits[1..16]
    uint8_t  huffval[256]{}; // symbol values
};

struct ScanComponentSpec {
    uint8_t comp_index  = 0; // index into ImageInfo::components
    uint8_t dc_table_id = 0;
    uint8_t ac_table_id = 0;
};

struct ScanBlockStep {
    uint8_t comp_index  = 0;
    uint8_t dc_table_id = 0;
    uint8_t ac_table_id = 0;
    uint8_t sub_x       = 0;
    uint8_t sub_y       = 0;
};

struct ScanDescription {
    uint16_t scan_index      = 0;
    uint8_t  num_components  = 0;
    bool     is_interleaved  = false;
    uint8_t  ss              = 0;
    uint8_t  se              = 63;
    uint8_t  ah              = 0;
    uint8_t  al              = 0;
    uint16_t restart_interval = 0;
    uint8_t  mcu_blocks      = 0;
    ScanComponentSpec comps[4]{};
    ScanBlockStep     mcu_schedule[10]{};
    uint32_t mcu_cols        = 0;
    uint32_t mcu_rows        = 0;
    uint64_t total_mcus      = 0;
    size_t   entropy_start   = 0;
    size_t   entropy_end     = 0; // offset of terminating marker (or src.size() if missing EOI)
    bool     ended_by_marker = false;
    uint8_t  terminating_marker = 0;

    // Latched Huffman specs active when this scan's SOS appeared
    RawHuffSpec dc_specs[4]{};
    RawHuffSpec ac_specs[4]{};

    // Latched arithmetic conditioning tables (ITU-T T.81 Annex B.2.4.3)
    uint8_t arith_dc_l[4]{0u, 0u, 0u, 0u};
    uint8_t arith_dc_u[4]{1u, 1u, 1u, 1u};
    uint8_t arith_ac_kx[4]{5u, 5u, 5u, 5u};

    ScanDescription* next = nullptr;
};

struct ParsedFrame {
    ImageInfo      info{};
    bool deferred_height = false;
    QuantTableData active_q[4]{};
    QuantTableData comp_latched_q[4]{};
    bool           comp_q_latched[4]{};
    RawHuffSpec    active_dc[4]{};
    RawHuffSpec    active_ac[4]{};
    uint8_t        active_arith_dc_l[4]{0u, 0u, 0u, 0u};
    uint8_t        active_arith_dc_u[4]{1u, 1u, 1u, 1u};
    uint8_t        active_arith_ac_kx[4]{5u, 5u, 5u, 5u};
    ScanDescription* scans_head = nullptr;
    ScanDescription* scans_tail = nullptr;
    uint32_t       warnings = 0;
    uint64_t       total_block_visits = 0;
};

} // namespace litejpeg
