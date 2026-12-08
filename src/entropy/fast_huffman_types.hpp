// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include <cstddef>
#include <cstdint>

namespace litejpeg {

struct RawHuffSpec;

template <typename IsaTraits>
class SlabBitReader;

// 9-bit joint DC + EOB Huffman lookup entry (2 KiB/table).
// Bit layout of lut[idx]:
//   [0..3]   : bits (total_bits for kFused/kFusedEob; code_len for kCodeOnly)
//   [4..5]   : tag (0 = kFused, 1 = kFusedEob, 2 = kCodeOnly, 3 = kSlow)
//   [16..31] : signed int16_t diff (kFused/kFusedEob) or dc_cat (kCodeOnly)
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4324) // Keep the lookup arrays on cache-line boundaries.
#endif
struct FastDcTable {
    static constexpr int kFastBits = 9;
    static constexpr int kFastSize = 1 << kFastBits;

    enum Tag : uint32_t {
        kFused    = 0,
        kFusedEob = 1,
        kCodeOnly = 2,
        kSlow     = 3
    };

    bool     valid = false;
    uint16_t num_syms = 0;
    alignas(64) uint32_t lut[kFastSize]{};
    int32_t  maxcode[17]{};
    int32_t  valoffset[17]{};
    uint8_t  huffval[256]{};
};
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

// 12-bit unified-automaton AC Huffman lookup table (16 KiB hot lut + 4 KiB cold sym1_bits).
// Bit layout of lut[idx]:
//   [0..3]   : total bits (1..12) or len1
//   [4]      : kEobBit (1 = terminate AC block after emitting symbols in this entry)
//   [5..6]   : kind (0 = unified 0/1/2 short syms, 1 = wide 1-sym s1>7, 2 = kCodeOnly, 3 = kSlow)
//   [7..10]  : run1 (0..15)
//   [11..15] : kind==0: 5-bit adv_m1 = run1 + has_sym2 * (1 + run2) in [0..31]
//   [16..23] : kind==0: int8_t val2 (or 0 if <=1 sym); kind==2: rs1 byte
//   [24..31] : kind==0: int8_t val1 (0 iff pure kEob); kind==1: int16_t val1 packed in [16..31]
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4324) // Keep the lookup arrays on cache-line boundaries.
#endif
struct FastAcTable {
    static constexpr int kFastBits = 12;
    static constexpr int kFastSize = 1 << kFastBits;

    static constexpr uint32_t kEobBit       = 0x10u;
    static constexpr uint32_t kKindFast     = 0x00u;
    static constexpr uint32_t kKindWide     = 0x20u;
    static constexpr uint32_t kKindCodeOnly = 0x40u;
    static constexpr uint32_t kKindSlow     = 0x60u;
    static constexpr uint32_t kKindMask     = 0x60u;

    enum Tag : uint32_t {
        kFastEmit      = kKindFast,
        kEob           = kKindFast | kEobBit,
        kOneSymEob     = kKindFast | kEobBit,
        kTwoSymEob     = kKindFast | kEobBit,
        kOneSymWide    = kKindWide,
        kOneSymWideEob = kKindWide | kEobBit,
        kCodeOnly      = kKindCodeOnly,
        kSlow          = kKindSlow
    };

    bool     valid = false;
    uint8_t  eob_len = 0;
    uint16_t num_syms = 0;
    alignas(64) uint32_t lut[kFastSize]{};
    alignas(64) uint8_t  sym1_bits[kFastSize]{};
    int32_t  maxcode[17]{};
    int32_t  valoffset[17]{};
    uint8_t  huffval[256]{};
};
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

bool build_fast_dc_table(const RawHuffSpec& spec, FastDcTable& out,
                         const RawHuffSpec* ac_spec_opt = nullptr) noexcept;
bool build_fast_ac_table(const RawHuffSpec& spec, bool enable_2sym, FastAcTable& out) noexcept;

// Process-lifetime immutable LUT cache for standard ITU-T T.81 Annex-K Huffman tables (0 arena allocs/frame).
const FastDcTable* get_cached_annex_k_dc(const RawHuffSpec& dc_spec, const RawHuffSpec* ac_spec_opt) noexcept;
const FastAcTable* get_cached_annex_k_ac(const RawHuffSpec& ac_spec) noexcept;

#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4324) // Structure is padded due to alignas(64) LUTs.
#endif
struct CustomHuffCache {
    static constexpr size_t kNumSlots = 4;

    struct SpecKey {
        uint16_t num_syms = 0;
        uint8_t  bits[16]{};
        uint8_t  huffval[256]{};
    };

    struct DcSlot {
        uint64_t hash = 0;
        uint64_t stamp = 0;
        uint32_t ac_eob_code = 0;
        uint8_t  ac_eob_len = 0;
        bool     valid = false;
        SpecKey  dc_spec{};
        alignas(64) FastDcTable table{};
    };

    struct AcSlot {
        uint64_t hash = 0;
        uint64_t stamp = 0;
        bool     enable_2sym = false;
        bool     valid = false;
        SpecKey  ac_spec{};
        alignas(64) FastAcTable table{};
    };

    DcSlot   dc[kNumSlots]{};
    AcSlot   ac[kNumSlots]{};
    uint64_t next_stamp = 1;
};
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

const FastDcTable* lookup_or_build_custom_dc(CustomHuffCache& cache, const RawHuffSpec& dc_spec,
                                             const RawHuffSpec* ac_spec_opt) noexcept;
const FastAcTable* lookup_or_build_custom_ac(CustomHuffCache& cache, const RawHuffSpec& ac_spec,
                                             bool enable_2sym) noexcept;

enum class BlockSparsity : uint8_t {
    DcOnly        = 0,
    Sparse4x4     = 1, // top-left 4x4 only, guaranteed |ac[1..63]| <= 127
    Full8x8       = 2, // full 8x8, guaranteed |ac[1..63]| <= 127
    Sparse4x4Wide = 3, // top-left 4x4 only, may have |ac| > 127
    Full8x8Wide   = 4, // full 8x8, may have |ac| > 127
    Sparse2x2     = 5  // top-left 2x2 only, guaranteed |ac[1..63]| <= 127
};

struct EntropyStats {
    uint64_t blocks_total   = 0;
    uint64_t blocks_dc_only = 0;
    uint64_t blocks_4x4     = 0;
    uint64_t ac_lookups     = 0;
    uint64_t ac_pair_hits   = 0;

    inline void add(const EntropyStats& other) noexcept;
};

// Unstuffing callback contract:
// Reads bytes from [src_pos, src_end), writes unstuffed bytes to dst[0..dst_cap),
// updates src_pos and out_written.
// Stops immediately if a non-0x00 marker is encountered: sets hit_marker = true,
// pending_marker = marker_byte, after_marker_src_pos = offset right after marker,
// marker_src_pos = offset of first 0xFF of marker.
// Note: prev_was_ff is maintained across calls when src does not end at a marker.
struct UnstuffState {
    const uint8_t* src_base = nullptr;
    size_t         src_pos  = 0;
    size_t         src_end  = 0;
    bool           prev_was_ff = false;
    bool           hit_marker  = false;
    uint8_t        pending_marker = 0;
    size_t         marker_src_pos = 0;
    size_t         after_marker_src_pos = 0;
};

} // namespace litejpeg
