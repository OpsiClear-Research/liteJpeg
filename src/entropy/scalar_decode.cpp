// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "entropy/scalar_decode.hpp"
#include "platform/compiler.hpp"
#include "core/tables.hpp"
#include "entropy/huffman_tables.hpp"
#include "entropy/unstuff_inl.hpp"

#include <algorithm>
#include <cstring>

namespace litejpeg {

namespace {

enum class BitStatus : uint8_t {
    Ok = 0,
    EofOrMarker,
    InvalidCode
};

LJ_FORCE_INLINE int32_t huff_extend(uint32_t v, int nbits) noexcept {
    const int32_t vt = static_cast<int32_t>(1u << (nbits - 1));
    if (static_cast<int32_t>(v) < vt) {
        return static_cast<int32_t>(v) + (1 - static_cast<int32_t>(1u << nbits));
    }
    return static_cast<int32_t>(v);
}

struct DcHuffTable {
    static constexpr uint32_t kTagMask     = 0x30u;
    static constexpr uint32_t kTagFused    = 0x00u;
    static constexpr uint32_t kTagCodeOnly = 0x10u;
    static constexpr uint32_t kTagSlow     = 0x20u;

    ScalarHuffTable codes{};
    uint32_t fast_lut[ScalarHuffTable::kFastSize]{};

    bool build(const RawHuffSpec& spec) noexcept {
        if (!build_scalar_huff_table(spec, codes)) return false;
        for (uint32_t i = 0; i < ScalarHuffTable::kFastSize; ++i) {
            const uint32_t code = codes.lut[i];
            const uint32_t len  = code >> 8;
            const uint32_t cat  = code & 255u;
            if (len == 0u) {
                fast_lut[i] = kTagSlow;
            } else if (cat <= 11u && len + cat <= static_cast<uint32_t>(ScalarHuffTable::kFastBits)) {
                const uint32_t total = len + cat;
                int32_t diff = 0;
                if (cat > 0u) {
                    const uint32_t raw = (i >> (ScalarHuffTable::kFastBits - total)) & ((1u << cat) - 1u);
                    diff = huff_extend(raw, static_cast<int>(cat));
                }
                fast_lut[i] = kTagFused | total |
                              (static_cast<uint32_t>(static_cast<uint16_t>(diff)) << 16);
            } else {
                fast_lut[i] = kTagCodeOnly | len | (cat << 16);
            }
        }
        return true;
    }
};

// 11-bit fused AC LUT with tag bits [4..5] (used by progressive AC first/refine and sequential scans).
struct AcHuffTable {
    static constexpr int kFastBits = 10;
    static constexpr int kFastSize = 1 << kFastBits;

    static constexpr uint32_t kTagMask     = 0x30u;
    static constexpr uint32_t kTagFusedAc  = 0x00u; // [0..3]=total, [6]=is_s1, [8..11]=run, [16..23]=int8 val
    static constexpr uint32_t kTagFusedEob = 0x10u; // [0..3]=total, [8..23]=eobrun, [24..27]=r
    static constexpr uint32_t kTagCodeOnly = 0x20u; // [0..3]=len, [8..15]=rs
    static constexpr uint32_t kTagSlow     = 0x30u;
    static constexpr uint32_t kSizeOneBit  = 0x40u;

    bool     valid = false;
    uint16_t num_syms = 0;
    uint32_t fast_lut[kFastSize]{};
    int32_t  maxcode[17]{};
    int32_t  valoffset[17]{};
    uint8_t  huffval[256]{};

    bool build(const RawHuffSpec& spec) noexcept {
        valid = false;
        num_syms = 0;
        maxcode[0] = -1;
        valoffset[0] = 0;
        if (!spec.defined || spec.num_syms == 0 || spec.num_syms > 256) {
            return false;
        }
        uint32_t slots = 1;
        uint32_t sum = 0;
        for (int len = 1; len <= 16; ++len) {
            slots <<= 1;
            sum += spec.bits[len];
            if (spec.bits[len] >= slots) return false;
            slots -= spec.bits[len];
        }
        if (sum != spec.num_syms) return false;

        num_syms = spec.num_syms;
        std::memcpy(huffval, spec.huffval, spec.num_syms);

        uint8_t cl[kFastSize]{};
        uint8_t cs[kFastSize]{};
        uint32_t code = 0;
        int32_t  p = 0;
        for (int len = 1; len <= 16; ++len) {
            const uint32_t count = spec.bits[len];
            if (count == 0) {
                maxcode[len] = -1;
                valoffset[len] = 0;
            } else {
                valoffset[len] = p - static_cast<int32_t>(code);
                for (uint32_t i = 0; i < count; ++i) {
                    if (len <= kFastBits) {
                        const uint32_t shift = static_cast<uint32_t>(kFastBits - len);
                        const uint32_t base_idx = code << shift;
                        const uint32_t fill_cnt = 1u << shift;
                        std::memset(cl + base_idx, static_cast<uint8_t>(len), fill_cnt);
                        std::memset(cs + base_idx, spec.huffval[p], fill_cnt);
                    }
                    ++code;
                    ++p;
                }
                maxcode[len] = static_cast<int32_t>(code - 1);
            }
            code <<= 1;
        }

        for (uint32_t idx = 0; idx < static_cast<uint32_t>(kFastSize); ++idx) {
            const uint32_t len = cl[idx];
            if (len == 0u) {
                fast_lut[idx] = kTagSlow;
                continue;
            }
            const uint32_t rs = cs[idx];
            const uint32_t r = rs >> 4;
            const uint32_t s = rs & 15u;
            if (s == 0u && r < 15u) {
                const uint32_t total = len + r;
                if (total <= static_cast<uint32_t>(kFastBits)) {
                    const uint32_t extra = (r > 0u)
                        ? ((idx >> (kFastBits - total)) & ((1u << r) - 1u))
                        : 0u;
                    const uint32_t eobrun = (1u << r) + extra;
                    fast_lut[idx] = kTagFusedEob | total | (eobrun << 8) | (r << 24);
                    continue;
                }
            } else if (s >= 1u && s <= 7u && (len + s) <= static_cast<uint32_t>(kFastBits)) {
                const uint32_t total = len + s;
                const uint32_t raw = (idx >> (kFastBits - total)) & ((1u << s) - 1u);
                const int8_t val = static_cast<int8_t>(huff_extend(raw, static_cast<int>(s)));
                const uint32_t s1_flag = (s == 1u) ? kSizeOneBit : 0u;
                fast_lut[idx] = kTagFusedAc | s1_flag | total | (r << 8) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(val)) << 16);
                continue;
            }
            fast_lut[idx] = kTagCodeOnly | len | (rs << 8);
        }

        valid = true;
        return true;
    }
};

class ProgressiveSlabReader {
public:
    static constexpr size_t kSlabCap = 8192;
    static constexpr ptrdiff_t kFastMargin = 24;

    void reset_scan(const uint8_t* base, size_t start, size_t end) noexcept {
        st_ = UnstuffState{};
        st_.src_base = base;
        st_.src_pos = start;
        st_.src_end = end;
        ptr_ = slab_;
        end_ = slab_;
        bb_ = 0;
        bc_ = 0;
        refill_slab();
    }

    LJ_FORCE_INLINE void refill_slab() noexcept {
        sync_regs();
        const size_t rem = (ptr_ < end_) ? static_cast<size_t>(end_ - ptr_) : 0u;
        if (rem > 0u && ptr_ != slab_) {
            std::memmove(slab_, ptr_, rem);
        }
        size_t total = rem;
        while (total < kSlabCap && !st_.hit_marker && st_.src_pos < st_.src_end) {
            size_t written = 0;
            unstuff_chunk_scalar(st_, slab_ + total, kSlabCap - total, written);
            total += written;
            if (written == 0u) break;
        }
        std::memset(slab_ + total, 0, 64);
        ptr_ = slab_;
        end_ = slab_ + total;
        bb_ = (ptr_ < end_) ? (detail::load_u64_be(ptr_) << bc_) : 0ULL;
    }

    LJ_FORCE_INLINE bool ensure_fast() noexcept {
        sync_regs();
        if ((end_ - ptr_) < kFastMargin && !st_.hit_marker && st_.src_pos < st_.src_end) {
            refill_slab();
        }
        if ((end_ - ptr_) >= kFastMargin) {
            bb_ = detail::load_u64_be(ptr_) << bc_;
            return true;
        }
        return false;
    }

    LJ_FORCE_INLINE void sync_regs() noexcept {
        ptr_ += (bc_ >> 3);
        bc_ &= 7u;
        if (ptr_ >= end_) {
            ptr_ = end_;
            bc_ = 0u;
            bb_ = 0ULL;
        }
    }

    LJ_FORCE_INLINE void load_regs(const uint8_t*& ptr, const uint8_t*& end, uint64_t& bb, uint32_t& bc) const noexcept {
        ptr = ptr_;
        end = end_;
        bb = bb_;
        bc = bc_;
    }

    LJ_FORCE_INLINE void store_regs(const uint8_t* ptr, uint64_t bb, uint32_t bc) noexcept {
        ptr_ = ptr;
        bb_ = bb;
        bc_ = bc;
        sync_regs();
    }

    LJ_FORCE_INLINE size_t avail_bits() const noexcept {
        if (ptr_ >= end_) return 0u;
        const size_t byte_bits = static_cast<size_t>(end_ - ptr_) * 8u;
        return (byte_bits > bc_) ? (byte_bits - bc_) : 0u;
    }

    LJ_FORCE_INLINE void advance_bits(uint32_t nbits) noexcept {
        bc_ += nbits;
        ptr_ += (bc_ >> 3);
        bc_ &= 7u;
        bb_ = (ptr_ < end_) ? (detail::load_u64_be(ptr_) << bc_) : 0ULL;
    }

    LJ_FORCE_INLINE bool ensure_bits(size_t need) noexcept {
        sync_regs();
        while (avail_bits() < need) {
            if (st_.hit_marker || st_.src_pos >= st_.src_end) return false;
            const size_t prev_bytes = static_cast<size_t>(end_ - ptr_);
            refill_slab();
            if (static_cast<size_t>(end_ - ptr_) <= prev_bytes && avail_bits() < need) return false;
        }
        bb_ = (ptr_ < end_) ? (detail::load_u64_be(ptr_) << bc_) : 0ULL;
        return true;
    }

    LJ_FORCE_INLINE bool read_bits(int nbits, uint32_t& out_val) noexcept {
        if (nbits == 0) {
            out_val = 0;
            return true;
        }
        if (avail_bits() < static_cast<size_t>(nbits)) {
            if (!ensure_bits(static_cast<size_t>(nbits))) return false;
        }
        out_val = static_cast<uint32_t>(bb_ >> (64 - nbits));
        advance_bits(static_cast<uint32_t>(nbits));
        return true;
    }

    LJ_FORCE_INLINE bool read_one_bit(uint32_t& out_bit) noexcept {
        if (avail_bits() == 0u) {
            if (!ensure_bits(1u)) return false;
        }
        out_bit = static_cast<uint32_t>(bb_ >> 63);
        advance_bits(1u);
        return true;
    }

    template <typename HuffTbl>
    LJ_FORCE_INLINE BitStatus decode_symbol_slow_regs(const uint8_t*& ptr, const uint8_t*& end,
                                                      uint64_t& bb, uint32_t& bc,
                                                      const HuffTbl& tbl, uint8_t& out_sym) noexcept {
        ptr += (bc >> 3);
        bc &= 7u;
        if ((end - ptr) < 8) {
            store_regs(ptr, bb, bc);
            const BitStatus st = decode_symbol_checked(tbl, out_sym);
            load_regs(ptr, end, bb, bc);
            return st;
        }
        bb = detail::load_u64_be(ptr) << bc;
        int32_t code = static_cast<int32_t>(bb >> (64 - HuffTbl::kFastBits));
        for (int l = HuffTbl::kFastBits + 1; l <= 16; ++l) {
            code = (code << 1) | static_cast<int32_t>((bb >> (64 - l)) & 1ULL);
            if (code <= tbl.maxcode[l]) {
                const int32_t val_idx = tbl.valoffset[l] + code;
                if (val_idx < 0 || val_idx >= tbl.num_syms) return BitStatus::InvalidCode;
                bb <<= l;
                bc += static_cast<uint32_t>(l);
                out_sym = tbl.huffval[val_idx];
                return BitStatus::Ok;
            }
        }
        return BitStatus::InvalidCode;
    }

    template <typename HuffTbl>
    LJ_FORCE_INLINE BitStatus decode_symbol_checked(const HuffTbl& tbl, uint8_t& out_sym) noexcept {
        if (avail_bits() < 16u) {
            ensure_bits(16u);
        }
        if (avail_bits() >= 16u) {
            bb_ = detail::load_u64_be(ptr_) << bc_;
            const uint32_t idx = static_cast<uint32_t>(bb_ >> (64 - HuffTbl::kFastBits));
            int32_t code = static_cast<int32_t>(idx);
            // Peek up to 16 bits cleanly since >= 16 real bits exist in bb_.
            for (int l = 1; l <= HuffTbl::kFastBits; ++l) {
                const int32_t c = static_cast<int32_t>(bb_ >> (64 - l));
                if (c <= tbl.maxcode[l]) {
                    const int32_t val_idx = tbl.valoffset[l] + c;
                    if (val_idx < 0 || val_idx >= tbl.num_syms) return BitStatus::InvalidCode;
                    advance_bits(static_cast<uint32_t>(l));
                    out_sym = tbl.huffval[val_idx];
                    return BitStatus::Ok;
                }
            }
            for (int l = HuffTbl::kFastBits + 1; l <= 16; ++l) {
                code = (code << 1) | static_cast<int32_t>((bb_ >> (64 - l)) & 1ULL);
                if (code <= tbl.maxcode[l]) {
                    const int32_t val_idx = tbl.valoffset[l] + code;
                    if (val_idx < 0 || val_idx >= tbl.num_syms) return BitStatus::InvalidCode;
                    advance_bits(static_cast<uint32_t>(l));
                    out_sym = tbl.huffval[val_idx];
                    return BitStatus::Ok;
                }
            }
            return BitStatus::InvalidCode;
        }

        int32_t code = 0;
        for (int l = 1; l <= 16; ++l) {
            uint32_t bit = 0;
            if (!read_one_bit(bit)) return BitStatus::EofOrMarker;
            code = (code << 1) | static_cast<int32_t>(bit);
            if (code <= tbl.maxcode[l]) {
                const int32_t val_idx = tbl.valoffset[l] + code;
                if (val_idx < 0 || val_idx >= tbl.num_syms) return BitStatus::InvalidCode;
                out_sym = tbl.huffval[val_idx];
                return BitStatus::Ok;
            }
        }
        return BitStatus::InvalidCode;
    }

    LJ_FORCE_INLINE BitStatus decode_dc_checked(const DcHuffTable& tbl, int32_t& diff, int max_cat) noexcept {
        if (avail_bits() >= static_cast<size_t>(ScalarHuffTable::kFastBits + max_cat)) {
            bb_ = detail::load_u64_be(ptr_) << bc_;
            const uint32_t idx = static_cast<uint32_t>(bb_ >> (64 - ScalarHuffTable::kFastBits));
            const uint16_t entry = tbl.codes.lut[idx];
            const int len = entry >> 8;
            const int cat = entry & 255;
            if (len && cat <= max_cat) {
                const int total = len + cat;
                const uint32_t raw = static_cast<uint32_t>(bb_ >> (64 - total)) & ((1u << cat) - 1u);
                diff = cat ? huff_extend(raw, cat) : 0;
                advance_bits(static_cast<uint32_t>(total));
                return BitStatus::Ok;
            }
        }
        uint8_t cat = 0;
        const BitStatus st = decode_symbol_checked(tbl.codes, cat);
        if (st != BitStatus::Ok) return st;
        if (cat > max_cat) return BitStatus::InvalidCode;
        uint32_t raw = 0;
        if (!read_bits(cat, raw)) return BitStatus::EofOrMarker;
        diff = cat ? huff_extend(raw, cat) : 0;
        return BitStatus::Ok;
    }

    bool consume_restart_marker(uint8_t expected_rst_idx, ErrorPolicy policy, uint32_t& warnings) noexcept {
        sync_regs();
        if (ptr_ < end_ && bc_ > 0u) {
            const uint32_t pad = 8u - bc_;
            const uint64_t expected_ones = (1ULL << pad) - 1ULL;
            const uint64_t actual = (detail::load_u64_be(ptr_) << bc_) >> (64 - pad);
            if (actual != expected_ones) {
                warnings |= static_cast<uint32_t>(WarningFlag::PaddingBitsInvalid);
            }
            ++ptr_;
            bc_ = 0u;
        }

        // Discard any leftover buffered full bytes in strict/permissive mode.
        if (ptr_ < end_) {
            if (policy == ErrorPolicy::Strict) return false;
            ptr_ = end_;
        }

        // Scan forward through src if marker wasn't reached yet.
        while (!st_.hit_marker && st_.src_pos < st_.src_end) {
            uint8_t tmp[256];
            size_t written = 0;
            unstuff_chunk_scalar(st_, tmp, sizeof(tmp), written);
            if (written > 0u && policy == ErrorPolicy::Strict) {
                return false;
            }
            if (written == 0u && !st_.hit_marker) break;
        }
        if (!st_.hit_marker) return false;

        const uint8_t expected_marker = static_cast<uint8_t>(0xD0 + (expected_rst_idx & 7));
        if (st_.pending_marker != expected_marker) {
            if (st_.pending_marker >= 0xD0 && st_.pending_marker <= 0xD7) {
                if (policy == ErrorPolicy::Strict) return false;
                warnings |= static_cast<uint32_t>(WarningFlag::RestartMarkerMismatch);
            } else {
                return false;
            }
        }

        st_.src_pos = st_.after_marker_src_pos;
        st_.hit_marker = false;
        st_.pending_marker = 0;
        st_.prev_was_ff = false;
        ptr_ = slab_;
        end_ = slab_;
        bc_ = 0u;
        bb_ = 0ULL;
        refill_slab();
        return true;
    }

    size_t current_byte_offset() const noexcept {
        return st_.hit_marker ? st_.marker_src_pos : st_.src_pos;
    }

    uint8_t current_bit_offset() const noexcept {
        return static_cast<uint8_t>(bc_ & 7u);
    }

private:
    UnstuffState st_{};
    const uint8_t* ptr_ = nullptr;
    const uint8_t* end_ = nullptr;
    uint64_t bb_ = 0;
    uint32_t bc_ = 0;
    uint8_t slab_[kSlabCap + 64];
};

DecodeResult make_entropy_err(ErrorCode code, uint32_t warnings, const ProgressiveSlabReader& br,
                              uint16_t scan_idx, uint16_t comp_idx, uint32_t mcu_idx) noexcept {
    DecodeResult r{};
    r.code = code;
    r.warnings = warnings;
    r.diag.byte_offset = br.current_byte_offset();
    r.diag.bit_offset = br.current_bit_offset();
    r.diag.scan_index = scan_idx;
    r.diag.component_index = comp_idx;
    r.diag.mcu_index = mcu_idx;
    r.diag.backend = BackendId::Scalar;
    return r;
}

LJ_FORCE_INLINE BitStatus decode_dc_coeff_regs(ProgressiveSlabReader& br,
                                               const uint8_t*& ptr, const uint8_t*& end,
                                               uint64_t& bb, uint32_t& bc,
                                               const DcHuffTable& tbl, int max_cat, int32_t& diff) noexcept {
    ptr += (bc >> 3);
    bc &= 7u;
    if ((end - ptr) < 8) {
        br.store_regs(ptr, bb, bc);
        if (!br.ensure_fast()) {
            const BitStatus st = br.decode_dc_checked(tbl, diff, max_cat);
            br.load_regs(ptr, end, bb, bc);
            return st;
        }
        br.load_regs(ptr, end, bb, bc);
    }
    bb = detail::load_u64_be(ptr) << bc;
    const uint32_t e = tbl.fast_lut[bb >> 55];
    const uint32_t tag = e & DcHuffTable::kTagMask;
    if (tag == DcHuffTable::kTagFused) [[likely]] {
        const uint32_t tb = e & 15u;
        bb <<= tb;
        bc += tb;
        diff = static_cast<int16_t>(e >> 16);
        return BitStatus::Ok;
    }
    uint8_t cat = 0;
    if (tag == DcHuffTable::kTagCodeOnly) {
        const uint32_t len = e & 15u;
        bb <<= len;
        bc += len;
        cat = static_cast<uint8_t>(e >> 16);
    } else {
        const BitStatus st = br.decode_symbol_slow_regs(ptr, end, bb, bc, tbl.codes, cat);
        if (st != BitStatus::Ok) return st;
    }
    if (cat > max_cat) return BitStatus::InvalidCode;
    if (cat == 0u) {
        diff = 0;
        return BitStatus::Ok;
    }
    if (bc > 48u) {
        ptr += (bc >> 3);
        bc &= 7u;
        if ((end - ptr) < 8) {
            br.store_regs(ptr, bb, bc);
            uint32_t raw = 0;
            if (!br.read_bits(cat, raw)) {
                br.load_regs(ptr, end, bb, bc);
                return BitStatus::EofOrMarker;
            }
            br.load_regs(ptr, end, bb, bc);
            diff = huff_extend(raw, cat);
            return BitStatus::Ok;
        }
        bb = detail::load_u64_be(ptr) << bc;
    }
    const uint32_t raw = static_cast<uint32_t>(bb >> (64u - cat));
    bb <<= cat;
    bc += cat;
    diff = huff_extend(raw, cat);
    return BitStatus::Ok;
}

LJ_FORCE_INLINE BitStatus apply_refine_bit(int16_t& coefficient, uint32_t bit, int step) noexcept {
    const int32_t c = coefficient;
    const int32_t need = static_cast<int32_t>(bit) & static_cast<int32_t>((c & step) == 0);
    const int32_t add_mask = -need;
    const int32_t sign_mask = c >> 31;
    const int32_t signed_step = (step ^ sign_mask) - sign_mask;
    const int32_t updated = c + (signed_step & add_mask);
    if (static_cast<uint32_t>(updated - INT16_MIN) > 65535u) [[unlikely]] {
        return BitStatus::InvalidCode;
    }
    coefficient = static_cast<int16_t>(updated);
    return BitStatus::Ok;
}

template <bool Refine>
BitStatus decode_ac_band_checked(ProgressiveSlabReader& br, const AcHuffTable& ac_tbl,
                                 int ss, int se, int step, int max_ac_size,
                                 int16_t* block, int k, uint32_t& eobrun) noexcept {
    auto correct = [&](int16_t& value) noexcept -> BitStatus {
        uint32_t bit{};
        if (!br.read_bits(1, bit)) return BitStatus::EofOrMarker;
        return apply_refine_bit(value, bit, step);
    };
    while (!eobrun && k <= se) {
        uint8_t symbol{};
        const BitStatus status = br.decode_symbol_checked(ac_tbl, symbol);
        if (status != BitStatus::Ok) return status;
        int zeros = symbol >> 4;
        const int size = symbol & 15;
        uint32_t bits{};
        if (!size && zeros < 15) {
            if (!br.read_bits(zeros, bits)) return BitStatus::EofOrMarker;
            eobrun = (1u << zeros) + bits;
            break;
        }
        if (size > (Refine ? 1 : max_ac_size)) return BitStatus::InvalidCode;
        int value = 0;
        if constexpr (Refine) {
            if (size && !br.read_bits(1, bits)) return BitStatus::EofOrMarker;
            value = bits ? step : -step;
        }
        for (;;) {
            if (k > se) return BitStatus::InvalidCode;
            auto& coefficient = block[tables::ZIGZAG_TO_NATURAL[k++]];
            if constexpr (Refine) {
                if (coefficient) {
                    const BitStatus refined = correct(coefficient);
                    if (refined != BitStatus::Ok) return refined;
                    continue;
                }
            }
            if (zeros-- > 0) continue;
            if (size) {
                if constexpr (!Refine) {
                    if (!br.read_bits(size, bits)) return BitStatus::EofOrMarker;
                    value = huff_extend(bits, size) * step;
                }
                if (value < INT16_MIN || value > INT16_MAX) return BitStatus::InvalidCode;
                coefficient = static_cast<int16_t>(value);
            }
            break;
        }
    }
    if (eobrun) {
        if constexpr (Refine) {
            for (; k <= se; ++k) {
                auto& coefficient = block[tables::ZIGZAG_TO_NATURAL[k]];
                if (coefficient) {
                    const BitStatus status = correct(coefficient);
                    if (status != BitStatus::Ok) return status;
                }
            }
        }
        --eobrun;
    }
    (void)ss;
    return BitStatus::Ok;
}

template <bool SafeStep>
LJ_FORCE_INLINE BitStatus decode_ac_first_block(ProgressiveSlabReader& br,
                                                const uint8_t*& ptr, const uint8_t*& end,
                                                uint64_t& bb, uint32_t& bc,
                                                const AcHuffTable& ac_tbl,
                                                int ss, int se, int step, int max_ac_size,
                                                int16_t* block, uint32_t& eobrun) noexcept {
    int k = ss;
    ptr += (bc >> 3);
    bc &= 7u;
    if ((end - ptr) < ProgressiveSlabReader::kFastMargin) {
        br.store_regs(ptr, bb, bc);
        if (!br.ensure_fast()) {
            const BitStatus st = decode_ac_band_checked<false>(br, ac_tbl, ss, se, step, max_ac_size, block, k, eobrun);
            br.load_regs(ptr, end, bb, bc);
            return st;
        }
        br.load_regs(ptr, end, bb, bc);
    }
    bb = detail::load_u64_be(ptr) << bc;
    uint32_t steps_left = 4u;

    while (k <= se) {
        if (steps_left == 0u) {
            ptr += (bc >> 3);
            bc &= 7u;
            if ((end - ptr) < ProgressiveSlabReader::kFastMargin) {
                br.store_regs(ptr, bb, bc);
                if (!br.ensure_fast()) {
                    const BitStatus st = decode_ac_band_checked<false>(br, ac_tbl, ss, se, step, max_ac_size, block, k, eobrun);
                    br.load_regs(ptr, end, bb, bc);
                    return st;
                }
                br.load_regs(ptr, end, bb, bc);
            }
            bb = detail::load_u64_be(ptr) << bc;
            steps_left = 4u;
        }

        const uint32_t e = ac_tbl.fast_lut[bb >> (64 - AcHuffTable::kFastBits)];
        const uint32_t tag = e & AcHuffTable::kTagMask;
        if (tag == AcHuffTable::kTagFusedAc) [[likely]] {
            const int dest = k + static_cast<int>((e >> 8) & 15u);
            if (dest > se) return BitStatus::InvalidCode;
            const uint32_t tb = e & 15u;
            bb <<= tb;
            bc += tb;
            const int8_t val = static_cast<int8_t>((e >> 16) & 0xFFu);
            if constexpr (SafeStep) {
                block[tables::ZIGZAG_TO_NATURAL[dest]] = static_cast<int16_t>(static_cast<int32_t>(val) * step);
            } else {
                const int32_t scaled = static_cast<int32_t>(val) * step;
                if (scaled < INT16_MIN || scaled > INT16_MAX) return BitStatus::InvalidCode;
                block[tables::ZIGZAG_TO_NATURAL[dest]] = static_cast<int16_t>(scaled);
            }
            k = dest + 1;
            --steps_left;
            continue;
        }
        if (tag == AcHuffTable::kTagFusedEob) {
            const uint32_t tb = e & 15u;
            bb <<= tb;
            bc += tb;
            eobrun = ((e >> 8) & 0xFFFFu) - 1u;
            return BitStatus::Ok;
        }

        // Slow / CodeOnly: refill to guarantee >= 57 bits (covers up to 16-bit code + 14-bit val).
        ptr += (bc >> 3);
        bc &= 7u;
        if ((end - ptr) < ProgressiveSlabReader::kFastMargin) {
            br.store_regs(ptr, bb, bc);
            if (!br.ensure_fast()) {
                const BitStatus st = decode_ac_band_checked<false>(br, ac_tbl, ss, se, step, max_ac_size, block, k, eobrun);
                br.load_regs(ptr, end, bb, bc);
                return st;
            }
            br.load_regs(ptr, end, bb, bc);
        }
        bb = detail::load_u64_be(ptr) << bc;

        uint8_t rs = 0;
        if (tag == AcHuffTable::kTagCodeOnly) {
            const uint32_t len = e & 15u;
            bb <<= len;
            bc += len;
            rs = static_cast<uint8_t>((e >> 8) & 0xFFu);
        } else {
            const BitStatus st = br.decode_symbol_slow_regs(ptr, end, bb, bc, ac_tbl, rs);
            if (st != BitStatus::Ok) return st;
        }

        const int r = rs >> 4;
        const int s = rs & 15;
        if (s == 0 && r < 15) {
            if (r == 0) {
                eobrun = 0u;
                return BitStatus::Ok;
            }
            const uint32_t extra = static_cast<uint32_t>(bb >> (64 - r));
            bb <<= r;
            bc += static_cast<uint32_t>(r);
            eobrun = ((1u << r) + extra) - 1u;
            return BitStatus::Ok;
        }
        if (s > max_ac_size) return BitStatus::InvalidCode;
        k += r;
        if (s == 0) {
            // ZRL (r == 15) skips 16 zeros.
            if (k > se) return BitStatus::InvalidCode;
            ++k;
            steps_left = 0u;
            continue;
        }
        if (k > se) return BitStatus::InvalidCode;
        const uint32_t raw = static_cast<uint32_t>(bb >> (64 - s));
        bb <<= s;
        bc += static_cast<uint32_t>(s);
        const int32_t scaled = huff_extend(raw, s) * step;
        if (scaled < INT16_MIN || scaled > INT16_MAX) return BitStatus::InvalidCode;
        block[tables::ZIGZAG_TO_NATURAL[k++]] = static_cast<int16_t>(scaled);
        steps_left = 0u;
    }
    return BitStatus::Ok;
}

LJ_FORCE_INLINE BitStatus decode_ac_refine_block(ProgressiveSlabReader& br,
                                                 const uint8_t*& ptr, const uint8_t*& end,
                                                 uint64_t& bb, uint32_t& bc,
                                                 const AcHuffTable& ac_tbl,
                                                 int ss, int se, int step,
                                                 int16_t* block, uint32_t& eobrun) noexcept {
    int k = ss;
    auto refill_block = [&]() noexcept -> bool {
        ptr += (bc >> 3);
        bc &= 7u;
        if ((end - ptr) < ProgressiveSlabReader::kFastMargin) {
            br.store_regs(ptr, bb, bc);
            if (!br.ensure_fast()) {
                return false;
            }
            br.load_regs(ptr, end, bb, bc);
        }
        bb = detail::load_u64_be(ptr) << bc;
        return true;
    };

    if (eobrun == 0u) {
        if (bc >= 32u && !refill_block()) {
            const BitStatus st = decode_ac_band_checked<true>(br, ac_tbl, ss, se, step, 1, block, k, eobrun);
            br.load_regs(ptr, end, bb, bc);
            return st;
        }
        if ((end - ptr) < ProgressiveSlabReader::kFastMargin && !refill_block()) {
            const BitStatus st = decode_ac_band_checked<true>(br, ac_tbl, ss, se, step, 1, block, k, eobrun);
            br.load_regs(ptr, end, bb, bc);
            return st;
        }
    }

    while (!eobrun && k <= se) {
        if (bc >= 32u && !refill_block()) {
            const BitStatus st = decode_ac_band_checked<true>(br, ac_tbl, ss, se, step, 1, block, k, eobrun);
            br.load_regs(ptr, end, bb, bc);
            return st;
        }
        const uint32_t e = ac_tbl.fast_lut[bb >> (64 - AcHuffTable::kFastBits)];
        const uint32_t tag = e & AcHuffTable::kTagMask;
        int zeros = 0;
        int size  = 0;
        int value = 0;

        if (tag == AcHuffTable::kTagFusedEob) {
            const uint32_t tb = e & 15u;
            bb <<= tb;
            bc += tb;
            eobrun = (e >> 8) & 0xFFFFu;
            break;
        } else if (tag == AcHuffTable::kTagFusedAc && (e & AcHuffTable::kSizeOneBit)) [[likely]] {
            const uint32_t tb = e & 15u;
            bb <<= tb;
            bc += tb;
            zeros = static_cast<int>((e >> 8) & 15u);
            size = 1;
            const int8_t sign = static_cast<int8_t>((e >> 16) & 0xFFu);
            value = static_cast<int>(sign) * step;
        } else if (tag == AcHuffTable::kTagFusedAc) {
            return BitStatus::InvalidCode;
        } else {
            if (bc >= 24u && !refill_block()) {
                const BitStatus st = decode_ac_band_checked<true>(br, ac_tbl, ss, se, step, 1, block, k, eobrun);
                br.load_regs(ptr, end, bb, bc);
                return st;
            }
            uint8_t rs = 0;
            if (tag == AcHuffTable::kTagCodeOnly) {
                const uint32_t len = e & 15u;
                bb <<= len;
                bc += len;
                rs = static_cast<uint8_t>((e >> 8) & 0xFFu);
            } else {
                const BitStatus st = br.decode_symbol_slow_regs(ptr, end, bb, bc, ac_tbl, rs);
                if (st != BitStatus::Ok) return st;
            }
            zeros = rs >> 4;
            size = rs & 15;
            if (size == 0 && zeros < 15) {
                if (zeros > 0) {
                    const uint32_t extra = static_cast<uint32_t>(bb >> (64 - zeros));
                    bb <<= zeros;
                    bc += static_cast<uint32_t>(zeros);
                    eobrun = (1u << zeros) + extra;
                } else {
                    eobrun = 1u;
                }
                break;
            }
            if (size > 1) return BitStatus::InvalidCode;
            if (size) {
                const uint32_t bit = static_cast<uint32_t>(bb >> 63);
                bb <<= 1;
                ++bc;
                value = bit ? step : -step;
            }
        }

        for (;;) {
            if (k > se) return BitStatus::InvalidCode;
            int16_t& coefficient = block[tables::ZIGZAG_TO_NATURAL[k++]];
            if (coefficient) {
                if (bc >= 48u && !refill_block()) {
                    br.store_regs(ptr, bb, bc);
                    uint32_t bit = 0;
                    if (!br.read_bits(1, bit)) {
                        br.load_regs(ptr, end, bb, bc);
                        return BitStatus::EofOrMarker;
                    }
                    br.load_regs(ptr, end, bb, bc);
                    const BitStatus rf = apply_refine_bit(coefficient, bit, step);
                    if (rf != BitStatus::Ok) return rf;
                    continue;
                }
                const uint32_t bit = static_cast<uint32_t>(bb >> 63);
                bb <<= 1;
                ++bc;
                const BitStatus rf = apply_refine_bit(coefficient, bit, step);
                if (rf != BitStatus::Ok) return rf;
                continue;
            }
            if (zeros-- > 0) continue;
            if (size) {
                if (value < INT16_MIN || value > INT16_MAX) return BitStatus::InvalidCode;
                coefficient = static_cast<int16_t>(value);
            }
            break;
        }
    }

    if (eobrun) {
        if (k <= se) {
            if (bc >= 16u && !refill_block()) {
                const BitStatus st = decode_ac_band_checked<true>(br, ac_tbl, ss, se, step, 1, block, k, eobrun);
                br.load_regs(ptr, end, bb, bc);
                return st;
            }
            if ((end - ptr) < ProgressiveSlabReader::kFastMargin && !refill_block()) {
                const BitStatus st = decode_ac_band_checked<true>(br, ac_tbl, ss, se, step, 1, block, k, eobrun);
                br.load_regs(ptr, end, bb, bc);
                return st;
            }
            auto refine_one = [&](int idx_k) noexcept -> BitStatus {
                int16_t& coefficient = block[tables::ZIGZAG_TO_NATURAL[idx_k]];
                if (!coefficient) return BitStatus::Ok;
                if (bc >= 56u && !refill_block()) {
                    br.store_regs(ptr, bb, bc);
                    uint32_t bit = 0;
                    if (!br.read_bits(1, bit)) {
                        br.load_regs(ptr, end, bb, bc);
                        return BitStatus::EofOrMarker;
                    }
                    br.load_regs(ptr, end, bb, bc);
                    return apply_refine_bit(coefficient, bit, step);
                }
                const uint32_t bit = static_cast<uint32_t>(bb >> 63);
                bb <<= 1;
                ++bc;
                return apply_refine_bit(coefficient, bit, step);
            };
            for (; k + 3 <= se; ) {
                const int16_t v0 = block[tables::ZIGZAG_TO_NATURAL[k]];
                const int16_t v1 = block[tables::ZIGZAG_TO_NATURAL[k + 1]];
                const int16_t v2 = block[tables::ZIGZAG_TO_NATURAL[k + 2]];
                const int16_t v3 = block[tables::ZIGZAG_TO_NATURAL[k + 3]];
                if ((v0 | v1 | v2 | v3) == 0) {
                    k += 4;
                    continue;
                }
                for (int lane = 0; lane < 4; ++lane, ++k) {
                    const BitStatus st = refine_one(k);
                    if (st != BitStatus::Ok) return st;
                }
            }
            for (; k <= se; ++k) {
                const BitStatus st = refine_one(k);
                if (st != BitStatus::Ok) return st;
            }
        }
        --eobrun;
    }
    return BitStatus::Ok;
}

template <typename ScanState>
bool check_restart_step(ProgressiveSlabReader& br, const uint8_t*& ptr, const uint8_t*& end,
                        uint64_t& bb, uint32_t& bc, const ScanDescription* scan,
                        const DecodeOptions& opt, uint32_t& warnings,
                        uint16_t& restarts_left, uint8_t& next_rst_idx,
                        uint32_t mcu_idx, int32_t dc_pred[4], uint32_t& eobrun,
                        ScanState& state, DecodeResult& abort_result) noexcept {
    if (restarts_left == 0u) {
        br.store_regs(ptr, bb, bc);
        if (eobrun && opt.error_policy == ErrorPolicy::Strict) {
            abort_result = make_entropy_err(ErrorCode::CorruptEntropy, warnings, br, scan->scan_index, 0, mcu_idx);
            state = ScanState::StrictAbort;
            return false;
        }
        if (!br.consume_restart_marker(next_rst_idx, opt.error_policy, warnings)) {
            abort_result = make_entropy_err(ErrorCode::TruncatedInput, warnings, br, scan->scan_index, 0, mcu_idx);
            state = ScanState::TruncAbort;
            return false;
        }
        br.load_regs(ptr, end, bb, bc);
        next_rst_idx = static_cast<uint8_t>((next_rst_idx + 1u) & 7u);
        eobrun = 0u;
        restarts_left = scan->restart_interval;
        dc_pred[0] = dc_pred[1] = dc_pred[2] = dc_pred[3] = 0;
    }
    --restarts_left;
    return true;
}

} // namespace

DecodeResult decode_scans_scalar(std::span<const uint8_t> src,
                                 const ParsedFrame& frame,
                                 const DecodeOptions& opt,
                                 ComponentCoeffs comp_coeffs[4],
                                 bool& out_concealed,
                                 const uint32_t* max_block_y) noexcept {
    out_concealed = false;
    uint32_t warnings = frame.warnings;

    const int max_dc_cat = (frame.info.precision == 12u) ? 15 : 11;
    const int max_ac_size = (frame.info.precision == 12u) ? 14 : 10;

    ProgressiveSlabReader br;

    for (const ScanDescription* scan = frame.scans_head; scan; scan = scan->next) {
        if (opt.is_cancelled()) return {ErrorCode::Cancelled, warnings};
        DcHuffTable dc_tables[4]{};
        AcHuffTable ac_tables[4];

        for (uint8_t s = 0; s < scan->num_components; ++s) {
            const uint8_t td = scan->comps[s].dc_table_id;
            const uint8_t ta = scan->comps[s].ac_table_id;
            if ((!frame.info.is_progressive || (!scan->ss && !scan->ah)) && !dc_tables[td].codes.valid) {
                if (!dc_tables[td].build(scan->dc_specs[td])) {
                    DecodeResult err{};
                    err.code = ErrorCode::InvalidHuffmanTable;
                    err.warnings = warnings;
                    err.diag.scan_index = scan->scan_index;
                    return err;
                }
            }
            if ((!frame.info.is_progressive || scan->ss) && !ac_tables[ta].valid) {
                if (!ac_tables[ta].build(scan->ac_specs[ta])) {
                    DecodeResult err{};
                    err.code = ErrorCode::InvalidHuffmanTable;
                    err.warnings = warnings;
                    err.diag.scan_index = scan->scan_index;
                    return err;
                }
            }
        }

        br.reset_scan(src.data(), scan->entropy_start, scan->entropy_end);
        int32_t dc_pred[4]{0, 0, 0, 0};
        uint16_t restarts_left = scan->restart_interval;
        uint32_t eobrun = 0;
        uint8_t next_rst_idx = 0;

        const uint32_t mcu_cols = scan->mcu_cols;
        const uint32_t mcu_rows = scan->mcu_rows;
        uint32_t stop_rows = mcu_rows;
        if (max_block_y) {
            uint32_t need = 1u;
            for (uint8_t s = 0; s < scan->num_components; ++s) {
                const uint8_t ci = scan->comps[s].comp_index;
                const uint32_t by = max_block_y[ci];
                const uint32_t r = scan->is_interleaved
                    ? (by / (frame.info.components[ci].v_samp ? frame.info.components[ci].v_samp : 1u) + 1u)
                    : (by + 1u);
                if (r > need) need = r;
            }
            if (need < stop_rows) stop_rows = need;
        }

        enum class LoopState : uint8_t { Ok, StrictAbort, TruncAbort };
        LoopState loop_state = LoopState::Ok;
        DecodeResult abort_result{};

        const uint8_t* ptr = nullptr;
        const uint8_t* end = nullptr;
        uint64_t bb = 0;
        uint32_t bc = 0;
        br.load_regs(ptr, end, bb, bc);

        const int step = 1 << scan->al;

        if (frame.info.is_progressive) {
            if (!scan->ss && scan->ah == 0) {
                // 1. Progressive DC first scan
                for (uint32_t my = 0; my < stop_rows && loop_state == LoopState::Ok; ++my) {
                    if (opt.is_cancelled()) return DecodeResult{ErrorCode::Cancelled, warnings};
                    for (uint32_t mx = 0; mx < mcu_cols && loop_state == LoopState::Ok; ++mx) {
                        const uint32_t mcu_idx = my * mcu_cols + mx;
                        if (scan->restart_interval > 0) {
                            if (!check_restart_step(br, ptr, end, bb, bc, scan, opt, warnings,
                                                    restarts_left, next_rst_idx, mcu_idx, dc_pred, eobrun,
                                                    loop_state, abort_result)) {
                                break;
                            }
                        }
                        for (uint8_t b = 0; b < scan->mcu_blocks; ++b) {
                            const ScanBlockStep& sstep = scan->mcu_schedule[b];
                            const uint8_t ci = sstep.comp_index;
                            const uint32_t bx = scan->is_interleaved ? (mx * frame.info.components[ci].h_samp + sstep.sub_x) : mx;
                            const uint32_t by = scan->is_interleaved ? (my * frame.info.components[ci].v_samp + sstep.sub_y) : my;
                            int16_t* block = comp_coeffs[ci].blocks +
                                (static_cast<size_t>(by) * comp_coeffs[ci].mcu_blocks_h + bx) * 64u;
                            int32_t diff = 0;
                            const BitStatus st = decode_dc_coeff_regs(br, ptr, end, bb, bc, dc_tables[sstep.dc_table_id], max_dc_cat, diff);
                            if (st != BitStatus::Ok) {
                                std::memset(block, 0, 64 * sizeof(int16_t));
                                br.store_regs(ptr, bb, bc);
                                const ErrorCode code = (st == BitStatus::InvalidCode) ? ErrorCode::CorruptEntropy : ErrorCode::TruncatedInput;
                                abort_result = make_entropy_err(code, warnings, br, scan->scan_index, ci, mcu_idx);
                                loop_state = LoopState::TruncAbort;
                                break;
                            }
                            dc_pred[ci] += diff;
                            const int64_t val = int64_t{dc_pred[ci]} * step;
                            if (val < INT16_MIN || val > INT16_MAX) {
                                std::memset(block, 0, 64 * sizeof(int16_t));
                                br.store_regs(ptr, bb, bc);
                                abort_result = make_entropy_err(ErrorCode::CorruptEntropy, warnings, br, scan->scan_index, ci, mcu_idx);
                                loop_state = LoopState::TruncAbort;
                                break;
                            }
                            block[0] = static_cast<int16_t>(val);
                        }
                    }
                }
            } else if (!scan->ss) {
                // 2. Progressive DC refine scan (1 bit per block, batched register reads)
                for (uint32_t my = 0; my < stop_rows && loop_state == LoopState::Ok; ++my) {
                    if (opt.is_cancelled()) return DecodeResult{ErrorCode::Cancelled, warnings};
                    for (uint32_t mx = 0; mx < mcu_cols && loop_state == LoopState::Ok; ++mx) {
                        const uint32_t mcu_idx = my * mcu_cols + mx;
                        if (scan->restart_interval > 0) {
                            if (!check_restart_step(br, ptr, end, bb, bc, scan, opt, warnings,
                                                    restarts_left, next_rst_idx, mcu_idx, dc_pred, eobrun,
                                                    loop_state, abort_result)) {
                                break;
                            }
                        }
                        for (uint8_t b = 0; b < scan->mcu_blocks; ++b) {
                            const ScanBlockStep& sstep = scan->mcu_schedule[b];
                            const uint8_t ci = sstep.comp_index;
                            const uint32_t bx = scan->is_interleaved ? (mx * frame.info.components[ci].h_samp + sstep.sub_x) : mx;
                            const uint32_t by = scan->is_interleaved ? (my * frame.info.components[ci].v_samp + sstep.sub_y) : my;
                            int16_t* block = comp_coeffs[ci].blocks +
                                (static_cast<size_t>(by) * comp_coeffs[ci].mcu_blocks_h + bx) * 64u;
                            if (bc >= 48u || (end - ptr) < 8) {
                                ptr += (bc >> 3);
                                bc &= 7u;
                                if ((end - ptr) < 8) {
                                    br.store_regs(ptr, bb, bc);
                                    uint32_t bit = 0;
                                    if (!br.read_bits(1, bit)) {
                                        std::memset(block, 0, 64 * sizeof(int16_t));
                                        abort_result = make_entropy_err(ErrorCode::TruncatedInput, warnings, br, scan->scan_index, ci, mcu_idx);
                                        loop_state = LoopState::TruncAbort;
                                        break;
                                    }
                                    br.load_regs(ptr, end, bb, bc);
                                    block[0] = static_cast<int16_t>(block[0] | ((-static_cast<int32_t>(bit)) & step));
                                    continue;
                                }
                                bb = detail::load_u64_be(ptr) << bc;
                            }
                            const uint32_t bit = static_cast<uint32_t>(bb >> 63);
                            bb <<= 1;
                            ++bc;
                            block[0] = static_cast<int16_t>(block[0] | ((-static_cast<int32_t>(bit)) & step));
                        }
                    }
                }
            } else if (scan->ah == 0) {
                // 3. Progressive AC first scan (fast eobrun bulk skip + 11-bit LUT)
                const ScanBlockStep& sstep = scan->mcu_schedule[0];
                const uint8_t ci = sstep.comp_index;
                const AcHuffTable& ac_tbl = ac_tables[sstep.ac_table_id];
                const int ss = scan->ss;
                const int se = scan->se;
                const uint32_t comp_stride_h = comp_coeffs[ci].mcu_blocks_h;
                int16_t* const base_blocks = comp_coeffs[ci].blocks;
                const bool safe_step = (scan->al <= 8u);

                auto run_ac_first = [&]<bool SafeStep>() noexcept {
                    for (uint32_t my = 0; my < stop_rows && loop_state == LoopState::Ok; ++my) {
                        if (opt.is_cancelled()) { loop_state = LoopState::StrictAbort; abort_result = DecodeResult{ErrorCode::Cancelled, warnings}; break; }
                        int16_t* const row_ptr = base_blocks + static_cast<size_t>(my) * comp_stride_h * 64u;
                        for (uint32_t mx = 0; mx < mcu_cols && loop_state == LoopState::Ok; ) {
                            if (scan->restart_interval > 0) {
                                if (!check_restart_step(br, ptr, end, bb, bc, scan, opt, warnings,
                                                        restarts_left, next_rst_idx, my * mcu_cols + mx, dc_pred, eobrun,
                                                        loop_state, abort_result)) {
                                    break;
                                }
                                if (eobrun > 0u) {
                                    --eobrun;
                                    ++mx;
                                    continue;
                                }
                            } else if (eobrun > 0u) {
                                const uint32_t rem_cols = mcu_cols - mx;
                                const uint32_t skip = (eobrun < rem_cols) ? eobrun : rem_cols;
                                mx += skip;
                                eobrun -= skip;
                                continue;
                            }

                            int16_t* block = row_ptr + static_cast<size_t>(mx) * 64u;
                            const BitStatus st = decode_ac_first_block<SafeStep>(
                                br, ptr, end, bb, bc, ac_tbl, ss, se, step, max_ac_size, block, eobrun);
                            if (st != BitStatus::Ok) {
                                std::memset(block, 0, 64 * sizeof(int16_t));
                                br.store_regs(ptr, bb, bc);
                                const ErrorCode code = (st == BitStatus::InvalidCode) ? ErrorCode::CorruptEntropy : ErrorCode::TruncatedInput;
                                abort_result = make_entropy_err(code, warnings, br, scan->scan_index, ci, my * mcu_cols + mx);
                                loop_state = LoopState::TruncAbort;
                                break;
                            }
                            ++mx;
                        }
                    }
                };
                if (safe_step) run_ac_first.template operator()<true>();
                else           run_ac_first.template operator()<false>();
                if (abort_result.code == ErrorCode::Cancelled) return abort_result;
            } else {
                // 4. Progressive AC refine scan
                const ScanBlockStep& sstep = scan->mcu_schedule[0];
                const uint8_t ci = sstep.comp_index;
                const AcHuffTable& ac_tbl = ac_tables[sstep.ac_table_id];
                const int ss = scan->ss;
                const int se = scan->se;
                const uint32_t comp_stride_h = comp_coeffs[ci].mcu_blocks_h;
                int16_t* const base_blocks = comp_coeffs[ci].blocks;

                for (uint32_t my = 0; my < stop_rows && loop_state == LoopState::Ok; ++my) {
                    if (opt.is_cancelled()) return DecodeResult{ErrorCode::Cancelled, warnings};
                    int16_t* const row_ptr = base_blocks + static_cast<size_t>(my) * comp_stride_h * 64u;
                    for (uint32_t mx = 0; mx < mcu_cols && loop_state == LoopState::Ok; ++mx) {
                        const uint32_t mcu_idx = my * mcu_cols + mx;
                        if (scan->restart_interval > 0) {
                            if (!check_restart_step(br, ptr, end, bb, bc, scan, opt, warnings,
                                                    restarts_left, next_rst_idx, mcu_idx, dc_pred, eobrun,
                                                    loop_state, abort_result)) {
                                break;
                            }
                        }
                        int16_t* block = row_ptr + static_cast<size_t>(mx) * 64u;
                        const BitStatus st = decode_ac_refine_block(
                            br, ptr, end, bb, bc, ac_tbl, ss, se, step, block, eobrun);
                        if (st != BitStatus::Ok) {
                            std::memset(block, 0, 64 * sizeof(int16_t));
                            br.store_regs(ptr, bb, bc);
                            const ErrorCode code = (st == BitStatus::InvalidCode) ? ErrorCode::CorruptEntropy : ErrorCode::TruncatedInput;
                            abort_result = make_entropy_err(code, warnings, br, scan->scan_index, ci, mcu_idx);
                            loop_state = LoopState::TruncAbort;
                            break;
                        }
                    }
                }
            }
        } else {
            // 5. Sequential buffered scan (e.g. multi-scan baseline, 12-bit, 4:4:0)
            for (uint32_t my = 0; my < stop_rows && loop_state == LoopState::Ok; ++my) {
                if (opt.is_cancelled()) return DecodeResult{ErrorCode::Cancelled, warnings};
                for (uint32_t mx = 0; mx < mcu_cols && loop_state == LoopState::Ok; ++mx) {
                    const uint32_t mcu_idx = my * mcu_cols + mx;
                    if (scan->restart_interval > 0) {
                        if (!check_restart_step(br, ptr, end, bb, bc, scan, opt, warnings,
                                                restarts_left, next_rst_idx, mcu_idx, dc_pred, eobrun,
                                                loop_state, abort_result)) {
                            break;
                        }
                    }
                    for (uint8_t b = 0; b < scan->mcu_blocks; ++b) {
                        const ScanBlockStep& sstep = scan->mcu_schedule[b];
                        const uint8_t ci = sstep.comp_index;
                        const DcHuffTable& dc_tbl = dc_tables[sstep.dc_table_id];
                        const AcHuffTable& ac_tbl = ac_tables[sstep.ac_table_id];
                        const uint32_t bx = scan->is_interleaved ? (mx * frame.info.components[ci].h_samp + sstep.sub_x) : mx;
                        const uint32_t by = scan->is_interleaved ? (my * frame.info.components[ci].v_samp + sstep.sub_y) : my;
                        int16_t* block = comp_coeffs[ci].blocks +
                            (static_cast<size_t>(by) * comp_coeffs[ci].mcu_blocks_h + bx) * 64u;

                        int32_t diff = 0;
                        BitStatus st = decode_dc_coeff_regs(br, ptr, end, bb, bc, dc_tbl, max_dc_cat, diff);
                        if (st != BitStatus::Ok) {
                            br.store_regs(ptr, bb, bc);
                            const ErrorCode ec = (st == BitStatus::InvalidCode) ? ErrorCode::CorruptEntropy : ErrorCode::TruncatedInput;
                            abort_result = make_entropy_err(ec, warnings, br, scan->scan_index, ci, mcu_idx);
                            loop_state = LoopState::TruncAbort;
                            break;
                        }
                        int32_t dc_val = dc_pred[ci] + diff;
                        if (dc_val < -32768 || dc_val > 32767) {
                            br.store_regs(ptr, bb, bc);
                            abort_result = make_entropy_err(ErrorCode::CorruptEntropy, warnings, br, scan->scan_index, ci, mcu_idx);
                            loop_state = LoopState::TruncAbort;
                            break;
                        }
                        dc_pred[ci] = dc_val;
                        block[0] = static_cast<int16_t>(dc_val);

                        int k = 1;
                        ptr += (bc >> 3);
                        bc &= 7u;
                        if ((end - ptr) >= ProgressiveSlabReader::kFastMargin) {
                            bb = detail::load_u64_be(ptr) << bc;
                            uint32_t steps_left = 4u;
                            while (k < 64) {
                                if (steps_left == 0u) {
                                    ptr += (bc >> 3);
                                    bc &= 7u;
                                    if ((end - ptr) < ProgressiveSlabReader::kFastMargin) break;
                                    bb = detail::load_u64_be(ptr) << bc;
                                    steps_left = 4u;
                                }
                                const uint32_t e = ac_tbl.fast_lut[bb >> (64 - AcHuffTable::kFastBits)];
                                const uint32_t tag = e & AcHuffTable::kTagMask;
                                if (tag == AcHuffTable::kTagFusedAc) [[likely]] {
                                    const int dest = k + static_cast<int>((e >> 8) & 15u);
                                    if (dest >= 64) { st = BitStatus::InvalidCode; break; }
                                    const uint32_t tb = e & 15u;
                                    bb <<= tb;
                                    bc += tb;
                                    block[tables::ZIGZAG_TO_NATURAL[dest]] =
                                        static_cast<int16_t>(static_cast<int8_t>((e >> 16) & 0xFFu));
                                    k = dest + 1;
                                    --steps_left;
                                    continue;
                                }
                                if (tag == AcHuffTable::kTagFusedEob) {
                                    const uint32_t r_eob = (e >> 24) & 15u;
                                    if (r_eob != 0u && opt.error_policy == ErrorPolicy::Strict) {
                                        st = BitStatus::InvalidCode;
                                        break;
                                    }
                                    const uint32_t len = (e & 15u) - r_eob;
                                    bb <<= len;
                                    bc += len;
                                    k = 64;
                                    break;
                                }
                                ptr += (bc >> 3);
                                bc &= 7u;
                                if ((end - ptr) < ProgressiveSlabReader::kFastMargin) break;
                                bb = detail::load_u64_be(ptr) << bc;
                                uint8_t rs = 0;
                                if (tag == AcHuffTable::kTagCodeOnly) {
                                    const uint32_t len = e & 15u;
                                    bb <<= len;
                                    bc += len;
                                    rs = static_cast<uint8_t>((e >> 8) & 0xFFu);
                                } else {
                                    st = br.decode_symbol_slow_regs(ptr, end, bb, bc, ac_tbl, rs);
                                    if (st != BitStatus::Ok) break;
                                }
                                const int r = rs >> 4;
                                const int s = rs & 15;
                                if (s > 0) {
                                    if (s > max_ac_size) { st = BitStatus::InvalidCode; break; }
                                    k += r;
                                    if (k >= 64) { st = BitStatus::InvalidCode; break; }
                                    const uint32_t raw = static_cast<uint32_t>(bb >> (64 - s));
                                    bb <<= s;
                                    bc += static_cast<uint32_t>(s);
                                    block[tables::ZIGZAG_TO_NATURAL[k++]] = static_cast<int16_t>(huff_extend(raw, s));
                                    steps_left = 0u;
                                } else if (r == 15) {
                                    k += 16;
                                    if (k > 64) { st = BitStatus::InvalidCode; break; }
                                    steps_left = 0u;
                                } else {
                                    if (r != 0 && opt.error_policy == ErrorPolicy::Strict) {
                                        st = BitStatus::InvalidCode;
                                    } else {
                                        k = 64;
                                    }
                                    break;
                                }
                            }
                        }
                        if (st == BitStatus::Ok && k < 64) {
                            br.store_regs(ptr, bb, bc);
                            br.ensure_bits(16u);
                            while (k < 64) {
                                uint8_t rs = 0;
                                st = br.decode_symbol_checked(ac_tbl, rs);
                                if (st != BitStatus::Ok) break;
                                const int r = rs >> 4;
                                const int s = rs & 15;
                                if (s > 0) {
                                    if (s > max_ac_size) { st = BitStatus::InvalidCode; break; }
                                    k += r;
                                    if (k >= 64) { st = BitStatus::InvalidCode; break; }
                                    uint32_t raw = 0;
                                    if (!br.read_bits(s, raw)) { st = BitStatus::EofOrMarker; break; }
                                    block[tables::ZIGZAG_TO_NATURAL[k++]] = static_cast<int16_t>(huff_extend(raw, s));
                                } else if (r == 15) {
                                    k += 16;
                                    if (k > 64) { st = BitStatus::InvalidCode; break; }
                                } else {
                                    if (r != 0 && opt.error_policy == ErrorPolicy::Strict) st = BitStatus::InvalidCode;
                                    break;
                                }
                            }
                            br.load_regs(ptr, end, bb, bc);
                        }
                        if (st != BitStatus::Ok) {
                            std::memset(block, 0, 64 * sizeof(int16_t));
                            br.store_regs(ptr, bb, bc);
                            const ErrorCode ec = (st == BitStatus::InvalidCode) ? ErrorCode::CorruptEntropy : ErrorCode::TruncatedInput;
                            abort_result = make_entropy_err(ec, warnings, br, scan->scan_index, ci, mcu_idx);
                            loop_state = LoopState::TruncAbort;
                            break;
                        }
                    }
                }
            }
        }

        if (loop_state == LoopState::StrictAbort) {
            return abort_result;
        }
        br.store_regs(ptr, bb, bc);
        if (eobrun && stop_rows == mcu_rows && loop_state == LoopState::Ok && opt.error_policy == ErrorPolicy::Strict) {
            return make_entropy_err(ErrorCode::CorruptEntropy, warnings, br, scan->scan_index, 0, mcu_rows * mcu_cols);
        }
        if (loop_state != LoopState::Ok) {
            if (opt.error_policy == ErrorPolicy::Strict) {
                return abort_result;
            }
            out_concealed = true;
            warnings |= static_cast<uint32_t>(WarningFlag::TruncatedScanConcealed);
            break;
        }
    }

    DecodeResult ok_res{};
    ok_res.code = ErrorCode::Ok;
    ok_res.warnings = warnings;
    return ok_res;
}

} // namespace litejpeg
