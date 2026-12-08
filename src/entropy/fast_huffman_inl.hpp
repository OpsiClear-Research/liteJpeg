// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "platform/compiler.hpp"
#include "core/scan_description.hpp"
#include "core/tables.hpp"
#include "entropy/fast_huffman_types.hpp"
#include "entropy/block_sparsity.hpp"
#include "entropy/unstuff_inl.hpp"
#include "litejpeg/types.hpp"

#include <cstring>

namespace litejpeg {

LJ_FORCE_INLINE void EntropyStats::add(const EntropyStats& other) noexcept {
    blocks_total += other.blocks_total;
    blocks_dc_only += other.blocks_dc_only;
    blocks_4x4 += other.blocks_4x4;
    ac_lookups += other.ac_lookups;
    ac_pair_hits += other.ac_pair_hits;
}

LJ_FORCE_INLINE int32_t fast_huff_extend(uint32_t v, uint32_t nbits) noexcept {
    const int32_t vt = static_cast<int32_t>(1u << (nbits - 1u));
    if (static_cast<int32_t>(v) < vt) {
        return static_cast<int32_t>(v) + (1 - static_cast<int32_t>(1u << nbits));
    }
    return static_cast<int32_t>(v);
}

LJ_FORCE_INLINE int32_t fast_huff_extend_msb(uint64_t bb, uint32_t nbits) noexcept {
    const uint32_t sh = 64u - nbits;
    const int32_t pos = static_cast<int32_t>(bb >> sh);
    const int32_t neg = -static_cast<int32_t>((~bb) >> sh);
    return (static_cast<int64_t>(bb) < 0) ? pos : neg;
}

template <typename IsaTraits>
class SlabBitReader {
public:
    static constexpr size_t kSlabCap = 8192;
    static constexpr size_t kFastThreshold = 216; // >= 27 + 63*26 bits = 209 bytes max 8-bit block
    static constexpr ptrdiff_t k420McuMargin = static_cast<ptrdiff_t>(6u * kFastThreshold + 16u);

    SlabBitReader() noexcept = default;

    SlabBitReader(uint8_t* slab_mem, const uint8_t* src_base, size_t src_start, size_t src_end) noexcept
        : slab_(slab_mem) {
        st_.src_base = src_base;
        st_.src_pos  = src_start;
        st_.src_end  = src_end;
        ptr_ = slab_;
        end_ = slab_;
        refill_slab();
        load_initial();
    }

    // Zero-refill reader over an already-unstuffed buffer with >= 64 zero guard bytes after u_len.
    static SlabBitReader from_preunstuffed(const uint8_t* u_buf, size_t u_len, uint64_t start_bit) noexcept {
        SlabBitReader r;
        r.slab_ = const_cast<uint8_t*>(u_buf);
        r.end_  = const_cast<uint8_t*>(u_buf + u_len);
        r.st_.src_base   = nullptr;
        r.st_.src_pos    = 0;
        r.st_.src_end    = 0;
        r.st_.hit_marker = true;
        const size_t byte_off = static_cast<size_t>(start_bit >> 3);
        const size_t clamped  = (byte_off < u_len) ? byte_off : u_len;
        r.ptr_           = u_buf + clamped;
        r.bits_consumed_ = (byte_off < u_len) ? static_cast<uint32_t>(start_bit & 7u) : 0u;
        r.bitbuf_        = (r.ptr_ < r.end_) ? (detail::load_u64_be(r.ptr_) << r.bits_consumed_) : 0ULL;
        return r;
    }

    uint64_t current_bit_offset(const uint8_t* base) const noexcept {
        return static_cast<uint64_t>(ptr_ - base) * 8ULL + static_cast<uint64_t>(bits_consumed_);
    }

    void align_and_check_pad(uint32_t& warnings) noexcept {
        align_byte_and_check_pad(warnings);
    }

    LJ_FORCE_INLINE void ensure_block_slab() noexcept {
        if ((end_ - ptr_) < static_cast<ptrdiff_t>(kFastThreshold + 16) && !st_.hit_marker && st_.src_pos < st_.src_end) {
            refill_slab();
            // Re-sync bitbuf against new ptr_
            if (ptr_ < end_) {
                bitbuf_ = detail::load_u64_be(ptr_) << bits_consumed_;
            } else {
                bitbuf_ = 0;
            }
        }
    }

    LJ_FORCE_INLINE bool has_fast_block_margin() const noexcept {
        return (end_ - ptr_) >= static_cast<ptrdiff_t>(kFastThreshold + 16);
    }

    // Branchless refill: guarantees 57..64 valid MSB bits in bitbuf_.
    LJ_FORCE_INLINE static void refill_bits_regs(const uint8_t*& ptr, uint64_t& bb, uint32_t& bc) noexcept {
        ptr += (bc >> 3);
        bc &= 7u;
        bb = detail::load_u64_be(ptr) << bc;
    }

    LJ_FORCE_INLINE void refill_bits() noexcept {
        refill_bits_regs(ptr_, bitbuf_, bits_consumed_);
    }

    // Register-pinned baseline 8x8 block decoder (caller guarantees >= 232 bytes remaining in slab_).
    // Caller contract: `block` must have >= 65 int16_t elements (block[64] is a write-only dummy sink).
    template <bool CollectStats, bool SkipAc = false>
    LJ_FORCE_INLINE static ErrorCode decode_block_fast_regs(const uint8_t*& ptr,
                                                      uint64_t& bb,
                                                      uint32_t& bc,
                                                      const FastDcTable& dc_tbl,
                                                      const FastAcTable& ac_tbl,
                                                      int32_t& dc_pred,
                                                      int16_t* LJ_RESTRICT block,
                                                      BlockSparsity& out_sparsity,
                                                      ErrorPolicy policy,
                                                      EntropyStats* stats) noexcept {
        refill_bits_regs(ptr, bb, bc);

        // 1. Joint DC (+ optional EOB) decode (57 valid bits -> >= 48 valid bits left)
        const uint32_t dc_idx = static_cast<uint32_t>(bb >> (64 - FastDcTable::kFastBits));
        const uint32_t dc_e   = dc_tbl.lut[dc_idx];
        const uint32_t* const ac_lut = ac_tbl.lut;
        [[maybe_unused]] const uint8_t* const zz = tables::ZIGZAG_TO_NATURAL_COND;

        int32_t dc_val = 0;
        if ((dc_e & 0x20u) == 0u) [[likely]] {
            const int32_t diff = static_cast<int16_t>(static_cast<int32_t>(dc_e) >> 16);
            dc_val = dc_pred + diff;
            if (dc_val < -32768 || dc_val > 32767) [[unlikely]] {
                return ErrorCode::CorruptEntropy;
            }
            dc_pred = dc_val;
            const uint32_t tb = dc_e & 15u;
            bb <<= tb;
            bc += tb;
            if ((dc_e & (FastDcTable::kFusedEob << 4)) != 0u) {
                block[0] = static_cast<int16_t>(dc_val);
                out_sparsity = BlockSparsity::DcOnly;
                if constexpr (CollectStats) {
                    ++stats->blocks_total;
                    ++stats->blocks_dc_only;
                    ++stats->ac_lookups;
                }
                return ErrorCode::Ok;
            }
        } else {
            const SlowDcResult sdc = decode_dc_slow_from_val(dc_tbl, dc_e, bb, bc);
            if (!sdc.ok) [[unlikely]] {
                return ErrorCode::CorruptEntropy;
            }
            bb = sdc.bb;
            bc = sdc.bc;
            refill_bits_regs(ptr, bb, bc);
            dc_val = dc_pred + sdc.diff;
            if (dc_val < -32768 || dc_val > 32767) [[unlikely]] {
                return ErrorCode::CorruptEntropy;
            }
            dc_pred = dc_val;
        }

        // 2. Peek first AC entry directly (>= 46 valid bits remain!)
        uint32_t idx = static_cast<uint32_t>(bb >> (64 - FastAcTable::kFastBits));
        uint32_t e   = ac_lut[idx];
        if ((e & 0xFF000070u) == (FastAcTable::kKindFast | FastAcTable::kEobBit)) {
            const uint32_t tb = e & 15u;
            bb <<= tb;
            bc += tb;
            block[0] = static_cast<int16_t>(dc_val);
            out_sparsity = BlockSparsity::DcOnly;
            if constexpr (CollectStats) {
                ++stats->blocks_total;
                ++stats->blocks_dc_only;
                ++stats->ac_lookups;
            }
            return ErrorCode::Ok;
        }

        // Non-DC block: zero 64 int16_t and store DC without cache-line-splitting +2B stores
        if constexpr (!SkipAc) {
            IsaTraits::init_block64_dc(block, static_cast<int16_t>(dc_val));
        }

        [[maybe_unused]] uint32_t outside_4x4 = 0;
        uint32_t k = 1u;
        constexpr uint32_t kAcInitSteps     = (FastAcTable::kFastBits <= 11) ? 4u : 3u;
        constexpr uint32_t kAcRefillSteps   = (FastAcTable::kFastBits <= 11) ? 5u : 4u;
        constexpr uint32_t kAcCodeOnlySteps = (FastAcTable::kFastBits <= 11) ? 3u : 2u;
        uint32_t steps_left = kAcInitSteps;

        for (;;) {
            if constexpr (CollectStats) ++stats->ac_lookups;

            if ((e & FastAcTable::kKindMask) == FastAcTable::kKindFast) [[likely]] {
                if ((e & 0xFF000010u) == FastAcTable::kEobBit) [[unlikely]] {
                    const uint32_t tb = e & 15u;
                    bb <<= tb;
                    bc += tb;
                    break;
                }
                const uint32_t run1   = (e >> 7) & 15u;
                const uint32_t adv_m1 = (e >> 11) & 31u;
                const uint32_t k1     = k + run1;
                const uint32_t k2     = k + adv_m1;

                if (k2 < 63u) [[likely]] {
                    const uint32_t tb = e & 15u;
                    bb <<= tb;
                    bc += tb;
                    if constexpr (!SkipAc) {
                        const uint32_t has_sym2 = static_cast<uint32_t>(adv_m1 != run1);
                        const uint8_t  nat1     = zz[64u + k1];
                        const uint8_t  nat2     = zz[k2 | (has_sym2 << 6)];
                        block[nat1] = static_cast<int16_t>(static_cast<int32_t>(e) >> 24);
                        block[nat2] = static_cast<int16_t>(static_cast<int32_t>(static_cast<uint32_t>(e) << 8u) >> 24);
                        // Bit 6 (64 dummy sink) does not overlap sparsity bits {0..5, 7}.
                        outside_4x4 |= static_cast<uint32_t>(nat1) | static_cast<uint32_t>(nat2);
                        if constexpr (CollectStats) {
                            if (has_sym2) ++stats->ac_pair_hits;
                            if ((e & FastAcTable::kEobBit) != 0u) ++stats->ac_pair_hits;
                        }
                    }
                    if ((e & FastAcTable::kEobBit) != 0u) break;
                    k = k2 + 1u;
                } else {
                    if ((e >> 24) == 0u) {
                        const uint32_t tb = e & 15u;
                        bb <<= tb;
                        bc += tb;
                        break;
                    }
                    if (k1 >= 64u) [[unlikely]] return ErrorCode::CorruptEntropy;
                    if constexpr (!SkipAc) {
                        const uint8_t nat1 = zz[64u + k1];
                        block[nat1] = static_cast<int16_t>(static_cast<int32_t>(e) >> 24);
                        outside_4x4 |= nat1;
                    }
                    if (k1 == 63u) {
                        const uint32_t sb = ac_tbl.sym1_bits[idx];
                        bb <<= sb;
                        bc += sb;
                        break;
                    }
                    if (k2 >= 64u) [[unlikely]] return ErrorCode::CorruptEntropy;
                    if constexpr (!SkipAc) {
                        const uint8_t nat2 = zz[64u + k2];
                        block[nat2] = static_cast<int16_t>(static_cast<int32_t>(static_cast<uint32_t>(e) << 8u) >> 24);
                        outside_4x4 |= nat2;
                    }
                    const uint32_t tb = (e & 15u) - (((e & FastAcTable::kEobBit) != 0u) ? static_cast<uint32_t>(ac_tbl.eob_len) : 0u);
                    bb <<= tb;
                    bc += tb;
                    if constexpr (!SkipAc && CollectStats) ++stats->ac_pair_hits;
                    break;
                }
            } else if ((e & FastAcTable::kKindMask) == FastAcTable::kKindWide) {
                k += (e >> 7) & 15u;
                if (k >= 64u) [[unlikely]] return ErrorCode::CorruptEntropy;
                if constexpr (!SkipAc) {
                    const uint8_t nat1 = zz[64u + k];
                    block[nat1] = static_cast<int16_t>(static_cast<int32_t>(e) >> 16);
                    outside_4x4 |= nat1 | 0x80u;
                }
                if ((e & FastAcTable::kEobBit) != 0u) {
                    const uint32_t cb = (k == 63u) ? static_cast<uint32_t>(ac_tbl.sym1_bits[idx]) : (e & 15u);
                    bb <<= cb;
                    bc += cb;
                    if constexpr (!SkipAc && CollectStats) {
                        if (k < 63u) ++stats->ac_pair_hits;
                    }
                    break;
                }
                ++k;
                const uint32_t tb = e & 15u;
                bb <<= tb;
                bc += tb;
                if (k >= 64u) break;
            } else {
                const bool is_code_only = ((e & 0x20u) == 0u);
                refill_bits_regs(ptr, bb, bc);
                steps_left = is_code_only ? kAcCodeOnlySteps : 2u;
                const SlowAcStepResult sa = decode_ac_slow_from_val(ac_tbl, bb, bc, e, is_code_only);
                if (!sa.ok) [[unlikely]] {
                    return ErrorCode::CorruptEntropy;
                }
                bb = sa.bb;
                bc = sa.bc;
                const uint32_t r = sa.r;
                const uint32_t s = sa.s;
                if (s > 0) {
                    k += r;
                    if (k >= 64u) [[unlikely]] return ErrorCode::CorruptEntropy;
                    if constexpr (!SkipAc) {
                        const uint8_t nat = zz[64u + k];
                        block[nat] = sa.amp;
                        outside_4x4 |= nat;
                        if (s > 7u) outside_4x4 |= 0x80u;
                    }
                    ++k;
                    if (k >= 64u) break;
                } else if (r == 15u) {
                    k += 16u;
                    if (k > 64u) [[unlikely]] return ErrorCode::CorruptEntropy;
                    if (k == 64u) break;
                } else {
                    if (r != 0u && policy == ErrorPolicy::Strict) [[unlikely]] {
                        return ErrorCode::CorruptEntropy;
                    }
                    break;
                }
            }

            if (--steps_left == 0u) {
                refill_bits_regs(ptr, bb, bc);
                steps_left = kAcRefillSteps;
            }
            idx = static_cast<uint32_t>(bb >> (64 - FastAcTable::kFastBits));
            e   = ac_lut[idx];
        }

        if constexpr (SkipAc) {
            block[0] = static_cast<int16_t>(dc_val);
            out_sparsity = BlockSparsity::DcOnly;
            if constexpr (CollectStats) {
                ++stats->blocks_total;
                ++stats->blocks_dc_only;
            }
        } else {
            const bool is_4x4  = ((outside_4x4 & 0x24u) == 0u);
            const bool is_wide = ((outside_4x4 & 0x80u) != 0u);
            const bool is_2x2  = !is_wide && ((outside_4x4 & 0x36u) == 0u);
            out_sparsity = is_2x2
                ? BlockSparsity::Sparse2x2
                : (is_4x4
                    ? (is_wide ? BlockSparsity::Sparse4x4Wide : BlockSparsity::Sparse4x4)
                    : (is_wide ? BlockSparsity::Full8x8Wide   : BlockSparsity::Full8x8));
            if constexpr (CollectStats) {
                ++stats->blocks_total;
                if (is_4x4) ++stats->blocks_4x4;
            }
        }
        return ErrorCode::Ok;
    }

    template <bool CollectStats>
    LJ_FORCE_INLINE ErrorCode decode_block_fast(const FastDcTable& dc_tbl,
                                                const FastAcTable& ac_tbl,
                                                int32_t& dc_pred,
                                                int16_t* LJ_RESTRICT block,
                                                BlockSparsity& out_sparsity,
                                                ErrorPolicy policy,
                                                EntropyStats* stats) noexcept {
        const uint8_t* ptr = ptr_;
        uint64_t bb = bitbuf_;
        uint32_t bc = bits_consumed_;
        const ErrorCode ec = decode_block_fast_regs<CollectStats>(
            ptr, bb, bc, dc_tbl, ac_tbl, dc_pred, block, out_sparsity, policy, stats);
        ptr_ = ptr;
        bitbuf_ = bb;
        bits_consumed_ = bc;
        return ec;
    }

    template <bool CollectStats, bool DcOnlyLuma = false>
    uint32_t decode_420_batch_fast(const FastDcTable& y_dc,  const FastAcTable& y_ac,
                                   const FastDcTable& cb_dc, const FastAcTable& cb_ac,
                                   const FastDcTable& cr_dc, const FastAcTable& cr_ac,
                                   int32_t dc_pred[3],
                                   int16_t* LJ_RESTRICT out_blocks,
                                   BlockSparsity* LJ_RESTRICT out_sparsities,
                                   uint32_t max_mcus,
                                   ErrorPolicy policy,
                                   EntropyStats* stats,
                                   ErrorCode& out_err,
                                   uint16_t& out_abort_comp) noexcept {
        out_err = ErrorCode::Ok;
        out_abort_comp = 0;

        const FastDcTable* const dcs[6] = { &y_dc, &y_dc, &y_dc, &y_dc, &cb_dc, &cr_dc };
        const FastAcTable* const acs[6] = { &y_ac, &y_ac, &y_ac, &y_ac, &cb_ac, &cr_ac };
        static constexpr uint8_t kComp[6] = { 0, 0, 0, 0, 1, 2 };

        const uint8_t* ptr = ptr_;
        uint64_t bb = bitbuf_;
        uint32_t bc = bits_consumed_;
        int32_t dp[3]{ dc_pred[0], dc_pred[1], dc_pred[2] };

        uint32_t m = 0;
        for (; m < max_mcus; ++m) {
            if ((end_ - ptr) < k420McuMargin) [[unlikely]] {
                if (!refill_slab_for_batch(ptr, bb, bc, k420McuMargin)) {
                    break;
                }
            }

            int16_t* mblocks = out_blocks + static_cast<size_t>(m) * 6u * 64u;
            BlockSparsity* msp = out_sparsities + static_cast<size_t>(m) * 6u;

            if constexpr (DcOnlyLuma) {
                for (uint32_t b = 0; b < 4u; ++b) {
                    ErrorCode ec = decode_block_fast_regs<CollectStats, true>(
                        ptr, bb, bc, y_dc, y_ac, dp[0],
                        mblocks + static_cast<size_t>(b) * 64u,
                        msp[b], policy, stats);
                    if (ec != ErrorCode::Ok) [[unlikely]] {
                        out_err = ec;
                        out_abort_comp = 0;
                        goto done_batch;
                    }
                }
                for (uint32_t b = 4u; b < 6u; ++b) {
                    const uint8_t ci = kComp[b];
                    ErrorCode ec = decode_block_fast_regs<CollectStats, false>(
                        ptr, bb, bc, *dcs[b], *acs[b], dp[ci],
                        mblocks + static_cast<size_t>(b) * 64u,
                        msp[b], policy, stats);
                    if (ec != ErrorCode::Ok) [[unlikely]] {
                        out_err = ec;
                        out_abort_comp = ci;
                        goto done_batch;
                    }
                }
            } else {
                for (uint32_t b = 0; b < 6u; ++b) {
                    const uint8_t ci = kComp[b];
                    ErrorCode ec = decode_block_fast_regs<CollectStats>(
                        ptr, bb, bc, *dcs[b], *acs[b], dp[ci],
                        mblocks + static_cast<size_t>(b) * 64u,
                        msp[b], policy, stats);
                    if (ec != ErrorCode::Ok) [[unlikely]] {
                        out_err = ec;
                        out_abort_comp = ci;
                        goto done_batch;
                    }
                }
            }
        }

    done_batch:
        ptr_ = ptr;
        bitbuf_ = bb;
        bits_consumed_ = bc;
        dc_pred[0] = dp[0];
        dc_pred[1] = dp[1];
        dc_pred[2] = dp[2];
        return m;
    }

    // Each lane has independent tables, predictors, policy, statistics and coefficient scratch.
    // Only completed MCUs and the successful blocks preceding a reported error are publishable.
    struct Batch420Lane {
        SlabBitReader& reader;
        const FastDcTable* const* dc; // indexed by component
        const FastAcTable* const* ac; // indexed by component
        int32_t* pred;
        int16_t* blocks;              // 384 samples/MCU, plus one dummy sink at the end
        BlockSparsity* sparsity;      // 6 entries/MCU
        ErrorPolicy policy;
        EntropyStats* stats;
        uint32_t completed = 0;
        ErrorCode error = ErrorCode::Ok;
        uint8_t failed_block = 0;
    };

    template <bool CollectStats>
    static uint32_t decode_2stream_420_batch_fast(Batch420Lane& lane0, Batch420Lane& lane1,
                                                   uint32_t max_mcus) noexcept {
        struct Registers {
            const uint8_t* ptr;
            uint64_t bb;
            uint32_t bc;
            int32_t dp[3];

            LJ_FORCE_INLINE ErrorCode block(const Batch420Lane& lane, uint32_t m, uint8_t b,
                                            EntropyStats* stats) noexcept {
                constexpr uint8_t comp[6]{0, 0, 0, 0, 1, 2};
                const uint8_t c = comp[b];
                const size_t i = static_cast<size_t>(m) * 6u + b;
                return decode_block_fast_regs<CollectStats>(ptr, bb, bc, *lane.dc[c], *lane.ac[c],
                    dp[c], lane.blocks + i * 64u, lane.sparsity[i], lane.policy, stats);
            }
        };
        auto load = [](Batch420Lane& lane) noexcept {
            lane.completed = 0;
            lane.error = ErrorCode::Ok;
            lane.failed_block = 0;
            return Registers{lane.reader.ptr_, lane.reader.bitbuf_, lane.reader.bits_consumed_,
                             {lane.pred[0], lane.pred[1], lane.pred[2]}};
        };
        auto save = [](Batch420Lane& lane, const Registers& r) noexcept {
            lane.reader.ptr_ = r.ptr;
            lane.reader.bitbuf_ = r.bb;
            lane.reader.bits_consumed_ = r.bc;
            std::memcpy(lane.pred, r.dp, sizeof(r.dp));
        };
        auto ready = [](SlabBitReader& reader, Registers& r) noexcept {
            if (reader.end_ - r.ptr < k420McuMargin) [[unlikely]] {
                return reader.refill_slab_for_batch(r.ptr, r.bb, r.bc, k420McuMargin);
            }
            return true;
        };
        Registers r0 = load(lane0);
        Registers r1 = load(lane1);
        uint32_t m = 0;
        for (; m < max_mcus; ++m) {
            const bool ready0 = ready(lane0.reader, r0);
            const bool ready1 = ready(lane1.reader, r1);
            if (!ready0 || !ready1) break;
            // Commit lane 1 only after lane 0 succeeds. The snapshot is taken AFTER
            // both refills, so moving a slab can never invalidate a rollback pointer.
            Registers next1 = r1;
            [[maybe_unused]] EntropyStats stats1{};
            uint8_t b = 0;
            for (; b < 6u; ++b) {
                const ErrorCode ec0 = r0.block(lane0, m, b, lane0.stats);
                if (ec0 != ErrorCode::Ok) [[unlikely]] {
                    lane0.error = ec0;
                    lane0.failed_block = b;
                    break;
                }
                const ErrorCode ec1 = next1.block(lane1, m, b, CollectStats ? &stats1 : nullptr);
                if (ec1 != ErrorCode::Ok) [[unlikely]] {
                    lane1.error = ec1;
                    lane1.failed_block = b;
                    // Finish lane 0 independently, giving its failure precedence.
                    for (++b; b < 6u; ++b) {
                        const ErrorCode ec = r0.block(lane0, m, b, lane0.stats);
                        if (ec != ErrorCode::Ok) {
                            lane0.error = ec;
                            lane0.failed_block = b;
                            break;
                        }
                    }
                    break;
                }
            }
            if (lane0.error != ErrorCode::Ok) [[unlikely]] {
                lane1.error = ErrorCode::Ok;
                lane1.failed_block = 0;
                break;
            }
            r1 = next1;
            if constexpr (CollectStats) lane1.stats->add(stats1);
            if (lane1.error != ErrorCode::Ok) [[unlikely]] break;
        }
        lane0.completed = m + static_cast<uint32_t>(lane1.error != ErrorCode::Ok);
        lane1.completed = m;
        save(lane0, r0);
        save(lane1, r1);
        return m;
    }

    template <bool CollectStats, bool DcOnlyAll = false>
    uint32_t decode_422_batch_fast(const FastDcTable& y_dc,  const FastAcTable& y_ac,
                                   const FastDcTable& cb_dc, const FastAcTable& cb_ac,
                                   const FastDcTable& cr_dc, const FastAcTable& cr_ac,
                                   int32_t dc_pred[3],
                                   int16_t* LJ_RESTRICT out_blocks,
                                   BlockSparsity* LJ_RESTRICT out_sparsities,
                                   uint32_t max_mcus,
                                   ErrorPolicy policy,
                                   EntropyStats* stats,
                                   ErrorCode& out_err,
                                   uint16_t& out_abort_comp) noexcept {
        out_err = ErrorCode::Ok;
        out_abort_comp = 0;

        constexpr ptrdiff_t kMcuMargin = static_cast<ptrdiff_t>(4u * kFastThreshold + 16u);
        const FastDcTable* const dcs[4] = { &y_dc, &y_dc, &cb_dc, &cr_dc };
        const FastAcTable* const acs[4] = { &y_ac, &y_ac, &cb_ac, &cr_ac };
        static constexpr uint8_t kComp[4] = { 0, 0, 1, 2 };

        const uint8_t* ptr = ptr_;
        uint64_t bb = bitbuf_;
        uint32_t bc = bits_consumed_;
        int32_t dp[3]{ dc_pred[0], dc_pred[1], dc_pred[2] };

        uint32_t m = 0;
        for (; m < max_mcus; ++m) {
            if ((end_ - ptr) < kMcuMargin) [[unlikely]] {
                if (!refill_slab_for_batch(ptr, bb, bc, kMcuMargin)) {
                    break;
                }
            }

            int16_t* mblocks = out_blocks + static_cast<size_t>(m) * 4u * 64u;
            BlockSparsity* msp = out_sparsities + static_cast<size_t>(m) * 4u;

            for (uint32_t b = 0; b < 4u; ++b) {
                const uint8_t ci = kComp[b];
                ErrorCode ec = decode_block_fast_regs<CollectStats, DcOnlyAll>(
                    ptr, bb, bc, *dcs[b], *acs[b], dp[ci],
                    mblocks + static_cast<size_t>(b) * 64u,
                    msp[b], policy, stats);
                if (ec != ErrorCode::Ok) [[unlikely]] {
                    out_err = ec;
                    out_abort_comp = ci;
                    goto done_batch;
                }
            }
        }

    done_batch:
        ptr_ = ptr;
        bitbuf_ = bb;
        bits_consumed_ = bc;
        dc_pred[0] = dp[0];
        dc_pred[1] = dp[1];
        dc_pred[2] = dp[2];
        return m;
    }

    template <bool CollectStats, bool DcOnlyAll = false>
    uint32_t decode_444_batch_fast(const FastDcTable& y_dc,  const FastAcTable& y_ac,
                                   const FastDcTable& cb_dc, const FastAcTable& cb_ac,
                                   const FastDcTable& cr_dc, const FastAcTable& cr_ac,
                                   int32_t dc_pred[3],
                                   int16_t* LJ_RESTRICT out_blocks,
                                   BlockSparsity* LJ_RESTRICT out_sparsities,
                                   uint32_t max_mcus,
                                   ErrorPolicy policy,
                                   EntropyStats* stats,
                                   ErrorCode& out_err,
                                   uint16_t& out_abort_comp) noexcept {
        out_err = ErrorCode::Ok;
        out_abort_comp = 0;

        constexpr ptrdiff_t kMcuMargin = static_cast<ptrdiff_t>(3u * kFastThreshold + 16u);
        const FastDcTable* const dcs[3] = { &y_dc, &cb_dc, &cr_dc };
        const FastAcTable* const acs[3] = { &y_ac, &cb_ac, &cr_ac };

        const uint8_t* ptr = ptr_;
        uint64_t bb = bitbuf_;
        uint32_t bc = bits_consumed_;
        int32_t dp[3]{ dc_pred[0], dc_pred[1], dc_pred[2] };

        uint32_t m = 0;
        for (; m < max_mcus; ++m) {
            if ((end_ - ptr) < kMcuMargin) [[unlikely]] {
                if (!refill_slab_for_batch(ptr, bb, bc, kMcuMargin)) {
                    break;
                }
            }

            int16_t* mblocks = out_blocks + static_cast<size_t>(m) * 3u * 64u;
            BlockSparsity* msp = out_sparsities + static_cast<size_t>(m) * 3u;

            for (uint32_t b = 0; b < 3u; ++b) {
                ErrorCode ec = decode_block_fast_regs<CollectStats, DcOnlyAll>(
                    ptr, bb, bc, *dcs[b], *acs[b], dp[b],
                    mblocks + static_cast<size_t>(b) * 64u,
                    msp[b], policy, stats);
                if (ec != ErrorCode::Ok) [[unlikely]] {
                    out_err = ec;
                    out_abort_comp = static_cast<uint16_t>(b);
                    goto done_batch;
                }
            }
        }

    done_batch:
        ptr_ = ptr;
        bitbuf_ = bb;
        bits_consumed_ = bc;
        dc_pred[0] = dp[0];
        dc_pred[1] = dp[1];
        dc_pred[2] = dp[2];
        return m;
    }

    template <bool CollectStats, bool DcOnlyAll = false>
    uint32_t decode_gray_batch_fast(const FastDcTable& y_dc,
                                    const FastAcTable& y_ac,
                                    int32_t& dc_pred,
                                    int16_t* LJ_RESTRICT out_blocks,
                                    BlockSparsity* LJ_RESTRICT out_sparsities,
                                    uint32_t max_mcus,
                                    ErrorPolicy policy,
                                    EntropyStats* stats,
                                    ErrorCode& out_err) noexcept {
        out_err = ErrorCode::Ok;

        constexpr ptrdiff_t kBlockMargin = static_cast<ptrdiff_t>(kFastThreshold + 16u);
        const uint8_t* ptr = ptr_;
        uint64_t bb = bitbuf_;
        uint32_t bc = bits_consumed_;
        int32_t dp0 = dc_pred;

        uint32_t m = 0;
        for (; m < max_mcus; ++m) {
            if ((end_ - ptr) < kBlockMargin) [[unlikely]] {
                if (!refill_slab_for_batch(ptr, bb, bc, kBlockMargin)) {
                    break;
                }
            }

            ErrorCode ec = decode_block_fast_regs<CollectStats, DcOnlyAll>(
                ptr, bb, bc, y_dc, y_ac, dp0, out_blocks + static_cast<size_t>(m) * 64u,
                out_sparsities[m], policy, stats);
            if (ec != ErrorCode::Ok) [[unlikely]] {
                out_err = ec;
                break;
            }
        }

        ptr_ = ptr;
        bitbuf_ = bb;
        bits_consumed_ = bc;
        dc_pred = dp0;
        return m;
    }

    // Exact bounds-checked tail decoder for the final <232 bytes before RST or EOI/EOF.
    // Guarantees zero reads past logical end_ (zero sentinel false-blocks!).
    template <bool CollectStats>
    ErrorCode decode_block_checked(const FastDcTable& dc_tbl,
                                   const FastAcTable& ac_tbl,
                                   int32_t& dc_pred,
                                   int16_t* LJ_RESTRICT block,
                                   BlockSparsity& out_sparsity,
                                   ErrorPolicy policy,
                                   EntropyStats* stats) noexcept {
        // Materialize exact remaining bit count
        auto read_one_bit = [&](uint32_t& out_bit) noexcept -> bool {
            ensure_bits_avail(1);
            if (avail_bits_ < 1) return false;
            out_bit = static_cast<uint32_t>(bitbuf_ >> 63);
            bitbuf_ <<= 1;
            ++bits_consumed_;
            --avail_bits_;
            return true;
        };

        auto decode_checked_sym = [&](const int32_t maxcode[17], const int32_t valoffset[17],
                                      const uint8_t huffval[256], uint16_t num_syms,
                                      uint8_t& out_sym, ErrorCode& out_err) noexcept -> bool {
            int32_t code = 0;
            for (int l = 1; l <= 16; ++l) {
                uint32_t bit = 0;
                if (!read_one_bit(bit)) {
                    out_err = ErrorCode::TruncatedInput;
                    return false;
                }
                code = (code << 1) | static_cast<int32_t>(bit);
                if (code <= maxcode[l]) {
                    const int32_t idx = valoffset[l] + code;
                    if (idx < 0 || idx >= num_syms) {
                        out_err = ErrorCode::CorruptEntropy;
                        return false;
                    }
                    out_sym = huffval[idx];
                    return true;
                }
            }
            out_err = ErrorCode::CorruptEntropy;
            return false;
        };

        auto read_checked_bits = [&](uint32_t nbits, uint32_t& out_val) noexcept -> bool {
            if (nbits == 0) {
                out_val = 0;
                return true;
            }
            ensure_bits_avail(static_cast<int32_t>(nbits));
            if (avail_bits_ < static_cast<int64_t>(nbits)) return false;
            out_val = static_cast<uint32_t>(bitbuf_ >> (64u - nbits));
            bitbuf_ <<= nbits;
            bits_consumed_ += nbits;
            avail_bits_ -= nbits;
            return true;
        };

        sync_avail_bits();

        int32_t dc_val = 0;
        bool dc_done_fast = false;
        ensure_bits_avail(24);
        if (avail_bits_ >= FastDcTable::kFastBits) {
            const uint32_t dc_idx = static_cast<uint32_t>(bitbuf_ >> (64 - FastDcTable::kFastBits));
            const uint32_t dc_e   = dc_tbl.lut[dc_idx];
            if ((dc_e & 0x20u) == 0u) {
                const uint32_t tb = dc_e & 15u;
                if (avail_bits_ >= static_cast<int64_t>(tb)) {
                    const int32_t diff = static_cast<int16_t>(static_cast<int32_t>(dc_e) >> 16);
                    dc_val = dc_pred + diff;
                    if (dc_val < -32768 || dc_val > 32767) return ErrorCode::CorruptEntropy;
                    dc_pred = dc_val;
                    bitbuf_ <<= tb;
                    bits_consumed_ += tb;
                    avail_bits_ -= static_cast<int64_t>(tb);
                    if ((dc_e & (FastDcTable::kFusedEob << 4)) != 0u) {
                        block[0] = static_cast<int16_t>(dc_val);
                        out_sparsity = BlockSparsity::DcOnly;
                        if constexpr (CollectStats) {
                            ++stats->blocks_total;
                            ++stats->blocks_dc_only;
                            ++stats->ac_lookups;
                        }
                        return ErrorCode::Ok;
                    }
                    dc_done_fast = true;
                }
            }
        }
        if (!dc_done_fast) {
            uint8_t dc_cat = 0;
            ErrorCode ec = ErrorCode::Ok;
            if (!decode_checked_sym(dc_tbl.maxcode, dc_tbl.valoffset, dc_tbl.huffval,
                                    dc_tbl.num_syms, dc_cat, ec)) {
                return ec;
            }
            if (dc_cat > 11u) return ErrorCode::CorruptEntropy;

            int32_t diff = 0;
            if (dc_cat > 0) {
                uint32_t raw = 0;
                if (!read_checked_bits(dc_cat, raw)) return ErrorCode::TruncatedInput;
                diff = fast_huff_extend(raw, dc_cat);
            }
            dc_val = dc_pred + diff;
            if (dc_val < -32768 || dc_val > 32767) return ErrorCode::CorruptEntropy;
            dc_pred = dc_val;
        }

        const uint8_t* const zz = tables::ZIGZAG_TO_NATURAL_COND;
        ErrorCode ec = ErrorCode::Ok;
        uint32_t outside_4x4 = 0;
        bool had_ac = false;
        uint32_t k = 1u;
        while (k < 64u) {
            ensure_bits_avail(16);
            if (avail_bits_ >= FastAcTable::kFastBits) {
                const uint32_t idx = static_cast<uint32_t>(bitbuf_ >> (64 - FastAcTable::kFastBits));
                const uint32_t e   = ac_tbl.lut[idx];
                if ((e & 0xFF000070u) == (FastAcTable::kKindFast | FastAcTable::kEobBit)) {
                    const uint32_t tb = e & 15u;
                    if (avail_bits_ >= static_cast<int64_t>(tb)) {
                        if constexpr (CollectStats) ++stats->ac_lookups;
                        bitbuf_ <<= tb;
                        bits_consumed_ += tb;
                        avail_bits_ -= static_cast<int64_t>(tb);
                        break;
                    }
                } else if ((e & FastAcTable::kKindMask) == FastAcTable::kKindFast) {
                    const uint32_t run1   = (e >> 7) & 15u;
                    const uint32_t adv_m1 = (e >> 11) & 31u;
                    const uint32_t k2     = k + adv_m1;
                    const uint32_t tb     = e & 15u;
                    if (k2 < 63u && avail_bits_ >= static_cast<int64_t>(tb)) {
                        if constexpr (CollectStats) ++stats->ac_lookups;
                        if (!had_ac) {
                            IsaTraits::init_block64_dc(block, static_cast<int16_t>(dc_val));
                            had_ac = true;
                        }
                        const uint32_t k1       = k + run1;
                        const uint8_t  nat1     = zz[64u + k1];
                        block[nat1] = static_cast<int16_t>(static_cast<int32_t>(e) >> 24);
                        outside_4x4 |= static_cast<uint32_t>(nat1);
                        if (adv_m1 != run1) {
                            const uint8_t nat2 = zz[64u + k2];
                            block[nat2] = static_cast<int16_t>(static_cast<int32_t>(static_cast<uint32_t>(e) << 8u) >> 24);
                            outside_4x4 |= static_cast<uint32_t>(nat2);
                            if constexpr (CollectStats) ++stats->ac_pair_hits;
                        } else if constexpr (CollectStats) {
                            if ((e & FastAcTable::kEobBit) != 0u) ++stats->ac_pair_hits;
                        }
                        bitbuf_ <<= tb;
                        bits_consumed_ += tb;
                        avail_bits_ -= static_cast<int64_t>(tb);
                        if ((e & FastAcTable::kEobBit) != 0u) break;
                        k = k2 + 1u;
                        continue;
                    }
                }
            }

            if constexpr (CollectStats) ++stats->ac_lookups;
            uint8_t rs = 0;
            if (!decode_checked_sym(ac_tbl.maxcode, ac_tbl.valoffset, ac_tbl.huffval,
                                    ac_tbl.num_syms, rs, ec)) {
                IsaTraits::zero_block64(block);
                return ec;
            }
            const uint32_t r = rs >> 4;
            const uint32_t s = rs & 0x0Fu;
            if (s > 0) {
                if (s > 10u) {
                    IsaTraits::zero_block64(block);
                    return ErrorCode::CorruptEntropy;
                }
                k += r;
                if (k >= 64u) {
                    IsaTraits::zero_block64(block);
                    return ErrorCode::CorruptEntropy;
                }
                uint32_t raw = 0;
                if (!read_checked_bits(s, raw)) {
                    IsaTraits::zero_block64(block);
                    return ErrorCode::TruncatedInput;
                }
                if (!had_ac) {
                    IsaTraits::init_block64_dc(block, static_cast<int16_t>(dc_val));
                    had_ac = true;
                }
                const uint8_t nat = tables::ZIGZAG_TO_NATURAL[k];
                block[nat] = static_cast<int16_t>(fast_huff_extend(raw, s));
                outside_4x4 |= nat;
                had_ac = true;
                ++k;
            } else {
                if (r == 15u) {
                    k += 16u;
                    if (k > 64u) {
                        IsaTraits::zero_block64(block);
                        return ErrorCode::CorruptEntropy;
                    }
                } else {
                    if (r != 0u && policy == ErrorPolicy::Strict) {
                        IsaTraits::zero_block64(block);
                        return ErrorCode::CorruptEntropy;
                    }
                    break;
                }
            }
        }

        if (!had_ac) {
            block[0] = static_cast<int16_t>(dc_val);
            out_sparsity = BlockSparsity::DcOnly;
            if constexpr (CollectStats) ++stats->blocks_dc_only;
        } else {
            out_sparsity = ((outside_4x4 & 0x24u) == 0) ? BlockSparsity::Sparse4x4Wide : BlockSparsity::Full8x8Wide;
            if constexpr (CollectStats) {
                if (is_sparse_4x4(out_sparsity)) ++stats->blocks_4x4;
            }
        }
        if constexpr (CollectStats) ++stats->blocks_total;
        return ErrorCode::Ok;
    }

    // A preunstuffed reader never refills the slab. The last packed block needs a
    // private block[64] sink, just as it does in the batch decoders.
    ErrorCode decode_preunstuffed_mcu(const FastDcTable* const* dcs, const FastAcTable* const* acs,
                                      const uint8_t* comps, uint8_t num_blocks, int32_t* dc_pred,
                                      int16_t* blocks, BlockSparsity* sparsities, ErrorPolicy policy) noexcept {
        for (uint8_t b = 0; b < num_blocks; ++b) {
            auto& dc = dc_pred[comps[b]];
            int16_t* block = blocks + static_cast<size_t>(b) * 64u;
            const ErrorCode ec = has_fast_block_margin()
                ? decode_block_fast<false>(*dcs[b], *acs[b], dc, block, sparsities[b], policy, nullptr)
                : decode_block_checked<false>(*dcs[b], *acs[b], dc, block, sparsities[b], policy, nullptr);
            if (ec != ErrorCode::Ok) return ec;
        }
        return ErrorCode::Ok;
    }

    // Bit-only entropy skipper (caller guarantees >= kFastThreshold bytes remaining after ptr).
    LJ_FORCE_INLINE static bool skip_block_dc_fast_regs(const uint8_t*& ptr,
                                                        uint64_t& bb,
                                                        uint32_t& bc,
                                                        const FastDcTable& dc_tbl,
                                                        const FastAcTable& ac_tbl,
                                                        int32_t& dc_diff_out,
                                                        ErrorPolicy policy) noexcept {
        refill_bits_regs(ptr, bb, bc);

        const uint32_t dc_idx = static_cast<uint32_t>(bb >> (64 - FastDcTable::kFastBits));
        const uint32_t dc_e   = dc_tbl.lut[dc_idx];
        const uint32_t* const ac_lut = ac_tbl.lut;

        if ((dc_e & 0x20u) == 0u) [[likely]] {
            dc_diff_out = static_cast<int16_t>(static_cast<int32_t>(dc_e) >> 16);
            const uint32_t tb = dc_e & 15u;
            bb <<= tb;
            bc += tb;
            if ((dc_e & (FastDcTable::kFusedEob << 4)) != 0u) {
                return true;
            }
        } else {
            const SlowDcResult sdc = decode_dc_slow_from_val(dc_tbl, dc_e, bb, bc);
            if (!sdc.ok) [[unlikely]] {
                return false;
            }
            bb = sdc.bb;
            bc = sdc.bc;
            refill_bits_regs(ptr, bb, bc);
            dc_diff_out = sdc.diff;
        }

        uint32_t idx = static_cast<uint32_t>(bb >> (64 - FastAcTable::kFastBits));
        uint32_t e   = ac_lut[idx];
        if ((e & 0xFF000070u) == (FastAcTable::kKindFast | FastAcTable::kEobBit)) {
            const uint32_t tb = e & 15u;
            bb <<= tb;
            bc += tb;
            return true;
        }

        uint32_t k = 1u;
        constexpr uint32_t kAcInitSteps     = (FastAcTable::kFastBits <= 11) ? 4u : 3u;
        constexpr uint32_t kAcRefillSteps   = (FastAcTable::kFastBits <= 11) ? 5u : 4u;
        constexpr uint32_t kAcCodeOnlySteps = (FastAcTable::kFastBits <= 11) ? 3u : 2u;
        uint32_t steps_left = kAcInitSteps;

        for (;;) {
            if ((e & FastAcTable::kKindMask) == FastAcTable::kKindFast) [[likely]] {
                const uint32_t run1   = (e >> 7) & 15u;
                const uint32_t adv_m1 = (e >> 11) & 31u;
                const uint32_t k1     = k + run1;
                const uint32_t k2     = k + adv_m1;

                if (k2 < 63u) [[likely]] {
                    const uint32_t tb = e & 15u;
                    bb <<= tb;
                    bc += tb;
                    if ((e & FastAcTable::kEobBit) != 0u) break;
                    k = k2 + 1u;
                } else {
                    if ((e >> 24) == 0u) {
                        const uint32_t tb = e & 15u;
                        bb <<= tb;
                        bc += tb;
                        break;
                    }
                    if (k1 >= 64u) [[unlikely]] return false;
                    if (k1 == 63u) {
                        const uint32_t sb = static_cast<uint32_t>(ac_tbl.sym1_bits[idx]);
                        bb <<= sb;
                        bc += sb;
                        break;
                    }
                    if (k2 >= 64u) [[unlikely]] return false;
                    const uint32_t tb = (e & 15u) - (((e & FastAcTable::kEobBit) != 0u) ? static_cast<uint32_t>(ac_tbl.eob_len) : 0u);
                    bb <<= tb;
                    bc += tb;
                    break;
                }
            } else if ((e & FastAcTable::kKindMask) == FastAcTable::kKindWide) {
                k += (e >> 7) & 15u;
                if (k >= 64u) [[unlikely]] return false;
                if ((e & FastAcTable::kEobBit) != 0u) {
                    const uint32_t cb = (k == 63u) ? static_cast<uint32_t>(ac_tbl.sym1_bits[idx]) : (e & 15u);
                    bb <<= cb;
                    bc += cb;
                    break;
                }
                ++k;
                const uint32_t tb = e & 15u;
                bb <<= tb;
                bc += tb;
                if (k >= 64u) break;
            } else {
                const bool is_code_only = ((e & 0x20u) == 0u);
                refill_bits_regs(ptr, bb, bc);
                steps_left = is_code_only ? kAcCodeOnlySteps : 2u;
                const SlowAcStepResult sa = decode_ac_slow_from_val(ac_tbl, bb, bc, e, is_code_only);
                if (!sa.ok) [[unlikely]] {
                    return false;
                }
                bb = sa.bb;
                bc = sa.bc;
                const uint32_t r = sa.r;
                const uint32_t s = sa.s;
                if (s > 0u) {
                    k += r;
                    if (k >= 64u) [[unlikely]] return false;
                    ++k;
                    if (k >= 64u) break;
                } else if (r == 15u) {
                    k += 16u;
                    if (k > 64u) [[unlikely]] return false;
                    if (k == 64u) break;
                } else {
                    if (r != 0u && policy == ErrorPolicy::Strict) [[unlikely]] {
                        return false;
                    }
                    break;
                }
            }

            if (--steps_left == 0u) {
                refill_bits_regs(ptr, bb, bc);
                steps_left = kAcRefillSteps;
            }
            idx = static_cast<uint32_t>(bb >> (64 - FastAcTable::kFastBits));
            e   = ac_lut[idx];
        }
        return true;
    }

    // Bounds-checked bit-only skipper against total_bits = u_len * 8.
    // Caller contract: u_buf has >= 64 zero guard bytes past u_len.
    LJ_NOINLINE static bool skip_block_dc_checked(const uint8_t* u_buf,
                                                  size_t u_len,
                                                  uint64_t& cur_bit,
                                                  const FastDcTable& dc_tbl,
                                                  const FastAcTable& ac_tbl,
                                                  int32_t& dc_diff_out,
                                                  ErrorPolicy policy) noexcept {
        const uint64_t total_bits = static_cast<uint64_t>(u_len) * 8ULL;

        auto decode_sym = [&](const int32_t maxcode[17], const int32_t valoffset[17],
                              const uint8_t huffval[256], uint16_t num_syms,
                              uint8_t& out_sym) noexcept -> bool {
            int32_t code = 0;
            for (int l = 1; l <= 16; ++l) {
                if (cur_bit >= total_bits) return false;
                const uint32_t bit = (static_cast<uint32_t>(u_buf[cur_bit >> 3]) >> (7u - static_cast<uint32_t>(cur_bit & 7u))) & 1u;
                ++cur_bit;
                code = (code << 1) | static_cast<int32_t>(bit);
                if (code <= maxcode[l]) {
                    const int32_t idx = valoffset[l] + code;
                    if (idx < 0 || idx >= num_syms) return false;
                    out_sym = huffval[idx];
                    return true;
                }
            }
            return false;
        };

        auto read_bits = [&](uint32_t nbits, uint32_t& out_val) noexcept -> bool {
            if (nbits == 0u) {
                out_val = 0u;
                return true;
            }
            if (cur_bit >= total_bits || static_cast<uint64_t>(nbits) > (total_bits - cur_bit)) return false;
            const uint8_t* p = u_buf + (cur_bit >> 3);
            const uint32_t bit_off = static_cast<uint32_t>(cur_bit & 7u);
            const uint64_t w = detail::load_u64_be(p) << bit_off;
            out_val = static_cast<uint32_t>(w >> (64u - nbits));
            cur_bit += nbits;
            return true;
        };

        uint8_t dc_cat = 0;
        if (!decode_sym(dc_tbl.maxcode, dc_tbl.valoffset, dc_tbl.huffval, dc_tbl.num_syms, dc_cat)) return false;
        if (dc_cat > 11u) return false;

        int32_t diff = 0;
        if (dc_cat > 0u) {
            uint32_t raw = 0;
            if (!read_bits(dc_cat, raw)) return false;
            diff = fast_huff_extend(raw, dc_cat);
        }
        dc_diff_out = diff;

        uint32_t k = 1u;
        while (k < 64u) {
            uint8_t rs = 0;
            if (!decode_sym(ac_tbl.maxcode, ac_tbl.valoffset, ac_tbl.huffval, ac_tbl.num_syms, rs)) return false;
            const uint32_t r = rs >> 4;
            const uint32_t s = rs & 0x0Fu;
            if (s > 0u) {
                if (s > 10u) return false;
                k += r;
                if (k >= 64u) return false;
                if (cur_bit >= total_bits || static_cast<uint64_t>(s) > (total_bits - cur_bit)) return false;
                cur_bit += s;
                ++k;
            } else if (r == 15u) {
                k += 16u;
                if (k > 64u) return false;
            } else {
                if (r != 0u && policy == ErrorPolicy::Strict) return false;
                break;
            }
        }
        return true;
    }

    bool skip_mcus_preunstuffed(const uint8_t* u_buf,
                                size_t u_len,
                                const FastDcTable* const* dcs,
                                const FastAcTable* const* acs,
                                const uint8_t* comp_idx,
                                uint32_t mcu_blocks,
                                uint32_t count,
                                int32_t dc_pred[4],
                                ErrorPolicy policy) noexcept {
        const ptrdiff_t kMcuMargin = static_cast<ptrdiff_t>(mcu_blocks * kFastThreshold + 16u);
        const uint8_t* ptr = ptr_;
        uint64_t bb = bitbuf_;
        uint32_t bc = bits_consumed_;

        uint32_t m = 0;
        for (; m < count; ++m) {
            if ((end_ - ptr) < kMcuMargin) break;
            for (uint32_t b = 0; b < mcu_blocks; ++b) {
                int32_t diff = 0;
                if (!skip_block_dc_fast_regs(ptr, bb, bc, *dcs[b], *acs[b], diff, policy)) [[unlikely]] {
                    return false;
                }
                dc_pred[comp_idx[b]] += diff;
            }
        }
        refill_bits_regs(ptr, bb, bc);
        ptr_ = ptr;
        bitbuf_ = bb;
        bits_consumed_ = bc;

        if (m < count) {
            uint64_t cur_bit = current_bit_offset(u_buf);
            for (; m < count; ++m) {
                for (uint32_t b = 0; b < mcu_blocks; ++b) {
                    int32_t diff = 0;
                    if (!skip_block_dc_checked(u_buf, u_len, cur_bit, *dcs[b], *acs[b], diff, policy)) [[unlikely]] {
                        return false;
                    }
                    dc_pred[comp_idx[b]] += diff;
                }
            }
            const size_t byte_off = static_cast<size_t>(cur_bit >> 3);
            const size_t clamped  = (byte_off < u_len) ? byte_off : u_len;
            ptr_           = u_buf + clamped;
            bits_consumed_ = (byte_off < u_len) ? static_cast<uint32_t>(cur_bit & 7u) : 0u;
            bitbuf_        = (ptr_ < end_) ? (detail::load_u64_be(ptr_) << bits_consumed_) : 0ULL;
        }
        return true;
    }

    bool consume_restart_marker(uint8_t expected_rst_idx, ErrorPolicy policy, uint32_t& warnings) noexcept {
        align_byte_and_check_pad(warnings);

        if (ptr_ < end_) {
            if (policy == ErrorPolicy::Strict) {
                return false;
            }
            ptr_ = end_;
        }

        if (!st_.hit_marker && st_.src_pos < st_.src_end) {
            refill_slab();
            if (ptr_ < end_) {
                if (policy == ErrorPolicy::Strict) return false;
                ptr_ = end_;
            }
        }

        if (!st_.hit_marker) return false;

        const uint8_t expected_marker = static_cast<uint8_t>(0xD0u + (expected_rst_idx & 7u));
        if (st_.pending_marker != expected_marker) {
            if (st_.pending_marker >= 0xD0u && st_.pending_marker <= 0xD7u) {
                if (policy == ErrorPolicy::Strict) return false;
                warnings |= static_cast<uint32_t>(WarningFlag::RestartMarkerMismatch);
            } else {
                return false;
            }
        }

        // Advance past RST marker and reset slab
        st_.src_pos = st_.after_marker_src_pos;
        st_.hit_marker = false;
        st_.pending_marker = 0;
        st_.prev_was_ff = false;
        ptr_ = slab_;
        end_ = slab_;
        refill_slab();
        load_initial();
        return true;
    }

    // Consume padding bits at end of an isolated restart interval (Mode 2) and check for unread bytes.
    bool finish_interval(ErrorPolicy policy, uint32_t& warnings) noexcept {
        align_byte_and_check_pad(warnings);
        if (policy == ErrorPolicy::Strict) {
            if (ptr_ < end_) return false;
            if (!st_.hit_marker && st_.src_pos < st_.src_end) {
                refill_slab();
                if (ptr_ < end_) return false;
            }
        }
        return true;
    }

    // Consume trailing byte after scan finishes to check EOI / TrailingGarbage cleanly
    void check_trailing_eoi(uint32_t& warnings) noexcept {
        align_byte_and_check_pad(warnings);
        if (!st_.hit_marker && ptr_ == end_ && st_.src_pos < st_.src_end) {
            refill_slab();
        }
        if (st_.hit_marker) {
            if (st_.pending_marker == 0xD9u) {
                if (st_.after_marker_src_pos < st_.src_end) {
                    warnings |= static_cast<uint32_t>(WarningFlag::TrailingGarbage);
                }
                return;
            }
        }
        // Check source right after st_.src_pos if we haven't hit marker yet
        if (!st_.hit_marker && ptr_ >= end_ && st_.src_pos < st_.src_end) {
            size_t p = st_.src_pos;
            const bool had_ff = st_.prev_was_ff || (st_.src_base[p] == 0xFFu);
            if (had_ff) {
                while (p < st_.src_end && st_.src_base[p] == 0xFFu) ++p;
                if (p < st_.src_end && st_.src_base[p] == 0xD9u) {
                    if (p + 1 < st_.src_end) {
                        warnings |= static_cast<uint32_t>(WarningFlag::TrailingGarbage);
                    }
                    return;
                }
            }
        }
        warnings |= static_cast<uint32_t>(WarningFlag::MissingEoi);
    }

    bool hit_non_rst_marker() const noexcept {
        return st_.hit_marker && (st_.pending_marker < 0xD0u || st_.pending_marker > 0xD7u);
    }
    uint8_t pending_marker() const noexcept { return st_.pending_marker; }
    size_t current_src_offset() const noexcept {
        return st_.hit_marker ? st_.marker_src_pos : st_.src_pos;
    }

private:
    struct SlowSymResult {
        uint64_t bb;
        uint32_t bc;
        uint8_t  sym;
        bool     ok;
    };

    struct SlowDcResult {
        uint64_t bb;
        uint32_t bc;
        int32_t  diff;
        bool     ok;
    };

    struct SlowAcStepResult {
        uint64_t bb;
        uint32_t bc;
        int16_t  amp;
        uint8_t  r;
        uint8_t  s;
        bool     ok;
    };

    LJ_NOINLINE static SlowDcResult decode_dc_slow_from_val(const FastDcTable& dc_tbl,
                                                            uint32_t dc_e,
                                                            uint64_t bb,
                                                            uint32_t bc) noexcept {
        uint32_t dc_cat = 0;
        if ((dc_e & 0x30u) == (FastDcTable::kCodeOnly << 4)) {
            const uint32_t cl = dc_e & 15u;
            dc_cat = dc_e >> 16;
            bb <<= cl;
            bc += cl;
        } else {
            const SlowSymResult sr = decode_slow_from_val(dc_tbl, bb, bc);
            if (!sr.ok) [[unlikely]] {
                return {bb, bc, 0, false};
            }
            bb = sr.bb;
            bc = sr.bc;
            dc_cat = sr.sym;
        }
        if (dc_cat > 11u) [[unlikely]] {
            return {bb, bc, 0, false};
        }
        int32_t diff = 0;
        if (dc_cat > 0) {
            diff = fast_huff_extend_msb(bb, dc_cat);
            bb <<= dc_cat;
            bc += dc_cat;
        }
        return {bb, bc, diff, true};
    }

    LJ_NOINLINE static SlowAcStepResult decode_ac_slow_from_val(const FastAcTable& ac_tbl,
                                                                 uint64_t bb,
                                                                 uint32_t bc,
                                                                 uint32_t e,
                                                                 bool is_code_only) noexcept {
        uint8_t rs = 0;
        if (is_code_only) {
            const uint32_t cl = e & 15u;
            rs = static_cast<uint8_t>(e >> 16);
            bb <<= cl;
            bc += cl;
        } else {
            const SlowSymResult sr = decode_slow_from_val(ac_tbl, bb, bc);
            if (!sr.ok) [[unlikely]] {
                return {bb, bc, 0, 0, 0, false};
            }
            bb = sr.bb;
            bc = sr.bc;
            rs = sr.sym;
        }
        const uint8_t r = rs >> 4;
        const uint8_t s = rs & 0x0Fu;
        int16_t amp = 0;
        if (s > 0u) {
            if (s > 10u) [[unlikely]] {
                return {bb, bc, 0, r, s, false};
            }
            amp = static_cast<int16_t>(fast_huff_extend_msb(bb, s));
            bb <<= s;
            bc += s;
        }
        return {bb, bc, amp, r, s, true};
    }

    LJ_NOINLINE bool refill_slab_for_batch(const uint8_t*& ptr, uint64_t& bb, uint32_t& bc, ptrdiff_t margin) noexcept {
        ptr_ = ptr;
        bitbuf_ = bb;
        bits_consumed_ = bc;
        if (!st_.hit_marker && st_.src_pos < st_.src_end) {
            refill_slab();
            ptr = ptr_;
            bc  = bits_consumed_;
            bb  = (ptr < end_) ? (detail::load_u64_be(ptr) << bc) : 0ULL;
        }
        return (end_ - ptr) >= margin;
    }

    template <typename TableT>
    LJ_NOINLINE static SlowSymResult decode_slow_from_val(const TableT& tbl,
                                                          uint64_t bb,
                                                          uint32_t bc) noexcept {
        constexpr int kStartLen = TableT::kFastBits + 1;
        int32_t code = static_cast<int32_t>(bb >> (64 - (kStartLen - 1)));
        for (int l = kStartLen; l <= 16; ++l) {
            code = (code << 1) | static_cast<int32_t>((bb >> (64 - l)) & 1ULL);
            if (code <= tbl.maxcode[l]) {
                const int32_t idx = tbl.valoffset[l] + code;
                if (idx < 0 || idx >= tbl.num_syms) return {bb, bc, 0, false};
                return {bb << l, bc + static_cast<uint32_t>(l), tbl.huffval[idx], true};
            }
        }
        return {bb, bc, 0, false};
    }

    void refill_slab() noexcept {
        const size_t byte_adv = bits_consumed_ >> 3;
        ptr_ += byte_adv;
        bits_consumed_ &= 7u;

        size_t rem = (ptr_ < end_) ? static_cast<size_t>(end_ - ptr_) : 0;
        if (rem > 0 && ptr_ != slab_) {
            std::memmove(slab_, ptr_, rem);
        }
        ptr_ = slab_;
        end_ = slab_ + rem;

        if (!st_.hit_marker && st_.src_pos < st_.src_end && rem < kSlabCap) {
            size_t written = 0;
            IsaTraits::unstuff(st_, slab_ + rem, kSlabCap - rem, written);
            end_ = slab_ + rem + written;
        }
        std::memset(end_, 0, 64);
    }

    void load_initial() noexcept {
        bits_consumed_ = 0;
        bitbuf_ = (ptr_ < end_) ? detail::load_u64_be(ptr_) : 0ULL;
    }

    void align_byte_and_check_pad(uint32_t& warnings) noexcept {
        ptr_ += (bits_consumed_ >> 3);
        const uint32_t bit_in_byte = bits_consumed_ & 7u;
        if (bit_in_byte > 0) {
            const uint32_t pad = 8u - bit_in_byte;
            if (ptr_ < end_) {
                const uint8_t cur_byte = *ptr_;
                const uint8_t expected_ones = static_cast<uint8_t>((1u << pad) - 1u);
                if ((cur_byte & expected_ones) != expected_ones) {
                    warnings |= static_cast<uint32_t>(WarningFlag::PaddingBitsInvalid);
                }
                ++ptr_;
            }
        }
        bits_consumed_ = 0;
    }

    void sync_avail_bits() noexcept {
        ptr_ += (bits_consumed_ >> 3);
        bits_consumed_ &= 7u;
        const ptrdiff_t bytes_left = end_ - ptr_;
        avail_bits_ = (bytes_left > 0) ? (bytes_left * 8 - static_cast<int64_t>(bits_consumed_)) : 0;
        bitbuf_ = (bytes_left > 0) ? (detail::load_u64_be(ptr_) << bits_consumed_) : 0ULL;
    }

    void ensure_bits_avail(int32_t needed) noexcept {
        if (bits_consumed_ > 32u) {
            sync_avail_bits();
        }
        if (avail_bits_ < needed && !st_.hit_marker && st_.src_pos < st_.src_end) {
            refill_slab();
            sync_avail_bits();
        }
    }

    uint8_t*       slab_ = nullptr;
    const uint8_t* ptr_  = nullptr;
    uint8_t*       end_  = nullptr;
    uint64_t       bitbuf_ = 0;
    uint32_t       bits_consumed_ = 0;
    int64_t        avail_bits_ = 0;
    UnstuffState   st_{};
};

} // namespace litejpeg
