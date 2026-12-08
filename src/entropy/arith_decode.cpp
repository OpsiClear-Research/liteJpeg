// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "entropy/arith_decode.hpp"
#include "core/tables.hpp"
#include "platform/compiler.hpp"

#include <array>
#include <bit>
#include <climits>
#include <cstring>

namespace litejpeg {

namespace {

// ITU-T T.81 Table D.3: 113-state QM-coder probability estimation table.
struct alignas(4) QmState {
    uint16_t qe;
    uint8_t  nmps;
    uint8_t  nlps_sw; // bits [0..6] = nlps, bit 7 = switch_mps
};

constexpr std::array<QmState, 113> make_qm_table() noexcept {
    struct RawQm {
        uint16_t qe;
        uint8_t  nlps;
        uint8_t  nmps;
        uint8_t  switch_mps;
    };
    constexpr RawQm kRaw[113] = {
    {0x5A1Du,  1u,  1u,1u}, {0x2586u, 14u,  2u,0u}, {0x1114u, 16u,  3u,0u}, {0x080Bu, 18u,  4u,0u},
    {0x03D8u, 20u,  5u,0u}, {0x01DAu, 23u,  6u,0u}, {0x00E5u, 25u,  7u,0u}, {0x006Fu, 28u,  8u,0u},
    {0x0036u, 30u,  9u,0u}, {0x001Au, 33u, 10u,0u}, {0x000Du, 35u, 11u,0u}, {0x0006u,  9u, 12u,0u},
    {0x0003u, 10u, 13u,0u}, {0x0001u, 12u, 13u,0u}, {0x5A7Fu, 15u, 15u,1u}, {0x3F25u, 36u, 16u,0u},
    {0x2CF2u, 38u, 17u,0u}, {0x207Cu, 39u, 18u,0u}, {0x17B9u, 40u, 19u,0u}, {0x1182u, 42u, 20u,0u},
    {0x0CEFu, 43u, 21u,0u}, {0x09A1u, 45u, 22u,0u}, {0x072Fu, 46u, 23u,0u}, {0x055Cu, 48u, 24u,0u},
    {0x0406u, 49u, 25u,0u}, {0x0303u, 51u, 26u,0u}, {0x0240u, 52u, 27u,0u}, {0x01B1u, 54u, 28u,0u},
    {0x0144u, 56u, 29u,0u}, {0x00F5u, 57u, 30u,0u}, {0x00B7u, 59u, 31u,0u}, {0x008Au, 60u, 32u,0u},
    {0x0068u, 62u, 33u,0u}, {0x004Eu, 63u, 34u,0u}, {0x003Bu, 32u, 35u,0u}, {0x002Cu, 33u,  9u,0u},
    {0x5AE1u, 37u, 37u,1u}, {0x484Cu, 64u, 38u,0u}, {0x3A0Du, 65u, 39u,0u}, {0x2EF1u, 67u, 40u,0u},
    {0x261Fu, 68u, 41u,0u}, {0x1F33u, 69u, 42u,0u}, {0x19A8u, 70u, 43u,0u}, {0x1518u, 72u, 44u,0u},
    {0x1177u, 73u, 45u,0u}, {0x0E74u, 74u, 46u,0u}, {0x0BFBu, 75u, 47u,0u}, {0x09F8u, 77u, 48u,0u},
    {0x0861u, 78u, 49u,0u}, {0x0706u, 79u, 50u,0u}, {0x05CDu, 48u, 51u,0u}, {0x04DEu, 50u, 52u,0u},
    {0x040Fu, 50u, 53u,0u}, {0x0363u, 51u, 54u,0u}, {0x02D4u, 52u, 55u,0u}, {0x025Cu, 53u, 56u,0u},
    {0x01F8u, 54u, 57u,0u}, {0x01A4u, 55u, 58u,0u}, {0x0160u, 56u, 59u,0u}, {0x0125u, 57u, 60u,0u},
    {0x00F6u, 58u, 61u,0u}, {0x00CBu, 59u, 62u,0u}, {0x00ABu, 61u, 63u,0u}, {0x008Fu, 61u, 32u,0u},
    {0x5B12u, 65u, 65u,1u}, {0x4D04u, 80u, 66u,0u}, {0x412Cu, 81u, 67u,0u}, {0x37D8u, 82u, 68u,0u},
    {0x2FE8u, 83u, 69u,0u}, {0x293Cu, 84u, 70u,0u}, {0x2379u, 86u, 71u,0u}, {0x1EDFu, 87u, 72u,0u},
    {0x1AA9u, 87u, 73u,0u}, {0x174Eu, 72u, 74u,0u}, {0x1424u, 72u, 75u,0u}, {0x119Cu, 74u, 76u,0u},
    {0x0F6Bu, 74u, 77u,0u}, {0x0D51u, 75u, 78u,0u}, {0x0BB6u, 77u, 79u,0u}, {0x0A40u, 77u, 48u,0u},
    {0x5832u, 80u, 81u,1u}, {0x4D1Cu, 88u, 82u,0u}, {0x438Eu, 89u, 83u,0u}, {0x3BDDu, 90u, 84u,0u},
    {0x34EEu, 91u, 85u,0u}, {0x2EAEu, 92u, 86u,0u}, {0x299Au, 93u, 87u,0u}, {0x2516u, 86u, 71u,0u},
    {0x5570u, 88u, 89u,1u}, {0x4CA9u, 95u, 90u,0u}, {0x44D9u, 96u, 91u,0u}, {0x3E22u, 97u, 92u,0u},
    {0x3824u, 99u, 93u,0u}, {0x32B4u, 99u, 94u,0u}, {0x2E17u, 93u, 86u,0u}, {0x56A8u, 95u, 96u,1u},
    {0x4F46u,101u, 97u,0u}, {0x47E5u,102u, 98u,0u}, {0x41CFu,103u, 99u,0u}, {0x3C3Du,104u,100u,0u},
    {0x375Eu, 99u, 93u,0u}, {0x5231u,105u,102u,0u}, {0x4C0Fu,106u,103u,0u}, {0x4639u,107u,104u,0u},
    {0x415Eu,103u, 99u,0u}, {0x5627u,105u,106u,1u}, {0x50E7u,108u,107u,0u}, {0x4B85u,109u,103u,0u},
    {0x5597u,110u,109u,0u}, {0x504Fu,111u,107u,0u}, {0x5A10u,110u,111u,1u}, {0x5522u,112u,109u,0u},
    {0x59EBu,112u,111u,1u},
    };
    std::array<QmState, 113> out{};
    for (size_t i = 0; i < 113u; ++i) {
        out[i] = {kRaw[i].qe, kRaw[i].nmps, static_cast<uint8_t>(kRaw[i].nlps | (kRaw[i].switch_mps << 7))};
    }
    return out;
}

constexpr auto kQmTable = make_qm_table();

struct QmBin {
    uint8_t state = 0;
    uint8_t mps   = 0;
};

constexpr size_t kDcBins = 49u;
constexpr size_t kAcBins = 245u;

class QmDecoder {
public:
    QmDecoder(const uint8_t* base, size_t start, size_t end, bool ended_by_marker = false) noexcept
        : base_(base), pos_(start), end_(end), ended_by_marker_(ended_by_marker) {}

    bool init() noexcept {
        a_ = 0x10000u;
        c_ = 0u;
        ct_ = 0;
        bbuf_ = 0u;
        bavail_ = 0;
        hit_marker_ = false;
        pending_marker_ = 0;
        zero_pad_unmarked_ = 0;
        truncated_ = false;
        byte_in();
        c_ <<= 8;
        byte_in();
        c_ <<= 8;
        ct_ = 0;
        if (!hit_marker_ && zero_pad_unmarked_ > 0u) {
            truncated_ = true;
        }
        return !truncated_;
    }

    LJ_FORCE_INLINE uint8_t decode(QmBin& s) noexcept {
        const QmState& entry = kQmTable[s.state];
        const uint32_t qe = entry.qe;
        a_ -= qe;
        if ((c_ >> 16) < a_) {
            if (a_ < 0x8000u) {
                uint8_t d = 0u;
                if (a_ < qe) {
                    d = static_cast<uint8_t>(s.mps ^ 1u);
                    s.mps ^= static_cast<uint8_t>(entry.nlps_sw >> 7);
                    s.state = static_cast<uint8_t>(entry.nlps_sw & 0x7Fu);
                } else {
                    d = s.mps;
                    s.state = entry.nmps;
                }
                renorm();
                return d;
            }
            return s.mps;
        }
        c_ -= (a_ << 16);
        uint8_t d = 0u;
        if (a_ < qe) {
            d = s.mps;
            s.state = entry.nmps;
        } else {
            d = static_cast<uint8_t>(s.mps ^ 1u);
            s.mps ^= static_cast<uint8_t>(entry.nlps_sw >> 7);
            s.state = static_cast<uint8_t>(entry.nlps_sw & 0x7Fu);
        }
        a_ = qe;
        renorm();
        return d;
    }

    LJ_FORCE_INLINE uint8_t decode_fixed() noexcept {
        constexpr uint32_t kFixedQe = 0x5A1Du;
        a_ -= kFixedQe;
        if ((c_ >> 16) < a_) {
            if (a_ < 0x8000u) {
                const uint8_t d = (a_ < kFixedQe) ? 1u : 0u;
                renorm();
                return d;
            }
            return 0u;
        }
        c_ -= (a_ << 16);
        const uint8_t d = (a_ < kFixedQe) ? 0u : 1u;
        a_ = kFixedQe;
        renorm();
        return d;
    }

    bool consume_restart_marker(uint8_t expected_rst_idx, ErrorPolicy policy, uint32_t& warnings) noexcept {
        if (bavail_ > 0) {
            pos_ -= static_cast<size_t>(bavail_);
            bavail_ = 0;
            bbuf_ = 0u;
        }
        while (!hit_marker_ && pos_ < end_) {
            const uint8_t b = base_[pos_];
            if (b != 0xFFu) {
                ++pos_;
                continue;
            }
            if (pos_ + 1u >= end_) {
                pos_ = end_;
                break;
            }
            if (base_[pos_ + 1u] == 0x00u) {
                pos_ += 2u;
                continue;
            }
            size_t m_pos = pos_ + 1u;
            while (m_pos < end_ && base_[m_pos] == 0xFFu) {
                ++m_pos;
            }
            if (m_pos >= end_) {
                pos_ = end_;
                break;
            }
            hit_marker_ = true;
            marker_offset_ = pos_;
            pending_marker_ = base_[m_pos];
            after_marker_pos_ = m_pos + 1u;
            break;
        }

        if (!hit_marker_) {
            return false;
        }

        const uint8_t expected = static_cast<uint8_t>(0xD0u + (expected_rst_idx & 7u));
        if (pending_marker_ != expected) {
            if (pending_marker_ >= 0xD0u && pending_marker_ <= 0xD7u) {
                if (policy == ErrorPolicy::Strict) {
                    return false;
                }
                warnings |= static_cast<uint32_t>(WarningFlag::RestartMarkerMismatch);
            } else {
                return false;
            }
        }

        pos_ = after_marker_pos_;
        return init();
    }

    bool truncated() const noexcept { return truncated_; }
    size_t byte_offset() const noexcept {
        return hit_marker_ ? marker_offset_ : (pos_ - static_cast<size_t>(bavail_));
    }

private:
    LJ_FORCE_INLINE void byte_in() noexcept {
        if (bavail_ > 0) {
            c_ |= static_cast<uint32_t>(bbuf_ & 0xFFu) << 8;
            bbuf_ >>= 8;
            --bavail_;
            return;
        }
        if (!hit_marker_ && pos_ + 8u <= end_) {
            uint64_t w = detail::load_u64_unaligned(base_ + pos_);
            const uint64_t inv = ~w;
            if (((inv - 0x0101010101010101ULL) & w & 0x8080808080808080ULL) == 0ULL) {
                if constexpr (std::endian::native != std::endian::little) {
                    w = detail::bswap64(w);
                }
                c_ |= static_cast<uint32_t>(w & 0xFFu) << 8;
                bbuf_ = w >> 8;
                bavail_ = 7;
                pos_ += 8u;
                return;
            }
        }
        byte_in_slow();
    }

    LJ_NOINLINE void byte_in_slow() noexcept {
        if (hit_marker_) {
            return;
        }
        if (pos_ >= end_) {
            if (ended_by_marker_) {
                hit_marker_ = true;
                marker_offset_ = end_;
                return;
            }
            ++zero_pad_unmarked_;
            if (zero_pad_unmarked_ > 4u) {
                truncated_ = true;
            }
            return;
        }
        const uint8_t b = base_[pos_];
        if (b != 0xFFu) {
            c_ |= static_cast<uint32_t>(b) << 8;
            ++pos_;
            return;
        }
        if (pos_ + 1u >= end_) {
            pos_ = end_;
            ++zero_pad_unmarked_;
            if (zero_pad_unmarked_ > 4u) {
                truncated_ = true;
            }
            return;
        }
        if (base_[pos_ + 1u] == 0x00u) {
            c_ |= 0xFF00u;
            pos_ += 2u;
            return;
        }
        size_t m_pos = pos_ + 1u;
        while (m_pos < end_ && base_[m_pos] == 0xFFu) {
            ++m_pos;
        }
        if (m_pos >= end_) {
            pos_ = end_;
            ++zero_pad_unmarked_;
            if (zero_pad_unmarked_ > 4u) {
                truncated_ = true;
            }
            return;
        }
        hit_marker_ = true;
        marker_offset_ = pos_;
        pending_marker_ = base_[m_pos];
        after_marker_pos_ = m_pos + 1u;
    }

    LJ_FORCE_INLINE void renorm() noexcept {
        int shift = std::countl_zero(a_) - 16;
        if (shift <= 0) return;
        a_ <<= shift;
        if (ct_ >= shift) {
            c_ <<= shift;
            ct_ -= shift;
            return;
        }
        if (ct_ > 0) {
            c_ <<= ct_;
            shift -= ct_;
        }
        while (shift >= 8) {
            byte_in();
            c_ <<= 8;
            shift -= 8;
        }
        if (shift > 0) {
            byte_in();
            c_ <<= shift;
            ct_ = 8 - shift;
        } else {
            ct_ = 0;
        }
    }

    const uint8_t* base_ = nullptr;
    size_t   pos_ = 0;
    size_t   end_ = 0;
    uint32_t a_   = 0x10000u;
    uint32_t c_   = 0u;
    int      ct_  = 0;
    uint64_t bbuf_ = 0u;
    int      bavail_ = 0;
    bool     hit_marker_ = false;
    uint8_t  pending_marker_ = 0;
    size_t   marker_offset_ = 0;
    size_t   after_marker_pos_ = 0;
    uint32_t zero_pad_unmarked_ = 0;
    bool     ended_by_marker_ = false;
    bool     truncated_ = false;
};

enum class ArithStatus : uint8_t {
    Ok = 0,
    Truncated,
    Corrupt
};

inline uint32_t dc_context(int32_t da, uint32_t lower, uint32_t upper) noexcept {
    const uint32_t mag = static_cast<uint32_t>(da < 0 ? -int64_t{da} : int64_t{da});
    if (mag <= lower) return 0u;
    if (mag <= upper) return (da > 0) ? 4u : 8u;
    return (da > 0) ? 12u : 16u;
}

ArithStatus decode_dc_diff(QmDecoder& qm, QmBin bins[kDcBins], int32_t prev_diff,
                           uint32_t lower, uint32_t upper, int32_t& out_diff) noexcept {
    const uint32_t s0 = dc_context(prev_diff, lower, upper);
    if (qm.decode(bins[s0]) == 0u) {
        out_diff = 0;
        return qm.truncated() ? ArithStatus::Truncated : ArithStatus::Ok;
    }

    const uint8_t sign = qm.decode(bins[s0 + 1u]);
    const uint32_t first_mag_bin = sign ? (s0 + 3u) : (s0 + 2u);
    uint32_t sz = 0u;
    if (qm.decode(bins[first_mag_bin]) != 0u) {
        uint32_t m = 2u;
        uint32_t bin = 20u; // X1 (Table F.4)
        while (qm.decode(bins[bin]) != 0u) {
            m <<= 1;
            ++bin;
            if (bin >= 35u) {
                return ArithStatus::Corrupt;
            }
        }
        m >>= 1;
        sz = m;
        if (m >= 2u) {
            const uint32_t mag_bin = bin + 14u; // M2..M15 (35..48)
            for (uint32_t mask = m >> 1; mask != 0u; mask >>= 1) {
                if (qm.decode(bins[mag_bin]) != 0u) {
                    sz |= mask;
                }
            }
        }
    }

    if (qm.truncated()) return ArithStatus::Truncated;
    const int32_t mag = static_cast<int32_t>(sz + 1u);
    out_diff = sign ? -mag : mag;
    return ArithStatus::Ok;
}

ArithStatus decode_ac_band_first(QmDecoder& qm, QmBin bins[kAcBins],
                                 const ScanDescription& scan, uint8_t kx,
                                 int16_t* block) noexcept {
    const int ss = (scan.ss == 0u) ? 1 : static_cast<int>(scan.ss);
    if (ss < 1 || scan.se > 63 || ss > scan.se) {
        return ArithStatus::Corrupt;
    }
    const int32_t p1 = 1 << scan.al;
    int k = ss;
    while (k <= scan.se) {
        if (qm.decode(bins[3u * static_cast<uint32_t>(k - 1)]) != 0u) {
            break; // EOB
        }
        for (;;) {
            if (qm.decode(bins[3u * static_cast<uint32_t>(k - 1) + 1u]) != 0u) {
                break; // V != 0
            }
            if (k >= scan.se) {
                return qm.truncated() ? ArithStatus::Truncated : ArithStatus::Corrupt;
            }
            ++k;
        }

        const uint8_t sign = qm.decode_fixed();
        const uint32_t sp_idx = 3u * static_cast<uint32_t>(k - 1) + 2u;
        uint32_t sz = 0u;
        if (qm.decode(bins[sp_idx]) != 0u) {
            if (qm.decode(bins[sp_idx]) == 0u) {
                sz = 1u;
            } else {
                uint32_t m = 4u;
                const uint32_t base = (k <= kx) ? 189u : 217u;
                const uint32_t limit = base + 14u; // X2..X15 occupy base..base+13
                uint32_t bin = base;
                while (qm.decode(bins[bin]) != 0u) {
                    m <<= 1;
                    ++bin;
                    if (bin >= limit) {
                        return ArithStatus::Corrupt;
                    }
                }
                m >>= 1;
                sz = m;
                const uint32_t mag_bin = bin + 14u; // M2..M15 occupy base+14..base+27
                for (uint32_t mask = m >> 1; mask != 0u; mask >>= 1) {
                    if (qm.decode(bins[mag_bin]) != 0u) {
                        sz |= mask;
                    }
                }
            }
        }
        if (qm.truncated()) return ArithStatus::Truncated;
        const int64_t val = (sign ? -static_cast<int64_t>(sz + 1u) : static_cast<int64_t>(sz + 1u)) * p1;
        if (val < INT16_MIN || val > INT16_MAX) {
            return ArithStatus::Corrupt;
        }
        block[tables::ZIGZAG_TO_NATURAL[k]] = static_cast<int16_t>(val);
        ++k;
    }
    return qm.truncated() ? ArithStatus::Truncated : ArithStatus::Ok;
}

ArithStatus decode_ac_band_refine(QmDecoder& qm, QmBin bins[kAcBins],
                                  const ScanDescription& scan, int16_t* block) noexcept {
    if (scan.ss < 1 || scan.se > 63 || scan.ss > scan.se) {
        return ArithStatus::Corrupt;
    }
    int eobx = scan.ss;
    for (int j = scan.se; j >= scan.ss; --j) {
        if (block[tables::ZIGZAG_TO_NATURAL[j]] != 0) {
            eobx = j + 1;
            break;
        }
    }

    const int32_t p1 = 1 << scan.al;
    int k = scan.ss;
    while (k <= scan.se) {
        if (k >= eobx) {
            if (qm.decode(bins[3u * static_cast<uint32_t>(k - 1)]) != 0u) {
                break; // EOB
            }
        }
        for (;;) {
            if (k > scan.se) {
                return qm.truncated() ? ArithStatus::Truncated : ArithStatus::Corrupt;
            }
            const uint32_t se_idx = 3u * static_cast<uint32_t>(k - 1);
            int16_t& coef = block[tables::ZIGZAG_TO_NATURAL[k]];
            if (coef != 0) {
                if (qm.decode(bins[se_idx + 2u]) != 0u) { // SC (Table G.2)
                    const int32_t updated = static_cast<int32_t>(coef) + (coef > 0 ? p1 : -p1);
                    if (updated < INT16_MIN || updated > INT16_MAX) {
                        return ArithStatus::Corrupt;
                    }
                    coef = static_cast<int16_t>(updated);
                }
                ++k;
                break;
            }
            if (qm.decode(bins[se_idx + 1u]) != 0u) { // S0 (Table G.2)
                const uint8_t sign = qm.decode_fixed();
                coef = static_cast<int16_t>(sign ? -p1 : p1);
                ++k;
                break;
            }
            if (k == scan.se) {
                return qm.truncated() ? ArithStatus::Truncated : ArithStatus::Corrupt;
            }
            ++k;
        }
    }
    return qm.truncated() ? ArithStatus::Truncated : ArithStatus::Ok;
}

enum class ArithScanKind : uint8_t {
    Seq = 0,
    ProgDcFirst,
    ProgDcRefine,
    ProgAcFirst,
    ProgAcRefine
};

DecodeResult make_arith_err(ErrorCode code, uint32_t warnings, const QmDecoder& qm,
                            uint16_t scan_idx, uint16_t comp_idx, uint32_t mcu_idx) noexcept {
    DecodeResult r{};
    r.code = code;
    r.warnings = warnings;
    r.diag.byte_offset = qm.byte_offset();
    r.diag.scan_index = scan_idx;
    r.diag.component_index = comp_idx;
    r.diag.mcu_index = mcu_idx;
    r.diag.backend = BackendId::Scalar;
    return r;
}

template <ArithScanKind Kind>
bool run_arith_scan(QmDecoder& qm, const ParsedFrame& frame, const ScanDescription* scan,
                    const DecodeOptions& opt, ComponentCoeffs comp_coeffs[4],
                    QmBin dc_bins[4][kDcBins], QmBin ac_bins[4][kAcBins],
                    uint32_t stop_rows, bool& out_cancelled, uint32_t& warnings,
                    DecodeResult& abort_result) noexcept {
    out_cancelled = false;
    int32_t dc_pred[4]{0, 0, 0, 0};
    int32_t dc_prev_diff[4]{0, 0, 0, 0};
    uint32_t dc_lower[4]{};
    uint32_t dc_upper[4]{};
    for (size_t t = 0; t < 4u; ++t) {
        dc_lower[t] = (scan->arith_dc_l[t] == 0u) ? 0u : (1u << (scan->arith_dc_l[t] - 1u));
        dc_upper[t] = 1u << scan->arith_dc_u[t];
    }

    uint16_t restarts_left = scan->restart_interval;
    uint8_t next_rst_idx = 0;
    const uint32_t mcu_cols = scan->mcu_cols;
    const int32_t p1 = 1 << scan->al;
    const int64_t scale_al = int64_t{1} << scan->al;

    for (uint32_t my = 0; my < stop_rows; ++my) {
        if (opt.is_cancelled()) {
            out_cancelled = true;
            return false;
        }
        for (uint32_t mx = 0; mx < mcu_cols; ++mx) {
            const uint32_t mcu_idx = my * mcu_cols + mx;

            if (scan->restart_interval > 0u) {
                if (restarts_left == 0u) {
                    if (!qm.consume_restart_marker(next_rst_idx, opt.error_policy, warnings)) {
                        abort_result = make_arith_err(ErrorCode::TruncatedInput, warnings,
                                                      qm, scan->scan_index, 0u, mcu_idx);
                        return false;
                    }
                    next_rst_idx = static_cast<uint8_t>((next_rst_idx + 1u) & 7u);
                    restarts_left = scan->restart_interval;
                    dc_pred[0] = dc_pred[1] = dc_pred[2] = dc_pred[3] = 0;
                    dc_prev_diff[0] = dc_prev_diff[1] = dc_prev_diff[2] = dc_prev_diff[3] = 0;
                    std::memset(dc_bins, 0, 4u * sizeof(QmBin) * kDcBins);
                    std::memset(ac_bins, 0, 4u * sizeof(QmBin) * kAcBins);
                }
                --restarts_left;
            }

            for (uint8_t b = 0; b < scan->mcu_blocks; ++b) {
                const ScanBlockStep& step = scan->mcu_schedule[b];
                const uint8_t ci = step.comp_index;
                const uint32_t bx = scan->is_interleaved
                    ? (mx * frame.info.components[ci].h_samp + step.sub_x) : mx;
                const uint32_t by = scan->is_interleaved
                    ? (my * frame.info.components[ci].v_samp + step.sub_y) : my;
                const size_t block_offset =
                    (static_cast<size_t>(by) * comp_coeffs[ci].mcu_blocks_h + bx) * 64u;
                int16_t* block = comp_coeffs[ci].blocks + block_offset;

                if constexpr (Kind == ArithScanKind::Seq) {
                    int32_t diff = 0;
                    const uint8_t td = step.dc_table_id;
                    ArithStatus st = decode_dc_diff(qm, dc_bins[td], dc_prev_diff[ci],
                                                    dc_lower[td], dc_upper[td], diff);
                    if (st != ArithStatus::Ok) {
                        const ErrorCode ec = (st == ArithStatus::Corrupt)
                            ? ErrorCode::CorruptEntropy : ErrorCode::TruncatedInput;
                        abort_result = make_arith_err(ec, warnings, qm, scan->scan_index, ci, mcu_idx);
                        return false;
                    }
                    dc_prev_diff[ci] = diff;
                    const int64_t next_pred = int64_t{dc_pred[ci]} + diff;
                    if (next_pred < -32768 || next_pred > 32767) {
                        abort_result = make_arith_err(ErrorCode::CorruptEntropy, warnings,
                                                      qm, scan->scan_index, ci, mcu_idx);
                        return false;
                    }
                    dc_pred[ci] = static_cast<int32_t>(next_pred);
                    block[0] = static_cast<int16_t>(dc_pred[ci]);

                    st = decode_ac_band_first(qm, ac_bins[step.ac_table_id], *scan,
                                              scan->arith_ac_kx[step.ac_table_id], block);
                    if (st != ArithStatus::Ok) {
                        std::memset(block, 0, 64u * sizeof(int16_t));
                        const ErrorCode ec = (st == ArithStatus::Corrupt)
                            ? ErrorCode::CorruptEntropy : ErrorCode::TruncatedInput;
                        abort_result = make_arith_err(ec, warnings, qm, scan->scan_index, ci, mcu_idx);
                        return false;
                    }
                } else if constexpr (Kind == ArithScanKind::ProgDcFirst) {
                    int32_t diff = 0;
                    const uint8_t td = step.dc_table_id;
                    ArithStatus st = decode_dc_diff(qm, dc_bins[td], dc_prev_diff[ci],
                                                    dc_lower[td], dc_upper[td], diff);
                    if (st == ArithStatus::Ok) {
                        dc_prev_diff[ci] = diff;
                        const int64_t next_pred = int64_t{dc_pred[ci]} + diff;
                        const int64_t scaled = next_pred * scale_al;
                        if (next_pred < -32768 || next_pred > 32767 ||
                            scaled < INT16_MIN || scaled > INT16_MAX) {
                            st = ArithStatus::Corrupt;
                        } else {
                            dc_pred[ci] = static_cast<int32_t>(next_pred);
                            block[0] = static_cast<int16_t>(scaled);
                        }
                    }
                    if (st != ArithStatus::Ok) {
                        std::memset(block, 0, 64u * sizeof(int16_t));
                        const ErrorCode ec = (st == ArithStatus::Corrupt)
                            ? ErrorCode::CorruptEntropy : ErrorCode::TruncatedInput;
                        abort_result = make_arith_err(ec, warnings, qm, scan->scan_index, ci, mcu_idx);
                        return false;
                    }
                } else if constexpr (Kind == ArithScanKind::ProgDcRefine) {
                    const uint8_t bit = qm.decode_fixed();
                    if (qm.truncated()) {
                        abort_result = make_arith_err(ErrorCode::TruncatedInput, warnings,
                                                      qm, scan->scan_index, ci, mcu_idx);
                        return false;
                    }
                    if (bit) {
                        block[0] = static_cast<int16_t>(block[0] | p1);
                    }
                } else if constexpr (Kind == ArithScanKind::ProgAcFirst) {
                    const ArithStatus st = decode_ac_band_first(
                        qm, ac_bins[step.ac_table_id], *scan, scan->arith_ac_kx[step.ac_table_id], block);
                    if (st != ArithStatus::Ok) {
                        std::memset(block, 0, 64u * sizeof(int16_t));
                        const ErrorCode ec = (st == ArithStatus::Corrupt)
                            ? ErrorCode::CorruptEntropy : ErrorCode::TruncatedInput;
                        abort_result = make_arith_err(ec, warnings, qm, scan->scan_index, ci, mcu_idx);
                        return false;
                    }
                } else {
                    const ArithStatus st = decode_ac_band_refine(
                        qm, ac_bins[step.ac_table_id], *scan, block);
                    if (st != ArithStatus::Ok) {
                        const ErrorCode ec = (st == ArithStatus::Corrupt)
                            ? ErrorCode::CorruptEntropy : ErrorCode::TruncatedInput;
                        abort_result = make_arith_err(ec, warnings, qm, scan->scan_index, ci, mcu_idx);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

} // namespace

DecodeResult decode_scans_arithmetic(std::span<const uint8_t> src,
                                     const ParsedFrame& frame,
                                     const DecodeOptions& opt,
                                     ComponentCoeffs comp_coeffs[4],
                                     bool& out_concealed,
                                     const uint32_t* max_block_y) noexcept {
    out_concealed = false;
    uint32_t warnings = frame.warnings;

    QmBin dc_bins[4][kDcBins]{};
    QmBin ac_bins[4][kAcBins]{};

    for (const ScanDescription* scan = frame.scans_head; scan; scan = scan->next) {
        if (opt.is_cancelled()) return {ErrorCode::Cancelled, warnings};

        if (scan->entropy_start >= scan->entropy_end && !scan->ended_by_marker &&
            opt.error_policy == ErrorPolicy::Strict) {
            QmDecoder err_qm(src.data(), scan->entropy_start, scan->entropy_end);
            return make_arith_err(ErrorCode::TruncatedInput, warnings, err_qm, scan->scan_index, 0, 0);
        }

        std::memset(dc_bins, 0, sizeof(dc_bins));
        std::memset(ac_bins, 0, sizeof(ac_bins));

        QmDecoder qm(src.data(), scan->entropy_start, scan->entropy_end, scan->ended_by_marker);
        if (!qm.init() && opt.error_policy == ErrorPolicy::Strict) {
            return make_arith_err(ErrorCode::TruncatedInput, warnings, qm, scan->scan_index, 0, 0);
        }

        const uint32_t mcu_rows = scan->mcu_rows;
        uint32_t stop_rows = mcu_rows;
        if (max_block_y) {
            uint32_t need = 1u;
            for (uint8_t s = 0; s < scan->num_components; ++s) {
                const uint8_t ci = scan->comps[s].comp_index;
                const uint32_t by = max_block_y[ci];
                const uint32_t vs = frame.info.components[ci].v_samp ? frame.info.components[ci].v_samp : 1u;
                const uint32_t r = scan->is_interleaved ? (by / vs + 1u) : (by + 1u);
                if (r > need) need = r;
            }
            if (need < stop_rows) stop_rows = need;
        }

        bool cancelled = false;
        DecodeResult abort_result{};
        bool ok = true;
        if (!frame.info.is_progressive) {
            ok = run_arith_scan<ArithScanKind::Seq>(
                qm, frame, scan, opt, comp_coeffs, dc_bins, ac_bins, stop_rows, cancelled, warnings, abort_result);
        } else if (scan->ss == 0u) {
            if (scan->ah == 0u) {
                ok = run_arith_scan<ArithScanKind::ProgDcFirst>(
                    qm, frame, scan, opt, comp_coeffs, dc_bins, ac_bins, stop_rows, cancelled, warnings, abort_result);
            } else {
                ok = run_arith_scan<ArithScanKind::ProgDcRefine>(
                    qm, frame, scan, opt, comp_coeffs, dc_bins, ac_bins, stop_rows, cancelled, warnings, abort_result);
            }
        } else if (scan->ah == 0u) {
            ok = run_arith_scan<ArithScanKind::ProgAcFirst>(
                qm, frame, scan, opt, comp_coeffs, dc_bins, ac_bins, stop_rows, cancelled, warnings, abort_result);
        } else {
            ok = run_arith_scan<ArithScanKind::ProgAcRefine>(
                qm, frame, scan, opt, comp_coeffs, dc_bins, ac_bins, stop_rows, cancelled, warnings, abort_result);
        }
        if (cancelled) return DecodeResult{ErrorCode::Cancelled, warnings};
        if (!ok) {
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
