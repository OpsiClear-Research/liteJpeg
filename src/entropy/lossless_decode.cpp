// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "entropy/lossless_decode.hpp"
#include "entropy/huffman_tables.hpp"
#include "kernels/x86/avx2_kernels.hpp"
#include "platform/compiler.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

namespace litejpeg {

namespace {

enum class LosslessBitStatus : uint8_t {
    Ok = 0,
    EofOrMarker,
    InvalidCode
};

LJ_FORCE_INLINE int32_t huff_extend_lossless(uint32_t v, int nbits) noexcept {
    const int32_t vt = static_cast<int32_t>(1u << (nbits - 1));
    if (static_cast<int32_t>(v) < vt) {
        return static_cast<int32_t>(v) + (1 - static_cast<int32_t>(1u << nbits));
    }
    return static_cast<int32_t>(v);
}

struct LosslessFastEntry {
    int16_t diff;
    uint8_t total_bits;   // 0 => fallback; >0 => code_len (+ extra if ssss_or_flag == 0)
    uint8_t ssss_or_flag; // 0 => fused diff ready; 1..15 => code_len consumed, read ssss bits
};

template <int FastBits = 11>
struct LosslessHuffTable {
    static constexpr int kFastBits = FastBits;
    static constexpr int kFastSize = 1 << kFastBits;
    static constexpr int kMaxFastConsume = kFastBits + 16;

    bool valid = false;
    LosslessFastEntry fast[kFastSize]{};
    ScalarHuffTable base{};
};

template <int FastBits>
bool build_lossless_huff_table(const RawHuffSpec& spec, LosslessHuffTable<FastBits>& out) noexcept {
    out.valid = false;
    if (!build_scalar_huff_table(spec, out.base)) {
        return false;
    }
    std::memset(out.fast, 0, sizeof(out.fast));

    uint32_t code = 0u;
    int32_t p = 0;
    for (int len = 1; len <= 16; ++len) {
        const uint32_t count = spec.bits[len];
        if (len <= FastBits) {
            for (uint32_t i = 0u; i < count; ++i) {
                const uint8_t ssss = spec.huffval[p++];
                if (ssss <= 16u) {
                    const int extra = (ssss == 16u) ? 0 : static_cast<int>(ssss);
                    const int total = len + extra;
                    if (total <= FastBits) {
                        const uint32_t pad = static_cast<uint32_t>(FastBits - total);
                        const uint32_t rep = 1u << pad;
                        const uint32_t ext_cnt = 1u << extra;
                        const uint32_t code_base = code << (FastBits - len);
                        for (uint32_t ev = 0u; ev < ext_cnt; ++ev) {
                            int16_t d = 0;
                            if (ssss == 16u) {
                                d = static_cast<int16_t>(-32768);
                            } else if (ssss > 0u) {
                                d = static_cast<int16_t>(huff_extend_lossless(ev, static_cast<int>(ssss)));
                            }
                            const uint32_t idx0 = code_base + (ev << pad);
                            const LosslessFastEntry fe{d, static_cast<uint8_t>(total), 0u};
                            for (uint32_t j = 0u; j < rep; ++j) {
                                out.fast[idx0 + j] = fe;
                            }
                        }
                    } else {
                        const uint32_t pad = static_cast<uint32_t>(FastBits - len);
                        const uint32_t rep = 1u << pad;
                        const uint32_t idx0 = code << pad;
                        const LosslessFastEntry fe{0, static_cast<uint8_t>(len), ssss};
                        for (uint32_t j = 0u; j < rep; ++j) {
                            out.fast[idx0 + j] = fe;
                        }
                    }
                }
                ++code;
            }
        } else {
            break;
        }
        code <<= 1;
    }

    out.valid = true;
    return true;
}

class LosslessBitReader {
public:
    LosslessBitReader(const uint8_t* base, size_t start, size_t end) noexcept
        : base_(base), pos_(start), end_(end) {}

    LJ_FORCE_INLINE void ensure_swar(int need) noexcept {
        if (bits_avail_ >= need) return;
        if (!hit_marker_ && bits_avail_ <= 56 && pos_ + 8u <= end_) {
            const uint64_t w = detail::load_u64_unaligned(base_ + pos_);
            const uint64_t inv = ~w;
            if (((inv - 0x0101010101010101ULL) & w & 0x8080808080808080ULL) == 0ULL) {
                uint64_t be = w;
                if constexpr (std::endian::native == std::endian::little) be = detail::bswap64(w);
                const int free_bytes = (64 - bits_avail_) >> 3;
                const int added_bits = free_bytes << 3;
                const int shift_clear = 64 - added_bits;
                const int lshift = 64 - bits_avail_ - added_bits;
                buf_ |= (be >> shift_clear) << lshift;
                bits_avail_ += added_bits;
                pos_ += static_cast<size_t>(free_bytes);
                return;
            }
        }
        fill();
    }

    LJ_NOINLINE void fill() noexcept {
        if (!hit_marker_ && bits_avail_ <= 56 && pos_ + 8u <= end_) {
            const uint64_t w = detail::load_u64_unaligned(base_ + pos_);
            const uint64_t inv = ~w;
            if (((inv - 0x0101010101010101ULL) & w & 0x8080808080808080ULL) == 0ULL) {
                uint64_t be = w;
                if constexpr (std::endian::native == std::endian::little) be = detail::bswap64(w);
                const int free_bytes = (64 - bits_avail_) >> 3;
                const int added_bits = free_bytes * 8;
                const int shift_clear = 64 - added_bits;
                const int lshift = 64 - bits_avail_ - added_bits;
                buf_ |= (be >> shift_clear) << lshift;
                bits_avail_ += added_bits;
                pos_ += static_cast<size_t>(free_bytes);
                return;
            }
        }
        while (bits_avail_ <= 56 && pos_ < end_ && !hit_marker_) {
            const uint8_t b = base_[pos_];
            if (b != 0xFFu) {
                buf_ |= static_cast<uint64_t>(b) << (56 - bits_avail_);
                bits_avail_ += 8;
                ++pos_;
            } else {
                if (pos_ + 1u >= end_) {
                    pos_ = end_;
                    break;
                }
                const uint8_t next = base_[pos_ + 1u];
                if (next == 0x00u) {
                    buf_ |= 0xFFULL << (56 - bits_avail_);
                    bits_avail_ += 8;
                    pos_ += 2u;
                } else {
                    size_t m_pos = pos_ + 1u;
                    while (m_pos < end_ && base_[m_pos] == 0xFFu) {
                        ++m_pos;
                    }
                    if (m_pos >= end_) {
                        pos_ = end_;
                        break;
                    }
                    hit_marker_ = true;
                    marker_byte_offset_ = pos_;
                    pending_marker_ = base_[m_pos];
                    after_marker_pos_ = m_pos + 1u;
                    break;
                }
            }
        }
    }

    LosslessBitStatus decode_symbol_slow(const ScalarHuffTable& tbl, uint8_t& out_sym) noexcept {
        if (bits_avail_ < 16 && pos_ < end_ && !hit_marker_) {
            fill();
        }
        if (bits_avail_ >= 16) {
            const uint32_t idx = static_cast<uint32_t>(buf_ >> (64 - ScalarHuffTable::kFastBits));
            const uint16_t entry = tbl.lut[idx];
            const int len = entry >> 8;
            if (len != 0) {
                buf_ <<= len;
                bits_avail_ -= len;
                out_sym = static_cast<uint8_t>(entry & 0xFFu);
                return LosslessBitStatus::Ok;
            }
            int32_t code = static_cast<int32_t>(idx);
            for (int l = ScalarHuffTable::kFastBits + 1; l <= 16; ++l) {
                code = (code << 1) | static_cast<int32_t>((buf_ >> (64 - l)) & 1ULL);
                if (code <= tbl.maxcode[l]) {
                    const int32_t val_idx = tbl.valoffset[l] + code;
                    if (val_idx < 0 || val_idx >= tbl.num_syms) {
                        return LosslessBitStatus::InvalidCode;
                    }
                    buf_ <<= l;
                    bits_avail_ -= l;
                    out_sym = tbl.huffval[val_idx];
                    return LosslessBitStatus::Ok;
                }
            }
            return LosslessBitStatus::InvalidCode;
        }

        int32_t code = 0;
        for (int l = 1; l <= 16; ++l) {
            if (bits_avail_ == 0) {
                fill();
                if (bits_avail_ == 0) {
                    return LosslessBitStatus::EofOrMarker;
                }
            }
            const uint32_t bit = static_cast<uint32_t>(buf_ >> 63);
            buf_ <<= 1;
            bits_avail_ -= 1;
            code = (code << 1) | static_cast<int32_t>(bit);
            if (code <= tbl.maxcode[l]) {
                const int32_t val_idx = tbl.valoffset[l] + code;
                if (val_idx < 0 || val_idx >= tbl.num_syms) {
                    return LosslessBitStatus::InvalidCode;
                }
                out_sym = tbl.huffval[val_idx];
                return LosslessBitStatus::Ok;
            }
        }
        return LosslessBitStatus::InvalidCode;
    }

    bool read_bits(int nbits, uint32_t& out_val) noexcept {
        if (nbits == 0) {
            out_val = 0u;
            return true;
        }
        if (bits_avail_ < nbits) {
            fill();
            if (bits_avail_ < nbits) {
                return false;
            }
        }
        out_val = static_cast<uint32_t>(buf_ >> (64 - nbits));
        buf_ <<= nbits;
        bits_avail_ -= nbits;
        return true;
    }

    LJ_NOINLINE LosslessBitStatus decode_diff_slow(const ScalarHuffTable& tbl, int32_t& out_diff) noexcept {
        uint8_t ssss = 0;
        const LosslessBitStatus st = decode_symbol_slow(tbl, ssss);
        if (st != LosslessBitStatus::Ok) return st;
        if (ssss == 0u) {
            out_diff = 0;
            return LosslessBitStatus::Ok;
        }
        if (ssss == 16u) {
            // ITU-T T.81 Table H.2: SSSS = 16 encodes +/-32768 modulo 2^16 with 0 extra bits.
            out_diff = 32768;
            return LosslessBitStatus::Ok;
        }
        if (ssss > 16u) {
            return LosslessBitStatus::InvalidCode;
        }
        uint32_t raw = 0;
        if (!read_bits(ssss, raw)) {
            return LosslessBitStatus::EofOrMarker;
        }
        out_diff = huff_extend_lossless(raw, ssss);
        return LosslessBitStatus::Ok;
    }

    template <int FastBits>
    LJ_FORCE_INLINE LosslessBitStatus decode_diff(const LosslessHuffTable<FastBits>& tbl, int32_t& out_diff) noexcept {
        ensure_swar(LosslessHuffTable<FastBits>::kMaxFastConsume);
        if (bits_avail_ >= FastBits) {
            const uint32_t idx = static_cast<uint32_t>(buf_ >> (64 - FastBits));
            const LosslessFastEntry e = tbl.fast[idx];
            if (e.total_bits != 0u) {
                if (e.ssss_or_flag == 0u) {
                    buf_ <<= e.total_bits;
                    bits_avail_ -= static_cast<int>(e.total_bits);
                    out_diff = e.diff;
                    return LosslessBitStatus::Ok;
                }
                const int ssss = static_cast<int>(e.ssss_or_flag);
                const int need = static_cast<int>(e.total_bits) + ssss;
                if (bits_avail_ >= need) {
                    buf_ <<= e.total_bits;
                    const uint32_t raw = static_cast<uint32_t>(buf_ >> (64 - ssss));
                    buf_ <<= ssss;
                    bits_avail_ -= need;
                    out_diff = huff_extend_lossless(raw, ssss);
                    return LosslessBitStatus::Ok;
                }
            }
        }
        return decode_diff_slow(tbl.base, out_diff);
    }

    bool consume_restart_marker(uint8_t expected_rst_idx, ErrorPolicy policy, uint32_t& warnings) noexcept {
        const int pad = bits_avail_ & 7;
        if (pad > 0) {
            const uint64_t expected_ones = (1ULL << pad) - 1ULL;
            const uint64_t actual = buf_ >> (64 - pad);
            if (actual != expected_ones) {
                warnings |= static_cast<uint32_t>(WarningFlag::PaddingBitsInvalid);
            }
            buf_ <<= pad;
            bits_avail_ -= pad;
        }
        if (bits_avail_ > 0) {
            if (policy == ErrorPolicy::Strict) {
                return false;
            }
            buf_ = 0;
            bits_avail_ = 0;
        }
        if (!hit_marker_) {
            fill();
            if (!hit_marker_) {
                return false;
            }
        }
        const uint8_t expected_marker = static_cast<uint8_t>(0xD0u + (expected_rst_idx & 7u));
        if (pending_marker_ != expected_marker) {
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
        hit_marker_ = false;
        pending_marker_ = 0;
        buf_ = 0;
        bits_avail_ = 0;
        return true;
    }

    size_t current_byte_offset() const noexcept {
        return hit_marker_ ? marker_byte_offset_ : pos_;
    }

    uint8_t current_bit_offset() const noexcept {
        return static_cast<uint8_t>((8 - (bits_avail_ & 7)) & 7);
    }

private:
    const uint8_t* base_ = nullptr;
    size_t   pos_ = 0;
    size_t   end_ = 0;
    uint64_t buf_ = 0;
    int      bits_avail_ = 0;
    bool     hit_marker_ = false;
    uint8_t  pending_marker_ = 0;
    size_t   marker_byte_offset_ = 0;
    size_t   after_marker_pos_ = 0;
};

DecodeResult make_lossless_err(ErrorCode code, uint32_t warnings, const LosslessBitReader& br,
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

inline int32_t apply_predictor(uint8_t selector, int32_t ra, int32_t rb, int32_t rc) noexcept {
    switch (selector) {
        case 1u: return ra;
        case 2u: return rb;
        case 3u: return rc;
        case 4u: return ra + rb - rc;
        case 5u: return ra + ((rb - rc) >> 1);
        case 6u: return rb + ((ra - rc) >> 1);
        case 7u: return (ra + rb) >> 1;
        default: return 0;
    }
}

template <uint8_t Pred>
LJ_FORCE_INLINE int32_t apply_pred_ct(int32_t ra, int32_t rb, int32_t rc) noexcept {
    if constexpr (Pred == 1u) return ra;
    else if constexpr (Pred == 2u) return rb;
    else if constexpr (Pred == 3u) return rc;
    else if constexpr (Pred == 4u) return ra + rb - rc;
    else if constexpr (Pred == 5u) return ra + ((rb - rc) >> 1);
    else if constexpr (Pred == 6u) return rb + ((ra - rc) >> 1);
    else return (ra + rb) >> 1;
}

inline uint16_t scale_sample_to_u16(uint32_t v, uint8_t precision) noexcept {
    if (precision == 16u) return static_cast<uint16_t>(v);
    if (precision == 12u) return static_cast<uint16_t>((v << 4) | (v >> 8));
    if (precision == 8u)  return static_cast<uint16_t>(v * 257u);
    const uint32_t max_val = (1u << precision) - 1u;
    return static_cast<uint16_t>((uint64_t{v} * 65535u + max_val / 2u) / max_val);
}

inline uint8_t scale_sample_to_u8(uint32_t v, uint8_t precision) noexcept {
    if (precision == 8u) return static_cast<uint8_t>(v);
    if (precision > 8u)  return static_cast<uint8_t>(v >> (precision - 8u));
    const uint32_t max_val = (1u << precision) - 1u;
    return static_cast<uint8_t>((v * 255u + max_val / 2u) / max_val);
}

inline uint32_t sample_point_transformed(const uint16_t* plane, uint32_t pw, uint32_t ph,
                                         uint32_t comp_w, uint32_t comp_h,
                                         uint8_t hs, uint8_t vs, uint8_t max_h, uint8_t max_v,
                                         uint32_t gx, uint32_t gy, uint8_t pt, uint32_t mask) noexcept {
    (void)ph;
    const uint32_t cx = (std::min)(static_cast<uint32_t>((uint64_t{gx} * hs) / max_h), comp_w - 1u);
    const uint32_t cy = (std::min)(static_cast<uint32_t>((uint64_t{gy} * vs) / max_v), comp_h - 1u);
    return (static_cast<uint32_t>(plane[static_cast<size_t>(cy) * pw + cx]) << pt) & mask;
}

LJ_FORCE_INLINE void ycbcr_to_rgb_full(uint32_t y_v, uint32_t cb_v, uint32_t cr_v,
                                       int64_t half_level, uint32_t max_val,
                                       uint32_t& r_o, uint32_t& g_o, uint32_t& b_o) noexcept {
    const int64_t yy = static_cast<int64_t>(y_v);
    const int64_t cbb = static_cast<int64_t>(cb_v) - half_level;
    const int64_t crr = static_cast<int64_t>(cr_v) - half_level;
    const int64_t rv = yy + ((91881 * crr + 32768) >> 16);
    const int64_t gv = yy + ((-22554 * cbb - 46802 * crr + 32768) >> 16);
    const int64_t bv = yy + ((116130 * cbb + 32768) >> 16);
    r_o = static_cast<uint32_t>(std::clamp<int64_t>(rv, 0, static_cast<int64_t>(max_val)));
    g_o = static_cast<uint32_t>(std::clamp<int64_t>(gv, 0, static_cast<int64_t>(max_val)));
    b_o = static_cast<uint32_t>(std::clamp<int64_t>(bv, 0, static_cast<int64_t>(max_val)));
}

template <PixelFormat Fmt>
void emit_unsubsampled_row_scalar(const uint16_t* s0, const uint16_t* s1, const uint16_t* s2,
                                  uint8_t* out_row, uint32_t width, uint8_t num_comp,
                                  ColorSpace cs, uint8_t P, uint32_t max_val, int64_t half_level) noexcept {
    for (uint32_t x = 0u; x < width; ++x) {
        uint32_t rgb[3]{};
        if (num_comp == 1u) {
            rgb[0] = rgb[1] = rgb[2] = s0[x];
        } else if (cs == ColorSpace::Rgb) {
            rgb[0] = s0[x]; rgb[1] = s1[x]; rgb[2] = s2[x];
        } else {
            ycbcr_to_rgb_full(s0[x], s1[x], s2[x], half_level, max_val, rgb[0], rgb[1], rgb[2]);
        }
        if constexpr (Fmt == PixelFormat::RGB48) {
            const uint16_t out16[3]{
                scale_sample_to_u16(rgb[0], P),
                scale_sample_to_u16(rgb[1], P),
                scale_sample_to_u16(rgb[2], P)
            };
            std::memcpy(out_row + static_cast<size_t>(x) * 6u, out16, 6u);
        } else if constexpr (Fmt == PixelFormat::Gray16) {
            const uint32_t luma = (num_comp == 1u) ? rgb[0]
                : static_cast<uint32_t>((19595ULL * rgb[0] + 38470ULL * rgb[1] + 7471ULL * rgb[2] + 32768ULL) >> 16);
            const uint16_t v16 = scale_sample_to_u16((std::min)(luma, max_val), P);
            std::memcpy(out_row + static_cast<size_t>(x) * 2u, &v16, 2u);
        } else if constexpr (Fmt == PixelFormat::Gray8) {
            const uint32_t luma = (num_comp == 1u) ? rgb[0]
                : (cs == ColorSpace::YCbCr ? s0[x]
                   : static_cast<uint32_t>((19595ULL * rgb[0] + 38470ULL * rgb[1] + 7471ULL * rgb[2] + 32768ULL) >> 16));
            out_row[x] = scale_sample_to_u8((std::min)(luma, max_val), P);
        } else if constexpr (Fmt == PixelFormat::RGB24) {
            uint8_t* p = out_row + static_cast<size_t>(x) * 3u;
            p[0] = scale_sample_to_u8(rgb[0], P);
            p[1] = scale_sample_to_u8(rgb[1], P);
            p[2] = scale_sample_to_u8(rgb[2], P);
        } else if constexpr (Fmt == PixelFormat::BGR24) {
            uint8_t* p = out_row + static_cast<size_t>(x) * 3u;
            p[0] = scale_sample_to_u8(rgb[2], P);
            p[1] = scale_sample_to_u8(rgb[1], P);
            p[2] = scale_sample_to_u8(rgb[0], P);
        } else if constexpr (Fmt == PixelFormat::RGBA32) {
            uint8_t* p = out_row + static_cast<size_t>(x) * 4u;
            p[0] = scale_sample_to_u8(rgb[0], P);
            p[1] = scale_sample_to_u8(rgb[1], P);
            p[2] = scale_sample_to_u8(rgb[2], P);
            p[3] = 255u;
        } else if constexpr (Fmt == PixelFormat::BGRA32) {
            uint8_t* p = out_row + static_cast<size_t>(x) * 4u;
            p[0] = scale_sample_to_u8(rgb[2], P);
            p[1] = scale_sample_to_u8(rgb[1], P);
            p[2] = scale_sample_to_u8(rgb[0], P);
            p[3] = 255u;
        }
    }
}

LJ_FORCE_INLINE void emit_packed_unsubsampled_row(
    const uint16_t* s0, const uint16_t* s1, const uint16_t* s2,
    uint8_t* out_row, uint32_t width, uint8_t num_comp, ColorSpace cs,
    uint8_t P, uint32_t max_val, int64_t half_level, PixelFormat fmt,
    const kernels::common::BufferedKernels* kernels) noexcept {
    if (kernels && (P == 8u || P == 12u || P == 16u)) {
        if (num_comp == 1u && (fmt == PixelFormat::Gray8 || fmt == PixelFormat::Gray16)) {
            kernels->lossless_pack_gray_u16(s0, out_row, width, P, fmt == PixelFormat::Gray16);
            return;
        }
        if (num_comp == 3u && cs == ColorSpace::YCbCr && fmt == PixelFormat::Gray8) {
            kernels->lossless_pack_gray_u16(s0, out_row, width, P, false);
            return;
        }
        if ((num_comp == 1u || cs == ColorSpace::Rgb) &&
            (fmt == PixelFormat::RGB24 || fmt == PixelFormat::BGR24 ||
             fmt == PixelFormat::RGBA32 || fmt == PixelFormat::BGRA32 || fmt == PixelFormat::RGB48)) {
            const uint16_t* p1 = (num_comp == 1u) ? s0 : s1;
            const uint16_t* p2 = (num_comp == 1u) ? s0 : s2;
            kernels->lossless_pack_rgb_u16(s0, p1, p2, out_row, width, P, fmt);
            return;
        }
    }
    switch (fmt) {
        case PixelFormat::RGB24:  emit_unsubsampled_row_scalar<PixelFormat::RGB24>(s0, s1, s2, out_row, width, num_comp, cs, P, max_val, half_level);  break;
        case PixelFormat::BGR24:  emit_unsubsampled_row_scalar<PixelFormat::BGR24>(s0, s1, s2, out_row, width, num_comp, cs, P, max_val, half_level);  break;
        case PixelFormat::RGBA32: emit_unsubsampled_row_scalar<PixelFormat::RGBA32>(s0, s1, s2, out_row, width, num_comp, cs, P, max_val, half_level); break;
        case PixelFormat::BGRA32: emit_unsubsampled_row_scalar<PixelFormat::BGRA32>(s0, s1, s2, out_row, width, num_comp, cs, P, max_val, half_level); break;
        case PixelFormat::Gray8:  emit_unsubsampled_row_scalar<PixelFormat::Gray8>(s0, s1, s2, out_row, width, num_comp, cs, P, max_val, half_level);  break;
        case PixelFormat::RGB48:  emit_unsubsampled_row_scalar<PixelFormat::RGB48>(s0, s1, s2, out_row, width, num_comp, cs, P, max_val, half_level);  break;
        case PixelFormat::Gray16: emit_unsubsampled_row_scalar<PixelFormat::Gray16>(s0, s1, s2, out_row, width, num_comp, cs, P, max_val, half_level); break;
        case PixelFormat::CMYK32:
        case PixelFormat::PlanarYCbCr8:
        case PixelFormat::NV12:
        case PixelFormat::NV21:
            break;
    }
}

template <uint8_t Pred, uint8_t NC, int FastBits>
DecodeResult decode_lossless_ring_impl(std::span<const uint8_t> src,
                                       const ParsedFrame& frame,
                                       const DecodeOptions& opt,
                                       LeasedArena& arena,
                                       HostSurface& dst,
                                       const LosslessHuffTable<FastBits> dc_tables[4],
                                       const kernels::common::BufferedKernels* kernels,
                                       bool& out_concealed) noexcept {
    const ImageInfo& info = frame.info;
    const ScanDescription* scan = frame.scans_head;
    uint32_t warnings = frame.warnings;
    const uint32_t w = info.width;
    const uint8_t P = info.precision;
    const uint32_t mask = (P == 16u) ? 0xFFFFu : ((1u << P) - 1u);
    const uint32_t max_val = mask;
    const int64_t half_level = static_cast<int64_t>(1ULL << (P - 1u));
    const int32_t default_pred = (P > 0u) ? static_cast<int32_t>(1u << (P - 1u)) : 0;
    const DecodeRegion& r = opt.region;
    const HostPlane& out_p = dst.planes[0];

    size_t ring_elems = 0;
    if (!detail::checked_mul_size(static_cast<size_t>(2u) * NC, w, ring_elems)) {
        return {ErrorCode::LimitExceeded, warnings};
    }
    uint16_t* ring_buf = arena.alloc_array<uint16_t>(ring_elems, 64);
    if (!ring_buf) {
        return {arena.is_external_lease() ? ErrorCode::InsufficientScratch : ErrorCode::OutOfMemory, warnings};
    }
    std::memset(ring_buf, 0, ring_elems * sizeof(uint16_t));

    const LosslessHuffTable<FastBits>* tbls[NC]{};
    for (uint8_t c = 0u; c < NC; ++c) {
        tbls[c] = &dc_tables[scan->comps[c].dc_table_id];
    }

    LosslessBitReader br(src.data(), scan->entropy_start, scan->entropy_end);
    const uint32_t stop_y = r.y + out_p.height;

    bool aborted = false;
    DecodeResult abort_result{};
    uint32_t abort_y = 0u;
    uint32_t abort_x = 0u;
    uint8_t abort_c = 0u;

    for (uint32_t y = 0u; y < stop_y; ++y) {
        if (opt.is_cancelled()) return {ErrorCode::Cancelled, warnings};

        uint16_t* cur[NC]{};
        const uint16_t* prev[NC]{};
        for (uint8_t c = 0u; c < NC; ++c) {
            cur[c]  = ring_buf + (static_cast<size_t>(c) * 2u + (y & 1u)) * w;
            prev[c] = ring_buf + (static_cast<size_t>(c) * 2u + ((y + 1u) & 1u)) * w;
        }

        int32_t ra[NC]{};
        int32_t rc[NC]{};

        // x == 0
        for (uint8_t c = 0u; c < NC; ++c) {
            int32_t diff = 0;
            const LosslessBitStatus st = br.decode_diff(*tbls[c], diff);
            if (st != LosslessBitStatus::Ok) {
                const ErrorCode ec = (st == LosslessBitStatus::InvalidCode)
                    ? ErrorCode::CorruptEntropy : ErrorCode::TruncatedInput;
                abort_result = make_lossless_err(ec, warnings, br, scan->scan_index, c, y * w);
                aborted = true;
                abort_y = y;
                abort_x = 0u;
                abort_c = c;
                break;
            }
            const int32_t p0 = (y == 0u) ? default_pred : static_cast<int32_t>(prev[c][0]);
            const uint16_t recon = static_cast<uint16_t>(static_cast<uint32_t>(p0) + static_cast<uint32_t>(diff));
            cur[c][0] = recon;
            ra[c] = static_cast<int32_t>(recon);
            rc[c] = p0;
        }
        if (aborted) break;

        if (y == 0u) {
            for (uint32_t x = 1u; x < w; ++x) {
                for (uint8_t c = 0u; c < NC; ++c) {
                    int32_t diff = 0;
                    const LosslessBitStatus st = br.decode_diff(*tbls[c], diff);
                    if (st != LosslessBitStatus::Ok) {
                        const ErrorCode ec = (st == LosslessBitStatus::InvalidCode)
                            ? ErrorCode::CorruptEntropy : ErrorCode::TruncatedInput;
                        abort_result = make_lossless_err(ec, warnings, br, scan->scan_index, c, x);
                        aborted = true;
                        abort_y = 0u;
                        abort_x = x;
                        abort_c = c;
                        break;
                    }
                    const uint16_t recon = static_cast<uint16_t>(
                        static_cast<uint32_t>(ra[c]) + static_cast<uint32_t>(diff));
                    cur[c][x] = recon;
                    ra[c] = static_cast<int32_t>(recon);
                }
                if (aborted) break;
            }
        } else {
            for (uint32_t x = 1u; x < w; ++x) {
                for (uint8_t c = 0u; c < NC; ++c) {
                    int32_t diff = 0;
                    const LosslessBitStatus st = br.decode_diff(*tbls[c], diff);
                    if (st != LosslessBitStatus::Ok) {
                        const ErrorCode ec = (st == LosslessBitStatus::InvalidCode)
                            ? ErrorCode::CorruptEntropy : ErrorCode::TruncatedInput;
                        abort_result = make_lossless_err(ec, warnings, br, scan->scan_index, c, y * w + x);
                        aborted = true;
                        abort_y = y;
                        abort_x = x;
                        abort_c = c;
                        break;
                    }
                    const int32_t rb = static_cast<int32_t>(prev[c][x]);
                    const int32_t pred = apply_pred_ct<Pred>(ra[c], rb, rc[c]);
                    const uint16_t recon = static_cast<uint16_t>(
                        static_cast<uint32_t>(pred) + static_cast<uint32_t>(diff));
                    cur[c][x] = recon;
                    ra[c] = static_cast<int32_t>(recon);
                    rc[c] = rb;
                }
                if (aborted) break;
            }
        }
        if (aborted) break;

        if (y >= r.y) {
            uint8_t* out_row = out_p.data + static_cast<size_t>(y - r.y) * out_p.stride_bytes;
            const uint16_t* s0 = cur[0] + r.x;
            const uint16_t* s1 = (NC == 3u) ? (cur[1] + r.x) : nullptr;
            const uint16_t* s2 = (NC == 3u) ? (cur[2] + r.x) : nullptr;
            emit_packed_unsubsampled_row(s0, s1, s2, out_row, out_p.width, NC, info.color_space,
                                         P, max_val, half_level, dst.format, kernels);
        }
    }

    if (aborted) {
        if (opt.error_policy == ErrorPolicy::Strict) {
            return abort_result;
        }
        out_concealed = true;
        warnings |= static_cast<uint32_t>(WarningFlag::TruncatedScanConcealed);
        uint16_t* cur[NC]{};
        for (uint8_t c = 0u; c < NC; ++c) {
            cur[c] = ring_buf + (static_cast<size_t>(c) * 2u + (abort_y & 1u)) * w;
            const uint32_t clear_x = (c < abort_c) ? (abort_x + 1u) : abort_x;
            if (clear_x < w) {
                std::memset(cur[c] + clear_x, 0, static_cast<size_t>(w - clear_x) * sizeof(uint16_t));
            }
        }
        if (abort_y >= r.y) {
            uint8_t* out_row = out_p.data + static_cast<size_t>(abort_y - r.y) * out_p.stride_bytes;
            const uint16_t* s0 = cur[0] + r.x;
            const uint16_t* s1 = (NC == 3u) ? (cur[1] + r.x) : nullptr;
            const uint16_t* s2 = (NC == 3u) ? (cur[2] + r.x) : nullptr;
            emit_packed_unsubsampled_row(s0, s1, s2, out_row, out_p.width, NC, info.color_space,
                                         P, max_val, half_level, dst.format, kernels);
        }
        for (uint32_t c_idx = 0u; c_idx < NC; ++c_idx) {
            std::memset(ring_buf + (static_cast<size_t>(c_idx) * 2u + ((abort_y + 1u) & 1u)) * w, 0,
                        static_cast<size_t>(w) * sizeof(uint16_t));
        }
        const uint16_t* zptr = ring_buf + (static_cast<size_t>((abort_y + 1u) & 1u)) * w;
        for (uint32_t yy = abort_y + 1u; yy < stop_y; ++yy) {
            if (opt.is_cancelled()) return {ErrorCode::Cancelled, warnings};
            if (yy >= r.y) {
                uint8_t* out_row = out_p.data + static_cast<size_t>(yy - r.y) * out_p.stride_bytes;
                emit_packed_unsubsampled_row(zptr, zptr, zptr, out_row, out_p.width, NC, info.color_space,
                                             P, max_val, half_level, dst.format, kernels);
            }
        }
    }

    DecodeResult ok_res{};
    ok_res.code = ErrorCode::Ok;
    ok_res.warnings = warnings;
    ok_res.actual_backend = BackendId::Scalar;
    ok_res.output = {out_concealed ? OutputValidity::CompleteConcealedFrame : OutputValidity::CompleteFullFrame,
                     out_p.height, out_p.height};
    return ok_res;
}

} // namespace

DecodeResult decode_lossless_frame(std::span<const uint8_t> src,
                                   const ParsedFrame& frame,
                                   const DecodeOptions& opt,
                                   LeasedArena& arena,
                                   HostSurface& dst,
                                   bool& out_concealed,
                                   const kernels::common::BufferedKernels* kernels) noexcept {
    out_concealed = false;
    uint32_t warnings = frame.warnings;
    const ImageInfo& info = frame.info;
    const uint8_t num_comp = info.num_components;
    const uint8_t P = info.precision;
    const uint32_t mask = (P == 16u) ? 0xFFFFu : ((1u << P) - 1u);
    const uint32_t max_val = mask;
    const DecodeRegion& r = opt.region;
    const int64_t half_level = static_cast<int64_t>(1ULL << (P - 1u));

    static constexpr int kLosslessFastBits = 11;
    LosslessHuffTable<kLosslessFastBits> dc_tables[4]{};

    const ScanDescription* first_scan = frame.scans_head;
    bool fast_unsubsampled = (num_comp <= 3u && info.max_h_samp == 1u && info.max_v_samp == 1u);
    const bool packed_dst = !layout_detail::semi_planar(dst.format) &&
                            dst.format != PixelFormat::PlanarYCbCr8 &&
                            dst.format != PixelFormat::CMYK32;
    bool ring_eligible = (first_scan != nullptr && first_scan->next == nullptr && fast_unsubsampled &&
                          packed_dst && first_scan->num_components == num_comp &&
                          first_scan->mcu_blocks == num_comp && first_scan->restart_interval == 0u &&
                          first_scan->al == 0u && first_scan->ss >= 1u && first_scan->ss <= 7u &&
                          first_scan->mcu_cols == info.width && first_scan->mcu_rows == info.height &&
                          (num_comp == 1u || num_comp == 3u) &&
                          dst.planes[0].width > 0u && dst.planes[0].height > 0u);
    if (ring_eligible) {
        for (uint8_t c = 0u; c < num_comp; ++c) {
            if (first_scan->comps[c].comp_index != c) {
                ring_eligible = false;
                break;
            }
        }
    }
    if (ring_eligible) {
        for (uint8_t s = 0u; s < first_scan->num_components; ++s) {
            const uint8_t td = first_scan->comps[s].dc_table_id;
            if (!dc_tables[td].valid && !build_lossless_huff_table(first_scan->dc_specs[td], dc_tables[td])) {
                DecodeResult err{};
                err.code = ErrorCode::InvalidHuffmanTable;
                err.warnings = warnings;
                err.diag.scan_index = first_scan->scan_index;
                return err;
            }
        }
        auto dispatch_pred = [&]<uint8_t NC>() noexcept -> DecodeResult {
            switch (first_scan->ss) {
                case 1u: return decode_lossless_ring_impl<1u, NC>(src, frame, opt, arena, dst, dc_tables, kernels, out_concealed);
                case 2u: return decode_lossless_ring_impl<2u, NC>(src, frame, opt, arena, dst, dc_tables, kernels, out_concealed);
                case 3u: return decode_lossless_ring_impl<3u, NC>(src, frame, opt, arena, dst, dc_tables, kernels, out_concealed);
                case 4u: return decode_lossless_ring_impl<4u, NC>(src, frame, opt, arena, dst, dc_tables, kernels, out_concealed);
                case 5u: return decode_lossless_ring_impl<5u, NC>(src, frame, opt, arena, dst, dc_tables, kernels, out_concealed);
                case 6u: return decode_lossless_ring_impl<6u, NC>(src, frame, opt, arena, dst, dc_tables, kernels, out_concealed);
                case 7u: return decode_lossless_ring_impl<7u, NC>(src, frame, opt, arena, dst, dc_tables, kernels, out_concealed);
                default: return {ErrorCode::InvalidHeader, warnings};
            }
        };
        if (num_comp == 1u) return dispatch_pred.template operator()<1u>();
        return dispatch_pred.template operator()<3u>();
    }

    const uint32_t base_cols = detail::ceil_div_u32(info.width, info.max_h_samp);
    const uint32_t base_rows = detail::ceil_div_u32(info.height, info.max_v_samp);

    uint16_t* comp_buf[4]{};
    uint32_t pad_w[4]{};
    uint32_t pad_h[4]{};
    uint8_t comp_pt[4]{};

    for (uint8_t c = 0; c < num_comp; ++c) {
        const auto& comp = info.components[c];
        pad_w[c] = (std::max)(base_cols * comp.h_samp, comp.comp_width);
        pad_h[c] = (std::max)(base_rows * comp.v_samp, comp.comp_height);
        size_t samples_cnt = 0;
        if (!detail::checked_mul_size(pad_w[c], pad_h[c], samples_cnt)) {
            return {ErrorCode::LimitExceeded, warnings};
        }
        comp_buf[c] = arena.alloc_array<uint16_t>(samples_cnt, 64);
        if (!comp_buf[c]) {
            return {arena.is_external_lease() ? ErrorCode::InsufficientScratch : ErrorCode::OutOfMemory, warnings};
        }
        std::memset(comp_buf[c], 0, samples_cnt * sizeof(uint16_t));
    }

    for (const ScanDescription* scan = frame.scans_head; scan; scan = scan->next) {
        if (opt.is_cancelled()) return {ErrorCode::Cancelled, warnings};

        for (uint8_t i = 0u; i < 4u; ++i) dc_tables[i].valid = false;
        for (uint8_t s = 0; s < scan->num_components; ++s) {
            const uint8_t ci = scan->comps[s].comp_index;
            comp_pt[ci] = scan->al;
            const uint8_t td = scan->comps[s].dc_table_id;
            if (!dc_tables[td].valid && !build_lossless_huff_table(scan->dc_specs[td], dc_tables[td])) {
                DecodeResult err{};
                err.code = ErrorCode::InvalidHuffmanTable;
                err.warnings = warnings;
                err.diag.scan_index = scan->scan_index;
                return err;
            }
        }

        LosslessBitReader br(src.data(), scan->entropy_start, scan->entropy_end);
        const int32_t default_pred = (info.precision > scan->al)
            ? static_cast<int32_t>(1u << (info.precision - scan->al - 1u))
            : 0;

        uint32_t restart_sx[4]{};
        uint32_t restart_sy[4]{};
        for (uint8_t s = 0; s < scan->num_components; ++s) {
            restart_sx[scan->comps[s].comp_index] = 0u;
            restart_sy[scan->comps[s].comp_index] = 0u;
        }

        uint16_t restarts_left = scan->restart_interval;
        uint8_t next_rst_idx = 0;
        bool scan_aborted = false;
        DecodeResult abort_result{};

        for (uint32_t my = 0; my < scan->mcu_rows && !scan_aborted; ++my) {
            if (opt.is_cancelled()) return {ErrorCode::Cancelled, warnings};
            for (uint32_t mx = 0; mx < scan->mcu_cols && !scan_aborted; ++mx) {
                const uint32_t mcu_idx = my * scan->mcu_cols + mx;

                if (scan->restart_interval > 0u) {
                    if (restarts_left == 0u) {
                        if (!br.consume_restart_marker(next_rst_idx, opt.error_policy, warnings)) {
                            abort_result = make_lossless_err(ErrorCode::TruncatedInput, warnings,
                                                             br, scan->scan_index, 0, mcu_idx);
                            scan_aborted = true;
                            break;
                        }
                        next_rst_idx = static_cast<uint8_t>((next_rst_idx + 1u) & 7u);
                        restarts_left = scan->restart_interval;
                        for (uint8_t s = 0; s < scan->num_components; ++s) {
                            const uint8_t ci = scan->comps[s].comp_index;
                            if (scan->is_interleaved) {
                                restart_sx[ci] = mx * info.components[ci].h_samp;
                                restart_sy[ci] = my * info.components[ci].v_samp;
                            } else {
                                restart_sx[ci] = mx;
                                restart_sy[ci] = my;
                            }
                        }
                    }
                    --restarts_left;
                }

                for (uint8_t b = 0; b < scan->mcu_blocks; ++b) {
                    const ScanBlockStep& step = scan->mcu_schedule[b];
                    const uint8_t ci = step.comp_index;
                    const uint32_t pw = pad_w[ci];
                    const uint32_t sx = scan->is_interleaved
                        ? (mx * info.components[ci].h_samp + step.sub_x) : mx;
                    const uint32_t sy = scan->is_interleaved
                        ? (my * info.components[ci].v_samp + step.sub_y) : my;

                    int32_t diff = 0;
                    const LosslessBitStatus st = br.decode_diff(dc_tables[step.dc_table_id], diff);
                    if (st != LosslessBitStatus::Ok) {
                        const ErrorCode ec = (st == LosslessBitStatus::InvalidCode)
                            ? ErrorCode::CorruptEntropy : ErrorCode::TruncatedInput;
                        abort_result = make_lossless_err(ec, warnings, br, scan->scan_index, ci, mcu_idx);
                        scan_aborted = true;
                        break;
                    }

                    int32_t pred = 0;
                    const bool first_row = (sy == restart_sy[ci]);
                    if (first_row && sx == restart_sx[ci]) {
                        pred = default_pred;
                    } else if (first_row) {
                        pred = static_cast<int32_t>(comp_buf[ci][static_cast<size_t>(sy) * pw + (sx - 1u)]);
                    } else if (sx == 0u) {
                        pred = static_cast<int32_t>(comp_buf[ci][static_cast<size_t>(sy - 1u) * pw]);
                    } else {
                        const int32_t ra = static_cast<int32_t>(comp_buf[ci][static_cast<size_t>(sy) * pw + (sx - 1u)]);
                        const int32_t rb = static_cast<int32_t>(comp_buf[ci][static_cast<size_t>(sy - 1u) * pw + sx]);
                        const int32_t rc = static_cast<int32_t>(comp_buf[ci][static_cast<size_t>(sy - 1u) * pw + (sx - 1u)]);
                        pred = apply_predictor(scan->ss, ra, rb, rc);
                    }

                    const uint16_t recon = static_cast<uint16_t>(static_cast<uint32_t>(pred) + static_cast<uint32_t>(diff));
                    comp_buf[ci][static_cast<size_t>(sy) * pw + sx] = recon;
                }
            }
        }

        if (scan_aborted) {
            if (opt.error_policy == ErrorPolicy::Strict) {
                return abort_result;
            }
            out_concealed = true;
            warnings |= static_cast<uint32_t>(WarningFlag::TruncatedScanConcealed);
            break;
        }
    }

    if (dst.format == PixelFormat::PlanarYCbCr8) {
        for (uint8_t c = 0; c < 3u; ++c) {
            const auto& hp = dst.planes[c];
            const auto& comp = info.components[c];
            const uint32_t x0 = static_cast<uint32_t>(uint64_t{r.x} * comp.h_samp / info.max_h_samp);
            const uint32_t y0 = static_cast<uint32_t>(uint64_t{r.y} * comp.v_samp / info.max_v_samp);
            const size_t stride = hp.stride_bytes ? hp.stride_bytes : hp.width;
            for (uint32_t y = 0; y < hp.height; ++y) {
                if (opt.is_cancelled()) return {ErrorCode::Cancelled, warnings};
                uint8_t* out_row = hp.data + static_cast<size_t>(y) * stride;
                const uint16_t* srow = comp_buf[c] + static_cast<size_t>(y0 + y) * pad_w[c];
                for (uint32_t x = 0; x < hp.width; ++x) {
                    const uint32_t v = (static_cast<uint32_t>(srow[x0 + x]) << comp_pt[c]) & mask;
                    out_row[x] = scale_sample_to_u8(v, P);
                }
            }
        }
        DecodeResult res{ErrorCode::Ok, warnings, BackendId::Scalar};
        res.output = {out_concealed ? OutputValidity::CompleteConcealedFrame : OutputValidity::CompleteFullFrame,
                      dst.planes[0].height, dst.planes[0].height};
        return res;
    }

    if (layout_detail::semi_planar(dst.format)) {
        const auto& yp = dst.planes[0];
        const auto& uvp = dst.planes[1];
        const bool is_nv21 = (dst.format == PixelFormat::NV21);
        for (uint32_t y = 0; y < yp.height; ++y) {
            if (opt.is_cancelled()) return {ErrorCode::Cancelled, warnings};
            const uint32_t gy = r.y + y;
            uint8_t* y_out = yp.data + static_cast<size_t>(y) * yp.stride_bytes;
            for (uint32_t x = 0; x < yp.width; ++x) {
                const uint32_t v = sample_point_transformed(
                    comp_buf[0], pad_w[0], pad_h[0], info.components[0].comp_width, info.components[0].comp_height,
                    info.components[0].h_samp, info.components[0].v_samp, info.max_h_samp, info.max_v_samp,
                    r.x + x, gy, comp_pt[0], mask);
                y_out[x] = scale_sample_to_u8(v, P);
            }
            if ((y & 1u) == 0u) {
                uint8_t* uv_out = uvp.data + static_cast<size_t>(y / 2u) * uvp.stride_bytes;
                if (num_comp == 1u) {
                    std::memset(uv_out, 128, uvp.width);
                } else {
                    const uint32_t gy1 = (std::min)(gy + 1u, info.height - 1u);
                    for (uint32_t x = 0; x < yp.width; x += 2u) {
                        const uint32_t gx0 = r.x + x;
                        const uint32_t gx1 = (std::min)(gx0 + 1u, info.width - 1u);
                        for (uint8_t ch = 1u; ch <= 2u; ++ch) {
                            const auto& cc = info.components[ch];
                            const uint32_t s00 = scale_sample_to_u8(sample_point_transformed(
                                comp_buf[ch], pad_w[ch], pad_h[ch], cc.comp_width, cc.comp_height,
                                cc.h_samp, cc.v_samp, info.max_h_samp, info.max_v_samp, gx0, gy, comp_pt[ch], mask), P);
                            const uint32_t s10 = scale_sample_to_u8(sample_point_transformed(
                                comp_buf[ch], pad_w[ch], pad_h[ch], cc.comp_width, cc.comp_height,
                                cc.h_samp, cc.v_samp, info.max_h_samp, info.max_v_samp, gx1, gy, comp_pt[ch], mask), P);
                            const uint32_t s01 = scale_sample_to_u8(sample_point_transformed(
                                comp_buf[ch], pad_w[ch], pad_h[ch], cc.comp_width, cc.comp_height,
                                cc.h_samp, cc.v_samp, info.max_h_samp, info.max_v_samp, gx0, gy1, comp_pt[ch], mask), P);
                            const uint32_t s11 = scale_sample_to_u8(sample_point_transformed(
                                comp_buf[ch], pad_w[ch], pad_h[ch], cc.comp_width, cc.comp_height,
                                cc.h_samp, cc.v_samp, info.max_h_samp, info.max_v_samp, gx1, gy1, comp_pt[ch], mask), P);
                            uv_out[x + ((ch - 1u) ^ static_cast<uint32_t>(is_nv21))] =
                                static_cast<uint8_t>((s00 + s10 + s01 + s11 + 2u) >> 2);
                        }
                    }
                }
            }
        }
        DecodeResult res{ErrorCode::Ok, warnings, BackendId::Scalar};
        res.output = {out_concealed ? OutputValidity::CompleteConcealedFrame : OutputValidity::CompleteFullFrame,
                      yp.height, yp.height};
        return res;
    }

    const HostPlane& out_p = dst.planes[0];
    for (uint8_t c = 0; c < num_comp && fast_unsubsampled; ++c) {
        if (comp_pt[c] != 0u) fast_unsubsampled = false;
    }

    if (fast_unsubsampled) {
        for (uint32_t y = 0u; y < out_p.height; ++y) {
            if (opt.is_cancelled()) return {ErrorCode::Cancelled, warnings};
            const uint32_t gy = r.y + y;
            uint8_t* out_row = out_p.data + static_cast<size_t>(y) * out_p.stride_bytes;
            const uint16_t* s0 = comp_buf[0] + static_cast<size_t>(gy) * pad_w[0] + r.x;
            const uint16_t* s1 = (num_comp == 3u) ? (comp_buf[1] + static_cast<size_t>(gy) * pad_w[1] + r.x) : nullptr;
            const uint16_t* s2 = (num_comp == 3u) ? (comp_buf[2] + static_cast<size_t>(gy) * pad_w[2] + r.x) : nullptr;
            emit_packed_unsubsampled_row(s0, s1, s2, out_row, out_p.width, num_comp, info.color_space,
                                         P, max_val, half_level, dst.format, kernels);
        }
    } else for (uint32_t y = 0; y < out_p.height; ++y) {
        if (opt.is_cancelled()) return {ErrorCode::Cancelled, warnings};
        const uint32_t gy = r.y + y;
        uint8_t* out_row = out_p.data + static_cast<size_t>(y) * out_p.stride_bytes;

        for (uint32_t x = 0; x < out_p.width; ++x) {
            const uint32_t gx = r.x + x;
            uint32_t s[4]{};
            for (uint8_t c = 0; c < num_comp; ++c) {
                const auto& cc = info.components[c];
                s[c] = sample_point_transformed(comp_buf[c], pad_w[c], pad_h[c], cc.comp_width, cc.comp_height,
                                                cc.h_samp, cc.v_samp, info.max_h_samp, info.max_v_samp,
                                                gx, gy, comp_pt[c], mask);
            }

            uint32_t rgb[3]{};
            if (num_comp == 1u) {
                rgb[0] = rgb[1] = rgb[2] = s[0];
            } else if (info.color_space == ColorSpace::Rgb) {
                rgb[0] = s[0]; rgb[1] = s[1]; rgb[2] = s[2];
            } else if (num_comp == 3u) {
                ycbcr_to_rgb_full(s[0], s[1], s[2], half_level, max_val, rgb[0], rgb[1], rgb[2]);
            } else {
                // 4-component lossless CMYK / YCCK
                uint8_t ink8[4]{scale_sample_to_u8(s[0], P), scale_sample_to_u8(s[1], P),
                                scale_sample_to_u8(s[2], P), scale_sample_to_u8(s[3], P)};
                if (info.color_space == ColorSpace::Ycck) {
                    uint32_t r0 = 0, g0 = 0, b0 = 0;
                    ycbcr_to_rgb_full(s[0], s[1], s[2], half_level, max_val, r0, g0, b0);
                    ink8[0] = static_cast<uint8_t>(255u - scale_sample_to_u8(r0, P));
                    ink8[1] = static_cast<uint8_t>(255u - scale_sample_to_u8(g0, P));
                    ink8[2] = static_cast<uint8_t>(255u - scale_sample_to_u8(b0, P));
                }
                if (dst.format == PixelFormat::CMYK32) {
                    std::memcpy(out_row + static_cast<size_t>(x) * 4u, ink8, 4u);
                    continue;
                }
                const uint32_t k = info.has_adobe_app14 ? ink8[3] : (255u - ink8[3]);
                for (unsigned i = 0; i < 3u; ++i) {
                    const uint32_t cval = info.has_adobe_app14 ? ink8[i] : (255u - ink8[i]);
                    const uint8_t u8 = static_cast<uint8_t>((cval * k + 127u) / 255u);
                    rgb[i] = (P == 8u) ? u8 : static_cast<uint32_t>((uint64_t{u8} * max_val + 127u) / 255u);
                }
            }

            switch (dst.format) {
                case PixelFormat::RGB48: {
                    const uint16_t out16[3]{
                        scale_sample_to_u16(rgb[0], P),
                        scale_sample_to_u16(rgb[1], P),
                        scale_sample_to_u16(rgb[2], P)
                    };
                    std::memcpy(out_row + static_cast<size_t>(x) * 6u, out16, 6u);
                    break;
                }
                case PixelFormat::Gray16: {
                    const uint32_t luma = (num_comp == 1u) ? rgb[0]
                        : static_cast<uint32_t>((19595ULL * rgb[0] + 38470ULL * rgb[1] + 7471ULL * rgb[2] + 32768ULL) >> 16);
                    const uint16_t v16 = scale_sample_to_u16((std::min)(luma, max_val), P);
                    std::memcpy(out_row + static_cast<size_t>(x) * 2u, &v16, 2u);
                    break;
                }
                case PixelFormat::Gray8: {
                    const uint32_t luma = (num_comp == 1u) ? rgb[0]
                        : (info.color_space == ColorSpace::YCbCr ? s[0]
                           : static_cast<uint32_t>((19595ULL * rgb[0] + 38470ULL * rgb[1] + 7471ULL * rgb[2] + 32768ULL) >> 16));
                    out_row[x] = scale_sample_to_u8((std::min)(luma, max_val), P);
                    break;
                }
                case PixelFormat::RGB24: {
                    uint8_t* p = out_row + static_cast<size_t>(x) * 3u;
                    p[0] = scale_sample_to_u8(rgb[0], P);
                    p[1] = scale_sample_to_u8(rgb[1], P);
                    p[2] = scale_sample_to_u8(rgb[2], P);
                    break;
                }
                case PixelFormat::BGR24: {
                    uint8_t* p = out_row + static_cast<size_t>(x) * 3u;
                    p[0] = scale_sample_to_u8(rgb[2], P);
                    p[1] = scale_sample_to_u8(rgb[1], P);
                    p[2] = scale_sample_to_u8(rgb[0], P);
                    break;
                }
                case PixelFormat::RGBA32: {
                    uint8_t* p = out_row + static_cast<size_t>(x) * 4u;
                    p[0] = scale_sample_to_u8(rgb[0], P);
                    p[1] = scale_sample_to_u8(rgb[1], P);
                    p[2] = scale_sample_to_u8(rgb[2], P);
                    p[3] = 255u;
                    break;
                }
                case PixelFormat::BGRA32: {
                    uint8_t* p = out_row + static_cast<size_t>(x) * 4u;
                    p[0] = scale_sample_to_u8(rgb[2], P);
                    p[1] = scale_sample_to_u8(rgb[1], P);
                    p[2] = scale_sample_to_u8(rgb[0], P);
                    p[3] = 255u;
                    break;
                }
                case PixelFormat::CMYK32:
                case PixelFormat::PlanarYCbCr8:
                case PixelFormat::NV12:
                case PixelFormat::NV21:
                    break;
            }
        }
    }

    DecodeResult ok_res{};
    ok_res.code = ErrorCode::Ok;
    ok_res.warnings = warnings;
    ok_res.actual_backend = BackendId::Scalar;
    ok_res.output = {out_concealed ? OutputValidity::CompleteConcealedFrame : OutputValidity::CompleteFullFrame,
                     out_p.height, out_p.height};
    return ok_res;
}

} // namespace litejpeg
