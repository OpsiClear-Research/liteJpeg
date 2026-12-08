// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "core/parser.hpp"
#include "platform/compiler.hpp"
#include "core/tables.hpp"

#include <cstring>

namespace litejpeg {

namespace {

constexpr uint8_t kMarkerPrefix = 0xFF;
constexpr uint8_t kM_SOF0  = 0xC0;
constexpr uint8_t kM_SOF1  = 0xC1;
constexpr uint8_t kM_SOF2  = 0xC2;
constexpr uint8_t kM_SOF3  = 0xC3;
constexpr uint8_t kM_DHT   = 0xC4;
constexpr uint8_t kM_SOF9  = 0xC9;
constexpr uint8_t kM_SOF10 = 0xCA;
constexpr uint8_t kM_DAC   = 0xCC;
constexpr uint8_t kM_SOI   = 0xD8;
constexpr uint8_t kM_EOI   = 0xD9;
constexpr uint8_t kM_SOS   = 0xDA;
constexpr uint8_t kM_DQT   = 0xDB;
constexpr uint8_t kM_DNL   = 0xDC;
constexpr uint8_t kM_DRI   = 0xDD;
constexpr uint8_t kM_APP0  = 0xE0;
constexpr uint8_t kM_APP14 = 0xEE;
constexpr uint8_t kM_COM   = 0xFE;

inline bool is_rst_marker(uint8_t m) noexcept {
    return m >= 0xD0 && m <= 0xD7;
}

inline bool is_sof_supported(uint8_t m) noexcept {
    return m == kM_SOF0 || m == kM_SOF1 || m == kM_SOF2 || m == kM_SOF3 || m == kM_SOF9 || m == kM_SOF10;
}

inline bool is_sof_unsupported(uint8_t m) noexcept {
    // Hierarchical/differential processes (SOF5..7, SOF11, SOF13..15)
    return (m >= 0xC5 && m <= 0xC7) || m == 0xCB || (m >= 0xCD && m <= 0xCF);
}

inline DecodeResult make_err(ErrorCode code, uint64_t offset, uint8_t marker, uint32_t warnings) noexcept {
    DecodeResult r{};
    r.code = code;
    r.warnings = warnings;
    r.diag.byte_offset = offset;
    r.diag.marker = marker;
    return r;
}

DecodeResult validate_kraft_and_build_spec(const uint8_t bits[17], const uint8_t* vals,
                                           uint16_t num_syms, RawHuffSpec& out_spec,
                                           uint64_t err_offset, uint32_t warnings) noexcept {
    // ITU-T T.81 Annex C: canonical prefix code must leave >= 1 slot unallocated
    // so the all-ones bit pattern is reserved as a non-symbol padding guard.
    uint32_t slots = 1;
    uint32_t sum = 0;
    for (int len = 1; len <= 16; ++len) {
        slots <<= 1;
        sum += bits[len];
        if (bits[len] >= slots) {
            return make_err(ErrorCode::InvalidHuffmanTable, err_offset, kM_DHT, warnings);
        }
        slots -= bits[len];
    }
    if (sum != num_syms || sum > 256) {
        return make_err(ErrorCode::InvalidHuffmanTable, err_offset, kM_DHT, warnings);
    }
    out_spec.defined = true;
    out_spec.num_syms = num_syms;
    out_spec.bits[0] = 0;
    for (int len = 1; len <= 16; ++len) {
        out_spec.bits[len] = bits[len];
    }
    if (num_syms > 0) {
        std::memcpy(out_spec.huffval, vals, num_syms);
    }
    return DecodeResult{};
}

DecodeResult parse_dqt_segment(const uint8_t* seg, size_t seg_len, uint64_t seg_offset,
                               QuantTableData qtables[4], uint8_t known_precision,
                               uint32_t& warnings) noexcept {
    size_t pos = 0;
    while (pos < seg_len) {
        uint8_t pq_tq = seg[pos++];
        uint8_t pq = pq_tq >> 4;
        uint8_t tq = pq_tq & 0x0F;
        if (tq > 3) {
            return make_err(ErrorCode::InvalidQuantTable, seg_offset + pos, kM_DQT, warnings);
        }
        if (pq == 1 && known_precision != 12u) warnings |= static_cast<uint32_t>(WarningFlag::NonStandardDqt16Bit);
        if (pq > 1) {
            return make_err(ErrorCode::InvalidQuantTable, seg_offset + pos, kM_DQT, warnings);
        }
        if (seg_len - pos < 64u * (pq + 1u)) {
            return make_err(ErrorCode::TruncatedInput, seg_offset + pos, kM_DQT, warnings);
        }
        QuantTableData& qt = qtables[tq];
        qt.defined = true;
        qt.precision = pq;
        uint16_t max_v = 0;
        uint16_t max_ac = 0;
        for (size_t zz = 0; zz < 64; ++zz) {
            uint16_t val = pq ? detail::load_u16_be(seg + pos + 2 * zz) : seg[pos + zz];
            if (val == 0) {
                return make_err(ErrorCode::InvalidQuantTable, seg_offset + pos + zz, kM_DQT, warnings);
            }
            if (val > max_v) max_v = val;
            if (zz > 0 && val > max_ac) max_ac = val;
            qt.values[tables::ZIGZAG_TO_NATURAL[zz]] = val;
        }
        qt.max_val           = max_v;
        qt.safe_c_limit      = (max_v > 0 && max_v <= 16383u) ? static_cast<uint16_t>(16383u / max_v) : 0u;
        qt.dc_safe_limit     = (qt.values[0] > 0 && qt.values[0] <= 16383u) ? static_cast<uint16_t>(16383u / qt.values[0]) : 0u;
        qt.ac_i8_safe        = (qt.values[0] > 0 && qt.values[0] <= 16383u && max_ac <= 129u);
        qt.safe_c_limit_32k  = (max_v > 0 && max_v <= 32767u) ? static_cast<uint16_t>(32767u / max_v) : 0u;
        qt.dc_safe_limit_32k = (qt.values[0] > 0 && qt.values[0] <= 32767u) ? static_cast<uint16_t>(32767u / qt.values[0]) : 0u;
        qt.ac_i8_safe_32k    = (qt.values[0] > 0 && qt.values[0] <= 32767u && max_ac <= 258u);
        pos += 64u * (pq + 1u);
    }
    return DecodeResult{};
}

DecodeResult parse_dht_segment(const uint8_t* seg, size_t seg_len, uint64_t seg_offset,
                               RawHuffSpec dc_tables[4], RawHuffSpec ac_tables[4],
                               uint32_t warnings) noexcept {
    size_t pos = 0;
    while (pos < seg_len) {
        uint8_t tc_th = seg[pos++];
        uint8_t tc = tc_th >> 4;
        uint8_t th = tc_th & 0x0F;
        if (tc > 1 || th > 3) {
            return make_err(ErrorCode::InvalidHuffmanTable, seg_offset + pos, kM_DHT, warnings);
        }
        if (seg_len - pos < 16) {
            return make_err(ErrorCode::TruncatedInput, seg_offset + pos, kM_DHT, warnings);
        }
        uint8_t bits[17]{};
        uint32_t total_syms = 0;
        for (int len = 1; len <= 16; ++len) {
            bits[len] = seg[pos++];
            total_syms += bits[len];
        }
        if (total_syms > 256 || seg_len - pos < total_syms) {
            ErrorCode ec = (total_syms > 256) ? ErrorCode::InvalidHuffmanTable : ErrorCode::TruncatedInput;
            return make_err(ec, seg_offset + pos, kM_DHT, warnings);
        }
        RawHuffSpec& dst = (tc == 0) ? dc_tables[th] : ac_tables[th];
        DecodeResult kr = validate_kraft_and_build_spec(bits, seg + pos,
                                                        static_cast<uint16_t>(total_syms),
                                                        dst, seg_offset + pos, warnings);
        if (!kr.ok()) return kr;
        pos += total_syms;
    }
    return DecodeResult{};
}

DecodeResult parse_dac_segment(const uint8_t* seg, size_t seg_len, uint64_t seg_offset,
                               uint8_t dc_l[4], uint8_t dc_u[4], uint8_t ac_kx[4],
                               uint32_t warnings) noexcept {
    if (seg_len & 1u) {
        return make_err(ErrorCode::InvalidMarker, seg_offset, kM_DAC, warnings);
    }
    for (size_t pos = 0; pos < seg_len; pos += 2u) {
        const uint8_t tc_tb = seg[pos];
        const uint8_t tc = tc_tb >> 4;
        const uint8_t tb = tc_tb & 0x0Fu;
        const uint8_t cs = seg[pos + 1u];
        if (tc > 1u || tb > 3u) {
            return make_err(ErrorCode::InvalidHeader, seg_offset + pos, kM_DAC, warnings);
        }
        if (tc == 0u) {
            const uint8_t l_val = cs & 0x0Fu;
            const uint8_t u_val = cs >> 4;
            if (l_val > u_val) {
                return make_err(ErrorCode::InvalidHeader, seg_offset + pos + 1u, kM_DAC, warnings);
            }
            dc_l[tb] = l_val;
            dc_u[tb] = u_val;
        } else {
            if (cs < 1u || cs > 63u) {
                return make_err(ErrorCode::InvalidHeader, seg_offset + pos + 1u, kM_DAC, warnings);
            }
            ac_kx[tb] = cs;
        }
    }
    return DecodeResult{};
}

DecodeResult parse_sof_segment(const uint8_t* seg, size_t seg_len, uint64_t seg_offset,
                               uint8_t marker, const DecodeOptions& opt,
                               bool seen_jfif, ImageInfo& info, uint32_t& warnings) noexcept {
    if (seg_len < 6) {
        return make_err(ErrorCode::TruncatedInput, seg_offset, marker, warnings);
    }
    uint8_t precision = seg[0];
    uint16_t height   = detail::load_u16_be(seg + 1);
    uint16_t width    = detail::load_u16_be(seg + 3);
    uint8_t  num_comp = seg[5];

    const bool lossless = (marker == kM_SOF3);
    if (lossless) {
        if (precision < 2u || precision > 16u) {
            return make_err(ErrorCode::InvalidHeader, seg_offset, marker, warnings);
        }
        if (opt.scale != ScaleFactor::Scale1_1) {
            return make_err(ErrorCode::UnsupportedFeature, seg_offset, marker, warnings);
        }
    } else if (marker == kM_SOF0) {
        if (precision != 8u) {
            if (precision == 12u || precision == 16u) {
                return make_err(ErrorCode::UnsupportedFeature, seg_offset, marker, warnings);
            }
            return make_err(ErrorCode::InvalidHeader, seg_offset, marker, warnings);
        }
    } else {
        if (precision != 8u && precision != 12u) {
            if (precision == 16u) {
                return make_err(ErrorCode::UnsupportedFeature, seg_offset, marker, warnings);
            }
            return make_err(ErrorCode::InvalidHeader, seg_offset, marker, warnings);
        }
        if (precision == 12u) {
            // 16-bit DQT entries are standard for 12-bit DCT per ITU-T T.81 Table B.4.
            warnings &= ~static_cast<uint32_t>(WarningFlag::NonStandardDqt16Bit);
        }
    }
    if (width == 0) {
        return make_err(ErrorCode::InvalidHeader, seg_offset + 3, marker, warnings);
    }
    if (width > opt.limits.max_width || height > opt.limits.max_height) {
        return make_err(ErrorCode::LimitExceeded, seg_offset, marker, warnings);
    }
    uint64_t pixels = 0;
    if (!detail::checked_mul_u64(width, height, pixels) || pixels > opt.limits.max_pixels) {
        return make_err(ErrorCode::LimitExceeded, seg_offset, marker, warnings);
    }
    if (num_comp == 0 || num_comp > 4) {
        return make_err(ErrorCode::InvalidHeader, seg_offset + 5, marker, warnings);
    }
    if (num_comp != 1 && num_comp != 3 && num_comp != 4) {
        return make_err(ErrorCode::UnsupportedFeature, seg_offset + 5, marker, warnings);
    }
    if (seg_len != static_cast<size_t>(6 + num_comp * 3)) {
        return make_err(ErrorCode::InvalidHeader, seg_offset, marker, warnings);
    }

    info.width          = width;
    info.height         = height;
    info.precision      = precision;
    info.num_components = num_comp;
    info.is_progressive = (marker == kM_SOF2 || marker == kM_SOF10);
    info.is_baseline    = (marker == kM_SOF0);
    info.is_arithmetic  = (marker == kM_SOF9 || marker == kM_SOF10);
    info.is_lossless    = lossless;

    uint32_t scale_den = static_cast<uint32_t>(opt.scale);
    info.scaled_width  = detail::ceil_div_u32(width, scale_den);
    info.scaled_height = detail::ceil_div_u32(height, scale_den);

    uint8_t max_h = 1;
    uint8_t max_v = 1;
    for (uint8_t i = 0; i < num_comp; ++i) {
        const uint8_t* p = seg + 6 + static_cast<size_t>(i) * 3;
        uint8_t cid  = p[0];
        uint8_t hv   = p[1];
        uint8_t qid  = p[2];
        uint8_t hs   = hv >> 4;
        uint8_t vs   = hv & 0x0F;
        if (hs < 1 || hs > 4 || vs < 1 || vs > 4 || (lossless ? qid != 0u : qid > 3u)) {
            return make_err(ErrorCode::InvalidHeader, seg_offset + 6 + static_cast<size_t>(i) * 3,
                            marker, warnings);
        }
        for (uint8_t j = 0; j < i; ++j) {
            if (info.components[j].id == cid) {
                return make_err(ErrorCode::InvalidHeader, seg_offset + 6 + static_cast<size_t>(i) * 3,
                                marker, warnings);
            }
        }
        info.components[i].id        = cid;
        info.components[i].h_samp    = hs;
        info.components[i].v_samp    = vs;
        info.components[i].qtable_id = qid;
        if (hs > max_h) max_h = hs;
        if (vs > max_v) max_v = vs;
    }

    info.max_h_samp = max_h;
    info.max_v_samp = max_v;

    const uint32_t mcu_cols_inter = detail::ceil_div_u32(width, 8u * max_h);
    const uint32_t mcu_rows_inter = detail::ceil_div_u32(height, 8u * max_v);

    for (uint8_t i = 0; i < num_comp; ++i) {
        auto& c = info.components[i];
        uint64_t cw = (static_cast<uint64_t>(width) * c.h_samp + max_h - 1) / max_h;
        uint64_t ch = (static_cast<uint64_t>(height) * c.v_samp + max_v - 1) / max_v;
        c.comp_width   = static_cast<uint32_t>(cw);
        c.comp_height  = static_cast<uint32_t>(ch);
        c.blocks_h     = static_cast<uint16_t>(detail::ceil_div_u32(c.comp_width, 8u));
        c.blocks_v     = static_cast<uint16_t>(detail::ceil_div_u32(c.comp_height, 8u));
        c.mcu_blocks_h = static_cast<uint16_t>(mcu_cols_inter * c.h_samp);
        c.mcu_blocks_v = static_cast<uint16_t>(mcu_rows_inter * c.v_samp);
    }

    if (num_comp == 1) {
        info.color_space = ColorSpace::Grayscale;
    } else if (num_comp == 4) {
        info.color_space = info.has_adobe_app14 && info.adobe_transform == 2 ? ColorSpace::Ycck : ColorSpace::Cmyk;
    } else if (info.has_adobe_app14) {
        info.color_space = (info.adobe_transform == 0) ? ColorSpace::Rgb : ColorSpace::YCbCr;
    } else if (seen_jfif) {
        info.color_space = ColorSpace::YCbCr;
    } else if (lossless || (info.components[0].id == 'R' && info.components[1].id == 'G' && info.components[2].id == 'B')) {
        info.color_space = ColorSpace::Rgb;
    } else {
        info.color_space = ColorSpace::YCbCr;
    }

    return DecodeResult{};
}

// Read next marker byte after advancing past any 0xFF fill bytes.
// Sets out_marker and advances pos past the marker byte.
DecodeResult next_marker(std::span<const uint8_t> src, size_t& pos, const DecodeLimits& limits,
                         uint64_t& total_fill_bytes, uint8_t& out_marker, uint32_t& warnings) noexcept {
    if (pos >= src.size()) {
        return make_err(ErrorCode::TruncatedInput, pos, 0, warnings);
    }
    if (src[pos] != kMarkerPrefix) {
        return make_err(ErrorCode::InvalidMarker, pos, 0, warnings);
    }
    ++pos;
    uint64_t extra_fills = 0;
    while (pos < src.size() && src[pos] == kMarkerPrefix) {
        ++pos;
        ++extra_fills;
        ++total_fill_bytes;
        if (total_fill_bytes > limits.max_fill_bytes) {
            return make_err(ErrorCode::LimitExceeded, pos, kMarkerPrefix, warnings);
        }
    }
    if (extra_fills > 0) {
        warnings |= static_cast<uint32_t>(WarningFlag::ExtraFillBytes);
    }
    if (pos >= src.size()) {
        return make_err(ErrorCode::TruncatedInput, pos, 0, warnings);
    }
    out_marker = src[pos++];
    return DecodeResult{};
}

void install_annex_k_defaults(RawHuffSpec dc_tables[4], RawHuffSpec ac_tables[4], uint8_t table_id,
                              bool is_ac, uint32_t& warnings) noexcept {
    const uint8_t* bits = nullptr;
    const uint8_t* vals = nullptr;
    uint16_t num_syms = 0;
    if (!is_ac) {
        if (table_id == 0) {
            bits = tables::STD_DC_LUMA_BITS;
            vals = tables::STD_DC_LUMA_VALS;
            num_syms = 12;
        } else {
            bits = tables::STD_DC_CHROMA_BITS;
            vals = tables::STD_DC_CHROMA_VALS;
            num_syms = 12;
        }
        RawHuffSpec& dst = dc_tables[table_id];
        if (!dst.defined) {
            validate_kraft_and_build_spec(bits, vals, num_syms, dst, 0, warnings);
            warnings |= static_cast<uint32_t>(WarningFlag::MissingDhtAnnexK);
        }
    } else {
        if (table_id == 0) {
            bits = tables::STD_AC_LUMA_BITS;
            vals = tables::STD_AC_LUMA_VALS;
            num_syms = 162;
        } else {
            bits = tables::STD_AC_CHROMA_BITS;
            vals = tables::STD_AC_CHROMA_VALS;
            num_syms = 162;
        }
        RawHuffSpec& dst = ac_tables[table_id];
        if (!dst.defined) {
            validate_kraft_and_build_spec(bits, vals, num_syms, dst, 0, warnings);
            warnings |= static_cast<uint32_t>(WarningFlag::MissingDhtAnnexK);
        }
    }
}

// Scan entropy segment forward to locate the terminating non-RST marker (or EOF).
// Inside entropy-coded data, 0xFF 0x00 is byte-stuffing; 0xFF 0xD0..0xD7 are RST markers;
// 0xFF 0xFF... followed by non-zero non-RST marker ends the entropy segment.
void locate_entropy_end(std::span<const uint8_t> src, size_t start,
                        size_t& out_end, bool& out_ended_by_marker,
                        uint8_t& out_marker, size_t& out_next_pos) noexcept {
    size_t pos = start;
    const size_t n = src.size();
    while (pos < n) {
        const void* found = std::memchr(src.data() + pos, kMarkerPrefix, n - pos);
        if (!found) {
            pos = n;
            break;
        }
        size_t ff_pos = static_cast<size_t>(static_cast<const uint8_t*>(found) - src.data());
        if (ff_pos + 1 >= n) {
            // Trailing 0xFF at EOF: entropy segment terminates at EOF
            pos = n;
            break;
        }
        uint8_t next = src[ff_pos + 1];
        if (next == 0x00) {
            pos = ff_pos + 2;
            continue;
        }
        // Handle fill 0xFFs
        size_t m_pos = ff_pos + 1;
        while (m_pos < n && src[m_pos] == kMarkerPrefix) {
            ++m_pos;
        }
        if (m_pos >= n) {
            pos = n;
            break;
        }
        uint8_t m = src[m_pos];
        if (m == 0x00) {
            // 0xFF fill followed by 0x00 is unusual, stop or continue; treat ff_pos as boundary
            out_end = ff_pos;
            out_ended_by_marker = false;
            out_marker = 0;
            out_next_pos = n;
            return;
        }
        if (is_rst_marker(m)) {
            pos = m_pos + 1;
            continue;
        }
        out_end = ff_pos;
        out_ended_by_marker = true;
        out_marker = m;
        out_next_pos = m_pos + 1;
        return;
    }
    out_end = pos;
    out_ended_by_marker = false;
    out_marker = 0;
    out_next_pos = n;
}

DecodeResult resolve_height(std::span<const uint8_t> src, size_t entropy, ImageInfo& info,
                            const DecodeOptions& opt, uint32_t warnings) noexcept {
    size_t end{}, pos{};
    bool terminated{};
    uint8_t marker{};
    locate_entropy_end(src, entropy, end, terminated, marker, pos);
    if (!terminated) return make_err(ErrorCode::TruncatedInput, end, marker, warnings);
    if (marker != kM_DNL) return make_err(ErrorCode::InvalidHeader, end, marker, warnings);
    if (src.size() - pos < 2) return make_err(ErrorCode::TruncatedInput, pos, marker, warnings);
    if (detail::load_u16_be(src.data() + pos) != 4) return make_err(ErrorCode::InvalidHeader, pos, marker, warnings);
    if (src.size() - pos < 4) return make_err(ErrorCode::TruncatedInput, pos, marker, warnings);
    info.height = detail::load_u16_be(src.data() + pos + 2);
    if (!info.height) return make_err(ErrorCode::InvalidHeader, pos, marker, warnings);
    if (info.height > opt.limits.max_height || uint64_t{info.height} * info.width > opt.limits.max_pixels)
        return make_err(ErrorCode::LimitExceeded, pos, marker, warnings);
    info.scaled_height = detail::ceil_div_u32(info.height, static_cast<uint32_t>(opt.scale));
    const auto rows = detail::ceil_div_u32(info.height, 8u * info.max_v_samp);
    for (uint8_t c = 0; c < info.num_components; ++c) {
        auto& comp = info.components[c];
        comp.comp_height = detail::ceil_div_u32(info.height * comp.v_samp, info.max_v_samp);
        comp.blocks_v = static_cast<uint16_t>(detail::ceil_div_u32(comp.comp_height, 8));
        comp.mcu_blocks_v = static_cast<uint16_t>(rows * comp.v_samp);
    }
    return {};
}

DecodeResult check_scan(const uint8_t* seg, size_t len, const ImageInfo& info,
                        ErrorPolicy policy, uint64_t offset, uint32_t warnings) noexcept {
    if (!len || !seg[0] || seg[0] > info.num_components || len != 4u + 2u * seg[0])
        return make_err(ErrorCode::InvalidHeader, offset, kM_SOS, warnings);
    const auto ss = seg[len - 3], se = seg[len - 2], bits = seg[len - 1];
    const int ah = bits >> 4, al = bits & 15;
    if (info.is_lossless) {
        if (ss < 1 || ss > 7 || se != 0 || ah != 0 || al >= info.precision)
            return make_err(ErrorCode::InvalidHeader, offset, kM_SOS, warnings);
        for (unsigned i = 0; i < seg[0]; ++i) {
            const auto sel = seg[2 + i * 2];
            if ((sel >> 4) > 3 || (policy == ErrorPolicy::Strict && (sel & 15) != 0))
                return make_err(ErrorCode::InvalidHuffmanTable, offset, kM_SOS, warnings);
        }
        return {};
    }
    if (info.is_progressive) {
        if (ah > 13 || al > 13 || (ah && ah != al + 1) ||
            (ss == 0 ? se != 0 : (seg[0] != 1 || se < ss || se > 63)))
            return make_err(ErrorCode::InvalidHeader, offset, kM_SOS, warnings);
        for (unsigned i = 0; i < seg[0]; ++i) {
            const auto sel = seg[2 + i * 2];
            if ((ss ? (sel & 15) : (sel >> 4)) > 3)
                return make_err(ErrorCode::InvalidHuffmanTable, offset, kM_SOS, warnings);
        }
        return {};
    }
    if (ss != 0 || se != 63 || ah != 0 || al != 0)
        return make_err(ErrorCode::UnsupportedFeature, offset, kM_SOS, warnings);
    for (unsigned i = 0; i < seg[0]; ++i) {
        const auto sel = seg[2 + i * 2];
        if ((sel >> 4) > 3 || (sel & 15) > 3)
            return make_err(ErrorCode::InvalidHuffmanTable, offset, kM_SOS, warnings);
    }
    return {};
}

ExifInfo read_exif(std::span<const uint8_t> payload) noexcept {
    ExifInfo result{};
    if (payload.size() < 6 || std::memcmp(payload.data(), "Exif\0\0", 6)) return result;
    result.present = true;
    const auto tiff = payload.subspan(6);
    if (tiff.size() < 8 || (tiff[0] != 'M' && tiff[0] != 'I') || tiff[1] != tiff[0]) return result;
    result.big_endian = tiff[0] == 'M';
    auto word = [&](size_t at) -> uint32_t {
        return result.big_endian ? detail::load_u16_be(tiff.data() + at) :
                                   tiff[at] + 256u * tiff[at + 1];
    };
    auto dword = [&](size_t at) {
        return result.big_endian ? (word(at) << 16) + word(at + 2) : (word(at + 2) << 16) + word(at);
    };
    if (word(2) != 42) return result;
    size_t at = dword(4);
    if (at < 8 || at > tiff.size() - 2) return result;
    const auto count = word(at);
    at += 2;
    if (count > (tiff.size() - at) / 12) return result;
    for (uint32_t i = 0; i < count; ++i, at += 12) {
        if (word(at) == 0x112 && word(at + 2) == 3 && dword(at + 4) == 1) {
            const auto orientation = word(at + 8);
            if (orientation >= 1 && orientation <= 8) result.orientation = static_cast<uint8_t>(orientation);
            break;
        }
    }
    return result;
}

bool invalid_region(const ImageInfo& info, const DecodeOptions& opt) noexcept {
    const auto& r = opt.region;
    return (r.x || r.y || r.width || r.height) && compute_output_layout(info, opt).num_planes == 0;
}

bool is_valid_scale_factor(ScaleFactor scale) noexcept {
    const uint32_t d = static_cast<uint32_t>(scale);
    return d == 1u || d == 2u || d == 4u || d == 8u;
}

} // namespace

DecodeResult probe_jpeg_header(std::span<const uint8_t> src, const DecodeOptions& opt,
                               ImageInfo& out_info) noexcept {
    out_info = ImageInfo{};
    if (!is_valid_scale_factor(opt.scale)) {
        return make_err(ErrorCode::InvalidArgument, 0, 0, 0);
    }
    if (opt.idct != IdctMode::IFast && opt.idct != IdctMode::ISlow) {
        return make_err(ErrorCode::InvalidArgument, 0, 0, 0);
    }
    if (src.size() < 2) {
        return make_err(ErrorCode::TruncatedInput, 0, 0, 0);
    }
    if (src[0] != kMarkerPrefix || src[1] != kM_SOI) {
        return make_err(ErrorCode::InvalidHeader, 0, 0, 0);
    }

    size_t pos = 2;
    uint32_t warnings = 0;
    uint64_t total_meta_bytes = 0;
    uint64_t total_fill_bytes = 0;
    QuantTableData quant[4]{};
    uint8_t arith_dc_l[4]{0u, 0u, 0u, 0u};
    uint8_t arith_dc_u[4]{1u, 1u, 1u, 1u};
    uint8_t arith_ac_kx[4]{5u, 5u, 5u, 5u};
    bool seen_sof = false;
    bool seen_jfif = false;
    bool seen_eoi = false;

    while (pos < src.size()) {
        uint8_t marker = 0;
        DecodeResult mr = next_marker(src, pos, opt.limits, total_fill_bytes, marker, warnings);
        if (!mr.ok()) return mr;

        if (marker == kM_EOI) {
            seen_eoi = true;
            break;
        }
        if (marker == 0x00) {
            return make_err(ErrorCode::InvalidMarker, pos - 1, marker, warnings);
        }
        if (marker == 0x01 || is_rst_marker(marker)) {
            // TEM or standalone RST outside scan
            continue;
        }
        if (pos + 2 > src.size()) {
            return make_err(ErrorCode::TruncatedInput, pos, marker, warnings);
        }
        uint16_t len = detail::load_u16_be(src.data() + pos);
        if (len < 2) {
            return make_err(ErrorCode::InvalidMarker, pos, marker, warnings);
        }
        if (pos + len > src.size()) {
            return make_err(ErrorCode::TruncatedInput, pos, marker, warnings);
        }
        const uint8_t* seg = src.data() + pos + 2;
        const size_t seg_len = len - 2;
        const uint64_t seg_offset = pos + 2;
        pos += len;

        if ((marker >= kM_APP0 && marker <= 0xEF) || marker == kM_COM) {
            total_meta_bytes += seg_len;
            if (total_meta_bytes > opt.limits.max_metadata_bytes) {
                return make_err(ErrorCode::LimitExceeded, seg_offset, marker, warnings);
            }
            if (marker == kM_APP0 && seg_len >= 5 && std::memcmp(seg, "JFIF\0", 5) == 0) {
                seen_jfif = true;
            } else if (marker == kM_APP14 && seg_len >= 12 && std::memcmp(seg, "Adobe", 5) == 0) {
                out_info.has_adobe_app14 = true;
                out_info.adobe_transform = seg[11];
                if (out_info.num_components == 4)
                    out_info.color_space = seg[11] == 2 ? ColorSpace::Ycck : ColorSpace::Cmyk;
            } else if (marker == 0xe1) {
                const auto exif = read_exif({seg, seg_len});
                if (exif.present) out_info.exif_orientation = exif.orientation;
            }
        } else if (marker == kM_DQT) {
            const auto qr = parse_dqt_segment(seg, seg_len, seg_offset, quant,
                                              seen_sof ? out_info.precision : 0u, warnings);
            if (!qr.ok()) return qr;
        } else if (marker == kM_DAC) {
            const auto ar = parse_dac_segment(seg, seg_len, seg_offset,
                                              arith_dc_l, arith_dc_u, arith_ac_kx, warnings);
            if (!ar.ok()) return ar;
        } else if (marker == kM_DNL) {
            return make_err(ErrorCode::InvalidHeader, pos, marker, warnings);
        } else if (marker == kM_DRI) {
            if (seg_len != 2) {
                return make_err(ErrorCode::InvalidMarker, seg_offset, marker, warnings);
            }
            out_info.restart_interval = detail::load_u16_be(seg);
        } else if (is_sof_supported(marker)) {
            if (seen_sof) {
                return make_err(ErrorCode::InvalidHeader, seg_offset, marker, warnings);
            }
            DecodeResult sr = parse_sof_segment(seg, seg_len, seg_offset, marker, opt, seen_jfif,
                                                out_info, warnings);
            if (!sr.ok()) return sr;
            seen_sof = true;
        } else if (is_sof_unsupported(marker)) {
            return make_err(ErrorCode::UnsupportedFeature, seg_offset, marker, warnings);
        } else if (marker == kM_SOS) {
            if (!seen_sof) {
                return make_err(ErrorCode::InvalidHeader, seg_offset, marker, warnings);
            }
            auto valid = check_scan(seg, seg_len, out_info, opt.error_policy, seg_offset, warnings);
            if (!valid.ok()) return valid;
            if (out_info.is_baseline && opt.error_policy == ErrorPolicy::Strict) {
                for (unsigned i = 0; i < seg[0]; ++i) {
                    for (uint8_t c = 0; c < out_info.num_components; ++c) {
                        const auto& comp = out_info.components[c];
                        if (seg[1 + 2 * i] == comp.id && quant[comp.qtable_id].precision)
                            return make_err(ErrorCode::InvalidQuantTable, pos, marker, warnings);
                    }
                }
            }
            if (!out_info.height) {
                valid = resolve_height(src, pos, out_info, opt, warnings);
                if (!valid.ok()) return valid;
                uint64_t visits = 0;
                for (unsigned i = 0; i < seg[0]; ++i) {
                    for (uint8_t c = 0; c < out_info.num_components; ++c) {
                        const auto& comp = out_info.components[c];
                        if (comp.id == seg[1 + 2 * i]) {
                            if (out_info.is_lossless) {
                                const uint64_t samples = seg[0] == 1
                                    ? uint64_t{comp.comp_width} * comp.comp_height
                                    : uint64_t{detail::ceil_div_u32(out_info.width, out_info.max_h_samp)} * comp.h_samp *
                                      detail::ceil_div_u32(out_info.height, out_info.max_v_samp) * comp.v_samp;
                                visits += layout_detail::ceil_div(samples, 64u);
                            } else {
                                visits += seg[0] == 1
                                    ? uint64_t{comp.blocks_h} * comp.blocks_v
                                    : uint64_t{comp.mcu_blocks_h} * comp.mcu_blocks_v;
                            }
                        }
                    }
                }
                if (visits > opt.limits.max_block_visits) return make_err(ErrorCode::LimitExceeded, pos, marker, warnings);
            }
            if (invalid_region(out_info, opt)) return make_err(ErrorCode::InvalidArgument, pos, marker, warnings);
            out_info.scan_count = 1;
            DecodeResult r{};
            r.code = ErrorCode::Ok;
            r.warnings = warnings;
            return r;
        }
    }

    if (!seen_sof || !out_info.height) {
        return make_err(seen_eoi ? ErrorCode::InvalidHeader : ErrorCode::TruncatedInput,
                        pos, 0, warnings);
    }
    if (invalid_region(out_info, opt)) return make_err(ErrorCode::InvalidArgument, pos, 0, warnings);
    DecodeResult r{};
    r.code = ErrorCode::Ok;
    r.warnings = warnings;
    return r;
}

DecodeResult inspect_markers(std::span<const uint8_t> src, const DecodeOptions& opt,
                             MetadataSummary* summary, std::span<uint8_t> icc,
                             MarkerCallback callback, void* context) noexcept {
    if (src.size() < 2) return {ErrorCode::TruncatedInput};
    if (src[0] != 0xff || src[1] != kM_SOI) return {ErrorCode::InvalidHeader};
    MetadataSummary meta{};
    std::span<const uint8_t> chunks[256]{};
    uint64_t fills = 0, metadata_bytes = 0;
    uint32_t warnings = 0;
    size_t pos = 2;
    for (;;) {
        uint8_t marker{};
        const auto mr = next_marker(src, pos, opt.limits, fills, marker, warnings);
        if (!mr.ok()) return mr;
        if (marker == kM_EOI) break;
        if (marker == 1 || is_rst_marker(marker)) continue;
        if (marker == 0 || marker == kM_SOI) return make_err(ErrorCode::InvalidMarker, pos, marker, warnings);
        if (src.size() - pos < 2) return make_err(ErrorCode::TruncatedInput, pos, marker, warnings);
        const auto length = detail::load_u16_be(src.data() + pos);
        if (length < 2) return make_err(ErrorCode::InvalidMarker, pos, marker, warnings);
        if (length > src.size() - pos) return make_err(ErrorCode::TruncatedInput, pos, marker, warnings);
        const auto payload = src.subspan(pos + 2, length - 2u);
        pos += length;
        if (marker == kM_SOS) {
            size_t end{}, next{};
            bool terminated{};
            locate_entropy_end(src, pos, end, terminated, marker, next);
            if (!terminated) return make_err(ErrorCode::TruncatedInput, end, marker, warnings);
            pos = end;
            continue;
        }
        if ((marker < kM_APP0 || marker > 0xef) && marker != kM_COM) continue;
        metadata_bytes += payload.size();
        if (metadata_bytes > opt.limits.max_metadata_bytes) return make_err(ErrorCode::LimitExceeded, pos, marker, warnings);
        if (callback && !callback(context, marker, payload)) return {ErrorCode::Ok, warnings};
        if (!summary) continue;
        auto starts = [&](const char* name, size_t n) {
            return payload.size() >= n && !std::memcmp(payload.data(), name, n);
        };
        constexpr char xmp[] = "http://ns.adobe.com/xap/1.0/";
        if (marker == kM_APP0 && starts("JFIF", 5)) meta.has_jfif = true;
        if (marker == kM_APP14 && starts("Adobe", 5) && payload.size() >= 12) {
            meta.has_adobe_app14 = true;
            meta.adobe_transform = payload[11];
        }
        if (marker == 0xe1 && starts("Exif\0", 6)) meta.exif = read_exif(payload);
        if (marker == 0xe1 && starts(xmp, sizeof(xmp))) {
            meta.has_xmp = true;
            const auto count = static_cast<uint32_t>(payload.size() - sizeof(xmp));
            if (UINT32_MAX - meta.xmp_bytes < count) return {ErrorCode::LimitExceeded};
            meta.xmp_bytes += count;
        }
        if (marker == kM_COM) {
            meta.has_comment = true;
            if (UINT32_MAX - meta.comment_bytes < payload.size()) return {ErrorCode::LimitExceeded};
            meta.comment_bytes += static_cast<uint32_t>(payload.size());
        }
        if (marker == 0xe2 && starts("ICC_PROFILE", 12)) {
            if (payload.size() < 14) return {ErrorCode::InvalidHeader};
            const auto index = payload[12], count = payload[13];
            if (!index || index > count || chunks[index].data() ||
                (meta.has_icc_profile && meta.icc_chunk_count != count)) return {ErrorCode::InvalidHeader};
            chunks[index] = payload.subspan(14);
            meta.has_icc_profile = true;
            meta.icc_chunk_count = count;
            meta.icc_profile_bytes += static_cast<uint32_t>(payload.size() - 14);
        }
    }
    for (unsigned i = 1; i <= meta.icc_chunk_count; ++i)
        if (!chunks[i].data()) return {ErrorCode::InvalidHeader};
    if (summary) *summary = meta;
    if (!icc.empty()) {
        if (icc.size() < meta.icc_profile_bytes) return {ErrorCode::OutputBufferTooSmall, warnings};
        for (unsigned i = 1; i <= meta.icc_chunk_count; ++i) {
            std::memcpy(icc.data(), chunks[i].data(), chunks[i].size());
            icc = icc.subspan(chunks[i].size());
        }
    }
    return {ErrorCode::Ok, warnings};
}

uint32_t count_jpeg_scans(std::span<const uint8_t> src, uint32_t max_scans) noexcept {
    if (src.size() < 2 || src[0] != kMarkerPrefix || src[1] != kM_SOI) return 1;
    size_t pos = 2;
    uint32_t scans = 0;
    while (pos + 1 < src.size()) {
        if (src[pos] != kMarkerPrefix) {
            ++pos;
            continue;
        }
        while (pos < src.size() && src[pos] == kMarkerPrefix) ++pos;
        if (pos >= src.size()) break;
        uint8_t m = src[pos++];
        if (m == 0x00 || m == 0x01 || is_rst_marker(m)) continue;
        if (m == kM_EOI) break;
        if (pos + 2 > src.size()) break;
        uint16_t len = detail::load_u16_be(src.data() + pos);
        if (len < 2 || pos + len > src.size()) break;
        pos += len;
        if (m == kM_SOS) {
            ++scans;
            if (scans >= max_scans) break;
            size_t end = pos;
            bool ended = false;
            uint8_t term = 0;
            size_t next_pos = pos;
            locate_entropy_end(src, pos, end, ended, term, next_pos);
            if (!ended) break;
            if (term == kM_EOI) break;
            pos = end; // point right at the 0xFF of the terminating marker
        }
    }
    return scans > 0 ? scans : 1u;
}

namespace {

DecodeResult parse_jpeg_marker_loop(std::span<const uint8_t> src, const DecodeOptions& opt,
                                    LeasedArena& arena, ParsedFrame& out_frame,
                                    size_t pos, uint64_t total_meta_bytes, uint64_t total_fill_bytes,
                                    bool seen_sof, bool seen_jfif, bool seen_eoi,
                                    bool expect_dnl, uint8_t seen_comp_mask,
                                    uint8_t pending_marker, bool has_pending_marker,
                                    bool stop_at_first_scan, size_t& out_entropy_start,
                                    FirstScanParseState* out_state) noexcept {
    uint32_t& warnings = out_frame.warnings;

    while (has_pending_marker || pos < src.size()) {
        uint8_t marker = 0;
        if (has_pending_marker) {
            marker = pending_marker;
            has_pending_marker = false;
        } else {
            DecodeResult mr = next_marker(src, pos, opt.limits, total_fill_bytes, marker, warnings);
            if (!mr.ok()) {
                // In Permissive mode, if we already have at least one valid scan and hit EOF/garbage after last scan
                if (opt.error_policy == ErrorPolicy::Permissive && out_frame.info.scan_count > 0) {
                    warnings |= static_cast<uint32_t>(WarningFlag::MissingEoi);
                    break;
                }
                return mr;
            }
        }

        if (marker == kM_EOI) {
            seen_eoi = true;
            if (pos < src.size()) {
                warnings |= static_cast<uint32_t>(WarningFlag::TrailingGarbage);
            }
            break;
        }
        if (marker == 0x00) {
            return make_err(ErrorCode::InvalidMarker, pos - 1, marker, warnings);
        }
        if (marker == 0x01 || is_rst_marker(marker)) {
            continue;
        }
        if (pos + 2 > src.size()) {
            return make_err(ErrorCode::TruncatedInput, pos, marker, warnings);
        }
        uint16_t len = detail::load_u16_be(src.data() + pos);
        if (len < 2) {
            return make_err(ErrorCode::InvalidMarker, pos, marker, warnings);
        }
        if (pos + len > src.size()) {
            return make_err(ErrorCode::TruncatedInput, pos, marker, warnings);
        }
        const uint8_t* seg = src.data() + pos + 2;
        const size_t seg_len = len - 2;
        const uint64_t seg_offset = pos + 2;
        pos += len;

        if ((marker >= kM_APP0 && marker <= 0xEF) || marker == kM_COM) {
            total_meta_bytes += seg_len;
            if (total_meta_bytes > opt.limits.max_metadata_bytes) {
                return make_err(ErrorCode::LimitExceeded, seg_offset, marker, warnings);
            }
            if (marker == kM_APP0 && seg_len >= 5 && std::memcmp(seg, "JFIF\0", 5) == 0) {
                seen_jfif = true;
            } else if (marker == kM_APP14 && seg_len >= 12 && std::memcmp(seg, "Adobe", 5) == 0) {
                out_frame.info.has_adobe_app14 = true;
                out_frame.info.adobe_transform = seg[11];
                if (out_frame.info.num_components == 4)
                    out_frame.info.color_space = seg[11] == 2 ? ColorSpace::Ycck : ColorSpace::Cmyk;
            } else if (marker == 0xe1) {
                const auto exif = read_exif({seg, seg_len});
                if (exif.present) out_frame.info.exif_orientation = exif.orientation;
            }
        } else if (marker == kM_DQT) {
            DecodeResult qr = parse_dqt_segment(seg, seg_len, seg_offset,
                                                out_frame.active_q,
                                                seen_sof ? out_frame.info.precision : 0u, warnings);
            if (!qr.ok()) return qr;
        } else if (marker == kM_DHT) {
            DecodeResult hr = parse_dht_segment(seg, seg_len, seg_offset,
                                                out_frame.active_dc, out_frame.active_ac, warnings);
            if (!hr.ok()) return hr;
        } else if (marker == kM_DAC) {
            DecodeResult ar = parse_dac_segment(seg, seg_len, seg_offset,
                                                out_frame.active_arith_dc_l,
                                                out_frame.active_arith_dc_u,
                                                out_frame.active_arith_ac_kx, warnings);
            if (!ar.ok()) return ar;
        } else if (marker == kM_DRI) {
            if (seg_len != 2) {
                return make_err(ErrorCode::InvalidMarker, seg_offset, marker, warnings);
            }
            out_frame.info.restart_interval = detail::load_u16_be(seg);
        } else if (is_sof_supported(marker)) {
            if (seen_sof) {
                return make_err(ErrorCode::InvalidHeader, seg_offset, marker, warnings);
            }
            DecodeResult sr = parse_sof_segment(seg, seg_len, seg_offset, marker, opt, seen_jfif,
                                                out_frame.info, warnings);
            if (!sr.ok()) return sr;
            seen_sof = true;
        } else if (is_sof_unsupported(marker)) {
            return make_err(ErrorCode::UnsupportedFeature, seg_offset, marker, warnings);
        } else if (marker == kM_DNL) {
            if (!expect_dnl) return make_err(ErrorCode::InvalidHeader, seg_offset, marker, warnings);
            expect_dnl = false;
        } else if (marker == kM_SOS) {
            if (!seen_sof) {
                return make_err(ErrorCode::InvalidHeader, seg_offset, marker, warnings);
            }
            if (out_frame.info.scan_count >= opt.limits.max_scans || out_frame.info.scan_count == UINT16_MAX) {
                return make_err(ErrorCode::LimitExceeded, seg_offset, marker, warnings);
            }
            if (seg_len < 1) {
                return make_err(ErrorCode::TruncatedInput, seg_offset, marker, warnings);
            }
            uint8_t ns = seg[0];
            if (ns == 0 || ns > out_frame.info.num_components || seg_len != static_cast<size_t>(4 + 2 * ns)) {
                return make_err(ErrorCode::InvalidHeader, seg_offset, marker, warnings);
            }

            auto valid = check_scan(seg, seg_len, out_frame.info, opt.error_policy, seg_offset, warnings);
            if (!valid.ok()) return valid;
            if (!out_frame.info.height) {
                valid = resolve_height(src, pos, out_frame.info, opt, warnings);
                if (!valid.ok()) return valid;
                expect_dnl = true;
                out_frame.deferred_height = true;
            }
            if (invalid_region(out_frame.info, opt)) return make_err(ErrorCode::InvalidArgument, pos, marker, warnings);
            ScanDescription* scan = arena.alloc_array<ScanDescription>(1, alignof(ScanDescription));
            if (!scan) {
                ErrorCode ec = arena.is_external_lease() ? ErrorCode::InsufficientScratch : ErrorCode::OutOfMemory;
                return make_err(ec, seg_offset, marker, warnings);
            }
            *scan = ScanDescription{};
            scan->scan_index       = out_frame.info.scan_count;
            scan->num_components   = ns;
            scan->is_interleaved   = (ns > 1);
            scan->restart_interval = out_frame.info.restart_interval;

            scan->ss = seg[1 + 2 * ns];
            scan->se = seg[2 + 2 * ns];
            scan->ah = seg[3 + 2 * ns] >> 4;
            scan->al = seg[3 + 2 * ns] & 0x0F;

            const bool lossless = out_frame.info.is_lossless;
            const bool arithmetic = out_frame.info.is_arithmetic;
            const bool progressive = out_frame.info.is_progressive;
            const bool need_dc = !arithmetic && (lossless || !progressive || (!scan->ss && !scan->ah));
            const bool need_ac = !arithmetic && !lossless && (!progressive || scan->ss != 0);
            if (!progressive && !lossless && (scan->ss || scan->se != 63 || scan->ah || scan->al))
                return make_err(ErrorCode::UnsupportedFeature, seg_offset, marker, warnings);

            for (size_t t = 0; t < 4u; ++t) {
                scan->arith_dc_l[t] = out_frame.active_arith_dc_l[t];
                scan->arith_dc_u[t] = out_frame.active_arith_dc_u[t];
                scan->arith_ac_kx[t] = out_frame.active_arith_ac_kx[t];
            }

            uint8_t total_mcu_blocks = 0;
            const uint8_t max_huff_id = out_frame.info.is_baseline ? 1u : 3u;
            int8_t last_ci = -1;
            for (uint8_t s = 0; s < ns; ++s) {
                uint8_t cid   = seg[1 + 2 * s];
                uint8_t td_ta = seg[2 + 2 * s];
                uint8_t td    = td_ta >> 4;
                uint8_t ta    = td_ta & 0x0F;
                if (progressive && scan->ss) td = 0;
                if ((progressive && !scan->ss) || lossless) ta = 0;
                if (arithmetic && !progressive) {
                    td = td_ta >> 4;
                    ta = td_ta & 0x0F;
                }
                if (td > max_huff_id || ta > max_huff_id) {
                    return make_err(ErrorCode::InvalidHuffmanTable, seg_offset + 2 + 2 * s, marker, warnings);
                }

                // Find component in frame
                int8_t found_ci = -1;
                for (uint8_t ci = 0; ci < out_frame.info.num_components; ++ci) {
                    if (out_frame.info.components[ci].id == cid) {
                        found_ci = static_cast<int8_t>(ci);
                        break;
                    }
                }
                if (found_ci < 0 || found_ci <= last_ci) {
                    return make_err(ErrorCode::InvalidHeader, seg_offset + 1 + 2 * s, marker, warnings);
                }
                last_ci = found_ci;

                uint8_t ci = static_cast<uint8_t>(found_ci);
                seen_comp_mask |= static_cast<uint8_t>(1u << ci);
                scan->comps[s].comp_index  = ci;
                scan->comps[s].dc_table_id = td;
                scan->comps[s].ac_table_id = ta;

                // Latch quantization table for DCT processes on first scan appearance
                if (!lossless) {
                    uint8_t qid = out_frame.info.components[ci].qtable_id;
                    if (!out_frame.comp_q_latched[ci]) {
                        if (!out_frame.active_q[qid].defined || (out_frame.info.is_baseline &&
                            opt.error_policy == ErrorPolicy::Strict && out_frame.active_q[qid].precision)) {
                            return make_err(ErrorCode::InvalidQuantTable, seg_offset, marker, warnings);
                        }
                        out_frame.comp_latched_q[ci] = out_frame.active_q[qid];
                        out_frame.comp_q_latched[ci] = true;
                    }
                }

                // Validate or install Huffman tables when Huffman entropy coding is active
                if (need_dc && !out_frame.active_dc[td].defined) {
                    if (!lossless && opt.allow_annex_k_default_dht) {
                        install_annex_k_defaults(out_frame.active_dc, out_frame.active_ac, td, false, warnings);
                    } else {
                        return make_err(ErrorCode::InvalidHuffmanTable, seg_offset, marker, warnings);
                    }
                }
                if (need_ac && !out_frame.active_ac[ta].defined) {
                    if (opt.allow_annex_k_default_dht) {
                        install_annex_k_defaults(out_frame.active_dc, out_frame.active_ac, ta, true, warnings);
                    } else {
                        return make_err(ErrorCode::InvalidHuffmanTable, seg_offset, marker, warnings);
                    }
                }
                if ((need_dc && !out_frame.active_dc[td].num_syms) || (need_ac && !out_frame.active_ac[ta].num_syms)) {
                    return make_err(ErrorCode::InvalidHuffmanTable, seg_offset, marker, warnings);
                }
                if (need_dc) scan->dc_specs[td] = out_frame.active_dc[td];
                if (need_ac) scan->ac_specs[ta] = out_frame.active_ac[ta];

                if (ns == 1) {
                    scan->mcu_schedule[0] = ScanBlockStep{ci, td, ta, 0, 0};
                    total_mcu_blocks = 1;
                } else {
                    const auto& comp = out_frame.info.components[ci];
                    uint32_t next_blocks = static_cast<uint32_t>(total_mcu_blocks) +
                                           static_cast<uint32_t>(comp.h_samp) * comp.v_samp;
                    if (next_blocks > 10) {
                        return make_err(ErrorCode::InvalidHeader, seg_offset, marker, warnings);
                    }
                    for (uint8_t sy = 0; sy < comp.v_samp; ++sy) {
                        for (uint8_t sx = 0; sx < comp.h_samp; ++sx) {
                            scan->mcu_schedule[total_mcu_blocks++] = ScanBlockStep{ci, td, ta, sx, sy};
                        }
                    }
                }
            }

            scan->mcu_blocks = total_mcu_blocks;
            if (ns == 1) {
                const auto& c = out_frame.info.components[scan->comps[0].comp_index];
                if (lossless) {
                    scan->mcu_cols = c.comp_width;
                    scan->mcu_rows = c.comp_height;
                } else {
                    scan->mcu_cols = c.blocks_h;
                    scan->mcu_rows = c.blocks_v;
                }
            } else {
                if (lossless) {
                    scan->mcu_cols = detail::ceil_div_u32(out_frame.info.width, out_frame.info.max_h_samp);
                    scan->mcu_rows = detail::ceil_div_u32(out_frame.info.height, out_frame.info.max_v_samp);
                } else {
                    scan->mcu_cols = detail::ceil_div_u32(out_frame.info.width, 8u * out_frame.info.max_h_samp);
                    scan->mcu_rows = detail::ceil_div_u32(out_frame.info.height, 8u * out_frame.info.max_v_samp);
                }
            }

            if (!detail::checked_mul_u64(scan->mcu_cols, scan->mcu_rows, scan->total_mcus)) {
                return make_err(ErrorCode::LimitExceeded, seg_offset, marker, warnings);
            }

            uint64_t scan_blocks = 0;
            if (!detail::checked_mul_u64(scan->total_mcus, scan->mcu_blocks, scan_blocks)) {
                return make_err(ErrorCode::LimitExceeded, seg_offset, marker, warnings);
            }
            const uint64_t normalized_visits = lossless ? layout_detail::ceil_div(scan_blocks, 64u) : scan_blocks;
            if (!detail::checked_add_u64(out_frame.total_block_visits, normalized_visits, out_frame.total_block_visits) ||
                out_frame.total_block_visits > opt.limits.max_block_visits) {
                return make_err(ErrorCode::LimitExceeded, seg_offset, marker, warnings);
            }

            scan->entropy_start = pos;

            if (!out_frame.scans_head) {
                out_frame.scans_head = scan;
                out_frame.scans_tail = scan;
            } else {
                out_frame.scans_tail->next = scan;
                out_frame.scans_tail = scan;
            }
            out_frame.info.scan_count++;

            if (stop_at_first_scan) {
                out_entropy_start = pos;
                scan->entropy_end = src.size();
                if (out_state) {
                    *out_state = FirstScanParseState{
                        pos, total_meta_bytes, total_fill_bytes, seen_jfif, expect_dnl, seen_comp_mask
                    };
                }
                DecodeResult res{};
                res.code = ErrorCode::Ok;
                res.warnings = warnings;
                return res;
            }

            size_t next_pos = pos;
            locate_entropy_end(src, pos, scan->entropy_end, scan->ended_by_marker,
                               scan->terminating_marker, next_pos);
            pos = next_pos;

            if (scan->ended_by_marker) {
                pending_marker = scan->terminating_marker;
                has_pending_marker = true;
            }
        }
    }

    if (!seen_sof || out_frame.info.scan_count == 0) {
        return make_err(ErrorCode::InvalidHeader, pos, 0, warnings);
    }
    const uint8_t all_comp_mask = static_cast<uint8_t>((1u << out_frame.info.num_components) - 1u);
    if (seen_comp_mask != all_comp_mask) {
        return make_err(ErrorCode::InvalidHeader, pos, 0, warnings);
    }
    if (!seen_eoi) {
        warnings |= static_cast<uint32_t>(WarningFlag::MissingEoi);
    }

    DecodeResult res{};
    res.code = ErrorCode::Ok;
    res.warnings = warnings;
    return res;
}

DecodeResult parse_jpeg_frame_impl(std::span<const uint8_t> src, const DecodeOptions& opt,
                                   LeasedArena& arena, ParsedFrame& out_frame,
                                   bool stop_at_first_scan, size_t& out_entropy_start,
                                   FirstScanParseState* out_state) noexcept {
    out_frame = ParsedFrame{};
    out_entropy_start = 0;
    if (!is_valid_scale_factor(opt.scale)) {
        return make_err(ErrorCode::InvalidArgument, 0, 0, 0);
    }
    if (opt.idct != IdctMode::IFast && opt.idct != IdctMode::ISlow) {
        return make_err(ErrorCode::InvalidArgument, 0, 0, 0);
    }
    if (src.size() < 2) {
        return make_err(ErrorCode::TruncatedInput, 0, 0, 0);
    }
    if (src[0] != kMarkerPrefix || src[1] != kM_SOI) {
        return make_err(ErrorCode::InvalidHeader, 0, 0, 0);
    }
    return parse_jpeg_marker_loop(src, opt, arena, out_frame,
                                  2u, 0u, 0u, false, false, false, false, 0u, 0u, false,
                                  stop_at_first_scan, out_entropy_start, out_state);
}

} // namespace

DecodeResult parse_jpeg_frame(std::span<const uint8_t> src, const DecodeOptions& opt,
                              LeasedArena& arena, ParsedFrame& out_frame) noexcept {
    size_t dummy = 0;
    return parse_jpeg_frame_impl(src, opt, arena, out_frame, false, dummy, nullptr);
}

DecodeResult parse_jpeg_first_scan(std::span<const uint8_t> src, const DecodeOptions& opt,
                                   LeasedArena& arena, ParsedFrame& out_frame,
                                   size_t& out_entropy_start,
                                   FirstScanParseState* out_state) noexcept {
    return parse_jpeg_frame_impl(src, opt, arena, out_frame, true, out_entropy_start, out_state);
}

DecodeResult continue_parse_jpeg_frame(std::span<const uint8_t> src, const DecodeOptions& opt,
                                       LeasedArena& arena, ParsedFrame& out_frame,
                                       const FirstScanParseState& state) noexcept {
    ScanDescription* scan = out_frame.scans_tail;
    if (!scan) {
        return make_err(ErrorCode::InvalidHeader, state.pos, 0, out_frame.warnings);
    }
    size_t pos = state.pos;
    size_t next_pos = pos;
    locate_entropy_end(src, pos, scan->entropy_end, scan->ended_by_marker,
                       scan->terminating_marker, next_pos);
    pos = next_pos;

    uint8_t pending_marker = 0;
    bool has_pending_marker = false;
    if (scan->ended_by_marker) {
        pending_marker = scan->terminating_marker;
        has_pending_marker = true;
    }

    size_t dummy = 0;
    return parse_jpeg_marker_loop(src, opt, arena, out_frame, pos,
                                  state.total_meta_bytes, state.total_fill_bytes,
                                  true, state.seen_jfif, false, state.expect_dnl,
                                  state.seen_comp_mask, pending_marker, has_pending_marker,
                                  false, dummy, nullptr);
}

} // namespace litejpeg
