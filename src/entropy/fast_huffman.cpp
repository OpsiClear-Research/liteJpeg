// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "entropy/fast_huffman.hpp"

#include <cstring>

namespace litejpeg {

namespace {

bool validate_canonical_spec(const RawHuffSpec& spec, int32_t maxcode[17], int32_t valoffset[17],
                             uint8_t code_len_lut[], uint8_t code_sym_lut[], int lut_bits) noexcept {
    if (!spec.defined || spec.num_syms == 0 || spec.num_syms > 256) return false;

    uint32_t slots = 1;
    uint32_t sum = 0;
    for (int len = 1; len <= 16; ++len) {
        slots <<= 1;
        sum += spec.bits[len];
        if (spec.bits[len] >= slots) return false;
        slots -= spec.bits[len];
    }
    if (sum != spec.num_syms) return false;

    const int lut_size = 1 << lut_bits;
    std::memset(code_len_lut, 0, static_cast<size_t>(lut_size));
    std::memset(code_sym_lut, 0, static_cast<size_t>(lut_size));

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
                if (len <= lut_bits) {
                    const uint32_t shift = static_cast<uint32_t>(lut_bits - len);
                    const uint32_t base_idx = code << shift;
                    const uint32_t fill_cnt = 1u << shift;
                    const uint8_t  sym = spec.huffval[p];
                    std::memset(code_len_lut + base_idx, static_cast<uint8_t>(len), fill_cnt);
                    std::memset(code_sym_lut + base_idx, sym, fill_cnt);
                }
                ++code;
                ++p;
            }
            maxcode[len] = static_cast<int32_t>(code - 1);
        }
        code <<= 1;
    }
    return true;
}

bool find_ac_eob_code(const RawHuffSpec& ac_spec, uint32_t& out_code, uint32_t& out_len) noexcept {
    out_code = 0;
    out_len = 0;
    if (!ac_spec.defined || ac_spec.num_syms == 0 || ac_spec.num_syms > 256) return false;

    uint32_t slots = 1;
    uint32_t sum = 0;
    for (int len = 1; len <= 16; ++len) {
        slots <<= 1;
        sum += ac_spec.bits[len];
        if (ac_spec.bits[len] >= slots) return false;
        slots -= ac_spec.bits[len];
    }
    if (sum != ac_spec.num_syms) return false;

    uint32_t code = 0;
    size_t p = 0;
    for (int len = 1; len <= FastDcTable::kFastBits; ++len) {
        const uint32_t count = ac_spec.bits[len];
        for (uint32_t i = 0; i < count; ++i) {
            if (ac_spec.huffval[p] == 0x00u) {
                out_code = code;
                out_len  = static_cast<uint32_t>(len);
                return true;
            }
            ++code;
            ++p;
        }
        code <<= 1;
    }
    return false;
}

RawHuffSpec make_annex_k_spec(const uint8_t bits[17], const uint8_t* vals, uint16_t num_syms) noexcept {
    RawHuffSpec s{};
    s.defined  = true;
    s.num_syms = num_syms;
    std::memcpy(s.bits, bits, 17);
    std::memcpy(s.huffval, vals, num_syms);
    return s;
}

bool match_annex_k_spec(const RawHuffSpec& spec, const uint8_t bits[17],
                        const uint8_t* vals, uint16_t num_syms) noexcept {
    return spec.defined &&
           spec.num_syms == num_syms &&
           std::memcmp(&spec.bits[1], &bits[1], 16) == 0 &&
           std::memcmp(spec.huffval, vals, num_syms) == 0;
}

int classify_annex_k_dc(const RawHuffSpec& spec) noexcept {
    if (match_annex_k_spec(spec, tables::STD_DC_LUMA_BITS, tables::STD_DC_LUMA_VALS, 12)) return 0;
    if (match_annex_k_spec(spec, tables::STD_DC_CHROMA_BITS, tables::STD_DC_CHROMA_VALS, 12)) return 1;
    return -1;
}

int classify_annex_k_ac(const RawHuffSpec& spec) noexcept {
    if (match_annex_k_spec(spec, tables::STD_AC_LUMA_BITS, tables::STD_AC_LUMA_VALS, 162)) return 0;
    if (match_annex_k_spec(spec, tables::STD_AC_CHROMA_BITS, tables::STD_AC_CHROMA_VALS, 162)) return 1;
    return -1;
}

} // namespace

bool build_fast_dc_table(const RawHuffSpec& spec, FastDcTable& out,
                         const RawHuffSpec* ac_spec_opt) noexcept {
    out.valid = false;
    out.num_syms = 0;
    out.maxcode[0] = -1;
    out.valoffset[0] = 0;
    uint8_t cl[FastDcTable::kFastSize];
    uint8_t cs[FastDcTable::kFastSize];
    if (!validate_canonical_spec(spec, out.maxcode, out.valoffset, cl, cs, FastDcTable::kFastBits)) {
        return false;
    }
    out.num_syms = spec.num_syms;
    std::memcpy(out.huffval, spec.huffval, spec.num_syms);

    uint32_t ac_eob_code = 0;
    uint32_t ac_eob_len  = 0;
    const bool has_ac_eob = (ac_spec_opt != nullptr) &&
                            find_ac_eob_code(*ac_spec_opt, ac_eob_code, ac_eob_len) &&
                            (ac_eob_len >= 1u);

    for (uint32_t idx = 0; idx < static_cast<uint32_t>(FastDcTable::kFastSize); ++idx) {
        const uint32_t len = cl[idx];
        if (len == 0) {
            out.lut[idx] = FastDcTable::kSlow << 4;
            continue;
        }
        const uint32_t cat = cs[idx];
        if (cat > 11u) {
            // Invalid DC category for 8-bit baseline; emit kCodeOnly so decoder rejects dc_cat > 11 directly
            out.lut[idx] = (FastDcTable::kCodeOnly << 4) | len | (cat << 16);
            continue;
        }
        const uint32_t tb = len + cat;
        if (tb <= static_cast<uint32_t>(FastDcTable::kFastBits)) {
            int32_t diff = 0;
            if (cat > 0) {
                const uint32_t raw = (idx >> (FastDcTable::kFastBits - tb)) & ((1u << cat) - 1u);
                diff = fast_huff_extend(raw, cat);
            }
            const uint32_t diff_bits = static_cast<uint32_t>(static_cast<uint16_t>(diff)) << 16;
            if (has_ac_eob && (tb + ac_eob_len) <= static_cast<uint32_t>(FastDcTable::kFastBits)) {
                const uint32_t total_fused = tb + ac_eob_len;
                const uint32_t next_bits = (idx >> (FastDcTable::kFastBits - total_fused)) &
                                           ((1u << ac_eob_len) - 1u);
                if (next_bits == ac_eob_code) {
                    out.lut[idx] = (FastDcTable::kFusedEob << 4) | total_fused | diff_bits;
                    continue;
                }
            }
            out.lut[idx] = tb | diff_bits; // FastDcTable::kFused == 0 -> bits [4..5] == 0
        } else {
            out.lut[idx] = (FastDcTable::kCodeOnly << 4) | len | (cat << 16);
        }
    }

    out.valid = true;
    return true;
}

bool build_fast_ac_table(const RawHuffSpec& spec, bool enable_2sym, FastAcTable& out) noexcept {
    out.valid = false;
    out.eob_len = 0;
    out.num_syms = 0;
    out.maxcode[0] = -1;
    out.valoffset[0] = 0;
    uint8_t cl[FastAcTable::kFastSize];
    uint8_t cs[FastAcTable::kFastSize];
    if (!validate_canonical_spec(spec, out.maxcode, out.valoffset, cl, cs, FastAcTable::kFastBits)) {
        return false;
    }
    out.num_syms = spec.num_syms;
    std::memcpy(out.huffval, spec.huffval, spec.num_syms);

    uint8_t eob_len = 0;
    {
        size_t off = 0;
        for (int len = 1; len <= FastAcTable::kFastBits; ++len) {
            for (uint32_t i = 0; i < spec.bits[len]; ++i) {
                if (spec.huffval[off + i] == 0x00u) {
                    eob_len = static_cast<uint8_t>(len);
                    break;
                }
            }
            if (eob_len != 0) break;
            off += spec.bits[len];
        }
    }
    out.eob_len = eob_len;

    for (uint32_t idx = 0; idx < static_cast<uint32_t>(FastAcTable::kFastSize); ++idx) {
        const uint8_t len1 = cl[idx];
        if (len1 == 0) {
            out.lut[idx] = FastAcTable::kKindSlow;
            continue;
        }
        const uint8_t rs1 = cs[idx];
        const uint8_t r1  = rs1 >> 4;
        const uint8_t s1  = rs1 & 0x0Fu;

        if (rs1 == 0x00u) {
            out.lut[idx] = FastAcTable::kKindFast | FastAcTable::kEobBit | static_cast<uint32_t>(len1);
            continue;
        }

        const uint32_t total1 = static_cast<uint32_t>(len1) + static_cast<uint32_t>(s1);
        if (s1 == 0 || s1 > 10u || total1 > static_cast<uint32_t>(FastAcTable::kFastBits)) {
            out.lut[idx] = FastAcTable::kKindCodeOnly
                         | static_cast<uint32_t>(len1)
                         | (static_cast<uint32_t>(rs1) << 16);
            continue;
        }

        const uint32_t amp1 = (idx >> (FastAcTable::kFastBits - total1)) & ((1u << s1) - 1u);
        const int16_t  val1_i16 = static_cast<int16_t>(fast_huff_extend(amp1, s1));
        out.sym1_bits[idx]  = static_cast<uint8_t>(total1);

        if (s1 > 7u) {
            uint32_t entry = FastAcTable::kKindWide
                           | total1
                           | (static_cast<uint32_t>(r1) << 7)
                           | (static_cast<uint32_t>(static_cast<uint16_t>(val1_i16)) << 16);
            if (enable_2sym && eob_len > 0 && (total1 + eob_len) <= static_cast<uint32_t>(FastAcTable::kFastBits)) {
                const uint32_t idx2 = (idx << total1) & (static_cast<uint32_t>(FastAcTable::kFastSize) - 1u);
                if (cl[idx2] == eob_len && cs[idx2] == 0x00u) {
                    entry = FastAcTable::kKindWide | FastAcTable::kEobBit
                          | (total1 + eob_len)
                          | (static_cast<uint32_t>(r1) << 7)
                          | (static_cast<uint32_t>(static_cast<uint16_t>(val1_i16)) << 16);
                }
            }
            out.lut[idx] = entry;
            continue;
        }

        const int8_t val1 = static_cast<int8_t>(val1_i16);
        uint32_t entry = FastAcTable::kKindFast
                       | total1
                       | (static_cast<uint32_t>(r1) << 7)
                       | (static_cast<uint32_t>(r1) << 11)
                       | (static_cast<uint32_t>(static_cast<uint8_t>(val1)) << 24);

        if (enable_2sym && total1 < static_cast<uint32_t>(FastAcTable::kFastBits)) {
            const uint32_t rem1 = static_cast<uint32_t>(FastAcTable::kFastBits) - total1;
            const uint32_t idx2 = (idx << total1) & (static_cast<uint32_t>(FastAcTable::kFastSize) - 1u);
            const uint8_t  len2 = cl[idx2];

            if (len2 != 0 && len2 <= rem1) {
                const uint8_t rs2 = cs[idx2];
                const uint8_t r2  = rs2 >> 4;
                const uint8_t s2  = rs2 & 0x0Fu;

                if (rs2 == 0x00u) {
                    const uint32_t total2 = total1 + len2;
                    entry = FastAcTable::kKindFast | FastAcTable::kEobBit
                          | total2
                          | (static_cast<uint32_t>(r1) << 7)
                          | (static_cast<uint32_t>(r1) << 11)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(val1)) << 24);
                } else if (s2 >= 1u && s2 <= 7u && (total1 + len2 + s2) <= static_cast<uint32_t>(FastAcTable::kFastBits)) {
                    const uint32_t total2 = total1 + len2 + s2;
                    const uint32_t amp2 = (idx >> (FastAcTable::kFastBits - total2)) & ((1u << s2) - 1u);
                    const int8_t   val2 = static_cast<int8_t>(fast_huff_extend(amp2, s2));
                    const uint32_t adv_m1 = static_cast<uint32_t>(r1) + 1u + static_cast<uint32_t>(r2);
                    uint32_t eob_flag = 0u;
                    uint32_t tb_final = total2;
                    if (eob_len > 0 && (total2 + eob_len) <= static_cast<uint32_t>(FastAcTable::kFastBits)) {
                        const uint32_t idx3 = (idx << total2) & (static_cast<uint32_t>(FastAcTable::kFastSize) - 1u);
                        if (cl[idx3] == eob_len && cs[idx3] == 0x00u) {
                            eob_flag = FastAcTable::kEobBit;
                            tb_final = total2 + eob_len;
                        }
                    }
                    entry = FastAcTable::kKindFast | eob_flag
                          | tb_final
                          | (static_cast<uint32_t>(r1) << 7)
                          | (adv_m1 << 11)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(val2)) << 16)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(val1)) << 24);
                }
            }
        }

        out.lut[idx] = entry;
    }

    out.valid = true;
    return true;
}

const FastDcTable* get_cached_annex_k_dc(const RawHuffSpec& dc_spec, const RawHuffSpec* ac_spec_opt) noexcept {
    const int dc_k = classify_annex_k_dc(dc_spec);
    if (dc_k < 0) return nullptr;
    int ac_k = 2; // None
    if (ac_spec_opt != nullptr) {
        ac_k = classify_annex_k_ac(*ac_spec_opt);
        if (ac_k < 0) return nullptr;
    }
    struct AnnexKDcCache {
        FastDcTable tables[2][3]{};
        AnnexKDcCache() noexcept {
            const RawHuffSpec dc_specs[2] = {
                make_annex_k_spec(tables::STD_DC_LUMA_BITS, tables::STD_DC_LUMA_VALS, 12),
                make_annex_k_spec(tables::STD_DC_CHROMA_BITS, tables::STD_DC_CHROMA_VALS, 12)
            };
            const RawHuffSpec ac_specs[2] = {
                make_annex_k_spec(tables::STD_AC_LUMA_BITS, tables::STD_AC_LUMA_VALS, 162),
                make_annex_k_spec(tables::STD_AC_CHROMA_BITS, tables::STD_AC_CHROMA_VALS, 162)
            };
            for (int d = 0; d < 2; ++d) {
                build_fast_dc_table(dc_specs[d], tables[d][0], &ac_specs[0]);
                build_fast_dc_table(dc_specs[d], tables[d][1], &ac_specs[1]);
                build_fast_dc_table(dc_specs[d], tables[d][2], nullptr);
            }
        }
    };
    static const AnnexKDcCache cache;
    return &cache.tables[dc_k][ac_k];
}

const FastAcTable* get_cached_annex_k_ac(const RawHuffSpec& ac_spec) noexcept {
    const int ac_k = classify_annex_k_ac(ac_spec);
    if (ac_k < 0) return nullptr;
    struct AnnexKAcCache {
        FastAcTable tables[2]{};
        AnnexKAcCache() noexcept {
            const RawHuffSpec ac_specs[2] = {
                make_annex_k_spec(tables::STD_AC_LUMA_BITS, tables::STD_AC_LUMA_VALS, 162),
                make_annex_k_spec(tables::STD_AC_CHROMA_BITS, tables::STD_AC_CHROMA_VALS, 162)
            };
            build_fast_ac_table(ac_specs[0], true, tables[0]);
            build_fast_ac_table(ac_specs[1], true, tables[1]);
        }
    };
    static const AnnexKAcCache cache;
    return &cache.tables[ac_k];
}

namespace {

uint64_t hash_huff_spec(const RawHuffSpec& s, uint64_t salt) noexcept {
    uint64_t h = 14695981039346656037ULL ^ salt;
    auto mix_byte = [&](uint8_t b) noexcept {
        h ^= static_cast<uint64_t>(b);
        h *= 1099511628211ULL;
    };
    mix_byte(static_cast<uint8_t>(s.num_syms & 0xFFu));
    mix_byte(static_cast<uint8_t>((s.num_syms >> 8) & 0xFFu));
    for (int i = 1; i <= 16; ++i) mix_byte(s.bits[i]);
    const uint16_t n = (s.num_syms <= 256u) ? s.num_syms : 256u;
    for (uint16_t i = 0; i < n; ++i) mix_byte(s.huffval[i]);
    return h;
}

bool match_huff_spec(const CustomHuffCache::SpecKey& a, const RawHuffSpec& b) noexcept {
    return b.defined &&
           a.num_syms == b.num_syms &&
           std::memcmp(a.bits, &b.bits[1], 16) == 0 &&
           std::memcmp(a.huffval, b.huffval, a.num_syms) == 0;
}

void copy_huff_spec(CustomHuffCache::SpecKey& dst, const RawHuffSpec& src) noexcept {
    dst.num_syms = src.num_syms;
    std::memcpy(dst.bits, &src.bits[1], 16);
    std::memcpy(dst.huffval, src.huffval, src.num_syms);
}

template <typename Slot>
Slot& pick_lru_slot(Slot slots[], size_t count) noexcept {
    size_t best = 0;
    for (size_t i = 0; i < count; ++i) {
        if (!slots[i].valid) return slots[i];
        if (slots[i].stamp < slots[best].stamp) best = i;
    }
    return slots[best];
}

} // namespace

const FastDcTable* lookup_or_build_custom_dc(CustomHuffCache& cache, const RawHuffSpec& dc_spec,
                                             const RawHuffSpec* ac_spec_opt) noexcept {
    if (!dc_spec.defined || dc_spec.num_syms == 0 || dc_spec.num_syms > 256) return nullptr;
    uint32_t ac_eob_code = 0;
    uint32_t ac_eob_len  = 0;
    if (!(ac_spec_opt != nullptr && find_ac_eob_code(*ac_spec_opt, ac_eob_code, ac_eob_len) && ac_eob_len >= 1u)) {
        ac_eob_code = 0;
        ac_eob_len  = 0;
    }
    const uint64_t salt = (static_cast<uint64_t>(ac_eob_code) << 8) | static_cast<uint64_t>(ac_eob_len);
    const uint64_t h = hash_huff_spec(dc_spec, salt);
    for (size_t i = 0; i < CustomHuffCache::kNumSlots; ++i) {
        auto& s = cache.dc[i];
        if (s.valid && s.hash == h &&
            s.ac_eob_len == static_cast<uint8_t>(ac_eob_len) &&
            s.ac_eob_code == ac_eob_code &&
            match_huff_spec(s.dc_spec, dc_spec)) {
            s.stamp = cache.next_stamp++;
            return &s.table;
        }
    }
    auto& dst = pick_lru_slot(cache.dc, CustomHuffCache::kNumSlots);
    dst.valid = false;
    if (!build_fast_dc_table(dc_spec, dst.table, ac_spec_opt)) {
        return nullptr;
    }
    dst.hash = h;
    dst.stamp = cache.next_stamp++;
    dst.ac_eob_code = ac_eob_code;
    dst.ac_eob_len = static_cast<uint8_t>(ac_eob_len);
    copy_huff_spec(dst.dc_spec, dc_spec);
    dst.valid = true;
    return &dst.table;
}

const FastAcTable* lookup_or_build_custom_ac(CustomHuffCache& cache, const RawHuffSpec& ac_spec,
                                             bool enable_2sym) noexcept {
    if (!ac_spec.defined || ac_spec.num_syms == 0 || ac_spec.num_syms > 256) return nullptr;
    const uint64_t h = hash_huff_spec(ac_spec, enable_2sym ? 0x10101u : 0x20202u);
    for (size_t i = 0; i < CustomHuffCache::kNumSlots; ++i) {
        auto& s = cache.ac[i];
        if (s.valid && s.hash == h &&
            s.enable_2sym == enable_2sym &&
            match_huff_spec(s.ac_spec, ac_spec)) {
            s.stamp = cache.next_stamp++;
            return &s.table;
        }
    }
    auto& dst = pick_lru_slot(cache.ac, CustomHuffCache::kNumSlots);
    dst.valid = false;
    if (!build_fast_ac_table(ac_spec, enable_2sym, dst.table)) {
        return nullptr;
    }
    dst.hash = h;
    dst.stamp = cache.next_stamp++;
    dst.enable_2sym = enable_2sym;
    copy_huff_spec(dst.ac_spec, ac_spec);
    dst.valid = true;
    return &dst.table;
}

} // namespace litejpeg
