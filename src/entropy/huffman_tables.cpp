// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "entropy/huffman_tables.hpp"

#include <cstring>

namespace litejpeg {

bool build_scalar_huff_table(const RawHuffSpec& spec, ScalarHuffTable& out) noexcept {
    out = ScalarHuffTable{};
    if (!spec.defined || spec.num_syms == 0 || spec.num_syms > 256) {
        return false;
    }

    // Re-verify strict Kraft invariant defensively
    uint32_t slots = 1;
    uint32_t sum = 0;
    for (int len = 1; len <= 16; ++len) {
        slots <<= 1;
        sum += spec.bits[len];
        if (spec.bits[len] >= slots) {
            return false;
        }
        slots -= spec.bits[len];
    }
    if (sum != spec.num_syms) {
        return false;
    }

    out.num_syms = spec.num_syms;
    std::memcpy(out.huffval, spec.huffval, spec.num_syms);

    // Generate canonical Huffman codes per ITU-T T.81 Fig. C.1 & C.2
    uint32_t code = 0;
    int32_t  p = 0;

    for (int len = 1; len <= 16; ++len) {
        const uint32_t count = spec.bits[len];
        if (count == 0) {
            out.maxcode[len] = -1;
            out.valoffset[len] = 0;
        } else {
            out.valoffset[len] = p - static_cast<int32_t>(code);
            for (uint32_t i = 0; i < count; ++i) {
                if (len <= ScalarHuffTable::kFastBits) {
                    const uint32_t shift = static_cast<uint32_t>(ScalarHuffTable::kFastBits - len);
                    const uint32_t base_idx = code << shift;
                    const uint32_t fill_cnt = 1u << shift;
                    const uint16_t entry = static_cast<uint16_t>(spec.huffval[p]) |
                                           static_cast<uint16_t>(len << 8);
                    for (uint32_t j = 0; j < fill_cnt; ++j) {
                        out.lut[base_idx + j] = entry;
                    }
                }
                ++code;
                ++p;
            }
            out.maxcode[len] = static_cast<int32_t>(code - 1);
        }
        code <<= 1;
    }

    out.valid = true;
    return true;
}

} // namespace litejpeg
