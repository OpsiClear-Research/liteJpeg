// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "entropy/fast_huffman_types.hpp"

#include <cstring>

namespace litejpeg {

// Portable scalar unstuffing fallback (also used for tails and reference).
static inline void unstuff_chunk_scalar(UnstuffState& st, uint8_t* dst, size_t dst_cap,
                                 size_t& out_written) noexcept {
    size_t w = 0;
    size_t p = st.src_pos;
    const size_t n = st.src_end;
    const uint8_t* s = st.src_base;

    if (st.prev_was_ff && p < n && w < dst_cap) {
        uint8_t next = s[p];
        if (next == 0x00) {
            dst[w++] = 0xFF;
            ++p;
            st.prev_was_ff = false;
        } else {
            size_t m_pos = p;
            while (m_pos < n && s[m_pos] == 0xFF) ++m_pos;
            if (m_pos >= n) {
                p = n;
                st.prev_was_ff = false;
            } else {
                st.hit_marker = true;
                st.pending_marker = s[m_pos];
                st.marker_src_pos = p - 1;
                st.after_marker_src_pos = m_pos + 1;
                st.prev_was_ff = false;
                st.src_pos = p;
                out_written = w;
                return;
            }
        }
    }

    while (p < n && w < dst_cap) {
        if (n - p >= 8u && dst_cap - w >= 8u) {
            uint64_t word = 0;
            std::memcpy(&word, s + p, 8);
            const uint64_t inv = ~word;
            if (((inv - 0x0101010101010101ULL) & word & 0x8080808080808080ULL) == 0ULL) {
                std::memcpy(dst + w, s + p, 8);
                w += 8;
                p += 8;
                continue;
            }
        }
        uint8_t b = s[p];
        if (b != 0xFF) {
            dst[w++] = b;
            ++p;
        } else {
            if (p + 1 >= n) {
                st.prev_was_ff = true;
                ++p;
                break;
            }
            uint8_t next = s[p + 1];
            if (next == 0x00) {
                dst[w++] = 0xFF;
                p += 2;
            } else {
                size_t m_pos = p + 1;
                while (m_pos < n && s[m_pos] == 0xFF) ++m_pos;
                if (m_pos >= n) {
                    p = n;
                    break;
                }
                st.hit_marker = true;
                st.pending_marker = s[m_pos];
                st.marker_src_pos = p;
                st.after_marker_src_pos = m_pos + 1;
                st.prev_was_ff = false;
                st.src_pos = p;
                out_written = w;
                return;
            }
        }
    }

    st.src_pos = p;
    out_written = w;
}

} // namespace litejpeg
