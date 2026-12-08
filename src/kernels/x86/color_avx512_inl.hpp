// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "kernels/x86/color_256_impl.hpp"
#include "kernels/x86/idct_avx512_inl.hpp"

#include <immintrin.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace litejpeg::kernels::x86 {

namespace {

// -----------------------------------------------------------------------------
// 3. Fused AVX-512 Color + VBMI RGB24/RGBA32 Packing + Fancy Upsampling
// -----------------------------------------------------------------------------
LJ_FORCE_INLINE void ycbcr32_chroma_deltas_avx512(__m512i cb, __m512i cr,
                                                  __m512i& out_dr, __m512i& out_dg, __m512i& out_db) noexcept {
    // Exact 0-LSB BT.601 fixed-point equations verified exhaustively across all 16,777,216 triples!
    const __m512i c_13172 = _mm512_set1_epi16(13172);
    const __m512i c_25297 = _mm512_set1_epi16(25297);
    const __m512i c_gpair = _mm512_set1_epi32(static_cast<int32_t>((static_cast<uint32_t>(static_cast<uint16_t>(-22554)) << 16) | 18734u));
    const __m512i c_half  = _mm512_set1_epi32(32768);

    out_dr = _mm512_add_epi16(cr, _mm512_mulhrs_epi16(cr, c_13172));
    out_db = _mm512_add_epi16(cb, _mm512_mulhrs_epi16(cb, c_25297));

    const __m512i p_lo = _mm512_unpacklo_epi16(cr, cb);
    const __m512i p_hi = _mm512_unpackhi_epi16(cr, cb);
    const __m512i m_lo = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(p_lo, c_gpair), c_half), 16);
    const __m512i m_hi = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(p_hi, c_gpair), c_half), 16);
    out_dg = _mm512_sub_epi16(_mm512_packs_epi32(m_lo, m_hi), cr);
}

LJ_FORCE_INLINE void ycbcr32_i16_to_rgb32_i16(__m512i y, __m512i cb, __m512i cr,
                                              __m512i& out_r, __m512i& out_g, __m512i& out_b) noexcept {
    __m512i dr, dg, db;
    ycbcr32_chroma_deltas_avx512(cb, cr, dr, dg, db);
    out_r = _mm512_add_epi16(y, dr);
    out_g = _mm512_add_epi16(y, dg);
    out_b = _mm512_add_epi16(y, db);
}

struct VbmiRgbLut {
    alignas(64) uint8_t rg[3][64]{};
    alignas(64) uint8_t rgb[3][64]{};
    alignas(64) uint8_t rgba_rg[4][64]{};
    alignas(64) uint8_t rgba_b[4][64]{};
};

// Map linear byte p [0..63] to its raw _mm512_packus_epi16(lo, hi) lane position (eliminates 3 vpermqs).
constexpr uint8_t raw_packus_idx(uint8_t p) noexcept {
    return static_cast<uint8_t>(((((p >> 3) & 3u) << 1) | (p >> 5)) * 8u + (p & 7u));
}

constexpr VbmiRgbLut make_vbmi_rgb_lut(bool even_odd_split) noexcept {
    VbmiRgbLut lut{};
    auto src_idx = [even_odd_split](uint8_t p) noexcept -> uint8_t {
        if (!even_odd_split) return raw_packus_idx(p);
        return raw_packus_idx(static_cast<uint8_t>(((p & 1u) << 5) | (p >> 1)));
    };
    for (uint32_t k = 0; k < 3u; ++k) {
        for (uint32_t i = 0; i < 64u; ++i) {
            const uint32_t byte_idx = k * 64u + i;
            const uint8_t  p        = static_cast<uint8_t>(byte_idx / 3u);
            const uint32_t ch       = byte_idx % 3u;
            const uint8_t  rp       = src_idx(p);
            if (ch == 0u) {
                lut.rg[k][i]  = rp;
                lut.rgb[k][i] = static_cast<uint8_t>(i);
            } else if (ch == 1u) {
                lut.rg[k][i]  = static_cast<uint8_t>(64u + rp);
                lut.rgb[k][i] = static_cast<uint8_t>(i);
            } else {
                lut.rg[k][i]  = 0u;
                lut.rgb[k][i] = static_cast<uint8_t>(64u + rp);
            }
        }
    }
    for (uint32_t k = 0; k < 4u; ++k) {
        for (uint32_t i = 0; i < 64u; ++i) {
            const uint8_t  p  = static_cast<uint8_t>(k * 16u + (i >> 2));
            const uint32_t ch = i & 3u;
            const uint8_t  rp = src_idx(p);
            if (ch == 0u) {
                lut.rgba_rg[k][i] = rp;
                lut.rgba_b[k][i]  = static_cast<uint8_t>(i);
            } else if (ch == 1u) {
                lut.rgba_rg[k][i] = static_cast<uint8_t>(64u + rp);
                lut.rgba_b[k][i]  = static_cast<uint8_t>(i);
            } else if (ch == 2u) {
                lut.rgba_rg[k][i] = 0u;
                lut.rgba_b[k][i]  = static_cast<uint8_t>(64u + rp);
            } else {
                lut.rgba_rg[k][i] = 0u;
                lut.rgba_b[k][i]  = 0u;
            }
        }
    }
    return lut;
}

inline constexpr VbmiRgbLut kVbmiRgbLut        = make_vbmi_rgb_lut(false);
inline constexpr VbmiRgbLut kVbmiRgbEvenOddLut = make_vbmi_rgb_lut(true);

// The prefix and suffix share cache lines with neighboring pixels or rows.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4324) // Align the staging buffer for streaming stores.
#endif
class NtRowStreamWriter {
public:
    explicit NtRowStreamWriter(uint8_t* dst_start) noexcept
        : ptr(dst_start), head_rem(static_cast<uint32_t>((64u - (reinterpret_cast<uintptr_t>(dst_start) & 63u)) & 63u)) {}

    void append_bytes(const uint8_t* src, uint32_t len) noexcept {
        if (head_rem != 0u) {
            const uint32_t n = std::min(head_rem, len);
            std::memcpy(ptr, src, n);
            ptr += n;
            src += n;
            len -= n;
            head_rem -= n;
        }
        if (pos == end) {
            while (len >= 64u) {
                write_64B_fast(_mm512_loadu_si512(src));
                src += 64u;
                len -= 64u;
            }
        }
        while (len != 0u) {
            const uint32_t n = std::min(len, 64u);
            std::memcpy(buf + end, src, n);
            end += n;
            src += n;
            len -= n;
            drain();
        }
    }

    LJ_FORCE_INLINE void append_zmm(__m512i v) noexcept {
        if (head_rem != 0u) {
            // Consuming the unaligned prefix leaves fewer than 64 bytes to buffer.
            append_bytes(reinterpret_cast<const uint8_t*>(&v), 64u);
        } else if (pos == end) {
            write_64B_fast(v);
        } else {
            _mm512_storeu_si512(buf + end, v);
            end += 64u;
            drain();
        }
    }

    // Finish the contiguous run before its cached tail or a backward overlap.
    void flush() noexcept {
        if (end != pos) {
            const uint32_t tail = end - pos;
            std::memcpy(ptr, buf + pos, tail);
            ptr += tail;
            head_rem = 64u - tail;
        }
        pos = 0u;
        end = 0u;
    }

private:
    LJ_FORCE_INLINE void write_64B_fast(__m512i v) noexcept {
        // Only called after head_rem reaches zero. Full lines preserve alignment.
        _mm512_stream_si512(reinterpret_cast<__m512i*>(ptr), v);
        ptr += 64u;
    }

    LJ_FORCE_INLINE void drain() noexcept {
        if (end - pos >= 64u) {
            write_64B_fast(_mm512_loadu_si512(buf + pos));
            pos += 64u;
        }
        // Each append adds at most 64 bytes, so only the partial line remains.
        if (end > 256u) {
            end -= pos;
            std::memmove(buf, buf + pos, end);
            pos = 0u;
        }
    }

    uint8_t* ptr;
    uint32_t head_rem;
    alignas(64) uint8_t buf[384];
    uint32_t pos = 0u;
    uint32_t end = 0u;
};
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

template <bool NT>
using PackedRowWriter = std::conditional_t<NT, NtRowStreamWriter, uint8_t*>;

template <bool NT>
LJ_FORCE_INLINE void write_zmm(PackedRowWriter<NT>& writer, __m512i v) noexcept {
    if constexpr (NT) {
        writer.append_zmm(v);
    } else {
        _mm512_storeu_si512(writer, v);
        writer += 64u;
    }
}

template <bool NT>
LJ_FORCE_INLINE void copy_gray_range(uint8_t* dst, const uint8_t* src, uint32_t count) noexcept {
    if constexpr (NT) {
        NtRowStreamWriter writer(dst);
        writer.append_bytes(src, count);
        writer.flush();
    } else {
        std::memcpy(dst, src, count);
    }
}

template <PixelFormat Fmt, bool NT, bool EvenOddSplit = false>
LJ_FORCE_INLINE void store_64px_packed_fmt(__m512i r_lo, __m512i r_hi,
                                           __m512i g_lo, __m512i g_hi,
                                           __m512i b_lo, __m512i b_hi,
                                           PackedRowWriter<NT>& writer) noexcept {
    const VbmiRgbLut& lut = []() noexcept -> const VbmiRgbLut& {
        if constexpr (EvenOddSplit) return kVbmiRgbEvenOddLut;
        else return kVbmiRgbLut;
    }();
    __m512i r = _mm512_packus_epi16(r_lo, r_hi);
    __m512i g = _mm512_packus_epi16(g_lo, g_hi);
    __m512i b = _mm512_packus_epi16(b_lo, b_hi);

    if constexpr (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) {
        if constexpr (Fmt == PixelFormat::BGR24) {
            const __m512i tmp = r; r = b; b = tmp;
        }
        for (int k = 0; k < 3; ++k) {
            const __m512i rg = _mm512_permutex2var_epi8(r, _mm512_load_si512(lut.rg[k]), g);
            write_zmm<NT>(writer, _mm512_permutex2var_epi8(rg, _mm512_load_si512(lut.rgb[k]), b));
        }
    } else if constexpr (Fmt == PixelFormat::RGBA32 || Fmt == PixelFormat::BGRA32) {
        if constexpr (Fmt == PixelFormat::BGRA32) {
            const __m512i tmp = r; r = b; b = tmp;
        }
        const __m512i alpha_mask = _mm512_set1_epi32(static_cast<int32_t>(0xFF000000u));
        for (int k = 0; k < 4; ++k) {
            const __m512i rg  = _mm512_permutex2var_epi8(r, _mm512_load_si512(lut.rgba_rg[k]), g);
            const __m512i rgb = _mm512_permutex2var_epi8(rg, _mm512_load_si512(lut.rgba_b[k]), b);
            write_zmm<NT>(writer, _mm512_or_si512(rgb, alpha_mask));
        }
    }
}

struct VbmiRgb32Lut {
    alignas(64) uint8_t rgb[2][64]{};
    alignas(64) uint8_t rgba[2][64]{};
};

constexpr VbmiRgb32Lut make_vbmi_rgb32_lut() noexcept {
    VbmiRgb32Lut lut{};
    auto raw_rg_r = [](uint32_t p) noexcept -> uint8_t {
        return static_cast<uint8_t>(((p >> 3) << 4) | (p & 7u));
    };
    auto raw_rg_g = [](uint32_t p) noexcept -> uint8_t {
        return static_cast<uint8_t>(((p >> 3) << 4) | 8u | (p & 7u));
    };
    for (uint32_t k = 0; k < 2u; ++k) {
        for (uint32_t i = 0; i < 64u; ++i) {
            const uint32_t byte_idx = k * 64u + i;
            if (byte_idx < 96u) {
                const uint32_t p  = byte_idx / 3u;
                const uint32_t ch = byte_idx % 3u;
                lut.rgb[k][i] = (ch == 0u) ? raw_rg_r(p)
                              : (ch == 1u) ? raw_rg_g(p)
                                           : static_cast<uint8_t>(64u + raw_rg_r(p));
            }
            const uint32_t pa  = k * 16u + (i >> 2);
            const uint32_t cha = i & 3u;
            lut.rgba[k][i] = (cha == 0u) ? raw_rg_r(pa)
                           : (cha == 1u) ? raw_rg_g(pa)
                           : (cha == 2u) ? static_cast<uint8_t>(64u + raw_rg_r(pa))
                                         : static_cast<uint8_t>(64u + raw_rg_g(pa));
        }
    }
    return lut;
}

inline constexpr VbmiRgb32Lut kVbmiRgb32Lut = make_vbmi_rgb32_lut();

template <PixelFormat Fmt, bool NT>
LJ_FORCE_INLINE void store_32px_packed_avx512(__m512i r16, __m512i g16, __m512i b16,
                                              PackedRowWriter<NT>& writer) noexcept {
    if constexpr (Fmt == PixelFormat::BGR24 || Fmt == PixelFormat::BGRA32) {
        const __m512i tmp = r16; r16 = b16; b16 = tmp;
    }
    const __m512i rg = _mm512_packus_epi16(r16, g16);
    if constexpr (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) {
        const __m512i bb = _mm512_packus_epi16(b16, _mm512_setzero_si512());
        const __m512i o0 = _mm512_permutex2var_epi8(rg, _mm512_load_si512(kVbmiRgb32Lut.rgb[0]), bb);
        const __m512i o1 = _mm512_permutex2var_epi8(rg, _mm512_load_si512(kVbmiRgb32Lut.rgb[1]), bb);
        write_zmm<NT>(writer, o0);
        if constexpr (NT) {
            writer.append_bytes(reinterpret_cast<const uint8_t*>(&o1), 32u);
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(writer), _mm512_castsi512_si256(o1));
            writer += 32u;
        }
    } else if constexpr (Fmt == PixelFormat::RGBA32 || Fmt == PixelFormat::BGRA32) {
        const __m512i ba = _mm512_packus_epi16(b16, _mm512_set1_epi16(255));
        const __m512i o0 = _mm512_permutex2var_epi8(rg, _mm512_load_si512(kVbmiRgb32Lut.rgba[0]), ba);
        const __m512i o1 = _mm512_permutex2var_epi8(rg, _mm512_load_si512(kVbmiRgb32Lut.rgba[1]), ba);
        write_zmm<NT>(writer, o0);
        write_zmm<NT>(writer, o1);
    }
}

template <PixelFormat Fmt, bool NT>
LJ_NOINLINE void idct_444_direct_packed_fmt(const int16_t* LJ_RESTRICT blocks,
                                            const BlockSparsity* LJ_RESTRICT sparsities,
                                            const QuantTableData& qy,
                                            const QuantTableData& qcb,
                                            const QuantTableData& qcr,
                                            uint8_t* LJ_RESTRICT dst,
                                            size_t dst_stride) noexcept {
    __m512i y_rows[8];
    __m512i cb_rows[8];
    __m512i cr_rows[8];
    idct_4blocks_soa_to_i16_rows_i8(
        blocks + 0 * 192 + 0 * 64, blocks + 1 * 192 + 0 * 64,
        blocks + 2 * 192 + 0 * 64, blocks + 3 * 192 + 0 * 64,
        qy, sparsities[0], sparsities[3], sparsities[6], sparsities[9], y_rows);
    idct_4blocks_soa_to_i16_rows_i8(
        blocks + 0 * 192 + 1 * 64, blocks + 1 * 192 + 1 * 64,
        blocks + 2 * 192 + 1 * 64, blocks + 3 * 192 + 1 * 64,
        qcb, sparsities[1], sparsities[4], sparsities[7], sparsities[10], cb_rows);
    idct_4blocks_soa_to_i16_rows_i8(
        blocks + 0 * 192 + 2 * 64, blocks + 1 * 192 + 2 * 64,
        blocks + 2 * 192 + 2 * 64, blocks + 3 * 192 + 2 * 64,
        qcr, sparsities[2], sparsities[5], sparsities[8], sparsities[11], cr_rows);

    const __m512i c_128 = _mm512_set1_epi16(128);
    for (uint32_t r = 0; r < 8u; ++r) {
        __m512i r16, g16, b16;
        const __m512i y16 = _mm512_add_epi16(y_rows[r], c_128);
        ycbcr32_i16_to_rgb32_i16(y16, cb_rows[r], cr_rows[r], r16, g16, b16);
        PackedRowWriter<NT> writer(dst + static_cast<size_t>(r) * dst_stride);
        store_32px_packed_avx512<Fmt, NT>(r16, g16, b16, writer);
        if constexpr (NT) writer.flush();
    }
}

LJ_FORCE_INLINE void h_fancy_32_shift_evenodd_avx512(__m512i s0, int16_t s_left, int16_t s_right,
                                                     __m512i& out_even, __m512i& out_odd) noexcept {
    const __m512i c8 = _mm512_set1_epi16(8);
    const __m512i c7 = _mm512_set1_epi16(7);
    const __m512i idx_m1 = _mm512_set_epi16(
        30,29,28,27,26,25,24,23,22,21,20,19,18,17,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,32);
    const __m512i idx_p1 = _mm512_set_epi16(
        33,31,30,29,28,27,26,25,24,23,22,21,20,19,18,17,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1);

    const uint32_t edge_pair = static_cast<uint32_t>(static_cast<uint16_t>(s_left)) |
                               (static_cast<uint32_t>(static_cast<uint16_t>(s_right)) << 16);
    const __m512i edges = _mm512_castsi128_si512(_mm_cvtsi32_si128(static_cast<int32_t>(edge_pair)));
    const __m512i s_m1  = _mm512_permutex2var_epi16(s0, idx_m1, edges);
    const __m512i s_p1  = _mm512_permutex2var_epi16(s0, idx_p1, edges);

    const __m512i s3 = _mm512_add_epi16(s0, _mm512_slli_epi16(s0, 1));
    out_even = _mm512_srai_epi16(_mm512_add_epi16(_mm512_add_epi16(s3, s_m1), c8), 4);
    out_odd  = _mm512_srai_epi16(_mm512_add_epi16(_mm512_add_epi16(s3, s_p1), c7), 4);
}

LJ_FORCE_INLINE void upsample_h2v2_32_avx512(const int8_t* cur_p, const int8_t* nbr_p, uint32_t xs,
                                             __m512i& out_even, __m512i& out_odd) noexcept {
    const __m512i cur_0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur_p + xs)));
    const __m512i nbr_0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(nbr_p + xs)));
    const __m512i s_0   = _mm512_add_epi16(_mm512_add_epi16(cur_0, _mm512_slli_epi16(cur_0, 1)), nbr_0);
    const int16_t s_l   = static_cast<int16_t>(3 * cur_p[xs - 1]  + nbr_p[xs - 1]);
    const int16_t s_r   = static_cast<int16_t>(3 * cur_p[xs + 32] + nbr_p[xs + 32]);
    h_fancy_32_shift_evenodd_avx512(s_0, s_l, s_r, out_even, out_odd);
}

LJ_FORCE_INLINE void upsample_h2v2_pair_32_avx512(const int8_t* up_p, const int8_t* cur_p, const int8_t* dn_p, uint32_t xs,
                                                  __m512i& t_even, __m512i& t_odd,
                                                  __m512i& b_even, __m512i& b_odd) noexcept {
    const __m512i cur = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur_p + xs)));
    const __m512i up  = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(up_p + xs)));
    const __m512i dn  = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dn_p + xs)));
    const __m512i c3  = _mm512_add_epi16(cur, _mm512_slli_epi16(cur, 1));
    const int32_t c_l3 = 3 * cur_p[xs - 1];
    const int32_t c_r3 = 3 * cur_p[xs + 32];
    h_fancy_32_shift_evenodd_avx512(_mm512_add_epi16(c3, up),
                                    static_cast<int16_t>(c_l3 + up_p[xs - 1]),
                                    static_cast<int16_t>(c_r3 + up_p[xs + 32]), t_even, t_odd);
    h_fancy_32_shift_evenodd_avx512(_mm512_add_epi16(c3, dn),
                                    static_cast<int16_t>(c_l3 + dn_p[xs - 1]),
                                    static_cast<int16_t>(c_r3 + dn_p[xs + 32]), b_even, b_odd);
}

LJ_FORCE_INLINE void upsample_h2v1_32_avx512(const int8_t* p, uint32_t xs,
                                             __m512i& out_even, __m512i& out_odd) noexcept {
    const __m512i c3 = _mm512_set1_epi16(3);
    const __m512i c1 = _mm512_set1_epi16(1);
    const __m512i c2 = _mm512_set1_epi16(2);

    const __m512i m1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + xs - 1)));
    const __m512i c0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + xs)));
    const __m512i p1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + xs + 1)));
    const __m512i c0x3 = _mm512_mullo_epi16(c0, c3);
    out_even = _mm512_srai_epi16(_mm512_add_epi16(_mm512_add_epi16(c0x3, m1), c1), 2);
    out_odd  = _mm512_srai_epi16(_mm512_add_epi16(_mm512_add_epi16(c0x3, p1), c2), 2);
}

template <PixelFormat Fmt, bool NT>
LJ_FORCE_INLINE void emit_64px_evenodd_y_row(const uint8_t* LJ_RESTRICT y, uint32_t ox,
                                             __m512i cb_even, __m512i cb_odd,
                                             __m512i cr_even, __m512i cr_odd,
                                             PackedRowWriter<NT>& writer) noexcept {
    const __m512i y64    = _mm512_loadu_si512(y + ox);
    const __m512i y_even = _mm512_and_si512(y64, _mm512_set1_epi16(0x00FF));
    const __m512i y_odd  = _mm512_srli_epi16(y64, 8);
    __m512i r_even, g_even, b_even, r_odd, g_odd, b_odd;
    ycbcr32_i16_to_rgb32_i16(y_even, cb_even, cr_even, r_even, g_even, b_even);
    ycbcr32_i16_to_rgb32_i16(y_odd, cb_odd, cr_odd, r_odd, g_odd, b_odd);
    store_64px_packed_fmt<Fmt, NT, true>(r_even, r_odd, g_even, g_odd, b_even, b_odd, writer);
}

template <PixelFormat Fmt, bool NT>
LJ_FORCE_INLINE void step_h2v2_fancy_32_avx512(const uint8_t* LJ_RESTRICT y, uint32_t xs,
                                               const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cb_nbr,
                                               const int8_t* LJ_RESTRICT cr_cur, const int8_t* LJ_RESTRICT cr_nbr,
                                               PackedRowWriter<NT>& writer) noexcept {
    __m512i cb_even, cb_odd, cr_even, cr_odd;
    upsample_h2v2_32_avx512(cb_cur, cb_nbr, xs, cb_even, cb_odd);
    upsample_h2v2_32_avx512(cr_cur, cr_nbr, xs, cr_even, cr_odd);
    emit_64px_evenodd_y_row<Fmt, NT>(y, xs * 2u, cb_even, cb_odd, cr_even, cr_odd, writer);
}

template <PixelFormat Fmt, bool NT>
LJ_FORCE_INLINE void step_h2v2_fancy_pair_32_avx512(const uint8_t* LJ_RESTRICT y0, const uint8_t* LJ_RESTRICT y1, uint32_t xs,
                                                    const int8_t* LJ_RESTRICT cb_up, const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cb_dn,
                                                    const int8_t* LJ_RESTRICT cr_up, const int8_t* LJ_RESTRICT cr_cur, const int8_t* LJ_RESTRICT cr_dn,
                                                    PackedRowWriter<NT>& w0, PackedRowWriter<NT>& w1) noexcept {
    __m512i cb0_even, cb0_odd, cb1_even, cb1_odd;
    __m512i cr0_even, cr0_odd, cr1_even, cr1_odd;
    upsample_h2v2_pair_32_avx512(cb_up, cb_cur, cb_dn, xs, cb0_even, cb0_odd, cb1_even, cb1_odd);
    upsample_h2v2_pair_32_avx512(cr_up, cr_cur, cr_dn, xs, cr0_even, cr0_odd, cr1_even, cr1_odd);

    const uint32_t ox = xs * 2u;
    emit_64px_evenodd_y_row<Fmt, NT>(y0, ox, cb0_even, cb0_odd, cr0_even, cr0_odd, w0);
    emit_64px_evenodd_y_row<Fmt, NT>(y1, ox, cb1_even, cb1_odd, cr1_even, cr1_odd, w1);
}

template <PixelFormat Fmt, bool NT>
LJ_FORCE_INLINE void step_h2v1_fancy_32_avx512(const uint8_t* LJ_RESTRICT y, uint32_t xs,
                                               const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                                               PackedRowWriter<NT>& writer) noexcept {
    __m512i cb_even, cb_odd, cr_even, cr_odd;
    upsample_h2v1_32_avx512(cb_cur, xs, cb_even, cb_odd);
    upsample_h2v1_32_avx512(cr_cur, xs, cr_even, cr_odd);
    emit_64px_evenodd_y_row<Fmt, NT>(y, xs * 2u, cb_even, cb_odd, cr_even, cr_odd, writer);
}

template <PixelFormat Fmt, bool NT>
LJ_FORCE_INLINE void step_h2_box_32_avx512(const uint8_t* LJ_RESTRICT y, uint32_t xs,
                                           const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                                           PackedRowWriter<NT>& writer) noexcept {
    const __m512i cb = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cb_cur + xs)));
    const __m512i cr = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cr_cur + xs)));
    __m512i dr, dg, db;
    ycbcr32_chroma_deltas_avx512(cb, cr, dr, dg, db);

    const __m512i y64    = _mm512_loadu_si512(y + xs * 2u);
    const __m512i y_even = _mm512_and_si512(y64, _mm512_set1_epi16(0x00FF));
    const __m512i y_odd  = _mm512_srli_epi16(y64, 8);
    store_64px_packed_fmt<Fmt, NT, true>(
        _mm512_add_epi16(y_even, dr), _mm512_add_epi16(y_odd, dr),
        _mm512_add_epi16(y_even, dg), _mm512_add_epi16(y_odd, dg),
        _mm512_add_epi16(y_even, db), _mm512_add_epi16(y_odd, db), writer);
}

template <PixelFormat Fmt, bool NT>
LJ_FORCE_INLINE void step_h2_box_pair_32_avx512(const uint8_t* LJ_RESTRICT y0, const uint8_t* LJ_RESTRICT y1, uint32_t xs,
                                                const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                                                PackedRowWriter<NT>& w0, PackedRowWriter<NT>& w1) noexcept {
    const __m512i cb = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cb_cur + xs)));
    const __m512i cr = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cr_cur + xs)));
    __m512i dr, dg, db;
    ycbcr32_chroma_deltas_avx512(cb, cr, dr, dg, db);

    const __m512i low_mask = _mm512_set1_epi16(0x00FF);
    const uint32_t ox = xs * 2u;

    const __m512i y0_64  = _mm512_loadu_si512(y0 + ox);
    const __m512i y0_ev  = _mm512_and_si512(y0_64, low_mask);
    const __m512i y0_od  = _mm512_srli_epi16(y0_64, 8);
    store_64px_packed_fmt<Fmt, NT, true>(
        _mm512_add_epi16(y0_ev, dr), _mm512_add_epi16(y0_od, dr),
        _mm512_add_epi16(y0_ev, dg), _mm512_add_epi16(y0_od, dg),
        _mm512_add_epi16(y0_ev, db), _mm512_add_epi16(y0_od, db), w0);

    const __m512i y1_64  = _mm512_loadu_si512(y1 + ox);
    const __m512i y1_ev  = _mm512_and_si512(y1_64, low_mask);
    const __m512i y1_od  = _mm512_srli_epi16(y1_64, 8);
    store_64px_packed_fmt<Fmt, NT, true>(
        _mm512_add_epi16(y1_ev, dr), _mm512_add_epi16(y1_od, dr),
        _mm512_add_epi16(y1_ev, dg), _mm512_add_epi16(y1_od, dg),
        _mm512_add_epi16(y1_ev, db), _mm512_add_epi16(y1_od, db), w1);
}

template <PixelFormat Fmt, bool NT>
LJ_FORCE_INLINE void step_444_64_avx512(const uint8_t* LJ_RESTRICT y, uint32_t xs,
                                        const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                                        PackedRowWriter<NT>& writer) noexcept {
    const __m512i y_lo  = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + xs)));
    const __m512i y_hi  = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + xs + 32)));
    const __m512i cb_lo = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cb_cur + xs)));
    const __m512i cb_hi = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cb_cur + xs + 32)));
    const __m512i cr_lo = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cr_cur + xs)));
    const __m512i cr_hi = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cr_cur + xs + 32)));

    __m512i r_lo, g_lo, b_lo, r_hi, g_hi, b_hi;
    ycbcr32_i16_to_rgb32_i16(y_lo, cb_lo, cr_lo, r_lo, g_lo, b_lo);
    ycbcr32_i16_to_rgb32_i16(y_hi, cb_hi, cr_hi, r_hi, g_hi, b_hi);
    store_64px_packed_fmt<Fmt, NT>(r_lo, r_hi, g_lo, g_hi, b_lo, b_hi, writer);
}

template <PixelFormat Fmt, bool NT>
LJ_NOINLINE void fused_h2v2_fancy_to_packed_range_fmt(const uint8_t* LJ_RESTRICT y,
                                                      const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cb_nbr,
                                                      const int8_t* LJ_RESTRICT cr_cur, const int8_t* LJ_RESTRICT cr_nbr,
                                                      uint8_t* LJ_RESTRICT dst, uint32_t in_w, uint32_t out_w,
                                                      uint32_t x_begin, uint32_t x_end) noexcept {
    if (in_w == 0u || out_w == 0u || x_begin >= x_end) return;
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    uint32_t x = x_begin;

    if (in_w >= 2u && out_w >= 2u) {
        if (x_begin == 0u) {
            const int32_t s_cb0 = 3 * cb_cur[0] + cb_nbr[0];
            const int32_t s_cb1 = 3 * cb_cur[1] + cb_nbr[1];
            const int32_t s_cr0 = 3 * cr_cur[0] + cr_nbr[0];
            const int32_t s_cr1 = 3 * cr_cur[1] + cr_nbr[1];
            int8_t cb2[2]{ static_cast<int8_t>((4 * s_cb0 + 8) >> 4), static_cast<int8_t>((3 * s_cb0 + s_cb1 + 7) >> 4) };
            int8_t cr2[2]{ static_cast<int8_t>((4 * s_cr0 + 8) >> 4), static_cast<int8_t>((3 * s_cr0 + s_cr1 + 7) >> 4) };
            scalar::ycbcr_to_packed_row(y, cb2, cr2, dst, 2, Fmt);
            x = 1u;
        }
        const uint32_t max_simd_end = (x_end < in_w) ? x_end : (in_w - 1u);
        PackedRowWriter<NT> writer(dst + static_cast<size_t>(x) * 2u * bpp);
        for (; x + 32u <= max_simd_end && (x * 2u + 64u) <= out_w; x += 32u) {
            step_h2v2_fancy_32_avx512<Fmt, NT>(y, x, cb_cur, cb_nbr, cr_cur, cr_nbr, writer);
        }
        if constexpr (NT) writer.flush();
        if (x_end == in_w && x < max_simd_end && in_w >= 34u && max_simd_end * 2u <= out_w) {
            const uint32_t step_x = in_w - 33u;
            uint8_t* tail = dst + static_cast<size_t>(step_x) * 2u * bpp;
            step_h2v2_fancy_32_avx512<Fmt, false>(y, step_x, cb_cur, cb_nbr, cr_cur, cr_nbr, tail);
            x = max_simd_end;
        }
        if (x_end == in_w && x < max_simd_end) {
            if (x + 16u <= max_simd_end && (x * 2u + 32u) <= out_w) {
                detail::step_h2v2_fancy_16_avx2(y, x, cb_cur, cb_nbr, cr_cur, cr_nbr, dst, bpp, Fmt);
                x += 16u;
            } else if (in_w >= 18u && max_simd_end * 2u <= out_w) {
                detail::step_h2v2_fancy_16_avx2(y, in_w - 17u, cb_cur, cb_nbr, cr_cur, cr_nbr, dst, bpp, Fmt);
                x = max_simd_end;
            }
        }
    }

    const uint32_t tail_end = (x_end < in_w) ? x_end : in_w;
    for (; x < tail_end && (x * 2u) < out_w; ++x) {
        const uint32_t xm1 = (x == 0u) ? 0u : (x - 1u);
        const uint32_t xp1 = (x + 1u < in_w) ? (x + 1u) : (in_w - 1u);
        const int32_t s_cb0 = 3 * cb_cur[x] + cb_nbr[x];
        const int32_t s_cbL = 3 * cb_cur[xm1] + cb_nbr[xm1];
        const int32_t s_cbR = 3 * cb_cur[xp1] + cb_nbr[xp1];
        const int32_t s_cr0 = 3 * cr_cur[x] + cr_nbr[x];
        const int32_t s_crL = 3 * cr_cur[xm1] + cr_nbr[xm1];
        const int32_t s_crR = 3 * cr_cur[xp1] + cr_nbr[xp1];

        int8_t cb2[2]{ static_cast<int8_t>((3 * s_cb0 + s_cbL + 8) >> 4),
                       static_cast<int8_t>((3 * s_cb0 + s_cbR + 7) >> 4) };
        int8_t cr2[2]{ static_cast<int8_t>((3 * s_cr0 + s_crL + 8) >> 4),
                       static_cast<int8_t>((3 * s_cr0 + s_crR + 7) >> 4) };
        const uint32_t ox = x * 2u;
        const uint32_t cnt = (ox + 2u <= out_w) ? 2u : 1u;
        scalar::ycbcr_to_packed_row(y + ox, cb2, cr2, dst + static_cast<size_t>(ox) * bpp, cnt, Fmt);
    }
}

template <bool NT>
void fused_h2v2_fancy_range_avx512(const uint8_t* LJ_RESTRICT y,
                                   const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cb_nbr,
                                   const int8_t* LJ_RESTRICT cr_cur, const int8_t* LJ_RESTRICT cr_nbr,
                                   uint8_t* LJ_RESTRICT dst, uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                   uint32_t x_begin, uint32_t x_end) noexcept {
    switch (fmt) {
        case PixelFormat::RGB24:  fused_h2v2_fancy_to_packed_range_fmt<PixelFormat::RGB24, NT>(y, cb_cur, cb_nbr, cr_cur, cr_nbr, dst, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::BGR24:  fused_h2v2_fancy_to_packed_range_fmt<PixelFormat::BGR24, NT>(y, cb_cur, cb_nbr, cr_cur, cr_nbr, dst, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::RGBA32: fused_h2v2_fancy_to_packed_range_fmt<PixelFormat::RGBA32, NT>(y, cb_cur, cb_nbr, cr_cur, cr_nbr, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGRA32: fused_h2v2_fancy_to_packed_range_fmt<PixelFormat::BGRA32, NT>(y, cb_cur, cb_nbr, cr_cur, cr_nbr, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::Gray8: {
            const uint32_t px_b = x_begin * 2u;
            const uint32_t raw_e = x_end * 2u;
            const uint32_t px_e = (raw_e < out_w) ? raw_e : out_w;
            if (px_b < px_e) copy_gray_range<NT>(dst + px_b, y + px_b, px_e - px_b);
            return;
        }
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32:
            case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <PixelFormat Fmt, bool NT>
LJ_NOINLINE void fused_h2v2_fancy_pair_to_packed_range_fmt(const uint8_t* LJ_RESTRICT y0, const uint8_t* LJ_RESTRICT y1,
                                                           const int8_t* LJ_RESTRICT cb_up, const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cb_dn,
                                                           const int8_t* LJ_RESTRICT cr_up, const int8_t* LJ_RESTRICT cr_cur, const int8_t* LJ_RESTRICT cr_dn,
                                                           uint8_t* LJ_RESTRICT dst0, uint8_t* LJ_RESTRICT dst1,
                                                           uint32_t in_w, uint32_t out_w,
                                                           uint32_t x_begin, uint32_t x_end) noexcept {
    if (in_w == 0u || out_w == 0u || x_begin >= x_end) return;
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    uint32_t x = x_begin;

    if (in_w >= 2u && out_w >= 2u) {
        if (x_begin == 0u) {
            auto emit_left = [&](const int8_t* cb_nbr, const int8_t* cr_nbr, const uint8_t* y_row, uint8_t* dst_row) noexcept {
                const int32_t s_cb0 = 3 * cb_cur[0] + cb_nbr[0];
                const int32_t s_cb1 = 3 * cb_cur[1] + cb_nbr[1];
                const int32_t s_cr0 = 3 * cr_cur[0] + cr_nbr[0];
                const int32_t s_cr1 = 3 * cr_cur[1] + cr_nbr[1];
                int8_t cb2[2]{ static_cast<int8_t>((4 * s_cb0 + 8) >> 4), static_cast<int8_t>((3 * s_cb0 + s_cb1 + 7) >> 4) };
                int8_t cr2[2]{ static_cast<int8_t>((4 * s_cr0 + 8) >> 4), static_cast<int8_t>((3 * s_cr0 + s_cr1 + 7) >> 4) };
                scalar::ycbcr_to_packed_row(y_row, cb2, cr2, dst_row, 2, Fmt);
            };
            emit_left(cb_up, cr_up, y0, dst0);
            emit_left(cb_dn, cr_dn, y1, dst1);
            x = 1u;
        }
        const uint32_t max_simd_end = (x_end < in_w) ? x_end : (in_w - 1u);
        PackedRowWriter<NT> w0(dst0 + static_cast<size_t>(x) * 2u * bpp);
        PackedRowWriter<NT> w1(dst1 + static_cast<size_t>(x) * 2u * bpp);
        for (; x + 32u <= max_simd_end && (x * 2u + 64u) <= out_w; x += 32u) {
            step_h2v2_fancy_pair_32_avx512<Fmt, NT>(y0, y1, x, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, w0, w1);
        }
        if constexpr (NT) {
            w0.flush();
            w1.flush();
        }
        if (x_end == in_w && x < max_simd_end && in_w >= 34u && max_simd_end * 2u <= out_w) {
            const uint32_t step_x = in_w - 33u;
            uint8_t* tail0 = dst0 + static_cast<size_t>(step_x) * 2u * bpp;
            uint8_t* tail1 = dst1 + static_cast<size_t>(step_x) * 2u * bpp;
            step_h2v2_fancy_pair_32_avx512<Fmt, false>(y0, y1, step_x, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, tail0, tail1);
            x = max_simd_end;
        }
        if (x_end == in_w && x < max_simd_end) {
            if (x + 16u <= max_simd_end && (x * 2u + 32u) <= out_w) {
                detail::step_h2v2_fancy_pair_16_avx2(y0, y1, x, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, dst0, dst1, bpp, Fmt);
                x += 16u;
            } else if (in_w >= 18u && max_simd_end * 2u <= out_w) {
                detail::step_h2v2_fancy_pair_16_avx2(y0, y1, in_w - 17u, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, dst0, dst1, bpp, Fmt);
                x = max_simd_end;
            }
        }
    }

    const uint32_t tail_end = (x_end < in_w) ? x_end : in_w;
    for (; x < tail_end && (x * 2u) < out_w; ++x) {
        const uint32_t xm1 = (x == 0u) ? 0u : (x - 1u);
        const uint32_t xp1 = (x + 1u < in_w) ? (x + 1u) : (in_w - 1u);
        const uint32_t ox = x * 2u;
        const uint32_t cnt = (ox + 2u <= out_w) ? 2u : 1u;
        const size_t dst_off = static_cast<size_t>(ox) * bpp;
        auto emit_tail = [&](const int8_t* cb_nbr, const int8_t* cr_nbr, const uint8_t* y_row, uint8_t* dst_row) noexcept {
            const int32_t s_cb0 = 3 * cb_cur[x] + cb_nbr[x];
            const int32_t s_cbL = 3 * cb_cur[xm1] + cb_nbr[xm1];
            const int32_t s_cbR = 3 * cb_cur[xp1] + cb_nbr[xp1];
            const int32_t s_cr0 = 3 * cr_cur[x] + cr_nbr[x];
            const int32_t s_crL = 3 * cr_cur[xm1] + cr_nbr[xm1];
            const int32_t s_crR = 3 * cr_cur[xp1] + cr_nbr[xp1];
            int8_t cb2[2]{ static_cast<int8_t>((3 * s_cb0 + s_cbL + 8) >> 4),
                           static_cast<int8_t>((3 * s_cb0 + s_cbR + 7) >> 4) };
            int8_t cr2[2]{ static_cast<int8_t>((3 * s_cr0 + s_crL + 8) >> 4),
                           static_cast<int8_t>((3 * s_cr0 + s_crR + 7) >> 4) };
            scalar::ycbcr_to_packed_row(y_row + ox, cb2, cr2, dst_row + dst_off, cnt, Fmt);
        };
        emit_tail(cb_up, cr_up, y0, dst0);
        emit_tail(cb_dn, cr_dn, y1, dst1);
    }
}

template <bool NT>
void fused_h2v2_fancy_pair_range_avx512(const uint8_t* LJ_RESTRICT y0, const uint8_t* LJ_RESTRICT y1,
                                        const int8_t* LJ_RESTRICT cb_up, const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cb_dn,
                                        const int8_t* LJ_RESTRICT cr_up, const int8_t* LJ_RESTRICT cr_cur, const int8_t* LJ_RESTRICT cr_dn,
                                        uint8_t* LJ_RESTRICT dst0, uint8_t* LJ_RESTRICT dst1,
                                        uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                        uint32_t x_begin, uint32_t x_end) noexcept {
    switch (fmt) {
        case PixelFormat::RGB24:  fused_h2v2_fancy_pair_to_packed_range_fmt<PixelFormat::RGB24, NT>(y0, y1, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, dst0, dst1, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::BGR24:  fused_h2v2_fancy_pair_to_packed_range_fmt<PixelFormat::BGR24, NT>(y0, y1, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, dst0, dst1, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::RGBA32: fused_h2v2_fancy_pair_to_packed_range_fmt<PixelFormat::RGBA32, NT>(y0, y1, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, dst0, dst1, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGRA32: fused_h2v2_fancy_pair_to_packed_range_fmt<PixelFormat::BGRA32, NT>(y0, y1, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, dst0, dst1, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::Gray8: {
            const uint32_t px_b = x_begin * 2u;
            const uint32_t raw_e = x_end * 2u;
            const uint32_t px_e = (raw_e < out_w) ? raw_e : out_w;
            if (px_b < px_e) {
                copy_gray_range<NT>(dst0 + px_b, y0 + px_b, px_e - px_b);
                copy_gray_range<NT>(dst1 + px_b, y1 + px_b, px_e - px_b);
            }
            return;
        }
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32:
            case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <PixelFormat Fmt, bool NT>
LJ_NOINLINE void fused_h2v1_fancy_to_packed_range_fmt(const uint8_t* LJ_RESTRICT y,
                                                      const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                                                      uint8_t* LJ_RESTRICT dst, uint32_t in_w, uint32_t out_w,
                                                      uint32_t x_begin, uint32_t x_end) noexcept {
    if (in_w == 0u || out_w == 0u || x_begin >= x_end) return;
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    uint32_t x = x_begin;

    if (in_w >= 2u && out_w >= 2u) {
        if (x_begin == 0u) {
            int8_t cb2[2]{ cb_cur[0], static_cast<int8_t>((3 * cb_cur[0] + cb_cur[1] + 2) >> 2) };
            int8_t cr2[2]{ cr_cur[0], static_cast<int8_t>((3 * cr_cur[0] + cr_cur[1] + 2) >> 2) };
            scalar::ycbcr_to_packed_row(y, cb2, cr2, dst, 2, Fmt);
            x = 1u;
        }
        const uint32_t max_simd_end = (x_end < in_w) ? x_end : (in_w - 1u);
        PackedRowWriter<NT> writer(dst + static_cast<size_t>(x) * 2u * bpp);
        for (; x + 32u <= max_simd_end && (x * 2u + 64u) <= out_w; x += 32u) {
            step_h2v1_fancy_32_avx512<Fmt, NT>(y, x, cb_cur, cr_cur, writer);
        }
        if constexpr (NT) writer.flush();
        if (x_end == in_w && x < max_simd_end && in_w >= 34u && max_simd_end * 2u <= out_w) {
            const uint32_t step_x = in_w - 33u;
            uint8_t* tail = dst + static_cast<size_t>(step_x) * 2u * bpp;
            step_h2v1_fancy_32_avx512<Fmt, false>(y, step_x, cb_cur, cr_cur, tail);
            x = max_simd_end;
        }
        if (x_end == in_w && x < max_simd_end) {
            if (x + 16u <= max_simd_end && (x * 2u + 32u) <= out_w) {
                detail::step_h2v1_fancy_16_avx2(y, x, cb_cur, cr_cur, dst, bpp, Fmt);
                x += 16u;
            } else if (in_w >= 18u && max_simd_end * 2u <= out_w) {
                detail::step_h2v1_fancy_16_avx2(y, in_w - 17u, cb_cur, cr_cur, dst, bpp, Fmt);
                x = max_simd_end;
            }
        }
    }

    const uint32_t tail_end = (x_end < in_w) ? x_end : in_w;
    for (; x < tail_end && (x * 2u) < out_w; ++x) {
        const uint32_t xm1 = (x == 0u) ? 0u : (x - 1u);
        const uint32_t xp1 = (x + 1u < in_w) ? (x + 1u) : (in_w - 1u);
        int8_t cb2[2]{
            (x == 0u) ? cb_cur[0] : static_cast<int8_t>((3 * cb_cur[x] + cb_cur[xm1] + 1) >> 2),
            (x + 1u >= in_w) ? cb_cur[x] : static_cast<int8_t>((3 * cb_cur[x] + cb_cur[xp1] + 2) >> 2)
        };
        int8_t cr2[2]{
            (x == 0u) ? cr_cur[0] : static_cast<int8_t>((3 * cr_cur[x] + cr_cur[xm1] + 1) >> 2),
            (x + 1u >= in_w) ? cr_cur[x] : static_cast<int8_t>((3 * cr_cur[x] + cr_cur[xp1] + 2) >> 2)
        };
        const uint32_t ox = x * 2u;
        const uint32_t cnt = (ox + 2u <= out_w) ? 2u : 1u;
        scalar::ycbcr_to_packed_row(y + ox, cb2, cr2, dst + static_cast<size_t>(ox) * bpp, cnt, Fmt);
    }
}

template <bool NT>
void fused_h2v1_fancy_range_avx512(const uint8_t* LJ_RESTRICT y,
                                   const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                                   uint8_t* LJ_RESTRICT dst, uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                   uint32_t x_begin, uint32_t x_end) noexcept {
    switch (fmt) {
        case PixelFormat::RGB24:  fused_h2v1_fancy_to_packed_range_fmt<PixelFormat::RGB24, NT>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::BGR24:  fused_h2v1_fancy_to_packed_range_fmt<PixelFormat::BGR24, NT>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::RGBA32: fused_h2v1_fancy_to_packed_range_fmt<PixelFormat::RGBA32, NT>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGRA32: fused_h2v1_fancy_to_packed_range_fmt<PixelFormat::BGRA32, NT>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::Gray8: {
            const uint32_t px_b = x_begin * 2u;
            const uint32_t raw_e = x_end * 2u;
            const uint32_t px_e = (raw_e < out_w) ? raw_e : out_w;
            if (px_b < px_e) copy_gray_range<NT>(dst + px_b, y + px_b, px_e - px_b);
            return;
        }
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32:
            case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <PixelFormat Fmt, bool NT>
LJ_NOINLINE void fused_h2_box_to_packed_range_fmt(const uint8_t* LJ_RESTRICT y,
                                                  const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                                                  uint8_t* LJ_RESTRICT dst, uint32_t in_w, uint32_t out_w,
                                                  uint32_t x_begin, uint32_t x_end) noexcept {
    if (in_w == 0u || out_w == 0u || x_begin >= x_end) return;
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    uint32_t x = x_begin;
    const uint32_t lim = (x_end < in_w) ? x_end : in_w;

    PackedRowWriter<NT> writer(dst + static_cast<size_t>(x) * 2u * bpp);
    for (; x + 32u <= lim && (x * 2u + 64u) <= out_w; x += 32u) {
        step_h2_box_32_avx512<Fmt, NT>(y, x, cb_cur, cr_cur, writer);
    }
    if constexpr (NT) writer.flush();
    if (x_end == in_w && x < lim && in_w >= 32u && in_w * 2u <= out_w) {
        const uint32_t step_x = in_w - 32u;
        uint8_t* tail = dst + static_cast<size_t>(step_x) * 2u * bpp;
        step_h2_box_32_avx512<Fmt, false>(y, step_x, cb_cur, cr_cur, tail);
        x = lim;
    }
    if (x_end == in_w && x < lim) {
        if (x + 16u <= lim && (x * 2u + 32u) <= out_w) {
            detail::step_h2_box_16_avx2(y, x, cb_cur, cr_cur, dst, bpp, Fmt);
            x += 16u;
        } else if (in_w >= 16u && in_w * 2u <= out_w) {
            detail::step_h2_box_16_avx2(y, in_w - 16u, cb_cur, cr_cur, dst, bpp, Fmt);
            x = lim;
        }
    }

    for (; x < lim && (x * 2u) < out_w; ++x) {
        int8_t cb2[2]{ cb_cur[x], cb_cur[x] };
        int8_t cr2[2]{ cr_cur[x], cr_cur[x] };
        const uint32_t ox = x * 2u;
        const uint32_t cnt = (ox + 2u <= out_w) ? 2u : 1u;
        scalar::ycbcr_to_packed_row(y + ox, cb2, cr2, dst + static_cast<size_t>(ox) * bpp, cnt, Fmt);
    }
}

template <bool NT>
void fused_h2_box_range_avx512(const uint8_t* LJ_RESTRICT y,
                               const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                               uint8_t* LJ_RESTRICT dst, uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                               uint32_t x_begin, uint32_t x_end) noexcept {
    switch (fmt) {
        case PixelFormat::RGB24:  fused_h2_box_to_packed_range_fmt<PixelFormat::RGB24, NT>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::BGR24:  fused_h2_box_to_packed_range_fmt<PixelFormat::BGR24, NT>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::RGBA32: fused_h2_box_to_packed_range_fmt<PixelFormat::RGBA32, NT>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGRA32: fused_h2_box_to_packed_range_fmt<PixelFormat::BGRA32, NT>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::Gray8: {
            const uint32_t px_b = x_begin * 2u;
            const uint32_t raw_e = x_end * 2u;
            const uint32_t px_e = (raw_e < out_w) ? raw_e : out_w;
            if (px_b < px_e) copy_gray_range<NT>(dst + px_b, y + px_b, px_e - px_b);
            return;
        }
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32:
            case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <PixelFormat Fmt, bool NT>
LJ_NOINLINE void fused_h2v2_box_pair_to_packed_range_fmt(const uint8_t* LJ_RESTRICT y0, const uint8_t* LJ_RESTRICT y1,
                                                        const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                                                        uint8_t* LJ_RESTRICT dst0, uint8_t* LJ_RESTRICT dst1,
                                                        uint32_t in_w, uint32_t out_w,
                                                        uint32_t x_begin, uint32_t x_end) noexcept {
    if (in_w == 0u || out_w == 0u || x_begin >= x_end) return;
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    uint32_t x = x_begin;
    const uint32_t lim = (x_end < in_w) ? x_end : in_w;

    PackedRowWriter<NT> w0(dst0 + static_cast<size_t>(x) * 2u * bpp);
    PackedRowWriter<NT> w1(dst1 + static_cast<size_t>(x) * 2u * bpp);
    for (; x + 32u <= lim && (x * 2u + 64u) <= out_w; x += 32u) {
        step_h2_box_pair_32_avx512<Fmt, NT>(y0, y1, x, cb_cur, cr_cur, w0, w1);
    }
    if constexpr (NT) {
        w0.flush();
        w1.flush();
    }
    if (x_end == in_w && x < lim && in_w >= 32u && in_w * 2u <= out_w) {
        const uint32_t step_x = in_w - 32u;
        uint8_t* tail0 = dst0 + static_cast<size_t>(step_x) * 2u * bpp;
        uint8_t* tail1 = dst1 + static_cast<size_t>(step_x) * 2u * bpp;
        step_h2_box_pair_32_avx512<Fmt, false>(y0, y1, step_x, cb_cur, cr_cur, tail0, tail1);
        x = lim;
    }
    if (x_end == in_w && x < lim) {
        if (x + 16u <= lim && (x * 2u + 32u) <= out_w) {
            detail::step_h2_box_16_avx2(y0, x, cb_cur, cr_cur, dst0, bpp, Fmt);
            detail::step_h2_box_16_avx2(y1, x, cb_cur, cr_cur, dst1, bpp, Fmt);
            x += 16u;
        } else if (in_w >= 16u && in_w * 2u <= out_w) {
            detail::step_h2_box_16_avx2(y0, in_w - 16u, cb_cur, cr_cur, dst0, bpp, Fmt);
            detail::step_h2_box_16_avx2(y1, in_w - 16u, cb_cur, cr_cur, dst1, bpp, Fmt);
            x = lim;
        }
    }

    for (; x < lim && (x * 2u) < out_w; ++x) {
        int8_t cb2[2]{ cb_cur[x], cb_cur[x] };
        int8_t cr2[2]{ cr_cur[x], cr_cur[x] };
        const uint32_t ox = x * 2u;
        const uint32_t cnt = (ox + 2u <= out_w) ? 2u : 1u;
        const size_t dst_off = static_cast<size_t>(ox) * bpp;
        scalar::ycbcr_to_packed_row(y0 + ox, cb2, cr2, dst0 + dst_off, cnt, Fmt);
        scalar::ycbcr_to_packed_row(y1 + ox, cb2, cr2, dst1 + dst_off, cnt, Fmt);
    }
}

template <bool NT>
void fused_h2v2_box_pair_range_avx512(const uint8_t* LJ_RESTRICT y0, const uint8_t* LJ_RESTRICT y1,
                                      const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                                      uint8_t* LJ_RESTRICT dst0, uint8_t* LJ_RESTRICT dst1,
                                      uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                      uint32_t x_begin, uint32_t x_end) noexcept {
    switch (fmt) {
        case PixelFormat::RGB24:  fused_h2v2_box_pair_to_packed_range_fmt<PixelFormat::RGB24, NT>(y0, y1, cb_cur, cr_cur, dst0, dst1, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::BGR24:  fused_h2v2_box_pair_to_packed_range_fmt<PixelFormat::BGR24, NT>(y0, y1, cb_cur, cr_cur, dst0, dst1, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::RGBA32: fused_h2v2_box_pair_to_packed_range_fmt<PixelFormat::RGBA32, NT>(y0, y1, cb_cur, cr_cur, dst0, dst1, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGRA32: fused_h2v2_box_pair_to_packed_range_fmt<PixelFormat::BGRA32, NT>(y0, y1, cb_cur, cr_cur, dst0, dst1, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::Gray8: {
            const uint32_t px_b = x_begin * 2u;
            const uint32_t raw_e = x_end * 2u;
            const uint32_t px_e = (raw_e < out_w) ? raw_e : out_w;
            if (px_b < px_e) {
                copy_gray_range<NT>(dst0 + px_b, y0 + px_b, px_e - px_b);
                copy_gray_range<NT>(dst1 + px_b, y1 + px_b, px_e - px_b);
            }
            return;
        }
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32:
            case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <PixelFormat Fmt, bool NT>
LJ_NOINLINE void ycbcr_444_to_packed_range_fmt(const uint8_t* LJ_RESTRICT y,
                                               const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                                               uint8_t* LJ_RESTRICT dst, uint32_t out_w,
                                               uint32_t x_begin, uint32_t x_end) noexcept {
    if (out_w == 0u || x_begin >= x_end) return;
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    const uint32_t lim = (x_end < out_w) ? x_end : out_w;
    uint32_t x = x_begin;

    PackedRowWriter<NT> writer(dst + static_cast<size_t>(x) * bpp);
    for (; x + 64u <= lim; x += 64u) {
        step_444_64_avx512<Fmt, NT>(y, x, cb_cur, cr_cur, writer);
    }
    if constexpr (NT) writer.flush();
    // Direct IDCT may have bypassed the component strips before x_begin.
    if (x_end >= out_w && x < lim && out_w >= 64u && out_w - 64u >= x_begin) {
        const uint32_t step_x = out_w - 64u;
        uint8_t* tail = dst + static_cast<size_t>(step_x) * bpp;
        step_444_64_avx512<Fmt, false>(y, step_x, cb_cur, cr_cur, tail);
        x = lim;
    }
    if (x < lim) {
        scalar::ycbcr_to_packed_row(y + x, cb_cur + x, cr_cur + x,
                                    dst + static_cast<size_t>(x) * bpp, lim - x, Fmt);
    }
}

template <bool NT>
void ycbcr_444_range_avx512(const uint8_t* LJ_RESTRICT y,
                            const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                            uint8_t* LJ_RESTRICT dst, uint32_t out_w, PixelFormat fmt,
                            uint32_t x_begin, uint32_t x_end) noexcept {
    switch (fmt) {
        case PixelFormat::RGB24:  ycbcr_444_to_packed_range_fmt<PixelFormat::RGB24, NT>(y, cb_cur, cr_cur, dst, out_w, x_begin, x_end);  return;
        case PixelFormat::BGR24:  ycbcr_444_to_packed_range_fmt<PixelFormat::BGR24, NT>(y, cb_cur, cr_cur, dst, out_w, x_begin, x_end);  return;
        case PixelFormat::RGBA32: ycbcr_444_to_packed_range_fmt<PixelFormat::RGBA32, NT>(y, cb_cur, cr_cur, dst, out_w, x_begin, x_end); return;
        case PixelFormat::BGRA32: ycbcr_444_to_packed_range_fmt<PixelFormat::BGRA32, NT>(y, cb_cur, cr_cur, dst, out_w, x_begin, x_end); return;
        case PixelFormat::Gray8:
            if (x_begin < x_end) {
                const uint32_t lim = (x_end < out_w) ? x_end : out_w;
                if (x_begin < lim) copy_gray_range<NT>(dst + x_begin, y + x_begin, lim - x_begin);
            }
            return;
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32:
            case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <bool NT>
void gray_to_packed_range_avx512(const uint8_t* LJ_RESTRICT y, uint8_t* LJ_RESTRICT dst,
                                 uint32_t out_w, PixelFormat fmt,
                                 uint32_t x_begin, uint32_t x_end) noexcept {
    const uint32_t lim = (x_end < out_w) ? x_end : out_w;
    if (x_begin >= lim) return;
    if (fmt == PixelFormat::Gray8) {
        copy_gray_range<NT>(dst + x_begin, y + x_begin, lim - x_begin);
        return;
    }
    uint32_t x = x_begin;
    if (fmt == PixelFormat::RGB24 || fmt == PixelFormat::BGR24) {
        alignas(64) static const uint8_t kG0[64] = {
             0, 0, 0,  1, 1, 1,  2, 2, 2,  3, 3, 3,  4, 4, 4,  5, 5, 5,  6, 6, 6,  7, 7, 7,
             8, 8, 8,  9, 9, 9, 10,10,10, 11,11,11, 12,12,12, 13,13,13, 14,14,14, 15,15,15,
            16,16,16, 17,17,17, 18,18,18, 19,19,19, 20,20,20, 21
        };
        alignas(64) static const uint8_t kG1[64] = {
            21,21, 22,22,22, 23,23,23, 24,24,24, 25,25,25, 26,26,26, 27,27,27, 28,28,28,
            29,29,29, 30,30,30, 31,31,31, 32,32,32, 33,33,33, 34,34,34, 35,35,35, 36,36,36,
            37,37,37, 38,38,38, 39,39,39, 40,40,40, 41,41,41, 42,42
        };
        alignas(64) static const uint8_t kG2[64] = {
            42, 43,43,43, 44,44,44, 45,45,45, 46,46,46, 47,47,47, 48,48,48, 49,49,49, 50,50,50,
            51,51,51, 52,52,52, 53,53,53, 54,54,54, 55,55,55, 56,56,56, 57,57,57, 58,58,58,
            59,59,59, 60,60,60, 61,61,61, 62,62,62, 63,63,63
        };
        const __m512i g0 = _mm512_load_si512(kG0);
        const __m512i g1 = _mm512_load_si512(kG1);
        const __m512i g2 = _mm512_load_si512(kG2);
        PackedRowWriter<NT> writer(dst + static_cast<size_t>(x) * 3u);
        while (x + 64u <= lim) {
            const __m512i yv = _mm512_loadu_si512(y + x);
            write_zmm<NT>(writer, _mm512_permutexvar_epi8(g0, yv));
            write_zmm<NT>(writer, _mm512_permutexvar_epi8(g1, yv));
            write_zmm<NT>(writer, _mm512_permutexvar_epi8(g2, yv));
            x += 64u;
        }
        if constexpr (NT) writer.flush();
    } else if (fmt == PixelFormat::RGBA32 || fmt == PixelFormat::BGRA32) {
        const __m512i c_rep = _mm512_set1_epi32(0x00010101);
        const __m512i c_ff  = _mm512_set1_epi32(static_cast<int32_t>(0xFF000000u));
        PackedRowWriter<NT> writer(dst + static_cast<size_t>(x) * 4u);
        while (x + 16u <= lim) {
            const __m512i y32 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y + x)));
            const __m512i px  = _mm512_or_si512(_mm512_mullo_epi32(y32, c_rep), c_ff);
            write_zmm<NT>(writer, px);
            x += 16u;
        }
        if constexpr (NT) writer.flush();
    }
    if (x < lim) {
        const uint32_t bpp = (fmt == PixelFormat::RGB24 || fmt == PixelFormat::BGR24) ? 3u : 4u;
        scalar::gray_to_packed_row(y + x, dst + static_cast<size_t>(x) * bpp, lim - x, fmt);
    }
}

constexpr uint32_t kPlanarVectorBytes = 64u;

template <bool Chroma>
static inline uint32_t stream_planar_vectors(const uint8_t* LJ_RESTRICT src, uint8_t* LJ_RESTRICT dst,
                                            uint32_t width) noexcept {
    // The caller has at least one vector's worth of samples, so the prefix always fits.
    constexpr uint32_t mask = kPlanarVectorBytes - 1u;
    const uint32_t misalignment = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst) & mask);
    const uint32_t prefix = (kPlanarVectorBytes - misalignment) & mask;
    if constexpr (Chroma) {
        for (uint32_t i = 0; i < prefix; ++i) dst[i] = static_cast<uint8_t>(src[i] ^ 0x80u);
    } else {
        std::memcpy(dst, src, prefix);
    }
    uint32_t x = prefix;
    for (; width - x >= kPlanarVectorBytes; x += kPlanarVectorBytes) {
        __m512i v = _mm512_loadu_si512(src + x);
        if constexpr (Chroma) v = _mm512_xor_si512(v, _mm512_set1_epi8(static_cast<char>(0x80)));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + x), v);
    }
    return x;
}

static inline void emit_planar_y_row(const uint8_t* LJ_RESTRICT src, uint8_t* LJ_RESTRICT dst,
                                     uint32_t width, bool use_nt) noexcept {
    uint32_t x = 0;
    if (use_nt && width >= kPlanarVectorBytes) x = stream_planar_vectors<false>(src, dst, width);
    std::memcpy(dst + x, src + x, width - x);
}

static inline void emit_planar_c_row(const int8_t* LJ_RESTRICT src, uint8_t* LJ_RESTRICT dst,
                                     uint32_t width, bool use_nt) noexcept {
    // Signed IDCT samples are already saturated. Flipping the sign bit restores the unsigned sample.
    const auto* bytes = reinterpret_cast<const uint8_t*>(src);
    uint32_t x = 0;
    if (use_nt && width >= kPlanarVectorBytes) {
        x = stream_planar_vectors<true>(bytes, dst, width);
    } else {
        const __m512i sign = _mm512_set1_epi8(static_cast<char>(0x80));
        for (; width - x >= 64u; x += 64u) {
            _mm512_storeu_si512(dst + x, _mm512_xor_si512(_mm512_loadu_si512(bytes + x), sign));
        }
    }
    const __m128i sign128 = _mm_set1_epi8(static_cast<char>(0x80));
    for (; width - x >= 16u; x += 16u) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bytes + x));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x), _mm_xor_si128(v, sign128));
    }
    for (; x < width; ++x) dst[x] = static_cast<uint8_t>(bytes[x] ^ 0x80u);
}

} // namespace

} // namespace litejpeg::kernels::x86
