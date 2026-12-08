// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "kernels/x86/avx2_kernels.hpp"
#include "kernels/x86/color_256_impl.hpp"
#include "kernels/x86/idct_256_impl.hpp"
#include "kernels/common/streaming_driver.hpp"
#include "kernels/common/idct_four_lane.hpp"
#include "kernels/common/idct_ifast_inl.hpp"
#include "kernels/common/row_ops_inl.hpp"
#include "kernels/scalar/scalar_kernels.hpp"

#include <immintrin.h>
#include <algorithm>
#include <bit>
#include <cstring>
#include <type_traits>

namespace litejpeg::kernels::x86 {

namespace {

// -----------------------------------------------------------------------------
// 1. AVX2 Fast 32-byte Span-Copy Unstuffer
// -----------------------------------------------------------------------------
inline void unstuff_chunk_avx2(UnstuffState& st, uint8_t* dst, size_t dst_cap,
                               size_t& out_written) noexcept {
    size_t w = 0;
    const uint8_t* s = st.src_base;

    if (st.prev_was_ff && st.src_pos < st.src_end && w < dst_cap) {
        unstuff_chunk_scalar(st, dst, dst_cap, out_written);
        return;
    }

    size_t p = st.src_pos;
    const size_t n = st.src_end;
    const __m256i v_ff = _mm256_set1_epi8(static_cast<char>(0xFF));

    while (p + 32 <= n && w + 32 <= dst_cap) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + p));
        const uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_ff)));
        if (mask == 0) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + w), v);
            w += 32;
            p += 32;
        } else {
            const uint32_t first_ff = static_cast<uint32_t>(std::countr_zero(mask));
            if (first_ff > 0) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + w), v);
                w += first_ff;
                p += first_ff;
            }
            if (p + 1 < n && s[p + 1] == 0x00u) {
                dst[w++] = 0xFFu;
                p += 2;
                continue;
            }
            st.src_pos = p;
            size_t tail_written = 0;
            unstuff_chunk_scalar(st, dst + w, dst_cap - w, tail_written);
            out_written = w + tail_written;
            return;
        }
    }

    st.src_pos = p;
    size_t tail_written = 0;
    if (!st.hit_marker && p < n && w < dst_cap) {
        unstuff_chunk_scalar(st, dst + w, dst_cap - w, tail_written);
    }
    out_written = w + tail_written;
}

LJ_FORCE_INLINE void zero_block64_avx2(int16_t* p) noexcept {
    const __m256i z = _mm256_setzero_si256();
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 0),  z);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 16), z);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 32), z);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 48), z);
}

LJ_FORCE_INLINE void init_block64_dc_avx2(int16_t* p, int16_t dc) noexcept {
    const __m256i z  = _mm256_setzero_si256();
    const __m256i v0 = _mm256_zextsi128_si256(_mm_cvtsi32_si128(static_cast<int32_t>(static_cast<uint16_t>(dc))));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 0),  v0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 16), z);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 32), z);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 48), z);
}

// -----------------------------------------------------------------------------
// 2. Fused AVX2 Color + Fancy Upsampling + Pack (LJ_NOINLINE per PixelFormat + range support)
// -----------------------------------------------------------------------------
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4324) // Align the staging buffer for streaming stores.
#endif
class NtRowStreamWriter256 {
public:
    explicit NtRowStreamWriter256(uint8_t* dst_start) noexcept
        : ptr(dst_start), head_rem(static_cast<uint32_t>((32u - (reinterpret_cast<uintptr_t>(dst_start) & 31u)) & 31u)) {}

    void append_bytes(const uint8_t* src, uint32_t len) noexcept {
        if (head_rem != 0u) {
            const uint32_t n = (std::min)(head_rem, len);
            std::memcpy(ptr, src, n);
            ptr += n;
            src += n;
            len -= n;
            head_rem -= n;
        }
        if (pos == end) {
            while (len >= 32u) {
                write_32B_fast(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)));
                src += 32u;
                len -= 32u;
            }
        }
        while (len != 0u) {
            const uint32_t n = (std::min)(len, 32u);
            std::memcpy(buf + end, src, n);
            end += n;
            src += n;
            len -= n;
            drain();
        }
    }

    LJ_FORCE_INLINE void append_ymm(__m256i v) noexcept {
        if (head_rem != 0u) {
            append_bytes(reinterpret_cast<const uint8_t*>(&v), 32u);
        } else if (pos == end) {
            write_32B_fast(v);
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf + end), v);
            end += 32u;
            drain();
        }
    }

    void flush() noexcept {
        if (end != pos) {
            const uint32_t tail = end - pos;
            std::memcpy(ptr, buf + pos, tail);
            ptr += tail;
            head_rem = 32u - tail;
        }
        pos = 0u;
        end = 0u;
    }

private:
    LJ_FORCE_INLINE void write_32B_fast(__m256i v) noexcept {
        _mm256_stream_si256(reinterpret_cast<__m256i*>(ptr), v);
        ptr += 32u;
    }

    LJ_FORCE_INLINE void drain() noexcept {
        if (end - pos >= 32u) {
            write_32B_fast(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + pos)));
            pos += 32u;
        }
        if (end > 160u) {
            end -= pos;
            std::memmove(buf, buf + pos, end);
            pos = 0u;
        }
    }

    uint8_t* ptr;
    uint32_t head_rem;
    alignas(32) uint8_t buf[256];
    uint32_t pos = 0u;
    uint32_t end = 0u;
};
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

template <bool NT>
using PackedRowWriter256 = std::conditional_t<NT, NtRowStreamWriter256, detail::DirectStoreWriter256>;

template <bool NT>
LJ_FORCE_INLINE void copy_gray_range_avx2(uint8_t* dst, const uint8_t* src, uint32_t count) noexcept {
    if constexpr (NT) {
        NtRowStreamWriter256 writer(dst);
        writer.append_bytes(src, count);
        writer.flush();
    } else {
        std::memcpy(dst, src, count);
    }
}

template <PixelFormat Fmt, bool NT>
LJ_NOINLINE void fused_h2v2_fancy_to_packed_range_avx2_fmt(const uint8_t* LJ_RESTRICT y,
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
        PackedRowWriter256<NT> writer{dst + static_cast<size_t>(x * 2u) * bpp};
        const uint32_t max_simd_end = (x_end < in_w) ? x_end : (in_w - 1u);
        for (;;) {
            uint32_t step_x = x;
            bool last_overlap = false;
            if (x + 16u <= max_simd_end && (x * 2u + 32u) <= out_w) {
                // Full 16-chroma step
            } else {
                if constexpr (!NT) {
                    if (x_end == in_w && x < max_simd_end && in_w >= 18u && max_simd_end * 2u <= out_w) {
                        step_x = in_w - 17u;
                        last_overlap = true;
                    }
                }
                if (!last_overlap) break;
            }
            if constexpr (NT) {
                detail::emit_step_h2v2_fancy_16_avx2(y, step_x, cb_cur, cb_nbr, cr_cur, cr_nbr, writer, Fmt);
            } else {
                detail::DirectStoreWriter256 rw{dst + static_cast<size_t>(step_x * 2u) * bpp};
                detail::emit_step_h2v2_fancy_16_avx2(y, step_x, cb_cur, cb_nbr, cr_cur, cr_nbr, rw, Fmt);
            }
            if (last_overlap) {
                x = max_simd_end;
                break;
            }
            x += 16u;
        }
        if constexpr (NT) writer.flush();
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

template <bool NT = false>
void fused_h2v2_fancy_range_avx2(const uint8_t* LJ_RESTRICT y,
                                 const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cb_nbr,
                                 const int8_t* LJ_RESTRICT cr_cur, const int8_t* LJ_RESTRICT cr_nbr,
                                 uint8_t* LJ_RESTRICT dst, uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                 uint32_t x_begin, uint32_t x_end) noexcept {
    switch (fmt) {
        case PixelFormat::RGB24:  fused_h2v2_fancy_to_packed_range_avx2_fmt<PixelFormat::RGB24, NT>(y, cb_cur, cb_nbr, cr_cur, cr_nbr, dst, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::BGR24:  fused_h2v2_fancy_to_packed_range_avx2_fmt<PixelFormat::BGR24, NT>(y, cb_cur, cb_nbr, cr_cur, cr_nbr, dst, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::RGBA32: fused_h2v2_fancy_to_packed_range_avx2_fmt<PixelFormat::RGBA32, NT>(y, cb_cur, cb_nbr, cr_cur, cr_nbr, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGRA32: fused_h2v2_fancy_to_packed_range_avx2_fmt<PixelFormat::BGRA32, NT>(y, cb_cur, cb_nbr, cr_cur, cr_nbr, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::Gray8: {
            const uint32_t px_b = x_begin * 2u;
            const uint32_t raw_e = x_end * 2u;
            const uint32_t px_e = (raw_e < out_w) ? raw_e : out_w;
            if (px_b < px_e) copy_gray_range_avx2<NT>(dst + px_b, y + px_b, px_e - px_b);
            return;
        }
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32:
            case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <PixelFormat Fmt, bool NT>
LJ_NOINLINE void fused_h2v2_fancy_pair_to_packed_range_avx2_fmt(const uint8_t* LJ_RESTRICT y0, const uint8_t* LJ_RESTRICT y1,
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
            auto emit_left = [&](const int8_t* cb_nbr, const int8_t* cr_nbr, const uint8_t* y_row, uint8_t* dst_row) {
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
        PackedRowWriter256<NT> w0{dst0 + static_cast<size_t>(x * 2u) * bpp};
        PackedRowWriter256<NT> w1{dst1 + static_cast<size_t>(x * 2u) * bpp};
        const uint32_t max_simd_end = (x_end < in_w) ? x_end : (in_w - 1u);
        for (;;) {
            uint32_t step_x = x;
            bool last_overlap = false;
            if (x + 16u <= max_simd_end && (x * 2u + 32u) <= out_w) {
                // Full 16-chroma pair step
            } else {
                if constexpr (!NT) {
                    if (x_end == in_w && x < max_simd_end && in_w >= 18u && max_simd_end * 2u <= out_w) {
                        step_x = in_w - 17u;
                        last_overlap = true;
                    }
                }
                if (!last_overlap) break;
            }
            if constexpr (NT) {
                detail::emit_step_h2v2_fancy_pair_16_avx2(
                    y0, y1, step_x, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, w0, w1, Fmt);
            } else {
                const size_t off = static_cast<size_t>(step_x * 2u) * bpp;
                detail::DirectStoreWriter256 rw0{dst0 + off};
                detail::DirectStoreWriter256 rw1{dst1 + off};
                detail::emit_step_h2v2_fancy_pair_16_avx2(
                    y0, y1, step_x, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, rw0, rw1, Fmt);
            }
            if (last_overlap) {
                x = max_simd_end;
                break;
            }
            x += 16u;
        }
        if constexpr (NT) {
            w0.flush();
            w1.flush();
        }
    }

    const uint32_t tail_end = (x_end < in_w) ? x_end : in_w;
    for (; x < tail_end && (x * 2u) < out_w; ++x) {
        const uint32_t xm1 = (x == 0u) ? 0u : (x - 1u);
        const uint32_t xp1 = (x + 1u < in_w) ? (x + 1u) : (in_w - 1u);
        const uint32_t ox = x * 2u;
        const uint32_t cnt = (ox + 2u <= out_w) ? 2u : 1u;
        const size_t dst_off = static_cast<size_t>(ox) * bpp;
        auto emit_tail = [&](const int8_t* cb_nbr, const int8_t* cr_nbr, const uint8_t* y_row, uint8_t* dst_row) {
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

template <bool NT = false>
void fused_h2v2_fancy_pair_range_avx2(const uint8_t* LJ_RESTRICT y0, const uint8_t* LJ_RESTRICT y1,
                                      const int8_t* LJ_RESTRICT cb_up, const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cb_dn,
                                      const int8_t* LJ_RESTRICT cr_up, const int8_t* LJ_RESTRICT cr_cur, const int8_t* LJ_RESTRICT cr_dn,
                                      uint8_t* LJ_RESTRICT dst0, uint8_t* LJ_RESTRICT dst1,
                                      uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                      uint32_t x_begin, uint32_t x_end) noexcept {
    switch (fmt) {
        case PixelFormat::RGB24:  fused_h2v2_fancy_pair_to_packed_range_avx2_fmt<PixelFormat::RGB24, NT>(y0, y1, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, dst0, dst1, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::BGR24:  fused_h2v2_fancy_pair_to_packed_range_avx2_fmt<PixelFormat::BGR24, NT>(y0, y1, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, dst0, dst1, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::RGBA32: fused_h2v2_fancy_pair_to_packed_range_avx2_fmt<PixelFormat::RGBA32, NT>(y0, y1, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, dst0, dst1, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGRA32: fused_h2v2_fancy_pair_to_packed_range_avx2_fmt<PixelFormat::BGRA32, NT>(y0, y1, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, dst0, dst1, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::Gray8: {
            const uint32_t px_b = x_begin * 2u;
            const uint32_t raw_e = x_end * 2u;
            const uint32_t px_e = (raw_e < out_w) ? raw_e : out_w;
            if (px_b < px_e) {
                copy_gray_range_avx2<NT>(dst0 + px_b, y0 + px_b, px_e - px_b);
                copy_gray_range_avx2<NT>(dst1 + px_b, y1 + px_b, px_e - px_b);
            }
            return;
        }
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32:
            case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <PixelFormat Fmt, bool NT>
LJ_NOINLINE void fused_h2v1_fancy_to_packed_range_avx2_fmt(const uint8_t* LJ_RESTRICT y,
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
        PackedRowWriter256<NT> writer{dst + static_cast<size_t>(x * 2u) * bpp};
        const uint32_t max_simd_end = (x_end < in_w) ? x_end : (in_w - 1u);
        for (;;) {
            uint32_t step_x = x;
            bool last_overlap = false;
            if (x + 16u <= max_simd_end && (x * 2u + 32u) <= out_w) {
                // Full 16-chroma step
            } else {
                if constexpr (!NT) {
                    if (x_end == in_w && x < max_simd_end && in_w >= 18u && max_simd_end * 2u <= out_w) {
                        step_x = in_w - 17u;
                        last_overlap = true;
                    }
                }
                if (!last_overlap) break;
            }
            if constexpr (NT) {
                detail::emit_step_h2v1_fancy_16_avx2(y, step_x, cb_cur, cr_cur, writer, Fmt);
            } else {
                detail::DirectStoreWriter256 rw{dst + static_cast<size_t>(step_x * 2u) * bpp};
                detail::emit_step_h2v1_fancy_16_avx2(y, step_x, cb_cur, cr_cur, rw, Fmt);
            }
            if (last_overlap) {
                x = max_simd_end;
                break;
            }
            x += 16u;
        }
        if constexpr (NT) writer.flush();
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

template <bool NT = false>
void fused_h2v1_fancy_range_avx2(const uint8_t* LJ_RESTRICT y,
                                 const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                                 uint8_t* LJ_RESTRICT dst, uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                 uint32_t x_begin, uint32_t x_end) noexcept {
    switch (fmt) {
        case PixelFormat::RGB24:  fused_h2v1_fancy_to_packed_range_avx2_fmt<PixelFormat::RGB24, NT>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::BGR24:  fused_h2v1_fancy_to_packed_range_avx2_fmt<PixelFormat::BGR24, NT>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::RGBA32: fused_h2v1_fancy_to_packed_range_avx2_fmt<PixelFormat::RGBA32, NT>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGRA32: fused_h2v1_fancy_to_packed_range_avx2_fmt<PixelFormat::BGRA32, NT>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::Gray8: {
            const uint32_t px_b = x_begin * 2u;
            const uint32_t raw_e = x_end * 2u;
            const uint32_t px_e = (raw_e < out_w) ? raw_e : out_w;
            if (px_b < px_e) copy_gray_range_avx2<NT>(dst + px_b, y + px_b, px_e - px_b);
            return;
        }
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32:
            case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <PixelFormat Fmt, bool NT>
LJ_NOINLINE void fused_h2_box_to_packed_range_avx2_fmt(const uint8_t* LJ_RESTRICT y,
                                                       const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                                                       uint8_t* LJ_RESTRICT dst, uint32_t in_w, uint32_t out_w,
                                                       uint32_t x_begin, uint32_t x_end) noexcept {
    if (in_w == 0u || out_w == 0u || x_begin >= x_end) return;
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    const uint32_t lim = (x_end < in_w) ? x_end : in_w;
    uint32_t x = x_begin;
    PackedRowWriter256<NT> writer{dst + static_cast<size_t>(x * 2u) * bpp};
    for (;;) {
        uint32_t step_x = x;
        bool last_overlap = false;
        if (x + 16u <= lim && (x * 2u + 32u) <= out_w) {
            // Full 16-chroma step
        } else {
            if constexpr (!NT) {
                if (x_end == in_w && x < lim && in_w >= 16u && in_w * 2u <= out_w) {
                    step_x = in_w - 16u;
                    last_overlap = true;
                }
            }
            if (!last_overlap) break;
        }
        if constexpr (NT) {
            detail::emit_step_h2_box_16_avx2(y, step_x, cb_cur, cr_cur, writer, Fmt);
        } else {
            detail::DirectStoreWriter256 rw{dst + static_cast<size_t>(step_x * 2u) * bpp};
            detail::emit_step_h2_box_16_avx2(y, step_x, cb_cur, cr_cur, rw, Fmt);
        }
        if (last_overlap) {
            x = lim;
            break;
        }
        x += 16u;
    }
    if constexpr (NT) writer.flush();
    for (; x < lim && (x * 2u) < out_w; ++x) {
        int8_t cb2[2]{ cb_cur[x], cb_cur[x] };
        int8_t cr2[2]{ cr_cur[x], cr_cur[x] };
        const uint32_t ox = x * 2u;
        const uint32_t cnt = (ox + 2u <= out_w) ? 2u : 1u;
        scalar::ycbcr_to_packed_row(y + ox, cb2, cr2, dst + static_cast<size_t>(ox) * bpp, cnt, Fmt);
    }
}

template <bool NT = false>
void fused_h2_box_range_avx2(const uint8_t* LJ_RESTRICT y,
                             const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                             uint8_t* LJ_RESTRICT dst, uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                             uint32_t x_begin, uint32_t x_end) noexcept {
    switch (fmt) {
        case PixelFormat::RGB24:  fused_h2_box_to_packed_range_avx2_fmt<PixelFormat::RGB24, NT>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::BGR24:  fused_h2_box_to_packed_range_avx2_fmt<PixelFormat::BGR24, NT>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::RGBA32: fused_h2_box_to_packed_range_avx2_fmt<PixelFormat::RGBA32, NT>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGRA32: fused_h2_box_to_packed_range_avx2_fmt<PixelFormat::BGRA32, NT>(y, cb_cur, cr_cur, dst, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::Gray8: {
            const uint32_t px_b = x_begin * 2u;
            const uint32_t raw_e = x_end * 2u;
            const uint32_t px_e = (raw_e < out_w) ? raw_e : out_w;
            if (px_b < px_e) copy_gray_range_avx2<NT>(dst + px_b, y + px_b, px_e - px_b);
            return;
        }
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32:
            case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <PixelFormat Fmt, bool NT>
LJ_NOINLINE void fused_h2v2_box_pair_to_packed_range_avx2_fmt(const uint8_t* LJ_RESTRICT y0, const uint8_t* LJ_RESTRICT y1,
                                                             const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                                                             uint8_t* LJ_RESTRICT dst0, uint8_t* LJ_RESTRICT dst1,
                                                             uint32_t in_w, uint32_t out_w,
                                                             uint32_t x_begin, uint32_t x_end) noexcept {
    if (in_w == 0u || out_w == 0u || x_begin >= x_end) return;
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    const uint32_t lim = (x_end < in_w) ? x_end : in_w;
    uint32_t x = x_begin;
    PackedRowWriter256<NT> w0{dst0 + static_cast<size_t>(x * 2u) * bpp};
    PackedRowWriter256<NT> w1{dst1 + static_cast<size_t>(x * 2u) * bpp};
    for (;;) {
        uint32_t step_x = x;
        bool last_overlap = false;
        if (x + 16u <= lim && (x * 2u + 32u) <= out_w) {
            // Full 16-chroma step
        } else {
            if constexpr (!NT) {
                if (x_end == in_w && x < lim && in_w >= 16u && in_w * 2u <= out_w) {
                    step_x = in_w - 16u;
                    last_overlap = true;
                }
            }
            if (!last_overlap) break;
        }
        if constexpr (NT) {
            detail::emit_step_h2_box_pair_16_avx2(y0, y1, step_x, cb_cur, cr_cur, w0, w1, Fmt);
        } else {
            detail::DirectStoreWriter256 rw0{dst0 + static_cast<size_t>(step_x * 2u) * bpp};
            detail::DirectStoreWriter256 rw1{dst1 + static_cast<size_t>(step_x * 2u) * bpp};
            detail::emit_step_h2_box_pair_16_avx2(y0, y1, step_x, cb_cur, cr_cur, rw0, rw1, Fmt);
        }
        if (last_overlap) {
            x = lim;
            break;
        }
        x += 16u;
    }
    if constexpr (NT) {
        w0.flush();
        w1.flush();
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

template <bool NT = false>
void fused_h2v2_box_pair_range_avx2(const uint8_t* LJ_RESTRICT y0, const uint8_t* LJ_RESTRICT y1,
                                    const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                                    uint8_t* LJ_RESTRICT dst0, uint8_t* LJ_RESTRICT dst1,
                                    uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                    uint32_t x_begin, uint32_t x_end) noexcept {
    switch (fmt) {
        case PixelFormat::RGB24:  fused_h2v2_box_pair_to_packed_range_avx2_fmt<PixelFormat::RGB24, NT>(y0, y1, cb_cur, cr_cur, dst0, dst1, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::BGR24:  fused_h2v2_box_pair_to_packed_range_avx2_fmt<PixelFormat::BGR24, NT>(y0, y1, cb_cur, cr_cur, dst0, dst1, in_w, out_w, x_begin, x_end);  return;
        case PixelFormat::RGBA32: fused_h2v2_box_pair_to_packed_range_avx2_fmt<PixelFormat::RGBA32, NT>(y0, y1, cb_cur, cr_cur, dst0, dst1, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::BGRA32: fused_h2v2_box_pair_to_packed_range_avx2_fmt<PixelFormat::BGRA32, NT>(y0, y1, cb_cur, cr_cur, dst0, dst1, in_w, out_w, x_begin, x_end); return;
        case PixelFormat::Gray8: {
            const uint32_t px_b = x_begin * 2u;
            const uint32_t raw_e = x_end * 2u;
            const uint32_t px_e = (raw_e < out_w) ? raw_e : out_w;
            if (px_b < px_e) {
                copy_gray_range_avx2<NT>(dst0 + px_b, y0 + px_b, px_e - px_b);
                copy_gray_range_avx2<NT>(dst1 + px_b, y1 + px_b, px_e - px_b);
            }
            return;
        }
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32:
            case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <PixelFormat Fmt, bool NT>
LJ_NOINLINE void ycbcr_444_to_packed_range_avx2_fmt(const uint8_t* LJ_RESTRICT y,
                                                    const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                                                    uint8_t* LJ_RESTRICT dst, uint32_t out_w,
                                                    uint32_t x_begin, uint32_t x_end) noexcept {
    if (out_w == 0u || x_begin >= x_end) return;
    constexpr uint32_t bpp = (Fmt == PixelFormat::RGB24 || Fmt == PixelFormat::BGR24) ? 3u : 4u;
    const uint32_t lim = (x_end < out_w) ? x_end : out_w;
    uint32_t x = x_begin;
    PackedRowWriter256<NT> writer{dst + static_cast<size_t>(x) * bpp};
    for (;;) {
        uint32_t step_x = x;
        bool last_overlap = false;
        if (x + 32u <= lim) {
            // Full 32-px step
        } else {
            if constexpr (!NT) {
                if (x_end >= out_w && x < lim && out_w >= 32u && (out_w - 32u) >= x_begin) {
                    step_x = out_w - 32u;
                    last_overlap = true;
                }
            }
            if (!last_overlap) break;
        }
        const __m256i y_lo  = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y + step_x)));
        const __m256i y_hi  = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y + step_x + 16)));
        const __m256i cb_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb_cur + step_x)));
        const __m256i cb_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb_cur + step_x + 16)));
        const __m256i cr_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cr_cur + step_x)));
        const __m256i cr_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cr_cur + step_x + 16)));
        __m256i r_lo, g_lo, b_lo, r_hi, g_hi, b_hi;
        detail::ycbcr16_i16_to_rgb16_i16_avx2(y_lo, cb_lo, cr_lo, r_lo, g_lo, b_lo);
        detail::ycbcr16_i16_to_rgb16_i16_avx2(y_hi, cb_hi, cr_hi, r_hi, g_hi, b_hi);
        if constexpr (NT) {
            detail::emit_32px_packed_avx2(r_lo, r_hi, g_lo, g_hi, b_lo, b_hi, writer, Fmt);
        } else {
            detail::DirectStoreWriter256 rw{dst + static_cast<size_t>(step_x) * bpp};
            detail::emit_32px_packed_avx2(r_lo, r_hi, g_lo, g_hi, b_lo, b_hi, rw, Fmt);
        }
        if (last_overlap) {
            x = lim;
            break;
        }
        x += 32u;
    }
    if constexpr (NT) writer.flush();
    if (x < lim) {
        scalar::ycbcr_to_packed_row(y + x, cb_cur + x, cr_cur + x,
                                    dst + static_cast<size_t>(x) * bpp, lim - x, Fmt);
    }
}

template <bool NT = false>
void ycbcr_444_range_avx2(const uint8_t* LJ_RESTRICT y,
                          const int8_t* LJ_RESTRICT cb_cur, const int8_t* LJ_RESTRICT cr_cur,
                          uint8_t* LJ_RESTRICT dst, uint32_t out_w, PixelFormat fmt,
                          uint32_t x_begin, uint32_t x_end) noexcept {
    switch (fmt) {
        case PixelFormat::RGB24:  ycbcr_444_to_packed_range_avx2_fmt<PixelFormat::RGB24, NT>(y, cb_cur, cr_cur, dst, out_w, x_begin, x_end);  return;
        case PixelFormat::BGR24:  ycbcr_444_to_packed_range_avx2_fmt<PixelFormat::BGR24, NT>(y, cb_cur, cr_cur, dst, out_w, x_begin, x_end);  return;
        case PixelFormat::RGBA32: ycbcr_444_to_packed_range_avx2_fmt<PixelFormat::RGBA32, NT>(y, cb_cur, cr_cur, dst, out_w, x_begin, x_end); return;
        case PixelFormat::BGRA32: ycbcr_444_to_packed_range_avx2_fmt<PixelFormat::BGRA32, NT>(y, cb_cur, cr_cur, dst, out_w, x_begin, x_end); return;
        case PixelFormat::Gray8:
            if (x_begin < x_end) {
                const uint32_t lim = (x_end < out_w) ? x_end : out_w;
                if (x_begin < lim) copy_gray_range_avx2<NT>(dst + x_begin, y + x_begin, lim - x_begin);
            }
            return;
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32:
            case PixelFormat::RGB48: case PixelFormat::Gray16: return;
    }
}

template <bool NT = false>
void gray_to_packed_range_avx2(const uint8_t* LJ_RESTRICT y, uint8_t* LJ_RESTRICT dst,
                               uint32_t out_w, PixelFormat fmt,
                               uint32_t x_begin, uint32_t x_end) noexcept {
    const uint32_t lim = (x_end < out_w) ? x_end : out_w;
    if (x_begin >= lim) return;
    if (fmt == PixelFormat::Gray8) {
        copy_gray_range_avx2<NT>(dst + x_begin, y + x_begin, lim - x_begin);
        return;
    }
    uint32_t x = x_begin;
    if (fmt == PixelFormat::RGB24 || fmt == PixelFormat::BGR24) {
        const __m128i m0 = _mm_setr_epi8( 0, 0, 0,  1, 1, 1,  2, 2, 2,  3, 3, 3,  4, 4, 4,  5);
        const __m128i m1 = _mm_setr_epi8( 5, 5,  6, 6, 6,  7, 7, 7,  8, 8, 8,  9, 9, 9, 10,10);
        const __m128i m2 = _mm_setr_epi8(10, 11,11,11, 12,12,12, 13,13,13, 14,14,14, 15,15,15);
        const __m256i shuf0 = _mm256_set_m128i(m0, m0);
        const __m256i shuf1 = _mm256_set_m128i(m1, m1);
        const __m256i shuf2 = _mm256_set_m128i(m2, m2);
        PackedRowWriter256<NT> writer{dst + static_cast<size_t>(x) * 3u};
        while (x + 32u <= lim) {
            const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + x));
            const __m256i o0 = _mm256_shuffle_epi8(yv, shuf0);
            const __m256i o1 = _mm256_shuffle_epi8(yv, shuf1);
            const __m256i o2 = _mm256_shuffle_epi8(yv, shuf2);
            if constexpr (NT) {
                writer.append_ymm(_mm256_permute2x128_si256(o0, o1, 0x20));
                writer.append_ymm(_mm256_permute2x128_si256(o2, o0, 0x30));
                writer.append_ymm(_mm256_permute2x128_si256(o1, o2, 0x31));
            } else {
                uint8_t* d = dst + static_cast<size_t>(x) * 3u;
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 0),  _mm256_castsi256_si128(o0));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 16), _mm256_castsi256_si128(o1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 32), _mm256_castsi256_si128(o2));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 48), _mm256_extracti128_si256(o0, 1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 64), _mm256_extracti128_si256(o1, 1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 80), _mm256_extracti128_si256(o2, 1));
            }
            x += 32u;
        }
        if constexpr (NT) writer.flush();
    } else if (fmt == PixelFormat::RGBA32 || fmt == PixelFormat::BGRA32) {
        const __m256i c_rep = _mm256_set1_epi32(0x00010101);
        const __m256i c_ff  = _mm256_set1_epi32(static_cast<int32_t>(0xFF000000u));
        PackedRowWriter256<NT> writer{dst + static_cast<size_t>(x) * 4u};
        while (x + 8u <= lim) {
            const __m256i y32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(y + x)));
            const __m256i px  = _mm256_or_si256(_mm256_mullo_epi32(y32, c_rep), c_ff);
            writer.append_ymm(px);
            x += 8u;
        }
        if constexpr (NT) writer.flush();
    }
    if (x < lim) {
        const uint32_t bpp = (fmt == PixelFormat::RGB24 || fmt == PixelFormat::BGR24) ? 3u : 4u;
        scalar::gray_to_packed_row(y + x, dst + static_cast<size_t>(x) * bpp, lim - x, fmt);
    }
}

template <PixelFormat Fmt, bool NT>
LJ_NOINLINE void idct_444_direct_packed_avx2_fmt(const int16_t* LJ_RESTRICT blocks,
                                                 const BlockSparsity* LJ_RESTRICT sparsities,
                                                 const QuantTableData& qy,
                                                 const QuantTableData& qcb,
                                                 const QuantTableData& qcr,
                                                 uint8_t* LJ_RESTRICT dst,
                                                 size_t dst_stride) noexcept {
    alignas(16) uint8_t rgb0[3][8][16];
    {
        __m256i y_rows[8], cb_rows[8], cr_rows[8];
        detail::idct_2blocks_soa_to_i16_rows_avx2<false>(
            blocks + 0 * 192 + 0 * 64, blocks + 1 * 192 + 0 * 64,
            qy, sparsities[0], sparsities[3], y_rows);
        detail::idct_2blocks_soa_to_i16_rows_avx2<true>(
            blocks + 0 * 192 + 1 * 64, blocks + 1 * 192 + 1 * 64,
            qcb, sparsities[1], sparsities[4], cb_rows);
        detail::idct_2blocks_soa_to_i16_rows_avx2<true>(
            blocks + 0 * 192 + 2 * 64, blocks + 1 * 192 + 2 * 64,
            qcr, sparsities[2], sparsities[5], cr_rows);

        auto pack16_bytes = [](__m256i v) noexcept -> __m128i {
            return _mm256_castsi256_si128(_mm256_permute4x64_epi64(_mm256_packus_epi16(v, v), 0xD8));
        };
        for (uint32_t r = 0; r < 8u; ++r) {
            __m256i r16, g16, b16;
            detail::ycbcr16_i16_to_rgb16_i16_avx2(y_rows[r], cb_rows[r], cr_rows[r], r16, g16, b16);
            _mm_store_si128(reinterpret_cast<__m128i*>(rgb0[0][r]), pack16_bytes(r16));
            _mm_store_si128(reinterpret_cast<__m128i*>(rgb0[1][r]), pack16_bytes(g16));
            _mm_store_si128(reinterpret_cast<__m128i*>(rgb0[2][r]), pack16_bytes(b16));
        }
    }
    {
        __m256i y_rows[8], cb_rows[8], cr_rows[8];
        detail::idct_2blocks_soa_to_i16_rows_avx2<false>(
            blocks + 2 * 192 + 0 * 64, blocks + 3 * 192 + 0 * 64,
            qy, sparsities[6], sparsities[9], y_rows);
        detail::idct_2blocks_soa_to_i16_rows_avx2<true>(
            blocks + 2 * 192 + 1 * 64, blocks + 3 * 192 + 1 * 64,
            qcb, sparsities[7], sparsities[10], cb_rows);
        detail::idct_2blocks_soa_to_i16_rows_avx2<true>(
            blocks + 2 * 192 + 2 * 64, blocks + 3 * 192 + 2 * 64,
            qcr, sparsities[8], sparsities[11], cr_rows);

        auto merge_row = [](const uint8_t* p0, __m256i hi16) noexcept -> __m256i {
            const __m128i lo = _mm_load_si128(reinterpret_cast<const __m128i*>(p0));
            const __m128i hi = _mm256_castsi256_si128(
                _mm256_permute4x64_epi64(_mm256_packus_epi16(hi16, hi16), 0xD8));
            return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        };
        for (uint32_t r = 0; r < 8u; ++r) {
            __m256i r16, g16, b16;
            detail::ycbcr16_i16_to_rgb16_i16_avx2(y_rows[r], cb_rows[r], cr_rows[r], r16, g16, b16);
            const __m256i r32 = merge_row(rgb0[0][r], r16);
            const __m256i g32 = merge_row(rgb0[1][r], g16);
            const __m256i b32 = merge_row(rgb0[2][r], b16);
            PackedRowWriter256<NT> writer{dst + static_cast<size_t>(r) * dst_stride};
            detail::emit_32px_bytes_packed_avx2(r32, g32, b32, writer, Fmt);
            if constexpr (NT) writer.flush();
        }
    }
}

// Reduced 4x4 dispatch lives in idct_256_impl.hpp; retain thin Avx2/Traits hooks below.

template <typename SampleT, bool SignedCentered>
LJ_NOINLINE void idct_1block_avx2_core(const int16_t* c, const uint16_t* q,
                                       SampleT* out, size_t stride, BlockSparsity sp,
                                       uint16_t safe_c_limit, uint16_t dc_lim, bool ac_i8_safe) noexcept {
    detail::idct_1block_avx2_impl<SampleT, SignedCentered>(
        c, q, out, stride, sp, safe_c_limit, dc_lim, ac_i8_safe);
}

template <typename SampleT, bool SignedCentered>
LJ_FORCE_INLINE void idct_1block_avx2_fast(const int16_t* c, const QuantTableData& q,
                                           SampleT* out, size_t stride, BlockSparsity sp) noexcept {
    if (sp == BlockSparsity::DcOnly) {
        const int32_t s = static_cast<int32_t>((static_cast<int64_t>(c[0]) * q.values[0] + 4) >> 3);
        uint64_t fill = 0;
        if constexpr (SignedCentered) {
            fill = static_cast<uint64_t>(static_cast<uint8_t>(::litejpeg::detail::clamp_i8(s))) * 0x0101010101010101ULL;
        } else {
            fill = static_cast<uint64_t>(::litejpeg::detail::clamp_u8(s + 128)) * 0x0101010101010101ULL;
        }
        for (size_t r = 0; r < 8; ++r) {
            std::memcpy(out + r * stride, &fill, 8);
        }
        return;
    }
    idct_1block_avx2_core<SampleT, SignedCentered>(
        c, q.values, out, stride, sp, q.safe_c_limit, q.dc_safe_limit, q.ac_i8_safe);
}

template <typename SampleT, bool SignedCentered, bool ContiguousPair>
LJ_FORCE_INLINE void idct_2blocks_soa_avx2_fast(const int16_t* cA, const int16_t* cB,
                                                const QuantTableData& q,
                                                SampleT* outA, SampleT* outB, size_t stride,
                                                BlockSparsity spA, BlockSparsity spB) noexcept {
    auto dc_q = [&](int16_t dc) noexcept -> uint64_t {
        const int32_t s = static_cast<int32_t>((static_cast<int64_t>(dc) * q.values[0] + 4) >> 3);
        if constexpr (SignedCentered) {
            return static_cast<uint64_t>(static_cast<uint8_t>(::litejpeg::detail::clamp_i8(s))) * 0x0101010101010101ULL;
        } else {
            return static_cast<uint64_t>(::litejpeg::detail::clamp_u8(s + 128)) * 0x0101010101010101ULL;
        }
    };
    SampleT* dstB = ContiguousPair ? (outA + 8) : outB;
    if (spA == BlockSparsity::DcOnly && spB == BlockSparsity::DcOnly) {
        const uint64_t fA = dc_q(cA[0]);
        const uint64_t fB = dc_q(cB[0]);
        if constexpr (ContiguousPair) {
            const __m128i row = _mm_set_epi64x(static_cast<int64_t>(fB), static_cast<int64_t>(fA));
            for (size_t r = 0; r < 8; ++r) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(outA + r * stride), row);
            }
        } else {
            for (size_t r = 0; r < 8; ++r) {
                std::memcpy(outA + r * stride, &fA, 8);
                std::memcpy(dstB + r * stride, &fB, 8);
            }
        }
        return;
    }
    if (spA == BlockSparsity::DcOnly || spB == BlockSparsity::DcOnly) {
        auto emit_one = [&](const int16_t* cp, SampleT* dp, BlockSparsity sp) noexcept {
            if (sp == BlockSparsity::DcOnly) {
                const uint64_t f = dc_q(cp[0]);
                for (size_t r = 0; r < 8; ++r) std::memcpy(dp + r * stride, &f, 8);
            } else {
                idct_1block_avx2_core<SampleT, SignedCentered>(
                    cp, q.values, dp, stride, sp, q.safe_c_limit, q.dc_safe_limit, q.ac_i8_safe);
            }
        };
        emit_one(cA, outA, spA);
        emit_one(cB, dstB, spB);
        return;
    }
    detail::idct_2blocks_soa_avx2_core<SampleT, SignedCentered, ContiguousPair>(
        cA, cB, q, outA, outB, stride, spA, spB);
}

constexpr uint32_t kPlanarVectorBytes = 32u;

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
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + x));
        if constexpr (Chroma) v = _mm256_xor_si256(v, _mm256_set1_epi8(static_cast<char>(0x80)));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + x), v);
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
        const __m256i sign = _mm256_set1_epi8(static_cast<char>(0x80));
        for (; width - x >= 32u; x += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bytes + x));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + x), _mm256_xor_si256(v, sign));
        }
    }
    const __m128i sign128 = _mm_set1_epi8(static_cast<char>(0x80));
    for (; width - x >= 16u; x += 16u) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bytes + x));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x), _mm_xor_si128(v, sign128));
    }
    for (; x < width; ++x) dst[x] = static_cast<uint8_t>(bytes[x] ^ 0x80u);
}

struct Avx2Traits : common::four_lane::DcRows, common::SimdRowOps, common::IfastAvx2Ops {
    static constexpr auto planar_y_row = emit_planar_y_row;
    static constexpr auto planar_c_row = emit_planar_c_row;
    static void cpu_relax() noexcept { _mm_pause(); }
    static void planar_fence() noexcept { _mm_sfence(); }
    static void nt_fence() noexcept { _mm_sfence(); }

    static constexpr BackendId kBackendId = BackendId::Avx2;
    static constexpr bool kSupportsDirect444 = true;

    static constexpr bool supports_direct_packed_fmt(PixelFormat fmt) noexcept {
        return fmt == PixelFormat::RGB24 || fmt == PixelFormat::BGR24 ||
               fmt == PixelFormat::RGBA32 || fmt == PixelFormat::BGRA32;
    }

    static void idct_444_direct_packed(const int16_t* LJ_RESTRICT blocks,
                                       const BlockSparsity* LJ_RESTRICT sparsities,
                                       const QuantTableData& qy,
                                       const QuantTableData& qcb,
                                       const QuantTableData& qcr,
                                       uint8_t* LJ_RESTRICT dst,
                                       size_t dst_stride,
                                       PixelFormat fmt, bool use_nt = false) noexcept {
        if (use_nt) {
            dispatch_direct_444<true>(blocks, sparsities, qy, qcb, qcr, dst, dst_stride, fmt);
        } else {
            dispatch_direct_444<false>(blocks, sparsities, qy, qcb, qcr, dst, dst_stride, fmt);
        }
    }

    template <bool NT>
    static void dispatch_direct_444(const int16_t* LJ_RESTRICT blocks,
                                    const BlockSparsity* LJ_RESTRICT sparsities,
                                    const QuantTableData& qy,
                                    const QuantTableData& qcb,
                                    const QuantTableData& qcr,
                                    uint8_t* LJ_RESTRICT dst,
                                    size_t dst_stride,
                                    PixelFormat fmt) noexcept {
        switch (fmt) {
            case PixelFormat::RGB24:  idct_444_direct_packed_avx2_fmt<PixelFormat::RGB24, NT>(blocks, sparsities, qy, qcb, qcr, dst, dst_stride);  return;
            case PixelFormat::BGR24:  idct_444_direct_packed_avx2_fmt<PixelFormat::BGR24, NT>(blocks, sparsities, qy, qcb, qcr, dst, dst_stride);  return;
            case PixelFormat::RGBA32: idct_444_direct_packed_avx2_fmt<PixelFormat::RGBA32, NT>(blocks, sparsities, qy, qcb, qcr, dst, dst_stride); return;
            case PixelFormat::BGRA32: idct_444_direct_packed_avx2_fmt<PixelFormat::BGRA32, NT>(blocks, sparsities, qy, qcb, qcr, dst, dst_stride); return;
            case PixelFormat::Gray8:
            case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32:
            case PixelFormat::RGB48: case PixelFormat::Gray16: return;
        }
    }

    static void unstuff(UnstuffState& st, uint8_t* dst, size_t cap, size_t& out) noexcept {
        unstuff_chunk_avx2(st, dst, cap, out);
    }
    LJ_FORCE_INLINE static void zero_block64(int16_t* p) noexcept {
        zero_block64_avx2(p);
    }
    LJ_FORCE_INLINE static void init_block64_dc(int16_t* p, int16_t dc) noexcept {
        init_block64_dc_avx2(p, dc);
    }
    static constexpr bool kHasReduced2Blocks = true;

    template <unsigned Size, typename T>
    static void reduced(const int16_t* c, const QuantTableData& q, T* out, size_t stride, BlockSparsity sp) noexcept {
        if constexpr (Size == 8) {
            if constexpr (std::is_signed_v<T>) idct_1block_i8(c, q, out, stride, sp);
            else idct_1block_u8(c, q, out, stride, sp);
        } else if constexpr (Size == 4) {
            detail::idct_4x4_1block_avx2<T>(c, q, out, stride, sp);
        } else if constexpr (Size == 2) {
            detail::idct_2x2_1block_avx2<T>(c, q, out, stride, sp);
        } else {
            common::four_lane::transform<Size>(c, q, out, stride, sp);
        }
    }
    template <unsigned Size, typename T>
    static void reduced_2blocks(const int16_t* c0, const int16_t* c1, const QuantTableData& q,
                                T* out, size_t stride, BlockSparsity sp0, BlockSparsity sp1) noexcept {
        if constexpr (Size == 8) {
            idct_2blocks_soa_avx2_fast<T, std::is_signed_v<T>, true>(c0, c1, q, out, nullptr, stride, sp0, sp1);
        } else if constexpr (Size == 4) {
            detail::idct_4x4_2blocks_avx2<T>(c0, c1, q, out, stride, sp0, sp1);
        } else if constexpr (Size == 2) {
            detail::idct_2x2_2blocks_avx2<T>(c0, c1, q, out, stride, sp0, sp1);
        }
    }
    static void idct_1block_u8(const int16_t* c, const QuantTableData& q, uint8_t* out, size_t stride, BlockSparsity sp) noexcept {
        idct_1block_avx2_fast<uint8_t, false>(c, q, out, stride, sp);
    }
    static void idct_1block_i8(const int16_t* c, const QuantTableData& q, int8_t* out, size_t stride, BlockSparsity sp) noexcept {
        idct_1block_avx2_fast<int8_t, true>(c, q, out, stride, sp);
    }
    static void idct_2blocks_u8(const int16_t* cA, const int16_t* cB, const QuantTableData& qA, const QuantTableData& qB,
                                uint8_t* outA, uint8_t* outB, size_t stride, BlockSparsity spA, BlockSparsity spB) noexcept {
        if (&qA == &qB) {
            if (outB == outA + 8) {
                idct_2blocks_soa_avx2_fast<uint8_t, false, true>(cA, cB, qA, outA, nullptr, stride, spA, spB);
            } else {
                idct_2blocks_soa_avx2_fast<uint8_t, false, false>(cA, cB, qA, outA, outB, stride, spA, spB);
            }
            return;
        }
        idct_1block_avx2_fast<uint8_t, false>(cA, qA, outA, stride, spA);
        idct_1block_avx2_fast<uint8_t, false>(cB, qB, outB, stride, spB);
    }
    static void idct_2blocks_i8(const int16_t* cA, const int16_t* cB, const QuantTableData& qA, const QuantTableData& qB,
                                int8_t* outA, int8_t* outB, size_t stride, BlockSparsity spA, BlockSparsity spB) noexcept {
        if (&qA == &qB) {
            if (outB == outA + 8) {
                idct_2blocks_soa_avx2_fast<int8_t, true, true>(cA, cB, qA, outA, nullptr, stride, spA, spB);
            } else {
                idct_2blocks_soa_avx2_fast<int8_t, true, false>(cA, cB, qA, outA, outB, stride, spA, spB);
            }
            return;
        }
        idct_1block_avx2_fast<int8_t, true>(cA, qA, outA, stride, spA);
        idct_1block_avx2_fast<int8_t, true>(cB, qB, outB, stride, spB);
    }
    LJ_NOINLINE static void idct_420_batch(const int16_t* LJ_RESTRICT blocks,
                                           const BlockSparsity* LJ_RESTRICT sparsities,
                                           const QuantTableData& qy,
                                           const QuantTableData& qcb,
                                           const QuantTableData& qcr,
                                           uint8_t* LJ_RESTRICT y_out, int8_t* LJ_RESTRICT cb_out,
                                           int8_t* LJ_RESTRICT cr_out, uint32_t y_stride,
                                           uint32_t c_stride, uint32_t num_mcus) noexcept {
        uint32_t m = 0;
        while (m + 2u <= num_mcus) {
            for (uint32_t k = 0; k < 2u; ++k) {
                const uint32_t mk = m + k;
                const int16_t* mb = blocks + static_cast<size_t>(mk) * 6u * 64u;
                const BlockSparsity* msp = sparsities + static_cast<size_t>(mk) * 6u;
                uint8_t* yt = y_out + static_cast<size_t>(mk) * 16u;
                uint8_t* yb = yt + static_cast<size_t>(8u) * y_stride;
                idct_2blocks_soa_avx2_fast<uint8_t, false, true>(
                    mb + 0 * 64, mb + 1 * 64, qy, yt, nullptr, y_stride, msp[0], msp[1]);
                idct_2blocks_soa_avx2_fast<uint8_t, false, true>(
                    mb + 2 * 64, mb + 3 * 64, qy, yb, nullptr, y_stride, msp[2], msp[3]);
            }
            const int16_t* b0 = blocks + static_cast<size_t>(m) * 6u * 64u;
            const int16_t* b1 = b0 + 6u * 64u;
            const BlockSparsity* s0 = sparsities + static_cast<size_t>(m) * 6u;
            const BlockSparsity* s1 = s0 + 6u;
            idct_2blocks_soa_avx2_fast<int8_t, true, true>(
                b0 + 4 * 64, b1 + 4 * 64, qcb, cb_out + static_cast<size_t>(m) * 8u, nullptr, c_stride, s0[4], s1[4]);
            idct_2blocks_soa_avx2_fast<int8_t, true, true>(
                b0 + 5 * 64, b1 + 5 * 64, qcr, cr_out + static_cast<size_t>(m) * 8u, nullptr, c_stride, s0[5], s1[5]);
            m += 2u;
        }
        if (m < num_mcus) {
            const int16_t* mb = blocks + static_cast<size_t>(m) * 6u * 64u;
            const BlockSparsity* msp = sparsities + static_cast<size_t>(m) * 6u;
            uint8_t* yt = y_out + static_cast<size_t>(m) * 16u;
            uint8_t* yb = yt + static_cast<size_t>(8u) * y_stride;
            idct_2blocks_soa_avx2_fast<uint8_t, false, true>(
                mb + 0 * 64, mb + 1 * 64, qy, yt, nullptr, y_stride, msp[0], msp[1]);
            idct_2blocks_soa_avx2_fast<uint8_t, false, true>(
                mb + 2 * 64, mb + 3 * 64, qy, yb, nullptr, y_stride, msp[2], msp[3]);
            idct_1block_avx2_fast<int8_t, true>(mb + 4 * 64, qcb, cb_out + static_cast<size_t>(m) * 8u, c_stride, msp[4]);
            idct_1block_avx2_fast<int8_t, true>(mb + 5 * 64, qcr, cr_out + static_cast<size_t>(m) * 8u, c_stride, msp[5]);
        }
    }
    LJ_NOINLINE static void idct_422_batch(const int16_t* LJ_RESTRICT blocks,
                                           const BlockSparsity* LJ_RESTRICT sparsities,
                                           const QuantTableData& qy,
                                           const QuantTableData& qcb,
                                           const QuantTableData& qcr,
                                           uint8_t* LJ_RESTRICT y_out, int8_t* LJ_RESTRICT cb_out,
                                           int8_t* LJ_RESTRICT cr_out, uint32_t y_stride,
                                           uint32_t c_stride, uint32_t num_mcus) noexcept {
        uint32_t m = 0;
        while (m + 2u <= num_mcus) {
            const int16_t* b0 = blocks + static_cast<size_t>(m) * 4u * 64u;
            const int16_t* b1 = b0 + 4u * 64u;
            const BlockSparsity* s0 = sparsities + static_cast<size_t>(m) * 4u;
            const BlockSparsity* s1 = s0 + 4u;
            idct_2blocks_soa_avx2_fast<uint8_t, false, true>(
                b0 + 0 * 64, b0 + 1 * 64, qy, y_out + static_cast<size_t>(m) * 16u, nullptr, y_stride, s0[0], s0[1]);
            idct_2blocks_soa_avx2_fast<uint8_t, false, true>(
                b1 + 0 * 64, b1 + 1 * 64, qy, y_out + static_cast<size_t>(m + 1u) * 16u, nullptr, y_stride, s1[0], s1[1]);
            idct_2blocks_soa_avx2_fast<int8_t, true, true>(
                b0 + 2 * 64, b1 + 2 * 64, qcb, cb_out + static_cast<size_t>(m) * 8u, nullptr, c_stride, s0[2], s1[2]);
            idct_2blocks_soa_avx2_fast<int8_t, true, true>(
                b0 + 3 * 64, b1 + 3 * 64, qcr, cr_out + static_cast<size_t>(m) * 8u, nullptr, c_stride, s0[3], s1[3]);
            m += 2u;
        }
        if (m < num_mcus) {
            const int16_t* mb = blocks + static_cast<size_t>(m) * 4u * 64u;
            const BlockSparsity* msp = sparsities + static_cast<size_t>(m) * 4u;
            uint8_t* yt = y_out + static_cast<size_t>(m) * 16u;
            idct_2blocks_soa_avx2_fast<uint8_t, false, true>(
                mb + 0 * 64, mb + 1 * 64, qy, yt, nullptr, y_stride, msp[0], msp[1]);
            idct_1block_avx2_fast<int8_t, true>(mb + 2 * 64, qcb, cb_out + static_cast<size_t>(m) * 8u, c_stride, msp[2]);
            idct_1block_avx2_fast<int8_t, true>(mb + 3 * 64, qcr, cr_out + static_cast<size_t>(m) * 8u, c_stride, msp[3]);
        }
    }
    LJ_NOINLINE static void idct_444_batch(const int16_t* LJ_RESTRICT blocks,
                                           const BlockSparsity* LJ_RESTRICT sparsities,
                                           const QuantTableData& qy,
                                           const QuantTableData& qcb,
                                           const QuantTableData& qcr,
                                           uint8_t* LJ_RESTRICT y_out, int8_t* LJ_RESTRICT cb_out,
                                           int8_t* LJ_RESTRICT cr_out, uint32_t y_stride,
                                           uint32_t c_stride, uint32_t num_mcus) noexcept {
        uint32_t m = 0;
        while (m + 2u <= num_mcus) {
            const int16_t* b0 = blocks + static_cast<size_t>(m) * 3u * 64u;
            const int16_t* b1 = b0 + 3u * 64u;
            const BlockSparsity* s0 = sparsities + static_cast<size_t>(m) * 3u;
            const BlockSparsity* s1 = s0 + 3u;
            const size_t off = static_cast<size_t>(m) * 8u;
            idct_2blocks_soa_avx2_fast<uint8_t, false, true>(b0 + 0 * 64, b1 + 0 * 64, qy,  y_out  + off, nullptr, y_stride, s0[0], s1[0]);
            idct_2blocks_soa_avx2_fast<int8_t, true, true>  (b0 + 1 * 64, b1 + 1 * 64, qcb, cb_out + off, nullptr, c_stride, s0[1], s1[1]);
            idct_2blocks_soa_avx2_fast<int8_t, true, true>  (b0 + 2 * 64, b1 + 2 * 64, qcr, cr_out + off, nullptr, c_stride, s0[2], s1[2]);
            m += 2u;
        }
        if (m < num_mcus) {
            const int16_t* mb = blocks + static_cast<size_t>(m) * 3u * 64u;
            const BlockSparsity* msp = sparsities + static_cast<size_t>(m) * 3u;
            const size_t off = static_cast<size_t>(m) * 8u;
            idct_1block_avx2_fast<uint8_t, false>(mb + 0 * 64, qy,  y_out  + off, y_stride, msp[0]);
            idct_1block_avx2_fast<int8_t, true>  (mb + 1 * 64, qcb, cb_out + off, c_stride, msp[1]);
            idct_1block_avx2_fast<int8_t, true>  (mb + 2 * 64, qcr, cr_out + off, c_stride, msp[2]);
        }
    }
    LJ_NOINLINE static void idct_gray_batch(const int16_t* LJ_RESTRICT blocks,
                                            const BlockSparsity* LJ_RESTRICT sparsities,
                                            const QuantTableData& qy,
                                            uint8_t* LJ_RESTRICT y_out, uint32_t y_stride,
                                            uint32_t num_mcus) noexcept {
        uint32_t m = 0;
        while (m + 2u <= num_mcus) {
            const int16_t* b0 = blocks + static_cast<size_t>(m) * 64u;
            idct_2blocks_soa_avx2_fast<uint8_t, false, true>(
                b0, b0 + 64u, qy, y_out + static_cast<size_t>(m) * 8u, nullptr, y_stride,
                sparsities[m], sparsities[m + 1u]);
            m += 2u;
        }
        if (m < num_mcus) {
            idct_1block_avx2_fast<uint8_t, false>(
                blocks + static_cast<size_t>(m) * 64u, qy,
                y_out + static_cast<size_t>(m) * 8u, y_stride, sparsities[m]);
        }
    }
    static void fused_h2v2_fancy_to_packed(const uint8_t* y, const int8_t* cb_c, const int8_t* cb_n,
                                           const int8_t* cr_c, const int8_t* cr_n,
                                           uint8_t* dst, uint32_t in_w, uint32_t out_w, PixelFormat fmt, bool use_nt = false) noexcept {
        fused_h2v2_fancy_range(y, cb_c, cb_n, cr_c, cr_n, dst, in_w, out_w, fmt, 0u, in_w, use_nt);
    }
    static void fused_h2v2_fancy_range(const uint8_t* y, const int8_t* cb_c, const int8_t* cb_n,
                                       const int8_t* cr_c, const int8_t* cr_n,
                                       uint8_t* dst, uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                       uint32_t x_begin, uint32_t x_end, bool use_nt = false) noexcept {
        if (use_nt) fused_h2v2_fancy_range_avx2<true>(y, cb_c, cb_n, cr_c, cr_n, dst, in_w, out_w, fmt, x_begin, x_end);
        else fused_h2v2_fancy_range_avx2<false>(y, cb_c, cb_n, cr_c, cr_n, dst, in_w, out_w, fmt, x_begin, x_end);
    }
    static void fused_h2v2_fancy_pair_range(const uint8_t* y0, const uint8_t* y1,
                                            const int8_t* cb_up, const int8_t* cb_cur, const int8_t* cb_dn,
                                            const int8_t* cr_up, const int8_t* cr_cur, const int8_t* cr_dn,
                                            uint8_t* dst0, uint8_t* dst1,
                                            uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                            uint32_t x_begin, uint32_t x_end, bool use_nt = false) noexcept {
        if (use_nt) fused_h2v2_fancy_pair_range_avx2<true>(y0, y1, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, dst0, dst1, in_w, out_w, fmt, x_begin, x_end);
        else fused_h2v2_fancy_pair_range_avx2<false>(y0, y1, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, dst0, dst1, in_w, out_w, fmt, x_begin, x_end);
    }
    static void fused_h2v1_fancy_range(const uint8_t* y, const int8_t* cb_c, const int8_t* cr_c,
                                       uint8_t* dst, uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                       uint32_t x_begin, uint32_t x_end, bool use_nt = false) noexcept {
        if (use_nt) fused_h2v1_fancy_range_avx2<true>(y, cb_c, cr_c, dst, in_w, out_w, fmt, x_begin, x_end);
        else fused_h2v1_fancy_range_avx2<false>(y, cb_c, cr_c, dst, in_w, out_w, fmt, x_begin, x_end);
    }
    static void fused_h2_box_range(const uint8_t* y, const int8_t* cb_c, const int8_t* cr_c,
                                   uint8_t* dst, uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                   uint32_t x_begin, uint32_t x_end, bool use_nt = false) noexcept {
        if (use_nt) fused_h2_box_range_avx2<true>(y, cb_c, cr_c, dst, in_w, out_w, fmt, x_begin, x_end);
        else fused_h2_box_range_avx2<false>(y, cb_c, cr_c, dst, in_w, out_w, fmt, x_begin, x_end);
    }
    static void fused_h2v2_box_pair_range(const uint8_t* y0, const uint8_t* y1,
                                          const int8_t* cb_c, const int8_t* cr_c,
                                          uint8_t* dst0, uint8_t* dst1,
                                          uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                          uint32_t x_begin, uint32_t x_end, bool use_nt = false) noexcept {
        if (use_nt) fused_h2v2_box_pair_range_avx2<true>(y0, y1, cb_c, cr_c, dst0, dst1, in_w, out_w, fmt, x_begin, x_end);
        else fused_h2v2_box_pair_range_avx2<false>(y0, y1, cb_c, cr_c, dst0, dst1, in_w, out_w, fmt, x_begin, x_end);
    }
    static void ycbcr_444_range(const uint8_t* y, const int8_t* cb_c, const int8_t* cr_c,
                                uint8_t* dst, uint32_t out_w, PixelFormat fmt,
                                uint32_t x_begin, uint32_t x_end, bool use_nt = false) noexcept {
        if (use_nt) ycbcr_444_range_avx2<true>(y, cb_c, cr_c, dst, out_w, fmt, x_begin, x_end);
        else ycbcr_444_range_avx2<false>(y, cb_c, cr_c, dst, out_w, fmt, x_begin, x_end);
    }
    static void gray_to_packed_row(const uint8_t* y, uint8_t* dst, uint32_t out_w, PixelFormat fmt, bool use_nt = false) noexcept {
        gray_to_packed_range(y, dst, out_w, fmt, 0u, out_w, use_nt);
    }
    static void gray_to_packed_range(const uint8_t* y, uint8_t* dst, uint32_t out_w, PixelFormat fmt,
                                     uint32_t x_begin, uint32_t x_end, bool use_nt = false) noexcept {
        if (use_nt) gray_to_packed_range_avx2<true>(y, dst, out_w, fmt, x_begin, x_end);
        else gray_to_packed_range_avx2<false>(y, dst, out_w, fmt, x_begin, x_end);
    }
};

} // namespace

void idct_4x4_avx2(const int16_t* c, const QuantTableData& q, uint8_t* out,
                   size_t stride, BlockSparsity sp) noexcept {
    detail::idct_4x4_1block_avx2<uint8_t>(c, q, out, stride, sp);
}

void idct_4x4_avx2(const int16_t* c, const QuantTableData& q, int8_t* out,
                   size_t stride, BlockSparsity sp) noexcept {
    detail::idct_4x4_1block_avx2<int8_t>(c, q, out, stride, sp);
}

const common::BufferedKernels& buffered_kernels_avx2() noexcept {
    static constexpr auto kernels = common::buffered_kernels<Avx2Traits>(common::detail::emit_scanline_strip<Avx2Traits>);
    return kernels;
}

ErrorCode reconstruct_buffered_avx2(const ParsedFrame& frame,
                               const ComponentCoeffs comp_coeffs[4],
                               const DecodeOptions& opt, LeasedArena& arena,
                               HostSurface& dst, IExecutor* exec) noexcept {
    return common::reconstruct_buffered(buffered_kernels_avx2(), frame, comp_coeffs, opt, arena, dst, exec);
}

DecodeResult decode_single_scan_avx2(std::span<const uint8_t> src,
                                     const ParsedFrame& frame,
                                     size_t entropy_start,
                                     const DecodeOptions& opt,
                                     LeasedArena& arena,
                                     HostSurface& dst,
                                     EntropyStats* stats,
                                     IExecutor* exec,
                                     CustomHuffCache* huff_cache) noexcept {
    return common::decode_single_scan_streaming<Avx2Traits>(
        src, frame, entropy_start, opt, arena, dst, stats, exec, huff_cache);
}

} // namespace litejpeg::kernels::x86
