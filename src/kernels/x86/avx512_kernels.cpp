// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "kernels/x86/avx512_kernels.hpp"
#include "kernels/x86/avx2_kernels.hpp" // common buffered kernel interface
#include "kernels/x86/idct_avx512_inl.hpp"
#include "kernels/x86/color_avx512_inl.hpp"
#include "kernels/common/streaming_driver.hpp"
#include "kernels/common/idct_four_lane.hpp"
#include "kernels/common/idct_ifast_inl.hpp"
#include "kernels/common/row_ops_inl.hpp"

namespace litejpeg::kernels::x86 {

namespace {

struct Avx512Traits : common::four_lane::DcRows, common::SimdRowOps, common::IfastAvx512Ops {
    static constexpr auto planar_y_row = emit_planar_y_row;
    static constexpr auto planar_c_row = emit_planar_c_row;
    static void cpu_relax() noexcept { _mm_pause(); }
    static void planar_fence() noexcept { _mm_sfence(); }
    static void nt_fence() noexcept { _mm_sfence(); }

    static constexpr BackendId kBackendId = BackendId::Avx512;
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
            case PixelFormat::RGB24:       idct_444_direct_packed_fmt<PixelFormat::RGB24, NT>(blocks, sparsities, qy, qcb, qcr, dst, dst_stride);  return;
            case PixelFormat::BGR24:       idct_444_direct_packed_fmt<PixelFormat::BGR24, NT>(blocks, sparsities, qy, qcb, qcr, dst, dst_stride);  return;
            case PixelFormat::RGBA32:      idct_444_direct_packed_fmt<PixelFormat::RGBA32, NT>(blocks, sparsities, qy, qcb, qcr, dst, dst_stride); return;
            case PixelFormat::BGRA32:      idct_444_direct_packed_fmt<PixelFormat::BGRA32, NT>(blocks, sparsities, qy, qcb, qcr, dst, dst_stride); return;
            case PixelFormat::Gray8:
            case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32:
            case PixelFormat::RGB48: case PixelFormat::Gray16: return;
        }
    }

    static void unstuff(UnstuffState& st, uint8_t* dst, size_t cap, size_t& out) noexcept {
        unstuff_chunk_avx512(st, dst, cap, out);
    }
    LJ_FORCE_INLINE static void zero_block64(int16_t* p) noexcept {
        zero_block64_avx512(p);
    }
    LJ_FORCE_INLINE static void init_block64_dc(int16_t* p, int16_t dc) noexcept {
        init_block64_dc_avx512(p, dc);
    }
    static constexpr bool kHasReduced4Blocks = true;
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
    static void reduced_4blocks(const int16_t* c0, const int16_t* c1, const int16_t* c2, const int16_t* c3,
                                const QuantTableData& q, T* out, size_t stride,
                                BlockSparsity sp0, BlockSparsity sp1, BlockSparsity sp2, BlockSparsity sp3) noexcept {
        if constexpr (Size == 8) {
            idct_4blocks_soa_core<T, std::is_signed_v<T>>(c0, c1, c2, c3, q, out, stride, sp0, sp1, sp2, sp3);
        } else if constexpr (Size == 4) {
            idct_4x4_4blocks_avx512<T>(c0, c1, c2, c3, q, out, stride, sp0, sp1, sp2, sp3);
        } else if constexpr (Size == 2) {
            idct_2x2_4blocks_avx512<T>(c0, c1, c2, c3, q, out, stride, sp0, sp1, sp2, sp3);
        }
    }
    template <unsigned Size, typename T>
    static void reduced_2blocks(const int16_t* c0, const int16_t* c1, const QuantTableData& q,
                                T* out, size_t stride, BlockSparsity sp0, BlockSparsity sp1) noexcept {
        if constexpr (Size == 8) {
            if constexpr (std::is_signed_v<T>) idct_2blocks_i8(c0, c1, q, q, out, out + 8, stride, sp0, sp1);
            else idct_2blocks_u8(c0, c1, q, q, out, out + 8, stride, sp0, sp1);
        } else if constexpr (Size == 4) {
            detail::idct_4x4_2blocks_avx2<T>(c0, c1, q, out, stride, sp0, sp1);
        } else if constexpr (Size == 2) {
            detail::idct_2x2_2blocks_avx2<T>(c0, c1, q, out, stride, sp0, sp1);
        }
    }
    static void idct_1block_u8(const int16_t* c, const QuantTableData& q, uint8_t* out, size_t stride, BlockSparsity sp) noexcept {
        idct_1block_avx512_fast<uint8_t, false>(c, q, out, stride, sp);
    }
    static void idct_1block_i8(const int16_t* c, const QuantTableData& q, int8_t* out, size_t stride, BlockSparsity sp) noexcept {
        idct_1block_avx512_fast<int8_t, true>(c, q, out, stride, sp);
    }
    static void idct_2blocks_u8(const int16_t* cA, const int16_t* cB, const QuantTableData& qA, const QuantTableData& qB,
                                uint8_t* outA, uint8_t* outB, size_t stride, BlockSparsity spA, BlockSparsity spB) noexcept {
        const uint16_t lim = (qA.safe_c_limit < qB.safe_c_limit) ? qA.safe_c_limit : qB.safe_c_limit;
        idct_2blocks_impl<uint8_t, false>(
            cA, cB, qA.values, qB.values, outA, outB, stride, spA, spB,
            lim, qA.dc_safe_limit, qB.dc_safe_limit, qA.ac_i8_safe && qB.ac_i8_safe);
    }
    static void idct_2blocks_i8(const int16_t* cA, const int16_t* cB, const QuantTableData& qA, const QuantTableData& qB,
                                int8_t* outA, int8_t* outB, size_t stride, BlockSparsity spA, BlockSparsity spB) noexcept {
        const uint16_t lim = (qA.safe_c_limit < qB.safe_c_limit) ? qA.safe_c_limit : qB.safe_c_limit;
        idct_2blocks_impl<int8_t, true>(
            cA, cB, qA.values, qB.values, outA, outB, stride, spA, spB,
            lim, qA.dc_safe_limit, qB.dc_safe_limit, qA.ac_i8_safe && qB.ac_i8_safe);
    }
    LJ_FORCE_INLINE static BlockSparsity classify_block_avx512(const int16_t* c) noexcept {
        const __m512i z03 = _mm512_loadu_si512(c);
        const __m512i z47 = _mm512_loadu_si512(c + 32);
        const uint32_t m03 = static_cast<uint32_t>(_mm512_test_epi16_mask(z03, z03));
        const uint32_t m47 = static_cast<uint32_t>(_mm512_test_epi16_mask(z47, z47));
        if (((m03 & 0xFFFFFFFEu) | m47) == 0u) return BlockSparsity::DcOnly;
        const __m512i z03_ac = _mm512_maskz_mov_epi16(0xFFFFFFFEu, z03);
        const __m512i abs_max = _mm512_max_epu16(_mm512_abs_epi16(z03_ac), _mm512_abs_epi16(z47));
        const bool ac_i8 = _mm512_cmpgt_epu16_mask(abs_max, _mm512_set1_epi16(127)) == 0u;
        if (m47 == 0u) {
            if (ac_i8 && (m03 & 0xFFFFFCFCu) == 0u) return BlockSparsity::Sparse2x2;
            if ((m03 & 0xF0F0F0F0u) == 0u) {
                return ac_i8 ? BlockSparsity::Sparse4x4 : BlockSparsity::Sparse4x4Wide;
            }
        }
        return ac_i8 ? BlockSparsity::Full8x8 : BlockSparsity::Full8x8Wide;
    }
    template <typename SampleT, bool SignedCentered>
    static void buffered_idct_row_4(const int16_t* block, uint32_t count, const QuantTableData& quant,
                                    SampleT* out, size_t stride) noexcept {
        while (count >= 4u) {
            const BlockSparsity s0 = classify_block_avx512(block +   0);
            const BlockSparsity s1 = classify_block_avx512(block +  64);
            const BlockSparsity s2 = classify_block_avx512(block + 128);
            const BlockSparsity s3 = classify_block_avx512(block + 192);
            idct_4blocks_soa_core<SampleT, SignedCentered>(
                block + 0, block + 64, block + 128, block + 192, quant, out, stride, s0, s1, s2, s3);
            count -= 4u;
            block += 256;
            out += 32;
        }
        if (count >= 2u) {
            const BlockSparsity s0 = classify_block_avx512(block +  0);
            const BlockSparsity s1 = classify_block_avx512(block + 64);
            idct_2blocks_impl<SampleT, SignedCentered>(
                block, block + 64, quant.values, quant.values, out, out + 8, stride,
                s0, s1, quant.safe_c_limit, quant.dc_safe_limit, quant.dc_safe_limit, quant.ac_i8_safe);
            count -= 2u;
            block += 128;
            out += 16;
        }
        if (count) {
            const BlockSparsity s0 = classify_block_avx512(block);
            idct_1block_avx512_fast<SampleT, SignedCentered>(block, quant, out, stride, s0);
        }
    }
    static constexpr auto idct_row_u8 = buffered_idct_row_4<uint8_t, false>;
    static constexpr auto idct_row_i8 = buffered_idct_row_4<int8_t, true>;
    LJ_NOINLINE static void idct_420_batch(const int16_t* LJ_RESTRICT blocks,
                                           const BlockSparsity* LJ_RESTRICT sparsities,
                                           const QuantTableData& qy,
                                           const QuantTableData& qcb,
                                           const QuantTableData& qcr,
                                           uint8_t* LJ_RESTRICT y_out, int8_t* LJ_RESTRICT cb_out,
                                           int8_t* LJ_RESTRICT cr_out, uint32_t y_stride,
                                           uint32_t c_stride, uint32_t num_mcus) noexcept {
        const uint16_t lim_c = (qcb.safe_c_limit < qcr.safe_c_limit) ? qcb.safe_c_limit : qcr.safe_c_limit;
        const bool ac_safe_c = qcb.ac_i8_safe && qcr.ac_i8_safe;
        uint32_t m = 0;
        while (m + 4u <= num_mcus) {
            const int16_t* b0 = blocks + static_cast<size_t>(m) * 6u * 64u;
            const BlockSparsity* s0 = sparsities + static_cast<size_t>(m) * 6u;
            uint8_t* yt0 = y_out + static_cast<size_t>(m) * 16u;
            uint8_t* yb0 = yt0 + static_cast<size_t>(8u) * y_stride;
            idct_4blocks_soa_core<uint8_t, false>(
                b0 + 0 * 384 + 0 * 64, b0 + 0 * 384 + 1 * 64, b0 + 1 * 384 + 0 * 64, b0 + 1 * 384 + 1 * 64,
                qy, yt0, y_stride, s0[0], s0[1], s0[6], s0[7]);
            idct_4blocks_soa_core<uint8_t, false>(
                b0 + 0 * 384 + 2 * 64, b0 + 0 * 384 + 3 * 64, b0 + 1 * 384 + 2 * 64, b0 + 1 * 384 + 3 * 64,
                qy, yb0, y_stride, s0[2], s0[3], s0[8], s0[9]);
            idct_4blocks_soa_core<uint8_t, false>(
                b0 + 2 * 384 + 0 * 64, b0 + 2 * 384 + 1 * 64, b0 + 3 * 384 + 0 * 64, b0 + 3 * 384 + 1 * 64,
                qy, yt0 + 32u, y_stride, s0[12], s0[13], s0[18], s0[19]);
            idct_4blocks_soa_core<uint8_t, false>(
                b0 + 2 * 384 + 2 * 64, b0 + 2 * 384 + 3 * 64, b0 + 3 * 384 + 2 * 64, b0 + 3 * 384 + 3 * 64,
                qy, yb0 + 32u, y_stride, s0[14], s0[15], s0[20], s0[21]);
            idct_4blocks_soa_core<int8_t, true>(
                b0 + 0 * 384 + 4 * 64, b0 + 1 * 384 + 4 * 64, b0 + 2 * 384 + 4 * 64, b0 + 3 * 384 + 4 * 64,
                qcb, cb_out + static_cast<size_t>(m) * 8u, c_stride, s0[4], s0[10], s0[16], s0[22]);
            idct_4blocks_soa_core<int8_t, true>(
                b0 + 0 * 384 + 5 * 64, b0 + 1 * 384 + 5 * 64, b0 + 2 * 384 + 5 * 64, b0 + 3 * 384 + 5 * 64,
                qcr, cr_out + static_cast<size_t>(m) * 8u, c_stride, s0[5], s0[11], s0[17], s0[23]);
            m += 4u;
        }
        while (m < num_mcus) {
            const int16_t* mb = blocks + static_cast<size_t>(m) * 6u * 64u;
            const BlockSparsity* msp = sparsities + static_cast<size_t>(m) * 6u;
            uint8_t* yt = y_out + static_cast<size_t>(m) * 16u;
            uint8_t* yb = yt + static_cast<size_t>(8u) * y_stride;
            idct_2blocks_impl<uint8_t, false>(mb + 0 * 64, mb + 1 * 64, qy.values, qy.values, yt, yt + 8, y_stride,
                                              msp[0], msp[1], qy.safe_c_limit, qy.dc_safe_limit, qy.dc_safe_limit, qy.ac_i8_safe);
            idct_2blocks_impl<uint8_t, false>(mb + 2 * 64, mb + 3 * 64, qy.values, qy.values, yb, yb + 8, y_stride,
                                              msp[2], msp[3], qy.safe_c_limit, qy.dc_safe_limit, qy.dc_safe_limit, qy.ac_i8_safe);
            idct_2blocks_impl<int8_t, true>(mb + 4 * 64, mb + 5 * 64, qcb.values, qcr.values,
                                            cb_out + static_cast<size_t>(m) * 8u,
                                            cr_out + static_cast<size_t>(m) * 8u,
                                            c_stride, msp[4], msp[5], lim_c, qcb.dc_safe_limit, qcr.dc_safe_limit, ac_safe_c);
            ++m;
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
        const uint16_t lim_c = (qcb.safe_c_limit < qcr.safe_c_limit) ? qcb.safe_c_limit : qcr.safe_c_limit;
        const bool ac_safe_c = qcb.ac_i8_safe && qcr.ac_i8_safe;
        uint32_t m = 0;
        while (m + 4u <= num_mcus) {
            const int16_t* b0 = blocks + static_cast<size_t>(m) * 4u * 64u;
            const BlockSparsity* s0 = sparsities + static_cast<size_t>(m) * 4u;
            idct_4blocks_soa_core<uint8_t, false>(
                b0 + 0 * 64, b0 + 1 * 64, b0 + 256 + 0 * 64, b0 + 256 + 1 * 64,
                qy, y_out + static_cast<size_t>(m) * 16u, y_stride, s0[0], s0[1], s0[4], s0[5]);
            idct_4blocks_soa_core<uint8_t, false>(
                b0 + 512 + 0 * 64, b0 + 512 + 1 * 64, b0 + 768 + 0 * 64, b0 + 768 + 1 * 64,
                qy, y_out + static_cast<size_t>(m + 2u) * 16u, y_stride, s0[8], s0[9], s0[12], s0[13]);
            idct_4blocks_soa_core<int8_t, true>(
                b0 + 2 * 64, b0 + 256 + 2 * 64, b0 + 512 + 2 * 64, b0 + 768 + 2 * 64,
                qcb, cb_out + static_cast<size_t>(m) * 8u, c_stride, s0[2], s0[6], s0[10], s0[14]);
            idct_4blocks_soa_core<int8_t, true>(
                b0 + 3 * 64, b0 + 256 + 3 * 64, b0 + 512 + 3 * 64, b0 + 768 + 3 * 64,
                qcr, cr_out + static_cast<size_t>(m) * 8u, c_stride, s0[3], s0[7], s0[11], s0[15]);
            m += 4u;
        }
        while (m + 2u <= num_mcus) {
            const int16_t* b0 = blocks + static_cast<size_t>(m) * 4u * 64u;
            const int16_t* b1 = b0 + 4u * 64u;
            const BlockSparsity* s0 = sparsities + static_cast<size_t>(m) * 4u;
            const BlockSparsity* s1 = s0 + 4u;
            idct_4blocks_soa_core<uint8_t, false>(
                b0 + 0 * 64, b0 + 1 * 64, b1 + 0 * 64, b1 + 1 * 64,
                qy, y_out + static_cast<size_t>(m) * 16u, y_stride, s0[0], s0[1], s1[0], s1[1]);
            idct_2blocks_impl<int8_t, true>(b0 + 2 * 64, b0 + 3 * 64, qcb.values, qcr.values,
                                            cb_out + static_cast<size_t>(m) * 8u,
                                            cr_out + static_cast<size_t>(m) * 8u,
                                            c_stride, s0[2], s0[3], lim_c, qcb.dc_safe_limit, qcr.dc_safe_limit, ac_safe_c);
            idct_2blocks_impl<int8_t, true>(b1 + 2 * 64, b1 + 3 * 64, qcb.values, qcr.values,
                                            cb_out + static_cast<size_t>(m + 1u) * 8u,
                                            cr_out + static_cast<size_t>(m + 1u) * 8u,
                                            c_stride, s1[2], s1[3], lim_c, qcb.dc_safe_limit, qcr.dc_safe_limit, ac_safe_c);
            m += 2u;
        }
        if (m < num_mcus) {
            const int16_t* mb = blocks + static_cast<size_t>(m) * 4u * 64u;
            const BlockSparsity* msp = sparsities + static_cast<size_t>(m) * 4u;
            uint8_t* yt = y_out + static_cast<size_t>(m) * 16u;
            idct_2blocks_impl<uint8_t, false>(mb + 0 * 64, mb + 1 * 64, qy.values, qy.values, yt, yt + 8, y_stride,
                                              msp[0], msp[1], qy.safe_c_limit, qy.dc_safe_limit, qy.dc_safe_limit, qy.ac_i8_safe);
            idct_2blocks_impl<int8_t, true>(mb + 2 * 64, mb + 3 * 64, qcb.values, qcr.values,
                                            cb_out + static_cast<size_t>(m) * 8u,
                                            cr_out + static_cast<size_t>(m) * 8u,
                                            c_stride, msp[2], msp[3], lim_c, qcb.dc_safe_limit, qcr.dc_safe_limit, ac_safe_c);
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
        while (m + 4u <= num_mcus) {
            const int16_t* b0 = blocks + static_cast<size_t>(m) * 3u * 64u;
            const BlockSparsity* s0 = sparsities + static_cast<size_t>(m) * 3u;
            const size_t off = static_cast<size_t>(m) * 8u;
            idct_4blocks_soa_core<uint8_t, false>(
                b0 + 0 * 192 + 0 * 64, b0 + 1 * 192 + 0 * 64, b0 + 2 * 192 + 0 * 64, b0 + 3 * 192 + 0 * 64,
                qy, y_out + off, y_stride, s0[0], s0[3], s0[6], s0[9]);
            idct_4blocks_soa_core<int8_t, true>(
                b0 + 0 * 192 + 1 * 64, b0 + 1 * 192 + 1 * 64, b0 + 2 * 192 + 1 * 64, b0 + 3 * 192 + 1 * 64,
                qcb, cb_out + off, c_stride, s0[1], s0[4], s0[7], s0[10]);
            idct_4blocks_soa_core<int8_t, true>(
                b0 + 0 * 192 + 2 * 64, b0 + 1 * 192 + 2 * 64, b0 + 2 * 192 + 2 * 64, b0 + 3 * 192 + 2 * 64,
                qcr, cr_out + off, c_stride, s0[2], s0[5], s0[8], s0[11]);
            m += 4u;
        }
        while (m + 2u <= num_mcus) {
            const int16_t* mb0 = blocks + static_cast<size_t>(m) * 3u * 64u;
            const int16_t* mb1 = mb0 + 3u * 64u;
            const BlockSparsity* msp0 = sparsities + static_cast<size_t>(m) * 3u;
            const BlockSparsity* msp1 = msp0 + 3u;
            const size_t off = static_cast<size_t>(m) * 8u;
            idct_2blocks_impl<uint8_t, false>(mb0 + 0 * 64, mb1 + 0 * 64, qy.values, qy.values,
                                              y_out + off, y_out + off + 8, y_stride,
                                              msp0[0], msp1[0], qy.safe_c_limit, qy.dc_safe_limit, qy.dc_safe_limit, qy.ac_i8_safe);
            idct_2blocks_impl<int8_t, true>(mb0 + 1 * 64, mb1 + 1 * 64, qcb.values, qcb.values,
                                            cb_out + off, cb_out + off + 8, c_stride,
                                            msp0[1], msp1[1], qcb.safe_c_limit, qcb.dc_safe_limit, qcb.dc_safe_limit, qcb.ac_i8_safe);
            idct_2blocks_impl<int8_t, true>(mb0 + 2 * 64, mb1 + 2 * 64, qcr.values, qcr.values,
                                            cr_out + off, cr_out + off + 8, c_stride,
                                            msp0[2], msp1[2], qcr.safe_c_limit, qcr.dc_safe_limit, qcr.dc_safe_limit, qcr.ac_i8_safe);
            m += 2u;
        }
        if (m < num_mcus) {
            const int16_t* mb = blocks + static_cast<size_t>(m) * 3u * 64u;
            const BlockSparsity* msp = sparsities + static_cast<size_t>(m) * 3u;
            idct_1block_avx512_fast<uint8_t, false>(
                mb + 0 * 64, qy, y_out + static_cast<size_t>(m) * 8u, y_stride, msp[0]);
            const uint16_t lim_c = (qcb.safe_c_limit < qcr.safe_c_limit) ? qcb.safe_c_limit : qcr.safe_c_limit;
            idct_2blocks_impl<int8_t, true>(
                mb + 1 * 64, mb + 2 * 64, qcb.values, qcr.values,
                cb_out + static_cast<size_t>(m) * 8u, cr_out + static_cast<size_t>(m) * 8u, c_stride,
                msp[1], msp[2], lim_c, qcb.dc_safe_limit, qcr.dc_safe_limit, qcb.ac_i8_safe && qcr.ac_i8_safe);
        }
    }
    LJ_NOINLINE static void idct_gray_batch(const int16_t* LJ_RESTRICT blocks,
                                            const BlockSparsity* LJ_RESTRICT sparsities,
                                            const QuantTableData& qy,
                                            uint8_t* LJ_RESTRICT y_out, uint32_t y_stride,
                                            uint32_t num_mcus) noexcept {
        uint32_t m = 0;
        while (m + 4u <= num_mcus) {
            const int16_t* b0 = blocks + static_cast<size_t>(m) * 64u;
            idct_4blocks_soa_core<uint8_t, false>(
                b0 + 0 * 64, b0 + 1 * 64, b0 + 2 * 64, b0 + 3 * 64,
                qy, y_out + static_cast<size_t>(m) * 8u, y_stride,
                sparsities[m], sparsities[m + 1u], sparsities[m + 2u], sparsities[m + 3u]);
            m += 4u;
        }
        while (m + 2u <= num_mcus) {
            idct_2blocks_impl<uint8_t, false>(
                blocks + static_cast<size_t>(m) * 64u,
                blocks + static_cast<size_t>(m + 1u) * 64u,
                qy.values, qy.values,
                y_out + static_cast<size_t>(m) * 8u,
                y_out + static_cast<size_t>(m + 1u) * 8u,
                y_stride, sparsities[m], sparsities[m + 1u],
                qy.safe_c_limit, qy.dc_safe_limit, qy.dc_safe_limit, qy.ac_i8_safe);
            m += 2u;
        }
        if (m < num_mcus) {
            idct_1block_avx512_fast<uint8_t, false>(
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
        if (use_nt) {
            fused_h2v2_fancy_range_avx512<true>(y, cb_c, cb_n, cr_c, cr_n, dst, in_w, out_w, fmt, x_begin, x_end);
        } else {
            fused_h2v2_fancy_range_avx512<false>(y, cb_c, cb_n, cr_c, cr_n, dst, in_w, out_w, fmt, x_begin, x_end);
        }
    }
    static void fused_h2v2_fancy_pair_range(const uint8_t* y0, const uint8_t* y1,
                                            const int8_t* cb_up, const int8_t* cb_cur, const int8_t* cb_dn,
                                            const int8_t* cr_up, const int8_t* cr_cur, const int8_t* cr_dn,
                                            uint8_t* dst0, uint8_t* dst1,
                                            uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                            uint32_t x_begin, uint32_t x_end, bool use_nt = false) noexcept {
        if (use_nt) {
            fused_h2v2_fancy_pair_range_avx512<true>(y0, y1, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, dst0, dst1, in_w, out_w, fmt, x_begin, x_end);
        } else {
            fused_h2v2_fancy_pair_range_avx512<false>(y0, y1, cb_up, cb_cur, cb_dn, cr_up, cr_cur, cr_dn, dst0, dst1, in_w, out_w, fmt, x_begin, x_end);
        }
    }
    static void fused_h2v1_fancy_range(const uint8_t* y, const int8_t* cb_c, const int8_t* cr_c,
                                       uint8_t* dst, uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                       uint32_t x_begin, uint32_t x_end, bool use_nt = false) noexcept {
        if (use_nt) {
            fused_h2v1_fancy_range_avx512<true>(y, cb_c, cr_c, dst, in_w, out_w, fmt, x_begin, x_end);
        } else {
            fused_h2v1_fancy_range_avx512<false>(y, cb_c, cr_c, dst, in_w, out_w, fmt, x_begin, x_end);
        }
    }
    static void fused_h2_box_range(const uint8_t* y, const int8_t* cb_c, const int8_t* cr_c,
                                   uint8_t* dst, uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                   uint32_t x_begin, uint32_t x_end, bool use_nt = false) noexcept {
        if (use_nt) {
            fused_h2_box_range_avx512<true>(y, cb_c, cr_c, dst, in_w, out_w, fmt, x_begin, x_end);
        } else {
            fused_h2_box_range_avx512<false>(y, cb_c, cr_c, dst, in_w, out_w, fmt, x_begin, x_end);
        }
    }
    static void fused_h2v2_box_pair_range(const uint8_t* y0, const uint8_t* y1,
                                          const int8_t* cb_c, const int8_t* cr_c,
                                          uint8_t* dst0, uint8_t* dst1,
                                          uint32_t in_w, uint32_t out_w, PixelFormat fmt,
                                          uint32_t x_begin, uint32_t x_end, bool use_nt = false) noexcept {
        if (use_nt) {
            fused_h2v2_box_pair_range_avx512<true>(y0, y1, cb_c, cr_c, dst0, dst1, in_w, out_w, fmt, x_begin, x_end);
        } else {
            fused_h2v2_box_pair_range_avx512<false>(y0, y1, cb_c, cr_c, dst0, dst1, in_w, out_w, fmt, x_begin, x_end);
        }
    }
    static void ycbcr_444_range(const uint8_t* y, const int8_t* cb_c, const int8_t* cr_c,
                                uint8_t* dst, uint32_t out_w, PixelFormat fmt,
                                uint32_t x_begin, uint32_t x_end, bool use_nt = false) noexcept {
        if (use_nt) {
            ycbcr_444_range_avx512<true>(y, cb_c, cr_c, dst, out_w, fmt, x_begin, x_end);
        } else {
            ycbcr_444_range_avx512<false>(y, cb_c, cr_c, dst, out_w, fmt, x_begin, x_end);
        }
    }
    static void gray_to_packed_row(const uint8_t* y, uint8_t* dst, uint32_t out_w, PixelFormat fmt, bool use_nt = false) noexcept {
        gray_to_packed_range(y, dst, out_w, fmt, 0u, out_w, use_nt);
    }
    static void gray_to_packed_range(const uint8_t* y, uint8_t* dst, uint32_t out_w, PixelFormat fmt,
                                     uint32_t x_begin, uint32_t x_end, bool use_nt = false) noexcept {
        if (use_nt) {
            gray_to_packed_range_avx512<true>(y, dst, out_w, fmt, x_begin, x_end);
        } else {
            gray_to_packed_range_avx512<false>(y, dst, out_w, fmt, x_begin, x_end);
        }
    }
};

} // namespace

const common::BufferedKernels& buffered_kernels_avx512() noexcept {
    static constexpr auto kernels = common::buffered_kernels<Avx512Traits>(common::detail::emit_scanline_strip<Avx512Traits>);
    return kernels;
}

ErrorCode reconstruct_buffered_avx512(const ParsedFrame& frame,
                                 const ComponentCoeffs comp_coeffs[4],
                                 const DecodeOptions& opt, LeasedArena& arena,
                                 HostSurface& dst, IExecutor* exec) noexcept {
    return common::reconstruct_buffered(buffered_kernels_avx512(), frame, comp_coeffs, opt, arena, dst, exec);
}

DecodeResult decode_single_scan_avx512(std::span<const uint8_t> src,
                                       const ParsedFrame& frame,
                                       size_t entropy_start,
                                       const DecodeOptions& opt,
                                       LeasedArena& arena,
                                       HostSurface& dst,
                                       EntropyStats* stats,
                                       IExecutor* exec,
                                       CustomHuffCache* huff_cache) noexcept {
    return common::decode_single_scan_streaming<Avx512Traits>(
        src, frame, entropy_start, opt, arena, dst, stats, exec, huff_cache);
}

} // namespace litejpeg::kernels::x86
