// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "kernels/scalar/scalar_kernels.hpp"
#include <type_traits>
#include "platform/compiler.hpp"

namespace litejpeg::kernels::scalar {

namespace {

constexpr int64_t kConstBits = 13;
constexpr int64_t kPass1Bits = 2;

// Loeffler integer IDCT rotation constants with 13 fractional bits.
constexpr int64_t FIX_0_298631336 = 2446;
constexpr int64_t FIX_0_390180644 = 3196;
constexpr int64_t FIX_0_541196100 = 4433;
constexpr int64_t FIX_0_765366865 = 6270;
constexpr int64_t FIX_0_899976223 = 7373;
constexpr int64_t FIX_1_175875602 = 9633;
constexpr int64_t FIX_1_501321110 = 12299;
constexpr int64_t FIX_1_847759065 = 15137;
constexpr int64_t FIX_1_961570560 = 16069;
constexpr int64_t FIX_2_053119869 = 16819;
constexpr int64_t FIX_2_562915447 = 20995;
constexpr int64_t FIX_3_072711026 = 25172;

// Cosine weights for the reduced IDCT, rounded to 13 fractional bits.
constexpr int64_t FIX_0_211164243 = 1730;
constexpr int64_t FIX_0_509795579 = 4176;
constexpr int64_t FIX_0_601344887 = 4926;
constexpr int64_t FIX_0_720959822 = 5906;
constexpr int64_t FIX_0_850430095 = 6967;
constexpr int64_t FIX_1_061594338 = 8697;
constexpr int64_t FIX_1_272758580 = 10426;
constexpr int64_t FIX_1_451774982 = 11893;
constexpr int64_t FIX_2_172734804 = 17799;
constexpr int64_t FIX_3_624509785 = 29692;

LJ_FORCE_INLINE int64_t descale(int64_t x, int n) noexcept {
    return (x + (1LL << (n - 1))) >> n;
}

template <bool Is12Bit = false>
LJ_FORCE_INLINE int32_t centered_sample(int64_t value) noexcept {
    if constexpr (Is12Bit) {
        return static_cast<int32_t>(value < -2048 ? -2048 : value > 2047 ? 2047 : value);
    } else {
        return static_cast<int32_t>(value < -128 ? -128 : value > 127 ? 127 : value);
    }
}

template <typename SampleT, bool SignedCentered, bool Is12Bit = false>
LJ_FORCE_INLINE SampleT store_sample(int32_t s) noexcept {
    if constexpr (Is12Bit) {
        const int32_t v = s + 2048;
        return static_cast<SampleT>(v < 0 ? 0 : v > 4095 ? 4095 : v);
    } else if constexpr (SignedCentered) {
        return detail::clamp_i8(s);
    } else {
        return detail::clamp_u8(s + 128);
    }
}

template <typename SampleT, bool SignedCentered, bool Is12Bit = false>
void idct_8x8_islow_impl(const int16_t* coeffs, const uint16_t* quant,
                         SampleT* out, size_t out_stride) noexcept {
    int64_t ws[64];

    // Pass 1: process columns -> ws
    for (int col = 0; col < 8; ++col) {
        const int64_t in0 = static_cast<int64_t>(coeffs[0 * 8 + col]) * quant[0 * 8 + col];
        const int64_t in1 = static_cast<int64_t>(coeffs[1 * 8 + col]) * quant[1 * 8 + col];
        const int64_t in2 = static_cast<int64_t>(coeffs[2 * 8 + col]) * quant[2 * 8 + col];
        const int64_t in3 = static_cast<int64_t>(coeffs[3 * 8 + col]) * quant[3 * 8 + col];
        const int64_t in4 = static_cast<int64_t>(coeffs[4 * 8 + col]) * quant[4 * 8 + col];
        const int64_t in5 = static_cast<int64_t>(coeffs[5 * 8 + col]) * quant[5 * 8 + col];
        const int64_t in6 = static_cast<int64_t>(coeffs[6 * 8 + col]) * quant[6 * 8 + col];
        const int64_t in7 = static_cast<int64_t>(coeffs[7 * 8 + col]) * quant[7 * 8 + col];

        if ((in1 | in2 | in3 | in4 | in5 | in6 | in7) == 0) {
            const int64_t dcval = in0 * (1LL << kPass1Bits);
            for (int r = 0; r < 8; ++r) {
                ws[r * 8 + col] = dcval;
            }
            continue;
        }

        // Even part
        int64_t z2 = in2;
        int64_t z3 = in6;
        int64_t z1 = (z2 + z3) * FIX_0_541196100;
        int64_t tmp2 = z1 + z3 * (-FIX_1_847759065);
        int64_t tmp3 = z1 + z2 * FIX_0_765366865;

        z2 = in0;
        z3 = in4;
        int64_t tmp0 = (z2 + z3) * (1LL << kConstBits);
        int64_t tmp1 = (z2 - z3) * (1LL << kConstBits);

        const int64_t tmp10 = tmp0 + tmp3;
        const int64_t tmp13 = tmp0 - tmp3;
        const int64_t tmp11 = tmp1 + tmp2;
        const int64_t tmp12 = tmp1 - tmp2;

        // Odd part
        tmp0 = in7;
        tmp1 = in5;
        tmp2 = in3;
        tmp3 = in1;

        z1 = tmp0 + tmp3;
        z2 = tmp1 + tmp2;
        z3 = tmp0 + tmp2;
        int64_t z4 = tmp1 + tmp3;
        int64_t z5 = (z3 + z4) * FIX_1_175875602;

        tmp0 = tmp0 * FIX_0_298631336;
        tmp1 = tmp1 * FIX_2_053119869;
        tmp2 = tmp2 * FIX_3_072711026;
        tmp3 = tmp3 * FIX_1_501321110;
        z1 = z1 * (-FIX_0_899976223);
        z2 = z2 * (-FIX_2_562915447);
        z3 = z3 * (-FIX_1_961570560);
        z4 = z4 * (-FIX_0_390180644);

        z3 += z5;
        z4 += z5;

        tmp0 += z1 + z3;
        tmp1 += z2 + z4;
        tmp2 += z2 + z3;
        tmp3 += z1 + z4;

        constexpr int kShift = static_cast<int>(kConstBits - kPass1Bits);
        ws[0 * 8 + col] = descale(tmp10 + tmp3, kShift);
        ws[7 * 8 + col] = descale(tmp10 - tmp3, kShift);
        ws[1 * 8 + col] = descale(tmp11 + tmp2, kShift);
        ws[6 * 8 + col] = descale(tmp11 - tmp2, kShift);
        ws[2 * 8 + col] = descale(tmp12 + tmp1, kShift);
        ws[5 * 8 + col] = descale(tmp12 - tmp1, kShift);
        ws[3 * 8 + col] = descale(tmp13 + tmp0, kShift);
        ws[4 * 8 + col] = descale(tmp13 - tmp0, kShift);
    }

    // Pass 2: process rows -> out
    constexpr int kOutShift = static_cast<int>(kConstBits + kPass1Bits + 3);
    for (int row = 0; row < 8; ++row) {
        const int64_t* w = ws + row * 8;
        SampleT* dst = out + static_cast<size_t>(row) * out_stride;

        if ((w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) == 0) {
            const int32_t sample = centered_sample<Is12Bit>(descale(w[0], static_cast<int>(kPass1Bits + 3)));
            const SampleT v = store_sample<SampleT, SignedCentered, Is12Bit>(sample);
            for (int c = 0; c < 8; ++c) dst[c] = v;
            continue;
        }

        int64_t z2 = w[2];
        int64_t z3 = w[6];
        int64_t z1 = (z2 + z3) * FIX_0_541196100;
        int64_t tmp2 = z1 + z3 * (-FIX_1_847759065);
        int64_t tmp3 = z1 + z2 * FIX_0_765366865;

        int64_t tmp0 = (w[0] + w[4]) * (1LL << kConstBits);
        int64_t tmp1 = (w[0] - w[4]) * (1LL << kConstBits);

        const int64_t tmp10 = tmp0 + tmp3;
        const int64_t tmp13 = tmp0 - tmp3;
        const int64_t tmp11 = tmp1 + tmp2;
        const int64_t tmp12 = tmp1 - tmp2;

        tmp0 = w[7];
        tmp1 = w[5];
        tmp2 = w[3];
        tmp3 = w[1];

        z1 = tmp0 + tmp3;
        z2 = tmp1 + tmp2;
        z3 = tmp0 + tmp2;
        int64_t z4 = tmp1 + tmp3;
        int64_t z5 = (z3 + z4) * FIX_1_175875602;

        tmp0 = tmp0 * FIX_0_298631336;
        tmp1 = tmp1 * FIX_2_053119869;
        tmp2 = tmp2 * FIX_3_072711026;
        tmp3 = tmp3 * FIX_1_501321110;
        z1 = z1 * (-FIX_0_899976223);
        z2 = z2 * (-FIX_2_562915447);
        z3 = z3 * (-FIX_1_961570560);
        z4 = z4 * (-FIX_0_390180644);

        z3 += z5;
        z4 += z5;

        tmp0 += z1 + z3;
        tmp1 += z2 + z4;
        tmp2 += z2 + z3;
        tmp3 += z1 + z4;

        const int32_t s0 = centered_sample<Is12Bit>(descale(tmp10 + tmp3, kOutShift));
        const int32_t s7 = centered_sample<Is12Bit>(descale(tmp10 - tmp3, kOutShift));
        const int32_t s1 = centered_sample<Is12Bit>(descale(tmp11 + tmp2, kOutShift));
        const int32_t s6 = centered_sample<Is12Bit>(descale(tmp11 - tmp2, kOutShift));
        const int32_t s2 = centered_sample<Is12Bit>(descale(tmp12 + tmp1, kOutShift));
        const int32_t s5 = centered_sample<Is12Bit>(descale(tmp12 - tmp1, kOutShift));
        const int32_t s3 = centered_sample<Is12Bit>(descale(tmp13 + tmp0, kOutShift));
        const int32_t s4 = centered_sample<Is12Bit>(descale(tmp13 - tmp0, kOutShift));

        dst[0] = store_sample<SampleT, SignedCentered, Is12Bit>(s0);
        dst[1] = store_sample<SampleT, SignedCentered, Is12Bit>(s1);
        dst[2] = store_sample<SampleT, SignedCentered, Is12Bit>(s2);
        dst[3] = store_sample<SampleT, SignedCentered, Is12Bit>(s3);
        dst[4] = store_sample<SampleT, SignedCentered, Is12Bit>(s4);
        dst[5] = store_sample<SampleT, SignedCentered, Is12Bit>(s5);
        dst[6] = store_sample<SampleT, SignedCentered, Is12Bit>(s6);
        dst[7] = store_sample<SampleT, SignedCentered, Is12Bit>(s7);
    }
}

template <typename SampleT, bool SignedCentered, bool Is12Bit = false>
void idct_4x4_islow_impl(const int16_t* coeffs, const uint16_t* quant,
                         SampleT* out, size_t out_stride) noexcept {
    // Averaging adjacent IDCT samples cancels frequency 4. Frequencies 0, 1, 2, 3, 5, 6 and 7 remain.
    int64_t ws[4 * 8]{};

    for (int col = 0; col < 8; ++col) {
        const int64_t in0 = static_cast<int64_t>(coeffs[0 * 8 + col]) * quant[0 * 8 + col];
        const int64_t in1 = static_cast<int64_t>(coeffs[1 * 8 + col]) * quant[1 * 8 + col];
        const int64_t in2 = static_cast<int64_t>(coeffs[2 * 8 + col]) * quant[2 * 8 + col];
        const int64_t in3 = static_cast<int64_t>(coeffs[3 * 8 + col]) * quant[3 * 8 + col];
        const int64_t in5 = static_cast<int64_t>(coeffs[5 * 8 + col]) * quant[5 * 8 + col];
        const int64_t in6 = static_cast<int64_t>(coeffs[6 * 8 + col]) * quant[6 * 8 + col];
        const int64_t in7 = static_cast<int64_t>(coeffs[7 * 8 + col]) * quant[7 * 8 + col];

        if ((in1 | in2 | in3 | in5 | in6 | in7) == 0) {
            const int64_t dcval = in0 * (1LL << kPass1Bits);
            ws[0 * 8 + col] = dcval;
            ws[1 * 8 + col] = dcval;
            ws[2 * 8 + col] = dcval;
            ws[3 * 8 + col] = dcval;
            continue;
        }

        // Even part (frequencies 0, 2, 6)
        int64_t tmp0 = in0 * (1LL << (kConstBits + 1));
        int64_t tmp2 = in2 * FIX_1_847759065 + in6 * (-FIX_0_765366865);
        const int64_t tmp10 = tmp0 + tmp2;
        const int64_t tmp12 = tmp0 - tmp2;

        // Odd part (frequencies 1, 3, 5, 7)
        const int64_t z1 = in7;
        const int64_t z2 = in5;
        const int64_t z3 = in3;
        const int64_t z4 = in1;

        tmp0 = z1 * (-FIX_0_211164243) + z2 * FIX_1_451774982 +
               z3 * (-FIX_2_172734804) + z4 * FIX_1_061594338;
        tmp2 = z1 * (-FIX_0_509795579) + z2 * (-FIX_0_601344887) +
               z3 * FIX_0_899976223 + z4 * FIX_2_562915447;

        constexpr int kShift = static_cast<int>(kConstBits - kPass1Bits + 1);
        ws[0 * 8 + col] = descale(tmp10 + tmp2, kShift);
        ws[3 * 8 + col] = descale(tmp10 - tmp2, kShift);
        ws[1 * 8 + col] = descale(tmp12 + tmp0, kShift);
        ws[2 * 8 + col] = descale(tmp12 - tmp0, kShift);
    }

    constexpr int kOutShift = static_cast<int>(kConstBits + kPass1Bits + 4);
    for (int row = 0; row < 4; ++row) {
        const int64_t* w = ws + row * 8;
        SampleT* dst = out + static_cast<size_t>(row) * out_stride;

        if ((w[1] | w[2] | w[3] | w[5] | w[6] | w[7]) == 0) {
            const int32_t sample = centered_sample<Is12Bit>(descale(w[0], static_cast<int>(kPass1Bits + 3)));
            const SampleT v = store_sample<SampleT, SignedCentered, Is12Bit>(sample);
            dst[0] = dst[1] = dst[2] = dst[3] = v;
            continue;
        }

        int64_t tmp0 = w[0] * (1LL << (kConstBits + 1));
        int64_t tmp2 = w[2] * FIX_1_847759065 + w[6] * (-FIX_0_765366865);
        const int64_t tmp10 = tmp0 + tmp2;
        const int64_t tmp12 = tmp0 - tmp2;

        const int64_t z1 = w[7];
        const int64_t z2 = w[5];
        const int64_t z3 = w[3];
        const int64_t z4 = w[1];

        tmp0 = z1 * (-FIX_0_211164243) + z2 * FIX_1_451774982 +
               z3 * (-FIX_2_172734804) + z4 * FIX_1_061594338;
        tmp2 = z1 * (-FIX_0_509795579) + z2 * (-FIX_0_601344887) +
               z3 * FIX_0_899976223 + z4 * FIX_2_562915447;

        const int32_t s0 = centered_sample<Is12Bit>(descale(tmp10 + tmp2, kOutShift));
        const int32_t s3 = centered_sample<Is12Bit>(descale(tmp10 - tmp2, kOutShift));
        const int32_t s1 = centered_sample<Is12Bit>(descale(tmp12 + tmp0, kOutShift));
        const int32_t s2 = centered_sample<Is12Bit>(descale(tmp12 - tmp0, kOutShift));

        dst[0] = store_sample<SampleT, SignedCentered, Is12Bit>(s0);
        dst[1] = store_sample<SampleT, SignedCentered, Is12Bit>(s1);
        dst[2] = store_sample<SampleT, SignedCentered, Is12Bit>(s2);
        dst[3] = store_sample<SampleT, SignedCentered, Is12Bit>(s3);
    }
}

template <typename SampleT, bool SignedCentered, bool Is12Bit = false>
void idct_2x2_islow_impl(const int16_t* coeffs, const uint16_t* quant,
                         SampleT* out, size_t out_stride) noexcept {
    // Averaging groups of four IDCT samples preserves DC and the odd frequencies.
    int64_t ws[2 * 8]{};

    for (int col = 0; col < 8; ++col) {
        const int64_t in0 = static_cast<int64_t>(coeffs[0 * 8 + col]) * quant[0 * 8 + col];
        const int64_t in1 = static_cast<int64_t>(coeffs[1 * 8 + col]) * quant[1 * 8 + col];
        const int64_t in3 = static_cast<int64_t>(coeffs[3 * 8 + col]) * quant[3 * 8 + col];
        const int64_t in5 = static_cast<int64_t>(coeffs[5 * 8 + col]) * quant[5 * 8 + col];
        const int64_t in7 = static_cast<int64_t>(coeffs[7 * 8 + col]) * quant[7 * 8 + col];

        if ((in1 | in3 | in5 | in7) == 0) {
            const int64_t dcval = in0 * (1LL << kPass1Bits);
            ws[0 * 8 + col] = dcval;
            ws[1 * 8 + col] = dcval;
            continue;
        }

        const int64_t tmp10 = in0 * (1LL << (kConstBits + 2));
        const int64_t tmp0  = in7 * (-FIX_0_720959822) + in5 * FIX_0_850430095 +
                              in3 * (-FIX_1_272758580) + in1 * FIX_3_624509785;

        constexpr int kShift = static_cast<int>(kConstBits - kPass1Bits + 2);
        ws[0 * 8 + col] = descale(tmp10 + tmp0, kShift);
        ws[1 * 8 + col] = descale(tmp10 - tmp0, kShift);
    }

    constexpr int kOutShift = static_cast<int>(kConstBits + kPass1Bits + 5);
    for (int row = 0; row < 2; ++row) {
        const int64_t* w = ws + row * 8;
        SampleT* dst = out + static_cast<size_t>(row) * out_stride;

        if ((w[1] | w[3] | w[5] | w[7]) == 0) {
            const int32_t sample = centered_sample<Is12Bit>(descale(w[0], static_cast<int>(kPass1Bits + 3)));
            const SampleT v = store_sample<SampleT, SignedCentered, Is12Bit>(sample);
            dst[0] = dst[1] = v;
            continue;
        }

        const int64_t tmp10 = w[0] * (1LL << (kConstBits + 2));
        const int64_t tmp0  = w[7] * (-FIX_0_720959822) + w[5] * FIX_0_850430095 +
                              w[3] * (-FIX_1_272758580) + w[1] * FIX_3_624509785;

        const int32_t s0 = centered_sample<Is12Bit>(descale(tmp10 + tmp0, kOutShift));
        const int32_t s1 = centered_sample<Is12Bit>(descale(tmp10 - tmp0, kOutShift));

        dst[0] = store_sample<SampleT, SignedCentered, Is12Bit>(s0);
        dst[1] = store_sample<SampleT, SignedCentered, Is12Bit>(s1);
    }
}

template <typename SampleT, bool SignedCentered>
void upsample_h2v2_fancy_impl(const SampleT* cur, const SampleT* neighbor,
                              SampleT* out, uint32_t in_w, uint32_t out_w) noexcept {
    if (in_w == 0 || out_w == 0) return;

    if (in_w == 1) {
        const int32_t s = 3 * static_cast<int32_t>(cur[0]) + static_cast<int32_t>(neighbor[0]);
        out[0] = static_cast<SampleT>((4 * s + 8) >> 4);
        if (out_w > 1) {
            out[1] = static_cast<SampleT>((4 * s + 7) >> 4);
        }
        return;
    }

    int32_t s_prev = 3 * static_cast<int32_t>(cur[0]) + static_cast<int32_t>(neighbor[0]);
    int32_t s_cur  = s_prev;

    // Pixel pair 0: left replicates s_prev = s_cur
    int32_t s_next = 3 * static_cast<int32_t>(cur[1]) + static_cast<int32_t>(neighbor[1]);
    out[0] = static_cast<SampleT>((3 * s_cur + s_prev + 8) >> 4);
    if (out_w > 1) {
        out[1] = static_cast<SampleT>((3 * s_cur + s_next + 7) >> 4);
    }

    for (uint32_t x = 1; x + 1 < in_w; ++x) {
        s_prev = s_cur;
        s_cur  = s_next;
        s_next = 3 * static_cast<int32_t>(cur[x + 1]) + static_cast<int32_t>(neighbor[x + 1]);

        const uint32_t ox = x * 2;
        if (ox < out_w) {
            out[ox] = static_cast<SampleT>((3 * s_cur + s_prev + 8) >> 4);
        }
        if (ox + 1 < out_w) {
            out[ox + 1] = static_cast<SampleT>((3 * s_cur + s_next + 7) >> 4);
        }
    }

    if (in_w >= 2) {
        const uint32_t x = in_w - 1;
        s_prev = s_cur;
        s_cur  = s_next;
        const uint32_t ox = x * 2;
        if (ox < out_w) {
            out[ox] = static_cast<SampleT>((3 * s_cur + s_prev + 8) >> 4);
        }
        if (ox + 1 < out_w) {
            out[ox + 1] = static_cast<SampleT>((3 * s_cur + s_cur + 7) >> 4);
        }
    }
}

template <typename SampleT>
void upsample_h2v1_fancy_impl(const SampleT* cur, SampleT* out,
                              uint32_t in_w, uint32_t out_w) noexcept {
    if (in_w == 0 || out_w == 0) return;
    if (in_w == 1) {
        out[0] = cur[0];
        if (out_w > 1) out[1] = cur[0];
        return;
    }

    // x = 0: left replicates cur[0], right uses cur[1]
    out[0] = cur[0];
    if (out_w > 1) {
        out[1] = static_cast<SampleT>((3 * static_cast<int32_t>(cur[0]) +
                                       static_cast<int32_t>(cur[1]) + 2) >> 2);
    }

    for (uint32_t x = 1; x + 1 < in_w; ++x) {
        const int32_t c = static_cast<int32_t>(cur[x]);
        const uint32_t ox = x * 2;
        if (ox < out_w) {
            out[ox] = static_cast<SampleT>((3 * c + static_cast<int32_t>(cur[x - 1]) + 1) >> 2);
        }
        if (ox + 1 < out_w) {
            out[ox + 1] = static_cast<SampleT>((3 * c + static_cast<int32_t>(cur[x + 1]) + 2) >> 2);
        }
    }

    if (in_w >= 2) {
        const uint32_t x = in_w - 1;
        const int32_t c = static_cast<int32_t>(cur[x]);
        const uint32_t ox = x * 2;
        if (ox < out_w) {
            out[ox] = static_cast<SampleT>((3 * c + static_cast<int32_t>(cur[x - 1]) + 1) >> 2);
        }
        if (ox + 1 < out_w) {
            out[ox + 1] = cur[x];
        }
    }
}

template <typename SampleT>
void upsample_h1v2_fancy_impl(const SampleT* cur, const SampleT* neighbor,
                              SampleT* out, uint32_t w, bool lower_phase) noexcept {
    const int32_t bias = lower_phase ? 2 : 1;
    for (uint32_t x = 0; x < w; ++x) {
        out[x] = static_cast<SampleT>(
            (3 * static_cast<int32_t>(cur[x]) + static_cast<int32_t>(neighbor[x]) + bias) >> 2);
    }
}

template <typename SampleT>
void upsample_box_impl(const SampleT* cur, SampleT* out, uint32_t in_w, uint32_t out_w,
                       uint8_t h_ratio) noexcept {
    if (h_ratio == 1) {
        for (uint32_t x = 0; x < out_w; ++x) {
            out[x] = (x < in_w) ? cur[x] : cur[in_w - 1];
        }
        return;
    }
    uint32_t ox = 0;
    for (uint32_t x = 0; x < in_w && ox < out_w; ++x) {
        const SampleT v = cur[x];
        for (uint8_t r = 0; r < h_ratio && ox < out_w; ++r) {
            out[ox++] = v;
        }
    }
}

} // namespace

void idct_8x8_islow_u8(const int16_t* coeffs, const uint16_t* quant,
                       uint8_t* out, size_t out_stride) noexcept {
    idct_8x8_islow_impl<uint8_t, false>(coeffs, quant, out, out_stride);
}
void idct_8x8_islow_i8(const int16_t* coeffs, const uint16_t* quant,
                       int8_t* out, size_t out_stride) noexcept {
    idct_8x8_islow_impl<int8_t, true>(coeffs, quant, out, out_stride);
}

void idct_4x4_islow_u8(const int16_t* coeffs, const uint16_t* quant,
                       uint8_t* out, size_t out_stride) noexcept {
    idct_4x4_islow_impl<uint8_t, false>(coeffs, quant, out, out_stride);
}
void idct_4x4_islow_i8(const int16_t* coeffs, const uint16_t* quant,
                       int8_t* out, size_t out_stride) noexcept {
    idct_4x4_islow_impl<int8_t, true>(coeffs, quant, out, out_stride);
}

void idct_2x2_islow_u8(const int16_t* coeffs, const uint16_t* quant,
                       uint8_t* out, size_t out_stride) noexcept {
    idct_2x2_islow_impl<uint8_t, false>(coeffs, quant, out, out_stride);
}
void idct_2x2_islow_i8(const int16_t* coeffs, const uint16_t* quant,
                       int8_t* out, size_t out_stride) noexcept {
    idct_2x2_islow_impl<int8_t, true>(coeffs, quant, out, out_stride);
}

void idct_1x1_islow_u8(const int16_t* coeffs, const uint16_t* quant,
                       uint8_t* out, size_t /*out_stride*/) noexcept {
    const int64_t dc = static_cast<int64_t>(coeffs[0]) * quant[0];
    const int32_t sample = centered_sample(descale(dc, 3));
    out[0] = detail::clamp_u8(sample + 128);
}

void idct_1x1_islow_i8(const int16_t* coeffs, const uint16_t* quant,
                       int8_t* out, size_t /*out_stride*/) noexcept {
    const int64_t dc = static_cast<int64_t>(coeffs[0]) * quant[0];
    const int32_t sample = centered_sample(descale(dc, 3));
    out[0] = detail::clamp_i8(sample);
}

namespace {

// One dimension of the inverse scaled Arai-Agui-Nakajima factorization.
// Rotations retain eight fractional bits. The scale along each frequency
// axis is absorbed into the quantizer before either pass.
void aan_inverse(const int64_t* f, int64_t* samples, size_t stride) noexcept {
    const auto dc_sum = f[0] + f[4], dc_diff = f[0] - f[4];
    const auto even_sum = f[2] + f[6];
    const auto even_rot = ((362 * (f[2] - f[6])) >> 8) - even_sum;
    const int64_t even[] = {dc_sum + even_sum, dc_diff + even_rot,
                            dc_diff - even_rot, dc_sum - even_sum};
    const auto inner = f[3] + f[5], outer = f[1] + f[7];
    const auto delta = f[5] - f[3], edge = f[1] - f[7];
    const auto rotation = (473 * (delta + edge)) >> 8;
    const auto odd0 = inner + outer;
    const auto odd1 = rotation + ((-669 * delta) >> 8) - odd0;
    const auto odd2 = ((362 * (outer - inner)) >> 8) - odd1;
    const auto odd3 = ((277 * edge) >> 8) - rotation + odd2;
    const int64_t odd[] = {odd0, odd1, odd2, -odd3};
    for (unsigned i = 0; i < 4; ++i) {
        samples[i * stride] = even[i] + odd[i];
        samples[(7u - i) * stride] = even[i] - odd[i];
    }
}

template<typename T>
void aan_block(const int16_t* coeffs, const uint16_t* quant, T* out, size_t stride) noexcept {
    // round(2^14 * a[u] * a[v]), a[0]=1, a[k]=sqrt(2)*cos(k*pi/16).
    static constexpr uint16_t weights[64] = {
        16384, 22725, 21407, 19266, 16384, 12873, 8867, 4520,
        22725, 31521, 29692, 26722, 22725, 17855, 12299, 6270,
        21407, 29692, 27969, 25172, 21407, 16819, 11585, 5906,
        19266, 26722, 25172, 22654, 19266, 15137, 10426, 5315,
        16384, 22725, 21407, 19266, 16384, 12873, 8867, 4520,
        12873, 17855, 16819, 15137, 12873, 10114, 6967, 3552,
        8867, 12299, 11585, 10426, 8867, 6967, 4799, 2446,
        4520, 6270, 5906, 5315, 4520, 3552, 2446, 1247
    };
    int64_t rows[64];
    for (unsigned x = 0; x < 8; ++x) {
        int64_t column[8];
        for (unsigned y = 0; y < 8; ++y) {
            const auto i = 8 * y + x;
            const auto multiplier = (uint32_t{quant[i]} * weights[i] + 2048u) >> 12;
            column[y] = int64_t{coeffs[i]} * multiplier;
        }
        aan_inverse(column, rows + x, 8);
    }
    for (unsigned y = 0; y < 8; ++y) {
        int64_t samples[8];
        aan_inverse(rows + 8 * y, samples, 1);
        for (unsigned x = 0; x < 8; ++x) {
            auto value = samples[x] >> 5;
            value = value < -128 ? -128 : value > 127 ? 127 : value;
            out[y * stride + x] = static_cast<T>(value + (std::is_unsigned_v<T> ? 128 : 0));
        }
    }
}
} // namespace

void idct_block_ifast_u8(const int16_t* coeffs, const uint16_t* quant, uint8_t* out,
                         size_t stride, uint8_t size) noexcept {
    if (size == 8) aan_block(coeffs, quant, out, stride);
    else idct_block_islow_u8(coeffs, quant, out, stride, size);
}
void idct_block_ifast_i8(const int16_t* coeffs, const uint16_t* quant, int8_t* out,
                         size_t stride, uint8_t size) noexcept {
    if (size == 8) aan_block(coeffs, quant, out, stride);
    else idct_block_islow_i8(coeffs, quant, out, stride, size);
}

void idct_block_islow_u8(const int16_t* coeffs, const uint16_t* quant,
                         uint8_t* out, size_t out_stride, uint8_t dct_size) noexcept {
    switch (dct_size) {
        case 8: idct_8x8_islow_u8(coeffs, quant, out, out_stride); break;
        case 4: idct_4x4_islow_u8(coeffs, quant, out, out_stride); break;
        case 2: idct_2x2_islow_u8(coeffs, quant, out, out_stride); break;
        case 1: idct_1x1_islow_u8(coeffs, quant, out, out_stride); break;
        default: break;
    }
}

void idct_block_islow_i8(const int16_t* coeffs, const uint16_t* quant,
                         int8_t* out, size_t out_stride, uint8_t dct_size) noexcept {
    switch (dct_size) {
        case 8: idct_8x8_islow_i8(coeffs, quant, out, out_stride); break;
        case 4: idct_4x4_islow_i8(coeffs, quant, out, out_stride); break;
        case 2: idct_2x2_islow_i8(coeffs, quant, out, out_stride); break;
        case 1: idct_1x1_islow_i8(coeffs, quant, out, out_stride); break;
        default: break;
    }
}

void idct_block_islow_12bit_u16(const int16_t* coeffs, const uint16_t* quant,
                                uint16_t* out, size_t out_stride, uint8_t dct_size) noexcept {
    switch (dct_size) {
        case 8: idct_8x8_islow_impl<uint16_t, false, true>(coeffs, quant, out, out_stride); break;
        case 4: idct_4x4_islow_impl<uint16_t, false, true>(coeffs, quant, out, out_stride); break;
        case 2: idct_2x2_islow_impl<uint16_t, false, true>(coeffs, quant, out, out_stride); break;
        case 1: {
            const int64_t dc = static_cast<int64_t>(coeffs[0]) * quant[0];
            const int32_t sample = centered_sample<true>(descale(dc, 3));
            out[0] = store_sample<uint16_t, false, true>(sample);
            break;
        }
        default: break;
    }
}

void upsample_h2v2_fancy_row_i8(const int8_t* cur, const int8_t* neighbor,
                                int8_t* out, uint32_t in_w, uint32_t out_w) noexcept {
    upsample_h2v2_fancy_impl<int8_t, true>(cur, neighbor, out, in_w, out_w);
}
void upsample_h2v2_fancy_row_u8(const uint8_t* cur, const uint8_t* neighbor,
                                uint8_t* out, uint32_t in_w, uint32_t out_w) noexcept {
    upsample_h2v2_fancy_impl<uint8_t, false>(cur, neighbor, out, in_w, out_w);
}

void upsample_h2v1_fancy_row_i8(const int8_t* cur, int8_t* out,
                                uint32_t in_w, uint32_t out_w) noexcept {
    upsample_h2v1_fancy_impl<int8_t>(cur, out, in_w, out_w);
}
void upsample_h2v1_fancy_row_u8(const uint8_t* cur, uint8_t* out,
                                uint32_t in_w, uint32_t out_w) noexcept {
    upsample_h2v1_fancy_impl<uint8_t>(cur, out, in_w, out_w);
}

void upsample_h1v2_fancy_row_i8(const int8_t* cur, const int8_t* neighbor,
                                int8_t* out, uint32_t w, bool lower_phase) noexcept {
    upsample_h1v2_fancy_impl<int8_t>(cur, neighbor, out, w, lower_phase);
}
void upsample_h1v2_fancy_row_u8(const uint8_t* cur, const uint8_t* neighbor,
                                uint8_t* out, uint32_t w, bool lower_phase) noexcept {
    upsample_h1v2_fancy_impl<uint8_t>(cur, neighbor, out, w, lower_phase);
}

void upsample_box_row_i8(const int8_t* cur, int8_t* out, uint32_t in_w, uint32_t out_w,
                         uint8_t h_ratio) noexcept {
    upsample_box_impl<int8_t>(cur, out, in_w, out_w, h_ratio);
}
void upsample_box_row_u8(const uint8_t* cur, uint8_t* out, uint32_t in_w, uint32_t out_w,
                         uint8_t h_ratio) noexcept {
    upsample_box_impl<uint8_t>(cur, out, in_w, out_w, h_ratio);
}

void ycbcr_to_packed_row(const uint8_t* y, const int8_t* cb, const int8_t* cr,
                         uint8_t* dst, uint32_t width, PixelFormat fmt) noexcept {
    // JFIF full-range YCbCr-to-RGB conversion using ITU-R BT.601 weights in 16-bit fixed point.
    constexpr int32_t kCrr   = 91881;
    constexpr int32_t kCbb   = 116130;
    constexpr int32_t kCrG   = -46802;
    constexpr int32_t kCbG   = -22554;
    constexpr int32_t kHalf  = 1 << 15;

    switch (fmt) {
        case PixelFormat::RGB24:
            for (uint32_t x = 0; x < width; ++x) {
                const int32_t yy  = y[x];
                const int32_t cbb = cb[x];
                const int32_t crr = cr[x];
                dst[0] = detail::clamp_u8(yy + ((kCrr * crr + kHalf) >> 16));
                dst[1] = detail::clamp_u8(yy + ((kCbG * cbb + kCrG * crr + kHalf) >> 16));
                dst[2] = detail::clamp_u8(yy + ((kCbb * cbb + kHalf) >> 16));
                dst += 3;
            }
            break;
        case PixelFormat::BGR24:
            for (uint32_t x = 0; x < width; ++x) {
                const int32_t yy  = y[x];
                const int32_t cbb = cb[x];
                const int32_t crr = cr[x];
                dst[0] = detail::clamp_u8(yy + ((kCbb * cbb + kHalf) >> 16));
                dst[1] = detail::clamp_u8(yy + ((kCbG * cbb + kCrG * crr + kHalf) >> 16));
                dst[2] = detail::clamp_u8(yy + ((kCrr * crr + kHalf) >> 16));
                dst += 3;
            }
            break;
        case PixelFormat::RGBA32:
            for (uint32_t x = 0; x < width; ++x) {
                const int32_t yy  = y[x];
                const int32_t cbb = cb[x];
                const int32_t crr = cr[x];
                dst[0] = detail::clamp_u8(yy + ((kCrr * crr + kHalf) >> 16));
                dst[1] = detail::clamp_u8(yy + ((kCbG * cbb + kCrG * crr + kHalf) >> 16));
                dst[2] = detail::clamp_u8(yy + ((kCbb * cbb + kHalf) >> 16));
                dst[3] = 255;
                dst += 4;
            }
            break;
        case PixelFormat::BGRA32:
            for (uint32_t x = 0; x < width; ++x) {
                const int32_t yy  = y[x];
                const int32_t cbb = cb[x];
                const int32_t crr = cr[x];
                dst[0] = detail::clamp_u8(yy + ((kCbb * cbb + kHalf) >> 16));
                dst[1] = detail::clamp_u8(yy + ((kCbG * cbb + kCrG * crr + kHalf) >> 16));
                dst[2] = detail::clamp_u8(yy + ((kCrr * crr + kHalf) >> 16));
                dst[3] = 255;
                dst += 4;
            }
            break;
        case PixelFormat::Gray8:
            for (uint32_t x = 0; x < width; ++x) {
                dst[x] = y[x];
            }
            break;
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32:
            case PixelFormat::RGB48: case PixelFormat::Gray16: break;
    }
}

void rgb_to_packed_row(const uint8_t* r, const uint8_t* g, const uint8_t* b,
                       uint8_t* dst, uint32_t width, PixelFormat fmt) noexcept {
    switch (fmt) {
        case PixelFormat::RGB24:
            for (uint32_t x = 0; x < width; ++x) {
                dst[0] = r[x]; dst[1] = g[x]; dst[2] = b[x];
                dst += 3;
            }
            break;
        case PixelFormat::BGR24:
            for (uint32_t x = 0; x < width; ++x) {
                dst[0] = b[x]; dst[1] = g[x]; dst[2] = r[x];
                dst += 3;
            }
            break;
        case PixelFormat::RGBA32:
            for (uint32_t x = 0; x < width; ++x) {
                dst[0] = r[x]; dst[1] = g[x]; dst[2] = b[x]; dst[3] = 255;
                dst += 4;
            }
            break;
        case PixelFormat::BGRA32:
            for (uint32_t x = 0; x < width; ++x) {
                dst[0] = b[x]; dst[1] = g[x]; dst[2] = r[x]; dst[3] = 255;
                dst += 4;
            }
            break;
        case PixelFormat::Gray8:
            for (uint32_t x = 0; x < width; ++x) {
                // ITU-R BT.601 luma weights rounded to 16 fractional bits.
                const int32_t lum = (19595 * r[x] + 38470 * g[x] + 7471 * b[x] + 32768) >> 16;
                dst[x] = static_cast<uint8_t>(lum);
            }
            break;
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32:
            case PixelFormat::RGB48: case PixelFormat::Gray16: break;
    }
}

void gray_to_packed_row(const uint8_t* y, uint8_t* dst, uint32_t width, PixelFormat fmt) noexcept {
    switch (fmt) {
        case PixelFormat::Gray8:
            for (uint32_t x = 0; x < width; ++x) dst[x] = y[x];
            break;
        case PixelFormat::RGB24:
        case PixelFormat::BGR24:
            for (uint32_t x = 0; x < width; ++x) {
                const uint8_t v = y[x];
                dst[0] = v; dst[1] = v; dst[2] = v;
                dst += 3;
            }
            break;
        case PixelFormat::RGBA32:
        case PixelFormat::BGRA32:
            for (uint32_t x = 0; x < width; ++x) {
                const uint8_t v = y[x];
                dst[0] = v; dst[1] = v; dst[2] = v; dst[3] = 255;
                dst += 4;
            }
            break;
        case PixelFormat::PlanarYCbCr8: case PixelFormat::NV12:
            case PixelFormat::NV21: case PixelFormat::CMYK32:
            case PixelFormat::RGB48: case PixelFormat::Gray16: break;
    }
}

void cmyk_to_packed_row(const uint8_t* c0, const uint8_t* c1, const uint8_t* c2, const uint8_t* c3,
                        uint8_t* dst, uint32_t width, PixelFormat fmt,
                        bool is_ycck, bool adobe_app14) noexcept {
    const uint32_t bpp = (fmt == PixelFormat::Gray8) ? 1u :
                         (fmt == PixelFormat::RGB24 || fmt == PixelFormat::BGR24) ? 3u : 4u;
    for (uint32_t x = 0u; x < width; ++x, dst += bpp) {
        uint8_t col[4]{c0[x], c1[x], c2[x], c3[x]};
        if (is_ycck) {
            const int8_t cb = static_cast<int8_t>(static_cast<int>(col[1]) - 128);
            const int8_t cr = static_cast<int8_t>(static_cast<int>(col[2]) - 128);
            uint8_t ink[3]{};
            ycbcr_to_packed_row(&col[0], &cb, &cr, ink, 1u, PixelFormat::RGB24);
            col[0] = static_cast<uint8_t>(255u - ink[0]);
            col[1] = static_cast<uint8_t>(255u - ink[1]);
            col[2] = static_cast<uint8_t>(255u - ink[2]);
        }
        if (fmt == PixelFormat::CMYK32) {
            std::memcpy(dst, col, 4u);
            continue;
        }
        const int black = adobe_app14 ? col[3] : (255 - col[3]);
        for (unsigned i = 0u; i < 3u; ++i) {
            const int ink = adobe_app14 ? col[i] : (255 - col[i]);
            col[i] = static_cast<uint8_t>((ink * black + 127) / 255);
        }
        rgb_to_packed_row(&col[0], &col[1], &col[2], dst, 1u, fmt);
    }
}

} // namespace litejpeg::kernels::scalar

namespace litejpeg {

const CpuKernelTable& get_scalar_kernel_table() noexcept {
    static const CpuKernelTable tbl{
        BackendId::Scalar,
        kernels::scalar::idct_block_islow_u8,
        kernels::scalar::idct_block_islow_i8,
        kernels::scalar::upsample_h2v2_fancy_row_i8,
        kernels::scalar::upsample_h2v1_fancy_row_i8,
        kernels::scalar::ycbcr_to_packed_row
    };
    return tbl;
}

} // namespace litejpeg
