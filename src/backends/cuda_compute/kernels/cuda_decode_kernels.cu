// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

// The host includes only the wire types below. Keep this file independently
// compilable by nvcc so the embedded PTX and its launcher share a single ABI.
#include <stdint.h>

namespace litejpeg_cuda {

struct Huffman {
    uint16_t lut[1024];
    int32_t maxcode[17], valoffset[17];
    uint8_t symbols[256];
};

struct alignas(8) Component {
    uint64_t address, pitch;
    uint32_t width, height, h_samp, v_samp, dct_size;
};

struct BlockStep {
    uint8_t component, dc, ac, sub_x, sub_y;
    uint8_t reserved[3];
};

struct alignas(8) CudaFrameDesc {
    uint64_t bitstream_address, bitstream_size, out_address, out_pitch;
    Component comp[4];
    uint32_t width, height, num_components, blocks_per_mcu;
    uint32_t format, fancy, permissive, wide_quant_mask;
    uint32_t chroma_h_ratio, chroma_v_ratio;
    uint32_t roi_x, roi_y, roi_w, roi_h;
    uint32_t color_flags, comp_ratios;
    BlockStep steps[10];
    uint16_t quant[4][64]; // Latched per component, in natural order.
    Huffman huff[4];        // DC0, DC1, AC0, AC1.
};

struct alignas(8) CudaIntervalTask {
    uint64_t byte_begin, byte_end; // Relative to the frame's packed entropy span.
    uint32_t frame_idx, start_mcu, mcu_count, mcu_cols;
};

struct alignas(8) CudaCtaGroup {
    // Up to 64 consecutive tasks in the uploaded array, all from this frame.
    uint32_t frame_idx, task_offset, task_count, reserved;
};

struct FrameStatus {
    uint32_t error, warnings;
};

struct alignas(8) CudaVramInput {
    uint64_t src_address, src_size, dst_address, dst_capacity_bytes, dst_pitch;
    uint64_t scratch_ycbcr_address, scratch_ycbcr_bytes, max_pixels;
    uint32_t expected_width, expected_height, format, fancy, permissive;
    uint32_t max_fill_bytes, max_metadata_bytes, max_scans, validate_expected_dims;
    uint32_t max_width, max_height, max_tasks_per_frame, scale;
};

struct alignas(8) CudaVramCounters {
    uint32_t single_count, task_count, group_count, next_group;
    uint32_t max_singles, max_tasks, max_groups, overflow_error;
};

enum : uint32_t {
    rgb24 = 0, bgr24 = 1, rgba32 = 2, bgra32 = 3, gray8 = 4, planar = 5, nv12 = 6, nv21 = 7, cmyk32 = 8
};
enum : uint32_t {
    flag_ycck = 1u << 0, flag_cmyk = 1u << 1, flag_adobe_app14 = 1u << 2, flag_rgb_cs = 1u << 3
};
enum : uint32_t {
    invalid_arg = 1, invalid_header = 2, invalid_marker = 3, invalid_huffman = 4,
    invalid_quant = 5, unsupported = 6, truncated = 7, corrupt = 9, limit_exceeded = 10,
    output_too_small = 13
};
enum : uint32_t {
    extra_fill = 1u << 0, trailing_garbage = 1u << 1, missing_eoi = 1u << 2,
    concealed = 1u << 4, rst_mismatch = 1u << 5, bad_padding = 1u << 8
};

static_assert(sizeof(Huffman) == 2440 && sizeof(Component) == 40 && sizeof(BlockStep) == 8, "table ABI");
static_assert(sizeof(CudaFrameDesc) == 10608 && alignof(CudaFrameDesc) == 8, "frame ABI");
static_assert(sizeof(CudaIntervalTask) == 32 && alignof(CudaIntervalTask) == 8, "interval ABI");
static_assert(sizeof(CudaCtaGroup) == 16 && alignof(CudaCtaGroup) == 8, "group ABI");
static_assert(sizeof(FrameStatus) == 8, "status ABI");
static_assert(sizeof(CudaVramInput) == 120 && alignof(CudaVramInput) == 8, "vram input ABI");
static_assert(sizeof(CudaVramCounters) == 32 && alignof(CudaVramCounters) == 8, "vram counters ABI");

#ifndef LITEJPEG_CUDA_ABI_ONLY

namespace {
__device__ __constant__ uint8_t zigzag[64] = {
     0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63
};

__device__ __forceinline__ bool word_has_ff(uint32_t w) {
    const uint32_t v = ~w;
    return ((v - 0x01010101u) & ~v & 0x80808080u) != 0;
}

struct Reader {
    const uint8_t* pos;
    const uint8_t* end;
    uint64_t bits;
    unsigned count;

    __device__ __forceinline__ bool fill_fast(unsigned n) {
        while (count < n && pos < end) {
            if (count <= 32 && end - pos >= 4) {
                const uint32_t w = (uint32_t(pos[0]) << 24) | (uint32_t(pos[1]) << 16) |
                                   (uint32_t(pos[2]) << 8) | pos[3];
                if (!word_has_ff(w)) {
                    // Only the low count bits are live. peek() masks off older bits.
                    bits = (bits << 32) | w;
                    pos += 4;
                    count += 32;
                    continue;
                }
            }
            uint8_t v = *pos;
            if (v == 0xff) {
                if (end - pos < 2 || pos[1] != 0) break;
                ++pos;
            }
            ++pos;
            bits = (bits << 8) | v;
            count += 8;
        }
        return count >= n;
    }

    __device__ uint32_t peek(unsigned n) const {
        return static_cast<uint32_t>(bits >> (count - n)) & ((1u << n) - 1u);
    }

    // A LUT hit leaves the prefix in the reservoir so amplitude() consumes the
    // code and magnitude with one count update. The slow path consumes its prefix.
    __device__ uint32_t symbol(const Huffman& table, const uint16_t* lut, unsigned& value, unsigned& prefix) {
        int code = 0, n = 1;
        prefix = 0;
        if (count >= 10 || fill_fast(10)) {
            code = static_cast<int>(peek(10));
            const unsigned entry = lut[code];
            if (entry >> 8) {
                prefix = entry >> 8;
                value = entry & 255u;
                return 0;
            }
            count -= 10;
            n = 11;
        }
        // At the end of an interval even a single remaining bit can be a code.
        for (; n <= 16; ++n) {
            if (!count && !fill_fast(1)) return truncated;
            code = 2 * code + static_cast<int>(peek(1));
            --count;
            if (code <= table.maxcode[n]) {
                value = table.symbols[code + table.valoffset[n]];
                return 0;
            }
        }
        return corrupt;
    }

    __device__ bool amplitude(unsigned prefix, unsigned n, int& value) {
        const unsigned used = prefix + n;
        if (count < used && !fill_fast(used)) return false;
        count -= used;
        const int raw = static_cast<int>(static_cast<uint32_t>(bits >> count) & ((1u << n) - 1u));
        value = n && raw < (1 << (n - 1)) ? raw + 1 - (1 << n) : raw;
        return true;
    }
};

union Workspace {
    int32_t narrow[8][9];
    int64_t wide[8][9];
};

struct alignas(16) CoeffBlock {
    int16_t values[64];
};

struct Tile {
    Workspace workspace[8];
    CoeffBlock coeff[48];
    uint16_t lut[4][1024];
    uint16_t quant[4][64];
    uint8_t flags[48];
    unsigned decoded_blocks;
};
static_assert(sizeof(Tile) == 19520, "static shared memory per cooperative CTA");

constexpr uint8_t flat_block = 1, wide_block = 2;

__device__ __forceinline__ bool needs_wide(int32_t x) {
    return x < -16383 || x > 16383;
}

__device__ void load_tables(const CudaFrameDesc& f, uint16_t (&lut)[4][1024], uint16_t (&q)[4][64]) {
    const unsigned tid = threadIdx.x;
    for (unsigned t = 0; t < 4; ++t)
        for (unsigned i = tid; i < 1024; i += 64) lut[t][i] = f.huff[t].lut[i];
    for (unsigned c = 0; c < 4; ++c) q[c][tid] = f.quant[c][tid];
}

__device__ uint32_t decode_block(Reader& r, const CudaFrameDesc& f, const BlockStep& s,
                                 const uint16_t (&lut)[4][1024], const uint16_t* q, int& pred,
                                 CoeffBlock& coeff, bool& dc_only, bool& overflow_risk) {
    unsigned symbol, prefix;
    uint32_t err = r.symbol(f.huff[s.dc], lut[s.dc], symbol, prefix);
    if (err) return err;
    if (symbol > 11) return corrupt;
    int v;
    if (!r.amplitude(prefix, symbol, v)) return truncated;
    pred += v;
    if (pred < -32768 || pred > 32767) return corrupt;
    dc_only = true;
    overflow_risk = ((f.wide_quant_mask >> s.component) & 1u) || needs_wide(pred * q[0]);
    unsigned k = 1;
    while (k < 64) {
        err = r.symbol(f.huff[s.ac], lut[s.ac], symbol, prefix);
        if (err) return err;
        const unsigned run = symbol >> 4, size = symbol & 15u;
        if (!size) {
            r.count -= prefix;
            if (run != 15) {
                if (run && !f.permissive) return corrupt;
                break;
            }
            k += 16;
            if (k > 64) return corrupt;
        } else {
            k += run;
            if (k >= 64 || size > 10) return corrupt;
            if (!r.amplitude(prefix, size, v)) return truncated;
            if (dc_only) {
                // A full aligned clear on the first AC coefficient only.
                coeff = {};
                dc_only = false;
            }
            const unsigned index = zigzag[k++];
            coeff.values[index] = static_cast<int16_t>(v);
            overflow_risk |= needs_wide(v * q[index]);
        }
    }
    coeff.values[0] = static_cast<int16_t>(pred);
    return 0;
}

template<int Shift, class T>
__device__ __forceinline__ T descale(T v) {
    return (v + (T(1) << (Shift - 1))) >> Shift;
}

// The same ISLOW butterfly serves columns (13 - 2) and rows (13 + 2 + 3).
template<int Shift, class T>
__device__ __forceinline__ void idct(T (&a)[8]) {
    if (!(a[1] | a[2] | a[3] | a[4] | a[5] | a[6] | a[7])) {
        const T dc = descale<Shift>(a[0] * 8192);
        for (unsigned i = 0; i < 8; ++i) a[i] = dc;
        return;
    }
    const T z = (a[2] + a[6]) * 4433;
    const T e2 = z - a[6] * 15137, e3 = z + a[2] * 6270;
    const T e0 = (a[0] + a[4]) * 8192, e1 = (a[0] - a[4]) * 8192;
    const T z1 = (a[7] + a[1]) * -7373, z2 = (a[5] + a[3]) * -20995;
    const T p = a[7] + a[3], q = a[5] + a[1], z5 = (p + q) * 9633;
    const T z3 = z5 - p * 16069, z4 = z5 - q * 3196;
    const T o0 = a[7] * 2446 + z1 + z3, o1 = a[5] * 16819 + z2 + z4;
    const T o2 = a[3] * 25172 + z2 + z3, o3 = a[1] * 12299 + z1 + z4;
    a[0] = descale<Shift>(e0 + e3 + o3);
    a[7] = descale<Shift>(e0 + e3 - o3);
    a[1] = descale<Shift>(e1 + e2 + o2);
    a[6] = descale<Shift>(e1 + e2 - o2);
    a[2] = descale<Shift>(e1 - e2 + o1);
    a[5] = descale<Shift>(e1 - e2 - o1);
    a[3] = descale<Shift>(e0 - e3 + o0);
    a[4] = descale<Shift>(e0 - e3 - o0);
}

template<class T>
__device__ __forceinline__ uint8_t clamp_sample(T v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

struct BlockOutput {
    uint8_t* data;
    uint64_t pitch;
    unsigned width, height;
};

__device__ __forceinline__ BlockOutput block_output(const Component& c, const BlockStep& s,
                                                     unsigned mx, unsigned my) {
    const unsigned x = (mx * c.h_samp + s.sub_x) * c.dct_size, y = (my * c.v_samp + s.sub_y) * c.dct_size;
    if (x >= c.width || y >= c.height) return {};
    return {reinterpret_cast<uint8_t*>(c.address) + y * c.pitch + x, c.pitch,
            min(c.dct_size, c.width - x), min(c.dct_size, c.height - y)};
}

__device__ __forceinline__ uint8_t dc_sample(int dc, uint16_t quant) {
    return clamp_sample(descale<3>(int64_t(dc) * quant) + 128);
}

__device__ __forceinline__ void fill_row(uint8_t* dst, unsigned width, uint8_t v) {
    if (width == 8 && !(reinterpret_cast<uintptr_t>(dst) & 7u)) {
        *reinterpret_cast<uint64_t*>(dst) = uint64_t(v) * 0x0101010101010101ULL;
    } else {
        for (unsigned i = 0; i < width; ++i) dst[i] = v;
    }
}

template<class T, unsigned Stride>
__device__ __forceinline__ void idct_column(const int16_t* coeff, const uint16_t* q, unsigned col,
                                            T (&work)[8][Stride]) {
    T a[8];
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned k = i * 8 + col;
        a[i] = T(coeff[k]) * q[k];
    }
    idct<11>(a);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) work[i][col] = a[i];
}

template<class T>
__device__ __forceinline__ void store_idct_row(T (&a)[8], uint8_t* dst, unsigned width) {
    idct<18>(a);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
        if (i < width) dst[i] = clamp_sample(a[i] + 128);
}

__device__ __forceinline__ void idct_row(const int64_t* row, uint8_t* dst, unsigned width) {
    int64_t a[8];
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) a[i] = row[i];
    store_idct_row(a, dst, width);
}

__device__ __forceinline__ void idct_row(const int32_t* row, uint8_t* dst, unsigned width) {
    // The column outputs can exceed the input bound even with safe dequantization.
    int32_t a[8];
    bool wide = false;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        a[i] = row[i];
        wide |= needs_wide(a[i]);
    }
    if (wide) {
        int64_t w[8];
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) w[i] = a[i];
        store_idct_row(w, dst, width);
    } else {
        store_idct_row(a, dst, width);
    }
}

// Reduced one-dimensional inverse transforms sum adjacent spatial samples.
// Both passes retain the scalar decoder's two fractional workspace bits.
template<bool Column>
__device__ __forceinline__ void reduced_pass(int64_t (&a)[8], unsigned n) {
    if (n == 4) {
        const int64_t dc = a[0] * 16384;
        const int64_t even = 15137 * a[2] - 6270 * a[6];
        const int64_t inner = 8697 * a[1] - 17799 * a[3] + 11893 * a[5] - 1730 * a[7];
        const int64_t outer = 20995 * a[1] + 7373 * a[3] - 4926 * a[5] - 4176 * a[7];
        a[0] = descale<Column ? 12 : 19>(dc + even + outer);
        a[3] = descale<Column ? 12 : 19>(dc + even - outer);
        a[1] = descale<Column ? 12 : 19>(dc - even + inner);
        a[2] = descale<Column ? 12 : 19>(dc - even - inner);
    } else {
        const int64_t dc = a[0] * 32768;
        const int64_t odd = 29692 * a[1] - 10426 * a[3] + 6967 * a[5] - 5906 * a[7];
        a[0] = descale<Column ? 13 : 20>(dc + odd);
        a[1] = descale<Column ? 13 : 20>(dc - odd);
    }
}

template<unsigned Stride>
__device__ __forceinline__ void reduced_column(const int16_t* coeff, const uint16_t* q, unsigned col,
                                               unsigned n, int64_t (&work)[8][Stride]) {
    int64_t a[8];
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) a[i] = int64_t(coeff[8*i+col]) * q[8*i+col];
    reduced_pass<true>(a, n);
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) if (i < n) work[i][col] = a[i];
}

__device__ __forceinline__ void reduced_row(const int64_t* row, uint8_t* dst, unsigned width, unsigned n) {
    int64_t a[8];
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) a[i] = row[i];
    reduced_pass<false>(a, n);
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) if (i < width) dst[i] = clamp_sample(a[i] + 128);
}

__device__ void reduced_block(const int16_t* coeff, const uint16_t* q, const BlockOutput& out, unsigned n) {
    int64_t work[8][8];
    for (unsigned col = 0; col < 8; ++col) reduced_column(coeff, q, col, n, work);
    for (unsigned y = 0; y < out.height; ++y) reduced_row(work[y], out.data + y*out.pitch, out.width, n);
}

template<class T>
__device__ void idct_block(const int16_t* coeff, const uint16_t* q, const BlockOutput& out) {
    T work[8][8];
    for (unsigned col = 0; col < 8; ++col) idct_column(coeff, q, col, work);
    for (unsigned y = 0; y < out.height; ++y)
        idct_row(work[y], out.data + y * out.pitch, out.width);
}

__device__ __forceinline__ void report_error(FrameStatus& status, uint32_t error, bool permissive) {
    if (permissive) atomicOr(&status.warnings, concealed);
    else atomicCAS(&status.error, 0u, error);
}

__device__ __forceinline__ void finish_interval(const Reader& r, FrameStatus& status, bool permissive) {
    const unsigned pad = r.count & 7u;
    if (pad && r.peek(pad) != (1u << pad) - 1u) atomicOr(&status.warnings, bad_padding);
    if (!permissive && (r.count >= 8 || r.pos != r.end)) atomicCAS(&status.error, 0u, corrupt);
}

__device__ __forceinline__ unsigned neighbor(unsigned i, unsigned extent, unsigned phase) {
    if (phase) return i + 1 < extent ? i + 1 : i;
    return i ? i - 1 : i;
}

__device__ __forceinline__ int sample(const Component& c, unsigned x, unsigned y) {
    return reinterpret_cast<const uint8_t*>(c.address)[y * c.pitch + x];
}

__device__ __forceinline__ unsigned out_width(const CudaFrameDesc& f) {
    return f.roi_w ? f.roi_w : f.width;
}

__device__ __forceinline__ unsigned out_height(const CudaFrameDesc& f) {
    return f.roi_h ? f.roi_h : f.height;
}

__device__ __forceinline__ int sample_comp(const CudaFrameDesc& f, unsigned comp_idx, unsigned gx, unsigned gy) {
    const Component& c = f.comp[comp_idx];
    const unsigned rbits = (f.comp_ratios >> (comp_idx * 8u)) & 0xffu;
    const unsigned h = rbits ? (rbits & 15u) : (comp_idx ? f.chroma_h_ratio : 1u);
    const unsigned v = rbits ? (rbits >> 4u) : (comp_idx ? f.chroma_v_ratio : 1u);
    const unsigned cx = gx / h, cy = gy / v;
    const int cur = sample(c, cx, cy);
    if (!f.fancy || h > 2u || v > 2u || (h == 1u && v == 1u) || (h == 2u && c.width <= 2u)) return cur;
    const unsigned nx = neighbor(cx, c.width, gx & 1u);
    if (v == 1u) return (3 * cur + sample(c, nx, cy) + 1 + int(gx & 1u)) >> 2;
    const unsigned ny = neighbor(cy, c.height, gy & 1u);
    const int center = 3 * cur + sample(c, cx, ny);
    if (h == 1u) return (center + 1 + int(gy & 1u)) >> 2;
    const int side = 3 * sample(c, nx, cy) + sample(c, nx, ny);
    return (3 * center + side + 8 - int(gx & 1u)) >> 4;
}

__device__ __forceinline__ void chroma_quad(const Component& c, bool fancy, unsigned x, unsigned y,
                                            int (&out)[4]) {
    const int center = sample(c, x, y);
    if (!fancy || c.width <= 2) {
        for (unsigned i = 0; i < 4; ++i) out[i] = center - 128;
        return;
    }
    const unsigned left = neighbor(x, c.width, 0), right = neighbor(x, c.width, 1);
    const int l = 3 * sample(c, left, y), m = 3 * center, r = 3 * sample(c, right, y);
#pragma unroll
    for (unsigned dy = 0; dy < 2; ++dy) {
        const unsigned ny = neighbor(y, c.height, dy);
        const int mid = 3 * (m + sample(c, x, ny));
        out[2 * dy] = ((mid + l + sample(c, left, ny) + 8) >> 4) - 128;
        out[2 * dy + 1] = ((mid + r + sample(c, right, ny) + 7) >> 4) - 128;
    }
}

__device__ __forceinline__ void write_rgb_or_gray(const CudaFrameDesc& f, unsigned ox, unsigned oy,
                                                  uint8_t r, uint8_t g, uint8_t b) {
    if (f.format == gray8) {
        const uint8_t lum = static_cast<uint8_t>((19595 * r + 38470 * g + 7471 * b + 32768) >> 16);
        reinterpret_cast<uint8_t*>(f.out_address)[oy * f.out_pitch + ox] = lum;
        return;
    }
    const unsigned channels = f.format == rgba32 || f.format == bgra32 ? 4 : 3;
    const bool bgr = f.format == bgr24 || f.format == bgra32;
    const uint8_t first = bgr ? b : r, last = bgr ? r : b;
    uint8_t* dst = reinterpret_cast<uint8_t*>(f.out_address) + oy * f.out_pitch + ox * channels;
    if (channels == 4 && !(reinterpret_cast<uintptr_t>(dst) & 3u)) {
        *reinterpret_cast<uint32_t*>(dst) = first | (uint32_t(g) << 8) | (uint32_t(last) << 16) | 0xff000000u;
    } else {
        dst[0] = first;
        dst[1] = g;
        dst[2] = last;
        if (channels == 4) dst[3] = 255;
    }
}

__device__ __forceinline__ void pack_pixel(const CudaFrameDesc& f, unsigned ox, unsigned oy,
                                           unsigned gx, unsigned gy, int cb, int cr) {
    const int yy = sample(f.comp[0], gx, gy);
    const uint8_t r = clamp_sample(yy + ((91881 * cr + 32768) >> 16));
    const uint8_t g = clamp_sample(yy + ((-22554 * cb - 46802 * cr + 32768) >> 16));
    const uint8_t b = clamp_sample(yy + ((116130 * cb + 32768) >> 16));
    write_rgb_or_gray(f, ox, oy, r, g, b);
}

__device__ __forceinline__ void decode_rst_task(const CudaFrameDesc& f, const CudaIntervalTask& t,
                                                const uint16_t (&smem_lut)[4][1024],
                                                const uint16_t (&smem_q)[4][64],
                                                FrameStatus& status) {
    if (t.byte_begin > t.byte_end || t.byte_end > f.bitstream_size) {
        atomicCAS(&status.error, 0u, truncated);
        return;
    }
    const uint8_t* base = reinterpret_cast<const uint8_t*>(f.bitstream_address);
    Reader r{base + t.byte_begin, base + t.byte_end, 0, 0};
    int pred[4] = {};
    CoeffBlock coeff;
    uint32_t error = 0;
    unsigned mx = t.start_mcu % t.mcu_cols, my = t.start_mcu / t.mcu_cols;
    for (unsigned m = 0; m < t.mcu_count; ++m) {
        for (unsigned b = 0; b < f.blocks_per_mcu; ++b) {
            const BlockStep& s = f.steps[b];
            const uint16_t* q = smem_q[s.component];
            bool dc_only = true, wide = false;
            if (!error) {
                error = decode_block(r, f, s, smem_lut, q, pred[s.component], coeff, dc_only, wide);
                if (error) {
                    report_error(status, error, f.permissive != 0);
                    if (!f.permissive) return;
                }
            }
            const BlockOutput out = block_output(f.comp[s.component], s, mx, my);
            if (!out.height) continue;
            const unsigned n = f.comp[s.component].dct_size;
            if (error || dc_only || n == 1) {
                const uint8_t v = error ? uint8_t(128) : dc_sample(pred[s.component], q[0]);
                for (unsigned y = 0; y < out.height; ++y) fill_row(out.data + y * out.pitch, out.width, v);
            } else if (n < 8) {
                reduced_block(coeff.values, q, out, n);
            } else if (wide) {
                idct_block<int64_t>(coeff.values, q, out);
            } else {
                idct_block<int32_t>(coeff.values, q, out);
            }
        }
        if (++mx == t.mcu_cols) { mx = 0; ++my; }
    }
    if (!error) finish_interval(r, status, f.permissive != 0);
}

__device__ __forceinline__ void decode_single_cta_task(const CudaFrameDesc& f, const CudaIntervalTask& t,
                                                       Tile& tile, FrameStatus& status) {
    const unsigned tid = threadIdx.x, lane = tid & 7, slot = tid >> 3;
    if (t.byte_begin > t.byte_end || t.byte_end > f.bitstream_size) {
        if (!tid) atomicCAS(&status.error, 0u, truncated);
        return;
    }
    const uint8_t* base = reinterpret_cast<const uint8_t*>(f.bitstream_address);
    Reader r{base + t.byte_begin, base + t.byte_end, 0, 0};
    int pred[4] = {};
    uint32_t error = 0;
    load_tables(f, tile.lut, tile.quant);
    __syncthreads();

    const unsigned mcu_step = min(8u, 48u / max(1u, f.blocks_per_mcu));
    for (unsigned first = 0; first < t.mcu_count; first += mcu_step) {
        const unsigned blocks = min(mcu_step, t.mcu_count - first) * f.blocks_per_mcu;
        if (!tid) {
            unsigned b = 0;
            while (!error && b < blocks) {
                const BlockStep& s = f.steps[b % f.blocks_per_mcu];
                bool dc_only = true, wide = false;
                error = decode_block(r, f, s, tile.lut, tile.quant[s.component],
                                     pred[s.component], tile.coeff[b], dc_only, wide);
                if (error) report_error(status, error, f.permissive != 0);
                else {
                    tile.flags[b] = static_cast<uint8_t>((dc_only ? flat_block : 0u) | (wide ? wide_block : 0u));
                    ++b;
                }
            }
            tile.decoded_blocks = b;
        }
        __syncthreads();
        if (!f.permissive && tile.decoded_blocks < blocks) return;
        for (unsigned group = 0; group < blocks; group += 8) {
            const unsigned b = group + slot;
            const unsigned flags = b < tile.decoded_blocks ? tile.flags[b] : flat_block;
            Workspace& work = tile.workspace[slot];
            const unsigned n = f.comp[f.steps[b % f.blocks_per_mcu].component].dct_size;
            if (!(flags & flat_block) && n > 1) {
                const uint16_t* q = tile.quant[f.steps[b % f.blocks_per_mcu].component];
                if (n < 8) reduced_column(tile.coeff[b].values, q, lane, n, work.wide);
                else if (flags & wide_block) idct_column(tile.coeff[b].values, q, lane, work.wide);
                else idct_column(tile.coeff[b].values, q, lane, work.narrow);
            }
            __syncthreads();
            if (b < blocks) {
                const BlockStep& s = f.steps[b % f.blocks_per_mcu];
                const unsigned mcu = t.start_mcu + first + b / f.blocks_per_mcu;
                const BlockOutput out = block_output(f.comp[s.component], s, mcu % t.mcu_cols, mcu / t.mcu_cols);
                if (lane < out.height) {
                    uint8_t* dst = out.data + lane * out.pitch;
                    if ((flags & flat_block) || n == 1) {
                        const uint8_t v = b < tile.decoded_blocks
                            ? dc_sample(tile.coeff[b].values[0], tile.quant[s.component][0]) : uint8_t(128);
                        fill_row(dst, out.width, v);
                    } else if (n < 8) {
                        reduced_row(work.wide[lane], dst, out.width, n);
                    } else if (flags & wide_block) {
                        idct_row(work.wide[lane], dst, out.width);
                    } else {
                        idct_row(work.narrow[lane], dst, out.width);
                    }
                }
            }
            __syncthreads();
        }
    }
    if (!tid && !error) finish_interval(r, status, f.permissive != 0);
}

struct VramHuffSpec {
    uint8_t bits[17];
    uint8_t defined;
    uint16_t num_syms;
    uint8_t symbols[256];
};

struct VramParseSmem {
    uint16_t raw_q[4][64];
    uint8_t  q_defined[4];
    VramHuffSpec huff[4];
    uint64_t entropy_start;
    uint64_t entropy_end;
    uint64_t end_next;
    uint32_t error;
    uint32_t warnings;
    uint32_t restart_interval;
    uint32_t total_mcus;
    uint32_t mcu_cols;
    uint32_t num_tasks;
    uint32_t task_base;
    uint32_t group_base;
    uint32_t single_base;
    uint32_t remaining_mcus;
    uint8_t  end_marker;
    uint8_t  emit_concealed;
    uint64_t t_end[64];
    uint8_t  t_marker[64];
    uint64_t t_next[64];
    uint32_t t_rst_count[64];
    uint32_t t_prefix[64];
};

__device__ __forceinline__ uint16_t read_u16_be(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}

__device__ __forceinline__ bool checked_mul64(uint64_t a, uint64_t b, uint64_t& out) {
    if (!a || !b) { out = 0; return true; }
    if (a > UINT64_MAX / b) return false;
    out = a * b;
    return true;
}

__device__ __forceinline__ bool checked_add64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a > UINT64_MAX - b) return false;
    out = a + b;
    return true;
}

__device__ __forceinline__ bool atomic_reserve(uint32_t* counter, uint32_t amount, uint32_t limit, uint32_t& base) {
    uint32_t old = *counter;
    for (;;) {
        if (amount > limit || old > limit - amount) return false;
        const uint32_t prev = atomicCAS(counter, old, old + amount);
        if (prev == old) {
            base = old;
            return true;
        }
        old = prev;
    }
}

__device__ __forceinline__ bool eq_tag(const uint8_t* p, const char* tag, unsigned len) {
    for (unsigned i = 0; i < len; ++i) {
        if (p[i] != static_cast<uint8_t>(tag[i])) return false;
    }
    return true;
}

__device__ void parse_vram_header(const CudaVramInput& in, CudaFrameDesc& f, VramParseSmem& s) {
    s.error = 0;
    s.warnings = 0;
    s.entropy_start = 0;
    s.restart_interval = 0;
    for (unsigned i = 0; i < 4; ++i) {
        s.q_defined[i] = 0;
        s.huff[i].defined = 0;
        s.huff[i].num_syms = 0;
    }
    if (!in.src_address || !in.dst_address || in.format > cmyk32) {
        s.error = invalid_arg;
        return;
    }
    if (in.src_size < 2) {
        s.error = truncated;
        return;
    }
    const uint8_t* src = reinterpret_cast<const uint8_t*>(in.src_address);
    const uint64_t n = in.src_size;
    if (src[0] != 0xff || src[1] != 0xd8) {
        s.error = invalid_header;
        return;
    }
    uint64_t pos = 2;
    uint64_t total_meta = 0, total_fill = 0;
    bool seen_sof = false, seen_jfif = false, has_adobe = false;
    uint8_t adobe_transform = 0;
    uint8_t qid[4]{}, cid[4]{}, hs[4]{}, vs[4]{};
    uint32_t cw[4]{}, ch[4]{};
    uint32_t max_h = 1, max_v = 1;
    uint32_t width = 0, height = 0, num_comp = 0;

    while (pos < n) {
        if (src[pos] != 0xff) {
            s.error = invalid_marker;
            return;
        }
        ++pos;
        uint64_t fills = 0;
        while (pos < n && src[pos] == 0xff) {
            ++pos;
            ++fills;
            ++total_fill;
            if (total_fill > in.max_fill_bytes) {
                s.error = limit_exceeded;
                return;
            }
        }
        if (fills) s.warnings |= extra_fill;
        if (pos >= n) {
            s.error = truncated;
            return;
        }
        const uint8_t marker = src[pos++];
        if (marker == 0xd9) break;
        if (marker == 0x00) {
            s.error = invalid_marker;
            return;
        }
        if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
        if (pos + 2 > n) {
            s.error = truncated;
            return;
        }
        const uint16_t len = read_u16_be(src + pos);
        if (len < 2) {
            s.error = invalid_marker;
            return;
        }
        if (pos + len > n) {
            s.error = truncated;
            return;
        }
        const uint8_t* seg = src + pos + 2;
        const size_t seg_len = len - 2;
        pos += len;

        if ((marker >= 0xe0 && marker <= 0xef) || marker == 0xfe) {
            total_meta += seg_len;
            if (total_meta > in.max_metadata_bytes) {
                s.error = limit_exceeded;
                return;
            }
            if (marker == 0xe0 && seg_len >= 5 && eq_tag(seg, "JFIF\0", 5)) seen_jfif = true;
            else if (marker == 0xee && seg_len >= 12 && eq_tag(seg, "Adobe", 5)) {
                has_adobe = true;
                adobe_transform = seg[11];
            }
        } else if (marker == 0xdb) {
            size_t off = 0;
            while (off < seg_len) {
                const uint8_t pq_tq = seg[off++];
                const uint8_t pq = pq_tq >> 4, tq = pq_tq & 15u;
                if (tq > 3 || pq > 0) {
                    s.error = invalid_quant;
                    return;
                }
                if (seg_len - off < 64) {
                    s.error = truncated;
                    return;
                }
                s.q_defined[tq] = 1;
                for (unsigned zz = 0; zz < 64; ++zz) {
                    const uint16_t v = seg[off + zz];
                    if (!v) {
                        s.error = invalid_quant;
                        return;
                    }
                    s.raw_q[tq][zigzag[zz]] = v;
                }
                off += 64;
            }
        } else if (marker == 0xc4) {
            size_t off = 0;
            while (off < seg_len) {
                const uint8_t tc_th = seg[off++];
                const uint8_t tc = tc_th >> 4, th = tc_th & 15u;
                if (tc > 1 || th > 3) {
                    s.error = invalid_huffman;
                    return;
                }
                if (seg_len - off < 16) {
                    s.error = truncated;
                    return;
                }
                uint32_t slots = 1, sum = 0;
                uint8_t bits[17]{};
                for (unsigned k = 1; k <= 16; ++k) {
                    bits[k] = seg[off++];
                    slots <<= 1;
                    sum += bits[k];
                    if (bits[k] >= slots) {
                        s.error = invalid_huffman;
                        return;
                    }
                    slots -= bits[k];
                }
                if (sum > 256) {
                    s.error = invalid_huffman;
                    return;
                }
                if (seg_len - off < sum) {
                    s.error = truncated;
                    return;
                }
                if (th < 2) {
                    VramHuffSpec& h = s.huff[tc * 2 + th];
                    h.defined = 1;
                    h.num_syms = static_cast<uint16_t>(sum);
                    for (unsigned k = 0; k <= 16; ++k) h.bits[k] = bits[k];
                    for (unsigned i = 0; i < sum; ++i) h.symbols[i] = seg[off + i];
                }
                off += sum;
            }
        } else if (marker == 0xdd) {
            if (seg_len != 2) {
                s.error = invalid_marker;
                return;
            }
            s.restart_interval = read_u16_be(seg);
        } else if (marker == 0xc0) {
            if (seen_sof) {
                s.error = invalid_header;
                return;
            }
            if (seg_len < 6) {
                s.error = truncated;
                return;
            }
            const uint8_t prec = seg[0];
            height = read_u16_be(seg + 1);
            width = read_u16_be(seg + 3);
            num_comp = seg[5];
            if (prec != 8) {
                s.error = (prec == 12 || prec == 16) ? unsupported : invalid_header;
                return;
            }
            if (!height) { s.error = unsupported; return; }
            if (!width) { s.error = invalid_header; return; }
            if (width > in.max_width || height > in.max_height) {
                s.error = limit_exceeded;
                return;
            }
            uint64_t img_pixels = 0;
            if (!checked_mul64(width, height, img_pixels) || (in.max_pixels && img_pixels > in.max_pixels)) {
                s.error = limit_exceeded;
                return;
            }
            if (num_comp == 0 || num_comp > 4) { s.error = invalid_header; return; }
            if (num_comp != 1 && num_comp != 3 && num_comp != 4) { s.error = unsupported; return; }
            if (seg_len != 6u + 3u * num_comp) { s.error = invalid_header; return; }
            max_h = max_v = 1;
            for (unsigned i = 0; i < num_comp; ++i) {
                const uint8_t* cp = seg + 6 + 3 * i;
                cid[i] = cp[0];
                hs[i] = cp[1] >> 4;
                vs[i] = cp[1] & 15u;
                qid[i] = cp[2];
                if (hs[i] < 1 || hs[i] > 4 || vs[i] < 1 || vs[i] > 4 || qid[i] > 3) {
                    s.error = invalid_header;
                    return;
                }
                for (unsigned j = 0; j < i; ++j) {
                    if (cid[j] == cid[i]) { s.error = invalid_header; return; }
                }
                if (hs[i] > max_h) max_h = hs[i];
                if (vs[i] > max_v) max_v = vs[i];
            }
            // A noninterleaved scan always carries a single block per MCU.
            if (num_comp == 1) hs[0] = vs[0] = max_h = max_v = 1;
            seen_sof = true;
        } else if ((marker >= 0xc1 && marker <= 0xcf) && marker != 0xc4 && marker != 0xc8 && marker != 0xcc) {
            s.error = unsupported;
            return;
        } else if (marker == 0xda) {
            if (!seen_sof) { s.error = invalid_header; return; }
            if (seg_len < 6) { s.error = truncated; return; }
            const uint8_t ns = seg[0];
            if (ns != num_comp) {
                s.error = (ns == 0 || ns > 4 || ns > num_comp) ? invalid_marker : unsupported;
                return;
            }
            if (seg_len != 4u + 2u * ns) {
                s.error = invalid_marker;
                return;
            }
            if (in.max_scans == 0) {
                s.error = limit_exceeded;
                return;
            }
            const unsigned scaled_w = (width + in.scale - 1) / in.scale;
            const unsigned scaled_h = (height + in.scale - 1) / in.scale;
            if (in.validate_expected_dims && (scaled_w != in.expected_width || scaled_h != in.expected_height)) {
                s.error = invalid_arg;
                return;
            }
            const bool is_rgb = (num_comp == 3) && (has_adobe ? (adobe_transform == 0) :
                (!seen_jfif && cid[0] == 'R' && cid[1] == 'G' && cid[2] == 'B'));
            const bool is_ycck = (num_comp == 4) && has_adobe && (adobe_transform == 2);
            const bool is_cmyk = (num_comp == 4) && !is_ycck;
            if (in.format == cmyk32 && num_comp != 4) { s.error = unsupported; return; }
            if (num_comp == 1) {
                if (in.format == planar) { s.error = unsupported; return; }
            } else if (num_comp == 3) {
                if (is_rgb && (in.format == planar || in.format == nv12 || in.format == nv21)) {
                    s.error = unsupported;
                    return;
                }
                if ((in.format == planar && in.scale != 1 && (max_h != 1 || max_v != 1)) ||
                    hs[0] > 2 || vs[0] > 2 ||
                    (!is_rgb && (hs[1] != 1 || vs[1] != 1 || hs[2] != 1 || vs[2] != 1)) ||
                    (is_rgb && (hs[1] > 2 || vs[1] > 2 || hs[2] > 2 || vs[2] > 2))) {
                    s.error = unsupported;
                    return;
                }
            } else {
                if (in.format == planar || in.format == nv12 || in.format == nv21) {
                    s.error = unsupported;
                    return;
                }
                for (unsigned c = 0; c < 4; ++c) {
                    if (hs[c] > 2 || vs[c] > 2) { s.error = unsupported; return; }
                }
            }
            const uint8_t ss = seg[1 + 2 * ns], se = seg[2 + 2 * ns], ah_al = seg[3 + 2 * ns];
            if (ss != 0 || se != 63 || ah_al != 0) {
                s.error = unsupported;
                return;
            }
            uint8_t dc_t[4]{}, ac_t[4]{}, used = 0;
            for (unsigned i = 0; i < ns; ++i) {
                const uint8_t sel = seg[1 + 2 * i], td_ta = seg[2 + 2 * i];
                const uint8_t td = td_ta >> 4, ta = td_ta & 15u;
                unsigned match = num_comp;
                for (unsigned c = 0; c < num_comp; ++c) {
                    if (cid[c] == sel) { match = c; break; }
                }
                if (match >= num_comp || (used & (1u << match))) {
                    s.error = invalid_header;
                    return;
                }
                used |= 1u << match;
                if (td >= 2 || ta >= 2 || !s.huff[td].defined || !s.huff[2 + ta].defined) {
                    s.error = invalid_huffman;
                    return;
                }
                dc_t[match] = td;
                ac_t[match] = ta;
            }
            const unsigned base_dct = 8 / in.scale;
            const unsigned chroma_dct = min(8u, base_dct * min(max_h, max_v));
            unsigned dct_per_c[4]{};
            uint32_t comp_ratios = 0;
            for (unsigned c = 0; c < num_comp; ++c) {
                if (!s.q_defined[qid[c]]) { s.error = invalid_quant; return; }
                cw[c] = (width * hs[c] + max_h - 1u) / max_h;
                ch[c] = (height * vs[c] + max_v - 1u) / max_v;
                const unsigned rh = max_h / hs[c], rv = max_v / vs[c];
                const unsigned dct = min(8u, base_dct * min(rh, rv));
                const unsigned hr = (max_h * base_dct) / (hs[c] * dct);
                const unsigned vr = (max_v * base_dct) / (vs[c] * dct);
                dct_per_c[c] = dct;
                comp_ratios |= (hr | (vr << 4u)) << (c * 8u);
                cw[c] = (cw[c] * dct + 7) / 8;
                ch[c] = (ch[c] * dct + 7) / 8;
            }
            const uint32_t mcu_cols = (width + 8u * max_h - 1u) / (8u * max_h);
            const uint32_t mcu_rows = (height + 8u * max_v - 1u) / (8u * max_v);
            uint64_t total_mcus64 = 0;
            if (!checked_mul64(mcu_cols, mcu_rows, total_mcus64) || total_mcus64 == 0 || total_mcus64 > UINT32_MAX) {
                s.error = limit_exceeded;
                return;
            }
            s.mcu_cols = mcu_cols;
            s.total_mcus = static_cast<uint32_t>(total_mcus64);

            f.bitstream_address = in.src_address + pos;
            f.bitstream_size = n - pos;
            f.width = scaled_w;
            f.height = scaled_h;
            f.chroma_h_ratio = max_h * base_dct / chroma_dct;
            f.chroma_v_ratio = max_v * base_dct / chroma_dct;
            f.roi_x = f.roi_y = f.roi_w = f.roi_h = 0;
            f.color_flags = (is_ycck ? flag_ycck : 0u) | (is_cmyk ? flag_cmyk : 0u) |
                            (has_adobe ? flag_adobe_app14 : 0u) | (is_rgb ? flag_rgb_cs : 0u);
            f.comp_ratios = comp_ratios;
            f.num_components = num_comp;
            f.format = in.format;
            f.fancy = in.fancy;
            f.permissive = in.permissive;
            f.wide_quant_mask = 0;

            unsigned b = 0;
            for (unsigned c = 0; c < num_comp; ++c) {
                for (unsigned sy = 0; sy < vs[c]; ++sy) {
                    for (unsigned sx = 0; sx < hs[c]; ++sx) {
                        if (b >= 10) { s.error = unsupported; return; }
                        f.steps[b++] = {static_cast<uint8_t>(c), dc_t[c], static_cast<uint8_t>(2 + ac_t[c]),
                                        static_cast<uint8_t>(sx), static_cast<uint8_t>(sy), {}};
                    }
                }
            }
            f.blocks_per_mcu = b;
            for (unsigned c = 0; c < num_comp; ++c) {
                for (unsigned k = 0; k < 64; ++k) f.quant[c][k] = s.raw_q[qid[c]][k];
            }

            if (in.format == planar) {
                const uint64_t pitch0 = in.dst_pitch ? in.dst_pitch : cw[0];
                if (pitch0 < cw[0]) { s.error = invalid_arg; return; }
                const uint64_t pitch1 = in.dst_pitch ? ((pitch0 * cw[1] + scaled_w - 1u) / scaled_w) : cw[1];
                uint64_t off0 = 0, off1 = 0, off2 = 0, tail_last = 0, total_need = 0;
                if (!checked_mul64(pitch0, ch[0], off0) ||
                    !checked_mul64(pitch1, ch[1], off1) ||
                    !checked_mul64(pitch1, ch[2] - 1u, tail_last) ||
                    !checked_add64(tail_last, cw[2], tail_last) ||
                    !checked_add64(off0, off1, off2) ||
                    !checked_add64(off2, tail_last, total_need)) {
                    s.error = limit_exceeded;
                    return;
                }
                if (total_need > in.dst_capacity_bytes) {
                    s.error = output_too_small;
                    return;
                }
                f.comp[0] = {in.dst_address, pitch0, cw[0], ch[0], hs[0], vs[0], dct_per_c[0]};
                f.comp[1] = {in.dst_address + off0, pitch1, cw[1], ch[1], hs[1], vs[1], dct_per_c[1]};
                f.comp[2] = {in.dst_address + off2, pitch1, cw[2], ch[2], hs[2], vs[2], dct_per_c[2]};
                f.out_address = 0;
                f.out_pitch = 0;
            } else {
                const uint64_t bpp = (in.format == rgba32 || in.format == bgra32 || in.format == cmyk32) ? 4u :
                                     (in.format == gray8 || in.format == nv12 || in.format == nv21 ? 1u : 3u);
                const uint64_t row = scaled_w * bpp;
                const uint64_t pitch = in.dst_pitch ? in.dst_pitch : row;
                if (pitch < row) { s.error = invalid_arg; return; }
                uint64_t tail_last = 0, total_need = 0;
                if (!checked_mul64(pitch, scaled_h - 1u, tail_last) ||
                    !checked_add64(tail_last, row, total_need)) {
                    s.error = limit_exceeded;
                    return;
                }
                if (in.format == nv12 || in.format == nv21) {
                    const uint64_t uv_row = (scaled_w + 1u) & ~1u;
                    total_need = pitch * scaled_h + max(pitch, uv_row) * ((scaled_h - 1u)/2u) + uv_row;
                }
                if (total_need > in.dst_capacity_bytes) {
                    s.error = output_too_small;
                    return;
                }
                uint64_t scratch_need = 0;
                for (unsigned c = 0; c < num_comp; ++c) {
                    const uint64_t p_bytes = uint64_t(cw[c]) * ch[c];
                    if (scratch_need + p_bytes > in.scratch_ycbcr_bytes) {
                        s.error = limit_exceeded;
                        return;
                    }
                    f.comp[c] = {in.scratch_ycbcr_address + scratch_need, cw[c], cw[c], ch[c], hs[c], vs[c], dct_per_c[c]};
                    scratch_need += p_bytes;
                }
                f.out_address = in.dst_address;
                f.out_pitch = pitch;
            }
            s.entropy_start = pos;
            return;
        }
    }
    s.error = invalid_header;
}

__device__ __forceinline__ uint64_t scan_chunk_markers(const uint8_t* tail, uint64_t tail_size,
                                                       uint64_t c_begin, uint64_t c_end,
                                                       uint8_t& out_end_marker, uint64_t& out_next,
                                                       uint32_t& out_rst_count) {
    out_end_marker = 0;
    out_next = tail_size;
    out_rst_count = 0;
    uint64_t p = c_begin;
    if (p > 0 && p < c_end && tail[p - 1] == 0xff) {
        while (p < c_end && tail[p] == 0xff) ++p;
    }
    while (p < c_end) {
        if ((reinterpret_cast<uintptr_t>(tail + p) & 3u) == 0 && p + 4 <= c_end) {
            const uint32_t w = *reinterpret_cast<const uint32_t*>(tail + p);
            if (!word_has_ff(w)) {
                p += 4;
                continue;
            }
        }
        if (tail[p] != 0xff) {
            ++p;
            continue;
        }
        uint64_t q = p + 1;
        while (q < tail_size && tail[q] == 0xff) ++q;
        if (q >= tail_size) {
            return tail_size;
        }
        const uint8_t code = tail[q];
        if (code == 0x00) {
            if (q == p + 1) {
                p = q + 1;
                continue;
            }
            return p;
        }
        if (code >= 0xd0 && code <= 0xd7) {
            ++out_rst_count;
            p = q + 1;
            continue;
        }
        out_end_marker = code;
        out_next = q + 1;
        return p;
    }
    return tail_size;
}
} // namespace

extern "C" __global__ void lj_vram_parse_scan_kernel(
        const CudaVramInput* inputs, uint32_t num_frames,
        CudaFrameDesc* frames, CudaIntervalTask* single_tasks,
        CudaIntervalTask* rst_tasks, CudaCtaGroup* groups,
        CudaVramCounters* counters, FrameStatus* statuses) {
    const uint32_t frame_idx = blockIdx.x;
    if (frame_idx >= num_frames) return;
    const unsigned tid = threadIdx.x;
    const CudaVramInput in = inputs[frame_idx];
    CudaFrameDesc& f = frames[frame_idx];
    __shared__ VramParseSmem s;

    if (tid == 0) parse_vram_header(in, f, s);
    __syncthreads();

    if (s.error) {
        if (tid == 0) statuses[frame_idx] = {s.error, s.warnings};
        return;
    }

    for (unsigned t = 0; t < 4; ++t) {
        const VramHuffSpec& spec = s.huff[t];
        Huffman& h = f.huff[t];
        for (unsigned i = tid; i < 1024; i += 64) h.lut[i] = 0;
        for (unsigned i = tid; i < 256; i += 64) h.symbols[i] = i < spec.num_syms ? spec.symbols[i] : 0;
    }
    __syncthreads();
    if (tid < 4) {
        const VramHuffSpec& spec = s.huff[tid];
        Huffman& h = f.huff[tid];
        if (spec.defined) {
            unsigned code = 0, index = 0;
            for (unsigned k = 1; k <= 16; ++k) {
                const unsigned count = spec.bits[k];
                h.maxcode[k] = count ? static_cast<int32_t>(code + count - 1) : -1;
                h.valoffset[k] = static_cast<int32_t>(index) - static_cast<int32_t>(code);
                if (k <= 10) {
                    const unsigned repeat = 1u << (10 - k);
                    for (unsigned n = 0; n < count; ++n) {
                        const uint16_t entry = static_cast<uint16_t>((k << 8) | spec.symbols[index + n]);
                        for (unsigned r = 0; r < repeat; ++r) h.lut[(code + n) * repeat + r] = entry;
                    }
                }
                index += count;
                code = (code + count) << 1;
            }
        } else {
            for (unsigned k = 0; k <= 16; ++k) {
                h.maxcode[k] = -1;
                h.valoffset[k] = 0;
            }
        }
    }

    const uint8_t* tail = reinterpret_cast<const uint8_t*>(in.src_address) + s.entropy_start;
    const uint64_t tail_size = in.src_size - s.entropy_start;
    const uint64_t c_begin = (tail_size * tid) >> 6;
    const uint64_t c_end = (tail_size * (tid + 1)) >> 6;
    uint8_t my_marker = 0;
    uint64_t my_next = tail_size;
    uint32_t dummy_rst = 0;
    const uint64_t my_end = tail_size ? scan_chunk_markers(tail, tail_size, c_begin, c_end,
                                                           my_marker, my_next, dummy_rst) : 0;
    s.t_end[tid] = my_end;
    s.t_marker[tid] = my_marker;
    s.t_next[tid] = my_next;
    __syncthreads();

    if (tid == 0) {
        uint64_t best_end = tail_size;
        uint8_t best_marker = 0;
        uint64_t best_next = tail_size;
        for (unsigned k = 0; k < 64; ++k) {
            if (s.t_end[k] < best_end) {
                best_end = s.t_end[k];
                best_marker = s.t_marker[k];
                best_next = s.t_next[k];
            }
        }
        s.entropy_end = best_end;
        s.end_marker = best_marker;
        s.end_next = best_next;
        f.bitstream_size = best_end;
        if (best_marker == 0) {
            s.warnings |= missing_eoi;
        } else if (best_marker != 0xd9) {
            s.error = unsupported;
        } else if (best_next < tail_size) {
            s.warnings |= trailing_garbage;
        }
    }
    __syncthreads();

    if (s.error) {
        if (tid == 0) statuses[frame_idx] = {s.error, s.warnings};
        return;
    }

    const uint32_t restart = s.restart_interval;
    if (restart == 0) {
        if (tid == 0) {
            uint32_t sbase = 0;
            if (!atomic_reserve(&counters->single_count, 1u, counters->max_singles, sbase)) {
                s.error = limit_exceeded;
                statuses[frame_idx] = {s.error, s.warnings};
                return;
            }
            single_tasks[sbase] = {0, s.entropy_end, frame_idx, 0, s.total_mcus, s.mcu_cols};
            statuses[frame_idx] = {0u, s.warnings};
        }
        return;
    }

    const uint64_t scan_end = s.entropy_end;
    const uint64_t r_begin = (scan_end * tid) >> 6;
    const uint64_t r_end = (scan_end * (tid + 1)) >> 6;
    uint8_t m2 = 0;
    uint64_t n2 = scan_end;
    uint32_t rcount = 0;
    if (scan_end > 0) {
        scan_chunk_markers(tail, scan_end, r_begin, r_end, m2, n2, rcount);
    }
    s.t_rst_count[tid] = rcount;
    __syncthreads();

    if (tid == 0) {
        uint32_t sum = 0;
        for (unsigned k = 0; k < 64; ++k) {
            s.t_prefix[k] = sum;
            sum += s.t_rst_count[k];
        }
        const uint32_t max_rst = (s.total_mcus - 1u) / restart;
        if (sum > max_rst) {
            s.error = corrupt;
        } else {
            const uint32_t rem = s.total_mcus - sum * restart;
            const bool conceal = rem > restart;
            if (conceal && !in.permissive) {
                s.error = truncated;
            } else {
                const uint32_t nt = sum + 1u + (conceal ? 1u : 0u);
                s.remaining_mcus = rem;
                s.emit_concealed = conceal ? 1u : 0u;
                s.num_tasks = nt;
                if (in.max_tasks_per_frame && nt > in.max_tasks_per_frame) {
                    s.error = limit_exceeded;
                } else if (nt == 1u) {
                    if (!atomic_reserve(&counters->single_count, 1u, counters->max_singles, s.single_base)) {
                        s.error = limit_exceeded;
                    }
                } else {
                    const uint32_t ng = (nt + 63u) >> 6;
                    if (!atomic_reserve(&counters->task_count, nt, counters->max_tasks, s.task_base) ||
                        !atomic_reserve(&counters->group_count, ng, counters->max_groups, s.group_base)) {
                        s.error = limit_exceeded;
                    }
                }
            }
        }
        if (s.error) {
            statuses[frame_idx] = {s.error, s.warnings};
        }
    }
    __syncthreads();

    if (s.error) return;

    if (s.num_tasks == 1u) {
        if (tid == 0) {
            single_tasks[s.single_base] = {0, s.entropy_end, frame_idx, 0, s.total_mcus, s.mcu_cols};
            statuses[frame_idx] = {0u, s.warnings};
        }
        return;
    }

    const uint32_t task_base = s.task_base;
    const uint32_t total_rst = s.num_tasks - 1u - s.emit_concealed;
    if (tid == 0) {
        rst_tasks[task_base].byte_begin = 0;
        const uint32_t last_idx = total_rst;
        const uint32_t last_count = min(restart, s.remaining_mcus);
        rst_tasks[task_base + last_idx].byte_end = s.entropy_end;
        rst_tasks[task_base + last_idx].frame_idx = frame_idx;
        rst_tasks[task_base + last_idx].start_mcu = total_rst * restart;
        rst_tasks[task_base + last_idx].mcu_count = last_count;
        rst_tasks[task_base + last_idx].mcu_cols = s.mcu_cols;
        if (s.emit_concealed) {
            const uint32_t c_idx = total_rst + 1u;
            rst_tasks[task_base + c_idx] = {s.entropy_end, s.entropy_end, frame_idx,
                                            (total_rst + 1u) * restart, s.remaining_mcus - restart, s.mcu_cols};
        }
    }

    if (rcount > 0) {
        uint64_t p = r_begin;
        if (p > 0 && p < r_end && tail[p - 1] == 0xff) {
            while (p < r_end && tail[p] == 0xff) ++p;
        }
        uint32_t k = s.t_prefix[tid];
        while (p < r_end) {
            if ((reinterpret_cast<uintptr_t>(tail + p) & 3u) == 0 && p + 4 <= r_end) {
                const uint32_t w = *reinterpret_cast<const uint32_t*>(tail + p);
                if (!word_has_ff(w)) {
                    p += 4;
                    continue;
                }
            }
            if (tail[p] != 0xff) { ++p; continue; }
            uint64_t q = p + 1;
            while (q < scan_end && tail[q] == 0xff) ++q;
            if (q >= scan_end) break;
            const uint8_t code = tail[q];
            if (code == 0x00) {
                p = q + 1;
                continue;
            }
            if (code >= 0xd0 && code <= 0xd7) {
                if (code != static_cast<uint8_t>(0xd0u + (k & 7u))) {
                    if (in.permissive) atomicOr(&s.warnings, rst_mismatch);
                    else atomicCAS(&s.error, 0u, truncated);
                }
                rst_tasks[task_base + k].byte_end = p;
                rst_tasks[task_base + k].frame_idx = frame_idx;
                rst_tasks[task_base + k].start_mcu = k * restart;
                rst_tasks[task_base + k].mcu_count = restart;
                rst_tasks[task_base + k].mcu_cols = s.mcu_cols;
                rst_tasks[task_base + k + 1].byte_begin = q + 1;
                ++k;
                p = q + 1;
            } else {
                break;
            }
        }
    }

    const uint32_t num_groups = (s.num_tasks + 63u) >> 6;
    for (uint32_t g = tid; g < num_groups; g += 64u) {
        const uint32_t t_off = g * 64u;
        groups[s.group_base + g] = {frame_idx, task_base + t_off, min(64u, s.num_tasks - t_off), 0u};
    }
    __syncthreads();
    if (tid == 0) {
        statuses[frame_idx] = {s.error, s.warnings};
    }
}

extern "C" __global__ void lj_huff_idct_rst_kernel(const CudaFrameDesc* frames, const CudaIntervalTask* tasks,
                                                   const CudaCtaGroup* groups, uint32_t num_groups,
                                                   FrameStatus* statuses) {
    if (blockIdx.x >= num_groups) return;
    const CudaCtaGroup g = groups[blockIdx.x];
    const CudaFrameDesc& f = frames[g.frame_idx];
    __shared__ uint16_t smem_lut[4][1024];
    __shared__ uint16_t smem_q[4][64];
    load_tables(f, smem_lut, smem_q);
    __syncthreads();
    if (threadIdx.x >= g.task_count) return;
    decode_rst_task(f, tasks[g.task_offset + threadIdx.x], smem_lut, smem_q, statuses[g.frame_idx]);
}

extern "C" __global__ void lj_huff_idct_rst_indirect_kernel(const CudaFrameDesc* frames,
                                                            const CudaIntervalTask* tasks,
                                                            const CudaCtaGroup* groups,
                                                            CudaVramCounters* counters,
                                                            FrameStatus* statuses) {
    __shared__ uint16_t smem_lut[4][1024];
    __shared__ uint16_t smem_q[4][64];
    __shared__ uint32_t s_group;
    uint32_t cached_frame = UINT32_MAX;
    const uint32_t num_groups = counters->group_count;
    for (;;) {
        if (threadIdx.x == 0) s_group = atomicAdd(&counters->next_group, 1u);
        __syncthreads();
        const uint32_t g_idx = s_group;
        if (g_idx >= num_groups) break;
        const CudaCtaGroup g = groups[g_idx];
        const CudaFrameDesc& f = frames[g.frame_idx];
        if (g.frame_idx != cached_frame) {
            load_tables(f, smem_lut, smem_q);
            __syncthreads();
            cached_frame = g.frame_idx;
        }
        if (threadIdx.x < g.task_count && (f.permissive || statuses[g.frame_idx].error == 0u)) {
            decode_rst_task(f, tasks[g.task_offset + threadIdx.x], smem_lut, smem_q, statuses[g.frame_idx]);
        }
    }
}

extern "C" __global__ void lj_huff_idct_kernel(const CudaFrameDesc* frames, const CudaIntervalTask* tasks,
                                               uint32_t num_tasks, FrameStatus* statuses) {
    if (blockIdx.x >= num_tasks) return;
    __shared__ Tile tile;
    const CudaIntervalTask t = tasks[blockIdx.x];
    decode_single_cta_task(frames[t.frame_idx], t, tile, statuses[t.frame_idx]);
}

extern "C" __global__ void lj_huff_idct_indirect_kernel(const CudaFrameDesc* frames,
                                                        const CudaIntervalTask* single_tasks,
                                                        const CudaVramCounters* counters,
                                                        FrameStatus* statuses) {
    if (blockIdx.x >= counters->single_count) return;
    __shared__ Tile tile;
    const CudaIntervalTask t = single_tasks[blockIdx.x];
    const CudaFrameDesc& f = frames[t.frame_idx];
    if (!f.permissive && statuses[t.frame_idx].error != 0u) return;
    decode_single_cta_task(f, t, tile, statuses[t.frame_idx]);
}

extern "C" __global__ void lj_yuv_to_packed_kernel(const CudaFrameDesc* frames, uint32_t num_frames,
                                                   const FrameStatus* statuses) {
    const unsigned i = blockIdx.z, ox = blockIdx.x * 16 + threadIdx.x, oy = blockIdx.y * 16 + threadIdx.y;
    if (i >= num_frames) return;
    const CudaFrameDesc& f = frames[i];
    if (f.format == planar || statuses[i].error) return;
    const unsigned out_w = out_width(f), out_h = out_height(f);
    if (f.format == nv12 || f.format == nv21) {
        if (ox >= out_w || oy >= out_h) return;
        const unsigned gx = f.roi_x + ox, gy = f.roi_y + oy;
        auto* base = reinterpret_cast<uint8_t*>(f.out_address);
        base[oy * f.out_pitch + ox] = static_cast<uint8_t>(sample(f.comp[0], gx, gy));
        if ((ox | oy) & 1u) return;
        const uint64_t uv_pitch = max(f.out_pitch, uint64_t((out_w + 1u) & ~1u));
        auto* uv = base + f.out_pitch * out_h + (oy / 2u) * uv_pitch + ox;
        for (unsigned c = 1; c <= 2; ++c) {
            int value = 128;
            if (f.num_components == 3) {
                const unsigned x0 = gx / f.chroma_h_ratio, y0 = gy / f.chroma_v_ratio;
                const unsigned x1 = min(gx + 1u, f.width - 1u) / f.chroma_h_ratio;
                const unsigned y1 = min(gy + 1u, f.height - 1u) / f.chroma_v_ratio;
                const Component& p = f.comp[c];
                value = (sample(p, x0, y0) + sample(p, x1, y0) + sample(p, x0, y1) + sample(p, x1, y1) + 2) / 4;
            }
            uv[(c - 1u) ^ (f.format == nv21)] = static_cast<uint8_t>(value);
        }
        return;
    }
    if (f.roi_w == 0 && f.roi_h == 0 && f.num_components == 3 && f.color_flags == 0 &&
        f.chroma_h_ratio == 2 && f.chroma_v_ratio == 2 && f.format < gray8) {
        const unsigned qx = 2 * ox, qy = 2 * oy;
        if (qx >= f.width || qy >= f.height) return;
        int cb[4], cr[4];
        chroma_quad(f.comp[1], f.fancy != 0, ox, oy, cb);
        chroma_quad(f.comp[2], f.fancy != 0, ox, oy, cr);
#pragma unroll
        for (unsigned dy = 0; dy < 2; ++dy) {
#pragma unroll
            for (unsigned dx = 0; dx < 2; ++dx) {
                if (qx + dx < f.width && qy + dy < f.height)
                    pack_pixel(f, qx + dx, qy + dy, qx + dx, qy + dy, cb[2 * dy + dx], cr[2 * dy + dx]);
            }
        }
        return;
    }
    if (ox >= out_w || oy >= out_h) return;
    const unsigned gx = f.roi_x + ox, gy = f.roi_y + oy;
    if (f.num_components == 4) {
        int c0 = sample_comp(f, 0, gx, gy);
        int c1 = sample_comp(f, 1, gx, gy);
        int c2 = sample_comp(f, 2, gx, gy);
        const int c3 = sample_comp(f, 3, gx, gy);
        if (f.color_flags & flag_ycck) {
            const int cb = c1 - 128, cr = c2 - 128, yy = c0;
            c0 = 255 - clamp_sample(yy + ((91881 * cr + 32768) >> 16));
            c1 = 255 - clamp_sample(yy + ((-22554 * cb - 46802 * cr + 32768) >> 16));
            c2 = 255 - clamp_sample(yy + ((116130 * cb + 32768) >> 16));
        }
        if (f.format == cmyk32) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(f.out_address) + oy * f.out_pitch + ox * 4u;
            if (!(reinterpret_cast<uintptr_t>(dst) & 3u)) {
                *reinterpret_cast<uint32_t*>(dst) = uint32_t(c0) | (uint32_t(c1) << 8) |
                                                    (uint32_t(c2) << 16) | (uint32_t(c3) << 24);
            } else {
                dst[0] = static_cast<uint8_t>(c0);
                dst[1] = static_cast<uint8_t>(c1);
                dst[2] = static_cast<uint8_t>(c2);
                dst[3] = static_cast<uint8_t>(c3);
            }
            return;
        }
        const bool adobe = (f.color_flags & flag_adobe_app14) != 0u;
        const int black = adobe ? c3 : 255 - c3;
        const uint8_t r = static_cast<uint8_t>(((adobe ? c0 : 255 - c0) * black + 127) / 255);
        const uint8_t g = static_cast<uint8_t>(((adobe ? c1 : 255 - c1) * black + 127) / 255);
        const uint8_t b = static_cast<uint8_t>(((adobe ? c2 : 255 - c2) * black + 127) / 255);
        write_rgb_or_gray(f, ox, oy, r, g, b);
        return;
    }
    if (f.color_flags & flag_rgb_cs) {
        const uint8_t r = static_cast<uint8_t>(sample_comp(f, 0, gx, gy));
        const uint8_t g = static_cast<uint8_t>(sample_comp(f, 1, gx, gy));
        const uint8_t b = static_cast<uint8_t>(sample_comp(f, 2, gx, gy));
        write_rgb_or_gray(f, ox, oy, r, g, b);
        return;
    }
    if (f.format == gray8) {
        reinterpret_cast<uint8_t*>(f.out_address)[oy * f.out_pitch + ox] = static_cast<uint8_t>(sample(f.comp[0], gx, gy));
        return;
    }
    const int cb = f.num_components == 3 ? sample_comp(f, 1, gx, gy) - 128 : 0;
    const int cr = f.num_components == 3 ? sample_comp(f, 2, gx, gy) - 128 : 0;
    pack_pixel(f, ox, oy, gx, gy, cb, cr);
}
#endif // LITEJPEG_CUDA_ABI_ONLY
} // namespace litejpeg_cuda
