// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#ifndef LITEJPEG_C_API_H
#define LITEJPEG_C_API_H

#include "litejpeg/export.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LITEJPEG_ABI_VERSION 1u

typedef enum lj_error_code {
    LJ_ERROR_OK = 0,
    LJ_ERROR_INVALID_ARGUMENT = 1,
    LJ_ERROR_INVALID_HEADER = 2,
    LJ_ERROR_INVALID_MARKER = 3,
    LJ_ERROR_INVALID_HUFFMAN_TABLE = 4,
    LJ_ERROR_INVALID_QUANT_TABLE = 5,
    LJ_ERROR_UNSUPPORTED_FEATURE = 6,
    LJ_ERROR_TRUNCATED_INPUT = 7,
    LJ_ERROR_NEED_MORE_INPUT = 8,
    LJ_ERROR_CORRUPT_ENTROPY = 9,
    LJ_ERROR_LIMIT_EXCEEDED = 10,
    LJ_ERROR_OUT_OF_MEMORY = 11,
    LJ_ERROR_INSUFFICIENT_SCRATCH = 12,
    LJ_ERROR_OUTPUT_BUFFER_TOO_SMALL = 13,
    LJ_ERROR_BACKEND_UNAVAILABLE = 14,
    LJ_ERROR_DEVICE_LOST = 15,
    LJ_ERROR_CANCELLED = 16
} lj_error_code_t;

typedef enum lj_warning_flag {
    LJ_WARNING_NONE = 0,
    LJ_WARNING_EXTRA_FILL_BYTES = 1u << 0,
    LJ_WARNING_TRAILING_GARBAGE = 1u << 1,
    LJ_WARNING_MISSING_EOI = 1u << 2,
    LJ_WARNING_MISSING_DHT_ANNEX_K = 1u << 3,
    LJ_WARNING_TRUNCATED_SCAN_CONCEALED = 1u << 4,
    LJ_WARNING_RESTART_MARKER_MISMATCH = 1u << 5,
    LJ_WARNING_BACKEND_FALLBACK = 1u << 6,
    LJ_WARNING_NON_STANDARD_DQT16_BIT = 1u << 7,
    LJ_WARNING_PADDING_BITS_INVALID = 1u << 8
} lj_warning_flag_t;

typedef enum lj_pixel_format {
    LJ_PIXEL_RGB24 = 0,
    LJ_PIXEL_BGR24 = 1,
    LJ_PIXEL_RGBA32 = 2,
    LJ_PIXEL_BGRA32 = 3,
    LJ_PIXEL_GRAY8 = 4,
    LJ_PIXEL_PLANAR_YCBCR8 = 5,
    LJ_PIXEL_NV12 = 6,
    LJ_PIXEL_NV21 = 7,
    LJ_PIXEL_CMYK32 = 8,
    LJ_PIXEL_RGB48 = 9,
    LJ_PIXEL_GRAY16 = 10
} lj_pixel_format_t;

typedef enum lj_upsample_mode {
    LJ_UPSAMPLE_FANCY = 0,
    LJ_UPSAMPLE_BOX = 1
} lj_upsample_mode_t;

typedef enum lj_idct_mode {
    LJ_IDCT_ISLOW = 0,
    LJ_IDCT_IFAST = 1
} lj_idct_mode_t;

typedef enum lj_scale_factor {
    LJ_SCALE_1_1 = 1,
    LJ_SCALE_1_2 = 2,
    LJ_SCALE_1_4 = 4,
    LJ_SCALE_1_8 = 8
} lj_scale_factor_t;

typedef enum lj_error_policy {
    LJ_POLICY_STRICT = 0,
    LJ_POLICY_PERMISSIVE = 1
} lj_error_policy_t;

typedef enum lj_backend_id {
    LJ_BACKEND_AUTO = 0,
    LJ_BACKEND_SCALAR = 1,
    LJ_BACKEND_SSE41 = 2,
    LJ_BACKEND_AVX2 = 3,
    LJ_BACKEND_AVX512 = 4,
    LJ_BACKEND_NEON = 5,
    LJ_BACKEND_SVE2 = 6,
    LJ_BACKEND_RVV = 7,
    LJ_BACKEND_WASM128 = 8,
    LJ_BACKEND_VULKAN_COMPUTE = 9,
    LJ_BACKEND_HW_VAAPI = 10,
    LJ_BACKEND_HW_VIDEOTOOLBOX = 11,
    LJ_BACKEND_HW_NVJPEG = 12,
    LJ_BACKEND_HW_AMF = 13,
    LJ_BACKEND_HW_ONEVPL = 14,
    LJ_BACKEND_CUDA_COMPUTE = 15
} lj_backend_id_t;

typedef enum lj_color_space {
    LJ_COLOR_UNKNOWN = 0,
    LJ_COLOR_GRAYSCALE = 1,
    LJ_COLOR_YCBCR = 2,
    LJ_COLOR_RGB = 3,
    LJ_COLOR_CMYK = 4,
    LJ_COLOR_YCCK = 5
} lj_color_space_t;

typedef enum lj_route_policy {
    LJ_ROUTE_BALANCED = 0,
    LJ_ROUTE_MIN_LATENCY = 1,
    LJ_ROUTE_MAX_THROUGHPUT = 2,
    LJ_ROUTE_MIN_POWER = 3
} lj_route_policy_t;

typedef enum lj_backend_tier {
    LJ_TIER_CPU_SIMD = 0,
    LJ_TIER_HW_FIXED_FUNCTION = 1,
    LJ_TIER_GPU_COMPUTE = 2
} lj_backend_tier_t;

typedef enum lj_device_handle_type {
    LJ_HANDLE_NONE = 0,
    LJ_HANDLE_VULKAN_BUFFER = 1,
    LJ_HANDLE_VULKAN_IMAGE = 2,
    LJ_HANDLE_CUDA_DEVICE_PTR = 3,
    LJ_HANDLE_METAL_TEXTURE = 4,
    LJ_HANDLE_D3D12_RESOURCE = 5,
    LJ_HANDLE_CV_PIXEL_BUFFER = 7
} lj_device_handle_type_t;

typedef enum lj_output_kind {
    LJ_OUTPUT_HOST = 0,
    LJ_OUTPUT_DEVICE = 1
} lj_output_kind_t;

typedef enum lj_output_validity {
    LJ_VALIDITY_NONE = 0,
    LJ_VALIDITY_COMPLETE_ROW_PREFIX = 1,
    LJ_VALIDITY_TILE_MASK = 2,
    LJ_VALIDITY_COMPLETE_CONCEALED_FRAME = 3,
    LJ_VALIDITY_COMPLETE_FULL_FRAME = 4
} lj_output_validity_t;

typedef enum lj_nvjpeg_mode {
    LJ_NVJPEG_AUTO = 0,
    LJ_NVJPEG_HARDWARE = 1,
    LJ_NVJPEG_GPU_HYBRID = 2,
    LJ_NVJPEG_HYBRID = 3
} lj_nvjpeg_mode_t;

typedef struct lj_decoder lj_decoder_t;

typedef struct lj_decoder_config {
    uint32_t struct_size;
    uint32_t cpu_threads; // 0 selects up to 32 logical cores, 1 runs inline.
    int32_t  gpu_device_id; // < 0 auto-selects Vulkan device (0 for CUDA/nvJPEG).
    uint8_t  route_policy;
    uint8_t  enable_nvjpeg;
    uint8_t  enable_cuda_compute;
    uint8_t  enable_vulkan_compute;
    uint8_t  enable_videotoolbox;
    uint8_t  nvjpeg_mode;
    uint8_t  gpu_blocking_sync;
    uint8_t  vulkan_prefer_discrete;
} lj_decoder_config_t;

typedef struct lj_stream_reader {
    uint32_t struct_size;
    void*    user_ctx;
    int64_t (*read_fn)(void* user_ctx, uint8_t* dst, size_t max_bytes);
} lj_stream_reader_t;

typedef struct lj_allocator {
    uint32_t struct_size;
    void*    user_ctx;
    void*  (*alloc_fn)(void* user_ctx, size_t bytes, size_t alignment);
    void   (*free_fn)(void* user_ctx, void* ptr, size_t bytes, size_t alignment);
} lj_allocator_t;

typedef struct lj_memory_policy {
    uint32_t struct_size;
    size_t   soft_retain_bytes;
    size_t   hard_limit_bytes;
    uint8_t  zero_on_reclaim;
} lj_memory_policy_t;

typedef struct lj_memory_footprint {
    uint32_t struct_size;
    size_t   owned_in_use_bytes;
    size_t   owned_retained_bytes;
    size_t   peak_owned_bytes;
    size_t   pinned_host_bytes;
    size_t   estimated_device_bytes;
} lj_memory_footprint_t;

typedef uint8_t (*lj_cancel_fn)(void* user_ctx);

typedef struct lj_decode_options {
    uint32_t struct_size;
    uint32_t max_width;
    uint32_t max_height;
    uint32_t max_scans;
    uint32_t crop_x;
    uint32_t crop_y;
    uint32_t crop_width;
    uint32_t crop_height;
    uint64_t max_pixels;
    size_t   max_memory_bytes;
    uint64_t max_metadata_bytes;
    uint64_t max_fill_bytes;
    uint64_t max_block_visits;
    lj_cancel_fn cancel_fn;
    void*    cancel_ctx;
    uint8_t  format;       // matches litejpeg::PixelFormat
    uint8_t  upsample;     // matches litejpeg::UpsampleMode
    uint8_t  idct;         // matches litejpeg::IdctMode
    uint8_t  scale;        // 1, 2, 4, 8
    uint8_t  error_policy; // 0=Strict, 1=Permissive
    uint8_t  force_backend;// matches litejpeg::BackendId
    uint8_t  allow_annex_k_default_dht;
    uint8_t  use_non_temporal_stores;
    uint8_t  strict_bit_exact_mode;
    uint8_t  auto_orient;
} lj_decode_options_t;

typedef struct lj_image_info {
    uint32_t struct_size;
    uint32_t width;
    uint32_t height;
    uint32_t scaled_width;
    uint32_t scaled_height;
    uint16_t restart_interval;
    uint16_t scan_count;
    uint8_t  num_components;
    uint8_t  precision;
    uint8_t  color_space;
    uint8_t  is_progressive;
    uint8_t  is_arithmetic;
    uint8_t  is_lossless;
    uint8_t  exif_orientation;
    uint8_t  max_h_samp;
    uint8_t  max_v_samp;
    uint8_t  h_samp[4];
    uint8_t  v_samp[4];
} lj_image_info_t;

typedef struct lj_plane_layout {
    size_t offset_bytes;
    size_t stride_bytes;
    size_t size_bytes;
    uint32_t width;
    uint32_t height;
} lj_plane_layout_t;

typedef struct lj_output_layout {
    uint8_t format;
    uint32_t width;
    uint32_t height;
    uint8_t num_planes;
    size_t total_bytes;
    lj_plane_layout_t planes[3];
} lj_output_layout_t;

typedef struct lj_decode_result {
    uint32_t struct_size;
    uint32_t error_code;
    uint32_t warnings;
    uint8_t  actual_backend;
    uint8_t  output_validity;
    uint32_t valid_rows;
    uint32_t total_rows;
    uint64_t diag_byte_offset;
    uint32_t diag_mcu_index;
} lj_decode_result_t;

// Multi-plane host buffers use the tight layout from lj_compute_output_layout (alignment 1).
// dst_stride applies only to single-plane formats in both lj_decode_host and batch items.
typedef struct lj_batch_item {
    const uint8_t* src;
    size_t src_len;
    uint8_t* dst;
    size_t dst_len;
    size_t dst_stride; // For packed output. Zero selects the minimum stride.
    const lj_decode_options_t* opt;
    lj_image_info_t* out_info;
    lj_decode_result_t result;
} lj_batch_item_t;

LITEJPEG_API uint32_t lj_abi_version(void);
LITEJPEG_API const char* lj_error_string(uint32_t error_code);
LITEJPEG_API const char* lj_backend_name(uint8_t backend_id);

LITEJPEG_API void lj_decode_options_init(lj_decode_options_t* opt);
LITEJPEG_API void lj_decoder_config_init(lj_decoder_config_t* config);
LITEJPEG_API void lj_memory_policy_init(lj_memory_policy_t* policy);

LITEJPEG_API lj_decoder_t* lj_decoder_create(const lj_allocator_t* alloc, const lj_memory_policy_t* policy);
LITEJPEG_API lj_decoder_t* lj_decoder_create_ex(const lj_allocator_t* alloc, const lj_memory_policy_t* policy,
                                   const lj_decoder_config_t* config);
LITEJPEG_API void lj_decoder_destroy(lj_decoder_t* dec);
LITEJPEG_API void lj_decoder_reclaim(lj_decoder_t* dec);

LITEJPEG_API lj_decode_result_t lj_probe_header(
    const lj_decoder_t* dec,
    const uint8_t* src,
    size_t src_len,
    const lj_decode_options_t* opt,
    lj_image_info_t* out_info);

LITEJPEG_API lj_decode_result_t lj_probe_stream(
    const lj_decoder_t* dec,
    const lj_stream_reader_t* reader,
    const lj_decode_options_t* opt,
    lj_image_info_t* out_info);

LITEJPEG_API lj_decode_result_t lj_decode_stream_host(
    lj_decoder_t* dec,
    const lj_stream_reader_t* reader,
    uint8_t* dst,
    size_t dst_len,
    size_t dst_stride,
    const lj_decode_options_t* opt,
    lj_image_info_t* out_info);

LITEJPEG_API lj_decode_result_t lj_query_required_scratch(
    const lj_decoder_t* dec,
    const uint8_t* src,
    size_t src_len,
    const lj_decode_options_t* opt,
    size_t* out_bytes,
    size_t* out_alignment);

LITEJPEG_API lj_decode_result_t lj_query_memory_footprint(
    const lj_decoder_t* dec,
    lj_memory_footprint_t* out_footprint);

LITEJPEG_API lj_decode_result_t lj_decode_host(
    lj_decoder_t* dec,
    const uint8_t* src,
    size_t src_len,
    uint8_t* dst,
    size_t dst_len,
    size_t dst_stride,
    const lj_decode_options_t* opt,
    lj_image_info_t* out_info);

LITEJPEG_API lj_decode_result_t lj_compute_output_layout(const lj_image_info_t* info, const lj_decode_options_t* opt,
                                            size_t row_alignment, lj_output_layout_t* out_layout);

LITEJPEG_API lj_decode_result_t lj_decode_planar_host(
    lj_decoder_t* dec, const uint8_t* src, size_t src_len,
    uint8_t* y, size_t y_size, size_t y_stride,
    uint8_t* cb, size_t cb_size, size_t cb_stride,
    uint8_t* cr, size_t cr_size, size_t cr_stride,
    const lj_decode_options_t* opt, lj_image_info_t* out_info);

// Decodes every item and returns the first error in input order, or LJ_ERROR_OK.
LITEJPEG_API lj_decode_result_t lj_decode_batch_host(lj_decoder_t* dec, lj_batch_item_t* items, size_t count);

LITEJPEG_API lj_decode_result_t lj_decode_host_with_scratch(
    lj_decoder_t* dec,
    const uint8_t* src,
    size_t src_len,
    uint8_t* dst,
    size_t dst_len,
    size_t dst_stride,
    uint8_t* scratch,
    size_t scratch_len,
    const lj_decode_options_t* opt,
    lj_image_info_t* out_info);

typedef struct lj_runtime_capabilities {
    uint32_t struct_size;
    uint8_t best_cpu_backend;
    uint32_t logical_cores;
    uint8_t has_sse41, has_avx2, has_avx512, has_neon;
    uint8_t has_vulkan_runtime, has_d3d12_runtime, has_cuda_runtime, has_nvjpeg_runtime;
    uint8_t has_vaapi_runtime, has_videotoolbox_runtime;
    uint32_t vulkan_device_count;
    char primary_gpu_name[128];
} lj_runtime_capabilities_t;

typedef struct lj_metadata_summary {
    uint32_t struct_size;
    uint8_t has_jfif, has_adobe_app14, adobe_transform;
    uint8_t exif_present, exif_big_endian, exif_orientation;
    uint8_t has_icc_profile, icc_chunk_count;
    uint32_t icc_profile_bytes;
    uint8_t has_xmp;
    uint32_t xmp_bytes;
    uint8_t has_comment;
    uint32_t comment_bytes;
} lj_metadata_summary_t;

// Storage holds 64 int16_t values per block in natural frequency order. For component i,
// the block row stride is ceil(width / (8 * max_h_samp)) * h_samp[i]. The corresponding
// vertical expression gives the required padded row count. blocks_h/v report active blocks.
typedef struct lj_coeff_plane {
    int16_t* data;
    size_t capacity_blocks;
    uint16_t blocks_h, blocks_v;
} lj_coeff_plane_t;

typedef struct lj_coeff_output {
    uint8_t num_planes;
    lj_coeff_plane_t planes[4];
} lj_coeff_output_t;

typedef struct lj_device_surface {
    uint8_t handle_type;
    uint64_t handle, device_id;
    uint32_t width, height, pitch_bytes;
    uint8_t format;
    void* completion_fence;
} lj_device_surface_t;

typedef struct lj_device_buffer_view {
    uint8_t handle_type;
    uint64_t handle, device_id;
    size_t size_bytes;
} lj_device_buffer_view_t;

typedef struct lj_device_batch_item {
    const uint8_t* src;
    size_t src_len;
    lj_device_surface_t dst;
    const lj_decode_options_t* opt;
    lj_image_info_t* out_info;
    lj_decode_result_t result;
} lj_device_batch_item_t;

typedef struct lj_vram_batch_item {
    lj_device_buffer_view_t src;
    lj_device_surface_t dst;
    const lj_decode_options_t* opt;
    lj_decode_result_t result;
} lj_vram_batch_item_t;

// APP and COM payloads borrow src. Return nonzero to continue, or 0 to stop successfully.
typedef uint8_t (*lj_marker_cb)(void* user_ctx, uint8_t marker, const uint8_t* payload, size_t payload_len);

LITEJPEG_API lj_decode_result_t lj_probe_capabilities(lj_runtime_capabilities_t* out);
LITEJPEG_API uint8_t lj_is_backend_available(uint8_t backend_id);
LITEJPEG_API lj_decode_result_t lj_probe_metadata(const lj_decoder_t* dec, const uint8_t* src, size_t src_len,
    const lj_decode_options_t* opt, lj_metadata_summary_t* out, uint8_t* icc, size_t icc_capacity);
LITEJPEG_API lj_decode_result_t lj_enumerate_markers(const lj_decoder_t* dec, const uint8_t* src, size_t src_len,
    lj_marker_cb cb, void* user_ctx, const lj_decode_options_t* opt);
LITEJPEG_API lj_decode_result_t lj_decoder_set_memory_policy(lj_decoder_t* dec, const lj_memory_policy_t* policy);
LITEJPEG_API lj_decode_result_t lj_decoder_set_route_policy(lj_decoder_t* dec, uint8_t route_policy);
LITEJPEG_API lj_decode_result_t lj_decode_nv12_host(lj_decoder_t* dec, const uint8_t* src, size_t src_len,
    uint8_t nv21, uint8_t* y, size_t y_size, size_t y_stride, uint8_t* uv, size_t uv_size, size_t uv_stride,
    const lj_decode_options_t* opt, lj_image_info_t* out_info);
LITEJPEG_API lj_decode_result_t lj_decode_nv12_host_with_scratch(lj_decoder_t* dec, const uint8_t* src, size_t src_len,
    uint8_t nv21, uint8_t* y, size_t y_size, size_t y_stride, uint8_t* uv, size_t uv_size, size_t uv_stride,
    uint8_t* scratch, size_t scratch_len, const lj_decode_options_t* opt, lj_image_info_t* out_info);
LITEJPEG_API lj_decode_result_t lj_decode_planar_host_with_scratch(lj_decoder_t* dec, const uint8_t* src, size_t src_len,
    uint8_t* y, size_t y_size, size_t y_stride, uint8_t* cb, size_t cb_size, size_t cb_stride,
    uint8_t* cr, size_t cr_size, size_t cr_stride, uint8_t* scratch, size_t scratch_len,
    const lj_decode_options_t* opt, lj_image_info_t* out_info);
LITEJPEG_API lj_decode_result_t lj_decode_coefficients(lj_decoder_t* dec, const uint8_t* src, size_t src_len,
    lj_coeff_output_t* coefficients, const lj_decode_options_t* opt, lj_image_info_t* out_info);
LITEJPEG_API uint8_t lj_has_gpu(const lj_decoder_t* dec);
// Returns an lj_backend_id_t, or LJ_BACKEND_AUTO for a CPU-only session.
LITEJPEG_API uint8_t lj_primary_accelerator_id(const lj_decoder_t* dec);
LITEJPEG_API uint8_t lj_primary_gpu_id(const lj_decoder_t* dec);
LITEJPEG_API lj_decode_result_t lj_compute_device_layout(const lj_image_info_t* info, const lj_decode_options_t* opt,
    uint32_t y_pitch_bytes, lj_output_layout_t* out_layout);
LITEJPEG_API uint64_t lj_gpu_alloc_device(lj_decoder_t* dec, size_t bytes);
LITEJPEG_API void lj_gpu_free_device(lj_decoder_t* dec, uint64_t ptr);
LITEJPEG_API void* lj_gpu_alloc_pinned_host(lj_decoder_t* dec, size_t bytes);
LITEJPEG_API void lj_gpu_free_pinned_host(lj_decoder_t* dec, void* ptr);
LITEJPEG_API uint8_t lj_gpu_copy_h2d(lj_decoder_t* dec, uint64_t dst, size_t dst_pitch,
    const void* src, size_t src_pitch, size_t width_bytes, size_t height, void* stream);
LITEJPEG_API uint8_t lj_gpu_copy_d2h(lj_decoder_t* dec, void* dst, size_t dst_pitch,
    uint64_t src, size_t src_pitch, size_t width_bytes, size_t height);
LITEJPEG_API uint8_t lj_gpu_copy_d2d(lj_decoder_t* dec, uint64_t dst, size_t dst_pitch,
    uint64_t src, size_t src_pitch, size_t width_bytes, size_t height, void* stream);
LITEJPEG_API uint8_t lj_gpu_synchronize(lj_decoder_t* dec);
LITEJPEG_API lj_decode_result_t lj_decode_device(lj_decoder_t* dec, const uint8_t* src, size_t src_len,
    lj_device_surface_t* dst, const lj_decode_options_t* opt, lj_image_info_t* out_info);
LITEJPEG_API lj_decode_result_t lj_decode_batch_device(lj_decoder_t* dec, lj_device_batch_item_t* items, size_t count);
LITEJPEG_API lj_decode_result_t lj_decode_vram_to_vram(lj_decoder_t* dec, const lj_device_buffer_view_t* src,
    lj_device_surface_t* dst, const lj_decode_options_t* opt, void* stream);
LITEJPEG_API lj_decode_result_t lj_decode_batch_vram_to_vram(lj_decoder_t* dec, lj_vram_batch_item_t* items,
    size_t count, void* stream);
LITEJPEG_API uint8_t lj_convert_yuv_to_packed_device(lj_decoder_t* dec, const lj_device_surface_t* src,
    const lj_image_info_t* info, lj_device_surface_t* dst, uint8_t upsample, void* stream);

#ifdef __cplusplus
}
#endif

#endif // LITEJPEG_C_API_H
