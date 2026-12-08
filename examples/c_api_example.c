// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif

#if defined(__clang__) && defined(_MSC_VER)
/* clang-cl /W4 includes C90 compatibility and raw-buffer migration warnings. */
#pragma clang diagnostic ignored "-Wdeclaration-after-statement"
#pragma clang diagnostic ignored "-Wunsafe-buffer-usage"
#endif

#include "litejpeg/c_api.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

static uint8_t* read_jpeg(const char* path, size_t* size) {
    FILE* file = fopen(path, "rb");
    if (!file) {
        return NULL;
    }

    uint8_t* data = NULL;
    size_t used = 0;
    size_t capacity = 0;
    for (;;) {
        if (used == capacity) {
            if (capacity > SIZE_MAX / 2) {
                break;
            }
            const size_t next = capacity ? capacity * 2 : 8192;
            uint8_t* grown = realloc(data, next);
            if (!grown) {
                break;
            }
            data = grown;
            capacity = next;
        }
        const size_t room = capacity - used;
        const size_t got = fread(data + used, 1, room, file);
        used += got;
        if (got < room) {
            if (!ferror(file) && used) {
                fclose(file);
                *size = used;
                return data;
            }
            break;
        }
    }
    fclose(file);
    free(data);
    return NULL;
}

static int report(const char* label, lj_decode_result_t result) {
    printf("%s  backend=%s  result=%s\n", label, lj_backend_name(result.actual_backend),
           lj_error_string(result.error_code));
    return result.error_code == LJ_ERROR_OK;
}

static uint8_t count_markers_cb(void* user_ctx, uint8_t marker, const uint8_t* payload, size_t payload_len) {
    (void)marker;
    (void)payload;
    (void)payload_len;
    uint32_t* count = (uint32_t*)user_ctx;
    *count += 1u;
    return 1u;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: litejpeg_example_c_api <input.jpg>\n");
        return EXIT_FAILURE;
    }

    size_t src_len = 0;
    uint8_t* src = read_jpeg(argv[1], &src_len);
    if (!src) {
        fprintf(stderr, "Cannot read JPEG: %s\n", argv[1]);
        return EXIT_FAILURE;
    }

    int status = EXIT_FAILURE;
    uint8_t* rgb = NULL;
    uint8_t* yuv = NULL;
    uint8_t* nv12 = NULL;
    lj_decoder_config_t config;
    lj_decoder_config_init(&config);
    lj_decoder_t* decoder = lj_decoder_create_ex(NULL, NULL, &config);
    if (!decoder) {
        fprintf(stderr, "Cannot create decoder\n");
        goto cleanup;
    }

    lj_runtime_capabilities_t caps = {0};
    caps.struct_size = (uint32_t)sizeof(caps);
    const lj_decode_result_t caps_result = lj_probe_capabilities(&caps);
    if (caps_result.error_code != LJ_ERROR_OK) {
        fprintf(stderr, "Capabilities probe: %s\n", lj_error_string(caps_result.error_code));
        goto cleanup;
    }
    printf("CPU backend=%s  logical cores=%" PRIu32 "\n",
           lj_backend_name(caps.best_cpu_backend), caps.logical_cores);

    lj_decode_options_t rgb_options;
    lj_decode_options_init(&rgb_options);
    rgb_options.format = LJ_PIXEL_RGB24;
    lj_image_info_t info = {0};
    info.struct_size = (uint32_t)sizeof(info);
    if (!report("Header probe", lj_probe_header(decoder, src, src_len, &rgb_options, &info))) {
        goto cleanup;
    }
    printf("JPEG %" PRIu32 "x%" PRIu32 "\n", info.width, info.height);

    lj_metadata_summary_t metadata = {0};
    metadata.struct_size = (uint32_t)sizeof(metadata);
    const lj_decode_result_t meta_result = lj_probe_metadata(decoder, src, src_len, &rgb_options,
                                                            &metadata, NULL, 0);
    if (meta_result.error_code != LJ_ERROR_OK) {
        fprintf(stderr, "Metadata probe: %s\n", lj_error_string(meta_result.error_code));
        goto cleanup;
    }
    printf("EXIF orientation=%u  ICC bytes=%" PRIu32 "  XMP bytes=%" PRIu32 "  comment bytes=%" PRIu32 "\n",
           (unsigned)metadata.exif_orientation, metadata.icc_profile_bytes, metadata.xmp_bytes,
           metadata.comment_bytes);

    uint32_t marker_count = 0u;
    if (!report("Enumerate markers", lj_enumerate_markers(decoder, src, src_len, count_markers_cb,
                                                          &marker_count, &rgb_options))) {
        goto cleanup;
    }
    printf("APP/COM markers=%" PRIu32 "\n", marker_count);

    lj_output_layout_t rgb_layout;
    if (!report("RGB24 layout", lj_compute_output_layout(&info, &rgb_options, 1, &rgb_layout))) {
        goto cleanup;
    }
    rgb = malloc(rgb_layout.total_bytes);
    if (!rgb) {
        fprintf(stderr, "Cannot allocate RGB output\n");
        goto cleanup;
    }
    if (!report("RGB24 decode", lj_decode_host(decoder, src, src_len, rgb, rgb_layout.total_bytes,
                                               rgb_layout.planes[0].stride_bytes, &rgb_options, NULL))) {
        goto cleanup;
    }

    lj_decode_options_t yuv_options = rgb_options;
    yuv_options.format = LJ_PIXEL_PLANAR_YCBCR8;
    yuv_options.upsample = LJ_UPSAMPLE_BOX;
    lj_output_layout_t yuv_layout;
    if (!report("YCbCr layout", lj_compute_output_layout(&info, &yuv_options, 1, &yuv_layout))) {
        goto cleanup;
    }
    yuv = malloc(yuv_layout.total_bytes);
    if (!yuv) {
        fprintf(stderr, "Cannot allocate YCbCr output\n");
        goto cleanup;
    }
    const lj_plane_layout_t* y = &yuv_layout.planes[0];
    const lj_plane_layout_t* cb = &yuv_layout.planes[1];
    const lj_plane_layout_t* cr = &yuv_layout.planes[2];
    if (!report("Planar YCbCr decode", lj_decode_planar_host(
                    decoder, src, src_len,
                    yuv + y->offset_bytes, y->size_bytes, y->stride_bytes,
                    yuv + cb->offset_bytes, cb->size_bytes, cb->stride_bytes,
                    yuv + cr->offset_bytes, cr->size_bytes, cr->stride_bytes, &yuv_options, NULL))) {
        goto cleanup;
    }

    lj_decode_options_t nv12_options = yuv_options;
    nv12_options.format = LJ_PIXEL_NV12;
    lj_output_layout_t nv12_layout;
    if (!report("NV12 layout", lj_compute_output_layout(&info, &nv12_options, 1, &nv12_layout))) {
        goto cleanup;
    }
    nv12 = malloc(nv12_layout.total_bytes);
    if (!nv12) {
        fprintf(stderr, "Cannot allocate NV12 output\n");
        goto cleanup;
    }
    const lj_plane_layout_t* luma = &nv12_layout.planes[0];
    const lj_plane_layout_t* uv = &nv12_layout.planes[1];
    if (!report("NV12 decode", lj_decode_nv12_host(
                    decoder, src, src_len, 0,
                    nv12 + luma->offset_bytes, luma->size_bytes, luma->stride_bytes,
                    nv12 + uv->offset_bytes, uv->size_bytes, uv->stride_bytes, &nv12_options, NULL))) {
        goto cleanup;
    }

    lj_batch_item_t items[2] = {
        {.src = src, .src_len = src_len, .dst = rgb, .dst_len = rgb_layout.total_bytes,
         .dst_stride = rgb_layout.planes[0].stride_bytes, .opt = &rgb_options},
        {.src = src, .src_len = src_len, .dst = yuv, .dst_len = yuv_layout.total_bytes, .opt = &yuv_options},
    };
    const int batch_ok = report("Host batch", lj_decode_batch_host(decoder, items, 2));
    const int rgb_ok = report("Batch RGB24", items[0].result);
    const int yuv_ok = report("Batch planar YCbCr", items[1].result);
    status = batch_ok && rgb_ok && yuv_ok ? EXIT_SUCCESS : EXIT_FAILURE;

cleanup:
    lj_decoder_destroy(decoder);
    free(nv12);
    free(yuv);
    free(rgb);
    free(src);
    return status;
}
