// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "litejpeg/cuda_compute_backend.hpp"
#include "litejpeg/types.hpp"

#include <span>

namespace litejpeg::runtime_detail {

struct CudaBackendAccess {
    // Pack planar YCbCr / Gray8 produced by another GPU decoder (such as HwNvJpeg) into Host or Device output.
    static DecodeResult pack_external_yuv(
        CudaComputeBackend& cuda,
        const ImageInfo& info,
        const DecodeOptions& opt,
        OutputSurface& dst,
        DecodeResult (*decode_yuv_fn)(void* ctx, DeviceSurface& yuv_dst) noexcept,
        void* ctx) noexcept;

    // Batch-pack planar YCbCr / Gray8 surfaces produced by another GPU decoder into Host or Device outputs.
    static bool pack_external_yuv_batch(
        CudaComputeBackend& cuda,
        std::span<const ImageInfo> infos,
        std::span<const DecodeOptions> opts,
        std::span<OutputSurface> dsts,
        bool (*decode_yuv_batch_fn)(void* ctx, std::span<DeviceSurface> yuv_dsts, std::span<DecodeResult> yuv_results) noexcept,
        void* ctx,
        std::span<DecodeResult> out_results) noexcept;
};

} // namespace litejpeg::runtime_detail
