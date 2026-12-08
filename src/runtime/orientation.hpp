// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "litejpeg/executor.hpp"
#include "litejpeg/types.hpp"

#include <cstdint>

namespace litejpeg::kernels::common { struct BufferedKernels; }

namespace litejpeg::runtime_detail {

struct OrientationPlan {
    uint8_t orientation = 1;
    bool active = false;
    uint32_t full_src_w = 0;
    uint32_t full_src_h = 0;
    DecodeRegion dst_region{};
    DecodeRegion src_region{};
};

OrientationPlan make_orientation_plan(const ImageInfo& info, const DecodeOptions& opt, bool semi_planar) noexcept;

void apply_orientation(const HostSurface& src, const OrientationPlan& plan, HostSurface& dst,
                       IExecutor* exec = nullptr,
                       const kernels::common::BufferedKernels* kernels = nullptr) noexcept;

} // namespace litejpeg::runtime_detail
