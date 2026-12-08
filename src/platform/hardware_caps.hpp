// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include <cstdint>

namespace litejpeg {

struct HardwareCaps {
    bool has_sse41       = false;
    bool has_avx2        = false;
    bool has_bmi1        = false;
    bool has_bmi2        = false;
    bool has_movbe       = false;
    bool has_popcnt      = false;
    bool has_avx512f     = false;
    bool has_avx512bw    = false;
    bool has_avx512vl    = false;
    bool has_avx512dq    = false;
    bool has_avx512vbmi  = false;
    bool has_avx512vbmi2 = false;
    bool has_neon        = false;
    bool has_sve2        = false;
    bool has_rvv         = false;
    bool has_wasm128     = false;

    uint32_t logical_cores  = 1;
    uint32_t l1d_bytes      = 32768;
    uint32_t l2_bytes       = 262144;
    uint32_t l3_bytes       = 8388608;
};

const HardwareCaps& probe_hardware_caps() noexcept;

} // namespace litejpeg
