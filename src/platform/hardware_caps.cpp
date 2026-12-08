// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "platform/hardware_caps.hpp"

#include <thread>

#if defined(_M_X64) || defined(__x86_64__)
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__clang__) || defined(__GNUC__)
#include <cpuid.h>
#endif
#elif defined(__linux__) && (defined(__aarch64__) || defined(__riscv))
#include <sys/auxv.h>
#endif

namespace litejpeg {

namespace {

#if defined(_M_X64) || defined(__x86_64__)
inline void cpuid_ex(uint32_t leaf, uint32_t subleaf, uint32_t regs[4]) noexcept {
#if defined(_MSC_VER)
    int tmp[4]{};
    __cpuidex(tmp, static_cast<int>(leaf), static_cast<int>(subleaf));
    regs[0] = static_cast<uint32_t>(tmp[0]);
    regs[1] = static_cast<uint32_t>(tmp[1]);
    regs[2] = static_cast<uint32_t>(tmp[2]);
    regs[3] = static_cast<uint32_t>(tmp[3]);
#else
    __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
}

inline uint64_t read_xcr0() noexcept {
#if defined(_MSC_VER)
    return _xgetbv(0);
#elif defined(__clang__) || defined(__GNUC__)
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#else
    return 0;
#endif
}
#endif

HardwareCaps detect_caps_once() noexcept {
    HardwareCaps caps{};
    uint32_t hw = std::thread::hardware_concurrency();
    caps.logical_cores = hw > 0 ? hw : 1u;

#if defined(_M_X64) || defined(__x86_64__)
    uint32_t r0[4]{};
    cpuid_ex(0, 0, r0);
    uint32_t max_leaf = r0[0];
    if (max_leaf >= 1) {
        uint32_t r1[4]{};
        cpuid_ex(1, 0, r1);
        caps.has_sse41 = (r1[2] & (1u << 19)) != 0;
        caps.has_movbe = (r1[2] & (1u << 22)) != 0;
        caps.has_popcnt = (r1[2] & (1u << 23)) != 0;
        const bool has_osxsave = (r1[2] & (1u << 27)) != 0;
        const bool has_avx     = (r1[2] & (1u << 28)) != 0;

        if (has_osxsave && max_leaf >= 7) {
            uint64_t xcr0 = read_xcr0();
            const bool os_ymm = (xcr0 & 0x6ULL) == 0x6ULL;
            const bool os_zmm = (xcr0 & 0xE6ULL) == 0xE6ULL;

            uint32_t r7[4]{};
            cpuid_ex(7, 0, r7);
            if (has_avx && os_ymm) {
                caps.has_avx2 = (r7[1] & (1u << 5)) != 0;
            }
            caps.has_bmi1 = (r7[1] & (1u << 3)) != 0;
            caps.has_bmi2 = (r7[1] & (1u << 8)) != 0;

            if (os_zmm) {
                caps.has_avx512f     = (r7[1] & (1u << 16)) != 0;
                caps.has_avx512dq    = (r7[1] & (1u << 17)) != 0;
                caps.has_avx512bw    = (r7[1] & (1u << 30)) != 0;
                caps.has_avx512vl    = (r7[1] & (1u << 31)) != 0;
                caps.has_avx512vbmi  = (r7[2] & (1u << 1))  != 0;
                caps.has_avx512vbmi2 = (r7[2] & (1u << 6))  != 0;
            }
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    caps.has_neon = true;
#if defined(__ARM_FEATURE_SVE2)
    caps.has_sve2 = true;
#elif defined(__linux__) && defined(LITEJPEG_HAS_ARM_SVE2)
    constexpr unsigned long kHwcapSve = 1UL << 22;
    constexpr unsigned long kHwcap2Sve2 = 1UL << 1;
    const unsigned long hwcap = getauxval(AT_HWCAP);
    const unsigned long hwcap2 = getauxval(AT_HWCAP2);
    caps.has_sve2 = ((hwcap & kHwcapSve) != 0) && ((hwcap2 & kHwcap2Sve2) != 0);
#endif
#elif defined(__riscv)
#if defined(__riscv_vector)
    caps.has_rvv = true;
#elif defined(__linux__) && defined(LITEJPEG_HAS_RISCV_RVV)
    constexpr unsigned long kHwcapV = 1UL << ('V' - 'A');
    caps.has_rvv = (getauxval(AT_HWCAP) & kHwcapV) != 0;
#endif
#elif defined(__wasm_simd128__)
    caps.has_wasm128 = true;
#endif
    return caps;
}

} // namespace

const HardwareCaps& probe_hardware_caps() noexcept {
    static const HardwareCaps caps = detect_caps_once();
    return caps;
}

} // namespace litejpeg
