// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#if defined(__APPLE__) && !defined(__STDC_WANT_LIB_EXT1__)
#define __STDC_WANT_LIB_EXT1__ 1
#endif

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__GLIBC__) && ((__GLIBC__ > 2) || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 25)) && \
    (defined(_DEFAULT_SOURCE) || defined(_GNU_SOURCE) || defined(_BSD_SOURCE))
#include <strings.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#if defined(_MSC_VER)
#include <Windows.h>
#else
#include <windows.h>
#endif
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define LJ_FORCE_INLINE __forceinline
#define LJ_NOINLINE __declspec(noinline)
#define LJ_RESTRICT __restrict
#elif defined(__clang__) || defined(__GNUC__)
#define LJ_FORCE_INLINE inline __attribute__((always_inline))
#define LJ_NOINLINE __attribute__((noinline))
#define LJ_RESTRICT __restrict__
#else
#define LJ_FORCE_INLINE inline
#define LJ_NOINLINE
#define LJ_RESTRICT
#endif

namespace litejpeg::detail {

LJ_FORCE_INLINE uint16_t load_u16_be(const uint8_t* p) noexcept {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | static_cast<uint16_t>(p[1]));
}

LJ_FORCE_INLINE uint64_t load_u64_unaligned(const uint8_t* p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

LJ_FORCE_INLINE uint64_t bswap64(uint64_t v) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    return _byteswap_uint64(v);
#elif defined(__clang__) || defined(__GNUC__)
    return __builtin_bswap64(v);
#else
    return ((v & 0x00000000000000FFULL) << 56) |
           ((v & 0x000000000000FF00ULL) << 40) |
           ((v & 0x0000000000FF0000ULL) << 24) |
           ((v & 0x00000000FF000000ULL) << 8)  |
           ((v & 0x000000FF00000000ULL) >> 8)  |
           ((v & 0x0000FF0000000000ULL) >> 24) |
           ((v & 0x00FF000000000000ULL) >> 40) |
           ((v & 0xFF00000000000000ULL) >> 56);
#endif
}

LJ_FORCE_INLINE uint64_t load_u64_be(const uint8_t* p) noexcept {
    uint64_t v = load_u64_unaligned(p);
    if constexpr (std::endian::native == std::endian::little) {
        return bswap64(v);
    } else {
        return v;
    }
}

LJ_FORCE_INLINE bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > UINT64_MAX - b) return false;
    out = a + b;
    return true;
}

LJ_FORCE_INLINE bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > UINT64_MAX / b) return false;
    out = a * b;
    return true;
}

LJ_FORCE_INLINE bool checked_add_size(size_t a, size_t b, size_t& out) noexcept {
    if (a > SIZE_MAX - b) return false;
    out = a + b;
    return true;
}

LJ_FORCE_INLINE bool checked_mul_size(size_t a, size_t b, size_t& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > SIZE_MAX / b) return false;
    out = a * b;
    return true;
}

LJ_FORCE_INLINE bool align_up_size(size_t value, size_t alignment, size_t& out) noexcept {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) return false;
    size_t mask = alignment - 1;
    if (value > SIZE_MAX - mask) return false;
    out = (value + mask) & ~mask;
    return true;
}

static inline void secure_zero_memory(void* ptr, size_t bytes) noexcept {
    if (!ptr || bytes == 0) return;
#if defined(_WIN32)
    SecureZeroMemory(ptr, bytes);
#elif defined(__APPLE__) && defined(__STDC_LIB_EXT1__)
    (void)memset_s(ptr, bytes, 0, bytes);
#elif defined(__GLIBC__) && ((__GLIBC__ > 2) || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 25)) && \
      (defined(_DEFAULT_SOURCE) || defined(_GNU_SOURCE) || defined(_BSD_SOURCE))
    explicit_bzero(ptr, bytes);
#elif defined(__clang__) || defined(__GNUC__)
    std::memset(ptr, 0, bytes);
    __asm__ __volatile__("" : : "r"(ptr) : "memory");
#else
    volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
    for (size_t i = 0; i < bytes; ++i) {
        p[i] = 0;
    }
#endif
}

LJ_FORCE_INLINE void cpu_pause() noexcept {
#if defined(_WIN32)
    YieldProcessor();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    (void)0;
#endif
}

LJ_FORCE_INLINE uint32_t ceil_div_u32(uint32_t num, uint32_t den) noexcept {
    return (num + den - 1u) / den;
}

LJ_FORCE_INLINE uint8_t clamp_u8(int32_t v) noexcept {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return static_cast<uint8_t>(v);
}

LJ_FORCE_INLINE int8_t clamp_i8(int32_t v) noexcept {
    if (v < -128) return -128;
    if (v > 127) return 127;
    return static_cast<int8_t>(v);
}

} // namespace litejpeg::detail
