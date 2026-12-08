// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "litejpeg/executor.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#endif

namespace litejpeg::detail {

// Copy contiguous bytes using non-temporal stores on x86-64 when requested and profitable.
// Callers using NT stores must invoke _mm_sfence() before publishing across threads (done in copy_rows_streaming).
inline void copy_bytes_streaming(uint8_t* dst, const uint8_t* src, size_t bytes, bool use_nt) noexcept {
#if defined(_M_X64) || defined(__x86_64__)
    if (use_nt && bytes >= 256u) {
        size_t i = 0;
#if defined(__AVX2__)
        const size_t head = (32u - (reinterpret_cast<uintptr_t>(dst) & 31u)) & 31u;
        if (head) {
            std::memcpy(dst, src, head);
            i += head;
        }
        for (; i + 128u <= bytes; i += 128u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32u), v1);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64u), v2);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96u), v3);
        }
        for (; i + 32u <= bytes; i += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v);
        }
#else
        const size_t head = (16u - (reinterpret_cast<uintptr_t>(dst) & 15u)) & 15u;
        if (head) {
            std::memcpy(dst, src, head);
            i += head;
        }
        for (; i + 64u <= bytes; i += 64u) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16u));
            const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 32u));
            const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 48u));
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i), v0);
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + 16u), v1);
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + 32u), v2);
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + 48u), v3);
        }
        for (; i + 16u <= bytes; i += 16u) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i), v);
        }
#endif
        if (i < bytes) {
            std::memcpy(dst + i, src + i, bytes - i);
        }
        return;
    }
#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(__clang__)
    if (use_nt && bytes >= 256u) {
        size_t i = 0;
        const size_t head = (16u - (reinterpret_cast<uintptr_t>(dst) & 15u)) & 15u;
        if (head) {
            std::memcpy(dst, src, head);
            i += head;
        }
        auto nt_u64 = [](uint64_t* p, const uint8_t* s) noexcept {
            uint64_t v = 0;
            std::memcpy(&v, s, sizeof(v));
            __builtin_nontemporal_store(v, p);
        };
        for (; i + 64u <= bytes; i += 64u) {
            auto* out = reinterpret_cast<uint64_t*>(dst + i);
            for (size_t k = 0; k < 8u; ++k) nt_u64(out + k, src + i + k * 8u);
        }
        for (; i + 16u <= bytes; i += 16u) {
            auto* out = reinterpret_cast<uint64_t*>(dst + i);
            nt_u64(out + 0u, src + i);
            nt_u64(out + 1u, src + i + 8u);
        }
        if (i < bytes) {
            std::memcpy(dst + i, src + i, bytes - i);
        }
        return;
    }
#else
    (void)use_nt;
#endif
    std::memcpy(dst, src, bytes);
}

inline void copy_rows_streaming(uint8_t* dst, size_t dst_stride, const uint8_t* src, size_t src_stride,
                                size_t row_bytes, size_t height, bool use_nt) noexcept {
    if (!row_bytes || !height) return;
    const bool contiguous = dst_stride == row_bytes && src_stride == row_bytes;
    const bool nt_active = use_nt && (contiguous ? (row_bytes * height >= 256u) : (row_bytes >= 256u));
    if (contiguous) {
        copy_bytes_streaming(dst, src, row_bytes * height, nt_active);
    } else {
        for (size_t y = 0; y < height; ++y) {
            copy_bytes_streaming(dst + y * dst_stride, src + y * src_stride, row_bytes, nt_active);
        }
    }
#if defined(_M_X64) || defined(__x86_64__)
    if (nt_active) _mm_sfence();
#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(__clang__)
    if (nt_active) __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
}

template<class Fn>
inline void parallel_copy_items(IExecutor* exec, size_t count, size_t total_bytes, Fn&& fn) noexcept {
    if (count == 0) return;
    if (exec && count > 1u && total_bytes >= (4ULL << 20)) {
        const uint32_t workers = static_cast<uint32_t>(std::min<size_t>({count, exec->max_concurrency(), 8u}));
        if (workers > 1u && exec->supports_concurrent_workers()) {
            struct Ctx {
                Fn& body;
                size_t total;
                uint32_t workers;
            } ctx{fn, count, workers};
            exec->parallel_for(workers, [](void* p, uint32_t begin, uint32_t end, uint32_t) noexcept {
                const auto& c = *static_cast<const Ctx*>(p);
                const size_t first = (static_cast<size_t>(begin) * c.total) / c.workers;
                const size_t last = (static_cast<size_t>(end) * c.total) / c.workers;
                c.body(first, last);
            }, &ctx);
            return;
        }
    }
    fn(size_t{0}, count);
}

} // namespace litejpeg::detail
