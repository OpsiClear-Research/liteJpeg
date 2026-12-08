// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "litejpeg/export.h"

#include <cstddef>
#include <cstdint>

namespace litejpeg {

class IExecutor {
public:
    using TaskFn = void (*)(void* ctx, uint32_t begin, uint32_t end, uint32_t worker_idx) noexcept;

    virtual ~IExecutor() = default;
    virtual uint32_t max_concurrency() const noexcept = 0;
    virtual bool supports_concurrent_workers() const noexcept { return false; }
    virtual void parallel_for(uint32_t count, TaskFn fn, void* ctx) noexcept = 0;
    virtual void close() noexcept = 0;
};

// Default inline single-threaded executor (zero thread creation overhead).
class InlineExecutor final : public IExecutor {
public:
    uint32_t max_concurrency() const noexcept override { return 1; }
    void parallel_for(uint32_t count, TaskFn fn, void* ctx) noexcept override {
        if (fn && count > 0) {
            fn(ctx, 0, count, 0);
        }
    }
    void close() noexcept override {}
};

// Dependency-free reusable thread pool executor. Caller always participates as worker_idx == 0.
class ThreadPoolExecutor final : public IExecutor {
public:
    static constexpr uint32_t kMaxThreads = 64u;

    explicit LITEJPEG_API ThreadPoolExecutor(uint32_t num_threads = 0) noexcept;
    LITEJPEG_API ~ThreadPoolExecutor() noexcept override;

    ThreadPoolExecutor(const ThreadPoolExecutor&) = delete;
    ThreadPoolExecutor& operator=(const ThreadPoolExecutor&) = delete;

    LITEJPEG_API uint32_t max_concurrency() const noexcept override;
    LITEJPEG_API bool supports_concurrent_workers() const noexcept override;
    LITEJPEG_API void parallel_for(uint32_t count, TaskFn fn, void* ctx) noexcept override;
    LITEJPEG_API void close() noexcept override;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

LITEJPEG_API IExecutor* inline_executor() noexcept;

} // namespace litejpeg
