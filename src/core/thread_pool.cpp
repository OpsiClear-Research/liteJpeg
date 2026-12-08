// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "litejpeg/executor.hpp"
#include "platform/compiler.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <new>
#include <thread>

namespace litejpeg {

namespace {

inline void compute_slice(uint32_t count, uint32_t active, uint32_t idx,
                          uint32_t& out_begin, uint32_t& out_end) noexcept {
    const uint32_t base = count / active;
    const uint32_t rem  = count % active;
    out_begin = idx * base + ((idx < rem) ? idx : rem);
    out_end   = out_begin + base + ((idx < rem) ? 1u : 0u);
}

} // namespace

#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable: 4324)
#endif
struct ThreadPoolExecutor::Impl {
    static_assert(kMaxThreads <= 0xFFFFu);
    static constexpr uint32_t kWorkerSpinIters = 256u;
    static constexpr uint32_t kMainSpinIters = 1024u;

    std::thread workers[kMaxThreads - 1u]{};
    uint32_t num_threads = 1u;
    std::atomic<bool> closed{false};

    alignas(64) TaskFn job_fn = nullptr;
    void* job_ctx = nullptr;
    uint32_t job_count = 0;
    uint32_t active_workers = 0;
    uint64_t next_gen = 0;
    std::atomic<bool> stop{false};

    // Packed as (generation << 16) | tickets_remaining.
    alignas(64) std::atomic<uint64_t> state{0};

    alignas(64) std::atomic<uint32_t> remaining{0};
    std::atomic<bool> main_sleeping{false};

    alignas(64) std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::atomic<uint32_t> sleeping_workers{0};

    alignas(64) std::atomic<bool> in_flight{false};

    void worker_loop(uint32_t self_idx) noexcept;
};
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

ThreadPoolExecutor::ThreadPoolExecutor(uint32_t num_threads) noexcept
    : impl_(new (std::nothrow) Impl()) {
    if (!impl_) return;
    uint32_t requested = num_threads;
    if (requested == 0) {
        requested = std::thread::hardware_concurrency();
    }
    if (requested < 1u) requested = 1u;
    if (requested > kMaxThreads) requested = kMaxThreads;

    uint32_t spawned = 0;
    for (uint32_t i = 1; i < requested; ++i) {
        try {
            impl_->workers[i - 1u] = std::thread(&Impl::worker_loop, impl_, i);
            ++spawned;
        } catch (...) {
            break;
        }
    }
    impl_->num_threads = 1u + spawned;
}

ThreadPoolExecutor::~ThreadPoolExecutor() noexcept {
    close();
    delete impl_;
    impl_ = nullptr;
}

uint32_t ThreadPoolExecutor::max_concurrency() const noexcept {
    return impl_ ? impl_->num_threads : 1u;
}

bool ThreadPoolExecutor::supports_concurrent_workers() const noexcept {
    return impl_ != nullptr && impl_->num_threads > 1u;
}

void ThreadPoolExecutor::close() noexcept {
    if (!impl_) return;
    if (impl_->closed.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->stop.store(true, std::memory_order_seq_cst);
    }
    impl_->cv_work.notify_all();

    for (uint32_t i = 0; i + 1u < impl_->num_threads; ++i) {
        if (impl_->workers[i].joinable()) {
            impl_->workers[i].join();
        }
    }
}

void ThreadPoolExecutor::Impl::worker_loop(uint32_t self_idx) noexcept {
    (void)self_idx;
    uint64_t seen_gen = 0;
    for (;;) {
        uint64_t s = state.load(std::memory_order_acquire);
        uint32_t spin = 0;
        while (((s >> 16) == seen_gen || (s & 0xFFFFu) == 0u) &&
               !stop.load(std::memory_order_acquire)) {
            if ((s >> 16) != seen_gen && (s & 0xFFFFu) == 0u) {
                seen_gen = s >> 16;
            }
            if (++spin > kWorkerSpinIters) {
                std::unique_lock<std::mutex> lk(mu);
                sleeping_workers.fetch_add(1u, std::memory_order_seq_cst);
                cv_work.wait(lk, [&]() noexcept {
                    const uint64_t cur = state.load(std::memory_order_acquire);
                    return ((cur >> 16) != seen_gen && (cur & 0xFFFFu) != 0u) ||
                           stop.load(std::memory_order_acquire);
                });
                sleeping_workers.fetch_sub(1u, std::memory_order_relaxed);
                s = state.load(std::memory_order_acquire);
                break;
            }
            detail::cpu_pause();
            s = state.load(std::memory_order_acquire);
        }
        if (stop.load(std::memory_order_acquire)) return;

        TaskFn fn = nullptr;
        void* ctx = nullptr;
        uint32_t begin = 0;
        uint32_t end = 0;
        uint32_t assigned_idx = 0;
        bool active_participant = false;

        while ((s >> 16) != seen_gen && (s & 0xFFFFu) != 0u) {
            if (state.compare_exchange_weak(s, s - 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
                const uint32_t ticket = static_cast<uint32_t>(s & 0xFFFFu);
                seen_gen = s >> 16;
                fn = job_fn;
                ctx = job_ctx;
                const uint32_t act = active_workers;
                assigned_idx = act - ticket;
                compute_slice(job_count, act, assigned_idx, begin, end);
                active_participant = true;
                break;
            }
        }
        if (!active_participant) {
            if (stop.load(std::memory_order_acquire)) return;
            if ((s >> 16) != seen_gen && (s & 0xFFFFu) == 0u) {
                seen_gen = s >> 16;
            }
            continue;
        }
        if (fn && begin < end) {
            fn(ctx, begin, end, assigned_idx);
        }
        if (remaining.fetch_sub(1u, std::memory_order_seq_cst) == 1u) {
            if (main_sleeping.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(mu);
                cv_done.notify_one();
            }
        }
    }
}

void ThreadPoolExecutor::parallel_for(uint32_t count, TaskFn fn, void* ctx) noexcept {
    if (!fn || count == 0) return;

    if (!impl_ || impl_->num_threads <= 1u || count <= 1u ||
        impl_->closed.load(std::memory_order_acquire)) {
        fn(ctx, 0, count, 0);
        return;
    }

    bool expected = false;
    if (!impl_->in_flight.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        fn(ctx, 0, count, 0);
        return;
    }

    if (impl_->stop.load(std::memory_order_acquire) || impl_->closed.load(std::memory_order_acquire)) {
        impl_->in_flight.store(false, std::memory_order_release);
        fn(ctx, 0, count, 0);
        return;
    }

    const uint32_t active = (count < impl_->num_threads) ? count : impl_->num_threads;
    impl_->job_fn         = fn;
    impl_->job_ctx        = ctx;
    impl_->job_count      = count;
    impl_->active_workers = active;
    impl_->remaining.store(active - 1u, std::memory_order_relaxed);
    ++impl_->next_gen;
    impl_->state.store((impl_->next_gen << 16) | static_cast<uint64_t>(active - 1u),
                       std::memory_order_seq_cst);

    if (impl_->sleeping_workers.load(std::memory_order_seq_cst) != 0u) {
        {
            std::lock_guard<std::mutex> lk(impl_->mu);
        }
        if (active == 2u) {
            impl_->cv_work.notify_one();
        } else {
            impl_->cv_work.notify_all();
        }
    }

    uint32_t begin0 = 0;
    uint32_t end0   = 0;
    compute_slice(count, active, 0, begin0, end0);
    if (begin0 < end0) {
        fn(ctx, begin0, end0, 0);
    }

    if (impl_->remaining.load(std::memory_order_acquire) != 0u) {
        for (uint32_t i = 0; i < Impl::kMainSpinIters; ++i) {
            detail::cpu_pause();
            if (impl_->remaining.load(std::memory_order_acquire) == 0u) break;
        }
        if (impl_->remaining.load(std::memory_order_acquire) != 0u) {
            std::unique_lock<std::mutex> lk(impl_->mu);
            impl_->main_sleeping.store(true, std::memory_order_seq_cst);
            impl_->cv_done.wait(lk, [&]() noexcept {
                return impl_->remaining.load(std::memory_order_seq_cst) == 0u;
            });
            impl_->main_sleeping.store(false, std::memory_order_relaxed);
        }
    }

    impl_->job_fn         = nullptr;
    impl_->job_ctx        = nullptr;
    impl_->job_count      = 0;
    impl_->active_workers = 0;
    impl_->in_flight.store(false, std::memory_order_release);
}

} // namespace litejpeg
