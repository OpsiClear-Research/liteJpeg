#pragma once

#include "litejpeg/litejpeg.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <unordered_map>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace litejpeg::test_support {

class CountingGuardAllocator final : public litejpeg::IAllocator {
public:
    void* allocate(size_t bytes, size_t alignment) noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        ++total_allocs_;
        const uint64_t seq = total_allocs_;
        if ((fail_at_seq_ != 0 && seq == fail_at_seq_) ||
            (fail_from_seq_ != 0 && seq >= fail_from_seq_)) {
            return nullptr;
        }
        size_t eff_align = alignment < sizeof(void*) ? sizeof(void*) : alignment;
#if defined(_WIN32)
        void* p = _aligned_malloc(bytes, eff_align);
#else
        size_t padded = ((bytes + eff_align - 1) / eff_align) * eff_align;
        void* p = std::aligned_alloc(eff_align, padded);
#endif
        if (!p) return nullptr;
        if ((reinterpret_cast<uintptr_t>(p) & (eff_align - 1)) != 0) {
            std::cerr << "ALLOCATOR VIOLATION: unaligned pointer\n";
            std::abort();
        }
        live_[p] = AllocRec{bytes, alignment, seq};
        live_bytes_ += bytes;
        return p;
    }

    void deallocate(void* ptr, size_t bytes, size_t alignment) noexcept override {
        if (!ptr) return;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = live_.find(ptr);
        if (it == live_.end()) {
            std::cerr << "ALLOCATOR VIOLATION: double-free or unknown pointer " << ptr << "\n";
            std::abort();
        }
        if (it->second.bytes != bytes || it->second.alignment != alignment) {
            std::cerr << "ALLOCATOR VIOLATION: mismatched size/align on free!\n";
            std::abort();
        }
        live_bytes_ -= bytes;
        live_.erase(it);
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
    }

    void reset_fault_injection(uint64_t fail_at, uint64_t fail_from) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        total_allocs_ = 0;
        fail_at_seq_ = fail_at;
        fail_from_seq_ = fail_from;
    }

    size_t live_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return live_.size();
    }
    size_t live_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return live_bytes_;
    }
    uint64_t total_allocs() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return total_allocs_;
    }

private:
    struct AllocRec {
        size_t bytes = 0;
        size_t alignment = 0;
        uint64_t seq = 0;
    };

    mutable std::mutex mu_;
    std::unordered_map<void*, AllocRec> live_;
    size_t   live_bytes_ = 0;
    uint64_t total_allocs_ = 0;
    uint64_t fail_at_seq_ = 0;
    uint64_t fail_from_seq_ = 0;
};

} // namespace litejpeg::test_support
