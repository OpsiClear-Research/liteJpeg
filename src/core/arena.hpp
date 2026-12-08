// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "litejpeg/allocator.hpp"
#include "litejpeg/types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace litejpeg {

// Non-moving slab arena with explicit lease semantics.
// Never relocates existing slabs while a lease is held, ensuring span/pointer stability.
class LeasedArena {
public:
    LeasedArena(IAllocator* alloc, MemoryPolicy policy) noexcept;
    ~LeasedArena() noexcept;

    LeasedArena(const LeasedArena&) = delete;
    LeasedArena& operator=(const LeasedArena&) = delete;
    LeasedArena(LeasedArena&& other) noexcept;
    LeasedArena& operator=(LeasedArena&& other) noexcept;

    // Bind an external fixed scratch buffer for a single decode (zero allocator calls).
    bool begin_external_lease(std::span<uint8_t> external_scratch) noexcept;

    // Begin an arena-backed lease using the configured allocator & MemoryPolicy.
    bool begin_managed_lease(size_t hard_limit_bytes) noexcept;

    // Allocate aligned storage from the current active lease. Returns nullptr on OOM / InsufficientScratch.
    void* alloc(size_t bytes, size_t alignment = 64) noexcept;

    template <typename T>
    T* alloc_array(size_t count, size_t alignment = alignof(T)) noexcept {
        if (count == 0) return nullptr;
        if (count > (static_cast<size_t>(-1) / sizeof(T))) return nullptr;
        size_t eff_align = alignment < 64 ? 64 : alignment;
        return static_cast<T*>(alloc(count * sizeof(T), eff_align));
    }

    void end_lease() noexcept;
    void reclaim() noexcept;

    struct Checkpoint {
        bool   valid         = false;
        size_t ext_used      = 0;
        size_t in_use_bytes  = 0;
        void*  retained_head = nullptr;
        void*  burst_head    = nullptr;
    };
    Checkpoint save_checkpoint() noexcept;
    void       restore_checkpoint(const Checkpoint& cp) noexcept;

    void set_policy(MemoryPolicy policy) noexcept { policy_ = policy; }
    void set_reserved_retain_bytes(size_t bytes) noexcept { reserved_retain_bytes_ = bytes; }
    MemoryPolicy policy() const noexcept { return policy_; }
    MemoryFootprint footprint() const noexcept;

    bool is_external_lease() const noexcept { return external_mode_; }
    bool lease_active() const noexcept { return active_lease_; }

private:
    struct Slab {
        uint8_t* base = nullptr;
        size_t   capacity = 0;
        size_t   alignment = 64;
        size_t   used = 0;
        size_t   checkpoint_used = 0;
        Slab*    next = nullptr;
        bool     is_burst = false;
    };

    Slab* allocate_slab(size_t min_bytes, size_t alignment, bool is_burst) noexcept;
    void  free_slab(Slab* slab) noexcept;

    IAllocator*  alloc_ = nullptr;
    MemoryPolicy policy_{};
    size_t       lease_hard_limit_ = 0;

    Slab* retained_head_ = nullptr;
    Slab* burst_head_    = nullptr;

    uint8_t* ext_base_   = nullptr;
    size_t   ext_cap_    = 0;
    size_t   ext_used_   = 0;

    bool active_lease_   = false;
    bool external_mode_  = false;

    size_t in_use_bytes_   = 0;
    size_t retained_bytes_ = 0;
    size_t peak_bytes_     = 0;
    size_t reserved_retain_bytes_ = 0;
};

class ArenaLeaseGuard {
public:
    explicit ArenaLeaseGuard(LeasedArena& arena) noexcept : arena_(&arena) {}
    ~ArenaLeaseGuard() noexcept {
        if (arena_ && arena_->lease_active()) {
            arena_->end_lease();
        }
    }
    ArenaLeaseGuard(const ArenaLeaseGuard&) = delete;
    ArenaLeaseGuard& operator=(const ArenaLeaseGuard&) = delete;

    void dismiss() noexcept { arena_ = nullptr; }

private:
    LeasedArena* arena_;
};

} // namespace litejpeg
