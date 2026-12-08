// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "core/arena.hpp"
#include "litejpeg/allocator.hpp"
#include "litejpeg/executor.hpp"
#include "platform/compiler.hpp"

#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace litejpeg {

namespace {

class SystemAllocator final : public IAllocator {
public:
    void* allocate(size_t bytes, size_t alignment) noexcept override {
        if (bytes == 0) return nullptr;
        size_t eff_align = alignment < sizeof(void*) ? sizeof(void*) : alignment;
        if ((eff_align & (eff_align - 1)) != 0) return nullptr;
#if defined(_WIN32)
        return _aligned_malloc(bytes, eff_align);
#else
        size_t padded = 0;
        if (!detail::align_up_size(bytes, eff_align, padded)) return nullptr;
        return std::aligned_alloc(eff_align, padded);
#endif
    }

    void deallocate(void* ptr, size_t /*bytes*/, size_t /*alignment*/) noexcept override {
        if (!ptr) return;
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
    }
};

} // namespace

IAllocator* default_allocator() noexcept {
    static SystemAllocator instance;
    return &instance;
}

IExecutor* inline_executor() noexcept {
    static InlineExecutor instance;
    return &instance;
}

LeasedArena::LeasedArena(IAllocator* alloc, MemoryPolicy policy) noexcept
    : alloc_(alloc ? alloc : default_allocator()), policy_(policy) {}

LeasedArena::~LeasedArena() noexcept {
    end_lease();
    reclaim();
}

LeasedArena::LeasedArena(LeasedArena&& other) noexcept
    : alloc_(other.alloc_),
      policy_(other.policy_),
      lease_hard_limit_(other.lease_hard_limit_),
      retained_head_(other.retained_head_),
      burst_head_(other.burst_head_),
      ext_base_(other.ext_base_),
      ext_cap_(other.ext_cap_),
      ext_used_(other.ext_used_),
      active_lease_(other.active_lease_),
      external_mode_(other.external_mode_),
      in_use_bytes_(other.in_use_bytes_),
      retained_bytes_(other.retained_bytes_),
      peak_bytes_(other.peak_bytes_),
      reserved_retain_bytes_(other.reserved_retain_bytes_) {
    other.lease_hard_limit_ = 0;
    other.retained_head_ = nullptr;
    other.burst_head_ = nullptr;
    other.ext_base_ = nullptr;
    other.ext_cap_ = 0;
    other.ext_used_ = 0;
    other.active_lease_ = false;
    other.external_mode_ = false;
    other.in_use_bytes_ = 0;
    other.retained_bytes_ = 0;
    other.peak_bytes_ = 0;
    other.reserved_retain_bytes_ = 0;
}

LeasedArena& LeasedArena::operator=(LeasedArena&& other) noexcept {
    if (this == &other) return *this;
    end_lease();
    reclaim();
    alloc_ = other.alloc_;
    policy_ = other.policy_;
    lease_hard_limit_ = other.lease_hard_limit_;
    retained_head_ = other.retained_head_;
    burst_head_ = other.burst_head_;
    ext_base_ = other.ext_base_;
    ext_cap_ = other.ext_cap_;
    ext_used_ = other.ext_used_;
    active_lease_ = other.active_lease_;
    external_mode_ = other.external_mode_;
    in_use_bytes_ = other.in_use_bytes_;
    retained_bytes_ = other.retained_bytes_;
    peak_bytes_ = other.peak_bytes_;
    reserved_retain_bytes_ = other.reserved_retain_bytes_;
    other.lease_hard_limit_ = 0;
    other.retained_head_ = nullptr;
    other.burst_head_ = nullptr;
    other.ext_base_ = nullptr;
    other.ext_cap_ = 0;
    other.ext_used_ = 0;
    other.active_lease_ = false;
    other.external_mode_ = false;
    other.in_use_bytes_ = 0;
    other.retained_bytes_ = 0;
    other.peak_bytes_ = 0;
    other.reserved_retain_bytes_ = 0;
    return *this;
}

bool LeasedArena::begin_external_lease(std::span<uint8_t> external_scratch) noexcept {
    if (active_lease_) return false;
    ext_base_      = external_scratch.data();
    ext_cap_       = external_scratch.size();
    ext_used_      = 0;
    external_mode_ = true;
    active_lease_  = true;
    lease_hard_limit_ = external_scratch.size();
    return true;
}

bool LeasedArena::begin_managed_lease(size_t hard_limit_bytes) noexcept {
    if (active_lease_) return false;
    external_mode_ = false;
    active_lease_  = true;
    lease_hard_limit_ = hard_limit_bytes;
    in_use_bytes_  = 0;
    for (Slab* s = retained_head_; s; s = s->next) {
        s->used = 0;
    }
    return true;
}

LeasedArena::Slab* LeasedArena::allocate_slab(size_t min_bytes, size_t alignment, bool is_burst) noexcept {
    if (!alloc_) return nullptr;
    size_t slab_hdr_align = 64;
    void* mem = alloc_->allocate(min_bytes, alignment < slab_hdr_align ? slab_hdr_align : alignment);
    if (!mem) return nullptr;

    // Note: allocate Slab metadata separately via alloc_ so every byte is tracked through IAllocator.
    Slab* slab = static_cast<Slab*>(alloc_->allocate(sizeof(Slab), alignof(Slab)));
    if (!slab) {
        alloc_->deallocate(mem, min_bytes, alignment < slab_hdr_align ? slab_hdr_align : alignment);
        return nullptr;
    }
    slab->base      = static_cast<uint8_t*>(mem);
    slab->capacity  = min_bytes;
    slab->alignment = alignment < slab_hdr_align ? slab_hdr_align : alignment;
    slab->used      = 0;
    slab->next      = nullptr;
    slab->is_burst  = is_burst;
    return slab;
}

void LeasedArena::free_slab(Slab* slab) noexcept {
    if (!slab || !alloc_) return;
    if (slab->base) {
        if (policy_.zero_on_reclaim) {
            detail::secure_zero_memory(slab->base, slab->capacity);
        }
        alloc_->deallocate(slab->base, slab->capacity, slab->alignment);
    }
    alloc_->deallocate(slab, sizeof(Slab), alignof(Slab));
}

void* LeasedArena::alloc(size_t bytes, size_t alignment) noexcept {
    if (!active_lease_ || bytes == 0) return nullptr;
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) return nullptr;
    size_t eff_align = alignment < 64 ? 64 : alignment;

    if (external_mode_) {
        if (!ext_base_) return nullptr;
        uintptr_t cur = reinterpret_cast<uintptr_t>(ext_base_ + ext_used_);
        uintptr_t mask = static_cast<uintptr_t>(eff_align - 1);
        if (cur > UINTPTR_MAX - mask) return nullptr;
        uintptr_t aligned = (cur + mask) & ~mask;
        size_t pad = static_cast<size_t>(aligned - cur);
        size_t needed = 0;
        if (!detail::checked_add_size(pad, bytes, needed)) return nullptr;
        size_t next_used = 0;
        if (!detail::checked_add_size(ext_used_, needed, next_used)) return nullptr;
        if (next_used > ext_cap_) return nullptr;
        ext_used_ = next_used;
        return reinterpret_cast<void*>(aligned);
    }

    // Managed lease: check hard limit first (both lease_hard_limit_ and policy_.hard_limit_bytes)
    size_t effective_limit = policy_.hard_limit_bytes;
    if (lease_hard_limit_ > 0 && lease_hard_limit_ < effective_limit) {
        effective_limit = lease_hard_limit_;
    }

    // Try existing retained slabs first
    for (Slab* s = retained_head_; s; s = s->next) {
        uintptr_t cur = reinterpret_cast<uintptr_t>(s->base + s->used);
        uintptr_t mask = static_cast<uintptr_t>(eff_align - 1);
        uintptr_t aligned = (cur + mask) & ~mask;
        size_t pad = static_cast<size_t>(aligned - cur);
        size_t needed = 0;
        if (detail::checked_add_size(pad, bytes, needed) &&
            s->used <= s->capacity &&
            needed <= (s->capacity - s->used)) {
            size_t next_in_use = 0;
            if (!detail::checked_add_size(in_use_bytes_, needed, next_in_use)) return nullptr;
            if (effective_limit > 0 && next_in_use > effective_limit) return nullptr;
            s->used += needed;
            in_use_bytes_ = next_in_use;
            if (in_use_bytes_ > peak_bytes_) peak_bytes_ = in_use_bytes_;
            return reinterpret_cast<void*>(aligned);
        }
    }

    // Try existing burst slabs
    for (Slab* s = burst_head_; s; s = s->next) {
        uintptr_t cur = reinterpret_cast<uintptr_t>(s->base + s->used);
        uintptr_t mask = static_cast<uintptr_t>(eff_align - 1);
        uintptr_t aligned = (cur + mask) & ~mask;
        size_t pad = static_cast<size_t>(aligned - cur);
        size_t needed = 0;
        if (detail::checked_add_size(pad, bytes, needed) &&
            s->used <= s->capacity &&
            needed <= (s->capacity - s->used)) {
            size_t next_in_use = 0;
            if (!detail::checked_add_size(in_use_bytes_, needed, next_in_use)) return nullptr;
            if (effective_limit > 0 && next_in_use > effective_limit) return nullptr;
            s->used += needed;
            in_use_bytes_ = next_in_use;
            if (in_use_bytes_ > peak_bytes_) peak_bytes_ = in_use_bytes_;
            return reinterpret_cast<void*>(aligned);
        }
    }

    // Need a new slab. Check hard limit against in_use_bytes_ + bytes + alignment overhead.
    size_t req_with_align = bytes;
    if (eff_align > 64) {
        if (!detail::checked_add_size(bytes, eff_align, req_with_align)) return nullptr;
    }
    size_t next_in_use = 0;
    if (!detail::checked_add_size(in_use_bytes_, req_with_align, next_in_use)) return nullptr;
    if (effective_limit > 0 && next_in_use > effective_limit) return nullptr;

    // Decide whether new slab belongs to steady retained pool or transient burst pool.
    constexpr size_t kMinRetainSlabBytes = 256ULL * 1024ULL;
    size_t max_retain_target = (policy_.soft_retain_bytes > reserved_retain_bytes_)
        ? (policy_.soft_retain_bytes - reserved_retain_bytes_) : 0;
    if (effective_limit > 0 && effective_limit < max_retain_target) {
        max_retain_target = effective_limit;
    }
    bool can_retain = (retained_bytes_ < max_retain_target);
    size_t retain_headroom = can_retain ? (max_retain_target - retained_bytes_) : 0;

    bool make_burst = true;
    size_t slab_cap = req_with_align;
    if (can_retain && req_with_align <= retain_headroom) {
        make_burst = false;
        slab_cap = req_with_align < kMinRetainSlabBytes ? kMinRetainSlabBytes : req_with_align;
        if (slab_cap > retain_headroom) {
            slab_cap = req_with_align;
        }
        if (effective_limit > 0) {
            const size_t eff_rem = (effective_limit > in_use_bytes_) ? (effective_limit - in_use_bytes_) : 0;
            if (slab_cap > eff_rem) {
                slab_cap = req_with_align;
            }
        }
    }

    Slab* new_slab = allocate_slab(slab_cap, eff_align, make_burst);
    if (!new_slab) return nullptr;

    if (make_burst) {
        new_slab->next = burst_head_;
        burst_head_ = new_slab;
    } else {
        new_slab->next = retained_head_;
        retained_head_ = new_slab;
        retained_bytes_ += slab_cap;
    }

    uintptr_t cur = reinterpret_cast<uintptr_t>(new_slab->base);
    uintptr_t mask = static_cast<uintptr_t>(eff_align - 1);
    uintptr_t aligned = (cur + mask) & ~mask;
    size_t pad = static_cast<size_t>(aligned - cur);
    size_t used = pad + bytes;
    new_slab->used = used;

    in_use_bytes_ += used;
    if (in_use_bytes_ > peak_bytes_) peak_bytes_ = in_use_bytes_;
    size_t total_owned = retained_bytes_;
    for (Slab* b = burst_head_; b; b = b->next) total_owned += b->capacity;
    if (total_owned > peak_bytes_) peak_bytes_ = total_owned;

    return reinterpret_cast<void*>(aligned);
}

void LeasedArena::end_lease() noexcept {
    if (!active_lease_) return;

    if (!external_mode_) {
        // Immediately free all burst slabs so oversized bursts don't linger!
        Slab* b = burst_head_;
        burst_head_ = nullptr;
        while (b) {
            Slab* next = b->next;
            free_slab(b);
            b = next;
        }

        // Trim excess retained slabs if policy_.soft_retain_bytes shrunk
        while (retained_head_ && retained_bytes_ > policy_.soft_retain_bytes) {
            Slab* victim = retained_head_;
            retained_head_ = victim->next;
            retained_bytes_ -= victim->capacity;
            free_slab(victim);
        }

        for (Slab* s = retained_head_; s; s = s->next) {
            if (policy_.zero_on_reclaim && s->used > 0) {
                detail::secure_zero_memory(s->base, s->used);
            }
            s->used = 0;
        }
    } else {
        if (policy_.zero_on_reclaim && ext_base_ && ext_used_ > 0) {
            detail::secure_zero_memory(ext_base_, ext_used_);
        }
        ext_base_ = nullptr;
        ext_cap_  = 0;
        ext_used_ = 0;
    }

    in_use_bytes_  = 0;
    external_mode_ = false;
    active_lease_  = false;
}

void LeasedArena::reclaim() noexcept {
    // Only reclaim slabs not currently under an active lease; if active lease exists, end_lease first.
    if (active_lease_) {
        end_lease();
    }
    Slab* r = retained_head_;
    retained_head_ = nullptr;
    retained_bytes_ = 0;
    while (r) {
        Slab* next = r->next;
        free_slab(r);
        r = next;
    }
    Slab* b = burst_head_;
    burst_head_ = nullptr;
    while (b) {
        Slab* next = b->next;
        free_slab(b);
        b = next;
    }
}

LeasedArena::Checkpoint LeasedArena::save_checkpoint() noexcept {
    if (!active_lease_) return Checkpoint{};
    if (external_mode_) {
        return Checkpoint{true, ext_used_, 0, nullptr, nullptr};
    }
    for (Slab* s = retained_head_; s; s = s->next) {
        s->checkpoint_used = s->used;
    }
    for (Slab* s = burst_head_; s; s = s->next) {
        s->checkpoint_used = s->used;
    }
    return Checkpoint{true, 0, in_use_bytes_, retained_head_, burst_head_};
}

void LeasedArena::restore_checkpoint(const Checkpoint& cp) noexcept {
    if (!active_lease_ || !cp.valid) return;
    if (external_mode_) {
        if (policy_.zero_on_reclaim && ext_base_ && ext_used_ > cp.ext_used) {
            detail::secure_zero_memory(ext_base_ + cp.ext_used, ext_used_ - cp.ext_used);
        }
        ext_used_ = cp.ext_used;
        return;
    }
    while (burst_head_ && burst_head_ != cp.burst_head) {
        Slab* victim = burst_head_;
        burst_head_ = victim->next;
        free_slab(victim);
    }
    while (retained_head_ && retained_head_ != cp.retained_head) {
        Slab* victim = retained_head_;
        retained_head_ = victim->next;
        retained_bytes_ -= victim->capacity;
        free_slab(victim);
    }
    for (Slab* s = retained_head_; s; s = s->next) {
        if (policy_.zero_on_reclaim && s->used > s->checkpoint_used) {
            detail::secure_zero_memory(s->base + s->checkpoint_used, s->used - s->checkpoint_used);
        }
        s->used = s->checkpoint_used;
    }
    for (Slab* s = burst_head_; s; s = s->next) {
        if (policy_.zero_on_reclaim && s->used > s->checkpoint_used) {
            detail::secure_zero_memory(s->base + s->checkpoint_used, s->used - s->checkpoint_used);
        }
        s->used = s->checkpoint_used;
    }
    in_use_bytes_ = cp.in_use_bytes;
}

MemoryFootprint LeasedArena::footprint() const noexcept {
    MemoryFootprint fp{};
    fp.owned_in_use_bytes   = in_use_bytes_;
    fp.owned_retained_bytes = retained_bytes_;
    for (const Slab* b = burst_head_; b; b = b->next) {
        fp.owned_retained_bytes += b->capacity;
    }
    fp.peak_owned_bytes     = peak_bytes_;
    return fp;
}

} // namespace litejpeg
