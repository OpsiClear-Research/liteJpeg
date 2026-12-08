// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "litejpeg/export.h"

#include <cstddef>

namespace litejpeg {

class IAllocator {
public:
    virtual ~IAllocator() = default;
    virtual void* allocate(size_t bytes, size_t alignment) noexcept = 0;
    virtual void  deallocate(void* ptr, size_t bytes, size_t alignment) noexcept = 0;
};

LITEJPEG_API IAllocator* default_allocator() noexcept;

} // namespace litejpeg
