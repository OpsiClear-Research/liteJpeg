// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "platform/compiler.hpp"
#include "platform/dynlib.hpp"

#if (defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__)) && !defined(_M_ARM64) && !defined(_M_ARM64EC)) || \
    (defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__)) && !defined(__ILP32__) && __has_include(<dlfcn.h>))
#define LITEJPEG_CUDA_DYNAMIC 1
#endif

namespace litejpeg::detail::cuda {

#if defined(_WIN32)
inline constexpr char driver_name[] = "nvcuda.dll";
#elif defined(__linux__)
inline constexpr char driver_name[] = "libcuda.so.1";
#endif

using Address = unsigned long long; // CUdeviceptr_v2 on Win64 and Linux LP64.

class CudaPointerApi {
public:
    bool open() noexcept {
#ifdef LITEJPEG_CUDA_DYNAMIC
        pointer_attributes = nullptr;
        return library_.open(driver_name) && library_.bind(pointer_attributes, "cuPointerGetAttributes");
#else
        return false;
#endif
    }

    bool is_pinned_range(const void* ptr, size_t bytes) const noexcept {
        const auto address = reinterpret_cast<uintptr_t>(ptr);
        if (!pointer_attributes || !address || !bytes || bytes - 1 > UINTPTR_MAX - address) return false;
        unsigned type = 0;
        if (pointer_attr(&type, memory_type, address) || type != host_memory) return false;
        Address base = 0;
        size_t capacity = 0;
        if (!pointer_attr(&base, range_start, address) && !pointer_attr(&capacity, range_size, address) &&
            contains(base, capacity, address, bytes)) return true;

        // Registered host and device addresses can differ. Compare the endpoint allocation IDs.
        unsigned long long first = 0, last = 0;
        return !pointer_attr(&first, buffer_id, address) && !pointer_attr(&last, buffer_id, address + (bytes - 1)) &&
               first != 0 && first == last;
    }

    bool same_pinned_range(const void* first, const void* last, size_t last_bytes) const noexcept {
        const auto begin = reinterpret_cast<uintptr_t>(first);
        const auto end = reinterpret_cast<uintptr_t>(last);
        size_t bytes = 0;
        return end >= begin && last_bytes && checked_add_size(end - begin, last_bytes, bytes) &&
               is_pinned_range(first, bytes);
    }

protected:
    // CUpointer_attribute and CUmemorytype values from the CUDA driver ABI.
    enum : int { memory_type = 2, buffer_id = 7, device_ordinal = 9, range_start = 11, range_size = 12 };
    enum : unsigned { host_memory = 1, device_memory = 2 };
    DynLib library_;
    int (*pointer_attributes)(unsigned, int*, void**, Address) = nullptr;

    // The plural query also classifies ordinary pageable host addresses successfully.
    int pointer_attr(void* value, int attribute, Address address) const noexcept {
        return pointer_attributes(1u, &attribute, &value, address);
    }

    static bool contains(Address base, size_t capacity, Address address, size_t bytes) noexcept {
        return address >= base && address - base <= capacity && bytes <= capacity - (address - base);
    }
};

#ifdef LITEJPEG_CUDA_DYNAMIC
inline bool rectangle_bounds(size_t pitch, size_t row, size_t height, size_t& bytes) noexcept {
    return row && height && pitch >= row && checked_mul_size(height - 1, pitch, bytes) &&
           checked_add_size(bytes, row, bytes);
}

// A zero surface pitch requests tightly packed planes. Widths and pitches use the 32-bit surface ABI.
inline size_t planar_chroma_pitch(uint32_t y_pitch, uint32_t chroma_width, uint32_t width) noexcept {
    return y_pitch ? (size_t(y_pitch) * chroma_width + width - 1u) / width : chroma_width;
}

using Handle = void*;
struct Copy2D {
    size_t src_x, src_y;
    int src_type;
    const void* src_host;
    Address src_device;
    Handle src_array;
    size_t src_pitch;
    size_t dst_x, dst_y;
    int dst_type;
    void* dst_host;
    Address dst_device;
    Handle dst_array;
    size_t dst_pitch, width, height;
};
static_assert(sizeof(int) == 4 && sizeof(size_t) == 8 && sizeof(Address) == 8);
static_assert(sizeof(Copy2D) == 128 && alignof(Copy2D) == 8 && offsetof(Copy2D, src_device) == 32 &&
              offsetof(Copy2D, dst_type) == 72 && offsetof(Copy2D, dst_host) == 80 &&
              offsetof(Copy2D, width) == 112);

class Driver : public CudaPointerApi {
public:
    // All supported targets have a single native 64-bit calling convention.
#define LJ_CUDA_FUNCTIONS(X) \
    X(init, cuInit, (unsigned)) \
    X(version, cuDriverGetVersion, (int*)) \
    X(device_count, cuDeviceGetCount, (int*)) \
    X(device_get, cuDeviceGet, (int*, int)) \
    X(device_name, cuDeviceGetName, (char*, int, int)) \
    X(attribute, cuDeviceGetAttribute, (int*, int, int)) \
    X(retain, cuDevicePrimaryCtxRetain, (Handle*, int)) \
    X(push, cuCtxPushCurrent_v2, (Handle)) \
    X(pop, cuCtxPopCurrent_v2, (Handle*)) \
    X(module_load, cuModuleLoadData, (Handle*, const void*)) \
    X(module_unload, cuModuleUnload, (Handle)) \
    X(function, cuModuleGetFunction, (Handle*, Handle, const char*)) \
    X(stream_create, cuStreamCreate, (Handle*, unsigned)) \
    X(stream_destroy, cuStreamDestroy_v2, (Handle)) \
    X(stream_sync, cuStreamSynchronize, (Handle)) \
    X(stream_wait_event, cuStreamWaitEvent, (Handle, Handle, unsigned)) \
    X(event_create, cuEventCreate, (Handle*, unsigned)) \
    X(event_destroy, cuEventDestroy_v2, (Handle)) \
    X(event_record, cuEventRecord, (Handle, Handle)) \
    X(event_sync, cuEventSynchronize, (Handle)) \
    X(alloc, cuMemAlloc_v2, (Address*, size_t)) \
    X(free_device, cuMemFree_v2, (Address)) \
    X(alloc_host, cuMemHostAlloc, (void**, size_t, unsigned)) \
    X(free_host, cuMemFreeHost, (void*)) \
    X(address_range, cuMemGetAddressRange_v2, (Address*, size_t*, Address)) \
    X(upload, cuMemcpyHtoDAsync_v2, (Address, const void*, size_t, Handle)) \
    X(download, cuMemcpyDtoHAsync_v2, (void*, Address, size_t, Handle)) \
    X(copy_d2d, cuMemcpyDtoDAsync_v2, (Address, Address, size_t, Handle)) \
    X(memset_d32, cuMemsetD32Async, (Address, unsigned, size_t, Handle)) \
    X(copy_rect, cuMemcpy2DAsync_v2, (const Copy2D*, Handle)) \
    X(download_sync, cuMemcpyDtoH_v2, (void*, Address, size_t)) \
    X(copy_rect_sync, cuMemcpy2D_v2, (const Copy2D*)) \
    X(launch, cuLaunchKernel, (Handle, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, \
                               unsigned, Handle, void**, void**))
#define LJ_DECLARE(member, symbol, args) int (*member) args = nullptr;
    LJ_CUDA_FUNCTIONS(LJ_DECLARE)
#undef LJ_DECLARE
    int (*release)(int) = nullptr;

    bool open() noexcept {
        if (!CudaPointerApi::open()) return false;
#define LJ_BIND(member, symbol, args) if (!library_.bind(member, #symbol)) return false;
        LJ_CUDA_FUNCTIONS(LJ_BIND)
#undef LJ_BIND
#undef LJ_CUDA_FUNCTIONS
        return library_.bind(release, "cuDevicePrimaryCtxRelease_v2") ||
               library_.bind(release, "cuDevicePrimaryCtxRelease");
    }

    bool device_range_capacity(Address address, size_t min_bytes, int device_id, size_t& available) const noexcept {
        available = 0;
        unsigned type = 0;
        int ordinal = -1;
        if (!address || !min_bytes || pointer_attr(&type, memory_type, address) || type != device_memory ||
            pointer_attr(&ordinal, device_ordinal, address) || ordinal != device_id) return false;
        Address base = 0;
        size_t capacity = 0;
        if (address_range(&base, &capacity, address) &&
            (pointer_attr(&base, range_start, address) || pointer_attr(&capacity, range_size, address))) return false;
        if (!contains(base, capacity, address, min_bytes)) return false;
        available = capacity - static_cast<size_t>(address - base);
        return true;
    }

    bool is_device_range(Address address, size_t bytes, int device_id) const noexcept {
        size_t available = 0;
        return device_range_capacity(address, bytes, device_id, available);
    }
};
#endif

} // namespace litejpeg::detail::cuda
