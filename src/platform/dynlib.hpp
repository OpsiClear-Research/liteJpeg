// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include <bit>
#include <span>
#include <type_traits>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#if defined(_MSC_VER)
#include <Windows.h>
#else
#include <windows.h>
#endif
#ifdef DeviceCapabilities
#undef DeviceCapabilities
#endif
#elif (defined(__unix__) || defined(__APPLE__)) && __has_include(<dlfcn.h>)
#include <dlfcn.h>
#define LJ_DYNLIB_POSIX 1
#endif

namespace litejpeg::detail {

class DynLib {
public:
    enum class Binding { Now, Lazy };

    DynLib() = default;
    DynLib(const DynLib&) = delete;
    DynLib& operator=(const DynLib&) = delete;
    ~DynLib() { close(); }

    bool open(const char* name, [[maybe_unused]] Binding binding = Binding::Now) noexcept {
        close();
        if (!name) return false;
#if defined(_WIN32)
        handle_ = LoadLibraryA(name);
#elif defined(LJ_DYNLIB_POSIX)
        const int mode = binding == Binding::Lazy ? RTLD_LAZY : RTLD_NOW;
        handle_ = dlopen(name, mode | RTLD_LOCAL);
#endif
        return is_open();
    }

    bool try_open_any(std::span<const char* const> names, Binding binding = Binding::Now) noexcept {
        for (const char* name : names) {
            if (open(name, binding)) return true;
        }
        close();
        return false;
    }

    void close() noexcept {
        if (!is_open()) return;
#if defined(_WIN32)
        FreeLibrary(handle_);
#elif defined(LJ_DYNLIB_POSIX)
        dlclose(handle_);
#endif
        handle_ = nullptr;
    }

    bool is_open() const noexcept { return handle_ != nullptr; }

    void* symbol(const char* name) const noexcept {
        if (!is_open() || !name) return nullptr;
#if defined(_WIN32)
        return std::bit_cast<void*>(GetProcAddress(handle_, name));
#elif defined(LJ_DYNLIB_POSIX)
        return dlsym(handle_, name);
#else
        return nullptr;
#endif
    }

    template<class Fn>
    bool bind(Fn& fn, const char* name) const noexcept {
        static_assert(std::is_pointer_v<Fn> && std::is_function_v<std::remove_pointer_t<Fn>>);
        fn = std::bit_cast<Fn>(symbol(name));
        return fn != nullptr;
    }

private:
#if defined(_WIN32)
    HMODULE handle_ = nullptr;
#else
    void* handle_ = nullptr;
#endif
};

} // namespace litejpeg::detail

#undef LJ_DYNLIB_POSIX
