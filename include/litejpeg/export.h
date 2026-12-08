// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#ifndef LITEJPEG_EXPORT_H
#define LITEJPEG_EXPORT_H

#if defined(LITEJPEG_STATIC)
#define LITEJPEG_API
#elif defined(_WIN32)
#if defined(LITEJPEG_BUILDING_DLL)
#define LITEJPEG_API __declspec(dllexport)
#else
#define LITEJPEG_API __declspec(dllimport)
#endif
#elif defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 4)
#define LITEJPEG_API __attribute__((visibility("default")))
#else
#define LITEJPEG_API
#endif

#endif
