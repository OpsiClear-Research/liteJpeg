// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#pragma once

#include "entropy/fast_huffman_types.hpp"
#include "platform/compiler.hpp"

namespace litejpeg {

LJ_FORCE_INLINE bool is_sparse_2x2(BlockSparsity sp) noexcept {
    return sp == BlockSparsity::Sparse2x2;
}

LJ_FORCE_INLINE bool is_sparse_4x4(BlockSparsity sp) noexcept {
    return sp == BlockSparsity::Sparse2x2 ||
           sp == BlockSparsity::Sparse4x4 ||
           sp == BlockSparsity::Sparse4x4Wide;
}

LJ_FORCE_INLINE bool is_ac_i8_bounded(BlockSparsity sp) noexcept {
    return sp == BlockSparsity::Sparse2x2 ||
           sp == BlockSparsity::Sparse4x4 ||
           sp == BlockSparsity::Full8x8;
}

} // namespace litejpeg
