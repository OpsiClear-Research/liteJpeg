#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 OpsiClear Research
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CORPUS_DIR="${1:-${ROOT}/build/corpus}"
EXTREME_DIR="${2:-${ROOT}/build/ReleaseExtreme}"
PGO_GEN_DIR="${3:-${ROOT}/build/ReleasePgoGen}"

if [[ ! -d "${CORPUS_DIR}" ]] && [[ "${CORPUS_DIR}" == "${ROOT}/build/corpus" ]] && [[ -d "${ROOT}/build/Release/corpus" ]]; then
    CORPUS_DIR="${ROOT}/build/Release/corpus"
fi
if [[ ! -d "${CORPUS_DIR}" ]]; then
    echo "Corpus directory not found: ${CORPUS_DIR}" >&2
    exit 1
fi

CXX_COMP="${CXX:-c++}"
JOBS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

is_clang=0
if "${CXX_COMP}" --version 2>/dev/null | grep -qi "clang"; then
    is_clang=1
fi

run_training() {
    local bdir="$1"
    "${bdir}/litejpeg_test_correctness" "${CORPUS_DIR}"
    for mode in --1t-suite --fast-modes --mt; do
        "${bdir}/litejpeg_bench" "${CORPUS_DIR}" "${mode}"
    done
}

if [[ "${is_clang}" -eq 1 ]]; then
    PROFDATA_BIN="${LLVM_PROFDATA:-$(command -v llvm-profdata || true)}"
    if [[ -z "${PROFDATA_BIN}" ]]; then
        echo "llvm-profdata not found on PATH; set LLVM_PROFDATA." >&2
        exit 1
    fi
    RAW_DIR="${ROOT}/build/pgo_raw"
    MERGED="${ROOT}/build/pgo_merged.profdata"
    rm -rf "${RAW_DIR}"
    mkdir -p "${RAW_DIR}"

    cmake -S "${ROOT}" -B "${PGO_GEN_DIR}" -DCMAKE_BUILD_TYPE=Release \
        -DLITEJPEG_NATIVE=ON -DLITEJPEG_ENABLE_LTO=ON -DLITEJPEG_PGO_GENERATE=ON \
        -DLITEJPEG_PGO_USE="" -DLITEJPEG_BUILD_TESTS=ON -DLITEJPEG_BUILD_BENCH=ON
    cmake --build "${PGO_GEN_DIR}" -j "${JOBS}"

    LLVM_PROFILE_FILE="${RAW_DIR}/pgo_%p_%m.profraw" run_training "${PGO_GEN_DIR}"
    "${PROFDATA_BIN}" merge -o "${MERGED}" "${RAW_DIR}"/*.profraw

    cmake -S "${ROOT}" -B "${EXTREME_DIR}" -DCMAKE_BUILD_TYPE=Release \
        -DLITEJPEG_NATIVE=ON -DLITEJPEG_ENABLE_LTO=ON -DLITEJPEG_PGO_GENERATE=OFF \
        -DLITEJPEG_PGO_USE="${MERGED}" -DLITEJPEG_BUILD_TESTS=ON -DLITEJPEG_BUILD_BENCH=ON
    cmake --build "${EXTREME_DIR}" --clean-first -j "${JOBS}"
else
    cmake -S "${ROOT}" -B "${EXTREME_DIR}" -DCMAKE_BUILD_TYPE=Release \
        -DLITEJPEG_NATIVE=ON -DLITEJPEG_ENABLE_LTO=ON -DLITEJPEG_PGO_GENERATE=ON \
        -DLITEJPEG_PGO_USE="" -DLITEJPEG_BUILD_TESTS=ON -DLITEJPEG_BUILD_BENCH=ON
    cmake --build "${EXTREME_DIR}" -j "${JOBS}"

    run_training "${EXTREME_DIR}"

    cmake -S "${ROOT}" -B "${EXTREME_DIR}" -DCMAKE_BUILD_TYPE=Release \
        -DLITEJPEG_NATIVE=ON -DLITEJPEG_ENABLE_LTO=ON -DLITEJPEG_PGO_GENERATE=OFF \
        -DLITEJPEG_PGO_USE="${EXTREME_DIR}" -DLITEJPEG_BUILD_TESTS=ON -DLITEJPEG_BUILD_BENCH=ON
    cmake --build "${EXTREME_DIR}" --clean-first -j "${JOBS}"
fi

"${EXTREME_DIR}/litejpeg_test_correctness" "${CORPUS_DIR}"
"${EXTREME_DIR}/litejpeg_test_durability" "${CORPUS_DIR}"
