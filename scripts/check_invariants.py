# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 OpsiClear Research
"""Automated invariant enforcer for liteJpeg (SPDX, clean-room, zero-deps, ISA isolation, headers)."""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

SPDX_MARKER = "SPDX-License-Identifier: Apache-2.0"

FORBIDDEN_CLEAN_ROOM_RE = re.compile(
    r"\b(?:GPL|LGPL|AGPL|MPL|BSD|MIT)\b|"
    r"NVIDIA Corporation|Independent JPEG Group|Thomas G\. Lane|"
    r"libjpeg-turbo|jidctint|jidctred|jidctfst|jdcolor",
    re.IGNORECASE,
)

FORBIDDEN_DEP_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s*[<"](?:'
    r"jpeglib\.h|turbojpeg\.h|jerror\.h|jconfig\.h|jmorecfg\.h|"
    r"cuda\.h|cuda_runtime\.h|nvjpeg\.h|"
    r"VideoToolbox/|CoreFoundation/|ImageIO/|CoreGraphics/|vulkan/"
    r')',
    re.MULTILINE,
)

INTRINSIC_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s*[<"](?:immintrin|smmintrin|emmintrin|xmmintrin|'
    r'tmmintrin|pmmintrin|avx2intrin|arm_neon|arm_sve|wasm_simd128|riscv_vector|intrin)\.h[">]'
    r"|__attribute__\s*\(\s*\(\s*target\b",
    re.MULTILINE,
)

ALLOWED_INTRINSIC_FILES: Set[str] = {
    "src/kernels/x86/sse41_kernels.cpp",
    "src/kernels/x86/avx2_kernels.cpp",
    "src/kernels/x86/avx512_kernels.cpp",
    "src/kernels/x86/color_256_impl.hpp",
    "src/kernels/x86/idct_256_impl.hpp",
    "src/kernels/x86/color_avx512_inl.hpp",
    "src/kernels/x86/idct_avx512_inl.hpp",
    "src/kernels/common/idct_four_lane.hpp",
    "src/kernels/common/idct_ifast_inl.hpp",
    "src/kernels/common/row_ops_inl.hpp",
    "src/kernels/arm/neon_kernels.cpp",
    "src/kernels/arm/sve2_kernels.cpp",
    "src/kernels/wasm/wasm128_kernels.cpp",
    "src/kernels/riscv/rvv_kernels.cpp",
    "src/backends/videotoolbox/videotoolbox_backend.cpp",
    "src/platform/fast_copy.hpp",
    "src/platform/hardware_caps.cpp",
}

# GNU objdump decodes f3 [REX] 0f bc (`rep bsf`, baseline x86-64 on non-BMI1 CPUs) as `tzcnt`;
# keep lzcnt and VEX BMI1/BMI2 instructions banned.
BMI_MNEMONICS: Set[str] = {
    "lzcnt", "blsi", "blsr", "blsmsk", "andn",
    "bextr", "bzhi", "pext", "pdep", "mulx", "rorx", "sarx", "shlx", "shrx",
}

# Parse AT&T disassembly instruction lines strictly; never match symbol headers.
OBJDUMP_INSN_RE = re.compile(
    r"^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2}\s+)+([a-z][a-z0-9_]*)\b(.*)$"
)
NM_TW_RE = re.compile(r"^[0-9a-fA-F]+\s+([TW])\s+(\S+)")
YMM_ZMM_RE = re.compile(r"%[yz]mm[0-9]")
AVX512_OP_RE = re.compile(r"%zmm[0-9]|\{k[0-7]\}")


def rel_posix(path: pathlib.Path, root: pathlib.Path) -> str:
    return path.relative_to(root).as_posix()


def iter_files(root: pathlib.Path, rel_dirs: Sequence[str]) -> Iterable[pathlib.Path]:
    for d in rel_dirs:
        base = root / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file():
                yield p


def check_spdx(root: pathlib.Path) -> List[str]:
    failures: List[str] = []
    for p in iter_files(root, ("include/litejpeg", "src", "examples", "tests/fuzz")):
        text = p.read_text(encoding="utf-8", errors="replace")
        if SPDX_MARKER not in text:
            failures.append(f"[spdx] Missing '{SPDX_MARKER}': {rel_posix(p, root)}")
    return failures


def check_clean_room(root: pathlib.Path) -> List[str]:
    failures: List[str] = []
    for p in iter_files(root, ("include", "src", "examples", "cmake", "tests/fuzz")):
        text = p.read_text(encoding="utf-8", errors="replace")
        for m in FORBIDDEN_CLEAN_ROOM_RE.finditer(text):
            line_no = text.count("\n", 0, m.start()) + 1
            failures.append(
                f"[clean_room] Forbidden match '{m.group(0)}' at {rel_posix(p, root)}:{line_no}"
            )
            break
    return failures


def check_zero_deps_source(root: pathlib.Path) -> List[str]:
    failures: List[str] = []
    for p in iter_files(root, ("include", "src")):
        text = p.read_text(encoding="utf-8", errors="replace")
        m = FORBIDDEN_DEP_INCLUDE_RE.search(text)
        if m:
            line_no = text.count("\n", 0, m.start()) + 1
            failures.append(
                f"[zero_deps] External SDK/JPEG header include at {rel_posix(p, root)}:{line_no}: {m.group(0).strip()}"
            )

    cmake_path = root / "CMakeLists.txt"
    if cmake_path.is_file():
        cmake_text = cmake_path.read_text(encoding="utf-8", errors="replace")
        split_token = "if(LITEJPEG_BUILD_TESTS OR LITEJPEG_BUILD_BENCH)"
        core_section = cmake_text.split(split_token, 1)[0]
        for forbidden_dep in ("jpeg-static", "turbojpeg-static", "libjpegturbo_ep", "CUDA::", "nvjpeg_static"):
            if forbidden_dep in core_section:
                failures.append(
                    f"[zero_deps] Core CMakeLists section references external target '{forbidden_dep}'"
                )
    return failures


def check_simd_include_isolation(root: pathlib.Path) -> List[str]:
    failures: List[str] = []
    for p in iter_files(root, ("include", "src")):
        rp = rel_posix(p, root)
        text = p.read_text(encoding="utf-8", errors="replace")
        m = INTRINSIC_INCLUDE_RE.search(text)
        if m and rp not in ALLOWED_INTRINSIC_FILES:
            line_no = text.count("\n", 0, m.start()) + 1
            failures.append(
                f"[simd_include_isolation] Disallowed intrinsic/target in {rp}:{line_no}: {m.group(0).strip()}"
            )
        if rp == "src/kernels/x86/sse41_kernels.cpp":
            if re.search(r"#\s*include\s*<immintrin\.h>|color_256|idct_256|avx512", text, re.IGNORECASE):
                failures.append(f"[simd_include_isolation] SSE4.1 TU references higher-ISA header in {rp}")
        elif rp == "src/kernels/x86/avx2_kernels.cpp":
            if re.search(r"avx512", text, re.IGNORECASE):
                failures.append(f"[simd_include_isolation] AVX2 TU references AVX-512 header in {rp}")
    return failures


def find_vs_llvm_tool(tool_base: str) -> Optional[str]:
    found = shutil.which(tool_base)
    if found:
        return found
    if os.name == "nt":
        vswhere = pathlib.Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / (
            "Microsoft Visual Studio/Installer/vswhere.exe"
        )
        if vswhere.is_file():
            try:
                res = subprocess.run(
                    [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
                    capture_output=True, text=True, check=False,
                )
                for line in res.stdout.splitlines():
                    cand = pathlib.Path(line.strip()) / "VC/Tools/Llvm/x64/bin" / f"{tool_base}.exe"
                    if cand.is_file():
                        return str(cand)
            except OSError:
                pass
    return None


def parse_cmake_cache(build_dir: pathlib.Path) -> Dict[str, str]:
    cache: Dict[str, str] = {}
    cache_path = build_dir / "CMakeCache.txt"
    if not cache_path.is_file():
        return cache
    for line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith(("#", "//")):
            continue
        if "=" in line and ":" in line.split("=", 1)[0]:
            k_part, val = line.split("=", 1)
            key = k_part.split(":", 1)[0]
            cache[key] = val.strip()
    return cache


def check_shared_lib_deps(build_dir: pathlib.Path) -> List[str]:
    failures: List[str] = []
    if sys.platform != "linux":
        return failures
    readelf = shutil.which("readelf")
    if not readelf:
        return failures
    sos = sorted(build_dir.glob("liblitejpeg.so*"))
    sos = [s for s in sos if s.is_file() and not s.is_symlink()]
    for so in sos:
        res = subprocess.run([readelf, "-d", str(so)], capture_output=True, text=True, check=False)
        if res.returncode != 0:
            failures.append(f"[zero_deps] readelf failed on {so}")
            continue
        for line in res.stdout.splitlines():
            if "(NEEDED)" in line:
                m = re.search(r"Shared library:\s*\[([^\]]+)\]", line)
                if m:
                    lib = m.group(1)
                    if not re.match(r"^(?:libc|libm|libstdc\+\+|libgcc_s|libpthread|libdl|ld-linux).*\.so", lib):
                        failures.append(f"[zero_deps] Unexpected ELF NEEDED library '{lib}' in {so.name}")
    return failures


def check_object_isa_isolation(build_dir: pathlib.Path) -> List[str]:
    failures: List[str] = []
    obj_root = build_dir / "CMakeFiles" / "litejpeg.dir"
    if not obj_root.is_dir():
        failures.append(f"[object_isa_isolation] Missing object directory: {obj_root}")
        return failures

    all_objs = sorted(
        list(obj_root.rglob("*.obj")) + list(obj_root.rglob("*.o"))
    )
    if not all_objs:
        failures.append(f"[object_isa_isolation] No compiled object files found under {obj_root}")
        return failures

    sse41_obj = next((o for o in all_objs if o.name.startswith("sse41_kernels.cpp")), None)
    avx2_obj = next((o for o in all_objs if o.name.startswith("avx2_kernels.cpp")), None)
    avx512_obj = next((o for o in all_objs if o.name.startswith("avx512_kernels.cpp")), None)
    if not (sse41_obj and avx2_obj and avx512_obj):
        # Non-x86 build (e.g. ARM64) has no x86 SIMD objects.
        return failures

    nm_tool = find_vs_llvm_tool("llvm-nm") or shutil.which("nm")
    objdump_tool = find_vs_llvm_tool("llvm-objdump") or shutil.which("objdump")
    if not nm_tool or not objdump_tool:
        failures.append("[object_isa_isolation] Required tools (llvm-nm/nm and llvm-objdump/objdump) not found")
        return failures

    # 1. Pairwise external [TW] symbol collision check across x86 SIMD objects
    tw_sets: Dict[str, Set[str]] = {}
    for label, obj in (("sse41", sse41_obj), ("avx2", avx2_obj), ("avx512", avx512_obj)):
        res = subprocess.run([nm_tool, "--defined-only", str(obj)], capture_output=True, text=True, check=False)
        if res.returncode != 0:
            failures.append(f"[object_isa_isolation] {nm_tool} failed on {obj.name}")
            return failures
        syms: Set[str] = set()
        for line in res.stdout.splitlines():
            m = NM_TW_RE.match(line.strip())
            if m:
                syms.add(m.group(2))
        tw_sets[label] = syms

    for a, b in (("sse41", "avx2"), ("sse41", "avx512"), ("avx2", "avx512")):
        shared = sorted(tw_sets[a] & tw_sets[b])
        if shared:
            failures.append(
                f"[object_isa_isolation] Shared external [TW] COMDAT symbol(s) between {a} and {b}: "
                + ", ".join(shared[:5])
            )

    # 2. Disassembly instruction check
    cache = parse_cmake_cache(build_dir)
    is_native = cache.get("LITEJPEG_NATIVE", "OFF").upper() in ("ON", "TRUE", "1")
    is_extreme = cache.get("CMAKE_BUILD_TYPE", "") == "ReleaseExtreme"
    skip_baseline = is_native or is_extreme

    use_att_flag = os.path.basename(objdump_tool).lower().startswith("llvm-objdump")
    simds = {sse41_obj, avx2_obj, avx512_obj}

    for obj in all_objs:
        if obj == avx512_obj:
            continue
        is_sse41 = obj == sse41_obj
        is_avx2 = obj == avx2_obj
        is_baseline = obj not in simds
        if is_baseline and skip_baseline:
            continue

        cmd = [objdump_tool, "-d"]
        if use_att_flag:
            cmd.append("--x86-asm-syntax=att")
        cmd.append(str(obj))
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            failures.append(f"[object_isa_isolation] {objdump_tool} failed on {obj.name}")
            continue

        leaks: List[str] = []
        for line in res.stdout.splitlines():
            m = OBJDUMP_INSN_RE.match(line)
            if not m:
                continue
            mnemonic, operands = m.group(1), m.group(2)
            if is_sse41 or is_baseline:
                if mnemonic.startswith("v") or mnemonic in BMI_MNEMONICS or YMM_ZMM_RE.search(operands):
                    leaks.append(line.strip())
            elif is_avx2:
                if AVX512_OP_RE.search(operands):
                    leaks.append(line.strip())
            if len(leaks) >= 5:
                break

        if leaks:
            role = "SSE4.1" if is_sse41 else ("AVX2" if is_avx2 else "Baseline")
            failures.append(
                f"[object_isa_isolation] {role} object {obj.name} contains disallowed ISA instructions: "
                + " | ".join(leaks)
            )
    return failures


def check_c_abi_and_header_hygiene(root: pathlib.Path) -> List[str]:
    failures: List[str] = []
    for hdr in sorted((root / "include" / "litejpeg").glob("*.hpp")):
        txt = hdr.read_text(encoding="utf-8", errors="replace")
        if re.search(r"(?m)\bnamespace\s*\{", txt):
            failures.append(f"[header_hygiene] Public header opens anonymous namespace: {rel_posix(hdr, root)}")

    c_hdr = root / "include" / "litejpeg" / "c_api.h"
    c_impl = root / "src" / "runtime" / "c_api.cpp"
    if not c_hdr.is_file() or not c_impl.is_file():
        failures.append("[c_abi] Missing include/litejpeg/c_api.h or src/runtime/c_api.cpp")
        return failures

    hdr_txt = c_hdr.read_text(encoding="utf-8", errors="replace")
    impl_txt = c_impl.read_text(encoding="utf-8", errors="replace")

    for base_sym in ("lj_decode_options_init", "lj_decoder_config_init", "lj_memory_policy_init"):
        if not re.search(rf"\bvoid\s+{re.escape(base_sym)}\s*\(", hdr_txt):
            failures.append(f"[c_abi] Missing declaration in c_api.h: {base_sym}")
        if not re.search(rf"(?m)^void\s+{re.escape(base_sym)}\s*\(", impl_txt):
            failures.append(f"[c_abi] Missing definition in src/runtime/c_api.cpp: {base_sym}")

    aliases = re.findall(r"(?m)^\s*#\s*define\s+(lj_[a-z0-9_]+_init)\s+(lj_[a-z0-9_]+_init_v(\d+))\b", hdr_txt)
    for base_name, latest_name, ver_str in aliases:
        ver = int(ver_str)
        expected = [base_name] + [f"{base_name}_v{v}" for v in range(2, ver + 1)]
        for sym in expected:
            if not re.search(rf"\bvoid\s+{re.escape(sym)}\s*\(", hdr_txt):
                failures.append(f"[c_abi] Missing declaration in c_api.h: {sym}")
            if not re.search(rf"(?m)^void\s+{re.escape(sym)}\s*\(", impl_txt):
                failures.append(f"[c_abi] Missing definition in src/runtime/c_api.cpp: {sym}")
        if not expected or expected[-1] != latest_name:
            failures.append(f"[c_abi] Alias {base_name} -> {latest_name} mismatch")

    for req_assert in (
        r"static_assert\s*\(\s*sizeof\s*\(\s*lj_decoder_config_t\s*\)\s*==",
        r"static_assert\s*\(\s*sizeof\s*\(\s*lj_image_info_t\s*\)\s*==",
        r"static_assert\s*\([^;]*sizeof\s*\(\s*lj_decode_options_t\s*\)\s*==",
    ):
        if not re.search(req_assert, impl_txt):
            failures.append(f"[c_abi] Missing layout static_assert matching {req_assert} in src/runtime/c_api.cpp")

    return failures


def check_standalone_headers(
    root: pathlib.Path,
    build_dir: Optional[pathlib.Path],
    cxx_override: Optional[str],
    cc_override: Optional[str],
) -> List[str]:
    failures: List[str] = []
    cache = parse_cmake_cache(build_dir) if build_dir else {}

    cxx = cxx_override or cache.get("CMAKE_CXX_COMPILER")
    if not cxx:
        cxx = find_vs_llvm_tool("clang-cl") or shutil.which("clang++") or shutil.which("g++")
    cc = cc_override or cache.get("CMAKE_C_COMPILER") or cxx

    if not cxx:
        failures.append("[standalone_headers] Could not locate C++ compiler")
        return failures
    if not cc:
        failures.append("[standalone_headers] Could not locate C compiler")
        return failures

    include_dir = root / "include"
    hpp_files = sorted((include_dir / "litejpeg").glob("*.hpp"))
    c_header = include_dir / "litejpeg" / "c_api.h"

    def compiler_kind(comp: str) -> str:
        name = os.path.basename(comp).lower()
        if "clang-cl" in name:
            return "clang-cl"
        if name in ("cl", "cl.exe"):
            return "msvc"
        return "gnu-like"

    with tempfile.TemporaryDirectory(prefix="lj_hdr_check_") as tmp:
        tmp_path = pathlib.Path(tmp)
        ckind = compiler_kind(cc)
        c_src = tmp_path / "check_c_api.c"
        c_src.write_text('#include "litejpeg/c_api.h"\nint lj_hdr_ok(void) { return (int)LJ_ERROR_OK; }\n',
                         encoding="utf-8")
        c_obj = tmp_path / "check_c_api.o"
        if ckind == "clang-cl":
            cmd = [cc, "/nologo", "/c", "/TC", "/clang:-std=c11", "/W4", "/WX",
                   "/clang:-Wall", "/clang:-Wextra", "/clang:-Wpedantic", "/clang:-Werror",
                   f"-I{include_dir}", "-DLITEJPEG_STATIC=1", str(c_src), f"/Fo{c_obj}"]
        elif ckind == "msvc":
            cmd = [cc, "/nologo", "/c", "/TC", "/std:c11", "/W4", "/WX",
                   f"-I{include_dir}", "-DLITEJPEG_STATIC=1", str(c_src), f"/Fo{c_obj}"]
        else:
            cmd = [cc, "-std=c11", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
                   f"-I{include_dir}", "-DLITEJPEG_STATIC=1", "-c", str(c_src), "-o", str(c_obj)]

        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            failures.append(
                f"[standalone_headers] Strict C11 standalone compile failed for {rel_posix(c_header, root)}:\n"
                + res.stdout + res.stderr
            )

        cxxkind = compiler_kind(cxx)
        for hdr in hpp_files:
            rel_inc = hdr.relative_to(include_dir).as_posix()
            cpp_src = tmp_path / f"check_{hdr.stem}.cpp"
            cpp_src.write_text(f'#include "{rel_inc}"\nint lj_hdr_ok() {{ return 0; }}\n', encoding="utf-8")
            cpp_obj = tmp_path / f"check_{hdr.stem}.o"
            if cxxkind == "clang-cl":
                cmd = [cxx, "/nologo", "/c", "/TP", "/EHsc", "/std:c++20", "/W4", "/WX",
                       "/clang:-Wall", "/clang:-Wextra", "/clang:-Wpedantic", "/clang:-Werror",
                       "/clang:-Wno-c++98-compat", "/clang:-Wno-c++98-compat-pedantic",
                       "/clang:-Wno-padded", "/clang:-Wno-unsafe-buffer-usage", "/clang:-Wno-switch-default",
                       f"-I{include_dir}", "-DLITEJPEG_STATIC=1", str(cpp_src), f"/Fo{cpp_obj}"]
            elif cxxkind == "msvc":
                cmd = [cxx, "/nologo", "/c", "/TP", "/EHsc", "/std:c++20", "/W4", "/WX",
                       f"-I{include_dir}", "-DLITEJPEG_STATIC=1", str(cpp_src), f"/Fo{cpp_obj}"]
            else:
                cmd = [cxx, "-std=c++20", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
                       f"-I{include_dir}", "-DLITEJPEG_STATIC=1", "-c", str(cpp_src), "-o", str(cpp_obj)]

            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                failures.append(
                    f"[standalone_headers] Standalone C++20 compile failed for {rel_posix(hdr, root)}:\n"
                    + res.stdout + res.stderr
                )
    return failures


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check liteJpeg repository and build invariants.")
    parser.add_argument("--repo-root", default=".", help="Path to liteJpeg repository root.")
    parser.add_argument("--build-dir", default=None, help="Optional CMake build directory to check compiled artifacts.")
    parser.add_argument("--check-headers", action="store_true", help="Compile all public headers standalone with -Werror.")
    parser.add_argument("--cxx", default=None, help="Override C++ compiler for --check-headers.")
    parser.add_argument("--cc", default=None, help="Override C compiler for --check-headers.")
    args = parser.parse_args(argv)

    root = pathlib.Path(args.repo_root).resolve()
    build_dir = pathlib.Path(args.build_dir).resolve() if args.build_dir else None

    failures: List[str] = []
    failures.extend(check_spdx(root))
    failures.extend(check_clean_room(root))
    failures.extend(check_zero_deps_source(root))
    failures.extend(check_simd_include_isolation(root))
    failures.extend(check_c_abi_and_header_hygiene(root))

    if build_dir:
        failures.extend(check_shared_lib_deps(build_dir))
        failures.extend(check_object_isa_isolation(build_dir))

    if args.check_headers:
        failures.extend(check_standalone_headers(root, build_dir, args.cxx, args.cc))

    if failures:
        for item in failures:
            print(item, file=sys.stderr)
        print(f"INVARIANTS FAILED ({len(failures)} issue(s))", file=sys.stderr)
        return 1

    print("ALL INVARIANTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
