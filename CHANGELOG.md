# Changelog

All notable changes to `liteJpeg` are documented in this file.

## [0.1.0] - 2026-12-07

### Added
- Zero-dependency C++20 JPEG decoder with a clean C11 ABI (`litejpeg`).
- CPU SIMD backends with `0-LSB` ISlow parity across `Scalar`, `SSE4.1`, `AVX2`, `AVX-512` VBMI/VBMI2, and `ARM64 NEON`, plus AAN `IFast` IDCT, `1/2`, `1/4`, `1/8` downscaling, and cross-ISA `ARM64 SVE2`, `RISC-V RVV 1.0`, and `WebAssembly SIMD128` backends.
- Full JPEG codec and format support: `SOF0` baseline, 8/12-bit `SOF1` extended sequential and `SOF2` progressive, arithmetic `SOF9`/`SOF10` with `DAC`, lossless `SOF3` (predictors `1..7`, 2–16-bit), `DNL`, CMYK/YCCK (`CMYK32`), `RGB24`/`BGR24`/`RGBA32`/`BGRA32`/`Gray8`/`PlanarYCbCr8`/`NV12`/`NV21`/`RGB48`/`Gray16`, EXIF `1..8` `auto_orient`, ROI cropping, metadata probing / marker enumeration (`lj_enumerate_markers`), and incremental pull decoding (`StreamReader`).
- Driver-only dynamic GPU compute backends (`VulkanComputeBackend` with embedded SPIR-V 1.0 `ISLOW` and color/upsample shaders + `DeviceSurface::from_vulkan_buffer`, and `CudaComputeBackend` CUDA-SM PTX across `RAM->RAM`, `RAM->VRAM`, `VRAM->RAM`, and zero-PCIe `VRAM->VRAM`), plus optional vendor-codec wrappers (`NvJpegBackend` and `VideoToolboxBackend`) gated behind opt-in CMake flags `LITEJPEG_ENABLE_NVJPEG` and `LITEJPEG_ENABLE_VIDEOTOOLBOX` (`OFF` by default):
  - `VulkanComputeBackend`: cross-vendor Vulkan 1.0 compute decoding with embedded SPIR-V 1.0 `ISLOW` IDCT and color/upsample shaders, bounded batch chunking, `DeviceSurface::from_vulkan_buffer`, and host/device sync/async transfers.
  - `CudaComputeBackend`: CUDA-SM PTX decoding across `RAM->RAM`, `RAM->VRAM`, `VRAM->RAM`, and zero-PCIe `VRAM->VRAM`.
  - `NvJpegBackend`: NVIDIA `nvJPEG` HW + GPU-hybrid decoding (`Scale 1/2`, `1/4`, `1/8`, ROI, `NVJPG->CUDA` pack chaining).
  - `VideoToolboxBackend`: macOS Apple Silicon / CoreGraphics decoding with `PlanarYCbCr8`, `NV12`/`NV21`, `Scale 1/2`/`1/4`/`1/8`, and `CVPixelBuffer` device outputs.
- Build and verification tooling: `LITEJPEG_BUILD_SHARED` (`VERSION`/`SOVERSION`), ASan/TSan/UBSan CMake options, `pkg-config` and `find_package(liteJpeg)` installation, portable LTO+PGO build scripts (`scripts/pgo_build.ps1`, `scripts/pgo_build.sh`), repository invariant checker (`scripts/check_invariants.py`), and prebuilt zero-dependency release archives for Linux `x86_64`, macOS `arm64`, and Windows `x64`.
