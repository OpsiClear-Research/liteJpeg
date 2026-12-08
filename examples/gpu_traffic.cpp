// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "litejpeg/cuda_compute_backend.hpp"
#include "litejpeg/session.hpp"

#include <array>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>

namespace {

using namespace litejpeg;

class DeviceAllocation {
public:
    DeviceAllocation(IGpuBackend& gpu, size_t bytes) : gpu_(gpu), ptr_(gpu.alloc_device(bytes)) {}
    ~DeviceAllocation() { if (ptr_) gpu_.free_device(ptr_); }
    DeviceAllocation(const DeviceAllocation&) = delete;
    DeviceAllocation& operator=(const DeviceAllocation&) = delete;
    uint64_t get() const { return ptr_; }

private:
    IGpuBackend& gpu_;
    uint64_t ptr_;
};

class PinnedAllocation {
public:
    PinnedAllocation(IGpuBackend& gpu, size_t bytes)
        : gpu_(gpu), ptr_(static_cast<uint8_t*>(gpu.alloc_pinned_host(bytes))) {}
    ~PinnedAllocation() { if (ptr_) gpu_.free_pinned_host(ptr_); }
    PinnedAllocation(const PinnedAllocation&) = delete;
    PinnedAllocation& operator=(const PinnedAllocation&) = delete;
    uint8_t* data() const { return ptr_; }

private:
    IGpuBackend& gpu_;
    uint8_t* ptr_;
};

bool fail(const char* message) {
    std::cerr << message << '\n';
    return false;
}

void print_result(const char* stage, const DecodeResult& result) {
    std::cout << stage << "  backend=" << to_string(result.actual_backend)
              << "  result=" << to_string(result.code) << '\n';
}

bool host_and_device_batches(IGpuBackend& gpu, IExecutor* executor,
                             std::span<const uint8_t> jpeg, const ImageInfo& info) {
    const auto opt = DecodeOptions::bit_exact_rgb().with_backend(gpu.id());
    const auto device_layout = compute_device_layout(info, opt);
    const auto host_layout = compute_output_layout(info, opt);
    if (!device_layout.num_planes || !host_layout.num_planes) return fail("Invalid RGB layout");

    const DeviceAllocation device(gpu, device_layout.total_bytes);
    const PinnedAllocation pinned(gpu, host_layout.total_bytes);
    if (!device.get() || !pinned.data()) return fail("GPU buffer allocation failed");

    const std::array sources{jpeg};
    std::array destinations{DeviceSurface::from_cuda(device.get(), device_layout)};
    std::array<DecodeResult, 1> results{};
    if (destinations[0].handle_type == DeviceHandleType::None) return fail("Invalid CUDA surface");
    if (!gpu.decode_batch_device(sources, destinations, opt, results)) {
        return fail("GPU declined device batch");
    }
    print_result("RAM -> VRAM", results[0]);
    if (!results[0].ok()) return false;

    const size_t row_bytes = size_t{host_layout.width} * 3;
    if (!gpu.copy_device_to_host(pinned.data(), host_layout.planes[0].stride_bytes,
                                 device.get(), destinations[0].pitch_bytes, row_bytes, host_layout.height)) {
        return fail("Device readback failed");
    }
    const auto checksum = [&] {
        return std::accumulate(pinned.data(), pinned.data() + host_layout.total_bytes, uint64_t{0});
    };
    std::cout << "Device readback checksum=" << checksum() << '\n';

    // This batch decodes host JPEG bytes on the GPU and reads pixels directly into pinned RAM.
    std::array items{BatchItem{jpeg, HostSurface::from_contiguous(pinned.data(), host_layout.total_bytes,
                                                                 host_layout), opt}};
    if (!gpu.submit_batch_host_async(items, executor)) return fail("GPU declined async host batch");
    const bool completed = gpu.wait_batch_host_async();
    print_result("VRAM -> RAM (async pinned output)", items[0].result);
    if (!completed || !items[0].result.ok()) return fail("Async host batch failed");
    std::cout << "Pinned output checksum=" << checksum() << '\n';
    return true;
}

bool device_only_decode(CudaComputeBackend& gpu, std::span<const uint8_t> jpeg, const ImageInfo& info) {
    const auto yuv_opt = DecodeOptions::fast_planar_yuv().with_backend(BackendId::CudaCompute);
    if (!gpu.supports(info, yuv_opt, OutputKind::Device)) {
        std::cout << "Skipping planar VRAM -> VRAM decode; requires supported 8-bit baseline YCbCr\n";
        return true;
    }

    const auto yuv_layout = compute_device_layout(info, yuv_opt);
    const auto rgb_opt = DecodeOptions::bit_exact_rgb();
    const auto rgb_layout = compute_device_layout(info, rgb_opt);
    if (!yuv_layout.num_planes || !rgb_layout.num_planes) return fail("Invalid CUDA output layout");

    const DeviceAllocation bitstream(gpu, jpeg.size());
    const DeviceAllocation yuv(gpu, yuv_layout.total_bytes);
    const DeviceAllocation rgb(gpu, rgb_layout.total_bytes);
    if (!bitstream.get() || !yuv.get() || !rgb.get()) return fail("CUDA buffer allocation failed");

    auto yuv_surface = DeviceSurface::from_cuda(yuv.get(), yuv_layout);
    auto rgb_surface = DeviceSurface::from_cuda(rgb.get(), rgb_layout);
    if (yuv_surface.handle_type == DeviceHandleType::None || rgb_surface.handle_type == DeviceHandleType::None) {
        return fail("Invalid CUDA surface");
    }
    // Upload once to simulate a JPEG that already resides in device memory.
    if (!gpu.copy_host_to_device(bitstream.get(), jpeg.size(), jpeg.data(), jpeg.size(), jpeg.size(), 1)) {
        return fail("JPEG upload failed");
    }
    const auto input = DeviceBufferView::from_cuda(bitstream.get(), jpeg.size());
    const auto result = gpu.decode_vram_to_vram(input, yuv_surface, yuv_opt);
    print_result("VRAM -> VRAM", result);
    if (result.code == ErrorCode::UnsupportedFeature) {
        std::cout << "Skipping device color conversion; VRAM decode requires a single supported scan\n";
        return true;
    }
    if (!result.ok()) return false;
    if (!gpu.convert_yuv_to_packed_device(yuv_surface, info, rgb_surface, rgb_opt.upsample)) {
        return fail("Device YCbCr-to-RGB conversion failed");
    }
    std::cout << "RGB24 " << rgb_surface.width << 'x' << rgb_surface.height << " remains in VRAM\n";

    // Reuse the device bitstream to decode a half-scale NV12 surface directly.
    const auto nv12_opt = DecodeOptions::fast_nv12().with_scale(ScaleFactor::Scale1_2)
                              .with_backend(BackendId::CudaCompute);
    const auto nv12_layout = compute_device_layout(info, nv12_opt);
    if (!nv12_layout.num_planes) return fail("Invalid CUDA NV12 layout");
    const DeviceAllocation nv12(gpu, nv12_layout.total_bytes);
    if (!nv12.get()) return fail("CUDA NV12 allocation failed");
    auto nv12_surface = DeviceSurface::from_cuda(nv12.get(), nv12_layout);
    if (nv12_surface.handle_type == DeviceHandleType::None) return fail("Invalid CUDA NV12 surface");
    const auto nv12_result = gpu.decode_vram_to_vram(input, nv12_surface, nv12_opt);
    print_result("VRAM -> VRAM (half-scale NV12)", nv12_result);
    if (!nv12_result.ok()) return false;
    std::cout << "NV12 " << nv12_surface.width << 'x' << nv12_surface.height << " remains in VRAM\n";
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: litejpeg_example_gpu_traffic <input.jpg>\n";
        return 1;
    }

    Session session(SessionConfig{.enable_nvjpeg = true, .enable_cuda_compute = true});
    auto* gpu = session.primary_gpu();
    auto* cuda = session.cuda_compute();
    if (!gpu) {
        std::cout << "No usable nvJPEG or CUDA compute backend. Skipping GPU traffic examples.\n";
        return 0;
    }

    std::ifstream input(argv[1], std::ios::binary | std::ios::ate);
    const std::streamoff size = input.tellg();
    std::vector<uint8_t> jpeg;
    if (size <= 0 || static_cast<uintmax_t>(size) > jpeg.max_size()) {
        std::cerr << "Cannot size JPEG: " << argv[1] << '\n';
        return 1;
    }
    jpeg.resize(static_cast<size_t>(size));
    if (!input.seekg(0) || !input.read(reinterpret_cast<char*>(jpeg.data()), size)) {
        std::cerr << "Cannot read JPEG: " << argv[1] << '\n';
        return 1;
    }

    ImageInfo info{};
    const auto probe = session.decoder().probe_header(jpeg, info);
    if (!probe.ok()) {
        std::cerr << "Header probe: " << to_string(probe.code) << '\n';
        return 1;
    }

    const auto supports_batches = [&](const IGpuBackend& backend) {
        const auto opt = DecodeOptions::bit_exact_rgb().with_backend(backend.id());
        return backend.supports(info, opt, OutputKind::Device) && backend.supports(info, opt, OutputKind::Host);
    };
    if (!supports_batches(*gpu) && cuda) gpu = cuda;
    bool batch_ok = true;
    if (supports_batches(*gpu)) {
        batch_ok = host_and_device_batches(*gpu, session.executor(), jpeg, info);
    } else {
        std::cout << "Skipping GPU batches; no enabled backend supports RGB24 for this JPEG\n";
    }

    bool device_ok = true;
    if (cuda) {
        device_ok = device_only_decode(*cuda, jpeg, info);
    } else {
        std::cout << "CUDA compute is unavailable. Skipping VRAM -> VRAM decode.\n";
    }
    // Both helpers release their caller-owned GPU buffers before backend teardown.
    session.close();
    return batch_ok && device_ok ? 0 : 1;
}
