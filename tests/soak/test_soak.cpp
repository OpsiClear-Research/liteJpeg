#include "../support/io.hpp"
#include "litejpeg/litejpeg.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace fs = std::filesystem;

namespace {

class ThreadSafeCountingAllocator final : public litejpeg::IAllocator {
public:
    void* allocate(size_t bytes, size_t alignment) noexcept override {
        size_t eff_align = alignment < sizeof(void*) ? sizeof(void*) : alignment;
#if defined(_WIN32)
        void* p = _aligned_malloc(bytes, eff_align);
#else
        size_t padded = ((bytes + eff_align - 1) / eff_align) * eff_align;
        void* p = std::aligned_alloc(eff_align, padded);
#endif
        if (!p) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        live_[p] = bytes;
        live_bytes_ += bytes;
        if (live_bytes_ > peak_bytes_) peak_bytes_ = live_bytes_;
        return p;
    }

    void deallocate(void* ptr, size_t bytes, size_t /*alignment*/) noexcept override {
        if (!ptr) return;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = live_.find(ptr);
        if (it == live_.end() || it->second != bytes) {
            std::cerr << "SOAK ALLOCATOR VIOLATION: unknown or mismatched free!\n";
            std::abort();
        }
        live_bytes_ -= bytes;
        live_.erase(it);
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
    }

    size_t live_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return live_.size();
    }
    size_t live_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return live_bytes_;
    }
    size_t peak_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return peak_bytes_;
    }

private:
    mutable std::mutex mu_;
    std::unordered_map<void*, size_t> live_;
    size_t live_bytes_ = 0;
    size_t peak_bytes_ = 0;
};

uint32_t fnv1a_hash(const uint8_t* p, size_t n) noexcept {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 16777619u;
    }
    return h;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: litejpeg_test_soak <corpus_dir> [total_frames]\n";
        return 1;
    }
    const uint32_t total_frames = (argc >= 3) ? static_cast<uint32_t>(std::atoi(argv[2])) : 100000u;

    fs::path corpus_dir(argv[1]);
    const char* names[] = {
        "flat_gray_256.jpg",
        "edges_512_420.jpg",
        "odd_31x33_420.jpg",
        "texture_512_q85_420_rst_mid.jpg",
        "texture_1080p_q85_420.jpg",
        "texture_1080p_q85_420_rst_row.jpg",
        "multiscan_256_420.jpg"
    };

    struct Sample {
        std::vector<uint8_t> bytes;
        uint32_t w = 0, h = 0;
        uint32_t ref_hash = 0;
        std::vector<uint8_t> trunc;
    };
    std::vector<Sample> samples;
    litejpeg::Decoder ref_dec;

    for (const char* name : names) {
        auto b = litejpeg::test_support::read_file(corpus_dir / name);
        if (b.empty()) {
            std::cerr << "Missing soak corpus file: " << name << "\n";
            return 1;
        }
        litejpeg::ImageInfo info{};
        if (!ref_dec.probe_header(b, info).ok()) return 1;
        std::vector<uint8_t> ref_buf(static_cast<size_t>(info.width) * info.height * 3u);
        litejpeg::HostSurface surf = litejpeg::HostSurface::from_packed(
            ref_buf.data(), ref_buf.size(), info.width, info.height, info.width * 3u,
            litejpeg::PixelFormat::RGB24);
        litejpeg::DecodeOptions opt{};
        opt.force_backend = litejpeg::BackendId::Scalar;
        if (!ref_dec.decode(b, surf, opt).ok()) return 1;

        Sample s;
        s.w = info.width;
        s.h = info.height;
        s.ref_hash = fnv1a_hash(ref_buf.data(), ref_buf.size());
        const size_t trunc_len = b.size() > 32u ? ((b.size() * 7u) / 8u) : (b.size() / 2u);
        s.trunc.assign(b.begin(), b.begin() + static_cast<std::ptrdiff_t>(trunc_len));
        s.bytes = std::move(b);
        samples.push_back(std::move(s));
    }

    ThreadSafeCountingAllocator alloc;
    litejpeg::MemoryPolicy mem_pol{};
    mem_pol.soft_retain_bytes = 8ULL << 20;
    mem_pol.hard_limit_bytes  = 64ULL << 20;

    litejpeg::ThreadPoolExecutor exec(8);
    std::vector<uint8_t> dst_buf(1920u * 1080u * 3u);
    std::vector<uint8_t> batch_bufs[8];
    for (int i = 0; i < 8; ++i) batch_bufs[i].resize(1920u * 1080u * 3u);

    std::cout << "[Soak] Running " << total_frames << " frames (1T, MT Pipelined, MT RST, decode_batch, truncated)... " << std::flush;

    {
        litejpeg::Decoder dec(&alloc, mem_pol, &exec);
        uint32_t done = 0;
        while (done < total_frames) {
            if ((done % 100u) == 97u && done + 8u <= total_frames) {
                // Burst decode_batch (mixed small/medium/1080p)
                litejpeg::BatchItem batch[8]{};
                for (uint32_t i = 0; i < 8u; ++i) {
                    const size_t idx = (done + i) % 6u; // mix of single-scan + 1080p
                    const auto& smp = samples[idx];
                    batch[i].src = smp.bytes;
                    batch[i].dst = litejpeg::HostSurface::from_packed(
                        batch_bufs[i].data(), batch_bufs[i].size(), smp.w, smp.h, smp.w * 3u,
                        litejpeg::PixelFormat::RGB24);
                }
                dec.decode_batch(batch);
                for (uint32_t i = 0; i < 8u; ++i) {
                    const size_t idx = (done + i) % 6u;
                    if (!batch[i].result.ok()) {
                        std::cerr << "\nFAIL soak batch frame " << (done + i) << "\n";
                        return 1;
                    }
                    const size_t px_bytes = static_cast<size_t>(samples[idx].w) * samples[idx].h * 3u;
                    if (fnv1a_hash(batch_bufs[i].data(), px_bytes) != samples[idx].ref_hash) {
                        std::cerr << "\nFAIL soak hash mismatch in batch!\n";
                        return 1;
                    }
                }
                done += 8u;
                continue;
            }

            // Weighted selection: heavy small/medium/trunc + regular 1080p RST & non-RST + multiscan
            size_t sidx = 0;
            bool is_trunc = false;
            const uint32_t mod = done % 100u;
            if (mod < 30u) sidx = 0;        // flat_gray_256
            else if (mod < 55u) sidx = 2;   // odd_31x33
            else if (mod < 75u) sidx = 1;   // edges_512
            else if (mod < 85u) sidx = 3;   // 512 rst mid
            else if (mod < 88u) sidx = 6;   // multiscan 256
            else if (mod < 91u) sidx = 4;   // 1080p non-RST pipelined!
            else if (mod < 94u) sidx = 5;   // 1080p RST parallel!
            else { sidx = 2; is_trunc = true; } // truncated error path check!

            const auto& smp = samples[sidx];
            litejpeg::HostSurface surf = litejpeg::HostSurface::from_packed(
                dst_buf.data(), dst_buf.size(), smp.w, smp.h, smp.w * 3u,
                litejpeg::PixelFormat::RGB24);

            if (is_trunc) {
                litejpeg::DecodeOptions topt{};
                topt.error_policy = (done & 1u) ? litejpeg::ErrorPolicy::Permissive : litejpeg::ErrorPolicy::Strict;
                auto r = dec.decode(smp.trunc, surf, topt);
                if (topt.error_policy == litejpeg::ErrorPolicy::Strict && r.ok()) {
                    std::cerr << "\nFAIL expected Strict error on truncated soak frame!\n";
                    return 1;
                }
                if (topt.error_policy == litejpeg::ErrorPolicy::Permissive && !r.ok()) {
                    std::cerr << "\nFAIL expected Permissive concealment on truncated soak frame!\n";
                    return 1;
                }
            } else {
                auto r = dec.decode(smp.bytes, surf);
                if (!r.ok()) {
                    std::cerr << "\nFAIL soak frame=" << done << " sidx=" << sidx << " code=" << int(r.code) << "\n";
                    return 1;
                }
                const size_t px_bytes = static_cast<size_t>(smp.w) * smp.h * 3u;
                if (fnv1a_hash(dst_buf.data(), px_bytes) != smp.ref_hash) {
                    std::cerr << "\nFAIL soak hash mismatch frame=" << done << " sidx=" << sidx << "\n";
                    return 1;
                }
            }

            if ((done % 10000u) == 0 && done > 0) {
                auto fp = dec.query_memory_footprint();
                if (fp.owned_retained_bytes > mem_pol.soft_retain_bytes) {
                    std::cerr << "\nFAIL soak memory retention exceeded soft_retain_bytes: "
                              << fp.owned_retained_bytes << "\n";
                    return 1;
                }
            }
            ++done;
        }

        dec.reclaim();
        if (dec.query_memory_footprint().owned_retained_bytes != 0 || alloc.live_count() != 0) {
            std::cerr << "\nFAIL soak live allocations after reclaim: " << alloc.live_count() << "\n";
            return 1;
        }
    }

    if (alloc.live_count() != 0 || alloc.live_bytes() != 0) {
        std::cerr << "\nFAIL soak leak after decoder destroy!\n";
        return 1;
    }

    std::cout << "PASS (" << total_frames << " frames, peak="
              << (alloc.peak_bytes() >> 10) << " KiB, 0 leaks, 100% hash parity)\n";
    return 0;
}
