#include "durability.hpp"

#include "../support/alloc_guard.hpp"
#include "../support/surface_helpers.hpp"
#include "litejpeg/c_api.h"
#include "litejpeg/cuda_compute_backend.hpp"
#include "litejpeg/nvjpeg_backend.hpp"
#include "litejpeg/session.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <memory>
#include <string_view>

namespace litejpeg::durability {

namespace {

using namespace test_support;

class FailAlwaysAllocator final : public litejpeg::IAllocator {
public:
    void* allocate(size_t, size_t) noexcept override {
        ++calls;
        return nullptr;
    }
    void deallocate(void*, size_t, size_t) noexcept override {
        ++calls;
    }
    uint64_t calls = 0;
};

bool test_oom_sweep(const std::vector<uint8_t>& sample_jpg, const std::vector<uint8_t>& multiscan_jpg,
                    litejpeg::BackendId backend) {
    std::cout << "[Durability] OOM fault-injection sweep (backend=" << int(backend) << ")... ";
    CountingGuardAllocator alloc;

    auto run_oom_on = [&](const std::vector<uint8_t>& jpg) -> bool {
        alloc.reset_fault_injection(0, 0);
        uint64_t baseline_allocs = 0;
        {
            litejpeg::Decoder dec(&alloc);
            litejpeg::DecodeOptions opt{};
            opt.force_backend = backend;
            litejpeg::ImageInfo info{};
            if (!dec.probe_header(jpg, info, opt).ok()) return false;
            std::vector<uint8_t> dst(static_cast<size_t>(info.width) * info.height * 3);
            litejpeg::HostSurface surf = litejpeg::HostSurface::from_packed(
                dst.data(), dst.size(), info.width, info.height, info.width * 3, litejpeg::PixelFormat::RGB24);
            if (!dec.decode(jpg, surf, opt).ok()) return false;
            baseline_allocs = alloc.total_allocs();
        }
        if (alloc.live_count() != 0) {
            std::cerr << "\nFAIL: leak on baseline OOM check\n";
            return false;
        }

        // Fail persistently from allocation seq N onward for N = 1 .. baseline_allocs
        for (uint64_t n = 1; n <= baseline_allocs; ++n) {
            alloc.reset_fault_injection(0, n);
            {
                litejpeg::Decoder dec(&alloc);
                litejpeg::DecodeOptions opt{};
                opt.force_backend = backend;
                litejpeg::ImageInfo info{};
                dec.probe_header(jpg, info, opt);
                std::vector<uint8_t> dst(static_cast<size_t>(info.width) * info.height * 3);
                litejpeg::HostSurface surf = litejpeg::HostSurface::from_packed(
                    dst.data(), dst.size(), info.width, info.height, info.width * 3, litejpeg::PixelFormat::RGB24);
                auto r = dec.decode(jpg, surf, opt);
                if (r.code != litejpeg::ErrorCode::OutOfMemory) {
                    std::cerr << "\nFAIL: expected OutOfMemory at fail_from=" << n
                              << " got=" << int(r.code) << "\n";
                    return false;
                }
            }
            if (alloc.live_count() != 0 || alloc.live_bytes() != 0) {
                std::cerr << "\nFAIL: leaked memory on OOM at seq=" << n << "\n";
                return false;
            }
        }
        return true;
    };

    if (!run_oom_on(sample_jpg) || !run_oom_on(multiscan_jpg)) return false;
    std::cout << "PASS (0 leaks across all OOM failure points)\n";
    return true;
}

bool test_zero_alloc_scratch(const std::vector<uint8_t>& jpg1, const std::vector<uint8_t>& jpg2,
                             litejpeg::BackendId backend) {
    std::cout << "[Durability] Zero-alloc decode_with_scratch (backend=" << int(backend) << ")... ";
    FailAlwaysAllocator fail_alloc;
    litejpeg::Decoder dec(&fail_alloc);

    for (const auto& jpg : {jpg1, jpg2}) {
        litejpeg::ImageInfo info{};
        litejpeg::DecodeOptions opt{};
        opt.format = litejpeg::PixelFormat::RGBA32;
        opt.force_backend = backend;
        auto pr = dec.probe_header(jpg, info, opt);
        if (!pr.ok()) return false;

        litejpeg::ScratchRequirement req{};
        if (!dec.query_required_scratch(jpg, opt, req).ok()) return false;

        std::vector<uint8_t> backing(req.bytes + 16, 0xCC);
        std::span<uint8_t> unaligned_scratch(backing.data() + 1, req.bytes);
        std::vector<uint8_t> dst(static_cast<size_t>(info.width) * info.height * 4);
        litejpeg::HostSurface surf = litejpeg::HostSurface::from_packed(
            dst.data(), dst.size(), info.width, info.height, info.width * 4, opt.format);

        auto dr = dec.decode_with_scratch(jpg, surf, unaligned_scratch, opt);
        if (!dr.ok()) {
            std::cerr << "\nFAIL: decode_with_scratch failed code=" << int(dr.code) << "\n";
            return false;
        }
        if (fail_alloc.calls != 0) {
            std::cerr << "\nFAIL: decode_with_scratch called allocator!\n";
            return false;
        }

        const size_t tiny_scratch = std::min<size_t>(req.bytes / 8u, 4096u);
        auto dr_small = dec.decode_with_scratch(jpg, surf, unaligned_scratch.subspan(0, tiny_scratch), opt);
        if (dr_small.code != litejpeg::ErrorCode::InsufficientScratch) {
            std::cerr << "\nFAIL: expected InsufficientScratch, got " << int(dr_small.code) << "\n";
            return false;
        }
    }
    std::cout << "PASS (0 allocator calls)\n";
    return true;
}

bool test_dual_pattern_poison_infoleak(const std::vector<uint8_t>& valid_jpg,
                                       const std::vector<uint8_t>& valid_other_jpg,
                                       litejpeg::BackendId backend) {
    std::cout << "[Durability] Dual-pattern poison InfoLeak test (backend=" << int(backend) << ")... ";
    std::vector<uint8_t> truncated(valid_jpg.begin(), valid_jpg.begin() + (valid_jpg.size() * 2) / 3);

    litejpeg::DecodeOptions opt{};
    opt.format = litejpeg::PixelFormat::RGBA32;
    opt.error_policy = litejpeg::ErrorPolicy::Permissive;
    opt.force_backend = backend;

    litejpeg::ImageInfo info{};
    litejpeg::Decoder probe_dec;
    if (!probe_dec.probe_header(truncated, info, opt).ok()) return false;

    auto decode_poisoned = [&](uint8_t pattern, std::vector<uint8_t>& out_buf,
                               litejpeg::DecodeResult& out_res) {
        CountingGuardAllocator alloc;
        litejpeg::Decoder dec(&alloc);
        {
            litejpeg::ImageInfo oinfo{};
            dec.probe_header(valid_other_jpg, oinfo, opt);
            std::vector<uint8_t> tmp;
            auto ts = make_packed_surface(oinfo, opt.format, tmp, oinfo.width * 4u, pattern);
            dec.decode(valid_other_jpg, ts, opt);
        }
        auto surf = make_packed_surface(info, opt.format, out_buf, info.width * 4u, pattern);
        out_res = dec.decode(truncated, surf, opt);
    };

    std::vector<uint8_t> out_aa, out_55;
    litejpeg::DecodeResult res_aa{}, res_55{};
    decode_poisoned(kPoisonAA, out_aa, res_aa);
    decode_poisoned(kPoison55, out_55, res_55);

    if (!res_aa.ok() || !res_55.ok() ||
        res_aa.output.validity != litejpeg::OutputValidity::CompleteConcealedFrame ||
        out_aa != out_55) {
        std::cerr << "\nFAIL: poisoned buffer/arena leaked stale pattern bytes into published output!\n";
        return false;
    }
    std::cout << "PASS (100% deterministic across 0xAA and 0x55 poisoned arenas & dsts)\n";
    return true;
}

bool test_truncation_sweep(const std::vector<uint8_t>& small_jpg,
                           const std::vector<uint8_t>& multiscan_jpg,
                           litejpeg::BackendId backend) {
    std::cout << "[Durability] Byte-by-byte truncation sweep (backend=" << int(backend) << ")... ";
    CountingGuardAllocator alloc;
    litejpeg::Decoder dec(&alloc);

    auto sweep_file = [&](const std::vector<uint8_t>& full, bool every_byte) -> bool {
        litejpeg::ImageInfo info{};
        dec.probe_header(full, info);
        std::vector<uint8_t> dst(static_cast<size_t>(info.width) * info.height * 3, 0);

        size_t step = every_byte ? 1 : std::max<size_t>(1, full.size() / 400);
        for (size_t len = 0; len <= full.size(); len += step) {
            std::span<const uint8_t> slice(full.data(), len);
            for (auto pol : {litejpeg::ErrorPolicy::Strict, litejpeg::ErrorPolicy::Permissive}) {
                litejpeg::DecodeOptions opt{};
                opt.error_policy = pol;
                opt.force_backend = backend;
                litejpeg::HostSurface surf = litejpeg::HostSurface::from_packed(
                    dst.data(), dst.size(), info.width, info.height, info.width * 3, opt.format);
                auto r = dec.decode(slice, surf, opt);
                if (len == full.size() && !r.ok()) {
                    std::cerr << "\nFAIL: full file failed in truncation sweep!\n";
                    return false;
                }
            }
        }
        return true;
    };

    if (!sweep_file(small_jpg, true)) return false;
    if (!sweep_file(multiscan_jpg, true)) return false;
    dec.reclaim();
    if (alloc.live_count() != 0) {
        std::cerr << "\nFAIL: leak after truncation sweep\n";
        return false;
    }
    std::cout << "PASS (0 crashes, 0 leaks)\n";
    return true;
}

bool test_adversarial_bombs() {
    std::cout << "[Durability] Adversarial bombs & malformed spec cases... ";
    CountingGuardAllocator alloc;
    litejpeg::Decoder dec(&alloc);
    std::vector<uint8_t> dst(4096, 0);

    auto expect_err = [&](const std::vector<uint8_t>& bad, litejpeg::ErrorCode expected, const char* label) -> bool {
        litejpeg::HostSurface surf = litejpeg::HostSurface::from_packed(
            dst.data(), dst.size(), 1, 1, 3, litejpeg::PixelFormat::RGB24);
        litejpeg::DecodeOptions opt{};
        auto r = dec.decode(bad, surf, opt);
        if (r.code != expected) {
            std::cerr << "\nFAIL [" << label << "]: expected code " << int(expected)
                      << " got " << int(r.code) << "\n";
            return false;
        }
        return true;
    };

    // 1. 65535x65535 JPEG header bomb
    std::vector<uint8_t> bomb_65k = {
        0xFF, 0xD8,
        0xFF, 0xC0, 0x00, 0x0B, 0x08, 0xFF, 0xFF, 0xFF, 0xFF, 0x01, 0x01, 0x11, 0x00
    };
    if (!expect_err(bomb_65k, litejpeg::ErrorCode::LimitExceeded, "65535x65535 bomb")) return false;

    // 2. Kraft K == 65536 (consumes all-1s reserved codeword: 2 codes of length 1)
    std::vector<uint8_t> kraft_full = {
        0xFF, 0xD8,
        0xFF, 0xC4, 0x00, 0x15, 0x00,
        2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0x00, 0x01
    };
    if (!expect_err(kraft_full, litejpeg::ErrorCode::InvalidHuffmanTable, "Kraft K==65536")) return false;

    // 3. DHT > 256 symbols
    std::vector<uint8_t> dht_over256 = {
        0xFF, 0xD8,
        0xFF, 0xC4, 0x01, 0x15, 0x00,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255 // plus dummy, let's do 1+256 via length 16=255 + length 9=2
    };
    dht_over256[7 + 8] = 2; // length 9 = 2 -> sum = 257
    dht_over256.resize(dht_over256.size() + 257, 0);
    uint16_t dht_len = static_cast<uint16_t>(dht_over256.size() - 4);
    dht_over256[4] = static_cast<uint8_t>(dht_len >> 8);
    dht_over256[5] = static_cast<uint8_t>(dht_len & 0xFF);
    if (!expect_err(dht_over256, litejpeg::ErrorCode::InvalidHuffmanTable, "DHT > 256")) return false;

    // 4. 16-bit DQT (Pq == 1) prohibited in 8-bit baseline
    std::vector<uint8_t> dqt_16bit(2 + 4 + 1 + 128, 1);
    dqt_16bit[0] = 0xFF; dqt_16bit[1] = 0xD8;
    dqt_16bit[2] = 0xFF; dqt_16bit[3] = 0xDB;
    dqt_16bit[4] = 0x00; dqt_16bit[5] = 131;
    dqt_16bit[6] = 0x10; // Pq=1, Tq=0
    const size_t sof_offset = dqt_16bit.size();
    dqt_16bit.insert(dqt_16bit.end(), {
        0xff,0xc0,0,11,8,0,1,0,1,1,1,0x11,0,
        0xff,0xda,0,8,1,1,0,0,63,0,0x5a,0xff,0xd9});
    if (!expect_err(dqt_16bit, litejpeg::ErrorCode::InvalidQuantTable, "16-bit DQT")) return false;

    // The DC difference is +1. A 0x0201 quantizer gives 128 + round(513/8).
    dqt_16bit[sof_offset + 1] = 0xc1;
    dqt_16bit[7] = 2;
    uint8_t sample = 0;
    auto gray = HostSurface::from_packed(&sample, 1, 1, 1, 1, PixelFormat::Gray8);
    const auto wide = dec.decode(dqt_16bit, gray, DecodeOptions{}.with_annex_k_default_dht(true));
    if (!wide.ok() || !wide.has_warning(WarningFlag::NonStandardDqt16Bit) || sample != 192) return false;

    // 5. Zero quantizer value
    std::vector<uint8_t> dqt_zero(2 + 4 + 1 + 64, 1);
    dqt_zero[0] = 0xFF; dqt_zero[1] = 0xD8;
    dqt_zero[2] = 0xFF; dqt_zero[3] = 0xDB;
    dqt_zero[4] = 0x00; dqt_zero[5] = 67;
    dqt_zero[6] = 0x00; dqt_zero[7 + 5] = 0;
    if (!expect_err(dqt_zero, litejpeg::ErrorCode::InvalidQuantTable, "Zero DQT")) return false;

    // 6. MCU blocks > 10 in interleaved scan (e.g. 4x1 + 4x1 + 4x1 = 12 blocks)
    std::vector<uint8_t> mcu_gt10 = {
        0xFF, 0xD8,
        0xFF, 0xDB, 0x00, 0x43, 0x00
    };
    mcu_gt10.insert(mcu_gt10.end(), 64, 1);
    std::vector<uint8_t> sof_12 = {
        0xFF, 0xC0, 0x00, 0x11, 8, 0, 16, 0, 16, 3,
        1, 0x41, 0, 2, 0x41, 0, 3, 0x41, 0
    };
    mcu_gt10.insert(mcu_gt10.end(), sof_12.begin(), sof_12.end());
    // Minimal valid DHT DC0 & AC0 (1 symbol = 0x00)
    std::vector<uint8_t> dht0 = {
        0xFF, 0xC4, 0x00, 0x14, 0x00, 1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0x00,
        0xFF, 0xC4, 0x00, 0x14, 0x10, 1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0x00
    };
    mcu_gt10.insert(mcu_gt10.end(), dht0.begin(), dht0.end());
    std::vector<uint8_t> sos_3 = {
        0xFF, 0xDA, 0x00, 0x0C, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0
    };
    mcu_gt10.insert(mcu_gt10.end(), sos_3.begin(), sos_3.end());
    if (!expect_err(mcu_gt10, litejpeg::ErrorCode::InvalidHeader, "MCU > 10")) return false;

    // 7. Hierarchical / differential processes (SOF5, SOF11) remain unsupported
    std::vector<uint8_t> unsupported_sof = {
        0xFF, 0xD8,
        0xFF, 0xC5, 0x00, 0x0B, 8, 0, 16, 0, 16, 1, 1, 0x11, 0
    };
    if (!expect_err(unsupported_sof, litejpeg::ErrorCode::UnsupportedFeature, "SOF5")) return false;
    unsupported_sof[3] = 0xCB;
    if (!expect_err(unsupported_sof, litejpeg::ErrorCode::UnsupportedFeature, "SOF11")) return false;

    // 8. 2MB 0xFF fill byte bomb -> LimitExceeded
    std::vector<uint8_t> fill_bomb(2 * 1024 * 1024 + 16, 0xFF);
    fill_bomb[0] = 0xFF; fill_bomb[1] = 0xD8;
    if (!expect_err(fill_bomb, litejpeg::ErrorCode::LimitExceeded, "0xFF fill bomb")) return false;

    // 9. Malformed DAC / SOF9 / SOF10 / SOF3 bounds and truncation
    {
        // Odd DAC length -> InvalidMarker
        std::vector<uint8_t> odd_dac = {0xFF, 0xD8, 0xFF, 0xCC, 0x00, 0x03, 0x00};
        if (!expect_err(odd_dac, litejpeg::ErrorCode::InvalidMarker, "DAC odd len")) return false;

        // DAC L > U (0x0F -> L=15, U=0) -> InvalidHeader
        std::vector<uint8_t> bad_lu_dac = {0xFF, 0xD8, 0xFF, 0xCC, 0x00, 0x04, 0x00, 0x0F};
        if (!expect_err(bad_lu_dac, litejpeg::ErrorCode::InvalidHeader, "DAC L>U")) return false;

        // DAC Tc=1 Kx=0 and Kx=64 -> InvalidHeader
        std::vector<uint8_t> bad_kx0_dac = {0xFF, 0xD8, 0xFF, 0xCC, 0x00, 0x04, 0x10, 0x00};
        if (!expect_err(bad_kx0_dac, litejpeg::ErrorCode::InvalidHeader, "DAC Kx=0")) return false;
        bad_kx0_dac.back() = 64;
        if (!expect_err(bad_kx0_dac, litejpeg::ErrorCode::InvalidHeader, "DAC Kx=64")) return false;

        // SOF3 precision = 1 -> InvalidHeader
        std::vector<uint8_t> bad_prec_sof3 = {
            0xFF, 0xD8, 0xFF, 0xC3, 0x00, 0x0B, 1, 0, 8, 0, 8, 1, 1, 0x11, 0, 0xFF, 0xD9
        };
        if (!expect_err(bad_prec_sof3, litejpeg::ErrorCode::InvalidHeader, "SOF3 P=1")) return false;

        // SOF3 with DHT and bad SOS predictors / parameters
        auto make_sof3_bad_sos = [&](uint8_t ss, uint8_t se, bool include_dht) {
            std::vector<uint8_t> j = {
                0xFF, 0xD8,
                0xFF, 0xC3, 0x00, 0x0B, 8, 0, 1, 0, 1, 1, 1, 0x11, 0
            };
            if (include_dht) {
                j.insert(j.end(), {0xFF, 0xC4, 0x00, 0x14, 0x00, 1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0x00});
            }
            j.insert(j.end(), {0xFF, 0xDA, 0x00, 0x08, 1, 1, 0x00, ss, se, 0});
            return j;
        };
        if (!expect_err(make_sof3_bad_sos(0, 0, true), litejpeg::ErrorCode::InvalidHeader, "SOF3 ss=0")) return false;
        if (!expect_err(make_sof3_bad_sos(8, 0, true), litejpeg::ErrorCode::InvalidHeader, "SOF3 ss=8")) return false;
        if (!expect_err(make_sof3_bad_sos(1, 1, true), litejpeg::ErrorCode::InvalidHeader, "SOF3 se=1")) return false;
        if (!expect_err(make_sof3_bad_sos(1, 0, false), litejpeg::ErrorCode::InvalidHuffmanTable, "SOF3 no DHT")) return false;

        // SOF3 missing entropy payload -> TruncatedInput
        std::vector<uint8_t> trunc_sof3 = make_sof3_bad_sos(1, 0, true);
        if (!expect_err(trunc_sof3, litejpeg::ErrorCode::TruncatedInput, "SOF3 truncated")) return false;

        // SOF3 scale != 1:1 -> UnsupportedFeature
        std::vector<uint8_t> px(64);
        auto s = litejpeg::HostSurface::from_packed(px.data(), px.size(), 1, 1, 1, litejpeg::PixelFormat::Gray8);
        if (dec.decode(trunc_sof3, s, litejpeg::DecodeOptions{}.with_format(litejpeg::PixelFormat::Gray8)
                                                                .with_scale(litejpeg::ScaleFactor::Scale1_2)).code !=
            litejpeg::ErrorCode::UnsupportedFeature) {
            std::cerr << "\nFAIL SOF3 scaled not rejected!\n";
            return false;
        }

        // SOF9 empty / truncated entropy -> TruncatedInput
        std::vector<uint8_t> trunc_sof9 = {0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x43, 0x00};
        trunc_sof9.insert(trunc_sof9.end(), 64, 1);
        trunc_sof9.insert(trunc_sof9.end(), {
            0xFF, 0xC9, 0x00, 0x0B, 8, 0, 1, 0, 1, 1, 1, 0x11, 0,
            0xFF, 0xDA, 0x00, 0x08, 1, 1, 0x00, 0, 63, 0
        });
        if (!expect_err(trunc_sof9, litejpeg::ErrorCode::TruncatedInput, "SOF9 empty entropy")) return false;
        trunc_sof9.push_back(0x12);
        if (!expect_err(trunc_sof9, litejpeg::ErrorCode::TruncatedInput, "SOF9 1-byte truncated")) return false;

        // SOF10 invalid Ss/Se -> InvalidHeader
        std::vector<uint8_t> bad_sof10 = {0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x43, 0x00};
        bad_sof10.insert(bad_sof10.end(), 64, 1);
        bad_sof10.insert(bad_sof10.end(), {
            0xFF, 0xCA, 0x00, 0x0B, 8, 0, 8, 0, 8, 1, 1, 0x11, 0,
            0xFF, 0xDA, 0x00, 0x08, 1, 1, 0x00, 5, 2, 0
        });
        if (!expect_err(bad_sof10, litejpeg::ErrorCode::InvalidHeader, "SOF10 Ss>Se")) return false;
    }

    dec.reclaim();
    if (alloc.live_count() != 0) {
        std::cerr << "\nFAIL: leak after adversarial bombs\n";
        return false;
    }
    std::cout << "PASS (all bombs cleanly rejected with 0 leaks)\n";
    return true;
}

bool test_memory_reclamation(const std::vector<uint8_t>& small_jpg,
                             const std::vector<uint8_t>& large_4k_jpg) {
    std::cout << "[Durability] MemoryPolicy burst reclamation & zero_on_reclaim... ";
    CountingGuardAllocator alloc;
    litejpeg::MemoryPolicy pol{};
    pol.soft_retain_bytes = 512ULL * 1024ULL; // 512 KB steady-state retain
    pol.hard_limit_bytes  = 256ULL * 1024ULL * 1024ULL;
    pol.zero_on_reclaim   = true;

    litejpeg::Decoder dec(&alloc, pol);

    auto decode_one = [&](const std::vector<uint8_t>& jpg) -> bool {
        litejpeg::ImageInfo info{};
        litejpeg::DecodeOptions opt{};
        opt.force_backend = litejpeg::BackendId::Scalar;
        if (!dec.probe_header(jpg, info, opt).ok()) return false;
        std::vector<uint8_t> dst(static_cast<size_t>(info.width) * info.height * 3);
        litejpeg::HostSurface surf = litejpeg::HostSurface::from_packed(
            dst.data(), dst.size(), info.width, info.height, info.width * 3, litejpeg::PixelFormat::RGB24);
        return dec.decode(jpg, surf, opt).ok();
    };

    if (!decode_one(small_jpg)) return false;
    auto fp_small = dec.query_memory_footprint();
    if (fp_small.owned_retained_bytes > pol.soft_retain_bytes) {
        std::cerr << "\nFAIL: small decode exceeded soft_retain_bytes\n";
        return false;
    }

    // 4K burst allocates > 10 MB coefficients as burst slabs, which MUST free immediately after decode!
    if (!decode_one(large_4k_jpg)) return false;
    auto fp_after_burst = dec.query_memory_footprint();
    if (fp_after_burst.owned_in_use_bytes != 0 ||
        fp_after_burst.owned_retained_bytes > pol.soft_retain_bytes ||
        fp_after_burst.peak_owned_bytes <= pol.soft_retain_bytes) {
        std::cerr << "\nFAIL: burst slabs not reclaimed immediately after 4K decode! retained="
                  << fp_after_burst.owned_retained_bytes << " peak=" << fp_after_burst.peak_owned_bytes << "\n";
        return false;
    }

    dec.reclaim();
    auto fp_reclaimed = dec.query_memory_footprint();
    if (fp_reclaimed.owned_retained_bytes != 0 || alloc.live_count() != 0) {
        std::cerr << "\nFAIL: reclaim() left live allocations!\n";
        return false;
    }
    std::cout << "PASS (peak=" << (fp_after_burst.peak_owned_bytes >> 20)
              << " MiB -> post-burst retained=" << (fp_after_burst.owned_retained_bytes >> 10)
              << " KiB -> post-reclaim=0)\n";
    return true;
}

extern "C" {
static void* c_alloc_bridge(void* ctx, size_t bytes, size_t align) {
    return static_cast<CountingGuardAllocator*>(ctx)->allocate(bytes, align);
}
static void c_free_bridge(void* ctx, void* ptr, size_t bytes, size_t align) {
    static_cast<CountingGuardAllocator*>(ctx)->deallocate(ptr, bytes, align);
}
}

bool test_c_abi(const std::vector<uint8_t>& jpg) {
    std::cout << "[Durability] C11 ABI smoke & leak check... ";
    if (lj_abi_version() != LITEJPEG_ABI_VERSION) return false;

    CountingGuardAllocator alloc;
    lj_allocator_t ca{sizeof(lj_allocator_t), &alloc, c_alloc_bridge, c_free_bridge};
    lj_memory_policy_t pol{};
    lj_memory_policy_init(&pol);

    std::unique_ptr<lj_decoder_t, decltype(&lj_decoder_destroy)> owner(lj_decoder_create(&ca, &pol), lj_decoder_destroy);
    auto* dec = owner.get();
    if (!dec) return false;

    lj_decode_options_t opt{};
    lj_decode_options_init(&opt);
    lj_image_info_t info{};
    info.struct_size = sizeof(info);

    auto pr = lj_probe_header(dec, jpg.data(), jpg.size(), &opt, &info);
    if (pr.error_code != 0) return false;

    size_t req_bytes = 0, req_align = 0;
    if (lj_query_required_scratch(dec, jpg.data(), jpg.size(), &opt, &req_bytes, &req_align).error_code != 0)
        return false;

    std::vector<uint8_t> dst(static_cast<size_t>(info.width) * info.height * 3);
    std::vector<uint8_t> scratch(req_bytes);
    auto dr = lj_decode_host_with_scratch(dec, jpg.data(), jpg.size(), dst.data(), dst.size(),
                                          info.width * 3, scratch.data(), scratch.size(), &opt, &info);
    if (dr.error_code != 0) return false;

    lj_memory_footprint_t fp{sizeof(lj_memory_footprint_t), 0,0,0,0,0};
    if (lj_query_memory_footprint(dec, &fp).error_code != 0) return false;

    lj_decoder_reclaim(dec);
    owner.reset();

    if (alloc.live_count() != 0 || alloc.live_bytes() != 0) {
        std::cerr << "\nFAIL: C ABI leaked " << alloc.live_count() << " allocations!\n";
        return false;
    }
    std::cout << "PASS (0 leaks)\n";
    return true;
}

bool test_c_initializers() {
    lj_decode_options_t opt{};
    std::memset(&opt, 0xa5, sizeof(opt));
    lj_decode_options_init(&opt);
    if (opt.struct_size != sizeof(opt) || opt.scale != 1 || opt.strict_bit_exact_mode != 1) return false;

    lj_decoder_config_t cfg{};
    std::memset(&cfg, 0xa5, sizeof(cfg));
    lj_decoder_config_init(&cfg);
    if (cfg.struct_size != sizeof(cfg) || cfg.gpu_device_id != -1 ||
        cfg.gpu_blocking_sync != 1u || cfg.vulkan_prefer_discrete != 1u ||
        cfg.enable_nvjpeg != 0u || cfg.enable_cuda_compute != 0u ||
        cfg.enable_vulkan_compute != 0u || cfg.enable_videotoolbox != 0u) {
        return false;
    }

    cfg.struct_size = sizeof(cfg) - 1u;
    if (lj_decoder_create_ex(nullptr, nullptr, &cfg) != nullptr) return false;
    return true;
}

bool test_extended_c_abi(const std::vector<uint8_t>& jpeg) {
    auto fail = [](const char* step) {
        std::cerr << "FAIL extended C ABI: " << step << '\n';
        return false;
    };
    auto named = [](const char* name, const char* expected) {
        return name && expected && std::string_view(name) == expected;
    };
    for (uint32_t code = LJ_ERROR_OK; code <= LJ_ERROR_CANCELLED; ++code) {
        if (!named(lj_error_string(code), to_string(static_cast<ErrorCode>(code)))) return fail("error string");
    }
    for (uint8_t id = LJ_BACKEND_AUTO; id <= LJ_BACKEND_CUDA_COMPUTE; ++id) {
        if (!named(lj_backend_name(id), to_string(static_cast<BackendId>(id)))) return fail("backend name");
    }
    if (!named(lj_error_string(LJ_ERROR_TRUNCATED_INPUT), "TruncatedInput") ||
        !named(lj_backend_name(LJ_BACKEND_CUDA_COMPUTE), "CudaCompute") ||
        !named(lj_backend_name(UINT8_MAX), "Unknown") ||
        !named(lj_error_string(UINT32_MAX), "Unknown")) return fail("CUDA or unknown names");

    CountingGuardAllocator alloc;
    const lj_allocator_t bridge{sizeof(lj_allocator_t), &alloc, c_alloc_bridge, c_free_bridge};
    lj_decoder_config_t config{};
    lj_decoder_config_init(&config);
    if (config.struct_size != sizeof(config) || config.cpu_threads != 0 ||
        config.route_policy != LJ_ROUTE_BALANCED) return fail("config defaults");
    config.cpu_threads = 4;
    config.route_policy = LJ_ROUTE_BALANCED;
    std::unique_ptr<lj_decoder_t, decltype(&lj_decoder_destroy)> owner(
        lj_decoder_create_ex(&bridge, nullptr, &config), lj_decoder_destroy);
    auto* dec = owner.get();
    if (!dec || !test_c_initializers()) return fail("decoder creation and initializer prefixes");
    lj_runtime_capabilities_t caps{};
    caps.struct_size = sizeof(caps);
    if (lj_probe_capabilities(&caps).error_code || !caps.logical_cores ||
        !lj_is_backend_available(caps.best_cpu_backend) || lj_has_gpu(dec)) return fail("capabilities");
    lj_memory_policy_t policy{};
    lj_memory_policy_init(&policy);
    if (lj_decoder_set_memory_policy(dec, &policy).error_code ||
        lj_decoder_set_route_policy(dec, LJ_ROUTE_BALANCED).error_code) return fail("policies");

    Decoder scalar;
    ImageInfo cpp_info{};
    if (!scalar.probe_header(jpeg, cpp_info).ok()) return fail("C++ fixture probe");
    const auto planar_cpp = DecodeOptions::fast_planar_yuv().with_scale(ScaleFactor::Scale1_2)
        .with_backend(BackendId::Scalar);
    auto scalar_reference = [&](const DecodeOptions& opt, size_t alignment, std::vector<uint8_t>& pixels) {
        const auto layout = compute_output_layout(cpp_info, opt, alignment);
        pixels.assign(layout.total_bytes, kEdgeSentinel);
        auto surface = HostSurface::from_contiguous(pixels.data(), pixels.size(), layout);
        return scalar.decode(jpeg, surface, opt).ok();
    };

    lj_decode_options_t rgb{};
    lj_decode_options_init(&rgb);
    if (rgb.struct_size != sizeof(rgb) || rgb.strict_bit_exact_mode != 1) return fail("strict default");
    auto planar = rgb;
    planar.format = LJ_PIXEL_PLANAR_YCBCR8;
    planar.scale = LJ_SCALE_1_2;
    planar.upsample = LJ_UPSAMPLE_BOX;
    lj_image_info_t info{};
    info.struct_size = sizeof(info);
    if (lj_probe_header(dec, jpeg.data(), jpeg.size(), &planar, &info).error_code != LJ_ERROR_OK ||
        info.max_h_samp != 2 || info.max_v_samp != 2 || info.h_samp[0] != 2 || info.v_samp[0] != 2 ||
        info.h_samp[1] != 1 || info.v_samp[1] != 1 || info.h_samp[2] != 1 || info.v_samp[2] != 1)
        return fail("planar sampling metadata");
    const auto cpp_layout = compute_output_layout(cpp_info, planar_cpp, 32);
    lj_output_layout_t layout{};
    if (lj_compute_output_layout(&info, &planar, 32, &layout).error_code != LJ_ERROR_OK ||
        layout.format != LJ_PIXEL_PLANAR_YCBCR8 || layout.width != cpp_layout.width ||
        layout.height != cpp_layout.height || layout.num_planes != 3 || layout.num_planes != cpp_layout.num_planes ||
        layout.total_bytes != cpp_layout.total_bytes) return fail("planar layout");
    for (size_t i = 0; i < layout.num_planes; ++i) {
        const auto& plane = layout.planes[i];
        const auto& cpp = cpp_layout.planes[i];
        if (plane.width != cpp.width || plane.height != cpp.height || plane.offset_bytes != cpp.offset_bytes ||
            plane.stride_bytes != cpp.stride_bytes || plane.size_bytes != cpp.size_bytes) return fail("planar plane layout");
    }
    const auto& [y, cb, cr] = layout.planes;
    std::vector<uint8_t> reference, pixels(layout.total_bytes, kEdgeSentinel);
    if (!scalar_reference(planar_cpp, 32, reference)) return fail("planar scalar reference");
    auto decoded = lj_decode_planar_host(dec, jpeg.data(), jpeg.size(),
        pixels.data() + y.offset_bytes, y.size_bytes, y.stride_bytes,
        pixels.data() + cb.offset_bytes, cb.size_bytes, cb.stride_bytes,
        pixels.data() + cr.offset_bytes, cr.size_bytes, cr.stride_bytes, &planar, &info);
    if (decoded.error_code != LJ_ERROR_OK || decoded.output_validity != LJ_VALIDITY_COMPLETE_FULL_FRAME ||
        info.scaled_width != layout.width || info.scaled_height != layout.height ||
        pixels != reference) return fail("planar pixels");

    const auto rgb_cpp = DecodeOptions::bit_exact_rgb().with_backend(BackendId::Scalar);
    std::vector<uint8_t> rgb_reference, planar_reference;
    if (!scalar_reference(rgb_cpp, 1, rgb_reference) || !scalar_reference(planar_cpp, 1, planar_reference))
        return fail("batch scalar references");
    auto relaxed = rgb;
    relaxed.strict_bit_exact_mode = 0;
    auto bad_opt = relaxed;
    bad_opt.struct_size = sizeof(bad_opt) - 1u;
    // Undersized options fall back to defaults rather than honoring partial caller limits.
    bad_opt.max_block_visits = 0;
    lj_image_info_t bad_info{};
    bad_info.struct_size = sizeof(bad_info) - 1u;
    auto bad_tail = std::as_writable_bytes(std::span{&bad_info, 1});
    std::fill(bad_tail.begin() + static_cast<ptrdiff_t>(sizeof(bad_info.struct_size)), bad_tail.end(),
              std::byte{kEdgeSentinel});

    constexpr size_t batch_size = 6;
    std::array<std::vector<uint8_t>, batch_size> outputs;
    std::array<lj_batch_item_t, batch_size> items{};
    const lj_decode_options_t* options[]{&rgb, &rgb, &relaxed, &planar, &rgb, &bad_opt};
    for (size_t i = 0; i < items.size(); ++i) {
        outputs[i].assign(i == 3 ? planar_reference.size() : rgb_reference.size(), kEdgeSentinel);
        items[i] = {jpeg.data(), jpeg.size(), outputs[i].data(), outputs[i].size(), 0, options[i], nullptr, {}};
        items[i].result.error_code = UINT32_MAX;
    }
    items[1].src = nullptr;
    items[4].src_len = 3;
    items[5].out_info = &bad_info;
    constexpr uint32_t expected[]{LJ_ERROR_OK, LJ_ERROR_INVALID_ARGUMENT, LJ_ERROR_OK,
                                   LJ_ERROR_OK, LJ_ERROR_TRUNCATED_INPUT, LJ_ERROR_OK};
    std::array<size_t, batch_size> slots{0, 1, 2, 3, 4, 5};
    // Reverse the failures to check input order across preflight and decoder errors.
    for (size_t pass = 0; pass < 2; ++pass) {
        const auto first = lj_decode_batch_host(dec, items.data(), items.size());
        if (first.error_code != expected[slots[1]]) return fail("first batch error");
        for (size_t i = 0; i < items.size(); ++i) {
            const size_t slot = slots[i];
            const auto& result = items[i].result;
            if (result.struct_size != sizeof(lj_decode_result_t) || result.error_code != expected[slot])
                return fail("per-item batch result");
            if (result.error_code == LJ_ERROR_OK) {
                if (result.output_validity != LJ_VALIDITY_COMPLETE_FULL_FRAME ||
                    outputs[slot] != (slot == 3 ? planar_reference : rgb_reference)) return fail("valid batch pixels");
            } else if (result.output_validity != LJ_VALIDITY_NONE || !sentinel_intact(outputs[slot])) {
                return fail("invalid batch output");
            }
            std::fill(outputs[slot].begin(), outputs[slot].end(), kEdgeSentinel);
            items[i].result = {};
            items[i].result.error_code = UINT32_MAX;
        }
        std::swap(items[1], items[4]);
        std::swap(slots[1], slots[4]);
    }
    lj_output_layout_t bad_layout{};
    if (bad_info.struct_size != sizeof(bad_info) - 1u ||
        !std::all_of(bad_tail.begin() + static_cast<ptrdiff_t>(sizeof(bad_info.struct_size)), bad_tail.end(),
                     [](std::byte b) { return b == std::byte{kEdgeSentinel}; }) ||
        lj_compute_output_layout(&bad_info, &bad_opt, 1, &bad_layout).error_code != LJ_ERROR_INVALID_ARGUMENT ||
        bad_layout.num_planes != 0) return fail("undersized structure guards");

    lj_metadata_summary_t metadata{};
    metadata.struct_size = sizeof(metadata);
    MetadataSummary meta{};
    if (lj_probe_metadata(dec, jpeg.data(), jpeg.size(), &rgb, &metadata, nullptr, 0).error_code ||
        !scalar.probe_metadata(jpeg, meta).ok() || (metadata.has_jfif != 0u) != meta.has_jfif ||
        metadata.exif_orientation != meta.exif.orientation || metadata.icc_profile_bytes != meta.icc_profile_bytes)
        return fail("metadata");

    auto small_info = info;
    small_info.struct_size = sizeof(small_info) - 1u;
    if (lj_compute_output_layout(&small_info, &planar, 32, &layout).error_code != LJ_ERROR_INVALID_ARGUMENT) {
        return fail("undersized planar image info guard");
    }

    auto crop = rgb;
    crop.crop_x = 2;
    if (lj_compute_output_layout(&info, &crop, 1, &layout).error_code != LJ_ERROR_INVALID_ARGUMENT)
        return fail("empty crop with nonzero origin");
    crop.crop_y = 4;
    crop.crop_width = 11;
    crop.crop_height = 9;
    for (const auto fmt : {PixelFormat::NV12, PixelFormat::NV21}) {
        crop.format = static_cast<uint8_t>(fmt);
        auto cpp = DecodeOptions{}.with_format(fmt);
        cpp.region = {crop.crop_x, crop.crop_y, crop.crop_width, crop.crop_height};
        if (!scalar_reference(cpp, 1, reference) ||
            lj_compute_output_layout(&info, &crop, 1, &layout).error_code || layout.total_bytes != reference.size())
            return fail("crop layout");
        pixels.assign(layout.total_bytes, kEdgeSentinel);
        const auto& yp = layout.planes[0];
        const auto& uv = layout.planes[1];
        if (lj_decode_nv12_host(dec, jpeg.data(), jpeg.size(), fmt == PixelFormat::NV21,
            pixels.data(), yp.size_bytes, yp.stride_bytes, pixels.data()+uv.offset_bytes, uv.size_bytes,
            uv.stride_bytes, &crop, &info).error_code || pixels != reference) return fail("semi-planar crop");
        std::fill(pixels.begin(), pixels.end(), kEdgeSentinel);
        if (lj_decode_host(dec, jpeg.data(), jpeg.size(), pixels.data(), pixels.size(), 0, &crop, &info).error_code ||
            pixels != reference) return fail("contiguous semi-planar crop");
        std::fill(pixels.begin(), pixels.end(), kEdgeSentinel);
        lj_batch_item_t item{jpeg.data(), jpeg.size(), pixels.data(), pixels.size(), 0, &crop, nullptr, {}};
        if (lj_decode_batch_host(dec, &item, 1).error_code || pixels != reference) return fail("semi-planar batch");
    }
    uint8_t cancelled = 1;
    crop.cancel_fn = [](void* ctx) -> uint8_t { return *static_cast<uint8_t*>(ctx); };
    crop.cancel_ctx = &cancelled;
    if (lj_decode_host(dec, jpeg.data(), jpeg.size(), pixels.data(), pixels.size(), 0, &crop, nullptr).error_code !=
        LJ_ERROR_CANCELLED) return fail("cancel callback");

    size_t required = 0, alignment = 0;
    if (lj_query_required_scratch(dec, jpeg.data(), jpeg.size(), &planar, &required, &alignment).error_code ||
        lj_compute_output_layout(&info, &planar, 32, &layout).error_code ||
        !scalar_reference(planar_cpp, 32, reference)) return fail("planar scratch query");
    pixels.assign(layout.total_bytes, kEdgeSentinel);
    std::vector<uint8_t> scratch(required);
    if (lj_decode_planar_host_with_scratch(dec, jpeg.data(), jpeg.size(),
        pixels.data(), y.size_bytes, y.stride_bytes, pixels.data()+cb.offset_bytes, cb.size_bytes, cb.stride_bytes,
        pixels.data()+cr.offset_bytes, cr.size_bytes, cr.stride_bytes, scratch.data(), required, &planar, nullptr).error_code ||
        pixels != reference) return fail("planar scratch");

    lj_coeff_output_t coeff{};
    CoeffOutput expected_coeff{};
    std::array<std::vector<int16_t>, 3> quantized, expected_blocks;
    for (unsigned i = 0; i < 3; ++i) {
        const auto& c = cpp_info.components[i];
        const size_t blocks = size_t(c.mcu_blocks_h) * c.mcu_blocks_v;
        quantized[i].resize(64 * blocks);
        expected_blocks[i].resize(64 * blocks);
        coeff.planes[i] = {quantized[i].data(), blocks, 0, 0};
        expected_coeff.planes[i] = {expected_blocks[i].data(), blocks};
    }
    if (lj_decode_coefficients(dec, jpeg.data(), jpeg.size(), &coeff, &rgb, &info).error_code ||
        !scalar.decode_coefficients(jpeg, expected_coeff).ok() || coeff.num_planes != 3 ||
        quantized != expected_blocks) return fail("coefficients");
    owner.reset();
    if (!alloc.total_allocs() || alloc.live_count() != 0 || alloc.live_bytes() != 0) return fail("allocator accounting");
    std::cout << "[Durability] Extended C ABI layout, mixed batch and struct_size guards: PASS (0 LSB, 0 leaks)\n";
    return true;
}

bool test_session_lifecycle(const std::vector<uint8_t>& jpeg) {
    Decoder scalar;
    ImageInfo info{};
    const auto opt = DecodeOptions::bit_exact_rgb().with_backend(BackendId::Scalar);
    if (!scalar.probe_header(jpeg, info).ok()) return false;
    const auto layout = compute_output_layout(info, opt);
    std::vector<uint8_t> reference(layout.total_bytes, kEdgeSentinel);
    auto host = HostSurface::from_contiguous(reference.data(), reference.size(), layout);
    if (!scalar.decode(jpeg, host, opt).ok()) return false;

    struct Case { uint32_t threads; bool gpu; bool explicit_close; };
    for (const auto [threads, gpu, explicit_close] : {Case{1, false, true}, Case{4, false, false}, Case{4, true, true}}) {
        CountingGuardAllocator alloc;
        {
            const SessionConfig config{.cpu_threads = threads, .enable_nvjpeg = gpu,
                .enable_cuda_compute = gpu, .route_policy = RoutePolicy::MinLatency, .allocator = &alloc};
            Session session(config);
            auto* exec = session.executor();
            auto* nv = session.nvjpeg();
            auto* cuda = session.cuda_compute();
            IGpuBackend* primary = nv ? static_cast<IGpuBackend*>(nv) : cuda;
            if (!exec || exec->max_concurrency() != threads || exec->supports_concurrent_workers() != (threads > 1) ||
                (exec == inline_executor()) != (threads == 1) || session.decoder().route_policy() != config.route_policy ||
                &session.capabilities() != &probe_runtime_capabilities() || session.primary_gpu() != primary ||
                (!gpu && (nv || cuda)) || (nv && !nv->is_available()) || (cuda && !cuda->is_available())) {
                std::cerr << "FAIL Session setup threads=" << threads << " gpu=" << gpu << '\n';
                return false;
            }
            std::array<BatchItem, 6> items{};
            std::array<std::vector<uint8_t>, items.size()> outputs;
            for (size_t i = 0; i < items.size(); ++i) {
                auto& pixels = outputs[i];
                pixels.assign(layout.total_bytes, kEdgeSentinel);
                items[i] = {jpeg, HostSurface::from_contiguous(pixels.data(), pixels.size(), layout), DecodeOptions{}};
            }
            session.decoder().decode_batch(items);
            for (size_t i = 0; i < items.size(); ++i) {
                if (!items[i].result.ok() || outputs[i] != reference) {
                    std::cerr << "FAIL Session batch threads=" << threads << " gpu=" << gpu << '\n';
                    return false;
                }
            }
            if (!alloc.total_allocs()) return false;
            if (explicit_close) {
                session.close();
                session.close();
                if (alloc.live_count() != 0 || alloc.live_bytes() != 0 || session.executor() ||
                    session.primary_gpu() || session.nvjpeg() || session.cuda_compute()) {
                    std::cerr << "FAIL Session double close threads=" << threads << " gpu=" << gpu << '\n';
                    return false;
                }
            }
        }
        if (alloc.live_count() != 0 || alloc.live_bytes() != 0) {
            std::cerr << "FAIL Session destruction threads=" << threads << " gpu=" << gpu << '\n';
            return false;
        }
    }
    std::cout << "[Durability] Session inline, thread pool and GPU-enabled lifecycle: PASS (0 LSB, 0 leaks)\n";
    return true;
}

bool test_multithread_durability(const std::vector<uint8_t>& odd31,
                                 const std::vector<uint8_t>& tex1080,
                                 const std::vector<uint8_t>& tex1080_rst,
                                 const std::vector<uint8_t>& edges512) {
    std::cout << "[Durability] Multi-thread (RST + Pipelined + decode_batch + OOM fallback)... ";
    CountingGuardAllocator alloc;
    litejpeg::MemoryPolicy pol{};
    pol.soft_retain_bytes = 16ULL << 20;
    litejpeg::ThreadPoolExecutor exec(4);

    {
        litejpeg::Decoder dec(&alloc, pol, &exec);
        std::vector<uint8_t> dst1080(1920u * 1080u * 3u);
        litejpeg::HostSurface s1080 = litejpeg::HostSurface::from_packed(
            dst1080.data(), dst1080.size(), 1920, 1080, 1920 * 3u, litejpeg::PixelFormat::RGB24);

        if (!dec.decode(tex1080, s1080).ok()) {
            std::cerr << "\nFAIL MT pipelined decode!\n";
            return false;
        }
        if (!dec.decode(tex1080_rst, s1080).ok()) {
            std::cerr << "\nFAIL MT RST-parallel decode!\n";
            return false;
        }

        // Batch decode with mixed sizes & one intentionally truncated buffer
        std::vector<uint8_t> b0(31u * 33u * 3u), b1(512u * 512u * 3u), b2(1920u * 1080u * 3u), b3(31u * 33u * 3u);
        std::vector<uint8_t> trunc_odd(odd31.begin(), odd31.begin() + static_cast<std::ptrdiff_t>(std::max<size_t>(odd31.size() / 2, 16u)));
        litejpeg::BatchItem items[4]{
            {odd31,       litejpeg::HostSurface::from_packed(b0.data(), b0.size(), 31, 33, 31 * 3u, litejpeg::PixelFormat::RGB24)},
            {edges512,    litejpeg::HostSurface::from_packed(b1.data(), b1.size(), 512, 512, 512 * 3u, litejpeg::PixelFormat::RGB24)},
            {tex1080_rst, litejpeg::HostSurface::from_packed(b2.data(), b2.size(), 1920, 1080, 1920 * 3u, litejpeg::PixelFormat::RGB24)},
            {trunc_odd,   litejpeg::HostSurface::from_packed(b3.data(), b3.size(), 31, 33, 31 * 3u, litejpeg::PixelFormat::RGB24)}
        };
        dec.decode_batch(items);
        if (!items[0].result.ok() || !items[1].result.ok() || !items[2].result.ok() || items[3].result.ok()) {
            std::cerr << "\nFAIL MT decode_batch result contract mismatch!\n";
            return false;
        }

        // Tight memory limit that denies MT parallel pre-alloc and cleanly falls back to 1T streaming
        litejpeg::DecodeOptions tight{};
        tight.limits.max_memory_bytes = 256ULL << 10;
        if (!dec.decode(tex1080, s1080, tight).ok()) {
            std::cerr << "\nFAIL MT -> 1T fallback under tight max_memory_bytes!\n";
            return false;
        }
        dec.reclaim();
    }

    if (alloc.live_count() != 0 || alloc.live_bytes() != 0) {
        std::cerr << "\nFAIL MT leaked " << alloc.live_count() << " allocations!\n";
        return false;
    }
    // Verify borrowed executor was NOT closed by ~Decoder()
    if (!exec.supports_concurrent_workers()) {
        std::cerr << "\nFAIL Decoder closed borrowed executor!\n";
        return false;
    }
    std::cout << "PASS (0 leaks, executor lifetime preserved)\n";
    return true;
}

bool test_cpu_planar_streaming_durability(const std::vector<uint8_t>& jpeg,
                                          const std::vector<uint8_t>& odd_jpeg) {
    using namespace litejpeg;
    CountingGuardAllocator alloc;
    Decoder dec(&alloc);
    for (auto backend : {BackendId::Sse41, BackendId::Avx2, BackendId::Avx512, BackendId::Neon}) {
        if (!is_backend_available_on_host(backend)) continue;
        for (auto scale : {ScaleFactor::Scale1_1, ScaleFactor::Scale1_2, ScaleFactor::Scale1_4, ScaleFactor::Scale1_8}) {
            DecodeOptions opt{};
            opt.force_backend = backend;
            opt.format = PixelFormat::PlanarYCbCr8;
            opt.scale = scale;
            for (const auto* input : {&jpeg, &odd_jpeg}) {
                ScratchRequirement req{};
                const auto query = dec.query_required_scratch(*input, opt, req);
                if (query.code == ErrorCode::BackendUnavailable) break;
                ImageInfo info{};
                if (!query.ok() || !dec.probe_header(*input, info, opt).ok() || info.num_components != 3) return false;
                std::vector<uint8_t> scratch(req.bytes);
                HostSurface dst{};
                dst.format = opt.format;
                dst.num_planes = 3;
                std::vector<uint8_t> pixels[3];
                const auto layout = compute_output_layout(info, opt);
                for (size_t c = 0; c < 3; ++c) {
                    const auto& comp = layout.planes[c];
                    const size_t stride = comp.width + 7u;
                    pixels[c].assign(stride * comp.height, kEdgeSentinel);
                    dst.planes[c] = {pixels[c].data(), pixels[c].size(), stride, comp.width, comp.height};
                }

                auto rejected = dst;
                auto& cr = rejected.planes[2];
                cr.size_bytes = (cr.height - 1u) * cr.stride_bytes + cr.width - 1u;
                if (dec.decode_with_scratch(*input, rejected, scratch, opt).code != ErrorCode::OutputBufferTooSmall)
                    return false;
                for (const auto& plane : pixels) {
                    if (!sentinel_intact(plane)) return false;
                }
                unsigned checks = 0;
                const auto cancel = opt.with_cancel_callback([](void* ctx) noexcept {
                    return ++*static_cast<unsigned*>(ctx) == 3;
                }, &checks);
                if (dec.decode_with_scratch(*input, dst, scratch, cancel).code != ErrorCode::Cancelled) return false;
                const auto dr = dec.decode_with_scratch(*input, dst, scratch, opt);
                if (!dr.ok() || dr.actual_backend != backend) {
                    std::cerr << "FAIL planar scratch decode width=" << info.width << " backend=" << int(backend)
                              << " actual=" << int(dr.actual_backend) << " code=" << int(dr.code) << "\n";
                    return false;
                }
                for (const auto& plane : dst.planes) {
                    for (uint32_t y = 0; y < plane.height; ++y) {
                        const auto* row = plane.data + y * plane.stride_bytes;
                        if (!sentinel_intact({row + plane.width, plane.stride_bytes - plane.width})) return false;
                    }
                }
            }
        }
    }
    dec.close();
    return alloc.live_count() == 0 && alloc.live_bytes() == 0;
}

bool test_error_output_validity_and_scratch_guards(const std::vector<uint8_t>& jpeg) {
    using namespace litejpeg;
    std::cout << "[Durability] Error OutputValidity::None & scratch arg guards... ";
    auto fail = [](const char* what) -> bool {
        std::cout << "FAIL (" << what << ")\n";
        return false;
    };
    Decoder dec;
    ImageInfo info{};
    ImageInfo err_info{};
    const DecodeOptions base = DecodeOptions::bit_exact_rgb();
    if (!dec.probe_header(jpeg, info, base).ok()) return fail("initial probe_header");
    const auto layout = compute_output_layout(info, base);
    std::vector<uint8_t> px(layout.total_bytes, kEdgeSentinel);
    auto surf = HostSurface::from_contiguous(px.data(), px.size(), layout);

    std::vector<uint8_t> trunc(
        jpeg.begin(), jpeg.begin() + static_cast<ptrdiff_t>(std::min<size_t>(jpeg.size(), 16u)));
    auto lim_opt = base;
    lim_opt.limits.max_width = 1u;

    if (auto r = dec.probe_header(trunc, err_info, base); r.ok() || r.output.validity != OutputValidity::None)
        return fail("probe_header(trunc)");
    if (auto r = dec.probe_header(jpeg, err_info, lim_opt); r.ok() || r.output.validity != OutputValidity::None)
        return fail("probe_header(limit)");
    struct MemStream {
        const uint8_t* p; size_t n; size_t pos;
        static int64_t read(void* ctx, uint8_t* dst, size_t cap) noexcept {
            auto* s = static_cast<MemStream*>(ctx);
            const size_t avail = s->n - s->pos;
            const size_t k = std::min(avail, cap);
            if (k) std::memcpy(dst, s->p + s->pos, k);
            s->pos += k;
            return static_cast<int64_t>(k);
        }
    } ms{trunc.data(), trunc.size(), 0};
    if (auto r = dec.probe_stream({&ms, MemStream::read}, err_info, base); r.ok() || r.output.validity != OutputValidity::None)
        return fail("probe_stream");
    ms = {trunc.data(), trunc.size(), 0};
    if (auto r = dec.decode_stream({&ms, MemStream::read}, surf, base); r.ok() || r.output.validity != OutputValidity::None)
        return fail("decode_stream");
    if (auto r = dec.decode(trunc, surf, base); r.ok() || r.output.validity != OutputValidity::None)
        return fail("decode");
    if (auto r = dec.decode_with_scratch(jpeg, surf, {}, base); r.ok() || r.output.validity != OutputValidity::None)
        return fail("decode_with_scratch");

    OutputSurface osurf{};
    osurf.kind = OutputKind::Host;
    osurf.host = surf;
    if (auto r = dec.decode_surface(trunc, osurf, base); r.ok() || r.output.validity != OutputValidity::None)
        return fail("decode_surface");

    std::array<BatchItem, 2> items{{{{trunc.data(), trunc.size()}, surf, base}, {{jpeg.data(), jpeg.size()}, surf, lim_opt}}};
    dec.decode_batch(items);
    for (const auto& it : items) {
        if (it.result.ok() || it.result.output.validity != OutputValidity::None) return fail("decode_batch");
    }
    DeviceSurface bad_dev{};
    std::array<DeviceBatchItem, 1> ditems{{{{trunc.data(), trunc.size()}, bad_dev, base}}};
    dec.decode_batch_device(ditems);
    if (ditems[0].result.ok() || ditems[0].result.output.validity != OutputValidity::None)
        return fail("decode_batch_device");

    lj_decoder_t* cdec = lj_decoder_create(nullptr, nullptr);
    if (!cdec) return fail("lj_decoder_create");
    lj_decode_options_t copt{};
    lj_decode_options_init(&copt);
    const auto planar_opt = DecodeOptions::bit_exact_rgb().with_format(PixelFormat::PlanarYCbCr8);
    const auto pl_layout = compute_output_layout(info, planar_opt);
    if (pl_layout.num_planes != 3u || pl_layout.total_bytes == 0u) return fail("pl_layout");
    std::vector<uint8_t> py(pl_layout.planes[0].size_bytes, kEdgeSentinel);
    std::vector<uint8_t> pcb(pl_layout.planes[1].size_bytes, kEdgeSentinel);
    std::vector<uint8_t> pcr(pl_layout.planes[2].size_bytes, kEdgeSentinel);

    std::array<uint8_t, 64> small_scratch{};
    const auto r_host_null_nz = lj_decode_host_with_scratch(cdec, jpeg.data(), jpeg.size(),
        px.data(), px.size(), 0, nullptr, 64u, &copt, nullptr);
    const auto r_host_small = lj_decode_host_with_scratch(cdec, jpeg.data(), jpeg.size(),
        px.data(), px.size(), 0, small_scratch.data(), small_scratch.size(), &copt, nullptr);
    const auto r_host_null_z = lj_decode_host_with_scratch(cdec, jpeg.data(), jpeg.size(),
        px.data(), px.size(), 0, nullptr, 0u, &copt, nullptr);
    const auto r_pl_null_nz = lj_decode_planar_host_with_scratch(cdec, jpeg.data(), jpeg.size(),
        py.data(), py.size(), 0, pcb.data(), pcb.size(), 0, pcr.data(), pcr.size(), 0, nullptr, 64u, &copt, nullptr);
    const auto r_pl_small = lj_decode_planar_host_with_scratch(cdec, jpeg.data(), jpeg.size(),
        py.data(), py.size(), 0, pcb.data(), pcb.size(), 0, pcr.data(), pcr.size(), 0,
        small_scratch.data(), small_scratch.size(), &copt, nullptr);
    const auto r_pl_null_z = lj_decode_planar_host_with_scratch(cdec, jpeg.data(), jpeg.size(),
        py.data(), py.size(), 0, pcb.data(), pcb.size(), 0, pcr.data(), pcr.size(), 0, nullptr, 0u, &copt, nullptr);
    lj_decoder_destroy(cdec);

    if (r_host_null_nz.error_code != LJ_ERROR_INVALID_ARGUMENT || r_host_null_nz.output_validity != LJ_VALIDITY_NONE)
        return fail("host(nullptr, 64)");
    if (r_host_small.error_code != LJ_ERROR_INSUFFICIENT_SCRATCH || r_host_small.output_validity != LJ_VALIDITY_NONE)
        return fail("host(small, 64)");
    if (r_host_null_z.error_code != LJ_ERROR_INSUFFICIENT_SCRATCH || r_host_null_z.output_validity != LJ_VALIDITY_NONE)
        return fail("host(nullptr, 0)");
    if (r_pl_null_nz.error_code != LJ_ERROR_INVALID_ARGUMENT || r_pl_null_nz.output_validity != LJ_VALIDITY_NONE)
        return fail("planar(nullptr, 64)");
    if (r_pl_small.error_code != LJ_ERROR_INSUFFICIENT_SCRATCH || r_pl_small.output_validity != LJ_VALIDITY_NONE)
        return fail("planar(small, 64)");
    if (r_pl_null_z.error_code != LJ_ERROR_INSUFFICIENT_SCRATCH || r_pl_null_z.output_validity != LJ_VALIDITY_NONE)
        return fail("planar(nullptr, 0)");
    if (!sentinel_intact(px) || !sentinel_intact(py) || !sentinel_intact(pcb) || !sentinel_intact(pcr))
        return fail("sentinel overwritten on error");
    std::cout << "PASS\n";
    return true;
}

bool test_nv12_and_orient_scratch_durability(const std::vector<uint8_t>& tex1080,
                                             const std::vector<uint8_t>& odd31) {
    using namespace litejpeg;
    std::cout << "[Durability] C NV12 scratch (0-alloc), streaming EXIF scratch, Decoder/Session moves... ";
    CountingGuardAllocator guard;
    lj_allocator_t calloc{sizeof(calloc), &guard,
        [](void* ctx, size_t n, size_t a) { return static_cast<CountingGuardAllocator*>(ctx)->allocate(n, a); },
        [](void* ctx, void* p, size_t n, size_t a) { static_cast<CountingGuardAllocator*>(ctx)->deallocate(p, n, a); }};
    lj_decoder_t* cdec = lj_decoder_create(&calloc, nullptr);
    if (!cdec) return false;

    for (const auto* sample : {&tex1080, &odd31}) {
        lj_image_info_t info{};
        info.struct_size = sizeof(info);
        if (lj_probe_header(cdec, sample->data(), sample->size(), nullptr, &info).error_code != LJ_ERROR_OK) {
            lj_decoder_destroy(cdec);
            return false;
        }
        for (uint8_t nv21 : {uint8_t{0}, uint8_t{1}}) {
            lj_decode_options_t opt{};
            lj_decode_options_init(&opt);
            opt.format = static_cast<uint8_t>(nv21 ? LJ_PIXEL_NV21 : LJ_PIXEL_NV12);
            lj_output_layout_t lay{};
            if (lj_compute_output_layout(&info, &opt, 16u, &lay).error_code != LJ_ERROR_OK) {
                lj_decoder_destroy(cdec);
                return false;
            }
            size_t req_bytes = 0, req_align = 0;
            if (lj_query_required_scratch(cdec, sample->data(), sample->size(), &opt, &req_bytes, &req_align).error_code != LJ_ERROR_OK) {
                lj_decoder_destroy(cdec);
                return false;
            }
            std::vector<uint8_t> scratch(req_bytes);
            std::vector<uint8_t> out_px(lay.total_bytes, kEdgeSentinel);

            auto cpu_opt = opt;
            cpu_opt.force_backend = LJ_BACKEND_SCALAR;
            std::vector<uint8_t> ref_px(lay.total_bytes, kEdgeSentinel);
            if (lj_decode_nv12_host(cdec, sample->data(), sample->size(), nv21,
                                    ref_px.data() + lay.planes[0].offset_bytes, lay.planes[0].size_bytes, lay.planes[0].stride_bytes,
                                    ref_px.data() + lay.planes[1].offset_bytes, lay.planes[1].size_bytes, lay.planes[1].stride_bytes,
                                    &cpu_opt, nullptr).error_code != LJ_ERROR_OK) {
                lj_decoder_destroy(cdec);
                return false;
            }

            const uint64_t allocs_before = guard.total_allocs();
            const lj_decode_result_t res = lj_decode_nv12_host_with_scratch(
                cdec, sample->data(), sample->size(), nv21,
                out_px.data() + lay.planes[0].offset_bytes, lay.planes[0].size_bytes, lay.planes[0].stride_bytes,
                out_px.data() + lay.planes[1].offset_bytes, lay.planes[1].size_bytes, lay.planes[1].stride_bytes,
                scratch.data(), scratch.size(), &opt, nullptr);
            if (res.error_code != LJ_ERROR_OK || guard.total_allocs() != allocs_before || out_px != ref_px) {
                std::cerr << "\nFAIL lj_decode_nv12_host_with_scratch err=" << res.error_code
                          << " allocs=" << (guard.total_allocs() - allocs_before) << "\n";
                lj_decoder_destroy(cdec);
                return false;
            }
        }
    }
    lj_decoder_destroy(cdec);

    // Move safety under CountingGuardAllocator (0 leaks) + streaming EXIF auto_orient 0-alloc
    {
        std::vector<uint8_t> exif_jpg = odd31;
        const uint8_t app1_orient6[20] = {
            0xFF, 0xE1, 0x00, 0x1E, 'E', 'x', 'i', 'f', 0x00, 0x00,
            'M', 'M', 0x00, 0x2A, 0x00, 0x00, 0x00, 0x08, 0x00, 0x01
        };
        std::vector<uint8_t> tagged;
        tagged.reserve(odd31.size() + 32u);
        tagged.insert(tagged.end(), odd31.begin(), odd31.begin() + 2u);
        tagged.insert(tagged.end(), app1_orient6, app1_orient6 + 20u);
        const uint8_t entry[12] = {0x01, 0x12, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01, 0x00, 0x06, 0x00, 0x00};
        tagged.insert(tagged.end(), entry, entry + 12u);
        tagged.insert(tagged.end(), odd31.begin() + 2u, odd31.end());

        Decoder d_src(&guard);
        ImageInfo einfo{};
        const auto oopt = DecodeOptions{}.with_auto_orient(true);
        if (!d_src.probe_header(tagged, einfo, oopt).ok() || einfo.exif_orientation != 6u) return false;
        ScratchRequirement ereq{};
        if (!d_src.query_required_scratch(tagged, oopt, ereq).ok()) return false;
        std::vector<uint8_t> escratch(ereq.bytes);
        const auto elay = compute_output_layout(einfo, oopt);
        std::vector<uint8_t> epx(elay.total_bytes);
        auto esurf = HostSurface::from_contiguous(epx.data(), epx.size(), elay);

        Decoder d_mv(std::move(d_src));
        const uint64_t before = guard.total_allocs();
        if (!d_mv.decode_with_scratch(tagged, esurf, escratch, oopt).ok() ||
            guard.total_allocs() != before) {
            std::cerr << "\nFAIL EXIF orient=6 0-alloc check\n";
            return false;
        }
        Session s_a(SessionConfig{.cpu_threads = 2, .allocator = &guard});
        Session s_b(std::move(s_a));
        s_b.close();
    }
    if (guard.live_count() != 0 || guard.live_bytes() != 0) {
        std::cerr << "\nFAIL durability move leak count=" << guard.live_count() << "\n";
        return false;
    }
    std::cout << "PASS (0 allocs, 0 leaks)\n";
    return true;
}

} // namespace

bool run_cpu_durability_tests(const CorpusSamples& samples) {
    const auto& [odd31, multi256, edges512, tex1080, tex1080rst, tex4k] = samples;
    for (auto backend : {litejpeg::BackendId::Scalar, litejpeg::BackendId::Sse41, litejpeg::BackendId::Avx2, litejpeg::BackendId::Avx512, litejpeg::BackendId::Neon}) {
        litejpeg::Decoder probe_dec;
        litejpeg::DecodeOptions opt{};
        opt.force_backend = backend;
        litejpeg::ScratchRequirement req{};
        if (probe_dec.query_required_scratch(odd31, opt, req).code == litejpeg::ErrorCode::BackendUnavailable) {
            std::cout << "[Durability] Skipping unavailable backend " << int(backend) << "\n";
            continue;
        }
        if (!test_oom_sweep(odd31, multi256, backend)) return false;
        if (!test_zero_alloc_scratch(odd31, multi256, backend)) return false;
        if (!test_dual_pattern_poison_infoleak(edges512, multi256, backend)) return false;
        if (!test_truncation_sweep(odd31, multi256, backend)) return false;
    }
    if (!test_cpu_planar_streaming_durability(tex1080, odd31)) {
        std::cerr << "FAIL planar streaming scratch or surface bounds\n";
        return false;
    }
    if (!test_adversarial_bombs()) return false;
    if (!test_memory_reclamation(odd31, tex4k)) return false;
    if (!test_c_abi(odd31)) return false;
    if (!test_extended_c_abi(odd31)) return false;
    if (!test_error_output_validity_and_scratch_guards(odd31)) return false;
    if (!test_nv12_and_orient_scratch_durability(tex1080, odd31)) return false;
    if (!test_session_lifecycle(odd31)) return false;
    if (!test_multithread_durability(odd31, tex1080, tex1080rst, edges512)) return false;
    return true;
}

} // namespace litejpeg::durability
