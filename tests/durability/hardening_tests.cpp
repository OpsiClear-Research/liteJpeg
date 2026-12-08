#include "durability.hpp"

#include "../support/alloc_guard.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <iostream>
#include <thread>
#include <memory>
#include "litejpeg/c_api.h"

namespace litejpeg::durability {

namespace {
using Bytes = std::vector<uint8_t>;

size_t marker_offset(const Bytes& data, uint8_t marker, size_t from = 2) {
    for (size_t i = from; i + 1 < data.size(); ++i)
        if (data[i] == 0xff && data[i + 1] == marker) return i;
    return data.size();
}

bool check_marker_api(Decoder& decoder, const Bytes& source) {
    for (bool big : {false, true}) {
        Bytes stream{255,216};
        auto append = [&](uint8_t marker, const Bytes& payload) {
            stream.insert(stream.end(), {255,marker,0,static_cast<uint8_t>(payload.size() + 2)});
            stream.insert(stream.end(), payload.begin(), payload.end());
        };
        Bytes exif{'E','x','i','f',0,0};
        const Bytes directory = big ? Bytes{'M','M',0,42,0,0,0,8,0,1,1,18,0,3,0,0,0,1,0,8,0,0} :
                                      Bytes{'I','I',42,0,8,0,0,0,1,0,18,1,3,0,1,0,0,0,8,0,0,0};
        exif.insert(exif.end(), directory.begin(), directory.end());
        exif.resize(exif.size() + 4);
        append(225, exif);
        constexpr char xmp[] = "http://ns.adobe.com/xap/1.0/";
        Bytes packet(xmp, xmp + sizeof(xmp));
        packet.insert(packet.end(), {'x','m','p'});
        append(225, packet);
        Bytes chunk{'I','C','C','_','P','R','O','F','I','L','E',0,2,2,8,9};
        append(226, chunk);
        chunk[12] = 1;
        chunk[14] = 6;
        chunk[15] = 7;
        append(226, chunk);
        append(254, {10,11,12});
        stream.insert(stream.end(), source.begin() + 2, source.end());
        MetadataSummary meta{};
        ImageInfo info{};
        uint8_t profile[4]{};
        if (!decoder.probe_header(stream, info).ok() || info.exif_orientation != 8 ||
            decoder.probe_metadata(stream, meta, std::span(profile, 3)).code != ErrorCode::OutputBufferTooSmall ||
            meta.icc_profile_bytes != 4 || !decoder.probe_metadata(stream, meta, profile).ok() ||
            !meta.has_icc_profile || meta.icc_chunk_count != 2 || !meta.has_comment || meta.comment_bytes != 3 ||
            !meta.has_xmp || meta.xmp_bytes != 3 || !meta.has_jfif || !meta.exif.present ||
            meta.exif.orientation != 8 || meta.exif.big_endian != big ||
            !std::equal(std::begin(profile), std::end(profile), Bytes{6,7,8,9}.begin())) return false;
        std::unique_ptr<lj_decoder_t, decltype(&lj_decoder_destroy)> c_decoder(
            lj_decoder_create(nullptr, nullptr), lj_decoder_destroy);
        lj_metadata_summary_t c_meta{};
        c_meta.struct_size = sizeof(c_meta);
        lj_image_info_t c_info{};
        c_info.struct_size = sizeof(c_info);
        uint8_t c_profile[4]{};
        if (lj_probe_header(c_decoder.get(), stream.data(), stream.size(), nullptr, &c_info).error_code ||
            c_info.exif_orientation != 8 ||
            lj_probe_metadata(c_decoder.get(), stream.data(), stream.size(), nullptr, &c_meta, c_profile, 3).error_code !=
                LJ_ERROR_OUTPUT_BUFFER_TOO_SMALL || c_meta.icc_profile_bytes != sizeof(c_profile) ||
            lj_probe_metadata(c_decoder.get(), stream.data(), stream.size(), nullptr, &c_meta, c_profile, 4).error_code ||
            !c_meta.has_jfif || !c_meta.exif_present || (c_meta.exif_big_endian != 0u) != big || c_meta.exif_orientation != 8 ||
            !c_meta.has_icc_profile || c_meta.icc_chunk_count != 2 || !c_meta.has_comment || c_meta.comment_bytes != 3 ||
            !c_meta.has_xmp || c_meta.xmp_bytes != 3 || !std::equal(std::begin(profile), std::end(profile), c_profile))
            return false;
        unsigned calls = 0;
        auto stop = [](void* ctx, uint8_t, std::span<const uint8_t>) noexcept {
            return ++*static_cast<unsigned*>(ctx) != 3;
        };
        if (!decoder.enumerate_markers(stream, stop, &calls).ok() || calls != 3) return false;
        stream.insert(stream.end() - 2, {255,254,0,3,42});
        unsigned comments = 0;
        auto visit = [](void* context, uint8_t marker, std::span<const uint8_t> payload) noexcept {
            if (marker == 254) *static_cast<unsigned*>(context) += static_cast<unsigned>(payload.size());
            return true;
        };
        if (!decoder.enumerate_markers(stream, visit, &comments).ok() || comments != 4 ||
            !decoder.probe_metadata(stream, meta).ok() || meta.comment_bytes != 4) return false;
        const auto icc = marker_offset(stream, 226);
        stream[icc + 4 + 12] = 1;
        if (decoder.probe_metadata(stream, meta).code != ErrorCode::InvalidHeader) return false;
    }
    return true;
}

bool check_frame_extensions(Decoder& decoder, const Bytes& source, bool progressive) {
    ImageInfo info{};
    if (!decoder.probe_header(source, info).ok()) return false;
    const auto layout = compute_output_layout(info);
    Bytes expected(layout.total_bytes), actual(layout.total_bytes);
    auto reference = HostSurface::from_contiguous(expected.data(), expected.size(), layout);
    auto dst = HostSurface::from_contiguous(actual.data(), actual.size(), layout);
    if (!decoder.decode(source, reference).ok()) return false;
    const size_t sof = marker_offset(source, progressive ? 194 : 192);
    const size_t sos = marker_offset(source, 218);
    if (source.size() - sof < 7 || source.size() - sos < 8) return false;
    size_t end = sos + 2 + source[sos + 3];
    while (end + 1 < source.size() && (source[end] != 255 || source[end + 1] == 0 ||
           (source[end + 1] >= 208 && source[end + 1] <= 215))) ++end;
    Bytes dnl = source;
    dnl[sof + 5] = dnl[sof + 6] = 0;
    if (decoder.probe_header(dnl, info).code != ErrorCode::InvalidHeader) return false;
    dnl.insert(dnl.begin() + static_cast<ptrdiff_t>(end), {255,220,0,4,source[sof + 5],source[sof + 6]});
    ScratchRequirement req{};
    if (!decoder.probe_header(dnl, info).ok() || info.height != layout.height ||
        !decoder.query_required_scratch(dnl, {}, req).ok()) return false;
    Bytes scratch(req.bytes);
    if (!decoder.decode_with_scratch(dnl, dst, scratch).ok() || actual != expected) return false;
    DecodeOptions limited{};
    limited.limits.max_height = info.height - 1;
    if (decoder.probe_header(dnl, info, limited).code != ErrorCode::LimitExceeded) return false;
    limited = {};
    limited.limits.max_block_visits = 0;
    if (decoder.probe_header(dnl, info, limited).code != ErrorCode::LimitExceeded) return false;
    dnl[end + 3] = 3;
    if (decoder.decode(dnl, dst).code != ErrorCode::InvalidHeader) return false;
    dnl[end + 3] = 4;
    dnl[end + 4] = dnl[end + 5] = 0;
    if (decoder.probe_header(dnl, info).code != ErrorCode::InvalidHeader) return false;
    dnl.resize(end + 5);
    if (decoder.probe_header(dnl, info).code != ErrorCode::TruncatedInput) return false;

    Bytes wide = source;
    const auto qt = marker_offset(wide, 219);
    if (wide.size() - qt < 69) return false;
    Bytes table{255,219,0,131,static_cast<uint8_t>(16 + wide[qt + 4])};
    for (size_t k = 0; k < 64; ++k) table.insert(table.end(), {0,wide[qt + 5 + k]});
    wide.erase(wide.begin() + static_cast<ptrdiff_t>(qt), wide.begin() + static_cast<ptrdiff_t>(qt + 69));
    wide.insert(wide.begin() + static_cast<ptrdiff_t>(qt), table.begin(), table.end());
    if (!progressive) {
        if (decoder.decode(wide, dst).code != ErrorCode::InvalidQuantTable) return false;
        const auto permissive = DecodeOptions{}.with_error_policy(ErrorPolicy::Permissive);
        if (!decoder.decode(wide, dst, permissive).ok() || actual != expected) return false;
        wide[marker_offset(wide, 192) + 1] = 193;
        // Exercise deferred height in the extended sequential process as well.
        Bytes extended = source;
        extended[sof + 1] = 193;
        extended[sof + 5] = extended[sof + 6] = 0;
        extended.insert(extended.begin() + static_cast<ptrdiff_t>(end), {255,220,0,4,source[sof + 5],source[sof + 6]});
        if (!decoder.decode(extended, dst).ok() || actual != expected) return false;
    }
    const auto decoded = decoder.decode(wide, dst);
    if (!decoded.ok() || actual != expected || !decoded.has_warning(WarningFlag::NonStandardDqt16Bit)) return false;

    if (progressive) {
        const size_t last = sos + 1u + source[sos + 3];
        for (unsigned value : {0x20u, 0x0eu, 0xeeu}) {
            Bytes bad = source;
            bad[last] = static_cast<uint8_t>(value);
            if (decoder.decode(bad, dst).code != ErrorCode::InvalidHeader) return false;
        }
        Bytes bad = source;
        bad[last - 2] = bad[last - 1] = 1;
        if (decoder.decode(bad, dst).code != ErrorCode::InvalidHeader) return false;
        const auto next = marker_offset(source, 218, last + 1);
        if (source.size() - next < 10) return false;
        Bytes ac = source;
        ac[next + 6] |= 0xf0;
        if (!decoder.decode(ac, dst).ok() || actual != expected) return false;
        ac[next + 6] |= 15;
        if (decoder.decode(ac, dst).code != ErrorCode::InvalidHuffmanTable) return false;
        Bytes ignored = source;
        ignored[sos + 6] |= 15;
        if (!decoder.decode(ignored, dst).ok() || actual != expected) return false;
    }
    for (const auto region : {DecodeRegion{1,0,0,0}, {0,1,0,0}, {0,0,0,1}, {0,0,1,0}, {UINT32_MAX,0,3,1}}) {
        const auto opt = DecodeOptions{}.with_region(region);
        if (decoder.probe_header(source, info, opt).code != ErrorCode::InvalidArgument ||
            decoder.query_required_scratch(source, opt, req).code != ErrorCode::InvalidArgument ||
            decoder.decode(source, dst, opt).code != ErrorCode::InvalidArgument) return false;
    }
    return true;
}
} // namespace

bool test_wave_b(const std::vector<uint8_t>& baseline, const std::vector<uint8_t>& progressive,
                 const std::vector<uint8_t>& restart) {
    test_support::CountingGuardAllocator alloc;
    {
        ThreadPoolExecutor pool(4);
        Decoder decoder(&alloc, {}, &pool);
        if (!check_marker_api(decoder, baseline) || !check_frame_extensions(decoder, baseline, false) ||
            !check_frame_extensions(decoder, progressive, true)) return false;
        for (const auto* jpeg : {&baseline, &progressive, &restart}) {
            ImageInfo info{};
            if (!decoder.probe_header(*jpeg, info).ok()) return false;
            const auto layout = compute_output_layout(info);
            Bytes pixels(layout.total_bytes);
            auto dst = HostSurface::from_contiguous(pixels.data(), pixels.size(), layout);
            std::atomic<bool> flag{true};
            std::atomic<unsigned> calls{0};
            auto callback = [](void* ctx) noexcept { return ++*static_cast<std::atomic<unsigned>*>(ctx) == 3; };
            for (const auto& opt : {DecodeOptions{}.with_cancel_flag(&flag), DecodeOptions{}.with_cancel_callback(callback, &calls)}) {
                const auto result = decoder.decode(*jpeg, dst, opt);
                if (result.code != ErrorCode::Cancelled || result.output.validity != OutputValidity::None ||
                    result.output.total_rows || result.output.valid_rows) return false;
            }
        }
        decoder.reclaim();
    }
    return !alloc.live_count() && !alloc.live_bytes();
}

bool test_p0_p1_hardening(const std::vector<uint8_t>& odd31,
                          const std::vector<uint8_t>& tex1080rst) {
    std::cout << "[Durability] P0/P1 hardening (options, JFIF limit, SOS order/td, 128K cap, close race)... ";
    test_support::CountingGuardAllocator alloc;
    litejpeg::MemoryPolicy pol{};
    pol.soft_retain_bytes = 16ULL << 20;

    {
        litejpeg::Decoder dec(&alloc, pol);
        std::vector<uint8_t> dst(31u * 33u * 3u);
        auto surf = litejpeg::HostSurface::from_packed(dst.data(), dst.size(), 31, 33, 31 * 3u, litejpeg::PixelFormat::RGB24);
        litejpeg::ImageInfo info{};

        // 1. Invalid ScaleFactor (0 / 3) rejected with InvalidArgument (no divide-by-zero)
        for (int bad_s : {0, 3}) {
            litejpeg::DecodeOptions bad_opt{};
            bad_opt.scale = static_cast<litejpeg::ScaleFactor>(bad_s);
            if (dec.probe_header(odd31, info, bad_opt).code != litejpeg::ErrorCode::InvalidArgument ||
                dec.decode(odd31, surf, bad_opt).code != litejpeg::ErrorCode::InvalidArgument) {
                std::cerr << "\nFAIL invalid scale " << bad_s << " not rejected!\n";
                return false;
            }
        }

        // 2. Unknown IDCT selector
        {
            litejpeg::DecodeOptions fast_opt{};
            fast_opt.idct = static_cast<litejpeg::IdctMode>(255);
            if (dec.probe_header(odd31, info, fast_opt).code != litejpeg::ErrorCode::InvalidArgument ||
                dec.decode(odd31, surf, fast_opt).code != litejpeg::ErrorCode::InvalidArgument) {
                std::cerr << "\nFAIL unknown IDCT mode not rejected!\n";
                return false;
            }
        }

        // 3. APP0 ("JFIF\0") bomb exceeding max_metadata_bytes -> LimitExceeded
        {
            std::vector<uint8_t> jfif_bomb = {
                0xFF, 0xD8,
                0xFF, 0xE0, 0x00, 0x42, 'J', 'F', 'I', 'F', 0x00
            };
            jfif_bomb.resize(jfif_bomb.size() + 59u, 0);
            jfif_bomb.push_back(0xFF); jfif_bomb.push_back(0xD9);
            litejpeg::DecodeOptions meta_opt{};
            meta_opt.limits.max_metadata_bytes = 32u;
            if (dec.probe_header(jfif_bomb, info, meta_opt).code != litejpeg::ErrorCode::LimitExceeded ||
                dec.decode(jfif_bomb, surf, meta_opt).code != litejpeg::ErrorCode::LimitExceeded) {
                std::cerr << "\nFAIL APP0 JFIF metadata limit bypass not caught!\n";
                return false;
            }
        }

        // 4. Reordered SOS components, missing component in scan, and SOF0 td>1 selector
        {
            auto make_minimal_3comp = [](bool use_td2, uint8_t ns, const uint8_t comps[3]) {
                std::vector<uint8_t> j = { 0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x43, 0x00 };
                j.insert(j.end(), 64u, 1u);
                std::vector<uint8_t> sof = {
                    0xFF, 0xC0, 0x00, 0x11, 8, 0, 8, 0, 8, 3,
                    1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0
                };
                j.insert(j.end(), sof.begin(), sof.end());
                std::vector<uint8_t> dht = {
                    0xFF, 0xC4, 0x00, 0x14, 0x00, 1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0x00,
                    0xFF, 0xC4, 0x00, 0x14, 0x10, 1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0x00
                };
                if (use_td2) {
                    std::vector<uint8_t> dht2 = {
                        0xFF, 0xC4, 0x00, 0x14, 0x02, 1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0x00
                    };
                    dht.insert(dht.end(), dht2.begin(), dht2.end());
                }
                j.insert(j.end(), dht.begin(), dht.end());
                j.push_back(0xFF); j.push_back(0xDA);
                const uint16_t sos_len = static_cast<uint16_t>(6u + 2u * ns);
                j.push_back(static_cast<uint8_t>(sos_len >> 8));
                j.push_back(static_cast<uint8_t>(sos_len & 0xFFu));
                j.push_back(ns);
                for (uint8_t s = 0; s < ns; ++s) {
                    j.push_back(comps[s]);
                    j.push_back(use_td2 && s == 0 ? 0x20 : 0x00);
                }
                j.push_back(0); j.push_back(63); j.push_back(0);
                j.push_back(0x00); j.push_back(0xFF); j.push_back(0xD9);
                return j;
            };
            std::vector<uint8_t> dst8(8u * 8u * 3u);
            auto s8 = litejpeg::HostSurface::from_packed(dst8.data(), dst8.size(), 8, 8, 8 * 3u, litejpeg::PixelFormat::RGB24);
            const uint8_t reord[3] = {2, 1, 3};
            const uint8_t single[3] = {1, 0, 0};
            const uint8_t normal[3] = {1, 2, 3};
            litejpeg::DecodeOptions scalar_opt{};
            scalar_opt.force_backend = litejpeg::BackendId::Scalar;

            if (dec.decode(make_minimal_3comp(false, 3, reord), s8, scalar_opt).code != litejpeg::ErrorCode::InvalidHeader) {
                std::cerr << "\nFAIL reordered SOS components not rejected!\n";
                return false;
            }
            if (dec.decode(make_minimal_3comp(false, 1, single), s8, scalar_opt).code != litejpeg::ErrorCode::InvalidHeader) {
                std::cerr << "\nFAIL missing scan component not rejected!\n";
                return false;
            }
            if (dec.decode(make_minimal_3comp(true, 3, normal), s8, scalar_opt).code != litejpeg::ErrorCode::InvalidHuffmanTable) {
                std::cerr << "\nFAIL SOF0 td=2 selector not rejected!\n";
                return false;
            }
        }
        dec.reclaim();
    }

    // 5. Tight 128 KiB limit on 4-thread RST decode: MT OOM rolls back checkpoint -> 1T succeeds & peak <= 128 KiB
    {
        litejpeg::ThreadPoolExecutor exec(4);
        litejpeg::Decoder dec(&alloc, pol, &exec);
        std::vector<uint8_t> dst1080(1920u * 1080u * 3u);
        auto s1080 = litejpeg::HostSurface::from_packed(dst1080.data(), dst1080.size(), 1920, 1080, 1920 * 3u, litejpeg::PixelFormat::RGB24);
        litejpeg::DecodeOptions tight{};
        tight.limits.max_memory_bytes = 128ULL << 10;
        if (!dec.decode(tex1080rst, s1080, tight).ok()) {
            std::cerr << "\nFAIL MT->1T checkpoint rollback under 128 KiB max_memory_bytes!\n";
            return false;
        }
        auto fp = dec.query_memory_footprint();
        if (fp.peak_owned_bytes > tight.limits.max_memory_bytes) {
            std::cerr << "\nFAIL arena peak_owned_bytes (" << fp.peak_owned_bytes
                      << ") exceeded tight limit (" << tight.limits.max_memory_bytes << ")!\n";
            return false;
        }
        dec.reclaim();
    }

    // 6. Concurrent ThreadPoolExecutor::close() vs in-flight parallel_for deadlock stress
    for (int iter = 0; iter < 64; ++iter) {
        litejpeg::ThreadPoolExecutor exec(4);
        std::atomic<uint32_t> sum{0};
        struct RaceCtx { std::atomic<uint32_t>* sum; } rctx{&sum};
        auto fn = [](void* p, uint32_t b, uint32_t e, uint32_t) noexcept {
            auto* rc = static_cast<RaceCtx*>(p);
            for (uint32_t i = b; i < e; ++i) {
                rc->sum->fetch_add(1u, std::memory_order_relaxed);
            }
        };
        std::thread caller([&]() {
            exec.parallel_for(64u, fn, &rctx);
        });
        exec.close();
        caller.join();
    }

    if (alloc.live_count() != 0 || alloc.live_bytes() != 0) {
        std::cerr << "\nFAIL P0/P1 test leaked allocations!\n";
        return false;
    }
    std::cout << "PASS (0 leaks, no deadlocks, cap enforced)\n";
    return true;
}

} // namespace litejpeg::durability
