#pragma once

#include <cstdint>
#include <vector>

namespace litejpeg::durability {

struct CorpusSamples {
    std::vector<uint8_t> odd31;
    std::vector<uint8_t> multi256;
    std::vector<uint8_t> edges512;
    std::vector<uint8_t> tex1080;
    std::vector<uint8_t> tex1080rst;
    std::vector<uint8_t> tex4k;
};

bool run_cpu_durability_tests(const CorpusSamples& samples);
bool run_gpu_durability_tests(const CorpusSamples& samples);
bool test_wave_b(const std::vector<uint8_t>& baseline, const std::vector<uint8_t>& progressive,
                 const std::vector<uint8_t>& restart);
bool test_p0_p1_hardening(const std::vector<uint8_t>& odd31,
                          const std::vector<uint8_t>& tex1080rst);

} // namespace litejpeg::durability
