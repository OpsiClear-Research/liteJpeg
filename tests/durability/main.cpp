#include "durability.hpp"

#include "../support/io.hpp"

#include <iostream>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: litejpeg_test_durability <corpus_dir>\n";
        return 1;
    }
    fs::path corpus_dir(argv[1]);
    using namespace litejpeg::durability;
    using litejpeg::test_support::load_corpus_file;

    const CorpusSamples samples{
        load_corpus_file(corpus_dir, "odd_31x33_420.jpg"),
        load_corpus_file(corpus_dir, "multiscan_256_420.jpg"),
        load_corpus_file(corpus_dir, "edges_512_420.jpg"),
        load_corpus_file(corpus_dir, "texture_1080p_q85_420.jpg"),
        load_corpus_file(corpus_dir, "texture_1080p_q85_420_rst_row.jpg"),
        load_corpus_file(corpus_dir, "texture_4k_q85_420.jpg"),
    };
    if (samples.odd31.empty() || samples.multi256.empty() || samples.edges512.empty() ||
        samples.tex1080.empty() || samples.tex1080rst.empty() || samples.tex4k.empty()) {
        std::cerr << "Missing expected corpus files in " << corpus_dir << "\n";
        return 1;
    }

    if (!test_wave_b(samples.odd31, load_corpus_file(corpus_dir, "wave_b/420_rst.jpg"), samples.tex1080rst)) {
        std::cerr << "Wave B durability failed\n";
        return 1;
    }
    if (!run_cpu_durability_tests(samples)) return 1;
    if (!run_gpu_durability_tests(samples)) return 1;
    if (!test_p0_p1_hardening(samples.odd31, samples.tex1080rst)) return 1;

    std::cout << "[Durability] ALL GATES PASSED\n";
    return 0;
}
