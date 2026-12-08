#include "correctness.hpp"

#include "../support/io.hpp"
#include "litejpeg/litejpeg.hpp"

#include <iostream>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: litejpeg_test_correctness <corpus_dir>\n";
        return 1;
    }
    fs::path corpus_dir(argv[1]);
    if (!fs::exists(corpus_dir)) {
        std::cerr << "Corpus dir does not exist: " << corpus_dir << "\n";
        return 1;
    }

    using namespace litejpeg::correctness;

    if (!run_cpu_primitive_tests()) return 1;

    litejpeg::Decoder dec;
    const auto files = litejpeg::test_support::list_corpus_jpegs(corpus_dir);
    const std::string backend_filter = (argc >= 3) ? argv[2] : "";
    if (!run_gpu_correctness_tests(corpus_dir, backend_filter)) return 1;
    if (!run_traffic_correctness_tests(corpus_dir, backend_filter)) return 1;
    if (backend_filter == "gpu" || backend_filter == "nvjpeg" ||
        backend_filter == "cuda" || backend_filter == "cuda_compute" ||
        backend_filter == "vulkan" || backend_filter == "vulkan_compute") return 0;

    return run_cpu_correctness_tests(dec, corpus_dir, files, backend_filter) ? 0 : 1;
}
