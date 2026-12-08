cmake_minimum_required(VERSION 3.24)
project(liteJpeg VERSION 0.1.0 LANGUAGES CXX C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(cmake/TargetISA.cmake)
include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(THREADS_PREFER_PTHREAD_FLAG TRUE)
find_package(Threads REQUIRED)

if(MSVC AND LITEJPEG_ENABLE_UBSAN)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
    set(LJ_TURBO_CRT_DLL OFF)
    set(LJ_TURBO_BUILD_TYPE "RelWithDebInfo")
else()
    set(LJ_TURBO_CRT_DLL ON)
    set(LJ_TURBO_BUILD_TYPE "${CMAKE_BUILD_TYPE}")
endif()

option(LITEJPEG_BUILD_TESTS "Build liteJpeg test suites (fetches libjpeg-turbo for differential oracle)" ON)
option(LITEJPEG_BUILD_BENCH "Build liteJpeg benchmark harness (fetches libjpeg-turbo)" ON)
option(LITEJPEG_BUILD_EXAMPLES "Build runnable C++20 and C11 API examples (zero external dependencies)" ON)
option(LITEJPEG_BUILD_SHARED "Build litejpeg as a shared library" OFF)
option(LITEJPEG_BUILD_FUZZER "Build libFuzzer decode target (Clang only)" OFF)
option(LITEJPEG_ENABLE_NVJPEG "Enable optional runtime-loaded NVIDIA nvJPEG backend (requires CUDA Toolkit runtime)" OFF)
option(LITEJPEG_ENABLE_VIDEOTOOLBOX "Enable optional runtime-loaded Apple VideoToolbox/ImageIO backend (macOS only)" OFF)

# ==============================================================================
# Core Library: litejpeg (ZERO external dependencies)
# ==============================================================================
set(LJ_CORE_SOURCES
    src/core/allocator.cpp
    src/core/thread_pool.cpp
    src/platform/hardware_caps.cpp
    src/backends/hw_probe.cpp
    src/backends/nvjpeg/nvjpeg_backend.cpp
    src/backends/cuda_compute/cuda_compute_backend.cpp
    src/backends/videotoolbox/videotoolbox_backend.cpp
    src/backends/vulkan_compute/vulkan_compute_backend.cpp
    src/core/tables.cpp
    src/core/parser.cpp
    src/runtime/decoder.cpp
    src/runtime/layout.cpp
    src/runtime/orientation.cpp
    src/runtime/session.cpp
    src/runtime/cpu_pipeline.cpp
    src/runtime/router.cpp
    src/runtime/c_api.cpp
    src/entropy/arith_decode.cpp
    src/entropy/lossless_decode.cpp
    src/entropy/huffman_tables.cpp
    src/entropy/fast_huffman.cpp
    src/entropy/scalar_decode.cpp
    src/kernels/scalar/scalar_kernels.cpp
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64|x64|X86_64|amd64)$")
    set(LJ_HAS_X86_SIMD TRUE)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|aarch64|arm64)$")
    set(LJ_HAS_ARM_NEON TRUE)
elseif(EMSCRIPTEN OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(wasm32|wasm64)$")
    check_cxx_compiler_flag("-msimd128" LJ_COMPILER_SUPPORTS_WASM128)
    if(LJ_COMPILER_SUPPORTS_WASM128)
        set(LJ_HAS_WASM_SIMD128 TRUE)
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(riscv64|riscv32)$")
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv32$")
        set(LJ_RVV_CANDIDATE_FLAG "-march=rv32gcv")
    else()
        set(LJ_RVV_CANDIDATE_FLAG "-march=rv64gcv")
    endif()
    check_cxx_compiler_flag("${LJ_RVV_CANDIDATE_FLAG}" LJ_COMPILER_SUPPORTS_RVV)
    if(LJ_COMPILER_SUPPORTS_RVV)
        set(LJ_HAS_RISCV_RVV TRUE)
    endif()
endif()

if(LJ_HAS_X86_SIMD)
    list(APPEND LJ_CORE_SOURCES
        src/kernels/x86/sse41_kernels.cpp
        src/kernels/x86/avx2_kernels.cpp
        src/kernels/x86/avx512_kernels.cpp
    )
    if(MSVC AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set_source_files_properties(src/kernels/x86/sse41_kernels.cpp PROPERTIES
            COMPILE_OPTIONS "/clang:-march=x86-64;/clang:-msse4.1"
        )
        set_source_files_properties(src/kernels/x86/avx2_kernels.cpp PROPERTIES
            COMPILE_OPTIONS "/clang:-mavx2;/clang:-mbmi;/clang:-mbmi2;/clang:-mpopcnt;/clang:-mmovbe"
        )
        set_source_files_properties(src/kernels/x86/avx512_kernels.cpp PROPERTIES
            COMPILE_OPTIONS "/clang:-mavx512f;/clang:-mavx512bw;/clang:-mavx512vl;/clang:-mavx512dq;/clang:-mavx512vbmi;/clang:-mavx512vbmi2;/clang:-mbmi;/clang:-mbmi2;/clang:-mpopcnt;/clang:-mmovbe"
        )
    elseif(MSVC)
        set_source_files_properties(src/kernels/x86/avx2_kernels.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
        set_source_files_properties(src/kernels/x86/avx512_kernels.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX512)
    else()
        set_source_files_properties(src/kernels/x86/sse41_kernels.cpp PROPERTIES
            COMPILE_OPTIONS "-march=x86-64;-msse4.1"
        )
        set_source_files_properties(src/kernels/x86/avx2_kernels.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx2;-mbmi;-mbmi2;-mpopcnt;-mmovbe"
        )
        set_source_files_properties(src/kernels/x86/avx512_kernels.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vbmi;-mavx512vbmi2;-mbmi;-mbmi2;-mpopcnt;-mmovbe"
        )
    endif()
elseif(LJ_HAS_ARM_NEON)
    list(APPEND LJ_CORE_SOURCES
        src/kernels/arm/neon_kernels.cpp
    )
    if(NOT MSVC AND NOT APPLE)
        set(CMAKE_REQUIRED_FLAGS "-march=armv8-a+sve2")
        check_cxx_source_compiles("#include <arm_sve.h>\nint main(){return (int)svcntb();}" LJ_COMPILER_SUPPORTS_SVE2)
        unset(CMAKE_REQUIRED_FLAGS)
        if(LJ_COMPILER_SUPPORTS_SVE2)
            set(LJ_HAS_ARM_SVE2 TRUE)
            list(APPEND LJ_CORE_SOURCES
                src/kernels/arm/sve2_kernels.cpp
            )
            set_source_files_properties(src/kernels/arm/sve2_kernels.cpp PROPERTIES
                COMPILE_OPTIONS "-march=armv8-a+sve2"
            )
        endif()
    endif()
elseif(LJ_HAS_WASM_SIMD128)
    list(APPEND LJ_CORE_SOURCES
        src/kernels/wasm/wasm128_kernels.cpp
    )
    set_source_files_properties(src/kernels/wasm/wasm128_kernels.cpp PROPERTIES
        COMPILE_OPTIONS "-msimd128"
    )
elseif(LJ_HAS_RISCV_RVV)
    list(APPEND LJ_CORE_SOURCES
        src/kernels/riscv/rvv_kernels.cpp
    )
    set_source_files_properties(src/kernels/riscv/rvv_kernels.cpp PROPERTIES
        COMPILE_OPTIONS "${LJ_RVV_CANDIDATE_FLAG}"
    )
endif()

function(litejpeg_configure_core target_name)
    if(LJ_HAS_X86_SIMD)
        target_compile_definitions(${target_name} PRIVATE LITEJPEG_HAS_X86_SIMD=1)
    endif()
    if(LJ_HAS_ARM_NEON)
        target_compile_definitions(${target_name} PRIVATE LITEJPEG_HAS_ARM_NEON=1)
    endif()
    if(LJ_HAS_ARM_SVE2)
        target_compile_definitions(${target_name} PRIVATE LITEJPEG_HAS_ARM_SVE2=1)
    endif()
    if(LJ_HAS_WASM_SIMD128)
        target_compile_definitions(${target_name} PRIVATE LITEJPEG_HAS_WASM_SIMD128=1)
    endif()
    if(LJ_HAS_RISCV_RVV)
        target_compile_definitions(${target_name} PRIVATE LITEJPEG_HAS_RISCV_RVV=1)
    endif()
    if(LITEJPEG_ENABLE_NVJPEG)
        target_compile_definitions(${target_name} PRIVATE LITEJPEG_ENABLE_NVJPEG=1)
    endif()
    if(LITEJPEG_ENABLE_VIDEOTOOLBOX)
        target_compile_definitions(${target_name} PRIVATE LITEJPEG_ENABLE_VIDEOTOOLBOX=1)
    endif()

    target_include_directories(${target_name}
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_features(${target_name} PUBLIC cxx_std_20)
    target_link_libraries(${target_name} PRIVATE Threads::Threads "$<$<PLATFORM_ID:Linux>:${CMAKE_DL_LIBS}>")

    litejpeg_configure_target_warnings(${target_name})
    litejpeg_configure_native(${target_name})
endfunction()

if(LITEJPEG_BUILD_SHARED OR BUILD_SHARED_LIBS)
    set(LJ_LIBRARY_TYPE SHARED)
else()
    set(LJ_LIBRARY_TYPE STATIC)
endif()

add_library(litejpeg ${LJ_LIBRARY_TYPE} ${LJ_CORE_SOURCES})
add_library(litejpeg::litejpeg ALIAS litejpeg)
litejpeg_configure_core(litejpeg)
litejpeg_configure_sanitizers(litejpeg)
litejpeg_configure_extreme(litejpeg)

set(LJ_WHITEBOX_LIBRARY litejpeg)
set(LJ_FIND_THREADS OFF)
set(LJ_PC_CFLAGS "")
set(LJ_PC_LIBS_PRIVATE "")
if(LJ_LIBRARY_TYPE STREQUAL "SHARED")
    set_target_properties(litejpeg PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
        CXX_VISIBILITY_PRESET hidden
        C_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        WINDOWS_EXPORT_ALL_SYMBOLS OFF
    )
    target_compile_definitions(litejpeg PRIVATE LITEJPEG_BUILDING_DLL=1)

    if(LITEJPEG_BUILD_TESTS OR LITEJPEG_BUILD_BENCH)
        add_library(litejpeg_internal STATIC ${LJ_CORE_SOURCES})
        litejpeg_configure_core(litejpeg_internal)
        litejpeg_configure_sanitizers(litejpeg_internal)
        litejpeg_configure_extreme(litejpeg_internal)
        target_compile_definitions(litejpeg_internal PUBLIC LITEJPEG_STATIC=1)
        set(LJ_WHITEBOX_LIBRARY litejpeg_internal)
    endif()
else()
    target_compile_definitions(litejpeg PUBLIC LITEJPEG_STATIC=1)
    set(LJ_FIND_THREADS ON)
    set(LJ_PC_CFLAGS "-DLITEJPEG_STATIC=1")
    set(LJ_PC_LIBS_PRIVATE "${CMAKE_THREAD_LIBS_INIT}")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        foreach(dl_lib IN LISTS CMAKE_DL_LIBS)
            string(APPEND LJ_PC_LIBS_PRIVATE " -l${dl_lib}")
        endforeach()
    endif()
    string(STRIP "${LJ_PC_LIBS_PRIVATE}" LJ_PC_LIBS_PRIVATE)
endif()

set(LJ_PACKAGE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/liteJpeg")
configure_package_config_file(cmake/liteJpegConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/liteJpegConfig.cmake" INSTALL_DESTINATION "${LJ_PACKAGE_DIR}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/liteJpegConfigVersion.cmake"
    COMPATIBILITY SameMajorVersion)

foreach(dir LIBDIR INCLUDEDIR)
    if(IS_ABSOLUTE "${CMAKE_INSTALL_${dir}}")
        set(LJ_PC_${dir} "${CMAKE_INSTALL_${dir}}")
    else()
        set(LJ_PC_${dir} "\${prefix}/${CMAKE_INSTALL_${dir}}")
    endif()
endforeach()
if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
    set(LJ_PC_PREFIX "${CMAKE_INSTALL_PREFIX}")
else()
    file(RELATIVE_PATH LJ_PC_PREFIX_PATH "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/pkgconfig"
        "${CMAKE_INSTALL_PREFIX}")
    set(LJ_PC_PREFIX "\${pcfiledir}/${LJ_PC_PREFIX_PATH}")
endif()
configure_file(cmake/litejpeg.pc.in "${CMAKE_CURRENT_BINARY_DIR}/litejpeg.pc" @ONLY)

install(TARGETS litejpeg EXPORT liteJpegTargets
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(DIRECTORY include/litejpeg DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(EXPORT liteJpegTargets NAMESPACE litejpeg:: DESTINATION "${LJ_PACKAGE_DIR}")
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/liteJpegConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/liteJpegConfigVersion.cmake"
    DESTINATION "${LJ_PACKAGE_DIR}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/litejpeg.pc" DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig")
install(FILES LICENSE NOTICE DESTINATION "${CMAKE_INSTALL_DATADIR}/litejpeg")

# ==============================================================================
# External Oracle / Benchmark Harness: libjpeg-turbo 3.1.2 (Tests & Bench ONLY)
# ==============================================================================
if(LITEJPEG_BUILD_TESTS OR LITEJPEG_BUILD_BENCH)
    include(ExternalProject)

    set(LITEJPEG_TURBO_URL "https://github.com/libjpeg-turbo/libjpeg-turbo/archive/refs/tags/3.1.2.tar.gz"
        CACHE STRING "URL or local file path for libjpeg-turbo 3.1.2 source archive")
    set(LJ_TURBO_SOURCE "${LITEJPEG_TURBO_URL}")
    set(LJ_TURBO_VERIFY_ARGS)
    if(EXISTS "${LJ_TURBO_SOURCE}")
        file(TO_CMAKE_PATH "${LJ_TURBO_SOURCE}" LJ_TURBO_SOURCE)
        file(SHA256 "${LJ_TURBO_SOURCE}" LJ_TURBO_SHA256)
        set(LJ_TURBO_VERIFY_ARGS URL_HASH "SHA256=${LJ_TURBO_SHA256}")
    endif()

    set(LJ_TURBO_PREFIX "${CMAKE_BINARY_DIR}/_turbo_ep")
    set(LJ_TURBO_INSTALL "${CMAKE_BINARY_DIR}/_turbo_install")
    set(LJ_TURBO_INC "${LJ_TURBO_INSTALL}/include")
    if(WIN32)
        set(LJ_TURBO_LIB_JPEG "${LJ_TURBO_INSTALL}/lib/jpeg-static.lib")
        set(LJ_TURBO_LIB_TURBOJPEG "${LJ_TURBO_INSTALL}/lib/turbojpeg-static.lib")
    else()
        set(LJ_TURBO_LIB_JPEG "${LJ_TURBO_INSTALL}/lib/libjpeg.a")
        set(LJ_TURBO_LIB_TURBOJPEG "${LJ_TURBO_INSTALL}/lib/libturbojpeg.a")
    endif()

    file(MAKE_DIRECTORY "${LJ_TURBO_INC}")

    ExternalProject_Add(libjpegturbo_ep
        PREFIX "${LJ_TURBO_PREFIX}"
        URL "${LJ_TURBO_SOURCE}"
        ${LJ_TURBO_VERIFY_ARGS}
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        CMAKE_ARGS
            -G ${CMAKE_GENERATOR}
            -DCMAKE_BUILD_TYPE=${LJ_TURBO_BUILD_TYPE}
            -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
            -DCMAKE_LINKER=${CMAKE_LINKER}
            -DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}
            -DCMAKE_ASM_NASM_COMPILER=${CMAKE_ASM_NASM_COMPILER}
            -DCMAKE_INSTALL_PREFIX=${LJ_TURBO_INSTALL}
            -DCMAKE_INSTALL_LIBDIR=lib
            -DWITH_SIMD=ON
            -DREQUIRE_SIMD=ON
            -DENABLE_SHARED=OFF
            -DENABLE_STATIC=ON
            -DWITH_TURBOJPEG=ON
            -DWITH_JPEG8=OFF
            -DWITH_CRT_DLL=${LJ_TURBO_CRT_DLL}
            -DWITH_JAVA=OFF
        BUILD_BYPRODUCTS "${LJ_TURBO_LIB_JPEG}" "${LJ_TURBO_LIB_TURBOJPEG}"
    )

    add_library(jpeg-static STATIC IMPORTED)
    set_target_properties(jpeg-static PROPERTIES
        IMPORTED_LOCATION "${LJ_TURBO_LIB_JPEG}"
        INTERFACE_INCLUDE_DIRECTORIES "${LJ_TURBO_INC}"
    )
    add_dependencies(jpeg-static libjpegturbo_ep)

    add_library(turbojpeg-static STATIC IMPORTED)
    set_target_properties(turbojpeg-static PROPERTIES
        IMPORTED_LOCATION "${LJ_TURBO_LIB_TURBOJPEG}"
        INTERFACE_INCLUDE_DIRECTORIES "${LJ_TURBO_INC}"
    )
    add_dependencies(turbojpeg-static libjpegturbo_ep)

    set(LJ_TURBO_INCLUDES "${LJ_TURBO_INC}")

    add_library(litejpeg_test_support STATIC tests/support/turbo_ref.cpp)
    target_include_directories(litejpeg_test_support
        PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/support
            ${LJ_TURBO_INCLUDES}
    )
    target_link_libraries(litejpeg_test_support PUBLIC ${LJ_WHITEBOX_LIBRARY} jpeg-static turbojpeg-static)
    litejpeg_configure_target_warnings(litejpeg_test_support)
    litejpeg_configure_sanitizers(litejpeg_test_support)
    litejpeg_configure_native(litejpeg_test_support)
    litejpeg_configure_extreme(litejpeg_test_support)
endif()

# ==============================================================================
# Test & Corpus Targets
# ==============================================================================
if(LITEJPEG_BUILD_TESTS)
    enable_testing()

    add_executable(litejpeg_corpus_gen tests/corpus_gen.cpp)
    target_include_directories(litejpeg_corpus_gen PRIVATE ${LJ_TURBO_INCLUDES})
    target_link_libraries(litejpeg_corpus_gen PRIVATE jpeg-static)
    litejpeg_configure_target_warnings(litejpeg_corpus_gen)
    litejpeg_configure_sanitizers(litejpeg_corpus_gen)

    add_executable(litejpeg_test_correctness
        tests/correctness/main.cpp
        tests/correctness/cpu_tests.cpp
        tests/correctness/gpu_tests.cpp
        tests/correctness/traffic_tests.cpp
    )
    target_include_directories(litejpeg_test_correctness PRIVATE ${LJ_TURBO_INCLUDES} ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(litejpeg_test_correctness PRIVATE litejpeg_test_support)
    litejpeg_configure_target_warnings(litejpeg_test_correctness)
    litejpeg_configure_sanitizers(litejpeg_test_correctness)
    litejpeg_configure_native(litejpeg_test_correctness)
    litejpeg_configure_extreme(litejpeg_test_correctness)
    if(LITEJPEG_ENABLE_NVJPEG)
        target_compile_definitions(litejpeg_test_correctness PRIVATE LITEJPEG_ENABLE_NVJPEG=1)
    endif()
    if(LITEJPEG_ENABLE_VIDEOTOOLBOX)
        target_compile_definitions(litejpeg_test_correctness PRIVATE LITEJPEG_ENABLE_VIDEOTOOLBOX=1)
    endif()

    add_executable(litejpeg_test_durability
        tests/durability/main.cpp
        tests/durability/cpu_durability.cpp
        tests/durability/gpu_durability.cpp
        tests/durability/hardening_tests.cpp
    )
    target_include_directories(litejpeg_test_durability PRIVATE ${LJ_TURBO_INCLUDES} ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(litejpeg_test_durability PRIVATE ${LJ_WHITEBOX_LIBRARY} jpeg-static)
    litejpeg_configure_target_warnings(litejpeg_test_durability)
    litejpeg_configure_sanitizers(litejpeg_test_durability)
    litejpeg_configure_native(litejpeg_test_durability)
    litejpeg_configure_extreme(litejpeg_test_durability)
    if(LITEJPEG_ENABLE_NVJPEG)
        target_compile_definitions(litejpeg_test_durability PRIVATE LITEJPEG_ENABLE_NVJPEG=1)
    endif()
    if(LITEJPEG_ENABLE_VIDEOTOOLBOX)
        target_compile_definitions(litejpeg_test_durability PRIVATE LITEJPEG_ENABLE_VIDEOTOOLBOX=1)
    endif()

    add_executable(litejpeg_test_soak tests/soak/test_soak.cpp)
    target_include_directories(litejpeg_test_soak PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(litejpeg_test_soak PRIVATE ${LJ_WHITEBOX_LIBRARY})
    litejpeg_configure_target_warnings(litejpeg_test_soak)
    litejpeg_configure_sanitizers(litejpeg_test_soak)
    litejpeg_configure_native(litejpeg_test_soak)
    litejpeg_configure_extreme(litejpeg_test_soak)

    add_executable(litejpeg_fuzz_smoke tests/fuzz/fuzz_decode.cpp)
    target_compile_definitions(litejpeg_fuzz_smoke PRIVATE LITEJPEG_FUZZ_STANDALONE=1)
    target_link_libraries(litejpeg_fuzz_smoke PRIVATE litejpeg)
    litejpeg_configure_target_warnings(litejpeg_fuzz_smoke)
    litejpeg_configure_sanitizers(litejpeg_fuzz_smoke)

    set(LJ_TEST_CORPUS_DIR "${CMAKE_CURRENT_BINARY_DIR}/corpus")
    add_test(NAME litejpeg.corpus COMMAND litejpeg_corpus_gen "${LJ_TEST_CORPUS_DIR}")
    set_tests_properties(litejpeg.corpus PROPERTIES FIXTURES_SETUP litejpeg_corpus)

    add_test(NAME litejpeg.correctness COMMAND litejpeg_test_correctness "${LJ_TEST_CORPUS_DIR}")
    add_test(NAME litejpeg.durability COMMAND litejpeg_test_durability "${LJ_TEST_CORPUS_DIR}")
    add_test(NAME litejpeg.soak COMMAND litejpeg_test_soak "${LJ_TEST_CORPUS_DIR}" 500)
    add_test(NAME litejpeg.fuzz_smoke COMMAND litejpeg_fuzz_smoke "${LJ_TEST_CORPUS_DIR}")
    set_tests_properties(litejpeg.correctness litejpeg.durability litejpeg.soak litejpeg.fuzz_smoke
        PROPERTIES FIXTURES_REQUIRED litejpeg_corpus)
endif()

if(LITEJPEG_BUILD_FUZZER)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "LITEJPEG_BUILD_FUZZER requires Clang with libFuzzer support")
    endif()

    # Instrument the decoder itself while keeping the installed library independent of libFuzzer.
    add_library(litejpeg_fuzz_core STATIC ${LJ_CORE_SOURCES})
    litejpeg_configure_core(litejpeg_fuzz_core)
    target_compile_definitions(litejpeg_fuzz_core PUBLIC LITEJPEG_STATIC=1)
    target_compile_options(litejpeg_fuzz_core PRIVATE
        -fsanitize=fuzzer-no-link,address,undefined -fno-sanitize-recover=undefined)

    add_executable(litejpeg_fuzzer tests/fuzz/fuzz_decode.cpp)
    target_link_libraries(litejpeg_fuzzer PRIVATE litejpeg_fuzz_core)
    litejpeg_configure_target_warnings(litejpeg_fuzzer)
    target_compile_options(litejpeg_fuzzer PRIVATE
        -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=undefined)
    if(MSVC)
        set_target_properties(litejpeg_fuzz_core litejpeg_fuzzer PROPERTIES
            MSVC_RUNTIME_LIBRARY MultiThreaded)
        litejpeg_link_clang_cl_fuzzer(litejpeg_fuzzer)
    else()
        target_link_options(litejpeg_fuzzer PRIVATE -fsanitize=fuzzer,address,undefined)
    endif()
endif()

# ==============================================================================
# Benchmark Target
# ==============================================================================
if(LITEJPEG_BUILD_BENCH)
    add_executable(litejpeg_bench
        bench/main.cpp
        bench/bench_common.cpp
        bench/bench_cpu.cpp
        bench/bench_gpu.cpp
        bench/bench_traffic.cpp
    )
    target_include_directories(litejpeg_bench PRIVATE ${LJ_TURBO_INCLUDES} ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(litejpeg_bench PRIVATE litejpeg_test_support)
    litejpeg_configure_target_warnings(litejpeg_bench)
    litejpeg_configure_sanitizers(litejpeg_bench)
    litejpeg_configure_native(litejpeg_bench)
    litejpeg_configure_extreme(litejpeg_bench)
endif()

# ==============================================================================
# Runnable Zero-Dependency API Examples
# ==============================================================================
if(LITEJPEG_BUILD_EXAMPLES)
    add_executable(litejpeg_example_basic examples/basic_decode.cpp)
    target_link_libraries(litejpeg_example_basic PRIVATE litejpeg)
    litejpeg_configure_target_warnings(litejpeg_example_basic)
    litejpeg_configure_sanitizers(litejpeg_example_basic)

    add_executable(litejpeg_example_gpu_traffic examples/gpu_traffic.cpp)
    target_link_libraries(litejpeg_example_gpu_traffic PRIVATE litejpeg)
    litejpeg_configure_target_warnings(litejpeg_example_gpu_traffic)
    litejpeg_configure_sanitizers(litejpeg_example_gpu_traffic)

    add_executable(litejpeg_example_c_api examples/c_api_example.c)
    set_target_properties(litejpeg_example_c_api PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
    )
    target_link_libraries(litejpeg_example_c_api PRIVATE litejpeg)
    litejpeg_configure_target_warnings(litejpeg_example_c_api)
    litejpeg_configure_sanitizers(litejpeg_example_c_api)

    if(LITEJPEG_BUILD_TESTS)
        foreach(example basic c_api gpu_traffic)
            add_test(NAME litejpeg.example_${example}
                COMMAND litejpeg_example_${example} "${LJ_TEST_CORPUS_DIR}/texture_1080p_q85_420.jpg")
            set_tests_properties(litejpeg.example_${example} PROPERTIES FIXTURES_REQUIRED litejpeg_corpus)
        endforeach()
    endif()
endif()
