# Cross-platform compiler & ISA configuration for liteJpeg

option(LITEJPEG_NATIVE "Compile specifically for host CPU (-march=native / -mtune=native)" OFF)
option(LITEJPEG_ENABLE_UBSAN "Enable UndefinedBehaviorSanitizer" OFF)
option(LITEJPEG_ENABLE_ASAN "Enable AddressSanitizer" OFF)
option(LITEJPEG_ENABLE_TSAN "Enable ThreadSanitizer" OFF)
option(LITEJPEG_ENABLE_LTO "Enable ThinLTO (-flto=thin)" OFF)
option(LITEJPEG_PGO_GENERATE "Enable Clang PGO instrumentation generation" OFF)
set(LITEJPEG_PGO_USE "" CACHE FILEPATH "Path to merged .profdata file for Clang PGO optimization")

if(LITEJPEG_ENABLE_TSAN AND LITEJPEG_ENABLE_ASAN)
    message(FATAL_ERROR "Cannot enable both LITEJPEG_ENABLE_TSAN and LITEJPEG_ENABLE_ASAN")
endif()
if(LITEJPEG_PGO_GENERATE AND NOT "${LITEJPEG_PGO_USE}" STREQUAL "")
    message(FATAL_ERROR "Cannot enable both LITEJPEG_PGO_GENERATE and LITEJPEG_PGO_USE")
endif()

function(litejpeg_configure_extreme target_name)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        if(LITEJPEG_ENABLE_LTO)
            target_compile_options(${target_name} PRIVATE -flto=auto)
            target_link_options(${target_name} PRIVATE -flto=auto)
        endif()

        if(LITEJPEG_PGO_GENERATE)
            target_compile_options(${target_name} PRIVATE -fprofile-generate)
            target_link_options(${target_name} PRIVATE -fprofile-generate)
        elseif(NOT "${LITEJPEG_PGO_USE}" STREQUAL "")
            target_compile_options(${target_name} PRIVATE "-fprofile-use=${LITEJPEG_PGO_USE}"
                -fprofile-correction -Wno-missing-profile)
            target_link_options(${target_name} PRIVATE "-fprofile-use=${LITEJPEG_PGO_USE}")
        endif()
        return()
    endif()

    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        return()
    endif()

    if(LITEJPEG_ENABLE_LTO)
        if(MSVC)
            target_compile_options(${target_name} PRIVATE /clang:-flto=thin)
        else()
            target_compile_options(${target_name} PRIVATE -flto=thin)
            target_link_options(${target_name} PRIVATE -flto=thin)
        endif()
    endif()

    if(LITEJPEG_PGO_GENERATE)
        if(MSVC)
            target_compile_options(${target_name} PRIVATE /clang:-fprofile-instr-generate)
            execute_process(COMMAND "${CMAKE_CXX_COMPILER}" /clang:--print-resource-dir
                OUTPUT_VARIABLE _pgo_resource_dir OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
            file(TO_CMAKE_PATH "${_pgo_resource_dir}" _pgo_resource_dir)
            find_library(LITEJPEG_PROFILE_LIB NAMES clang_rt.profile-x86_64 clang_rt.profile
                HINTS "${_pgo_resource_dir}/lib/windows"
                      "${_pgo_resource_dir}/lib/x86_64-pc-windows-msvc"
                      "$ENV{LLVM_ROOT}/lib/clang/19/lib/windows"
                      "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/Llvm/x64/lib/clang/19/lib/windows"
            )
            if(NOT LITEJPEG_PROFILE_LIB)
                message(FATAL_ERROR "clang_rt.profile-x86_64 library not found for LITEJPEG_PGO_GENERATE")
            endif()
            get_target_property(_ttype ${target_name} TYPE)
            if(_ttype STREQUAL "STATIC_LIBRARY")
                target_link_libraries(${target_name} PUBLIC "${LITEJPEG_PROFILE_LIB}")
            else()
                target_link_libraries(${target_name} PRIVATE "${LITEJPEG_PROFILE_LIB}")
            endif()
        else()
            target_compile_options(${target_name} PRIVATE -fprofile-instr-generate)
            target_link_options(${target_name} PRIVATE -fprofile-instr-generate)
        endif()
    elseif(NOT "${LITEJPEG_PGO_USE}" STREQUAL "")
        if(MSVC)
            target_compile_options(${target_name} PRIVATE "/clang:-fprofile-instr-use=${LITEJPEG_PGO_USE}"
                /clang:-Wno-profile-instr-out-of-date /clang:-Wno-profile-instr-unprofiled /clang:-Wno-profile-instr-missing)
        else()
            target_compile_options(${target_name} PRIVATE "-fprofile-instr-use=${LITEJPEG_PGO_USE}"
                -Wno-profile-instr-out-of-date -Wno-profile-instr-unprofiled -Wno-profile-instr-missing)
        endif()
    endif()
endfunction()

function(litejpeg_configure_target_warnings target_name)
    if(MSVC)
        # clang-cl or MSVC
        target_compile_options(${target_name} PRIVATE /W4 /WX- /utf-8)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            target_compile_options(${target_name} PRIVATE
                -Wall -Wextra -Wpedantic
                -Wno-c++98-compat -Wno-c++98-compat-pedantic
                -Wno-padded -Wno-missing-prototypes
                -Wno-unsafe-buffer-usage -Wno-switch-default
            )
            if(CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL "20.0")
                target_compile_options(${target_name} PRIVATE -Wno-nrvo)
            endif()
        endif()
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

function(litejpeg_configure_sanitizers target_name)
    if(LITEJPEG_ENABLE_UBSAN)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            if(MSVC)
                target_compile_options(${target_name} PRIVATE -fsanitize=undefined -fno-sanitize-recover=all /Oy-)
                find_library(LITEJPEG_UBSAN_LIB
                    NAMES clang_rt.ubsan_standalone-x86_64 clang_rt.ubsan_standalone_cxx-x86_64
                    HINTS
                        "$ENV{LLVM_ROOT}/lib/clang/19/lib/windows"
                        "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/Llvm/x64/lib/clang/19/lib/windows"
                )
                if(LITEJPEG_UBSAN_LIB)
                    get_filename_component(_ubsan_dir "${LITEJPEG_UBSAN_LIB}" DIRECTORY)
                    target_link_directories(${target_name} PRIVATE "${_ubsan_dir}")
                    target_link_libraries(${target_name} PRIVATE
                        clang_rt.ubsan_standalone-x86_64
                        clang_rt.ubsan_standalone_cxx-x86_64
                    )
                else()
                    target_link_options(${target_name} PRIVATE -fsanitize=undefined)
                endif()
            else()
                target_compile_options(${target_name} PRIVATE -fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
                target_link_options(${target_name} PRIVATE -fsanitize=undefined)
            endif()
        endif()
    endif()
    if(LITEJPEG_ENABLE_ASAN)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            target_compile_options(${target_name} PRIVATE -fsanitize=address -fno-omit-frame-pointer)
            if(NOT MSVC)
                target_link_options(${target_name} PRIVATE -fsanitize=address)
            endif()
        endif()
    endif()
    if(LITEJPEG_ENABLE_TSAN)
        if(MSVC)
            message(FATAL_ERROR "LITEJPEG_ENABLE_TSAN is not supported on MSVC targets")
        elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(${target_name} PRIVATE -fsanitize=thread -fno-omit-frame-pointer)
            target_link_options(${target_name} PRIVATE -fsanitize=thread)
        endif()
    endif()
endfunction()

function(litejpeg_configure_native target_name)
    if(LITEJPEG_NATIVE)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
            if(MSVC)
                target_compile_options(${target_name} PRIVATE /clang:-march=native)
            else()
                target_compile_options(${target_name} PRIVATE -march=native)
            endif()
        endif()
    endif()
endfunction()

function(litejpeg_link_clang_cl_fuzzer target_name)
    # CMake invokes the MSVC linker directly, so add the compiler runtimes explicitly.
    execute_process(COMMAND "${CMAKE_CXX_COMPILER}" /clang:--print-resource-dir
        OUTPUT_VARIABLE resource_dir OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    file(TO_CMAKE_PATH "${resource_dir}" resource_dir)

    string(TOLOWER "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}" arch)
    if(arch STREQUAL "x64")
        set(runtime_arch x86_64)
        set(target_arch x86_64)
    elseif(arch STREQUAL "x86")
        set(runtime_arch i386)
        set(target_arch i686)
    elseif(arch STREQUAL "arm64")
        set(runtime_arch aarch64)
        set(target_arch aarch64)
    else()
        message(FATAL_ERROR "Unsupported clang-cl libFuzzer architecture: ${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}")
    endif()

    set(runtime_dir "${resource_dir}/lib/${target_arch}-pc-windows-msvc")
    set(suffix "")
    if(NOT EXISTS "${runtime_dir}/clang_rt.fuzzer.lib")
        set(runtime_dir "${resource_dir}/lib/windows")
        set(suffix "-${runtime_arch}")
    endif()
    set(fuzzer_lib "${runtime_dir}/clang_rt.fuzzer${suffix}.lib")
    if(NOT EXISTS "${fuzzer_lib}")
        message(FATAL_ERROR "Clang libFuzzer runtime not found: ${fuzzer_lib}")
    endif()

    target_link_options(${target_name} PRIVATE /INCREMENTAL:NO)
    get_filename_component(linker_name "${CMAKE_LINKER}" NAME_WE)
    if(linker_name STREQUAL "link")
        target_link_options(${target_name} PRIVATE /INFERASANLIBS:NO)
    endif()
    target_link_libraries(${target_name} PRIVATE
        "$<LINK_LIBRARY:WHOLE_ARCHIVE,${fuzzer_lib},${runtime_dir}/clang_rt.asan${suffix}.lib,${runtime_dir}/clang_rt.asan_cxx${suffix}.lib>"
        "${runtime_dir}/clang_rt.ubsan_standalone${suffix}.lib"
        "${runtime_dir}/clang_rt.ubsan_standalone_cxx${suffix}.lib")
endfunction()
