cmake_minimum_required(VERSION 3.22.1)
project(cycloptics LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ---------------------------------------------------------------------------
# Optimise the debug variant too.
#
# AGP maps a debuggable variant to CMAKE_BUILD_TYPE=Debug and leaves
# CMAKE_C_FLAGS_DEBUG / CMAKE_CXX_FLAGS_DEBUG empty, so no -O flag reaches the
# compiler at all and clang's default -O0 applies. Every ggml kernel then
# compiles to unvectorised, fully stack-spilled code. Confirmed from the CI
# CMakeCache.txt: CMAKE_CXX_FLAGS_DEBUG:STRING= (empty).
#
# Measured on the arm64-v8a libcycloptics.so from CI (scripts/check_native_opt.py):
#
#                    .text        insns      fmla   stack frames   load+store
#   before  (-O0)   11.50 MB    2,874,975      132       64,611        50.1%
#   after   (-O2)    5.59 MB    1,396,569    1,613        3,604        29.9%
#   release (-O3)    5.53 MB    1,382,345    1,643        3,593        29.8%
#
# That is the whole "~773 ms per encoder node / ~1 GFLOP/s" mystery: the Pixel 9
# log shows 4 threads pinned to the big cores in /top-app at 3.97x parallelism,
# so the work was genuinely running -- just compiled without optimisation.
# A debug APK is what we hand to the test device, so every measurement we took
# was of -O0 code.
#
# Keep -g so tombstones stay readable; only the optimisation level changes.
# CMAKE_BUILD_TYPE itself is left alone so assertions and NDEBUG stay as AGP
# intends, and this must run before add_subdirectory() so llama.cpp, ggml and
# djvulibre inherit it.
# ---------------------------------------------------------------------------
# Appending a compile option is deliberate: CMake places COMPILE_OPTIONS after
# CMAKE_<LANG>_FLAGS and CMAKE_<LANG>_FLAGS_<CONFIG> on the command line, and the
# last -O wins. Rewriting CMAKE_C_FLAGS_DEBUG does not work here -- with the NDK's
# current toolchain file those variables are not even defined at this point, so
# the first attempt at this fix was a silent no-op (CI run 46491619630 produced a
# byte-identical library).
#
# Scoped to the Debug configuration so release keeps ggml's own -O3.
add_compile_options(
    "$<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:C,CXX>>:-O2>"
    "$<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:C,CXX>>:-fno-omit-frame-pointer>"
)
message(STATUS
    "Cycloptics: CMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE} "
    "C_FLAGS_DEBUG='${CMAKE_C_FLAGS_DEBUG}' "
    "CXX_FLAGS_DEBUG='${CMAKE_CXX_FLAGS_DEBUG}' (appending -O2 for Debug)")

if(NOT DEFINED CYCLOPTICS_LLAMA_DIR)
    message(FATAL_ERROR "CYCLOPTICS_LLAMA_DIR is not set")
endif()
if(NOT DEFINED CYCLOPTICS_DJVU_DIR)
    message(FATAL_ERROR "CYCLOPTICS_DJVU_DIR is not set")
endif()
if(NOT EXISTS "${CYCLOPTICS_LLAMA_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "llama.cpp submodule is empty. Run: git submodule update --init --recursive")
endif()
if(NOT EXISTS "${CYCLOPTICS_DJVU_DIR}/libdjvu/ddjvuapi.cpp")
    message(FATAL_ERROR
        "djvulibre submodule is empty. Run: git submodule update --init --recursive")
endif()

# ---------------------------------------------------------------------------
# llama.cpp — built from source, never vendored as a binary.
# Only the libraries are wanted: no CLI, no server, no curl, no tests.
# ---------------------------------------------------------------------------
set(LLAMA_BUILD_COMMON    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES  OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP       OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_HTML      OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD      ON  CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL         OFF CACHE BOOL "" FORCE)
set(LLAMA_SUBPROCESS      OFF CACHE BOOL "" FORCE)
# MTMD_VIDEO shells out to ffmpeg at build time; we only ever feed raw RGB.
set(MTMD_VIDEO            OFF CACHE BOOL "" FORCE)
set(LLAMA_ALL_WARNINGS    OFF CACHE BOOL "" FORCE)
set(LLAMA_FATAL_WARNINGS  OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS     OFF CACHE BOOL "" FORCE)

set(GGML_NATIVE           OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP           OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE        ON  CACHE BOOL "" FORCE)

# Critical for ARM performance. With GGML_NATIVE=OFF, ggml's CPU CMake appends
# no -march at all unless GGML_CPU_ARM_ARCH is set, so the toolchain default
# (armv8-a) wins and GGML_USE_DOTPROD / GGML_USE_FP16_VECTOR_ARITHMETIC are never
# defined -- every fast kernel is compiled out. armv8.2-a+dotprod+fp16 is the
# baseline for essentially any phone that can host a 1B VLM; CpuFeatures.kt
# checks it at runtime and refuses politely on older silicon instead of letting
# the process die with SIGILL.
if(ANDROID_ABI STREQUAL "arm64-v8a")
    if(NOT DEFINED CYCLOPTICS_ARM_ARCH OR CYCLOPTICS_ARM_ARCH STREQUAL "")
        set(CYCLOPTICS_ARM_ARCH "armv8.2-a+dotprod+fp16")
    endif()
    set(GGML_CPU_ARM_ARCH "${CYCLOPTICS_ARM_ARCH}" CACHE STRING "" FORCE)
    message(STATUS "Cycloptics: ggml ARM arch = ${GGML_CPU_ARM_ARCH}")
endif()
set(GGML_BACKEND_DL       OFF CACHE BOOL "" FORCE)
set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS      OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES   OFF CACHE BOOL "" FORCE)
set(GGML_CCACHE           OFF CACHE BOOL "" FORCE)

if(NOT DEFINED CYCLOPTICS_VULKAN)
    set(CYCLOPTICS_VULKAN "OFF")
endif()
set(GGML_VULKAN ${CYCLOPTICS_VULKAN} CACHE BOOL "" FORCE)

add_subdirectory("${CYCLOPTICS_LLAMA_DIR}" llama.cpp EXCLUDE_FROM_ALL)

# ---------------------------------------------------------------------------
# DjVuLibre — no JPEG/TIFF, no external codecs; only the decode path is
# called at runtime (see djvu/config.h on why NEED_DECODER_ONLY stays unset).
# ---------------------------------------------------------------------------
add_subdirectory(djvu)

# ---------------------------------------------------------------------------
# JNI bridge
# ---------------------------------------------------------------------------
add_library(cycloptics SHARED
    vlm_jni.cpp
    djvu_jni.cpp)

target_include_directories(cycloptics PRIVATE
    "${CYCLOPTICS_LLAMA_DIR}/include"
    "${CYCLOPTICS_LLAMA_DIR}/ggml/include"
    "${CYCLOPTICS_LLAMA_DIR}/tools/mtmd"
    "${CYCLOPTICS_DJVU_DIR}/libdjvu"
    "${CMAKE_CURRENT_SOURCE_DIR}/djvu")

target_compile_options(cycloptics PRIVATE
    -Wno-deprecated-declarations
    -fexceptions
    -frtti)

find_library(log-lib log)
find_library(android-lib android)

target_link_libraries(cycloptics PRIVATE
    llama
    mtmd
    ggml
    djvulibre
    ${log-lib}
    ${android-lib})

# Keep the shipped library small; debug info stays in the unstripped copy that
# AGP archives separately.
target_link_options(cycloptics PRIVATE "-Wl,--build-id=sha1")
