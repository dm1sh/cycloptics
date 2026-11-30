cmake_minimum_required(VERSION 3.22.1)
project(cycloptics LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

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
set(GGML_LLAMAFILE        OFF CACHE BOOL "" FORCE)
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
