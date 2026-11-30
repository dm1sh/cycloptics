# Minimal, decoder-only DjVuLibre for Android.
#
# Upstream builds with autotools; we compile libdjvu directly so that F-Droid can
# build it with nothing but the NDK. Encoders are excluded via NEED_DECODER_ONLY
# and no external codec library is linked (DjVu carries its own JB2/IW44/ZP).

set(DJVU_SRC "${CYCLOPTICS_DJVU_DIR}/libdjvu")

file(GLOB DJVU_SOURCES "${DJVU_SRC}/*.cpp")
list(FILTER DJVU_SOURCES EXCLUDE REGEX ".*(DjVuDumpHelper|DjVuToPS)\\.cpp$")

add_library(djvulibre STATIC ${DJVU_SOURCES})

target_include_directories(djvulibre PUBLIC
    "${DJVU_SRC}"
    "${CMAKE_CURRENT_SOURCE_DIR}")

target_compile_definitions(djvulibre PRIVATE
    HAVE_CONFIG_H=1
    DIR_DATADIR="/system/usr/share"
    PACKAGE_VERSION="3.5.30"
    UNIX=1)

# libdjvu predates C++17: it declares dynamic exception specifications. Neutralise
# them from the command line so the headers' #ifndef guards pick up our versions.
target_compile_options(djvulibre PRIVATE
    -std=c++14
    -fexceptions
    -frtti
    -Dnew_throw_spec=
    -Ddelete_throw_spec=noexcept
    -Wno-everything)

set_target_properties(djvulibre PROPERTIES POSITION_INDEPENDENT_CODE ON)
