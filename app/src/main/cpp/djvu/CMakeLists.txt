# Minimal DjVuLibre for Android, decode path only at runtime.
#
# Upstream builds with autotools; we compile libdjvu directly so that F-Droid can
# build it with nothing but the NDK. No external codec library is linked -- DjVu
# carries its own JB2/IW44/ZP. NEED_DECODER_ONLY is intentionally left unset: it
# removes encoder bodies that DjVuDocument/ddjvuapi still reference, which breaks
# the NDK's --no-undefined link. See djvu/config.h for the details.

set(DJVU_SRC "${CYCLOPTICS_DJVU_DIR}/libdjvu")

# Every .cpp is needed: ddjvuapi.cpp references DjVuDumpHelper (page/file dumps)
# and DjVuToPS (ddjvu_document_print), so dropping them breaks the link even
# though Cycloptics never calls those entry points.
file(GLOB DJVU_SOURCES "${DJVU_SRC}/*.cpp")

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
