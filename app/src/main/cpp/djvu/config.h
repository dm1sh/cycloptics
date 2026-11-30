/* Hand-written config.h for the Android/NDK build of libdjvu.
 * Upstream generates this with autoconf; the values below are the ones that
 * hold for bionic + clang on every Android ABI we target. */
#ifndef CYCLOPTICS_DJVU_CONFIG_H
#define CYCLOPTICS_DJVU_CONFIG_H

#define PACKAGE "djvulibre"
#define PACKAGE_NAME "DjVuLibre"
#define PACKAGE_STRING "DjVuLibre 3.5.30"
#ifndef PACKAGE_VERSION
# define PACKAGE_VERSION "3.5.30"
#endif
#define VERSION "3.5.30"

/* GException.h falls back to exception emulation unless this is set. */
#define HAVE_EXCEPTIONS 1

/* Namespaces and modern headers. */
#define HAVE_NAMESPACES 1
#define HAVE_STDINCLUDES 1
#define NEED_GNUG_PRAGMAS 0

/* Bionic provides all of these. */
#define HAVE_STDLIB_H 1
#define HAVE_STDINT_H 1
#define HAVE_STDDEF_H 1
#define HAVE_STRING_H 1
#define HAVE_STRINGS_H 1
#define HAVE_UNISTD_H 1
#define HAVE_WCHAR_H 1
#define HAVE_SYS_TIME_H 1
#define HAVE_SYS_TYPES_H 1
#define HAVE_DIRENT_H 1
#define HAVE_SNPRINTF 1
#define HAVE_VSNPRINTF 1
#define HAVE_STRERROR 1
#define HAVE_PTHREAD 1

/* Decoder-only: no encoders, no PostScript writer, no external codecs. */
#define NEED_DECODER_ONLY 1
/* #undef NEED_JPEG_DECODER */
/* #undef HAVE_TIFF */
/* #undef MMX */
/* #undef HAVE_CPUID_H */
/* #undef HAVE_OS_WIN32 */
/* #undef HAVE_QTHREAD */
/* #undef NEED_DJVU_MEMORY */
/* #undef NEED_DJVU_NAMES */

#endif /* CYCLOPTICS_DJVU_CONFIG_H */
