/* Hand-written config.h for the Android/NDK build of libdjvu.
 *
 * Upstream generates this with autoconf. Two kinds of macro end up in it:
 *   1. HAVE_* probes (AC_CHECK_HEADERS / FUNCS / TYPES), and
 *   2. a derived block appended by AH_BOTTOM in configure.ac.
 * Both are reproduced below; omitting the derived block is not harmless --
 * e.g. GString.cpp defines GStringRep::UTF8::ncopy unconditionally while
 * GString.h only declares it under `#if HAS_WCHAR`, so a config.h without
 * HAS_WCHAR fails to compile rather than degrading gracefully.
 *
 * Values below are the ones that hold for bionic + clang, minSdk 26, on every
 * Android ABI we target.
 */
#ifndef CYCLOPTICS_DJVU_CONFIG_H
#define CYCLOPTICS_DJVU_CONFIG_H

#define PACKAGE "djvulibre"
#define PACKAGE_NAME "DjVuLibre"
#define PACKAGE_STRING "DjVuLibre 3.5.30"
#ifndef PACKAGE_VERSION
# define PACKAGE_VERSION "3.5.30"
#endif
#define VERSION "3.5.30"
#define DJVULIBRE_VERSION "3.5.30"

/* Marks this as a configure-style build (selects the vsnprintf path). */
#define AUTOCONF 1
#define UNIX 1

/* ---------------------------------------------------------------- probes */

/* Language features: clang supports both, so GContainer.h must take its
 * modern paths (its own defaults are already 0 for clang). */
#define HAVE_BOOL 1
#define HAVE_MEMBER_TEMPLATES 1
#define HAVE_TYPENAME 1

/* Exceptions and RTTI. GException.h switches to exception emulation -- and
 * then #errors out -- unless HAVE_EXCEPTIONS is set. */
#define HAVE_EXCEPTIONS 1
#define HAVE_NAMESPACES 1
#define HAVE_STDINCLUDES 1
#define NEED_GNUG_PRAGMAS 0

/* Headers bionic provides. */
#define HAVE_STDLIB_H 1
#define HAVE_STDINT_H 1
#define HAVE_INTTYPES_H 1
#define HAVE_STDDEF_H 1
#define HAVE_STRING_H 1
#define HAVE_STRINGS_H 1
#define HAVE_UNISTD_H 1
#define HAVE_SYS_TIME_H 1
#define HAVE_SYS_TYPES_H 1
#define HAVE_DIRENT_H 1
#define HAVE_WCHAR_H 1
#define HAVE_WCTYPE_H 1
#define HAVE_SYS_MMAN_H 1
#define HAVE_SCHED_H 1
#define HAVE_GETOPT_H 1

/* Types. */
#define HAVE_WCHAR_T 1
#define HAVE_MBSTATE_T 1
#define HAVE_LONG_LONG_INT 1
#define HAVE_INT16_T 1
#define HAVE_INT32_T 1
#define HAVE_UINT16_T 1
#define HAVE_UINT32_T 1

/* Functions. */
#define HAVE_WCRTOMB 1
#define HAVE_ISWSPACE 1
#define HAVE_SNPRINTF 1
#define HAVE_VSNPRINTF 1
#define HAVE_PUTC_UNLOCKED 1
#define HAVE_STRERROR 1
#define HAVE_SETENV 1
#define HAVE_STRFTIME 1
#define HAVE_SIGACTION 1
#define HAVE_MKSTEMP 1
#define HAVE_SCHED_YIELD 1
#define HAVE_MMAP 1
#define HAVE_PTHREAD 1

/* ------------------------------------------------- derived (AH_BOTTOM) */

/* Wide-character support. All three are required together: GString.h gates
 * the UTF8/Native ncopy declarations on HAS_WCHAR, GString.cpp gates the
 * Native implementation on it, and HAS_MBSTATE selects the reentrant
 * wcrtomb/mbrtowc calls over the non-thread-safe wctomb/mbtowc. */
#if !defined(HAVE_WCHAR_T)
# define HAS_WCHAR 0
# define HAS_WCTYPE 0
# define HAS_MBSTATE 0
#else
# define HAS_WCHAR 1
# if defined(HAVE_WCTYPE_H) && defined(HAVE_ISWSPACE)
#  define HAS_WCTYPE 1
# endif
# if defined(HAVE_MBSTATE_T) && defined(HAVE_WCRTOMB)
#  define HAS_MBSTATE 1
# endif
#endif

/* No iconv: the decoder works in UTF-8 and never needs codeset conversion. */
#define HAS_ICONV 0

#define HAS_CTRL_C_IN_ERR_MSG 1

/* Containers: keep clang on the member-template / typename paths. */
#define GCONTAINER_NO_MEMBER_TEMPLATES 0
#define GCONTAINER_NO_TYPENAME 0

/* Memory-mapped ByteStream. djvu_jni.cpp opens a real file copied out of the
 * SAF stream, so mmap applies; ByteStream still checks S_IFREG at runtime. */
#if defined(HAVE_MMAP) && defined(HAVE_SYS_MMAN_H)
# define HAS_MEMMAP 1
#else
# define HAS_MEMMAP 0
#endif

/* ------------------------------------------------------- build policy */

/* No external codec library: DjVu carries its own JB2 / IW44 / ZP codecs, so
 * nothing outside libdjvu is linked (verified with a --no-undefined link).
 *
 * NEED_DECODER_ONLY is deliberately NOT set. It strips encoder bodies that
 * non-guarded code still calls -- DjVuDocument.cpp and ddjvuapi.cpp reference
 * IW44Image::create_encode and DjVuTXT::encode unconditionally -- so defining
 * it compiles fine and then fails at link time with --no-undefined, which is
 * exactly how the NDK links a shared library. The encoder code is compiled but
 * never called, and the release link's --gc-sections drops it from the .so. */
/* #undef NEED_DECODER_ONLY */
/* #undef NEED_JPEG_DECODER */
/* #undef HAVE_JPEG */
/* #undef HAVE_TIFF */
/* #undef MMX */
/* #undef HAVE_CPUID_H */
/* #undef HAVE_OS_WIN32 */
/* #undef HAVE_QTHREAD */
/* #undef NEED_DJVU_MEMORY */
/* #undef NEED_DJVU_NAMES */
/* #undef HAVE_ICONV */
/* #undef HAVE_NEW_H */
/* #undef HAVE_SYS_IPC_H */
/* #undef HAVE_SYS_SHM_H */

#endif /* CYCLOPTICS_DJVU_CONFIG_H */
