// Cycloptics — DjVu rasterisation through DjVuLibre's ddjvuapi.
//
// Android has no platform DjVu decoder, so libdjvu is compiled from source
// (decoder-only). Pages are rendered to RGB24 and handed to the same pipeline
// that consumes PdfRenderer output.

#include <jni.h>
#include <android/log.h>

#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "ddjvuapi.h"

#define TAG "cycloptics.djvu"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {

thread_local std::string g_djvu_error;

struct DjvuDoc {
    ddjvu_context_t  * ctx  = nullptr;
    ddjvu_document_t * doc  = nullptr;
    std::mutex         mu;
};

// ddjvuapi is asynchronous: every query must be paired with a message pump.
void pump(ddjvu_context_t * ctx, bool wait) {
    if (!ctx) return;
    if (wait) ddjvu_message_wait(ctx);
    const ddjvu_message_t * msg;
    while ((msg = ddjvu_message_peek(ctx))) {
        if (msg->m_any.tag == DDJVU_ERROR) {
            const char * what = msg->m_error.message ? msg->m_error.message : "unknown";
            g_djvu_error = what;
            LOGE("djvu: %s", what);
        }
        ddjvu_message_pop(ctx);
    }
}

} // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_org_cycloptics_app_input_DjvuBridge_nativeLastError(JNIEnv * env, jclass) {
    return env->NewStringUTF(g_djvu_error.c_str());
}

JNIEXPORT jstring JNICALL
Java_org_cycloptics_app_input_DjvuBridge_nativeVersion(JNIEnv * env, jclass) {
    const char * v = ddjvu_get_version_string();
    return env->NewStringUTF(v ? v : "unknown");
}

JNIEXPORT jlong JNICALL
Java_org_cycloptics_app_input_DjvuBridge_nativeOpen(JNIEnv * env, jclass, jint fd) {
    g_djvu_error.clear();
    auto * d = new DjvuDoc();
    d->ctx = ddjvu_context_create("cycloptics");
    if (!d->ctx) {
        g_djvu_error = "Could not create a DjVu context.";
        delete d;
        return 0;
    }
    const std::string path = "/proc/self/fd/" + std::to_string(fd);
    d->doc = ddjvu_document_create_by_filename(d->ctx, path.c_str(), TRUE);
    if (!d->doc) {
        g_djvu_error = "Not a readable DjVu file.";
        ddjvu_context_release(d->ctx);
        delete d;
        return 0;
    }
    while (!ddjvu_document_decoding_done(d->doc)) pump(d->ctx, true);
    if (ddjvu_document_decoding_error(d->doc)) {
        if (g_djvu_error.empty()) g_djvu_error = "The DjVu file could not be decoded.";
        ddjvu_document_release(d->doc);
        ddjvu_context_release(d->ctx);
        delete d;
        return 0;
    }
    return reinterpret_cast<jlong>(d);
}

JNIEXPORT jint JNICALL
Java_org_cycloptics_app_input_DjvuBridge_nativePageCount(JNIEnv *, jclass, jlong handle) {
    auto * d = reinterpret_cast<DjvuDoc *>(handle);
    if (!d || !d->doc) return 0;
    std::lock_guard<std::mutex> lock(d->mu);
    int n = ddjvu_document_get_pagenum(d->doc);
    pump(d->ctx, false);
    return n > 0 ? n : 0;
}

JNIEXPORT jintArray JNICALL
Java_org_cycloptics_app_input_DjvuBridge_nativePageSize(JNIEnv * env, jclass, jlong handle, jint index) {
    auto * d = reinterpret_cast<DjvuDoc *>(handle);
    if (!d || !d->doc) return nullptr;
    std::lock_guard<std::mutex> lock(d->mu);

    ddjvu_page_t * page = ddjvu_page_create_by_pageno(d->doc, index);
    if (!page) return nullptr;
    while (!ddjvu_page_decoding_done(page)) pump(d->ctx, true);

    int w = ddjvu_page_get_width(page);
    int h = ddjvu_page_get_height(page);
    ddjvu_page_release(page);

    jintArray out = env->NewIntArray(2);
    jint dims[2] = { w, h };
    if (out) env->SetIntArrayRegion(out, 0, 2, dims);
    return out;
}

/**
 * Renders page `index` scaled so its longest edge is at most `max_edge`.
 * Returns an ARGB_8888 int array (what android.graphics.Bitmap expects),
 * or null on failure. Width/height are reported through out_size.
 */
JNIEXPORT jintArray JNICALL
Java_org_cycloptics_app_input_DjvuBridge_nativeRenderPage(
        JNIEnv * env, jclass, jlong handle, jint index, jint max_edge, jintArray out_size) {

    auto * d = reinterpret_cast<DjvuDoc *>(handle);
    if (!d || !d->doc) return nullptr;
    std::lock_guard<std::mutex> lock(d->mu);
    g_djvu_error.clear();

    ddjvu_page_t * page = ddjvu_page_create_by_pageno(d->doc, index);
    if (!page) {
        g_djvu_error = "Could not open the requested page.";
        return nullptr;
    }
    while (!ddjvu_page_decoding_done(page)) pump(d->ctx, true);
    if (ddjvu_page_decoding_error(page)) {
        ddjvu_page_release(page);
        return nullptr;
    }

    const int pw = ddjvu_page_get_width(page);
    const int ph = ddjvu_page_get_height(page);
    if (pw <= 0 || ph <= 0) {
        ddjvu_page_release(page);
        return nullptr;
    }

    int tw = pw, th = ph;
    const int longest = pw > ph ? pw : ph;
    if (max_edge > 0 && longest > max_edge) {
        const double k = (double) max_edge / (double) longest;
        tw = (int) (pw * k);
        th = (int) (ph * k);
        if (tw < 1) tw = 1;
        if (th < 1) th = 1;
    }

    ddjvu_format_t * fmt = ddjvu_format_create(DDJVU_FORMAT_RGB24, 0, nullptr);
    if (!fmt) {
        ddjvu_page_release(page);
        return nullptr;
    }
    ddjvu_format_set_row_order(fmt, 1);   // top-down rows
    ddjvu_format_set_y_direction(fmt, 1); // origin at top-left

    const int rowbytes = tw * 3;
    std::vector<unsigned char> rgb((size_t) rowbytes * (size_t) th, 0xff);

    ddjvu_rect_t prect{ 0, 0, (unsigned int) pw, (unsigned int) ph };
    ddjvu_rect_t rrect{ 0, 0, (unsigned int) tw, (unsigned int) th };
    int ok = ddjvu_page_render(page, DDJVU_RENDER_COLOR, &prect, &rrect,
                               fmt, (unsigned long) rowbytes,
                               reinterpret_cast<char *>(rgb.data()));
    ddjvu_format_release(fmt);
    ddjvu_page_release(page);
    if (!ok) {
        if (g_djvu_error.empty()) g_djvu_error = "Page rendering failed.";
        return nullptr;
    }

    const jsize count = (jsize) tw * (jsize) th;
    jintArray out = env->NewIntArray(count);
    if (!out) return nullptr;

    std::vector<jint> argb((size_t) count);
    for (jsize i = 0; i < count; i++) {
        const unsigned char * p = rgb.data() + (size_t) i * 3;
        argb[(size_t) i] = (jint) (0xff000000u | ((unsigned) p[0] << 16) |
                                   ((unsigned) p[1] << 8) | (unsigned) p[2]);
    }
    env->SetIntArrayRegion(out, 0, count, argb.data());

    if (out_size && env->GetArrayLength(out_size) >= 2) {
        jint dims[2] = { tw, th };
        env->SetIntArrayRegion(out_size, 0, 2, dims);
    }
    return out;
}

JNIEXPORT void JNICALL
Java_org_cycloptics_app_input_DjvuBridge_nativeClose(JNIEnv *, jclass, jlong handle) {
    auto * d = reinterpret_cast<DjvuDoc *>(handle);
    if (!d) return;
    std::lock_guard<std::mutex> lock(d->mu);
    if (d->doc) ddjvu_document_release(d->doc);
    if (d->ctx) ddjvu_context_release(d->ctx);
    delete d;
}

} // extern "C"
