// Cycloptics — JNI bridge to llama.cpp / mtmd for PaddleOCR-VL-1.6.
//
// One Session holds the decoder, the vision tower and a single reusable
// llama_context. Regions of a page are recognised one after another, clearing
// the KV cache between them, so model load is paid once per document.
//
// Model paths come from ModelFiles, which copies each SAF pick into app storage
// once. A SAF descriptor cannot be passed as /proc/self/fd/<n>: that symlink
// resolves to the underlying file and open() re-checks permissions on the real
// inode, which the grant does not give us (EACCES).

#include <jni.h>
#include <android/log.h>

#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#define TAG "cycloptics.vlm"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {

thread_local std::string g_last_error;

void set_error(const std::string & msg) {
    g_last_error = msg;
    LOGE("%s", msg.c_str());
}

struct Session {
    llama_model       * model  = nullptr;
    llama_context     * lctx   = nullptr;
    const llama_vocab * vocab  = nullptr;
    mtmd_context      * mctx   = nullptr;
    llama_sampler     * smpl   = nullptr;
    int                 n_batch = 512;
    std::atomic<bool>   cancelled{false};
    std::mutex          mu;
};

// Route llama.cpp / ggml logging into logcat instead of stderr.
void llama_log_to_logcat(ggml_log_level level, const char * text, void *) {
    int prio = ANDROID_LOG_INFO;
    if (level == GGML_LOG_LEVEL_ERROR) prio = ANDROID_LOG_ERROR;
    else if (level == GGML_LOG_LEVEL_WARN) prio = ANDROID_LOG_WARN;
    else if (level == GGML_LOG_LEVEL_DEBUG) prio = ANDROID_LOG_DEBUG;
    if (text && *text) __android_log_write(prio, "cycloptics.llama", text);
}

std::string jstr(JNIEnv * env, jstring s) {
    if (!s) return {};
    const char * c = env->GetStringUTFChars(s, nullptr);
    std::string out = c ? c : "";
    if (c) env->ReleaseStringUTFChars(s, c);
    return out;
}

} // namespace

extern "C" {

JNIEXPORT void JNICALL
Java_org_cycloptics_app_engine_VlmBridge_nativeInitLogging(JNIEnv *, jclass) {
    llama_log_set(llama_log_to_logcat, nullptr);
    mtmd_log_set(llama_log_to_logcat, nullptr);
    llama_backend_init();
}

JNIEXPORT jstring JNICALL
Java_org_cycloptics_app_engine_VlmBridge_nativeVersion(JNIEnv * env, jclass) {
    std::string v = std::string("llama.cpp ") + llama_print_system_info();
    return env->NewStringUTF(v.c_str());
}

JNIEXPORT jstring JNICALL
Java_org_cycloptics_app_engine_VlmBridge_nativeLastError(JNIEnv * env, jclass) {
    return env->NewStringUTF(g_last_error.c_str());
}

JNIEXPORT jlong JNICALL
Java_org_cycloptics_app_engine_VlmBridge_nativeCreate(
        JNIEnv * env, jclass,
        jstring text_path_, jstring mmproj_path_,
        jint threads, jint n_ctx, jint n_batch, jint image_max_tokens) {

    g_last_error.clear();
    auto * s = new Session();
    s->n_batch = n_batch > 0 ? n_batch : 512;

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;          // CPU backend; see docs/RESEARCH.md §4
    // b12621 folded use_mmap/use_mlock into a single load_mode enum.
    // mmap without mlock: the kernel can evict clean weight pages under
    // pressure, which is what keeps a 1.2 GB model alive on a 6 GB phone.
    mp.load_mode    = LLAMA_LOAD_MODE_MMAP;

    const std::string text_path = jstr(env, text_path_);
    s->model = llama_model_load_from_file(text_path.c_str(), mp);
    if (!s->model) {
        set_error("Could not load the decoder GGUF. Check that the file is a "
                  "PaddleOCR-VL text model (not the mmproj) and that it is readable.");
        delete s;
        return 0;
    }
    s->vocab = llama_model_get_vocab(s->model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = n_ctx > 0 ? (uint32_t) n_ctx : 8192;
    cp.n_batch         = (uint32_t) s->n_batch;
    cp.n_ubatch        = (uint32_t) s->n_batch;
    cp.n_threads       = threads > 0 ? threads : 4;
    cp.n_threads_batch = cp.n_threads;
    cp.embeddings      = false;

    s->lctx = llama_init_from_model(s->model, cp);
    if (!s->lctx) {
        set_error("Could not create an inference context. The device is probably "
                  "out of memory — try the Compact profile or a smaller context.");
        llama_model_free(s->model);
        delete s;
        return 0;
    }

    mtmd_context_params mcp = mtmd_context_params_default();
    mcp.use_gpu        = false;
    mcp.print_timings  = false;
    mcp.n_threads      = cp.n_threads;
    mcp.warmup         = false;   // warmup costs seconds and buys nothing here
    mcp.media_marker   = mtmd_default_marker();
    if (image_max_tokens > 0) mcp.image_max_tokens = image_max_tokens;

    const std::string mmproj_path = jstr(env, mmproj_path_);
    s->mctx = mtmd_init_from_file(mmproj_path.c_str(), s->model, mcp);
    if (!s->mctx) {
        set_error("Could not load the vision tower (mmproj). PaddleOCR-VL needs "
                  "BOTH GGUF files: the decoder and the mmproj.");
        llama_free(s->lctx);
        llama_model_free(s->model);
        delete s;
        return 0;
    }
    if (!mtmd_support_vision(s->mctx)) {
        set_error("The supplied mmproj does not declare vision support.");
        mtmd_free(s->mctx);
        llama_free(s->lctx);
        llama_model_free(s->model);
        delete s;
        return 0;
    }

    llama_sampler_chain_params sp = llama_sampler_chain_default_params();
    sp.no_perf = true;
    s->smpl = llama_sampler_chain_init(sp);
    // OCR is transcription, not creative writing: greedy decoding is both
    // faster and reproducible.
    llama_sampler_chain_add(s->smpl, llama_sampler_init_greedy());

    LOGI("session ready (threads=%d n_ctx=%u n_batch=%d)", cp.n_threads, cp.n_ctx, s->n_batch);
    return reinterpret_cast<jlong>(s);
}

JNIEXPORT void JNICALL
Java_org_cycloptics_app_engine_VlmBridge_nativeCancel(JNIEnv *, jclass, jlong handle) {
    auto * s = reinterpret_cast<Session *>(handle);
    if (s) s->cancelled.store(true);
}

JNIEXPORT jstring JNICALL
Java_org_cycloptics_app_engine_VlmBridge_nativeRecognize(
        JNIEnv * env, jclass,
        jlong handle, jbyteArray rgb, jint width, jint height,
        jstring task_prompt, jint max_tokens) {

    auto * s = reinterpret_cast<Session *>(handle);
    if (!s || !s->lctx || !s->mctx) {
        set_error("Session is not initialised.");
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(s->mu);
    s->cancelled.store(false);
    g_last_error.clear();

    const jsize expected = (jsize) (width * height * 3);
    if (!rgb || env->GetArrayLength(rgb) != expected) {
        set_error("Bitmap buffer size does not match width*height*3.");
        return nullptr;
    }
    jbyte * pixels = env->GetByteArrayElements(rgb, nullptr);
    if (!pixels) {
        set_error("Could not pin the bitmap buffer.");
        return nullptr;
    }

    mtmd_bitmap * bmp = mtmd_bitmap_init(
            (uint32_t) width, (uint32_t) height,
            reinterpret_cast<const unsigned char *>(pixels));
    env->ReleaseByteArrayElements(rgb, pixels, JNI_ABORT);
    if (!bmp) {
        set_error("mtmd_bitmap_init failed.");
        return nullptr;
    }

    // Mirrors the upstream chat template:
    //   <|begin_of_sentence|>User: <image>{task}\nAssistant:\n
    // mtmd wraps the image chunk in <|IMAGE_START|>/<|IMAGE_END|> itself for the
    // paddleocr projector, so only the media marker belongs in the text.
    const std::string task = jstr(env, task_prompt);
    std::string prompt = "<|begin_of_sentence|>User: ";
    prompt += mtmd_get_marker(s->mctx);   // whatever this context was built with
    prompt += task;
    prompt += "\nAssistant:\n";

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    mtmd_input_text text{};
    text.text          = prompt.c_str();
    // mtmd_input_text carries an explicit length and mtmd does
    // input_text.assign(text, text_len) -- it does NOT call strlen. Leaving this
    // zeroed hands mtmd an empty prompt, which then reports
    // "number of media markers in text (0) does not match number of bitmaps (1)".
    text.text_len      = prompt.size();
    text.add_special   = false;  // BOS is already in the prompt text
    text.parse_special = true;   // ...so it must be parsed as a special token

    const mtmd_bitmap * bitmaps[] = { bmp };
    int32_t rc = mtmd_tokenize(s->mctx, chunks, &text, bitmaps, 1);
    if (rc != 0) {
        set_error("Tokenisation failed (code " + std::to_string(rc) +
                  ", prompt " + std::to_string(prompt.size()) + " bytes, marker \"" +
                  mtmd_get_marker(s->mctx) + "\").");
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bmp);
        return nullptr;
    }

    llama_memory_clear(llama_get_memory(s->lctx), true);
    llama_sampler_reset(s->smpl);

    llama_pos n_past = 0;
    rc = mtmd_helper_eval_chunks(s->mctx, s->lctx, chunks,
                                 /*n_past=*/0, /*seq_id=*/0,
                                 s->n_batch, /*logits_last=*/true, &n_past);
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bmp);
    if (rc != 0) {
        set_error("Prefill failed (code " + std::to_string(rc) +
                  "). The crop may be too large for the context window.");
        return nullptr;
    }

    const int32_t limit = max_tokens > 0 ? max_tokens : 1024;
    const uint32_t ctx_size = llama_n_ctx_seq(s->lctx);
    std::string out;
    out.reserve(1024);

    for (int32_t i = 0; i < limit; i++) {
        if (s->cancelled.load()) break;
        if ((uint32_t) n_past >= ctx_size) break;

        llama_token tok = llama_sampler_sample(s->smpl, s->lctx, -1);
        if (llama_vocab_is_eog(s->vocab, tok)) break;
        llama_sampler_accept(s->smpl, tok);

        char piece[256];
        int32_t n = llama_token_to_piece(s->vocab, tok, piece, sizeof(piece) - 1, 0, true);
        if (n > 0) {
            piece[n] = '\0';
            out.append(piece, (size_t) n);
        }

        llama_batch batch = llama_batch_get_one(&tok, 1);
        if (llama_decode(s->lctx, batch) != 0) {
            set_error("Decode failed at token " + std::to_string(i) + ".");
            break;
        }
        n_past += 1;
    }

    return env->NewStringUTF(out.c_str());
}

JNIEXPORT void JNICALL
Java_org_cycloptics_app_engine_VlmBridge_nativeFree(JNIEnv *, jclass, jlong handle) {
    auto * s = reinterpret_cast<Session *>(handle);
    if (!s) return;
    std::lock_guard<std::mutex> lock(s->mu);
    if (s->smpl)  llama_sampler_free(s->smpl);
    if (s->mctx)  mtmd_free(s->mctx);
    if (s->lctx)  llama_free(s->lctx);
    if (s->model) llama_model_free(s->model);
    delete s;
}

} // extern "C"
