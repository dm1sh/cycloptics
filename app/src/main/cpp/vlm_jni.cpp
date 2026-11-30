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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include <dirent.h>
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <mutex>

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <sys/prctl.h>
#include <vector>

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#define TAG "cycloptics.vlm"

// Logcat is not a reliable place to keep diagnostics: once the native code was
// optimised, the encoder logged faster than logd would accept and a device
// capture came back with zero app lines and 521 records dropped. Everything here
// therefore also goes to a file the app owns and the user can hand over.
namespace cycloptics_diag {

inline std::mutex & log_mutex() {
    static std::mutex m;
    return m;
}

inline FILE * & log_file() {
    static FILE * f = nullptr;
    return f;
}

inline void append(const char * tag, const char * text) {
    std::lock_guard<std::mutex> guard(log_mutex());
    FILE * f = log_file();
    if (!f) return;
    struct timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    struct tm tm{};
    localtime_r(&ts.tv_sec, &tm);
    // One fprintf per record: the file is opened append-mode, so a single small
    // write stays atomic against the Kotlin writer on the same path.
    fprintf(f, "%02d-%02d %02d:%02d:%02d.%03ld I %s: %s",
            tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec,
            ts.tv_nsec / 1000000, tag, text);
    if (text[0] && text[strlen(text) - 1] != '\n') fputc('\n', f);
    fflush(f);
}

inline void open(const char * path) {
    std::lock_guard<std::mutex> guard(log_mutex());
    if (log_file()) fclose(log_file());
    log_file() = fopen(path, "a");
}

inline void vlogf(int prio, const char * fmt, va_list ap) {
    char buf[2048];
    vsnprintf(buf, sizeof(buf), fmt, ap);
    __android_log_write(prio, TAG, buf);
    append(TAG, buf);
}

inline void logf(int prio, const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vlogf(prio, fmt, ap);
    va_end(ap);
}

// llama.cpp and mtmd hand over already-formatted text, often a line at a time.
inline void llama_sink(ggml_log_level level, const char * text, void *) {
    if (!text) return;
    int prio = ANDROID_LOG_INFO;
    if (level == GGML_LOG_LEVEL_ERROR) prio = ANDROID_LOG_ERROR;
    else if (level == GGML_LOG_LEVEL_WARN) prio = ANDROID_LOG_WARN;
    else if (level == GGML_LOG_LEVEL_DEBUG) prio = ANDROID_LOG_DEBUG;
    __android_log_write(prio, "cycloptics.llama", text);
    append("cycloptics.llama", text);
}

} // namespace cycloptics_diag

#define LOGI(...) cycloptics_diag::logf(ANDROID_LOG_INFO,  __VA_ARGS__)
#define LOGE(...) cycloptics_diag::logf(ANDROID_LOG_ERROR, __VA_ARGS__)

namespace {

thread_local std::string g_last_error;

// Hard ceiling for one image, so a slow device fails with an explanation rather
// than spinning forever. Generous: a whole page should take well under this.
constexpr int64_t kRecognizeDeadlineUs = 60 * 1000000;

// Bit flags for the vision encoder, mirrored in VlmBridge.VisionMode.
constexpr jint kVisionFlashAttn   = 1;
constexpr jint kVisionCheckpoints = 2;

// How often to give ggml a chance to stop mid-encode. See the cb_eval comment.
constexpr int64_t kEvalCheckpointNodes = 8;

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
    // Wall-clock guard. ggml calls the eval callback per node, so this also
    // bounds a single uninterruptible-by-design encode pass.
    std::atomic<int64_t> deadline_us{0};
    std::atomic<bool>   timed_out{false};
    std::atomic<int64_t> eval_nodes{0};
    // Encoder profiling: node groups are timed so a slow or wedged op is named
    // in logcat instead of leaving us guessing.
    std::atomic<int64_t> enc_start_us{0};
    std::atomic<int64_t> enc_last_us{0};
    std::atomic<int64_t> enc_group_start{0};
    std::mutex          mu;

    bool should_stop() {
        if (cancelled.load()) return true;
        const int64_t dl = deadline_us.load();
        if (dl > 0 && ggml_time_us() > dl) {
            timed_out.store(true);
            return true;
        }
        return false;
    }
};

// Route llama.cpp / ggml logging into logcat instead of stderr.
void llama_log_to_logcat(ggml_log_level level, const char * text, void *) {
    int prio = ANDROID_LOG_INFO;
    if (level == GGML_LOG_LEVEL_ERROR) prio = ANDROID_LOG_ERROR;
    else if (level == GGML_LOG_LEVEL_WARN) prio = ANDROID_LOG_WARN;
    else if (level == GGML_LOG_LEVEL_DEBUG) prio = ANDROID_LOG_DEBUG;
    if (text && *text) __android_log_write(prio, "cycloptics.llama", text);
}

// Per-thread CPU accounting. The encoder is running at roughly 1 GFLOP/s on a
// Tensor G4, which is scalar-single-core territory, so the question is whether
// the ggml workers are (a) not running in parallel, (b) confined to the little
// cores, or (c) starved. utime+stime vs wall time answers (a); `cpuset` answers
// (b) -- Android puts THREAD_PRIORITY_BACKGROUND threads in /background, which
// is little-cores-only; a CPU-time total far below wall time answers (c).
struct ThreadSnap { long utime = 0; long stime = 0; };

static ThreadSnap snap_threads(const char * when) {
    ThreadSnap total;
    DIR * d = opendir("/proc/self/task");
    if (!d) return total;
    struct dirent * e;
    int shown = 0;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') continue;
        const int tid = atoi(e->d_name);
        if (tid <= 0) continue;
        long nice = 0; int cpu = -1; char comm[64] = "?"; char cpuset[64] = "?";
        char path[96];
        snprintf(path, sizeof path, "/proc/self/task/%d/stat", tid);
        FILE * f = fopen(path, "r");
        if (!f) continue;
        char buf[1024];
        size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        if (n == 0) continue;
        buf[n] = 0;
        char * close = strrchr(buf, ')');
        char * open = strchr(buf, '(');
        if (!close || !open) continue;
        size_t len = (size_t)(close - open - 1);
        if (len >= sizeof comm) len = sizeof comm - 1;
        memcpy(comm, open + 1, len); comm[len] = 0;
        long vals[40] = {0};
        int idx = 0;
        char * tok = strtok(close + 1, " ");
        while (tok && idx < 40) { vals[idx++] = strtol(tok, nullptr, 10); tok = strtok(nullptr, " "); }
        nice = vals[19 - 3];
        cpu  = (int) vals[39 - 3];
        const long ut = vals[14 - 3], st = vals[15 - 3];
        total.utime += ut; total.stime += st;
        snprintf(path, sizeof path, "/proc/self/task/%d/cpuset", tid);
        FILE * g = fopen(path, "r");
        cpuset[0] = 0;
        if (g) {
            if (fgets(cpuset, sizeof cpuset, g)) {
                char * nl = strchr(cpuset, '\n');
                if (nl) *nl = 0;
            }
            fclose(g);
        }
        // Only report threads that have burned real CPU, plus the caller.
        if (ut + st > 20 || tid == (int) gettid()) {
            LOGI("thread[%s] tid=%d %-16s nice=%ld cpu=%d utime=%ld stime=%ld cpuset=%s",
                 when, tid, comm, nice, cpu, ut, st, cpuset);
            shown++;
        }
        if (shown > 24) break;
    }
    closedir(d);
    LOGI("thread[%s] totals: utime=%ld stime=%ld ticks (USER_HZ=%ld)",
         when, total.utime, total.stime, sysconf(_SC_CLK_TCK));
    return total;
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
    llama_log_set(cycloptics_diag::llama_sink, nullptr);
    // mtmd-helper.cpp keeps its OWN logger (mtmd-helper-common.h), defaulting to
    // fputs(stderr), and mtmd_log_set() does not touch it. On Android stderr goes
    // nowhere, so the helper's "image slice encoded in N ms" and every decode
    // error were silently discarded -- which is why a stalled run showed no
    // cause. mtmd_helper_log_set() sets both loggers.
    mtmd_helper_log_set(cycloptics_diag::llama_sink, nullptr);
    llama_backend_init();
}

// ---------------------------------------------------------------------------
// Throughput self-test.
//
// The encoder measures ~1 GFLOP/s on a Pixel 9 across four big cores, which is
// roughly 300x below what fp16 NEON should do and still slower than scalar code.
// Optimising the build from -O0 to -O2 did not change it, so the next question is
// not "is the pipeline slow" but "is ggml itself slow, and on which path".
//
// This multiplies the exact encoder shape in isolation, with no model, no image
// and no tokenizer, and reports GFLOP/s per configuration:
//   * fp16 weights vs fp32 weights  -> is the fp16 kernel the problem?
//   * 1 thread vs N threads         -> does parallelism actually help?
//   * normal vs use_ref             -> is the "optimised" path already the
//                                      reference path in disguise?
// It also reports the CPU frequency and the MTE mode, since either can dominate.
// ---------------------------------------------------------------------------
namespace {

double read_freq_mhz(int cpu) {
    char path[128];
    snprintf(path, sizeof(path),
             "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", cpu);
    FILE * f = fopen(path, "r");
    if (!f) return -1.0;
    long khz = 0;
    if (fscanf(f, "%ld", &khz) != 1) khz = 0;
    fclose(f);
    return khz / 1000.0;
}

struct BenchResult {
    double gflops;
    double ms;
};

BenchResult bench_mul_mat(ggml_backend_t backend, ggml_type wtype,
                          int m, int n, int k, int n_threads, bool use_ref) {
    struct ggml_init_params params{};
    // no_alloc: the backend buffer owns the data, so nothing is double-allocated.
    params.mem_size = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
    params.no_alloc = true;
    struct ggml_context * ctx = ggml_init(params);
    if (!ctx) return {0.0, 0.0};

    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, wtype, k, m);
    struct ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    struct ggml_tensor * c = ggml_mul_mat(ctx, a, b);
    ggml_set_name(a, "weights");
    ggml_set_name(b, "acts");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return {0.0, 0.0}; }

    // Deterministic, non-zero, and well inside normal range: denormals would be a
    // confound, so nothing here is near zero.
    std::vector<float> host((size_t) k * m);
    for (size_t i = 0; i < host.size(); i++) host[i] = 0.25f + (float) (i % 97) / 128.0f;
    if (wtype == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> half(host.size());
        ggml_fp32_to_fp16_row(host.data(), half.data(), (int64_t) host.size());
        ggml_backend_tensor_set(a, half.data(), 0, half.size() * sizeof(ggml_fp16_t));
    } else if (wtype == GGML_TYPE_F32) {
        ggml_backend_tensor_set(a, host.data(), 0, host.size() * sizeof(float));
    }
    std::vector<float> acts((size_t) k * n);
    for (size_t i = 0; i < acts.size(); i++) acts[i] = 0.5f + (float) (i % 53) / 64.0f;
    ggml_backend_tensor_set(b, acts.data(), 0, acts.size() * sizeof(float));

    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, c);

    ggml_backend_cpu_set_n_threads(backend, n_threads);
    ggml_backend_cpu_set_use_ref(backend, use_ref);

    // Warm up once so the timed run does not include first-touch page faults.
    ggml_backend_graph_compute(backend, graph);
    const int64_t t0 = ggml_time_us();
    ggml_backend_graph_compute(backend, graph);
    const int64_t t1 = ggml_time_us();

    const double secs = (t1 - t0) / 1e6;
    const double flops = 2.0 * (double) m * (double) n * (double) k;
    BenchResult r{secs > 0 ? flops / secs / 1e9 : 0.0, secs * 1000.0};

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return r;
}

} // namespace

JNIEXPORT jstring JNICALL
Java_org_cycloptics_app_engine_VlmBridge_nativeSelfTest(JNIEnv * env, jclass, jint threads) {
    const int nth = threads > 0 ? threads : 4;
    // The real encoder shape: 1152x1152 projection over 696 patches.
    const int m = 1152, n = 696, k = 1152;
    const double gflop = 2.0 * m * n * k / 1e9;

    LOGI("selftest: start, shape %dx%dx%d = %.2f GFLOP per multiply, threads=%d", m, n, k, gflop, nth);
    LOGI("selftest: %s", llama_print_system_info());

    for (int cpu = 0; cpu < 8; cpu++) {
        double mhz = read_freq_mhz(cpu);
        if (mhz > 0) LOGI("selftest: cpu%d %.0f MHz", cpu, mhz);
    }
    // MTE is on for debuggable apps on capable devices; synchronous tag checks
    // are a debugging aid that can dominate a memory-bound kernel.
    long tagctl = prctl(PR_GET_TAGGED_ADDR_CTRL, 0, 0, 0, 0);
    LOGI("selftest: PR_GET_TAGGED_ADDR_CTRL=%ld (bit0=tagged addr, bits1-2=MTE TCF: 1=sync 2=async)", tagctl);

    ggml_backend_t backend = ggml_backend_cpu_init();
    if (!backend) {
        return env->NewStringUTF("selftest: could not create a CPU backend");
    }

    std::string report;
    char line[256];
    struct Case { const char * label; ggml_type type; int threads; bool ref; };
    const Case cases[] = {
        {"fp16 1thread",  GGML_TYPE_F16, 1,   false},
        {"fp16 Nthreads", GGML_TYPE_F16, nth, false},
        {"fp16 use_ref",  GGML_TYPE_F16, 1,   true},
        {"fp32 1thread",  GGML_TYPE_F32, 1,   false},
        {"fp32 Nthreads", GGML_TYPE_F32, nth, false},
    };
    for (const Case & c : cases) {
        BenchResult r = bench_mul_mat(backend, c.type, m, n, k, c.threads, c.ref);
        snprintf(line, sizeof(line), "%-14s %8.1f ms  %7.2f GFLOP/s", c.label, r.ms, r.gflops);
        LOGI("selftest: %s", line);
        report += line;
        report += "\n";
    }
    for (int cpu = 4; cpu < 8; cpu++) {
        double mhz = read_freq_mhz(cpu);
        if (mhz > 0) LOGI("selftest: after, cpu%d %.0f MHz", cpu, mhz);
    }
    ggml_backend_cpu_set_use_ref(backend, false);
    ggml_backend_free(backend);
    LOGI("selftest: done");
    return env->NewStringUTF(report.c_str());
}

JNIEXPORT jboolean JNICALL
Java_org_cycloptics_app_engine_VlmBridge_nativeSetLogFile(JNIEnv * env, jclass, jstring path_) {
    if (!path_) return JNI_FALSE;
    const char * c = env->GetStringUTFChars(path_, nullptr);
    if (!c) return JNI_FALSE;
    cycloptics_diag::open(c);
    env->ReleaseStringUTFChars(path_, c);
    return cycloptics_diag::log_file() ? JNI_TRUE : JNI_FALSE;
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
        jint threads, jint n_ctx, jint n_batch, jint image_max_tokens,
        jint vision_mode) {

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
    // Lets Cancel and the deadline interrupt llama_decode mid-graph instead of
    // only between sampled tokens. The vision encoder is covered separately by
    // mcp.cb_eval below.
    cp.abort_callback      = [](void * data) -> bool {
        return static_cast<Session *>(data)->should_stop();
    };
    cp.abort_callback_data = s;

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
    mcp.n_threads      = cp.n_threads;
    // Warmup is NOT optional here. mtmd resolves flash_attn AUTO -> ENABLED only
    // inside warmup(); with warmup off, AUTO falls through to the non-flash
    // branch of build_attn(), which materialises the whole
    // [n_patches x n_patches x n_head] score matrix -- ~1.5 GB at 4876 patches,
    // twice over, per layer. That is what made a whole-page encode look like a
    // hang. PaddleOCR-VL pins its warmup to 28x28 patches, so this costs about a
    // second and probes the backend for real instead of us guessing.
    mcp.warmup         = true;
    mcp.media_marker   = mtmd_default_marker();
    mcp.flash_attn_type = (vision_mode & kVisionFlashAttn)
                        ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    mcp.print_timings  = true;
    LOGI("vision mode: flash_attn=%s checkpoints=%s",
         (vision_mode & kVisionFlashAttn) ? "auto" : "disabled",
         (vision_mode & kVisionCheckpoints) ? "on" : "off");
    // The only way to interrupt the vision encoder. The semantics matter:
    // ggml_backend_sched_compute_splits() asks `callback(node, ask=true)` while
    // scanning forward, and batches every node we decline into ONE compute call.
    // Declining everything is fastest but uninterruptible; accepting everything
    // gives a cancellation point per node but serialises the graph into ~900
    // synchronised single-node computes, which is far slower than the encode
    // itself. So accept only every kEvalCheckpointNodes-th node -- a handful of
    // boundaries across the graph -- and immediately when a stop is pending.
    // Returning false from the ask=false call is what actually aborts.
    if (vision_mode & kVisionCheckpoints) {
        mcp.cb_eval = [](ggml_tensor * t, bool ask, void * data) -> bool {
            auto * sess = static_cast<Session *>(data);
            const int64_t now = ggml_time_us();
            if (ask) {
                const int64_t idx = sess->eval_nodes.fetch_add(1);
                const bool checkpoint = sess->should_stop() ||
                    (idx + 1) % kEvalCheckpointNodes == 0;
                if (checkpoint) {
                    // Logged BEFORE the group is computed. If the encode wedges,
                    // the last line names the group it wedged in.
                    LOGI("enc: nodes %lld..%lld -> %s '%s' ne=[%lld,%lld,%lld,%lld] @%.2fs",
                         (long long) sess->enc_group_start.load(), (long long) idx,
                         ggml_op_name(t->op), t->name,
                         (long long) t->ne[0], (long long) t->ne[1],
                         (long long) t->ne[2], (long long) t->ne[3],
                         (now - sess->enc_start_us.load()) / 1e6);
                    sess->enc_last_us.store(now);
                }
                return checkpoint;
            }
            LOGI("enc: group done in %.0f ms @%.2fs",
                 (now - sess->enc_last_us.load()) / 1e3,
                 (now - sess->enc_start_us.load()) / 1e6);
            sess->enc_group_start.store(sess->eval_nodes.load());
            return !sess->should_stop();
        };
        mcp.cb_eval_user_data = s;
    }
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

    // Definitive proof of which SIMD kernels this build actually has: look for
    // NEON / DOTPROD / FP16_VECTOR_ARITHMETIC here when triaging a slow device.
    LOGI("ggml system info: %s", llama_print_system_info());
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
    s->timed_out.store(false);
    s->eval_nodes.store(0);
    s->enc_group_start.store(0);
    s->enc_start_us.store(ggml_time_us());
    s->enc_last_us.store(ggml_time_us());
    s->deadline_us.store(ggml_time_us() + kRecognizeDeadlineUs);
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

    // Walk the chunks ourselves rather than calling mtmd_helper_eval_chunks, so
    // Cancel is honoured between chunks. mtmd_helper_eval_chunks would run the
    // whole prompt -- including the expensive image encode -- uninterruptibly.
    llama_pos n_past = 0;
    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    int64_t t_prefill = ggml_time_us();
    rc = 0;
    for (size_t i = 0; i < n_chunks; i++) {
        if (s->should_stop()) { rc = -1; break; }
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
        const bool last = (i + 1 == n_chunks);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            // Split encode from decode so the log says which one is slow.
            // mtmd_helper_eval_chunk_single does both and, upstream,
            // print_timings is stored but never used -- so it reports nothing.
            LOGI("prefill: encoding image chunk %zu/%zu", i + 1, n_chunks);
            const int64_t t_enc = ggml_time_us();
            s->enc_start_us.store(t_enc);
            s->enc_last_us.store(t_enc);
            s->eval_nodes.store(0);
            s->enc_group_start.store(0);
            const ThreadSnap before = snap_threads("pre-encode");
            rc = mtmd_encode_chunk(s->mctx, chunk);
            const double enc_s = (ggml_time_us() - t_enc) / 1e6;
            const ThreadSnap after = snap_threads("post-encode");
            const double cpu_s = (double) ((after.utime - before.utime) +
                                           (after.stime - before.stime)) /
                                 (double) sysconf(_SC_CLK_TCK);
            // cpu_s / enc_s is the effective parallelism: ~1 means the workers
            // are not running together, ~4 means they are and the kernels are
            // simply slow, well under 1 means they are being starved.
            LOGI("prefill: vision encode %s in %.2fs, cpu=%.2fs, parallelism=%.2fx",
                 rc == 0 ? "ok" : "FAILED", enc_s, cpu_s, enc_s > 0 ? cpu_s / enc_s : 0.0);
            if (rc != 0) break;
            if (s->should_stop()) { rc = -1; break; }

            float * embd = mtmd_get_output_embd(s->mctx);
            if (!embd) {
                set_error("The vision encoder returned no embeddings.");
                rc = -1;
                break;
            }
            const int64_t t_dec = ggml_time_us();
            LOGI("prefill: feeding image embeddings to the decoder");
            rc = mtmd_helper_decode_image_chunk(s->mctx, s->lctx, chunk, embd,
                                                n_past, /*seq_id=*/0, s->n_batch,
                                                &n_past, nullptr, nullptr);
            LOGI("prefill: image decode %s in %.2fs",
                 rc == 0 ? "ok" : "FAILED", (ggml_time_us() - t_dec) / 1e6);
            if (rc != 0) break;
        } else {
            rc = mtmd_helper_eval_chunk_single(s->mctx, s->lctx, chunk,
                                               n_past, /*seq_id=*/0, s->n_batch,
                                               /*logits_last=*/last, &n_past);
            if (rc != 0) break;
        }
    }
    LOGI("prefill: %zu chunks, n_past=%d, %.2fs%s", n_chunks, (int) n_past,
         (ggml_time_us() - t_prefill) / 1e6, s->cancelled.load() ? " (cancelled)" : "");
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bmp);
    if (s->timed_out.load()) {
        set_error("Reading this image took longer than " +
                  std::to_string(kRecognizeDeadlineUs / 1000000) +
                  "s and was stopped. Lower the vision token budget in Settings, "
                  "or crop a smaller part of the page.");
        return nullptr;
    }
    if (s->cancelled.load()) {
        set_error("Cancelled.");
        return nullptr;
    }
    if (rc != 0) {
        set_error("Prefill failed (code " + std::to_string(rc) +
                  "). The crop may be too large for the context window.");
        return nullptr;
    }

    const int32_t limit = max_tokens > 0 ? max_tokens : 1024;
    const uint32_t ctx_size = llama_n_ctx_seq(s->lctx);
    std::string out;
    out.reserve(1024);
    const int64_t t_decode = ggml_time_us();
    int32_t produced = 0;

    for (int32_t i = 0; i < limit; i++) {
        if (s->should_stop()) break;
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
        produced++;
    }

    const double secs = (ggml_time_us() - t_decode) / 1e6;
    LOGI("decode: %d tokens in %.2fs (%.1f tok/s)%s", produced, secs,
         secs > 0 ? produced / secs : 0.0, s->cancelled.load() ? " (cancelled)" : "");
    return env->NewStringUTF(out.c_str());
}

JNIEXPORT void JNICALL
Java_org_cycloptics_app_engine_VlmBridge_nativeFree(JNIEnv *, jclass, jlong handle) {
    auto * s = reinterpret_cast<Session *>(handle);
    if (!s) return;
    // The lock must be released BEFORE the session is deleted. Holding a
    // lock_guard across `delete s` means the guard's destructor unlocks a mutex
    // that is already freed: under MTE the allocator retags the block on free, so
    // that unlock is a tag mismatch and the process dies with SEGV_MTESERR
    // inside pthread_mutex_unlock. That is exactly the tombstone from the device
    // (VlmBridge$Session.close -> OcrEngine.close). Without MTE it usually
    // survives by luck, which is why it only crashed sometimes.
    {
        std::lock_guard<std::mutex> lock(s->mu);
        if (s->smpl)  llama_sampler_free(s->smpl);
        if (s->mctx)  mtmd_free(s->mctx);
        if (s->lctx)  llama_free(s->lctx);
        if (s->model) llama_model_free(s->model);
        s->smpl = nullptr;
        s->mctx = nullptr;
        s->lctx = nullptr;
        s->model = nullptr;
    }
    delete s;
}

} // extern "C"
