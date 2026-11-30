// Reproduces the teardown crash seen on device at 20:08:35:
//
//   #00 pthread_mutex_unlock
//   #01 std::__ndk1::mutex::unlock()
//   #02 art_quick_generic_jni_trampoline
//   #07 org.cycloptics.app.engine.VlmBridge$Session.close
//   #11 org.cycloptics.app.engine.OcrEngine.close
//   signal 11 (SIGSEGV), code 9 (SEGV_MTESERR)
//
// nativeFree() took a lock_guard on s->mu and then called `delete s` inside that
// scope. The guard's destructor runs AFTER the delete, so it unlocks a mutex that
// lives in freed memory. Under MTE the allocator retags the block on free, so the
// unlock is a tag mismatch and the process dies; without MTE it usually survives
// by luck, which is why this only crashed sometimes.
//
// ASan does NOT catch this: the offending access happens inside pthread_mutex_unlock
// in libc, which is not instrumented. MTE checks it in hardware, which is why the
// device found it and a host sanitizer did not. So this test asserts the ORDERING
// directly, with a mutex that records whether it was unlocked after destruction.
//
//   c++ -std=c++17 -o /tmp/t tests/free_under_lock_test.cpp && /tmp/t
//
// Returns 0 only if the bad pattern is detected and the good pattern is clean.

#include <cstdio>
#include <mutex>

namespace {

bool unlock_after_destroy = false;

// Stand-in for std::mutex that notices the illegal ordering.
struct TrackedMutex {
    bool destroyed = false;

    void lock() {}
    void unlock() {
        if (destroyed) unlock_after_destroy = true;
    }
    ~TrackedMutex() { destroyed = true; }
};

struct Session {
    TrackedMutex mu;
    void * model = nullptr;
    void * lctx  = nullptr;
};

// The original code: the guard is still alive when the object is destroyed.
void free_bad(Session * s) {
    std::lock_guard<TrackedMutex> lock(s->mu);
    s->model = nullptr;
    s->lctx  = nullptr;
    delete s;                       // mutex dies here...
}                                   // ...and is unlocked here. Use after free.

// The fix: release the lock before destroying the object that owns it.
void free_good(Session * s) {
    {
        std::lock_guard<TrackedMutex> lock(s->mu);
        s->model = nullptr;
        s->lctx  = nullptr;
    }                               // unlocked while s is still valid
    delete s;
}

int failures = 0;

void check(bool ok, const char * what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

} // namespace

int main() {
    unlock_after_destroy = false;
    free_bad(new Session());
    check(unlock_after_destroy,
          "old pattern unlocks the mutex after the session is destroyed (the device crash)");

    unlock_after_destroy = false;
    free_good(new Session());
    check(!unlock_after_destroy,
          "fixed pattern releases the lock before destroying the session");

    std::printf("\n%d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
