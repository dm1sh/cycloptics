// Replays ggml_backend_sched_compute_splits()'s callback loop
// (ggml/src/ggml-backend.cpp:2258-2288 at b12621) against our cb_eval policy, to
// check we get few compute calls when running and a prompt stop when cancelled.
#include <atomic>
#include <cstdio>
#include <cstdint>

static constexpr int64_t kEvalCheckpointNodes = 16;

struct Session {
    std::atomic<bool> cancelled{false};
    std::atomic<int64_t> deadline_us{0};
    std::atomic<bool> timed_out{false};
    std::atomic<int64_t> eval_nodes{0};
    int64_t now = 0;
    bool should_stop() {
        if (cancelled.load()) return true;
        int64_t dl = deadline_us.load();
        if (dl > 0 && now > dl) { timed_out.store(true); return true; }
        return false;
    }
};

static bool cb_eval(bool ask, void * data) {
    auto * s = static_cast<Session *>(data);
    if (ask) {
        if (s->should_stop()) return true;
        return (s->eval_nodes.fetch_add(1) + 1) % kEvalCheckpointNodes == 0;
    }
    return !s->should_stop();
}

struct Result { int compute_calls; int nodes_done; bool aborted; };

// cancel_after < 0 means never cancel. Each computed node advances the clock.
static Result run(int n_nodes, int cancel_after, int64_t deadline = 0) {
    Session s;
    s.deadline_us.store(deadline);
    Result r{0, 0, false};
    for (int j0 = 0; j0 < n_nodes; j0++) {
        bool need = cb_eval(true, &s);
        int j1 = j0;
        while (!need && j1 < n_nodes - 1) {
            need = cb_eval(true, &s);
            ++j1;
        }
        // ggml_backend_graph_compute_async over [j0, j1]
        r.compute_calls++;
        for (int k = j0; k <= j1; k++) {
            r.nodes_done++;
            s.now += 1000;                       // 1 ms of pretend work per node
            if (cancel_after >= 0 && r.nodes_done >= cancel_after) s.cancelled.store(true);
        }
        if (need && !cb_eval(false, &s)) { r.aborted = true; break; }
        j0 = j1;
    }
    return r;
}

int main() {
    int fails = 0;
    auto check = [&](const char * name, bool ok, const char * detail) {
        printf("%-46s %s   %s\n", name, ok ? "PASS" : "FAIL", detail);
        if (!ok) fails++;
    };

    Result a = run(927, -1);
    char buf[160];
    snprintf(buf, sizeof buf, "%d compute calls for 927 nodes, %d done", a.compute_calls, a.nodes_done);
    check("uncancelled: batched, not per-node", a.compute_calls <= 927 / 16 + 2 && a.nodes_done == 927 && !a.aborted, buf);

    Result b = run(927, 100);
    snprintf(buf, sizeof buf, "stopped after %d/927 nodes in %d calls", b.nodes_done, b.compute_calls);
    check("cancel at node 100 stops promptly", b.aborted && b.nodes_done <= 100 + kEvalCheckpointNodes, buf);

    Result c = run(927, 1);
    snprintf(buf, sizeof buf, "stopped after %d nodes", c.nodes_done);
    check("cancel immediately stops at first checkpoint", c.aborted && c.nodes_done <= kEvalCheckpointNodes, buf);

    // Deadline: 250 ms of work at 1 ms/node => must stop near node 250.
    Result d = run(927, -1, 250000);
    snprintf(buf, sizeof buf, "stopped after %d nodes (deadline 250)", d.nodes_done);
    check("deadline aborts the graph", d.aborted && d.nodes_done <= 250 + kEvalCheckpointNodes + 1, buf);

    Result e = run(40, -1);
    snprintf(buf, sizeof buf, "%d calls, %d done", e.compute_calls, e.nodes_done);
    check("short graph completes fully", e.nodes_done == 40 && !e.aborted, buf);

    printf("\n%s\n", fails ? "FAILURES" : "all checks passed");
    return fails ? 1 : 0;
}
