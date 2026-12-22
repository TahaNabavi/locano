// mock_ggml_base.cpp - Minimal mock of ggml-base-orig.dll for native tests.
//
// Exports the two required intercepted functions plus the optional helpers
// that locano_probe uses, and exposes a few mockggml_* test hooks. Build
// variants omit required/optional exports via compile definitions.

#include <windows.h>
#include <cstring>
#include <cstdint>
#include <cstddef>

#include "ggml_abi.h"

using locano_ggml_abi::ggml_tensor;

typedef bool (*eval_cb_fn)(ggml_tensor* t, bool ask, void* user_data);

namespace {
struct Entry {
    void* sched = nullptr;
    eval_cb_fn cb = nullptr;
    void* ud = nullptr;
};
Entry g_entries[16];
int g_set_cb_calls = 0;
int g_tensor_get_calls = 0;
int g_mock_backend_sentinel = 0;

Entry* find_entry(void* sched, bool create) {
    for (auto& e : g_entries) {
        if (e.sched == sched) return &e;
    }
    if (!create) return nullptr;
    for (auto& e : g_entries) {
        if (e.sched == nullptr) {
            e.sched = sched;
            return &e;
        }
    }
    return nullptr;
}

int64_t qpc_us() {
    static LARGE_INTEGER freq = [] {
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        return f;
    }();
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    if (freq.QuadPart <= 0) return 0;
    return static_cast<int64_t>((now.QuadPart * 1000000LL) / freq.QuadPart);
}
} // namespace

extern "C" {

__declspec(dllexport) void mockggml_reset() {
    std::memset(g_entries, 0, sizeof(g_entries));
    g_set_cb_calls = 0;
    g_tensor_get_calls = 0;
}

__declspec(dllexport) int mockggml_set_cb_calls() { return g_set_cb_calls; }
__declspec(dllexport) int mockggml_tensor_get_calls() { return g_tensor_get_calls; }

__declspec(dllexport) int mockggml_invoke_cb(void* sched, ggml_tensor* t, int ask) {
    Entry* e = find_entry(sched, false);
    if (!e || !e->cb) return -1;
    return e->cb(t, ask != 0, e->ud) ? 1 : 0;
}

__declspec(dllexport) int mockggml_has_cb(void* sched) {
    Entry* e = find_entry(sched, false);
    return (e && e->cb) ? 1 : 0;
}

#ifndef MOCK_OMIT_REQUIRED_SETCB
__declspec(dllexport) void ggml_backend_sched_set_eval_callback(
    void* sched, eval_cb_fn callback, void* user_data) {
    ++g_set_cb_calls;
    Entry* e = find_entry(sched, true);
    if (e) {
        e->cb = callback;
        e->ud = user_data;
    }
}
#endif

#ifndef MOCK_OMIT_REQUIRED_GET
__declspec(dllexport) void ggml_backend_tensor_get(
    const ggml_tensor* tensor, void* data, size_t offset, size_t size) {
    ++g_tensor_get_calls;
    if (!tensor || !data || !tensor->data) return;
    const size_t n = static_cast<size_t>(tensor->nb[3] * tensor->ne[3]);
    if (offset >= n) return;
    size_t avail = n - offset;
    if (size < avail) avail = size;
    std::memcpy(data, static_cast<const uint8_t*>(tensor->data) + offset, avail);
}
#endif

#ifndef MOCK_OMIT_OPTIONAL
__declspec(dllexport) int64_t ggml_time_us() { return qpc_us(); }

__declspec(dllexport) int64_t ggml_nelements(const ggml_tensor* t) {
    if (!t) return 0;
    int64_t n = 1;
    for (int i = 0; i < locano_ggml_abi::GGML_MAX_DIMS; ++i) {
        if (t->ne[i] > 0) n *= t->ne[i];
    }
    return n;
}

__declspec(dllexport) size_t ggml_nbytes(const ggml_tensor* t) {
    if (!t) return 0;
    const int64_t n = ggml_nelements(t);
    if (n <= 0) return 0;
    if (t->type == 0) return static_cast<size_t>(n * 4); // F32
    if (t->type == 1) return static_cast<size_t>(n * 2); // F16
    return static_cast<size_t>(n);
}

__declspec(dllexport) const char* ggml_op_name(int32_t op) {
    (void)op;
    return "MOCK_OP";
}

__declspec(dllexport) const char* ggml_type_name(int32_t type) {
    (void)type;
    return "F32";
}

__declspec(dllexport) const char* ggml_backend_name(void* backend) {
    return backend ? "CPU" : "CPU";
}

__declspec(dllexport) void* ggml_backend_sched_get_tensor_backend(void* sched, ggml_tensor* node) {
    (void)node;
    return sched ? &g_mock_backend_sentinel : nullptr;
}

__declspec(dllexport) bool ggml_backend_buffer_is_host(void* buffer) {
    return buffer != nullptr;
}

__declspec(dllexport) const char* ggml_version() {
    return "mock-1.3.0";
}
#endif // MOCK_OMIT_OPTIONAL

// Always exported: identifies this mock to tests and keeps valid PE exports.
__declspec(dllexport) const char* mockggml_identity() {
    return "locano-probe-mock-ggml-base";
}

} // extern "C"
