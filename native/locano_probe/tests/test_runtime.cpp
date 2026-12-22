// test_runtime.cpp - Scenario-driven native runtime tests for locano_probe.
//
// Usage: locano_probe_runtime_tests <runtime_dir> <scenario>
//
// Each scenario runs in a fresh process because probe lifecycle is one-shot
// per process (and the DLL pins itself after lazy initialization).

#include <windows.h>

#include <cstdio>
#include <cstring>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>
#include <atomic>
#include <chrono>

#include "locano_probe.h"
#include "ggml_abi.h"

using locano_ggml_abi::ggml_tensor;

typedef bool (*eval_cb_fn)(ggml_tensor* t, bool ask, void* user_data);

typedef int  (__cdecl *init_fn)(void);
typedef void (__cdecl *shutdown_fn)(void);
typedef int  (__cdecl *is_active_fn)(void);
typedef int  (__cdecl *get_version_fn)(void);
typedef void (__cdecl *configure_fn)(const LocanoCaptureConfig*);
typedef int  (__cdecl *capture_status_fn)(int32_t*, int32_t*);
typedef int  (__cdecl *state_fn)(void);
typedef int  (__cdecl *diag_fn)(LocanoProbeDiagnostics*);
typedef void (__cdecl *set_cb_fn)(void*, eval_cb_fn, void*);
typedef void (__cdecl *tensor_get_fn)(const ggml_tensor*, void*, size_t, size_t);

typedef void (*mock_reset_fn)(void);
typedef int  (*mock_int_fn)(void);
typedef int  (*mock_invoke_fn)(void*, ggml_tensor*, int);
typedef int  (*mock_has_cb_fn)(void*);

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                          \
        }                                                                      \
    } while (0)

namespace {

struct ProbeApi {
    HMODULE mod = nullptr;
    init_fn init = nullptr;
    shutdown_fn shutdown = nullptr;
    is_active_fn is_active = nullptr;
    get_version_fn get_version = nullptr;
    configure_fn configure_capture = nullptr;
    capture_status_fn get_capture_status = nullptr;
    state_fn get_state = nullptr;
    diag_fn get_diagnostics = nullptr;
    set_cb_fn intercepted_set_cb = nullptr;
    tensor_get_fn intercepted_tensor_get = nullptr;
};

struct MockApi {
    HMODULE mod = nullptr;
    mock_reset_fn reset = nullptr;
    mock_int_fn set_cb_calls = nullptr;
    mock_int_fn tensor_get_calls = nullptr;
    mock_invoke_fn invoke_cb = nullptr;
    mock_has_cb_fn has_cb = nullptr;
};

std::wstring widen(const char* s) {
    if (!s) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (n <= 0) return std::wstring();
    std::wstring w(static_cast<size_t>(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, &w[0], n);
    return w;
}

template <typename T>
bool load_sym(HMODULE mod, const char* name, T* out) {
    *out = reinterpret_cast<T>(reinterpret_cast<void*>(GetProcAddress(mod, name)));
    return *out != nullptr;
}

bool load_probe(const wchar_t* dir, ProbeApi* api) {
    std::wstring path(dir);
    path += L"\\locano_probe.dll";
    api->mod = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!api->mod) {
        std::fprintf(stderr, "LoadLibraryExW(%ls) failed: %lu\n", path.c_str(), GetLastError());
        return false;
    }
    bool ok = true;
    ok &= load_sym(api->mod, "locano_probe_init", &api->init);
    ok &= load_sym(api->mod, "locano_probe_shutdown", &api->shutdown);
    ok &= load_sym(api->mod, "locano_probe_is_active", &api->is_active);
    ok &= load_sym(api->mod, "locano_probe_get_version", &api->get_version);
    ok &= load_sym(api->mod, "locano_probe_configure_capture", &api->configure_capture);
    ok &= load_sym(api->mod, "locano_probe_get_capture_status", &api->get_capture_status);
    ok &= load_sym(api->mod, "locano_probe_get_state", &api->get_state);
    ok &= load_sym(api->mod, "locano_probe_get_diagnostics", &api->get_diagnostics);
    ok &= load_sym(api->mod, "ggml_backend_sched_set_eval_callback", &api->intercepted_set_cb);
    ok &= load_sym(api->mod, "ggml_backend_tensor_get", &api->intercepted_tensor_get);
    return ok;
}

bool load_mock(MockApi* mock) {
    mock->mod = GetModuleHandleW(L"ggml-base-orig.dll");
    if (!mock->mod) return false;
    bool ok = true;
    ok &= load_sym(mock->mod, "mockggml_reset", &mock->reset);
    ok &= load_sym(mock->mod, "mockggml_set_cb_calls", &mock->set_cb_calls);
    ok &= load_sym(mock->mod, "mockggml_tensor_get_calls", &mock->tensor_get_calls);
    ok &= load_sym(mock->mod, "mockggml_invoke_cb", &mock->invoke_cb);
    ok &= load_sym(mock->mod, "mockggml_has_cb", &mock->has_cb);
    return ok;
}

bool get_diag(ProbeApi& api, LocanoProbeDiagnostics* d) {
    std::memset(d, 0, sizeof(*d));
    d->struct_size = static_cast<int32_t>(sizeof(*d));
    return api.get_diagnostics(d) == 1;
}

void make_tensor(ggml_tensor* t, const char* name, float* data, int32_t op = 1) {
    std::memset(t, 0, sizeof(*t));
    t->type = 0; // F32
    t->buffer = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000));
    t->ne[0] = 4;
    t->ne[1] = 1;
    t->ne[2] = 1;
    t->ne[3] = 1;
    t->nb[0] = 4;
    t->nb[1] = 16;
    t->nb[2] = 16;
    t->nb[3] = 16;
    t->op = op;
    t->data = data;
    std::snprintf(t->name, sizeof(t->name), "%s", name);
}

void make_config(LocanoCaptureConfig* cfg, bool enabled, int32_t max_bytes,
                 const char* name_filter, int32_t max_pending = 100,
                 int32_t max_rate = 0) {
    std::memset(cfg, 0, sizeof(*cfg));
    cfg->enabled = enabled ? 1 : 0;
    cfg->max_tensors_per_second = max_rate;
    cfg->max_tensor_bytes = max_bytes;
    cfg->max_pending_events = max_pending;
    cfg->capture_cpu = 1;
    cfg->capture_cuda = 1;
    if (name_filter) std::snprintf(cfg->name_filter, sizeof(cfg->name_filter), "%s", name_filter);
}

// ---------------------------------------------------------------------------
// Minimal synchronous named-pipe client for protocol tests
// ---------------------------------------------------------------------------

struct RawPipe {
    HANDLE h = INVALID_HANDLE_VALUE;
    ~RawPipe() { close(); }
    void close() {
        if (h != INVALID_HANDLE_VALUE) {
            CloseHandle(h);
            h = INVALID_HANDLE_VALUE;
        }
    }
};

bool open_pipe(RawPipe& p) {
    for (int i = 0; i < 200; ++i) {
        HANDLE h = CreateFileW(LOCANO_PROBE_PIPE_NAME_W, GENERIC_READ | GENERIC_WRITE,
                               0, nullptr, OPEN_EXISTING, 0, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            p.h = h;
            return true;
        }
        DWORD e = GetLastError();
        if (e == ERROR_PIPE_BUSY) {
            WaitNamedPipeW(LOCANO_PROBE_PIPE_NAME_W, 100);
        } else {
            Sleep(20);
        }
    }
    return false;
}

bool write_all(HANDLE h, const void* data, size_t size, bool split = false) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t off = 0;
    size_t chunks[3] = {3, 5, 0};
    size_t ci = 0;
    while (off < size) {
        size_t n = size - off;
        if (split) {
            n = (chunks[ci] && chunks[ci] < n) ? chunks[ci] : n;
            if (ci < 2) ++ci;
        }
        if (n > 0xFFFFFFFFull) return false;
        DWORD written = 0;
        if (!WriteFile(h, p + off, static_cast<DWORD>(n), &written, nullptr)) return false;
        if (written == 0) return false;
        off += written;
        if (split) Sleep(5);
    }
    return true;
}

bool read_all(HANDLE h, void* data, size_t size, bool slow = false) {
    uint8_t* p = static_cast<uint8_t*>(data);
    size_t off = 0;
    while (off < size) {
        DWORD got = 0;
        DWORD want = 1;
        if (!slow) {
            want = static_cast<DWORD>(size - off);
        }
        if (!ReadFile(h, p + off, want, &got, nullptr)) return false;
        if (got == 0 || got > size - off) return false;
        off += got;
    }
    return true;
}

bool send_frame(HANDLE h, int32_t magic, int32_t version, int32_t type,
                const void* payload, int32_t size, bool split = false) {
    LocanoIpcHeader hdr{magic, version, type, size};
    if (!write_all(h, &hdr, sizeof(hdr), split)) return false;
    if (size > 0 && payload) {
        if (!write_all(h, payload, static_cast<size_t>(size), split)) return false;
    }
    return true;
}

bool send_valid(HANDLE h, LocanoIpcMessageType type, const void* payload,
                int32_t size, bool split = false) {
    return send_frame(h, static_cast<int32_t>(LOCANO_PROBE_IPC_MAGIC),
                      LOCANO_PROBE_PROTOCOL_VERSION, static_cast<int32_t>(type),
                      payload, size, split);
}

bool read_frame(HANDLE h, int32_t expected_type, void* payload, size_t cap,
                size_t expected_size, bool slow = false) {
    LocanoIpcHeader hdr{};
    if (!read_all(h, &hdr, sizeof(hdr), slow)) return false;
    if (hdr.magic != static_cast<int32_t>(LOCANO_PROBE_IPC_MAGIC)) return false;
    if (hdr.version != LOCANO_PROBE_PROTOCOL_VERSION) return false;
    if (hdr.type != expected_type) return false;
    if (hdr.payload_size < 0) return false;
    if (static_cast<size_t>(hdr.payload_size) != expected_size) return false;
    if (static_cast<size_t>(hdr.payload_size) > cap) return false;
    if (hdr.payload_size > 0) {
        if (!read_all(h, payload, static_cast<size_t>(hdr.payload_size), slow)) return false;
    }
    return true;
}

bool handshake(HANDLE h, bool slow, LocanoHello* hello_out = nullptr) {
    LocanoHello hello{};
    if (!read_frame(h, static_cast<int32_t>(LocanoIpcMessageType::Hello),
                    &hello, sizeof(hello), sizeof(hello), slow)) {
        return false;
    }
    if (hello.protocol_version != LOCANO_PROBE_PROTOCOL_VERSION) return false;
    if (hello.min_client_version > LOCANO_PROBE_PROTOCOL_VERSION) return false;
    if (hello.pid != GetCurrentProcessId()) return false;
    if ((hello.capabilities & (LOCANO_PROBE_CAP_TENSOR_PAYLOAD |
                               LOCANO_PROBE_CAP_DIAGNOSTICS |
                               LOCANO_PROBE_CAP_CAPTURE_CONFIG)) !=
        (LOCANO_PROBE_CAP_TENSOR_PAYLOAD | LOCANO_PROBE_CAP_DIAGNOSTICS |
         LOCANO_PROBE_CAP_CAPTURE_CONFIG)) {
        return false;
    }
    if (std::strcmp(hello.probe_version, LOCANO_PROBE_BUILD_VERSION) != 0) return false;
    if (!send_valid(h, LocanoIpcMessageType::HelloAck, nullptr, 0, slow)) return false;
    if (hello_out) *hello_out = hello;
    return true;
}

bool heartbeat_roundtrip(HANDLE h) {
    if (!send_valid(h, LocanoIpcMessageType::Heartbeat, nullptr, 0)) return false;
    return read_frame(h, static_cast<int32_t>(LocanoIpcMessageType::Heartbeat),
                      nullptr, 0, 0);
}

bool request_diag(HANDLE h, LocanoProbeDiagnostics* out) {
    if (!send_valid(h, LocanoIpcMessageType::Diagnostics, nullptr, 0)) return false;
    return read_frame(h, static_cast<int32_t>(LocanoIpcMessageType::Diagnostics),
                      out, sizeof(*out), sizeof(*out));
}

// Returns true if the server closed the connection (writes fail) within ~2s.
bool wait_connection_closed(HANDLE h) {
    for (int i = 0; i < 100; ++i) {
        LocanoIpcHeader hdr{};
        hdr.magic = static_cast<int32_t>(LOCANO_PROBE_IPC_MAGIC);
        hdr.version = LOCANO_PROBE_PROTOCOL_VERSION;
        hdr.type = static_cast<int32_t>(LocanoIpcMessageType::Heartbeat);
        hdr.payload_size = 0;
        DWORD written = 0;
        BOOL ok = WriteFile(h, &hdr, sizeof(hdr), &written, nullptr);
        if (!ok) {
            DWORD e = GetLastError();
            if (e == ERROR_NO_DATA || e == ERROR_BROKEN_PIPE ||
                e == ERROR_PIPE_NOT_CONNECTED || e == ERROR_INVALID_HANDLE) {
                return true;
            }
        }
        Sleep(20);
    }
    return false;
}

// ---------------------------------------------------------------------------
// Scenarios
// ---------------------------------------------------------------------------

int scenario_full(const wchar_t* dir) {
    ProbeApi api;
    CHECK(load_probe(dir, &api));
    CHECK(api.get_version() == LOCANO_PROBE_PROTOCOL_VERSION);
    CHECK(api.get_state() == static_cast<int>(LocanoProbeState::Uninitialized));
    CHECK(api.init() == 1);
    CHECK(api.init() == 1); // idempotent while READY
    CHECK(api.is_active() == 1);
    CHECK(api.get_state() == static_cast<int>(LocanoProbeState::Ready));

    LocanoProbeDiagnostics d{};
    CHECK(get_diag(api, &d));
    CHECK(d.struct_size == static_cast<int32_t>(sizeof(d)));
    CHECK(d.protocol_version == LOCANO_PROBE_PROTOCOL_VERSION);
    CHECK(d.state == static_cast<int>(LocanoProbeState::Ready));
    CHECK(d.flags & LOCANO_FLAG_DLL_LOADED);
    CHECK(d.flags & LOCANO_FLAG_ORIGINAL_DLL_LOADED);
    CHECK(d.flags & LOCANO_FLAG_EXPORTS_RESOLVED);
    CHECK(d.flags & LOCANO_FLAG_PROBE_INITIALIZED);
    CHECK(d.flags & LOCANO_FLAG_IPC_SERVER_RUNNING);
    CHECK(!(d.flags & LOCANO_FLAG_IPC_CLIENT_CONNECTED));
    CHECK(!(d.flags & LOCANO_FLAG_HANDSHAKE_COMPLETED));
    CHECK(!(d.flags & LOCANO_FLAG_INTERCEPTION_OBSERVED));
    CHECK(!(d.flags & LOCANO_FLAG_TENSOR_EVENTS_RECEIVED));
    CHECK(!(d.flags & LOCANO_FLAG_INIT_FAILED));
    CHECK(d.init_attempts == 1);
    CHECK(d.init_failures == 0);
    CHECK(d.exports_resolved == 11);
    CHECK(d.exports_missing == 0);
    CHECK(d.required_exports_total == 2);
    CHECK(d.optional_exports_total == 9);
    CHECK(std::strlen(d.proxy_sha256) == 64);
    CHECK(std::strlen(d.original_sha256) == 64);
    CHECK(std::strcmp(d.original_version, "mock-1.3.0") == 0);
    CHECK(std::strcmp(d.build_version, LOCANO_PROBE_BUILD_VERSION) == 0);
    CHECK(d.log_path[0] != '\0');
    CHECK(GetFileAttributesA(d.log_path) != INVALID_FILE_ATTRIBUTES);

    // Diagnostics must reject zero/wrong struct_size.
    LocanoProbeDiagnostics bad{};
    bad.struct_size = 0;
    CHECK(api.get_diagnostics(&bad) == 0);
    bad.struct_size = 1234;
    CHECK(api.get_diagnostics(&bad) == 0);
    CHECK(api.get_diagnostics(nullptr) == 0);

    MockApi mock;
    CHECK(load_mock(&mock));
    mock.reset();

    // Manual export interception: setter forwards to original with wrapper.
    void* sched = reinterpret_cast<void*>(static_cast<uintptr_t>(0xCAFE));
    api.intercepted_set_cb(sched, nullptr, nullptr);
    CHECK(mock.set_cb_calls() == 1);
    CHECK(mock.has_cb(sched) == 1);

    // Direct ggml_backend_tensor_get interception preserves data and counts.
    float values[4] = {1.0f, 2.0f, 3.5f, -4.0f};
    float out[4] = {0};
    ggml_tensor t;
    make_tensor(&t, "blk.0.attn_q.weight", values);
    api.intercepted_tensor_get(&t, out, 0, sizeof(out));
    CHECK(mock.tensor_get_calls() == 1);
    CHECK(std::memcmp(out, values, sizeof(out)) == 0);
    CHECK(get_diag(api, &d));
    CHECK(d.flags & LOCANO_FLAG_INTERCEPTION_OBSERVED);
    CHECK(d.interception_export_calls >= 2);
    CHECK(d.interception_tensor_get_calls == 1);

    // Capture configuration + real callback invocation.
    LocanoCaptureConfig cfg;
    make_config(&cfg, true, 16, "blk.0", 10, 0);
    api.configure_capture(&cfg);
    CHECK(get_diag(api, &d));
    CHECK(d.flags & LOCANO_FLAG_TENSOR_CAPTURE_ENABLED);

    CHECK(mock.invoke_cb(sched, &t, 1) == 1); // ask: capture wants this node
    CHECK(mock.invoke_cb(sched, &t, 0) == 1); // exec: no original cb -> true
    CHECK(mock.tensor_get_calls() == 2);      // 1 direct + 1 payload fetch via original
    CHECK(get_diag(api, &d));
    CHECK(d.interception_callback_ask_calls == 1);
    CHECK(d.interception_callback_exec_calls == 1);
    CHECK(d.tensor_events_generated == 1);
    CHECK(d.pending_events == 1); // no IPC client, event stays queued
    CHECK(!(d.flags & LOCANO_FLAG_TENSOR_EVENTS_RECEIVED));
    int32_t captured = 0, dropped = 0;
    CHECK(api.get_capture_status(&captured, &dropped) == 1);
    CHECK(captured == 1 && dropped == 0);

    // Invalid config rejected, previous config remains enabled.
    LocanoCaptureConfig bad_cfg;
    make_config(&bad_cfg, true, 4097, "blk.0");
    api.configure_capture(&bad_cfg);
    CHECK(get_diag(api, &d));
    CHECK(d.last_error_operation_id == 19); // ProbeOperation::InvalidConfig
    CHECK(d.last_error_component == 6);     // LogComponent::TensorCapture
    CHECK(std::strstr(d.last_error_message, "max_tensor_bytes") != nullptr);
    CHECK(d.flags & LOCANO_FLAG_TENSOR_CAPTURE_ENABLED);

    api.shutdown();
    CHECK(api.get_state() == static_cast<int>(LocanoProbeState::Stopped));
    CHECK(api.is_active() == 0);
    api.shutdown(); // idempotent
    CHECK(api.get_state() == static_cast<int>(LocanoProbeState::Stopped));
    CHECK(api.init() == 0); // one-shot lifecycle
    CHECK(api.get_state() == static_cast<int>(LocanoProbeState::Stopped));
    CHECK(get_diag(api, &d));
    CHECK(d.state == static_cast<int>(LocanoProbeState::Stopped));
    CHECK(!(d.flags & LOCANO_FLAG_PROBE_INITIALIZED));
    CHECK(!(d.flags & LOCANO_FLAG_IPC_SERVER_RUNNING));
    return 0;
}

int scenario_missing_original(const wchar_t* dir) {
    ProbeApi api;
    CHECK(load_probe(dir, &api));
    CHECK(api.init() == 0);
    CHECK(api.get_state() == static_cast<int>(LocanoProbeState::Failed));
    LocanoProbeDiagnostics d{};
    CHECK(get_diag(api, &d));
    CHECK(d.flags & LOCANO_FLAG_DLL_LOADED);
    CHECK(d.flags & LOCANO_FLAG_INIT_FAILED);
    CHECK(!(d.flags & LOCANO_FLAG_ORIGINAL_DLL_LOADED));
    CHECK(!(d.flags & LOCANO_FLAG_EXPORTS_RESOLVED));
    CHECK(!(d.flags & LOCANO_FLAG_PROBE_INITIALIZED));
    CHECK(!(d.flags & LOCANO_FLAG_IPC_SERVER_RUNNING));
    CHECK(d.init_attempts == 1);
    CHECK(d.init_failures == 1);
    CHECK(d.original_dll_load_failures == 1);
    CHECK(std::strstr(d.last_error_message, "LoadLibraryExW") != nullptr);
    CHECK(std::strstr(d.last_error_message, "ggml-base-orig.dll") != nullptr);
    CHECK(d.log_path[0] != '\0');
    CHECK(GetFileAttributesA(d.log_path) != INVALID_FILE_ATTRIBUTES);
    api.shutdown();
    CHECK(api.get_state() == static_cast<int>(LocanoProbeState::Stopped));
    return 0;
}

int scenario_missing_required(const wchar_t* dir) {
    ProbeApi api;
    CHECK(load_probe(dir, &api));
    CHECK(api.init() == 0);
    CHECK(api.get_state() == static_cast<int>(LocanoProbeState::Failed));
    LocanoProbeDiagnostics d{};
    CHECK(get_diag(api, &d));
    CHECK(d.flags & LOCANO_FLAG_DLL_LOADED);
    CHECK(d.flags & LOCANO_FLAG_INIT_FAILED);
    CHECK(!(d.flags & LOCANO_FLAG_EXPORTS_RESOLVED));
    CHECK(!(d.flags & LOCANO_FLAG_PROBE_INITIALIZED));
    CHECK(d.init_failures == 1);
    CHECK(d.exports_resolved == 10);
    CHECK(d.exports_missing == 1);
    CHECK(std::strstr(d.last_error_message, "missing required export ggml_backend_tensor_get") != nullptr);
    return 0;
}

int scenario_no_optional(const wchar_t* dir) {
    ProbeApi api;
    CHECK(load_probe(dir, &api));
    CHECK(api.init() == 1);
    CHECK(api.get_state() == static_cast<int>(LocanoProbeState::Ready));
    LocanoProbeDiagnostics d{};
    CHECK(get_diag(api, &d));
    CHECK(d.flags & LOCANO_FLAG_EXPORTS_RESOLVED);
    CHECK(d.flags & LOCANO_FLAG_PROBE_INITIALIZED);
    CHECK(d.exports_resolved == 2);
    CHECK(d.exports_missing == 9);
    CHECK(d.original_version[0] == '\0');

    MockApi mock;
    CHECK(load_mock(&mock));
    mock.reset();
    void* sched = reinterpret_cast<void*>(static_cast<uintptr_t>(0xBEEF));
    api.intercepted_set_cb(sched, nullptr, nullptr);
    CHECK(mock.set_cb_calls() == 1);
    CHECK(mock.has_cb(sched) == 1);

    float values[4] = {9.0f, 8.0f, 7.0f, 6.0f};
    float out[4] = {0};
    ggml_tensor t;
    make_tensor(&t, "blk.3.proj.weight", values);
    api.intercepted_tensor_get(&t, out, 0, sizeof(out));
    CHECK(mock.tensor_get_calls() == 1);
    CHECK(std::memcmp(out, values, sizeof(out)) == 0);

    // Callback works with optional fallbacks; capture disabled -> ask false.
    CHECK(mock.invoke_cb(sched, &t, 1) == 0);
    CHECK(mock.invoke_cb(sched, &t, 0) == 1);
    CHECK(get_diag(api, &d));
    CHECK(d.flags & LOCANO_FLAG_INTERCEPTION_OBSERVED);
    CHECK(d.interception_callback_ask_calls == 1);
    CHECK(d.interception_callback_exec_calls == 1);
    CHECK(d.tensor_events_generated == 0);
    CHECK(d.tensor_capture_failures == 0);
    api.shutdown();
    CHECK(api.get_state() == static_cast<int>(LocanoProbeState::Stopped));
    return 0;
}

int scenario_hash_mismatch(const wchar_t* dir) {
    SetEnvironmentVariableW(L"LOCANO_PROBE_EXPECTED_ORIGINAL_SHA256",
                            L"0000000000000000000000000000000000000000000000000000000000000000");
    ProbeApi api;
    CHECK(load_probe(dir, &api));
    CHECK(api.init() == 0);
    CHECK(api.get_state() == static_cast<int>(LocanoProbeState::Failed));
    LocanoProbeDiagnostics d{};
    CHECK(get_diag(api, &d));
    CHECK(d.flags & LOCANO_FLAG_INIT_FAILED);
    CHECK(d.original_dll_load_failures == 1);
    CHECK(std::strstr(d.last_error_message, "SHA256 mismatch") != nullptr);
    return 0;
}

int scenario_fault(const wchar_t* dir, const char* fault) {
    std::wstring wf = widen(fault);
    SetEnvironmentVariableW(L"LOCANO_PROBE_TEST_FAULT", wf.c_str());
    ProbeApi api;
    CHECK(load_probe(dir, &api));
    CHECK(api.init() == 0);
    CHECK(api.get_state() == static_cast<int>(LocanoProbeState::Failed));
    LocanoProbeDiagnostics d{};
    CHECK(get_diag(api, &d));
    CHECK(d.flags & LOCANO_FLAG_INIT_FAILED);
    CHECK(d.flags & LOCANO_FLAG_ORIGINAL_DLL_LOADED);
    CHECK(d.flags & LOCANO_FLAG_EXPORTS_RESOLVED);
    CHECK(!(d.flags & LOCANO_FLAG_PROBE_INITIALIZED));
    CHECK(!(d.flags & LOCANO_FLAG_IPC_SERVER_RUNNING));
    CHECK(d.ipc_start_failures >= 1);
    CHECK(d.init_failures == 1);

    // Original forwarding must still work after IPC startup failure.
    MockApi mock;
    CHECK(load_mock(&mock));
    mock.reset();
    float values[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float out[4] = {0};
    ggml_tensor t;
    make_tensor(&t, "blk.0.fault_tensor", values);
    api.intercepted_tensor_get(&t, out, 0, sizeof(out));
    CHECK(std::memcmp(out, values, sizeof(out)) == 0);
    void* sched = reinterpret_cast<void*>(static_cast<uintptr_t>(0xF00D));
    api.intercepted_set_cb(sched, nullptr, nullptr);
    CHECK(mock.set_cb_calls() == 1);
    SetEnvironmentVariableW(L"LOCANO_PROBE_TEST_FAULT", nullptr);
    return 0;
}

int scenario_concurrent_init(const wchar_t* dir) {
    ProbeApi api;
    CHECK(load_probe(dir, &api));
    std::atomic<int> successes{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i) {
        threads.emplace_back([&] {
            while (!go.load()) std::this_thread::yield();
            if (api.init() == 1) successes.fetch_add(1);
        });
    }
    go.store(true);
    for (auto& th : threads) th.join();
    CHECK(successes.load() == 8);
    CHECK(api.get_state() == static_cast<int>(LocanoProbeState::Ready));
    LocanoProbeDiagnostics d{};
    CHECK(get_diag(api, &d));
    CHECK(d.init_attempts == 1);
    CHECK(d.init_failures == 0);
    CHECK(d.exports_resolved == 11);
    api.shutdown();
    CHECK(api.get_state() == static_cast<int>(LocanoProbeState::Stopped));
    return 0;
}

#define STEP(msg)                                                              \
    do {                                                                       \
        std::fprintf(stderr, "  step: %s\n", msg);                             \
        std::fflush(stderr);                                                   \
    } while (0)

int scenario_ipc_protocol(const wchar_t* dir) {
    ProbeApi api;
    CHECK(load_probe(dir, &api));
    CHECK(api.init() == 1);
    MockApi mock;
    CHECK(load_mock(&mock));
    mock.reset();

    // --- Handshake with slow client reads and split client writes ---
    {
        RawPipe p;
        STEP("open first pipe");
        CHECK(open_pipe(p));
        STEP("handshake slow");
        CHECK(handshake(p.h, true));
        STEP("heartbeat 1");
        CHECK(heartbeat_roundtrip(p.h));

        STEP("diag 1");

        LocanoProbeDiagnostics d{};
        CHECK(request_diag(p.h, &d));
        CHECK(d.struct_size == static_cast<int32_t>(sizeof(d)));
        CHECK(d.state == static_cast<int>(LocanoProbeState::Ready));
        CHECK(d.flags & LOCANO_FLAG_IPC_CLIENT_CONNECTED);
        CHECK(d.flags & LOCANO_FLAG_HANDSHAKE_COMPLETED);
        CHECK(d.ipc_connections_accepted >= 1);
        CHECK(d.ipc_handshakes_completed >= 1);
        CHECK(d.ipc_invalid_messages == 0);
        CHECK(d.ipc_messages_received >= 2);

        // Configure capture over the wire and receive status.
        STEP("capture config over pipe");
        LocanoCaptureConfig cfg;
        make_config(&cfg, true, 16, "blk.0", 10, 0);
        CHECK(send_valid(p.h, LocanoIpcMessageType::CaptureConfig, &cfg, sizeof(cfg)));
        LocanoCaptureStatus st{};
        CHECK(read_frame(p.h, static_cast<int32_t>(LocanoIpcMessageType::CaptureStatus),
                         &st, sizeof(st), sizeof(st)));
        CHECK(st.capture_enabled == 1);
        CHECK(st.events_generated == 0);

        // Real intercepted callback produces a real TensorEvent over IPC.
        STEP("invoke callback + read event");
        void* sched = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1234));
        api.intercepted_set_cb(sched, nullptr, nullptr);
        float values[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        ggml_tensor t;
        make_tensor(&t, "blk.0.attn_q.weight", values, 7);
        CHECK(mock.invoke_cb(sched, &t, 1) == 1);
        CHECK(mock.invoke_cb(sched, &t, 0) == 1);

        LocanoTensorEvent ev{};
        CHECK(read_frame(p.h, static_cast<int32_t>(LocanoIpcMessageType::TensorEvent),
                         &ev, sizeof(ev), sizeof(ev)));
        STEP("event received");
        CHECK(ev.version == LOCANO_PROBE_PROTOCOL_VERSION);
        CHECK(ev.tensor_id >= 1);
        CHECK(ev.timestamp_us > 0);
        CHECK(ev.op == 7);
        CHECK(ev.type == 0);
        CHECK(ev.ndim == 4);
        CHECK(ev.nelements == 4);
        CHECK(ev.dims[0] == 4 && ev.dims[1] == 1 && ev.dims[2] == 1 && ev.dims[3] == 1);
        CHECK(ev.dims[4] == 0 && ev.dims[7] == 0);
        CHECK(std::strcmp(ev.name, "blk.0.attn_q.weight") == 0);
        CHECK(std::strcmp(ev.backend, "CPU") == 0);
        CHECK(ev.layer_index == 0);
        CHECK(ev.capture_size == 16);
        CHECK(std::memcmp(ev.capture_data, values, 16) == 0);

        CHECK(request_diag(p.h, &d));
        CHECK(d.flags & LOCANO_FLAG_INTERCEPTION_OBSERVED);
        CHECK(d.flags & LOCANO_FLAG_TENSOR_CAPTURE_ENABLED);
        CHECK(d.flags & LOCANO_FLAG_TENSOR_EVENTS_RECEIVED);
        CHECK(d.tensor_events_generated >= 1);
        CHECK(d.tensor_events_sent >= 1);
        CHECK(d.interception_callback_ask_calls >= 1);
        CHECK(d.interception_callback_exec_calls >= 1);
        CHECK(d.pending_events == 0);

        // MSG_SHUTDOWN closes only this connection; server stays up.
        STEP("shutdown message + close");
        CHECK(send_valid(p.h, LocanoIpcMessageType::Shutdown, nullptr, 0));
        p.close();
        Sleep(100);
        LocanoProbeDiagnostics d2{};
        CHECK(get_diag(api, &d2));
        // Diagnostics via API cannot see connected state until a new client;
        // server running flag must remain set.
        CHECK(d2.flags & LOCANO_FLAG_IPC_SERVER_RUNNING);
    }

    // Reconnect after Shutdown: server must accept again.
    {
        RawPipe p;
        STEP("reconnect after shutdown message");
        CHECK(open_pipe(p));
        CHECK(handshake(p.h, false));
        CHECK(heartbeat_roundtrip(p.h));
        LocanoProbeDiagnostics d{};
        CHECK(request_diag(p.h, &d));
        CHECK(d.ipc_connections_accepted >= 2);
        CHECK(d.ipc_disconnects >= 1);
        p.close();
        Sleep(100);
    }

    STEP("bad magic");
    {
        RawPipe p;
        CHECK(open_pipe(p));
        LocanoHello hello{};
        CHECK(read_frame(p.h, static_cast<int32_t>(LocanoIpcMessageType::Hello),
                         &hello, sizeof(hello), sizeof(hello)));
        CHECK(send_frame(p.h, 0xDEADBEEF, LOCANO_PROBE_PROTOCOL_VERSION,
                         static_cast<int32_t>(LocanoIpcMessageType::HelloAck), nullptr, 0));
        CHECK(wait_connection_closed(p.h));
        p.close();
        Sleep(100);
    }
    STEP("wrong version");
    // --- Wrong version ---
    {
        RawPipe p;
        CHECK(open_pipe(p));
        LocanoHello hello{};
        CHECK(read_frame(p.h, static_cast<int32_t>(LocanoIpcMessageType::Hello),
                         &hello, sizeof(hello), sizeof(hello)));
        CHECK(send_frame(p.h, static_cast<int32_t>(LOCANO_PROBE_IPC_MAGIC), 999,
                         static_cast<int32_t>(LocanoIpcMessageType::HelloAck), nullptr, 0));
        CHECK(wait_connection_closed(p.h));
        p.close();
        Sleep(100);
    }
    STEP("unknown type");
    // --- Unknown type ---
    {
        RawPipe p;
        CHECK(open_pipe(p));
        LocanoHello hello{};
        CHECK(read_frame(p.h, static_cast<int32_t>(LocanoIpcMessageType::Hello),
                         &hello, sizeof(hello), sizeof(hello)));
        CHECK(send_frame(p.h, static_cast<int32_t>(LOCANO_PROBE_IPC_MAGIC),
                         LOCANO_PROBE_PROTOCOL_VERSION, 999, nullptr, 0));
        CHECK(wait_connection_closed(p.h));
        p.close();
        Sleep(100);
    }
    STEP("oversized payload header");
    // --- Oversized payload size for client message ---
    {
        RawPipe p;
        CHECK(open_pipe(p));
        LocanoHello hello{};
        CHECK(read_frame(p.h, static_cast<int32_t>(LocanoIpcMessageType::Hello),
                         &hello, sizeof(hello), sizeof(hello)));
        CHECK(send_frame(p.h, static_cast<int32_t>(LOCANO_PROBE_IPC_MAGIC),
                         LOCANO_PROBE_PROTOCOL_VERSION,
                         static_cast<int32_t>(LocanoIpcMessageType::Heartbeat),
                         nullptr, 70000));
        CHECK(wait_connection_closed(p.h));
        p.close();
        Sleep(100);
    }
    STEP("invalid config");
    // --- Invalid config is rejected and closes only that connection ---
    {
        RawPipe p;
        CHECK(open_pipe(p));
        CHECK(handshake(p.h, false));
        LocanoCaptureConfig bad_cfg;
        make_config(&bad_cfg, true, 5000, "blk.0");
        CHECK(send_valid(p.h, LocanoIpcMessageType::CaptureConfig, &bad_cfg, sizeof(bad_cfg)));
        CHECK(wait_connection_closed(p.h));
        p.close();
        Sleep(100);
    }
    STEP("final reconnect + shutdown");
    // --- Server still alive after invalid messages/config ---
    {
        RawPipe p;
        CHECK(open_pipe(p));
        CHECK(handshake(p.h, false));
        CHECK(heartbeat_roundtrip(p.h));
        LocanoProbeDiagnostics d{};
        CHECK(request_diag(p.h, &d));
        CHECK(d.flags & LOCANO_FLAG_IPC_SERVER_RUNNING);
        CHECK(d.ipc_invalid_messages >= 5);

        // Shutdown while a handshake-completed client is idle.
        std::atomic<bool> done{false};
        std::thread stopper([&] {
            api.shutdown();
            done.store(true);
        });
        for (int i = 0; i < 500 && !done.load(); ++i) Sleep(10);
        CHECK(done.load());
        stopper.join();
        CHECK(api.get_state() == static_cast<int>(LocanoProbeState::Stopped));
        p.close();
    }
    return 0;
}

int scenario_shutdown_during_wait(const wchar_t* dir) {
    ProbeApi api;
    CHECK(load_probe(dir, &api));
    CHECK(api.init() == 1);
    RawPipe p;
    CHECK(open_pipe(p));
    // Read Hello but never send HelloAck: server blocks waiting for client data.
    LocanoHello hello{};
    CHECK(read_frame(p.h, static_cast<int32_t>(LocanoIpcMessageType::Hello),
                     &hello, sizeof(hello), sizeof(hello)));
    std::atomic<bool> done{false};
    std::thread stopper([&] {
        api.shutdown();
        done.store(true);
    });
    for (int i = 0; i < 500 && !done.load(); ++i) Sleep(10);
    CHECK(done.load());
    stopper.join();
    CHECK(api.get_state() == static_cast<int>(LocanoProbeState::Stopped));
    LocanoProbeDiagnostics d{};
    CHECK(get_diag(api, &d));
    CHECK(d.state == static_cast<int>(LocanoProbeState::Stopped));
    CHECK(!(d.flags & LOCANO_FLAG_IPC_SERVER_RUNNING));
    p.close();
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <runtime_dir> <scenario> [fault]\n", argv[0]);
        return 2;
    }
    const std::wstring dir = widen(argv[1]);
    const std::string scenario = argv[2];

    int rc = 2;
    if (scenario == "full") {
        rc = scenario_full(dir.c_str());
    } else if (scenario == "missing_original") {
        rc = scenario_missing_original(dir.c_str());
    } else if (scenario == "missing_required") {
        rc = scenario_missing_required(dir.c_str());
    } else if (scenario == "no_optional") {
        rc = scenario_no_optional(dir.c_str());
    } else if (scenario == "hash_mismatch") {
        rc = scenario_hash_mismatch(dir.c_str());
    } else if (scenario == "fault") {
        if (argc < 4) {
            std::fprintf(stderr, "fault scenario requires a fault name\n");
            return 2;
        }
        rc = scenario_fault(dir.c_str(), argv[3]);
    } else if (scenario == "concurrent_init") {
        rc = scenario_concurrent_init(dir.c_str());
    } else if (scenario == "ipc_protocol") {
        rc = scenario_ipc_protocol(dir.c_str());
    } else if (scenario == "shutdown_during_wait") {
        rc = scenario_shutdown_during_wait(dir.c_str());
    } else {
        std::fprintf(stderr, "unknown scenario: %s\n", scenario.c_str());
        return 2;
    }
    if (rc == 0) {
        std::printf("PASS: %s\n", scenario.c_str());
    }
    return rc;
}
