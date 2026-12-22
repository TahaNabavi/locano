// locano_probe_internal.h - shared internal declarations for locano_probe
//
// Not installed; used only between the translation units of the DLL.

#ifndef LOCANO_PROBE_INTERNAL_H
#define LOCANO_PROBE_INTERNAL_H

#include <windows.h>
#include <cstdint>
#include <cstddef>
#include <atomic>
#include <cstdio>

#include "locano_probe.h"
#include "ggml_abi.h"

#ifndef LOCANO_PROBE_SOURCE_COMMIT
#define LOCANO_PROBE_SOURCE_COMMIT "unknown"
#endif
#ifndef LOCANO_PROBE_BUILD_TIME
#define LOCANO_PROBE_BUILD_TIME "unknown"
#endif

// ---------------------------------------------------------------------------
// Logging levels / components / operation ids
// ---------------------------------------------------------------------------

enum class LogLevel : int32_t {
    Trace = 0,
    Debug = 1,
    Info = 2,
    Warn = 3,
    Error = 4,
    Critical = 5,
};

enum class LogComponent : int32_t {
    Bootstrap = 0,
    DllLoader = 1,
    ExportResolver = 2,
    Interceptor = 3,
    Ipc = 4,
    Telemetry = 5,
    TensorCapture = 6,
    Shutdown = 7,
};

enum class ProbeOperation : int32_t {
    None = 0,
    LoadOriginalDll = 1,
    VerifyOriginalIdentity = 2,
    ResolveExport = 3,
    CreateEvent = 4,
    CreateNamedPipe = 5,
    ConnectNamedPipe = 6,
    ReadFile = 7,
    WriteFile = 8,
    GetOverlappedResult = 9,
    CancelIoEx = 10,
    DisconnectNamedPipe = 11,
    CloseHandle = 12,
    CreateThread = 13,
    Sha256File = 14,
    LogInit = 15,
    IpcStart = 16,
    IpcStop = 17,
    InvalidMessage = 18,
    InvalidConfig = 19,
    ModulePath = 20,
    PinModule = 21,
    WaitForSingleObject = 22,
    GetModuleFileName = 23,
    CaptureConfig = 24,
    ModuleIdentity = 25,
};

// ---------------------------------------------------------------------------
// Diagnostic counters (central atomic store)
// ---------------------------------------------------------------------------

struct ProbeCounters {
    std::atomic<uint64_t> init_attempts{0};
    std::atomic<uint64_t> init_failures{0};
    std::atomic<uint64_t> original_dll_load_failures{0};
    std::atomic<uint64_t> exports_resolved{0};
    std::atomic<uint64_t> exports_missing{0};

    std::atomic<uint64_t> ipc_connection_attempts{0};
    std::atomic<uint64_t> ipc_connections_accepted{0};
    std::atomic<uint64_t> ipc_disconnects{0};
    std::atomic<uint64_t> ipc_handshake_failures{0};
    std::atomic<uint64_t> ipc_handshakes_completed{0};
    std::atomic<uint64_t> ipc_server_errors{0};
    std::atomic<uint64_t> ipc_start_failures{0};
    std::atomic<uint64_t> ipc_messages_sent{0};
    std::atomic<uint64_t> ipc_messages_received{0};
    std::atomic<uint64_t> ipc_read_failures{0};
    std::atomic<uint64_t> ipc_write_failures{0};
    std::atomic<uint64_t> ipc_invalid_messages{0};
    std::atomic<uint64_t> ipc_bytes_sent{0};
    std::atomic<uint64_t> ipc_bytes_received{0};

    std::atomic<uint64_t> interception_export_calls{0};
    std::atomic<uint64_t> interception_tensor_get_calls{0};
    std::atomic<uint64_t> interception_callback_ask_calls{0};
    std::atomic<uint64_t> interception_callback_exec_calls{0};

    std::atomic<uint64_t> tensor_events_generated{0};
    std::atomic<uint64_t> tensor_events_sent{0};
    std::atomic<uint64_t> tensor_events_dropped{0};
    std::atomic<uint64_t> tensor_capture_failures{0};

    // --- Detailed interception counters (requested for zero-event diagnosis) ---
    std::atomic<uint64_t> scheduler_setter_calls{0};
    std::atomic<uint64_t> scheduler_wrappers_installed{0};
    std::atomic<uint64_t> scheduler_instances_tracked{0};

    std::atomic<uint64_t> callback_ask_true{0};
    std::atomic<uint64_t> callback_ask_false{0};
    std::atomic<uint64_t> callback_exec_calls{0};

    std::atomic<uint64_t> capture_config_received{0};
    std::atomic<uint64_t> capture_config_enabled{0};

    std::atomic<uint64_t> capture_candidates{0};
    std::atomic<uint64_t> capture_filter_rejections{0};
    std::atomic<uint64_t> capture_rate_limit_rejections{0};
    std::atomic<uint64_t> capture_size_rejections{0};

    std::atomic<uint64_t> cpu_capture_attempts{0};
    std::atomic<uint64_t> cpu_capture_successes{0};
    std::atomic<uint64_t> cuda_capture_attempts{0};
    std::atomic<uint64_t> cuda_capture_successes{0};

    std::atomic<uint64_t> tensor_get_successes{0};
    std::atomic<uint64_t> tensor_get_failures{0};
    std::atomic<uint64_t> tensor_get_calls{0};

    std::atomic<uint64_t> events_enqueued{0};
    std::atomic<uint64_t> events_received_by_python{0};

    std::atomic<uint64_t> last_win32_error{0};
    std::atomic<int32_t>  last_error_component{0};
    std::atomic<int32_t>  last_error_operation{0};
};

ProbeCounters& probe_counters();

// Store last error (also logs it). Operation must be a static string literal.
void probe_set_last_error(LogComponent component, ProbeOperation operation,
                          uint32_t win32_error, const char* format, ...);
void probe_copy_last_error_strings(char op_out[64], char msg_out[256]);

// Interception observation flag (set only on a real callback/tensor_get call).
void probe_mark_interception_observed();
bool probe_is_interception_observed();

const char* log_level_name(LogLevel level);
const char* log_component_name(LogComponent component);
const char* probe_operation_name(ProbeOperation operation);
const char* probe_state_name(int state);

// ---------------------------------------------------------------------------
// Structured logger
// ---------------------------------------------------------------------------

void log_init(const wchar_t* module_path);
void log_get_path(char* out_utf8, size_t cap);
void log_write(LogLevel level, LogComponent component, ProbeOperation operation,
               uint32_t win32_error, const char* format, ...);

#define LOCANO_LOG(level, comp, op, err, ...) \
    log_write((level), (comp), (op), (err), __VA_ARGS__)

#define LOG_DEBUG(comp, op, ...) LOCANO_LOG(LogLevel::Debug, comp, op, 0, __VA_ARGS__)
#define LOG_INFO(comp, op, ...)  LOCANO_LOG(LogLevel::Info,  comp, op, 0, __VA_ARGS__)
#define LOG_WARN(comp, op, ...)  LOCANO_LOG(LogLevel::Warn,  comp, op, 0, __VA_ARGS__)
#define LOG_ERROR(comp, op, err, ...) LOCANO_LOG(LogLevel::Error, comp, op, (err), __VA_ARGS__)
#define LOG_WARN_ERR(comp, op, err, ...) LOCANO_LOG(LogLevel::Warn, comp, op, (err), __VA_ARGS__)
#define LOG_CRITICAL(comp, op, err, ...) LOCANO_LOG(LogLevel::Critical, comp, op, (err), __VA_ARGS__)

// ---------------------------------------------------------------------------
// GGML ABI function pointer types (exact upstream signatures)
// ---------------------------------------------------------------------------

using locano_ggml_abi::ggml_tensor;

typedef bool (*GGML_BACKEND_EVAL_CALLBACK)(ggml_tensor* t, bool ask, void* user_data);
typedef void (*ggml_backend_sched_set_eval_callback_fn)(
    void* sched, GGML_BACKEND_EVAL_CALLBACK callback, void* user_data);
typedef void (*ggml_backend_tensor_get_fn)(
    const ggml_tensor* tensor, void* data, size_t offset, size_t size);
typedef int64_t (*ggml_time_us_fn)(void);
typedef int64_t (*ggml_nelements_fn)(const ggml_tensor* tensor);
typedef size_t  (*ggml_nbytes_fn)(const ggml_tensor* tensor);
typedef const char* (*ggml_op_name_fn)(int32_t op);
typedef const char* (*ggml_type_name_fn)(int32_t type);
typedef const char* (*ggml_backend_name_fn)(void* backend);
typedef void* (*ggml_backend_sched_get_tensor_backend_fn)(void* sched, ggml_tensor* node);
typedef bool (*ggml_backend_buffer_is_host_fn)(void* buffer);
typedef const char* (*ggml_version_fn)(void);

// ---------------------------------------------------------------------------
// Original DLL and resolved function pointers (defined in lifecycle.cpp)
// ---------------------------------------------------------------------------

extern HMODULE g_orig_ggml_base;
extern ggml_backend_sched_set_eval_callback_fn orig_ggml_backend_sched_set_eval_callback;
extern ggml_backend_tensor_get_fn              orig_ggml_backend_tensor_get;
extern ggml_time_us_fn                         orig_ggml_time_us;
extern ggml_nelements_fn                       orig_ggml_nelements;
extern ggml_nbytes_fn                          orig_ggml_nbytes;
extern ggml_op_name_fn                         orig_ggml_op_name;
extern ggml_type_name_fn                       orig_ggml_type_name;
extern ggml_backend_name_fn                    orig_ggml_backend_name;
extern ggml_backend_sched_get_tensor_backend_fn orig_ggml_backend_sched_get_tensor_backend;
extern ggml_backend_buffer_is_host_fn          orig_ggml_backend_buffer_is_host;
extern ggml_version_fn                         orig_ggml_version;

// Reads a snapshot of original identity/build info for diagnostics (thread-safe).
void lifecycle_get_identity(char proxy_path[1024], char proxy_sha[65],
                            char orig_path[1024], char orig_sha[65],
                            char orig_version[64]);

// ---------------------------------------------------------------------------
// Lifecycle / DllMain helpers
// ---------------------------------------------------------------------------

void probe_dll_attach(HMODULE self);
void probe_dll_detach(bool process_terminating);
bool probe_ensure_initialized();
void probe_shutdown();
int  probe_get_state();
bool probe_is_ready();
int  probe_fill_diagnostics(LocanoProbeDiagnostics* out);
uint32_t probe_uptime_ms();
bool probe_wait_for_ready_or_terminal(DWORD timeout_ms);

// ---------------------------------------------------------------------------
// tensor_capture.cpp
// ---------------------------------------------------------------------------

struct LocanoTensorMeta {
    char     name[128];
    int32_t  op;
    int32_t  type;
    int32_t  ndim;
    int64_t  dims[8];
    int64_t  nelements;
    int64_t  nbytes;
    char     backend[64];
    int32_t  layer_index;
};

bool tensor_capture_set_config(const LocanoCaptureConfig* config, const char** reason);
void tensor_capture_clear_config();
void tensor_capture_get_status(int32_t* tensors_captured, int32_t* events_dropped);
void tensor_capture_fill_status(LocanoCaptureStatus* out);
bool tensor_capture_is_enabled();
bool tensor_capture_wants(const LocanoTensorMeta& meta);
// Applies filters/rate limit, allocates an event id and fills out_event metadata.
// Returns true if the caller should fetch payload data (up to *copy_size bytes)
// and then call tensor_capture_commit. Returns false if dropped/filtered (the
// event is not queued; rate-limit drops increment events_dropped).
bool tensor_capture_prepare(const LocanoTensorMeta& meta, LocanoTensorEvent* out_event,
                            int32_t* copy_size);
void tensor_capture_commit(const LocanoTensorEvent& event);
bool tensor_capture_pop_event(LocanoTensorEvent* out);
int32_t tensor_capture_pending();
void tensor_capture_clear_queue();

// ---------------------------------------------------------------------------
// telemetry.cpp
// ---------------------------------------------------------------------------

void telemetry_build_hello(LocanoHello& hello);
void telemetry_build_capture_status(LocanoCaptureStatus& status);

// ---------------------------------------------------------------------------
// ipc.cpp
// ---------------------------------------------------------------------------

bool ipc_start();
void ipc_stop();
void ipc_signal_stop_from_dllmain();
bool ipc_is_server_running();
bool ipc_is_connected();
bool ipc_is_handshake_completed();
bool ipc_send_tensor_event(const LocanoTensorEvent& event);
bool ipc_send_capture_status();
void ipc_notify_handshake_completed();
void ipc_notify_events_available();

// ---------------------------------------------------------------------------
// interception helpers (ggml_interceptor.cpp)
// ---------------------------------------------------------------------------

void interception_init_once();
void interception_mark_stopped();

#endif // LOCANO_PROBE_INTERNAL_H
