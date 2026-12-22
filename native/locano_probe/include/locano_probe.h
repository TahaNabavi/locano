#ifndef LOCANO_PROBE_H
#define LOCANO_PROBE_H

// ============================================================================
// locano_probe - shared protocol and public C API
//
// Wire protocol version 1.
//
// All multi-byte integers are little-endian (Windows x64 native order).
// All wire structures below are packed (1-byte alignment) and must match the
// ctypes layouts in native/python/ipc_client.py and the PowerShell diagnostic
// script. Compile-time static_asserts verify the native layouts.
//
// This header intentionally contains no third-party/GGML headers: the probe is
// built independently of llama.cpp.
// ============================================================================

#include <cstdint>
#include <cstddef>
#include <cstring>

#define LOCANO_PROBE_PROTOCOL_VERSION 1
#define LOCANO_PROBE_BUILD_VERSION "1.0.0"

// Named pipe (local namespace only).
#define LOCANO_PROBE_PIPE_NAME  "\\\\.\\pipe\\locano_probe"
#define LOCANO_PROBE_PIPE_NAME_W L"\\\\.\\pipe\\locano_probe"
#define LOCANO_PROBE_PIPE_BUFFER_SIZE 65536

// Hard protocol limits. Never allocate or read based on unvalidated lengths.
#define LOCANO_PROBE_IPC_MAGIC          0x4C4F434Eu  // "LOCN" (little-endian bytes: 'N','C','O','L')
#define LOCANO_PROBE_MAX_PAYLOAD_SIZE   65536
#define LOCANO_PROBE_MAX_CAPTURE_BYTES  4096
#define LOCANO_PROBE_MAX_PENDING_EVENTS 10000
#define LOCANO_PROBE_MAX_NAME_FILTER    255
#define LOCANO_PROBE_MAX_OP_FILTER      255
#define LOCANO_PROBE_MAX_TENSORS_PER_SECOND 1000000

// ============================================================================
// Tensor data type (mirrors enum ggml_type from llama.cpp commit a67758a88,
// ggml/include/ggml.h). Values not listed here are still transmitted as their
// raw int32 value; Unknown (-1) is used when no type is available.
// ============================================================================

enum class LocanoTensorType : int32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
    TQ1_0   = 34,
    TQ2_0   = 35,
    MXFP4   = 39,
    NVFP4   = 40,
    Q1_0    = 41,
    Q2_0    = 42,
    F8_E4M3 = 43,
    PTQ1_0  = 143,
    Unknown = -1,
};

// ============================================================================
// Tensor metadata event (packed for IPC; matches native/python/ipc_client.py)
// ============================================================================

#pragma pack(push, 1)
struct LocanoTensorEvent {
    int32_t  version;            // Protocol version (LOCANO_PROBE_PROTOCOL_VERSION)
    int64_t  timestamp_us;       // Microseconds since Unix epoch (or 0 if unavailable)
    int64_t  tensor_id;          // Monotonic per-process event id
    int32_t  op;                 // ggml_op value, -1 if unavailable
    int32_t  type;               // ggml_type value or LocanoTensorType::Unknown
    int32_t  ndim;               // Number of valid dimensions (0..4, max 8 in struct)
    int64_t  nelements;          // Total elements
    int64_t  dims[8];            // Dimension values (unused entries are 0)
    char     name[128];          // Tensor name (NUL-terminated UTF-8 subset)
    char     backend[64];        // Backend identity (e.g. "CPU", "CUDA")
    int32_t  layer_index;        // Layer index parsed from "blk.<n>." or -1
    int32_t  capture_size;       // Captured payload bytes (0..4096)
    uint8_t  capture_data[4096]; // Captured tensor payload (bounded)
};
#pragma pack(pop)

static_assert(sizeof(LocanoTensorEvent) == 4400,
              "LocanoTensorEvent wire layout must match ipc_client.py");
static_assert(offsetof(LocanoTensorEvent, capture_data) == 304,
              "LocanoTensorEvent capture_data offset mismatch");

// Payload sent with every MSG_TENSOR_EVENT (fixed size, including capture_data).
#define LOCANO_TENSOR_EVENT_WIRE_SIZE 4400

// ============================================================================
// IPC message types
// ============================================================================

enum class LocanoIpcMessageType : int32_t {
    Hello           = 0,   // Server -> Client: LocanoHello payload
    HelloAck        = 1,   // Client -> Server: empty payload
    TensorEvent     = 2,   // Server -> Client: LocanoTensorEvent (4400 bytes)
    CaptureConfig   = 3,   // Client -> Server: LocanoCaptureConfig (536 bytes)
    CaptureStatus   = 4,   // Server -> Client: LocanoCaptureStatus (32 bytes)
    Shutdown        = 5,   // Either side: close current connection; empty payload
    Heartbeat       = 6,   // Either side: empty payload (server echoes one)
    Diagnostics     = 7,   // Client -> Server empty request; Server -> Client
                           // LocanoProbeDiagnostics response
};

#pragma pack(push, 1)
struct LocanoIpcHeader {
    int32_t  magic;           // LOCANO_PROBE_IPC_MAGIC
    int32_t  version;         // LOCANO_PROBE_PROTOCOL_VERSION
    int32_t  type;            // LocanoIpcMessageType
    int32_t  payload_size;    // Size of payload following header
};
#pragma pack(pop)

static_assert(sizeof(LocanoIpcHeader) == 16, "IPC header must be 16 bytes");

// ============================================================================
// Hello payload (server -> client)
// ============================================================================

#define LOCANO_PROBE_CAP_TENSOR_PAYLOAD  0x0001u
#define LOCANO_PROBE_CAP_DIAGNOSTICS     0x0002u
#define LOCANO_PROBE_CAP_CAPTURE_CONFIG  0x0004u

#pragma pack(push, 1)
struct LocanoHello {
    int32_t  protocol_version;
    int32_t  min_client_version;
    uint32_t pid;
    uint32_t capabilities;
    int32_t  max_payload_size;
    int32_t  max_capture_bytes;
    char     probe_version[32];
    char     source_commit[64];
};
#pragma pack(pop)

static_assert(sizeof(LocanoHello) == 120, "LocanoHello layout mismatch");

// ============================================================================
// Capture configuration (client -> server)
// ============================================================================

#pragma pack(push, 1)
struct LocanoCaptureConfig {
    int32_t  enabled;                // 1 = capture enabled, 0 = disabled
    int32_t  max_tensors_per_second; // Rate limit (0 = unlimited)
    int32_t  max_tensor_bytes;       // Max captured payload bytes per event (0..4096)
    int32_t  max_pending_events;     // Max queued events (1..10000)
    char     name_filter[256];       // Comma-separated name substrings (empty = all)
    char     op_filter[256];         // Comma-separated integer ggml_op values (empty = all)
    int32_t  capture_cpu;            // 1 = capture CPU/host tensors
    int32_t  capture_cuda;           // 1 = capture non-CPU (accelerator) tensors
};
#pragma pack(pop)

static_assert(sizeof(LocanoCaptureConfig) == 536, "LocanoCaptureConfig layout mismatch");
static_assert(offsetof(LocanoCaptureConfig, name_filter) == 16, "CaptureConfig offset mismatch");
static_assert(offsetof(LocanoCaptureConfig, op_filter) == 272, "CaptureConfig offset mismatch");
static_assert(offsetof(LocanoCaptureConfig, capture_cpu) == 528, "CaptureConfig offset mismatch");

// Capture status (server -> client after a valid CaptureConfig).
#pragma pack(push, 1)
struct LocanoCaptureStatus {
    int32_t  tensors_captured;   // Events generated (accepted by filters/rate limit)
    int32_t  events_dropped;     // Events dropped (queue full, rate limit, disabled)
    int32_t  capture_enabled;    // Current enabled flag (0/1)
    int32_t  pending_events;     // Events currently queued for delivery
    uint64_t events_sent;        // Events successfully written to the pipe
    uint64_t events_generated;   // Same as tensors_captured, 64-bit
};
#pragma pack(pop)

static_assert(sizeof(LocanoCaptureStatus) == 32, "LocanoCaptureStatus layout mismatch");

// ============================================================================
// Health flags and lifecycle state
// ============================================================================

enum class LocanoProbeState : int32_t {
    Uninitialized = 0,
    Initializing  = 1,
    Ready         = 2,
    Stopping      = 3,
    Stopped       = 4,
    Failed        = 5,
};

// Bits in LocanoProbeDiagnostics::flags.
// A flag is set only when the corresponding condition has actually been
// verified by the native probe. In particular:
//   INTERCEPTION_OBSERVED is set only after a real scheduler eval callback
//   invocation (ask or exec phase) or a successfully processed tensor_get call
//   from the target process - never merely because the callback setter was
//   called or because the IPC handshake succeeded.
//   TENSOR_EVENTS_RECEIVED (native side) means an event was successfully
//   written to a handshake-completed client pipe; the Python client reports
//   its own received count separately.
enum LocanoProbeFlags : uint32_t {
    LOCANO_FLAG_DLL_LOADED               = 1u << 0,
    LOCANO_FLAG_ORIGINAL_DLL_LOADED      = 1u << 1,
    LOCANO_FLAG_EXPORTS_RESOLVED         = 1u << 2,
    LOCANO_FLAG_PROBE_INITIALIZED        = 1u << 3,
    LOCANO_FLAG_IPC_SERVER_RUNNING       = 1u << 4,
    LOCANO_FLAG_IPC_CLIENT_CONNECTED     = 1u << 5,
    LOCANO_FLAG_HANDSHAKE_COMPLETED      = 1u << 6,
    LOCANO_FLAG_INTERCEPTION_OBSERVED    = 1u << 7,
    LOCANO_FLAG_TENSOR_CAPTURE_ENABLED   = 1u << 8,
    LOCANO_FLAG_TENSOR_EVENTS_RECEIVED   = 1u << 9,
    LOCANO_FLAG_INIT_FAILED              = 1u << 10,
};

// ============================================================================
// Probe diagnostics (also returned by locano_probe_get_diagnostics)
// ============================================================================

#pragma pack(push, 1)
struct LocanoProbeDiagnostics {
    int32_t  struct_size;
    int32_t  protocol_version;
    int32_t  state;                    // LocanoProbeState
    uint32_t flags;                    // LocanoProbeFlags bitmask
    int32_t  last_error_component;     // LogComponent id (0..7)
    int32_t  last_error_operation_id;  // operation id (0 = none)
    uint32_t pid;
    uint32_t uptime_ms;
    uint64_t last_win32_error;
    uint64_t init_attempts;
    uint64_t init_failures;
    uint64_t original_dll_load_failures;
    uint64_t exports_resolved;
    uint64_t exports_missing;
    uint64_t required_exports_total;
    uint64_t optional_exports_total;
    uint64_t ipc_connection_attempts;
    uint64_t ipc_connections_accepted;
    uint64_t ipc_disconnects;
    uint64_t ipc_handshake_failures;
    uint64_t ipc_handshakes_completed;
    uint64_t ipc_server_errors;
    uint64_t ipc_start_failures;
    uint64_t ipc_messages_sent;
    uint64_t ipc_messages_received;
    uint64_t ipc_read_failures;
    uint64_t ipc_write_failures;
    uint64_t ipc_invalid_messages;
    uint64_t ipc_bytes_sent;
    uint64_t ipc_bytes_received;
    uint64_t interception_export_calls;
    uint64_t interception_tensor_get_calls;
    uint64_t interception_callback_ask_calls;
    uint64_t interception_callback_exec_calls;
    uint64_t tensor_events_generated;
    uint64_t tensor_events_sent;
    uint64_t tensor_events_dropped;
    uint64_t tensor_capture_failures;
    uint64_t pending_events;
    char     log_path[1024];
    char     proxy_path[1024];
    char     proxy_sha256[65];
    char     original_path[1024];
    char     original_sha256[65];
    char     original_version[64];
    char     build_version[32];
    char     build_commit[64];
    char     last_error_operation[64];
    char     last_error_message[256];
};
#pragma pack(pop)

static_assert(sizeof(LocanoProbeDiagnostics) == 3962,
              "LocanoProbeDiagnostics layout must match ipc_client.py");

// ============================================================================
// Capture config validation (shared by native IPC and mirror-tested in Python)
// ============================================================================

inline bool locano_is_nul_terminated(const char* s, size_t cap) {
    return s != nullptr && std::memchr(s, '\0', cap) != nullptr;
}

inline bool locano_parse_filter_token(const char* begin, const char* end, int32_t* out) {
    if (begin == nullptr || end == nullptr || begin >= end || out == nullptr) return false;
    while (begin < end && (*begin == ' ' || *begin == '\t')) ++begin;
    while (end > begin && (end[-1] == ' ' || end[-1] == '\t')) --end;
    if (begin >= end) return false;
    int64_t value = 0;
    const char* p = begin;
    if (*p == '-') return false; // ops are non-negative enum values
    while (p < end) {
        if (*p < '0' || *p > '9') return false;
        value = value * 10 + (*p - '0');
        if (value > 1000000) return false;
        ++p;
    }
    *out = static_cast<int32_t>(value);
    return true;
}

// Returns true if config is valid. On failure sets *reason to a static string.
inline bool locano_validate_capture_config(const LocanoCaptureConfig* cfg, const char** reason) {
    auto fail = [reason](const char* r) {
        if (reason) *reason = r;
        return false;
    };
    if (!cfg) return fail("config pointer is null");
    if (cfg->enabled != 0 && cfg->enabled != 1)
        return fail("enabled must be 0 or 1");
    if (cfg->max_tensors_per_second < 0 ||
        cfg->max_tensors_per_second > LOCANO_PROBE_MAX_TENSORS_PER_SECOND)
        return fail("max_tensors_per_second out of range (0..1000000)");
    if (cfg->max_tensor_bytes < 0 || cfg->max_tensor_bytes > LOCANO_PROBE_MAX_CAPTURE_BYTES)
        return fail("max_tensor_bytes out of range (0..4096)");
    if (cfg->max_pending_events < 1 || cfg->max_pending_events > LOCANO_PROBE_MAX_PENDING_EVENTS)
        return fail("max_pending_events out of range (1..10000)");
    if (cfg->capture_cpu != 0 && cfg->capture_cpu != 1)
        return fail("capture_cpu must be 0 or 1");
    if (cfg->capture_cuda != 0 && cfg->capture_cuda != 1)
        return fail("capture_cuda must be 0 or 1");
    if (!locano_is_nul_terminated(cfg->name_filter, sizeof(cfg->name_filter)))
        return fail("name_filter is not NUL-terminated within 256 bytes");
    if (!locano_is_nul_terminated(cfg->op_filter, sizeof(cfg->op_filter)))
        return fail("op_filter is not NUL-terminated within 256 bytes");

    const char* filter = cfg->op_filter;
    if (filter[0] != '\0') {
        const char* p = filter;
        while (true) {
            const char* comma = std::strchr(p, ',');
            const char* end = comma ? comma : p + std::strlen(p);
            int32_t unused = 0;
            if (!locano_parse_filter_token(p, end, &unused))
                return fail("op_filter contains an invalid token");
            if (!comma) break;
            p = comma + 1;
            if (*p == '\0')
                return fail("op_filter has a trailing comma");
        }
    }
    if (reason) *reason = nullptr;
    return true;
}

// ============================================================================
// Exported C API
// ============================================================================

#ifdef __cplusplus
extern "C" {
#endif

// Initialize the probe explicitly. Lazy initialization also happens on the
// first call to a manually intercepted GGML export outside loader lock.
// Returns 1 if the probe is READY, 0 otherwise. Idempotent while READY.
__declspec(dllexport) int __cdecl locano_probe_init(void);

// Stop the IPC server/threads and disable capture. Idempotent. Never called
// from DllMain. The original ggml-base-orig.dll is kept loaded because the
// proxy's forwarded exports still resolve to it for the life of the process.
__declspec(dllexport) void __cdecl locano_probe_shutdown(void);

// Returns 1 only when the probe is fully initialized (state READY).
__declspec(dllexport) int __cdecl locano_probe_is_active(void);

// Returns the protocol version (LOCANO_PROBE_PROTOCOL_VERSION).
__declspec(dllexport) int __cdecl locano_probe_get_version(void);

// Apply a capture configuration. Invalid configurations are rejected (logged,
// not applied). No-op unless the probe is READY.
__declspec(dllexport) void __cdecl locano_probe_configure_capture(const LocanoCaptureConfig* config);

// Read capture counters. Returns 1 on success, 0 if both outputs are null or
// the probe is not READY.
__declspec(dllexport) int __cdecl locano_probe_get_capture_status(int32_t* tensors_captured,
                                                                  int32_t* events_dropped);

// Current lifecycle state (LocanoProbeState).
__declspec(dllexport) int __cdecl locano_probe_get_state(void);

// Fill a diagnostics snapshot. Returns 1 on success, 0 if out is null or
// out->struct_size does not equal sizeof(LocanoProbeDiagnostics).
__declspec(dllexport) int __cdecl locano_probe_get_diagnostics(LocanoProbeDiagnostics* out);

#ifdef __cplusplus
}
#endif

#endif // LOCANO_PROBE_H
