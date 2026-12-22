#ifndef LOCANO_PROBE_H
#define LOCANO_PROBE_H

#include <cstdint>
#include <cstddef>
#include <string>
#include <mutex>
#include <queue>
#include <atomic>

// ============================================================================
// Protocol version
// ============================================================================

#define LOCANO_PROBE_PROTOCOL_VERSION 1

// ============================================================================
// Tensor data type (mirrors ggml_type)
// ============================================================================

enum class LocanoTensorType : int32_t {
    F32  = 0,
    F16  = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q16  = 32,
    I32  = 29,
    Unknown = -1,
};

// ============================================================================
// Tensor metadata event (packed for IPC; matches native/python/ipc_client.py)
// ============================================================================

#pragma pack(push, 1)
struct LocanoTensorEvent {
    int32_t  version;           // Protocol version
    int64_t  timestamp_us;      // Microsecond timestamp
    int64_t  tensor_id;         // Unique tensor identifier
    int32_t  op;                // GGML operation type
    int32_t  type;              // Data type (LocanoTensorType)
    int32_t  ndim;              // Number of dimensions
    int64_t  nelements;         // Total elements
    int64_t  dims[8];           // Dimension values (max 8D)
    char     name[128];         // Tensor name (null-terminated)
    char     backend[64];       // Backend identity (e.g. "CPU", "CUDA")
    int32_t  layer_index;       // Layer index when identifiable, -1 otherwise
    int32_t  capture_size;      // Size of captured payload in bytes (0 if none)
    uint8_t  capture_data[4096]; // Captured tensor data (bounded)
};
#pragma pack(pop)

static_assert(sizeof(LocanoTensorEvent) == 4 + 8 + 8 + 4 + 4 + 4 + 8 + 64 + 128 + 64 + 4 + 4 + 4096,
              "LocanoTensorEvent wire layout must match ipc_client.py");

// ============================================================================
// IPC message types
// ============================================================================

enum class LocanoIpcMessageType : int32_t {
    Hello           = 0,   // Probe -> Locano: introduction
    HelloAck        = 1,   // Locano -> Probe: acknowledge
    TensorEvent     = 2,   // Probe -> Locano: tensor metadata + optional payload
    CaptureConfig   = 3,   // Locano -> Probe: configure what to capture
    CaptureStatus   = 4,   // Probe -> Locano: capture status / errors
    Shutdown        = 5,   // Either side: shutdown
    Heartbeat       = 6,   // Either side: keepalive
};

#pragma pack(push, 1)
struct LocanoIpcHeader {
    int32_t  magic;           // 0x4C4F434E ("LOCN")
    int32_t  version;         // Protocol version
    int32_t  type;            // LocanoIpcMessageType
    int32_t  payload_size;    // Size of payload following header
};
#pragma pack(pop)

// ============================================================================
// Capture configuration
// ============================================================================

struct LocanoCaptureConfig {
    int32_t  enabled;                    // 1 = capture enabled, 0 = disabled
    int32_t  max_tensors_per_second;     // Rate limit (0 = unlimited)
    int32_t  max_tensor_bytes;           // Max bytes per tensor capture
    int32_t  max_pending_events;         // Max queued events before dropping
    char     name_filter[256];           // Comma-separated tensor name filter (empty = all)
    char     op_filter[256];             // Comma-separated op filter (empty = all)
    int32_t  capture_cpu;                // 1 = capture CPU tensors
    int32_t  capture_cuda;               // 1 = capture CUDA tensors
};

// ============================================================================
// Named pipe name
// ============================================================================

#define LOCANO_PROBE_PIPE_NAME  R"(\\.\pipe\locano_probe)"

// ============================================================================
// Magic constant for IPC header validation
// ============================================================================

#define LOCANO_PROBE_IPC_MAGIC  0x4C4F434Eu  // "LOCN"

// ============================================================================
// Exported C API (for Locano Python client to call)
// ============================================================================

#ifdef __cplusplus
extern "C" {
#endif

// Initialize the probe (call from Locano after DLL injection)
__declspec(dllexport) int __cdecl locano_probe_init(void);

// Shutdown the probe
__declspec(dllexport) void __cdecl locano_probe_shutdown(void);

// Check if probe is active
__declspec(dllexport) int __cdecl locano_probe_is_active(void);

// Get probe version
__declspec(dllexport) int __cdecl locano_probe_get_version(void);

// Configure tensor capture
__declspec(dllexport) void __cdecl locano_probe_configure_capture(const LocanoCaptureConfig* config);

// Get last capture status
__declspec(dllexport) int __cdecl locano_probe_get_capture_status(int32_t* tensors_captured, int32_t* events_dropped);

#ifdef __cplusplus
}
#endif

#endif // LOCANO_PROBE_H
