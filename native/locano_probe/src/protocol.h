// protocol.h - strict wire protocol validation helpers (native side).
//
// The same rules are implemented in native/python/ipc_client.py and exercised
// by native runtime tests and Python tests.

#ifndef LOCANO_PROBE_PROTOCOL_H
#define LOCANO_PROBE_PROTOCOL_H

#include <cstdint>
#include <cstddef>
#include "locano_probe.h"

namespace locano_protocol {

inline int32_t expected_client_payload_size(LocanoIpcMessageType type) {
    switch (type) {
        case LocanoIpcMessageType::HelloAck:      return 0;
        case LocanoIpcMessageType::CaptureConfig: return static_cast<int32_t>(sizeof(LocanoCaptureConfig));
        case LocanoIpcMessageType::Shutdown:      return 0;
        case LocanoIpcMessageType::Heartbeat:     return 0;
        case LocanoIpcMessageType::Diagnostics:   return 0; // request
        default:                                  return -1;
    }
}

inline int32_t expected_server_payload_size(LocanoIpcMessageType type) {
    switch (type) {
        case LocanoIpcMessageType::Hello:         return static_cast<int32_t>(sizeof(LocanoHello));
        case LocanoIpcMessageType::TensorEvent:   return static_cast<int32_t>(sizeof(LocanoTensorEvent));
        case LocanoIpcMessageType::CaptureStatus: return static_cast<int32_t>(sizeof(LocanoCaptureStatus));
        case LocanoIpcMessageType::Shutdown:      return 0;
        case LocanoIpcMessageType::Heartbeat:     return 0;
        case LocanoIpcMessageType::Diagnostics:   return static_cast<int32_t>(sizeof(LocanoProbeDiagnostics));
        default:                                  return -1;
    }
}

// Validate a header received by the server from a client. Exact payload size
// is required for every client message type, so malformed frames are rejected
// before any payload buffer is touched.
inline bool validate_client_header(const LocanoIpcHeader& h, LocanoIpcMessageType* out_type,
                                   const char** reason) {
    if (h.magic != static_cast<int32_t>(LOCANO_PROBE_IPC_MAGIC)) {
        if (reason) *reason = "invalid magic";
        return false;
    }
    if (h.version != LOCANO_PROBE_PROTOCOL_VERSION) {
        if (reason) *reason = "unsupported protocol version";
        return false;
    }
    if (h.type < static_cast<int32_t>(LocanoIpcMessageType::Hello) ||
        h.type > static_cast<int32_t>(LocanoIpcMessageType::Diagnostics)) {
        if (reason) *reason = "unknown message type";
        return false;
    }
    const auto type = static_cast<LocanoIpcMessageType>(h.type);
    const int32_t expected = expected_client_payload_size(type);
    if (expected < 0) {
        if (reason) *reason = "message type is not valid from client";
        return false;
    }
    if (h.payload_size != expected) {
        if (reason) *reason = "unexpected payload size for client message";
        return false;
    }
    if (h.payload_size < 0 || h.payload_size > LOCANO_PROBE_MAX_PAYLOAD_SIZE) {
        if (reason) *reason = "payload size out of bounds";
        return false;
    }
    if (out_type) *out_type = type;
    if (reason) *reason = nullptr;
    return true;
}

} // namespace locano_protocol

#endif // LOCANO_PROBE_PROTOCOL_H
