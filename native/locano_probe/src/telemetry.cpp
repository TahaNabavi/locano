// telemetry.cpp - Telemetry message construction for IPC

#include <windows.h>
#include <cstring>
#include <cstdio>

#include "locano_probe_internal.h"

void telemetry_build_hello(LocanoHello& hello) {
    std::memset(&hello, 0, sizeof(hello));
    hello.protocol_version = LOCANO_PROBE_PROTOCOL_VERSION;
    hello.min_client_version = LOCANO_PROBE_PROTOCOL_VERSION;
    hello.pid = static_cast<uint32_t>(GetCurrentProcessId());
    hello.capabilities = LOCANO_PROBE_CAP_TENSOR_PAYLOAD |
                         LOCANO_PROBE_CAP_DIAGNOSTICS |
                         LOCANO_PROBE_CAP_CAPTURE_CONFIG;
    hello.max_payload_size = LOCANO_PROBE_MAX_PAYLOAD_SIZE;
    hello.max_capture_bytes = LOCANO_PROBE_MAX_CAPTURE_BYTES;
    _snprintf_s(hello.probe_version, sizeof(hello.probe_version), _TRUNCATE, "%s",
                LOCANO_PROBE_BUILD_VERSION);
    _snprintf_s(hello.source_commit, sizeof(hello.source_commit), _TRUNCATE, "%s",
                LOCANO_PROBE_SOURCE_COMMIT);
}

void telemetry_build_capture_status(LocanoCaptureStatus& status) {
    tensor_capture_fill_status(&status);
}
