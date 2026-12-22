// telemetry.cpp - Telemetry message construction for IPC

#include <windows.h>
#include <string.h>

#include "locano_probe_internal.h"

void telemetry_build_hello(LocanoTensorEvent& event) {
    memset(&event, 0, sizeof(event));
    event.version = LOCANO_PROBE_PROTOCOL_VERSION;
    event.timestamp_us = 0;
    event.tensor_id = -1;
    event.op = -1;
    event.type = static_cast<int32_t>(LocanoTensorType::Unknown);
    event.ndim = 0;
    event.nelements = 0;
    strncpy_s(event.name, sizeof(event.name), "locano_probe", _TRUNCATE);
    strncpy_s(event.backend, sizeof(event.backend), "probe", _TRUNCATE);
    event.layer_index = -1;
    event.capture_size = 0;
}

void telemetry_build_capture_status(int32_t tensors_captured, int32_t events_dropped,
                                    LocanoTensorEvent& event) {
    memset(&event, 0, sizeof(event));
    event.version = LOCANO_PROBE_PROTOCOL_VERSION;
    event.timestamp_us = 0;
    event.tensor_id = -1;
    event.op = -1;
    event.type = static_cast<int32_t>(LocanoTensorType::Unknown);
    event.ndim = 0;
    event.nelements = 0;
    strncpy_s(event.name, sizeof(event.name), "capture_status", _TRUNCATE);
    strncpy_s(event.backend, sizeof(event.backend), "probe", _TRUNCATE);
    event.layer_index = -1;
    event.capture_size = 0;
    // Encode counters in dims[0] / dims[1] of the status event.
    event.dims[0] = tensors_captured;
    event.dims[1] = events_dropped;
}
