// locano_probe.cpp - Public C API implementation (no exceptions cross C ABI).

#include <windows.h>

#include "locano_probe_internal.h"

extern "C" __declspec(dllexport) int __cdecl locano_probe_init(void) {
    try {
        return probe_ensure_initialized() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

extern "C" __declspec(dllexport) void __cdecl locano_probe_shutdown(void) {
    try {
        probe_shutdown();
    } catch (...) {
        // Shutdown must never throw across the C ABI.
    }
}

extern "C" __declspec(dllexport) int __cdecl locano_probe_is_active(void) {
    return probe_is_ready() ? 1 : 0;
}

extern "C" __declspec(dllexport) int __cdecl locano_probe_get_version(void) {
    return LOCANO_PROBE_PROTOCOL_VERSION;
}

extern "C" __declspec(dllexport) void __cdecl
locano_probe_configure_capture(const LocanoCaptureConfig* config) {
    try {
        if (!config) {
            probe_set_last_error(LogComponent::TensorCapture, ProbeOperation::InvalidConfig,
                                 ERROR_INVALID_PARAMETER, "configure_capture called with null config");
            return;
        }
        if (!probe_ensure_initialized()) {
            LOG_WARN(LogComponent::TensorCapture, ProbeOperation::InvalidConfig,
                     "configure_capture ignored: probe is not READY (state=%s)",
                     probe_state_name(probe_get_state()));
            return;
        }
        const char* reason = nullptr;
        tensor_capture_set_config(config, &reason);
    } catch (...) {
        // Never propagate across C ABI.
    }
}

extern "C" __declspec(dllexport) int __cdecl
locano_probe_get_capture_status(int32_t* tensors_captured, int32_t* events_dropped) {
    try {
        if (!tensors_captured && !events_dropped) return 0;
        if (!probe_is_ready()) return 0;
        tensor_capture_get_status(tensors_captured, events_dropped);
        return 1;
    } catch (...) {
        return 0;
    }
}

extern "C" __declspec(dllexport) int __cdecl locano_probe_get_state(void) {
    return probe_get_state();
}

extern "C" __declspec(dllexport) int __cdecl
locano_probe_get_diagnostics(LocanoProbeDiagnostics* out) {
    try {
        return probe_fill_diagnostics(out);
    } catch (...) {
        return 0;
    }
}
