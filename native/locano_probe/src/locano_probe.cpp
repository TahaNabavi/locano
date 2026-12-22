// locano_probe.cpp - Public C API implementation

#include <windows.h>

#include "locano_probe_internal.h"

extern "C" __declspec(dllexport) int __cdecl locano_probe_init(void) {
    g_probe_active.store(true);
    return 1;
}

extern "C" __declspec(dllexport) void __cdecl locano_probe_shutdown(void) {
    g_probe_active.store(false);
}

extern "C" __declspec(dllexport) int __cdecl locano_probe_is_active(void) {
    return g_probe_active.load() ? 1 : 0;
}

extern "C" __declspec(dllexport) int __cdecl locano_probe_get_version(void) {
    return LOCANO_PROBE_PROTOCOL_VERSION;
}

extern "C" __declspec(dllexport) void __cdecl
locano_probe_configure_capture(const LocanoCaptureConfig* config) {
    if (!config) return;
    tensor_capture_set_config(config);
}

extern "C" __declspec(dllexport) int __cdecl
locano_probe_get_capture_status(int32_t* tensors_captured, int32_t* events_dropped) {
    tensor_capture_get_status(tensors_captured, events_dropped);
    return 1;
}
