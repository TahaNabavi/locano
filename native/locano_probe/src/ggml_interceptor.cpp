// ggml_interceptor.cpp - Intercepted ggml-base exports
//
// 1. ggml_backend_sched_set_eval_callback (ordinal 148):
//    Chains the scheduler eval callback to observe real GGML computation
//    tensors, while still invoking the caller's original callback.
// 2. ggml_backend_tensor_get (ordinal 160):
//    Passes through to the original implementation; reserved as the point
//    where tensor payload reads can be captured.

#include <windows.h>
#include <string.h>
#include <algorithm>

#include "locano_probe_internal.h"

// ---------------------------------------------------------------------------
// Original callback (saved for chaining)
// ---------------------------------------------------------------------------

static GGML_BACKEND_EVAL_CALLBACK g_original_eval_callback = nullptr;
static void* g_original_callback_user_data = nullptr;

// ---------------------------------------------------------------------------
// Callback wrapper: chain to original first, then capture on EXEC phase
// ---------------------------------------------------------------------------

static bool locano_eval_callback(void* t, bool ask, void* user_data) {
    (void)user_data;

    bool result = false;
    if (g_original_eval_callback) {
        result = g_original_eval_callback(t, ask, g_original_callback_user_data);
    }

    if (!ask && t) {
        // Read tensor name from ggml_tensor struct (heuristic offsets based on
        // the ggml.h layout; see RUNTIME_INSPECTION_REPORT.md limitations).
        char name_buf[65] = {0};
        memcpy(name_buf, t, (std::min)(static_cast<size_t>(64), sizeof(name_buf) - 1));
        name_buf[64] = '\0';

        int32_t op = -1;
        int64_t nelements = 0;
        int32_t type = static_cast<int32_t>(LocanoTensorType::Unknown);
        memcpy(&op, reinterpret_cast<const uint8_t*>(t) + 0x50, sizeof(op));
        memcpy(&type, reinterpret_cast<const uint8_t*>(t) + 0x68, sizeof(type));
        memcpy(&nelements, reinterpret_cast<const uint8_t*>(t) + 0x80, sizeof(nelements));

        tensor_capture_record(name_buf, op, nelements, type, "CPU", -1);
    }

    return result;
}

// ---------------------------------------------------------------------------
// Intercepted: ggml_backend_sched_set_eval_callback (ordinal 148)
// ---------------------------------------------------------------------------

extern "C" __declspec(dllexport) void ggml_backend_sched_set_eval_callback(
    void* sched, GGML_BACKEND_EVAL_CALLBACK callback, void* user_data) {
    g_original_eval_callback = callback;
    g_original_callback_user_data = user_data;

    if (orig_ggml_backend_sched_set_eval_callback) {
        orig_ggml_backend_sched_set_eval_callback(sched, locano_eval_callback, user_data);
    }
}

// ---------------------------------------------------------------------------
// Intercepted: ggml_backend_tensor_get (ordinal 160)
// ---------------------------------------------------------------------------

extern "C" __declspec(dllexport) void ggml_backend_tensor_get(
    const void* tensor, void* data, size_t offset, size_t size) {
    if (orig_ggml_backend_tensor_get) {
        orig_ggml_backend_tensor_get(tensor, data, offset, size);
    }
    // Tensor payload capture is not implemented yet; metadata is captured via
    // the scheduler eval callback above.
}
