// locano_probe_internal.h - Shared internal declarations for locano_probe
//
// Not installed; used only between the translation units of the DLL.

#ifndef LOCANO_PROBE_INTERNAL_H
#define LOCANO_PROBE_INTERNAL_H

#include <windows.h>
#include <cstdint>
#include <cstddef>
#include <atomic>

#include "locano_probe.h"

// ---------------------------------------------------------------------------
// ggml types (loaded from ggml-base-orig.dll at runtime; no ggml headers needed)
// ---------------------------------------------------------------------------

// ggml-backend.h: typedef bool (*ggml_backend_sched_eval_callback)
//                    (struct ggml_tensor * t, bool ask, void * user_data);
typedef bool (*GGML_BACKEND_EVAL_CALLBACK)(void* t, bool ask, void* user_data);

typedef void* (*ggml_backend_sched_new_fn)(int n_backends);
typedef void   (*ggml_backend_sched_free_fn)(void* sched);
typedef void   (*ggml_backend_sched_set_eval_callback_fn)(
    void* sched, GGML_BACKEND_EVAL_CALLBACK callback, void* user_data);
typedef void   (*ggml_backend_sched_graph_compute_fn)(void* sched, void* graph);
typedef void   (*ggml_backend_tensor_get_fn)(
    const void* tensor, void* data, size_t offset, size_t size);
typedef int64_t (*ggml_time_us_fn)(void);

// ---------------------------------------------------------------------------
// Original DLL and function pointers (defined in dllmain.cpp)
// ---------------------------------------------------------------------------

extern HMODULE g_orig_ggml_base;
extern ggml_backend_sched_new_fn               orig_ggml_backend_sched_new;
extern ggml_backend_sched_free_fn              orig_ggml_backend_sched_free;
extern ggml_backend_sched_set_eval_callback_fn orig_ggml_backend_sched_set_eval_callback;
extern ggml_backend_sched_graph_compute_fn     orig_ggml_backend_sched_graph_compute;
extern ggml_backend_tensor_get_fn              orig_ggml_backend_tensor_get;
extern ggml_time_us_fn                         orig_ggml_time_us;

extern std::atomic<bool> g_probe_active;

// ---------------------------------------------------------------------------
// tensor_capture.cpp
// ---------------------------------------------------------------------------

void tensor_capture_set_config(const LocanoCaptureConfig* config);
void tensor_capture_get_status(int32_t* tensors_captured, int32_t* events_dropped);
void tensor_capture_record(const char* tensor_name, int32_t op, int64_t nelements,
                           int32_t type, const char* backend, int32_t layer_index);

// ---------------------------------------------------------------------------
// telemetry.cpp
// ---------------------------------------------------------------------------

void telemetry_build_hello(LocanoTensorEvent& event);
void telemetry_build_capture_status(int32_t tensors_captured, int32_t events_dropped,
                                    LocanoTensorEvent& event);

// ---------------------------------------------------------------------------
// ipc.cpp
// ---------------------------------------------------------------------------

void ipc_start();
void ipc_stop();
bool ipc_is_connected();
bool ipc_send_tensor_event(const LocanoTensorEvent& event);
bool ipc_send_capture_status(int32_t tensors_captured, int32_t events_dropped);

#endif // LOCANO_PROBE_INTERNAL_H
