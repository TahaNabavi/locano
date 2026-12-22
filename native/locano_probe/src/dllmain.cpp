// dllmain.cpp - DLL entry point for locano_probe
//
// Loads the renamed original DLL (ggml-base-orig.dll) sitting next to the
// proxy, resolves the functions we need to chain/forward, and starts the
// IPC server thread.

#include <windows.h>
#include <stdio.h>
#include <string.h>

#include "locano_probe_internal.h"

// ---------------------------------------------------------------------------
// Original DLL and resolved function pointers (shared with other TUs)
// ---------------------------------------------------------------------------

HMODULE g_orig_ggml_base = nullptr;

ggml_backend_sched_new_fn               orig_ggml_backend_sched_new = nullptr;
ggml_backend_sched_free_fn              orig_ggml_backend_sched_free = nullptr;
ggml_backend_sched_set_eval_callback_fn orig_ggml_backend_sched_set_eval_callback = nullptr;
ggml_backend_sched_graph_compute_fn     orig_ggml_backend_sched_graph_compute = nullptr;
ggml_backend_tensor_get_fn              orig_ggml_backend_tensor_get = nullptr;
ggml_time_us_fn                         orig_ggml_time_us = nullptr;

std::atomic<bool> g_probe_active{false};

// ---------------------------------------------------------------------------
// Load the original DLL from the directory of this proxy module
// ---------------------------------------------------------------------------

static bool load_original_dll(HMODULE self) {
    char module_path[MAX_PATH] = {0};
    if (GetModuleFileNameA(self, module_path, MAX_PATH) == 0) {
        return false;
    }

    char* last_slash = strrchr(module_path, '\\');
    if (!last_slash) {
        return false;
    }
    if (strcpy_s(last_slash + 1,
                 MAX_PATH - static_cast<size_t>(last_slash + 1 - module_path),
                 "ggml-base-orig.dll") != 0) {
        return false;
    }

    g_orig_ggml_base = LoadLibraryA(module_path);
    if (!g_orig_ggml_base) {
        fprintf(stderr, "locano_probe: failed to load ggml-base-orig.dll (%s)\n", module_path);
        return false;
    }

    orig_ggml_backend_sched_new =
        reinterpret_cast<ggml_backend_sched_new_fn>(
            GetProcAddress(g_orig_ggml_base, "ggml_backend_sched_new"));
    orig_ggml_backend_sched_free =
        reinterpret_cast<ggml_backend_sched_free_fn>(
            GetProcAddress(g_orig_ggml_base, "ggml_backend_sched_free"));
    orig_ggml_backend_sched_set_eval_callback =
        reinterpret_cast<ggml_backend_sched_set_eval_callback_fn>(
            GetProcAddress(g_orig_ggml_base, "ggml_backend_sched_set_eval_callback"));
    orig_ggml_backend_sched_graph_compute =
        reinterpret_cast<ggml_backend_sched_graph_compute_fn>(
            GetProcAddress(g_orig_ggml_base, "ggml_backend_sched_graph_compute"));
    orig_ggml_backend_tensor_get =
        reinterpret_cast<ggml_backend_tensor_get_fn>(
            GetProcAddress(g_orig_ggml_base, "ggml_backend_tensor_get"));
    orig_ggml_time_us =
        reinterpret_cast<ggml_time_us_fn>(
            GetProcAddress(g_orig_ggml_base, "ggml_time_us"));

    if (!orig_ggml_backend_sched_set_eval_callback || !orig_ggml_backend_tensor_get) {
        fprintf(stderr, "locano_probe: failed to resolve intercepted exports\n");
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// DLL entry point
// ---------------------------------------------------------------------------

extern "C" BOOL WINAPI DllMain(HINSTANCE hinstDLL, DWORD fdwReason, LPVOID lpvReserved) {
    (void)lpvReserved;
    switch (fdwReason) {
        case DLL_PROCESS_ATTACH: {
            DisableThreadLibraryCalls(hinstDLL);
            load_original_dll(hinstDLL);
            g_probe_active.store(true);
            ipc_start();
            break;
        }

        case DLL_PROCESS_DETACH: {
            g_probe_active.store(false);
            ipc_stop();
            if (g_orig_ggml_base) {
                FreeLibrary(g_orig_ggml_base);
                g_orig_ggml_base = nullptr;
            }
            break;
        }
    }
    return TRUE;
}
