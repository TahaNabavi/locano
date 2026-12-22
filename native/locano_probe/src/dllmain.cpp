// dllmain.cpp - Minimal, loader-lock-safe DLL entry point.
//
// Deliberately does NOT load the original DLL, resolve exports, create
// threads/events, open log files, acquire mutexes, or join worker threads
// here. Initialization happens lazily on the first verified intercepted
// export call (or explicit locano_probe_init), outside loader lock.

#include <windows.h>

#include "locano_probe_internal.h"

extern "C" BOOL WINAPI DllMain(HINSTANCE hinstDLL, DWORD fdwReason, LPVOID lpvReserved) {
    switch (fdwReason) {
        case DLL_PROCESS_ATTACH:
            DisableThreadLibraryCalls(hinstDLL);
            probe_dll_attach(hinstDLL);
            break;
        case DLL_PROCESS_DETACH:
            // Non-blocking best-effort stop signal only. The module is pinned
            // during lazy init; workers are never joined from DllMain.
            probe_dll_detach(lpvReserved != nullptr);
            break;
        default:
            break;
    }
    return TRUE;
}
