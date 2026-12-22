// ipc.cpp - Named pipe IPC server for locano_probe
//
// Creates the pipe \\.\pipe\locano_probe (local-only), waits for the Locano
// Python IPC client, sends a Hello message, and processes CaptureConfig /
// Shutdown messages. Tensor events are written by the capture thread.

#include <windows.h>
#include <string.h>
#include <atomic>
#include <thread>
#include <mutex>
#include <vector>

#include "locano_probe_internal.h"

// ---------------------------------------------------------------------------
// Global IPC state
// ---------------------------------------------------------------------------

static HANDLE g_ipc_pipe = INVALID_HANDLE_VALUE;
static HANDLE g_write_event = nullptr;
static std::atomic<bool> g_ipc_connected{false};
static std::atomic<bool> g_stop_reader{false};
static std::thread g_ipc_thread;
static std::mutex g_ipc_mutex;

// ---------------------------------------------------------------------------
// Overlapped I/O helpers (all pipe operations are overlapped so shutdown can
// interrupt them without closing the handle from another thread)
// ---------------------------------------------------------------------------

static bool write_all(HANDLE pipe, HANDLE ev, const void* data, DWORD size) {
    const uint8_t* bytes = static_cast<const uint8_t*>(data);
    DWORD total = 0;
    while (total < size) {
        OVERLAPPED ov;
        memset(&ov, 0, sizeof(ov));
        ov.hEvent = ev;
        ResetEvent(ev);
        DWORD written = 0;
        BOOL ok = WriteFile(pipe, bytes + total, size - total, &written, &ov);
        if (!ok) {
            if (GetLastError() != ERROR_IO_PENDING) return false;
            if (WaitForSingleObject(ev, 2000) != WAIT_OBJECT_0) {
                CancelIo(pipe);
                return false;
            }
            if (!GetOverlappedResult(pipe, &ov, &written, FALSE)) return false;
        }
        if (written == 0) return false;
        total += written;
    }
    return true;
}

static bool read_exact(HANDLE pipe, HANDLE ev, void* buf, DWORD size) {
    uint8_t* bytes = static_cast<uint8_t*>(buf);
    DWORD total = 0;
    while (total < size) {
        if (g_stop_reader.load()) return false;
        OVERLAPPED ov;
        memset(&ov, 0, sizeof(ov));
        ov.hEvent = ev;
        ResetEvent(ev);
        DWORD got = 0;
        BOOL ok = ReadFile(pipe, bytes + total, size - total, &got, &ov);
        if (!ok) {
            const DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) return false;
            for (;;) {
                const DWORD w = WaitForSingleObject(ev, 100);
                if (w == WAIT_OBJECT_0) break;
                if (w == WAIT_TIMEOUT) {
                    if (g_stop_reader.load()) {
                        CancelIo(pipe);
                        return false;
                    }
                    continue;
                }
                CancelIo(pipe);
                return false;
            }
            if (!GetOverlappedResult(pipe, &ov, &got, FALSE)) return false;
        }
        if (got == 0) return false;
        total += got;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Send a message to Locano
// ---------------------------------------------------------------------------

static bool ipc_send_message(LocanoIpcMessageType type, const void* payload, int32_t payload_size) {
    std::lock_guard<std::mutex> lock(g_ipc_mutex);
    if (!g_ipc_connected.load() || g_ipc_pipe == INVALID_HANDLE_VALUE || !g_write_event) {
        return false;
    }

    LocanoIpcHeader header;
    header.magic = LOCANO_PROBE_IPC_MAGIC;
    header.version = LOCANO_PROBE_PROTOCOL_VERSION;
    header.type = static_cast<int32_t>(type);
    header.payload_size = payload_size;

    if (!write_all(g_ipc_pipe, g_write_event, &header, sizeof(header))) {
        g_ipc_connected.store(false);
        return false;
    }
    if (payload_size > 0 && payload) {
        if (!write_all(g_ipc_pipe, g_write_event, payload, static_cast<DWORD>(payload_size))) {
            g_ipc_connected.store(false);
            return false;
        }
    }
    return true;
}

bool ipc_send_tensor_event(const LocanoTensorEvent& event) {
    return ipc_send_message(LocanoIpcMessageType::TensorEvent, &event,
                            static_cast<int32_t>(sizeof(event)));
}

bool ipc_send_capture_status(int32_t tensors_captured, int32_t events_dropped) {
    LocanoTensorEvent status;
    telemetry_build_capture_status(tensors_captured, events_dropped, status);
    return ipc_send_message(LocanoIpcMessageType::CaptureStatus, &status,
                            static_cast<int32_t>(sizeof(status)));
}

bool ipc_is_connected() {
    return g_ipc_connected.load();
}

// ---------------------------------------------------------------------------
// IPC thread: create pipe, accept one client, serve messages
// ---------------------------------------------------------------------------

static void ipc_thread_proc() {
    HANDLE pipe = CreateNamedPipeA(
        LOCANO_PROBE_PIPE_NAME,
        PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED | PIPE_REJECT_REMOTE_CLIENTS,
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
        1, 65536, 65536, 0, nullptr);
    if (pipe == INVALID_HANDLE_VALUE) {
        return;
    }

    HANDLE io_event = CreateEventA(nullptr, TRUE, FALSE, nullptr);
    HANDLE write_event = CreateEventA(nullptr, TRUE, FALSE, nullptr);
    if (!io_event || !write_event) {
        if (io_event) CloseHandle(io_event);
        if (write_event) CloseHandle(write_event);
        CloseHandle(pipe);
        return;
    }

    {
        std::lock_guard<std::mutex> lock(g_ipc_mutex);
        g_ipc_pipe = pipe;
        g_write_event = write_event;
    }

    // ---- Wait for the Locano client to connect --------------------------
    bool connected = false;
    while (!g_stop_reader.load()) {
        OVERLAPPED ov;
        memset(&ov, 0, sizeof(ov));
        ov.hEvent = io_event;
        ResetEvent(io_event);

        BOOL ok = ConnectNamedPipe(pipe, &ov);
        if (ok) {
            connected = true;
            break;
        }
        const DWORD err = GetLastError();
        if (err == ERROR_PIPE_CONNECTED) {
            connected = true;
            break;
        }
        if (err == ERROR_NO_DATA) {
            // Client connected and disconnected before ConnectNamedPipe ran.
            DisconnectNamedPipe(pipe);
            continue;
        }
        if (err != ERROR_IO_PENDING) {
            break;
        }

        for (;;) {
            const DWORD w = WaitForSingleObject(io_event, 100);
            if (w == WAIT_OBJECT_0) {
                DWORD dummy = 0;
                if (GetOverlappedResult(pipe, &ov, &dummy, FALSE)) {
                    connected = true;
                }
                break;
            }
            if (w == WAIT_TIMEOUT) {
                if (g_stop_reader.load()) {
                    CancelIo(pipe);
                    break;
                }
                continue;
            }
            CancelIo(pipe);
            break;
        }
        if (connected || g_stop_reader.load()) break;
    }

    // ---- Serve the connected client -------------------------------------
    if (connected) {
        g_ipc_connected.store(true);

        LocanoTensorEvent hello;
        telemetry_build_hello(hello);
        ipc_send_message(LocanoIpcMessageType::Hello, &hello,
                         static_cast<int32_t>(sizeof(hello)));

        std::vector<uint8_t> payload;
        while (!g_stop_reader.load() && g_ipc_connected.load()) {
            LocanoIpcHeader header;
            memset(&header, 0, sizeof(header));
            if (!read_exact(pipe, io_event, &header, sizeof(header))) break;
            if (header.magic != LOCANO_PROBE_IPC_MAGIC) break;
            if (header.payload_size < 0 || header.payload_size > (1 << 20)) break;

            payload.assign(static_cast<size_t>(header.payload_size), 0);
            if (header.payload_size > 0 &&
                !read_exact(pipe, io_event, payload.data(), static_cast<DWORD>(header.payload_size))) {
                break;
            }

            const auto type = static_cast<LocanoIpcMessageType>(header.type);
            if (type == LocanoIpcMessageType::CaptureConfig &&
                payload.size() >= sizeof(LocanoCaptureConfig)) {
                const auto* cfg = reinterpret_cast<const LocanoCaptureConfig*>(payload.data());
                tensor_capture_set_config(cfg);
                int32_t captured = 0, dropped = 0;
                tensor_capture_get_status(&captured, &dropped);
                ipc_send_capture_status(captured, dropped);
            } else if (type == LocanoIpcMessageType::Shutdown) {
                g_stop_reader.store(true);
                break;
            }
        }
    }

    // ---- Cleanup ---------------------------------------------------------
    g_ipc_connected.store(false);
    {
        std::lock_guard<std::mutex> lock(g_ipc_mutex);
        g_ipc_pipe = INVALID_HANDLE_VALUE;
        g_write_event = nullptr;
    }
    DisconnectNamedPipe(pipe);
    CloseHandle(pipe);
    CloseHandle(io_event);
    CloseHandle(write_event);
}

// ---------------------------------------------------------------------------
// Public IPC lifecycle
// ---------------------------------------------------------------------------

void ipc_start() {
    if (g_ipc_thread.joinable()) return;
    g_stop_reader.store(false);
    g_ipc_thread = std::thread(ipc_thread_proc);
}

void ipc_stop() {
    g_stop_reader.store(true);
    if (g_ipc_thread.joinable()) {
        g_ipc_thread.join();
    }
}
