// ipc.cpp - Reconnecting named-pipe IPC server for locano_probe
//
// Design:
//   * One server thread owns the pipe instance and all reads/control writes.
//   * One writer thread drains the bounded tensor-event queue so compute
//     threads never block on pipe I/O.
//   * All writes (Hello, CaptureStatus, Diagnostics, TensorEvent, Heartbeat,
//     Shutdown) are serialized by g_write_mutex. All pipe operations are
//     overlapped with explicit OVERLAPPED lifetime management and
//     CancelIoEx/GetOverlappedResult error reporting.
//   * A client disconnect (or client MSG_SHUTDOWN) closes only the current
//     connection; the server recreates the pipe instance and accepts again.
//   * Only one client is served at a time (documented limitation).
//   * Local-only security: PIPE_REJECT_REMOTE_CLIENTS plus an explicit DACL
//     granting full access to SYSTEM, Administrators and the creating user.

#include <windows.h>
#include <sddl.h>
#include <cstring>
#include <cstdio>
#include <atomic>
#include <thread>
#include <mutex>
#include <chrono>
#include <string>
#include <vector>

#include "locano_probe_internal.h"
#include "protocol.h"
#include "win_util.h"

namespace {

constexpr DWORD kWriteTimeoutMs = 2000;
constexpr wchar_t kTestFaultEnv[] = L"LOCANO_PROBE_TEST_FAULT";

HANDLE g_stop_event = nullptr;
HANDLE g_queue_event = nullptr;
HANDLE g_write_event = nullptr;
HANDLE g_io_event = nullptr;
std::atomic<HANDLE> g_stop_event_atomic{nullptr};
std::atomic<HANDLE> g_queue_event_atomic{nullptr};

HANDLE g_pipe = INVALID_HANDLE_VALUE; // protected by g_write_mutex
std::mutex g_write_mutex;

std::thread g_server_thread;
std::thread g_writer_thread;
std::atomic<bool> g_server_running{false};
std::atomic<bool> g_connected{false};
std::atomic<bool> g_handshake{false};
std::atomic<bool> g_stop_requested{false};
std::atomic<bool> g_threads_started{false};

bool test_fault(const wchar_t* name, DWORD* out_error) {
    if (!name || !out_error) return false;
    wchar_t value[128] = {0};
    const DWORD n = GetEnvironmentVariableW(kTestFaultEnv, value,
                                            static_cast<DWORD>(sizeof(value) / sizeof(value[0])));
    if (n == 0 || n >= sizeof(value) / sizeof(value[0])) return false;
    if (wcscmp(value, name) != 0) return false;
    *out_error = ERROR_NOT_ENOUGH_MEMORY;
    return true;
}

bool stop_requested() {
    return g_stop_requested.load() || WaitForSingleObject(g_stop_event, 0) == WAIT_OBJECT_0;
}

void wait_stop(DWORD ms) {
    if (g_stop_event) WaitForSingleObject(g_stop_event, ms);
}

// Cancel one specific overlapped operation and wait until the kernel has
// finished with the OVERLAPPED/buffer. Reports unexpected CancelIoEx errors.
void cancel_and_reap(HANDLE pipe, OVERLAPPED* ov) {
    if (!pipe || pipe == INVALID_HANDLE_VALUE || !ov) return;
    if (!CancelIoEx(pipe, ov)) {
        const DWORD err = GetLastError();
        if (err != ERROR_NOT_FOUND) {
            LOG_WARN_ERR(LogComponent::Ipc, ProbeOperation::CancelIoEx, err,
                         "CancelIoEx failed while tearing down overlapped I/O");
        }
    }
    DWORD dummy = 0;
    if (!GetOverlappedResult(pipe, ov, &dummy, TRUE)) {
        const DWORD err = GetLastError();
        if (err != ERROR_OPERATION_ABORTED && err != ERROR_BROKEN_PIPE &&
            err != ERROR_PIPE_NOT_CONNECTED && err != ERROR_NO_DATA &&
            err != ERROR_INVALID_HANDLE) {
            LOG_WARN_ERR(LogComponent::Ipc, ProbeOperation::GetOverlappedResult, err,
                         "GetOverlappedResult failed while reaping cancelled I/O");
        }
    }
}

std::wstring current_user_sid_string() {
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) {
        LOG_WARN_ERR(LogComponent::Ipc, ProbeOperation::CreateNamedPipe, GetLastError(),
                     "OpenProcessToken failed while building pipe DACL");
        return std::wstring();
    }
    DWORD needed = 0;
    GetTokenInformation(token, TokenUser, nullptr, 0, &needed);
    std::wstring result;
    if (needed > 0) {
        std::vector<BYTE> buffer(needed);
        if (GetTokenInformation(token, TokenUser, buffer.data(), needed, &needed)) {
            const auto* user = reinterpret_cast<const TOKEN_USER*>(buffer.data());
            LPWSTR sid_text = nullptr;
            if (ConvertSidToStringSidW(user->User.Sid, &sid_text)) {
                result.assign(sid_text);
                LocalFree(sid_text);
            } else {
                LOG_WARN_ERR(LogComponent::Ipc, ProbeOperation::CreateNamedPipe, GetLastError(),
                             "ConvertSidToStringSidW failed while building pipe DACL");
            }
        } else {
            LOG_WARN_ERR(LogComponent::Ipc, ProbeOperation::CreateNamedPipe, GetLastError(),
                         "GetTokenInformation(TokenUser) failed while building pipe DACL");
        }
    }
    CloseHandle(token);
    return result;
}

bool make_pipe_security(SECURITY_ATTRIBUTES* sa, PSECURITY_DESCRIPTOR* sd_out) {
    if (!sa || !sd_out) return false;
    *sd_out = nullptr;
    std::memset(sa, 0, sizeof(*sa));
    sa->nLength = sizeof(*sa);
    sa->bInheritHandle = FALSE;
    // SYSTEM, Administrators, and the creating user only. PIPE_REJECT_REMOTE_CLIENTS
    // is also set on the pipe mode so remote clients cannot open it at all.
    std::wstring sddl = L"D:P(A;;GA;;;SY)(A;;GA;;;BA)";
    const std::wstring user_sid = current_user_sid_string();
    if (!user_sid.empty()) {
        sddl += L"(A;;GA;;;" + user_sid + L")";
    } else {
        // Fall back to the default creator-owned local pipe DACL if the token
        // SID could not be resolved; still local-only via PIPE_REJECT_REMOTE_CLIENTS.
        LOG_WARN(LogComponent::Ipc, ProbeOperation::CreateNamedPipe,
                 "could not resolve current user SID; using default local pipe DACL");
        return false;
    }
    PSECURITY_DESCRIPTOR sd = nullptr;
    if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl.c_str(), SDDL_REVISION_1, &sd, nullptr)) {
        const DWORD err = GetLastError();
        LOG_WARN_ERR(LogComponent::Ipc, ProbeOperation::CreateNamedPipe, err,
                     "failed to build explicit local-only pipe DACL; using default local DACL");
        return false;
    }
    *sd_out = sd;
    sa->lpSecurityDescriptor = sd;
    return true;
}

HANDLE create_pipe_instance() {
    DWORD fault = 0;
    if (test_fault(L"ipc_create_pipe", &fault)) {
        probe_counters().ipc_server_errors.fetch_add(1);
        probe_set_last_error(LogComponent::Ipc, ProbeOperation::CreateNamedPipe, fault,
                             "CreateNamedPipeW injected test failure");
        return INVALID_HANDLE_VALUE;
    }
    SECURITY_ATTRIBUTES sa{};
    PSECURITY_DESCRIPTOR sd = nullptr;
    const bool has_sd = make_pipe_security(&sa, &sd);
    const DWORD flags = PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED |
                        FILE_FLAG_FIRST_PIPE_INSTANCE;
    const DWORD mode = PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT |
                       PIPE_REJECT_REMOTE_CLIENTS;
    HANDLE pipe = CreateNamedPipeW(LOCANO_PROBE_PIPE_NAME_W, flags, mode, 1,
                                   LOCANO_PROBE_PIPE_BUFFER_SIZE, LOCANO_PROBE_PIPE_BUFFER_SIZE,
                                   0, has_sd ? &sa : nullptr);
    const DWORD err = (pipe == INVALID_HANDLE_VALUE) ? GetLastError() : 0;
    if (sd) LocalFree(sd);
    if (pipe == INVALID_HANDLE_VALUE) {
        probe_counters().ipc_server_errors.fetch_add(1);
        probe_set_last_error(LogComponent::Ipc, ProbeOperation::CreateNamedPipe, err,
                             "CreateNamedPipeW failed for %ls", LOCANO_PROBE_PIPE_NAME_W);
        return INVALID_HANDLE_VALUE;
    }
    return pipe;
}

HANDLE create_event_checked(bool manual_reset, const wchar_t* fault_name, const char* label) {
    DWORD fault = 0;
    if (test_fault(fault_name, &fault)) {
        probe_set_last_error(LogComponent::Ipc, ProbeOperation::CreateEvent, fault,
                             "CreateEventW injected test failure for %s", label);
        return nullptr;
    }
    HANDLE h = CreateEventW(nullptr, manual_reset ? TRUE : FALSE, FALSE, nullptr);
    if (!h) {
        const DWORD err = GetLastError();
        probe_set_last_error(LogComponent::Ipc, ProbeOperation::CreateEvent, err,
                             "CreateEventW failed for %s", label);
    }
    return h;
}

// Must be called with g_write_mutex held.
bool write_all_overlapped(HANDLE pipe, const void* data, DWORD size, DWORD* out_err,
                          ProbeOperation* out_op, DWORD* out_written) {
    const uint8_t* bytes = static_cast<const uint8_t*>(data);
    DWORD total = 0;
    if (out_err) *out_err = 0;
    if (out_op) *out_op = ProbeOperation::WriteFile;
    if (out_written) *out_written = 0;
    while (total < size) {
        OVERLAPPED ov;
        std::memset(&ov, 0, sizeof(ov));
        ov.hEvent = g_write_event;
        ResetEvent(g_write_event);

        DWORD written = 0;
        BOOL ok = WriteFile(pipe, bytes + total, size - total, &written, &ov);
        DWORD err = ok ? 0 : GetLastError();
        if (!ok && err != ERROR_IO_PENDING) {
            if (out_err) *out_err = err;
            if (out_op) *out_op = ProbeOperation::WriteFile;
            return false;
        }
        if (!ok) {
            HANDLE waits[2] = { g_stop_event, g_write_event };
            const DWORD w = WaitForMultipleObjects(2, waits, FALSE, kWriteTimeoutMs);
            if (w == WAIT_OBJECT_0) {
                cancel_and_reap(pipe, &ov);
                if (out_err) *out_err = ERROR_OPERATION_ABORTED;
                if (out_op) *out_op = ProbeOperation::CancelIoEx;
                return false;
            }
            if (w == WAIT_OBJECT_0 + 1) {
                if (!GetOverlappedResult(pipe, &ov, &written, FALSE)) {
                    err = GetLastError();
                    if (out_err) *out_err = err;
                    if (out_op) *out_op = ProbeOperation::GetOverlappedResult;
                    return false;
                }
            } else if (w == WAIT_TIMEOUT) {
                cancel_and_reap(pipe, &ov);
                if (out_err) *out_err = ERROR_TIMEOUT;
                if (out_op) *out_op = ProbeOperation::WriteFile;
                return false;
            } else {
                err = GetLastError();
                cancel_and_reap(pipe, &ov);
                if (out_err) *out_err = err;
                if (out_op) *out_op = ProbeOperation::WaitForSingleObject;
                return false;
            }
        }
        if (written == 0) {
            if (out_err) *out_err = ERROR_NO_DATA;
            if (out_op) *out_op = ProbeOperation::WriteFile;
            return false;
        }
        total += written;
    }
    if (out_written) *out_written = total;
    return true;
}

// Must be called with g_write_mutex held.
bool send_message_locked(LocanoIpcMessageType type, const void* payload, int32_t payload_size,
                         bool require_handshake) {
    if (payload_size < 0 || payload_size > LOCANO_PROBE_MAX_PAYLOAD_SIZE) return false;
    if (payload_size > 0 && !payload) return false;
    if (!g_connected.load()) return false;
    if (require_handshake && !g_handshake.load()) return false;
    HANDLE pipe = g_pipe;
    if (pipe == INVALID_HANDLE_VALUE || !g_write_event) return false;

    LocanoIpcHeader header{};
    header.magic = static_cast<int32_t>(LOCANO_PROBE_IPC_MAGIC);
    header.version = LOCANO_PROBE_PROTOCOL_VERSION;
    header.type = static_cast<int32_t>(type);
    header.payload_size = payload_size;

    DWORD err = 0;
    ProbeOperation op = ProbeOperation::WriteFile;
    DWORD written = 0;
    bool ok = write_all_overlapped(pipe, &header, static_cast<DWORD>(sizeof(header)),
                                   &err, &op, &written);
    if (ok && payload_size > 0) {
        ok = write_all_overlapped(pipe, payload, static_cast<DWORD>(payload_size),
                                  &err, &op, &written);
    }
    if (!ok) {
        probe_counters().ipc_write_failures.fetch_add(1);
        probe_set_last_error(LogComponent::Ipc, op, err,
                             "IPC %s failed while writing message type=%d size=%d",
                             probe_operation_name(op), static_cast<int>(type), payload_size);
        // Wake the server thread's pending read so it tears down this connection.
        g_handshake.store(false);
        g_connected.store(false);
        if (!CancelIoEx(pipe, nullptr)) {
            const DWORD cerr = GetLastError();
            if (cerr != ERROR_NOT_FOUND) {
                LOG_WARN_ERR(LogComponent::Ipc, ProbeOperation::CancelIoEx, cerr,
                             "CancelIoEx failed after IPC write error");
            }
        }
        return false;
    }

    probe_counters().ipc_messages_sent.fetch_add(1);
    probe_counters().ipc_bytes_sent.fetch_add(sizeof(header) + static_cast<uint64_t>(payload_size));
    if (type == LocanoIpcMessageType::TensorEvent) {
        probe_counters().tensor_events_sent.fetch_add(1);
    }
    return true;
}

bool send_message(LocanoIpcMessageType type, const void* payload, int32_t payload_size,
                  bool require_handshake) {
    std::lock_guard<std::mutex> lock(g_write_mutex);
    return send_message_locked(type, payload, payload_size, require_handshake);
}

// Server thread read helper. Never allocates; buffer must hold exactly size
// bytes. Returns false on error/stop/EOF.
bool read_exact_overlapped(HANDLE pipe, void* buffer, DWORD size, DWORD* out_err,
                           ProbeOperation* out_op, bool* out_stopped) {
    uint8_t* bytes = static_cast<uint8_t*>(buffer);
    DWORD total = 0;
    if (out_err) *out_err = 0;
    if (out_op) *out_op = ProbeOperation::ReadFile;
    if (out_stopped) *out_stopped = false;
    while (total < size) {
        if (stop_requested()) {
            if (out_stopped) *out_stopped = true;
            return false;
        }
        OVERLAPPED ov;
        std::memset(&ov, 0, sizeof(ov));
        ov.hEvent = g_io_event;
        ResetEvent(g_io_event);

        DWORD got = 0;
        BOOL ok = ReadFile(pipe, bytes + total, size - total, &got, &ov);
        DWORD err = ok ? 0 : GetLastError();
        if (!ok && err != ERROR_IO_PENDING) {
            if (out_err) *out_err = err;
            if (out_op) *out_op = ProbeOperation::ReadFile;
            return false;
        }
        if (!ok) {
            HANDLE waits[2] = { g_stop_event, g_io_event };
            const DWORD w = WaitForMultipleObjects(2, waits, FALSE, INFINITE);
            if (w == WAIT_OBJECT_0) {
                cancel_and_reap(pipe, &ov);
                if (out_stopped) *out_stopped = true;
                return false;
            }
            if (w != WAIT_OBJECT_0 + 1) {
                err = GetLastError();
                cancel_and_reap(pipe, &ov);
                if (out_err) *out_err = err;
                if (out_op) *out_op = ProbeOperation::WaitForSingleObject;
                return false;
            }
            if (!GetOverlappedResult(pipe, &ov, &got, FALSE)) {
                err = GetLastError();
                if (err == ERROR_OPERATION_ABORTED && stop_requested()) {
                    if (out_stopped) *out_stopped = true;
                    return false;
                }
                if (out_err) *out_err = err;
                if (out_op) *out_op = ProbeOperation::GetOverlappedResult;
                return false;
            }
        }
        if (got == 0) {
            if (out_err) *out_err = ERROR_BROKEN_PIPE;
            if (out_op) *out_op = ProbeOperation::ReadFile;
            return false;
        }
        total += got;
    }
    return true;
}

void handle_read_failure(DWORD err, ProbeOperation op, bool stopped) {
    if (stopped) {
        LOG_DEBUG(LogComponent::Ipc, op, "client read interrupted by shutdown");
        return;
    }
    probe_counters().ipc_read_failures.fetch_add(1);
    if (err == ERROR_BROKEN_PIPE || err == ERROR_PIPE_NOT_CONNECTED || err == ERROR_NO_DATA) {
        LOG_INFO(LogComponent::Ipc, op, "IPC client disconnected (errno=%lu)", static_cast<unsigned long>(err));
    } else if (err == ERROR_OPERATION_ABORTED && !g_connected.load()) {
        LOG_INFO(LogComponent::Ipc, op, "IPC read aborted after write failure/disconnect");
    } else {
        probe_counters().ipc_server_errors.fetch_add(1);
        probe_set_last_error(LogComponent::Ipc, op, err, "IPC read failed");
    }
}

bool read_client_payload(HANDLE pipe, void* buf, DWORD size) {
    DWORD err = 0;
    ProbeOperation op = ProbeOperation::ReadFile;
    bool stopped = false;
    if (!read_exact_overlapped(pipe, buf, size, &err, &op, &stopped)) {
        handle_read_failure(err, op, stopped);
        return false;
    }
    probe_counters().ipc_bytes_received.fetch_add(size);
    return true;
}

void reject_client(const char* reason, bool handshake_failure) {
    probe_counters().ipc_invalid_messages.fetch_add(1);
    if (handshake_failure) probe_counters().ipc_handshake_failures.fetch_add(1);
    probe_set_last_error(LogComponent::Ipc, ProbeOperation::InvalidMessage, ERROR_INVALID_DATA,
                         "rejected IPC client message: %s", reason ? reason : "invalid");
}

void serve_client(HANDLE pipe) {
    while (!stop_requested() && g_connected.load()) {
        LocanoIpcHeader header{};
        DWORD err = 0;
        ProbeOperation op = ProbeOperation::ReadFile;
        bool stopped = false;
        if (!read_exact_overlapped(pipe, &header, static_cast<DWORD>(sizeof(header)),
                                   &err, &op, &stopped)) {
            handle_read_failure(err, op, stopped);
            break;
        }
        probe_counters().ipc_bytes_received.fetch_add(sizeof(header));

        LocanoIpcMessageType type = LocanoIpcMessageType::Hello;
        const char* reason = nullptr;
        if (!locano_protocol::validate_client_header(header, &type, &reason)) {
            const bool hs_failure = !g_handshake.load();
            char detail[160];
            std::snprintf(detail, sizeof(detail),
                          "%s (magic=0x%08lX version=%d type=%d size=%d)",
                          reason ? reason : "invalid header",
                          static_cast<unsigned long>(static_cast<uint32_t>(header.magic)),
                          header.version, header.type, header.payload_size);
            reject_client(detail, hs_failure);
            break; // close this client only
        }

        if (type == LocanoIpcMessageType::HelloAck) {
            if (g_handshake.load()) {
                reject_client("duplicate HelloAck", false);
                break;
            }
            g_handshake.store(true);
            probe_counters().ipc_messages_received.fetch_add(1);
            probe_counters().ipc_handshakes_completed.fetch_add(1);
            LOG_INFO(LogComponent::Ipc, op, "IPC handshake completed (HelloAck received)");
            ipc_notify_events_available();
            continue;
        }

        if (!g_handshake.load()) {
            char detail[128];
            std::snprintf(detail, sizeof(detail),
                          "message type=%d received before HelloAck handshake", header.type);
            reject_client(detail, true);
            break;
        }

        if (type == LocanoIpcMessageType::CaptureConfig) {
            LocanoCaptureConfig cfg{};
            static_assert(sizeof(cfg) == 536, "unexpected capture config size");
            if (!read_client_payload(pipe, &cfg, static_cast<DWORD>(sizeof(cfg)))) break;
            probe_counters().ipc_messages_received.fetch_add(1);
            const char* creason = nullptr;
            if (!tensor_capture_set_config(&cfg, &creason)) {
                probe_counters().ipc_invalid_messages.fetch_add(1);
                LOG_WARN(LogComponent::TensorCapture, ProbeOperation::InvalidConfig,
                         "rejected CaptureConfig from client: %s", creason ? creason : "invalid");
                break; // reject connection; server stays up
            }
            ipc_send_capture_status();
        } else if (type == LocanoIpcMessageType::Shutdown) {
            probe_counters().ipc_messages_received.fetch_add(1);
            LOG_INFO(LogComponent::Ipc, op,
                     "client requested connection shutdown; closing connection, server stays running");
            break;
        } else if (type == LocanoIpcMessageType::Heartbeat) {
            probe_counters().ipc_messages_received.fetch_add(1);
            send_message(LocanoIpcMessageType::Heartbeat, nullptr, 0, true);
        } else if (type == LocanoIpcMessageType::Diagnostics) {
            probe_counters().ipc_messages_received.fetch_add(1);
            LocanoProbeDiagnostics diag{};
            diag.struct_size = static_cast<int32_t>(sizeof(diag));
            if (probe_fill_diagnostics(&diag)) {
                send_message(LocanoIpcMessageType::Diagnostics, &diag,
                             static_cast<int32_t>(sizeof(diag)), true);
            }
        } else {
            reject_client("unexpected client message type", false);
            break;
        }
    }
}

void server_thread_proc() {
    HANDLE pipe = INVALID_HANDLE_VALUE;
    try {
        {
            std::lock_guard<std::mutex> lock(g_write_mutex);
            pipe = g_pipe;
        }
        while (!stop_requested()) {
            if (pipe == INVALID_HANDLE_VALUE) {
                pipe = create_pipe_instance();
                if (pipe == INVALID_HANDLE_VALUE) {
                    g_server_running.store(false);
                    wait_stop(250);
                    continue;
                }
                {
                    std::lock_guard<std::mutex> lock(g_write_mutex);
                    g_pipe = pipe;
                }
                g_server_running.store(true);
            }

            probe_counters().ipc_connection_attempts.fetch_add(1);
            OVERLAPPED ov;
            std::memset(&ov, 0, sizeof(ov));
            ov.hEvent = g_io_event;
            ResetEvent(g_io_event);
            BOOL ok = ConnectNamedPipe(pipe, &ov);
            DWORD err = ok ? 0 : GetLastError();
            bool connected = false;
            if (ok) {
                connected = true;
            } else if (err == ERROR_PIPE_CONNECTED) {
                connected = true;
            } else if (err == ERROR_NO_DATA) {
                LOG_WARN_ERR(LogComponent::Ipc, ProbeOperation::ConnectNamedPipe, err,
                             "client connected and closed before ConnectNamedPipe (recreating pipe)");
            } else if (err == ERROR_IO_PENDING) {
                HANDLE waits[2] = { g_stop_event, g_io_event };
                const DWORD w = WaitForMultipleObjects(2, waits, FALSE, INFINITE);
                if (w == WAIT_OBJECT_0) {
                    cancel_and_reap(pipe, &ov);
                    break;
                }
                if (w == WAIT_OBJECT_0 + 1) {
                    DWORD dummy = 0;
                    if (GetOverlappedResult(pipe, &ov, &dummy, FALSE)) {
                        connected = true;
                    } else {
                        err = GetLastError();
                        if (err == ERROR_NO_DATA) {
                            LOG_WARN_ERR(LogComponent::Ipc, ProbeOperation::GetOverlappedResult, err,
                                         "ConnectNamedPipe completed with ERROR_NO_DATA");
                        } else {
                            probe_counters().ipc_server_errors.fetch_add(1);
                            probe_set_last_error(LogComponent::Ipc, ProbeOperation::GetOverlappedResult,
                                                 err, "ConnectNamedPipe completion failed");
                        }
                    }
                } else {
                    err = GetLastError();
                    cancel_and_reap(pipe, &ov);
                    probe_counters().ipc_server_errors.fetch_add(1);
                    probe_set_last_error(LogComponent::Ipc, ProbeOperation::WaitForSingleObject, err,
                                         "waiting for ConnectNamedPipe failed");
                    break;
                }
            } else {
                probe_counters().ipc_server_errors.fetch_add(1);
                probe_set_last_error(LogComponent::Ipc, ProbeOperation::ConnectNamedPipe, err,
                                     "ConnectNamedPipe failed");
            }

            if (stop_requested()) {
                if (connected) {
                    if (!DisconnectNamedPipe(pipe)) {
                        const DWORD derr = GetLastError();
                        if (derr != ERROR_NO_DATA && derr != ERROR_PIPE_NOT_CONNECTED) {
                            LOG_WARN_ERR(LogComponent::Ipc, ProbeOperation::DisconnectNamedPipe, derr,
                                         "DisconnectNamedPipe failed during shutdown");
                        }
                    }
                }
                break;
            }

            if (!connected) {
                {
                    std::lock_guard<std::mutex> lock(g_write_mutex);
                    if (g_pipe == pipe) g_pipe = INVALID_HANDLE_VALUE;
                }
                if (!DisconnectNamedPipe(pipe)) {
                    const DWORD derr = GetLastError();
                    if (derr != ERROR_NO_DATA && derr != ERROR_PIPE_NOT_CONNECTED) {
                        LOG_DEBUG(LogComponent::Ipc, ProbeOperation::DisconnectNamedPipe,
                                  "DisconnectNamedPipe after failed connect returned errno=%lu",
                                  static_cast<unsigned long>(derr));
                    }
                }
                if (!CloseHandle(pipe)) {
                    LOG_WARN_ERR(LogComponent::Ipc, ProbeOperation::CloseHandle, GetLastError(),
                                 "CloseHandle(pipe) failed");
                }
                pipe = INVALID_HANDLE_VALUE;
                g_server_running.store(false);
                wait_stop(50); // avoid a tight retry loop on persistent connect errors
                continue;
            }

            g_connected.store(true);
            g_handshake.store(false);
            probe_counters().ipc_connections_accepted.fetch_add(1);
            LOG_INFO(LogComponent::Ipc, ProbeOperation::ConnectNamedPipe,
                     "IPC client connected (accepted_total=%llu)",
                     static_cast<unsigned long long>(
                         probe_counters().ipc_connections_accepted.load()));

            LocanoHello hello;
            telemetry_build_hello(hello);
            if (send_message(LocanoIpcMessageType::Hello, &hello,
                             static_cast<int32_t>(sizeof(hello)), false)) {
                serve_client(pipe);
            }

            g_handshake.store(false);
            g_connected.store(false);
            probe_counters().ipc_disconnects.fetch_add(1);
            {
                std::lock_guard<std::mutex> lock(g_write_mutex);
                if (g_pipe == pipe) g_pipe = INVALID_HANDLE_VALUE;
            }
            if (!DisconnectNamedPipe(pipe)) {
                const DWORD derr = GetLastError();
                if (derr != ERROR_NO_DATA && derr != ERROR_PIPE_NOT_CONNECTED &&
                    derr != ERROR_INVALID_HANDLE) {
                    probe_counters().ipc_server_errors.fetch_add(1);
                    LOG_WARN_ERR(LogComponent::Ipc, ProbeOperation::DisconnectNamedPipe, derr,
                                 "DisconnectNamedPipe failed after client session");
                } else {
                    LOG_DEBUG(LogComponent::Ipc, ProbeOperation::DisconnectNamedPipe,
                              "DisconnectNamedPipe returned errno=%lu (client already gone)",
                              static_cast<unsigned long>(derr));
                }
            }
            if (!CloseHandle(pipe)) {
                probe_counters().ipc_server_errors.fetch_add(1);
                LOG_WARN_ERR(LogComponent::Ipc, ProbeOperation::CloseHandle, GetLastError(),
                             "CloseHandle(pipe) failed after client session");
            }
            pipe = INVALID_HANDLE_VALUE;
            g_server_running.store(false);
            LOG_INFO(LogComponent::Ipc, ProbeOperation::DisconnectNamedPipe,
                     "IPC client session closed; server listening for next client");
        }

        if (pipe != INVALID_HANDLE_VALUE) {
            {
                std::lock_guard<std::mutex> lock(g_write_mutex);
                if (g_pipe == pipe) g_pipe = INVALID_HANDLE_VALUE;
            }
            if (!DisconnectNamedPipe(pipe)) {
                LOG_DEBUG(LogComponent::Ipc, ProbeOperation::DisconnectNamedPipe,
                          "DisconnectNamedPipe during server exit returned errno=%lu",
                          static_cast<unsigned long>(GetLastError()));
            }
            if (!CloseHandle(pipe)) {
                LOG_WARN_ERR(LogComponent::Ipc, ProbeOperation::CloseHandle, GetLastError(),
                             "CloseHandle(pipe) failed during server exit");
            }
            pipe = INVALID_HANDLE_VALUE;
        }
    } catch (const std::exception& e) {
        probe_counters().ipc_server_errors.fetch_add(1);
        probe_set_last_error(LogComponent::Ipc, ProbeOperation::IpcStop, ERROR_GEN_FAILURE,
                             "unhandled exception in IPC server thread: %s", e.what());
    } catch (...) {
        probe_counters().ipc_server_errors.fetch_add(1);
        probe_set_last_error(LogComponent::Ipc, ProbeOperation::IpcStop, ERROR_GEN_FAILURE,
                             "unknown exception in IPC server thread");
    }
    g_handshake.store(false);
    g_connected.store(false);
    g_server_running.store(false);
}

void writer_thread_proc() {
    try {
        HANDLE waits[2] = { g_stop_event, g_queue_event };
        for (;;) {
            const DWORD w = WaitForMultipleObjects(2, waits, FALSE, INFINITE);
            if (w == WAIT_OBJECT_0) break;
            if (w != WAIT_OBJECT_0 + 1) {
                const DWORD err = GetLastError();
                probe_counters().ipc_server_errors.fetch_add(1);
                probe_set_last_error(LogComponent::Ipc, ProbeOperation::WaitForSingleObject, err,
                                     "IPC writer wait failed");
                break;
            }
            while (!stop_requested() && g_connected.load() && g_handshake.load()) {
                LocanoTensorEvent event;
                if (!tensor_capture_pop_event(&event)) break;
                if (!ipc_send_tensor_event(event)) {
                    // Write failure already recorded/logged; the popped event is lost.
                    probe_counters().tensor_events_dropped.fetch_add(1);
                    break;
                }
            }
        }
    } catch (const std::exception& e) {
        probe_counters().ipc_server_errors.fetch_add(1);
        probe_set_last_error(LogComponent::Ipc, ProbeOperation::IpcStop, ERROR_GEN_FAILURE,
                             "unhandled exception in IPC writer thread: %s", e.what());
    } catch (...) {
        probe_counters().ipc_server_errors.fetch_add(1);
        probe_set_last_error(LogComponent::Ipc, ProbeOperation::IpcStop, ERROR_GEN_FAILURE,
                             "unknown exception in IPC writer thread");
    }
}

void close_event_atomic(std::atomic<HANDLE>& slot) {
    HANDLE h = slot.exchange(nullptr);
    if (h) CloseHandle(h);
}

} // namespace

// ---------------------------------------------------------------------------
// Public IPC API
// ---------------------------------------------------------------------------

bool ipc_start() {
    if (g_threads_started.load()) return true;
    g_stop_requested.store(false);

    g_stop_event = create_event_checked(true, L"ipc_create_stop_event", "stop event");
    if (!g_stop_event) {
        probe_counters().ipc_server_errors.fetch_add(1);
        probe_counters().ipc_start_failures.fetch_add(1);
        return false;
    }
    g_queue_event = create_event_checked(false, L"ipc_create_queue_event", "queue event");
    if (!g_queue_event) {
        probe_counters().ipc_server_errors.fetch_add(1);
        probe_counters().ipc_start_failures.fetch_add(1);
        CloseHandle(g_stop_event);
        g_stop_event = nullptr;
        return false;
    }
    g_write_event = create_event_checked(true, L"ipc_create_write_event", "write event");
    if (!g_write_event) {
        probe_counters().ipc_server_errors.fetch_add(1);
        probe_counters().ipc_start_failures.fetch_add(1);
        CloseHandle(g_stop_event); g_stop_event = nullptr;
        CloseHandle(g_queue_event); g_queue_event = nullptr;
        return false;
    }
    g_io_event = create_event_checked(true, L"ipc_create_io_event", "io event");
    if (!g_io_event) {
        probe_counters().ipc_server_errors.fetch_add(1);
        probe_counters().ipc_start_failures.fetch_add(1);
        CloseHandle(g_stop_event); g_stop_event = nullptr;
        CloseHandle(g_queue_event); g_queue_event = nullptr;
        CloseHandle(g_write_event); g_write_event = nullptr;
        return false;
    }
    g_stop_event_atomic.store(g_stop_event);
    g_queue_event_atomic.store(g_queue_event);

    HANDLE pipe = create_pipe_instance();
    if (pipe == INVALID_HANDLE_VALUE) {
        probe_counters().ipc_start_failures.fetch_add(1);
        close_event_atomic(g_stop_event_atomic);
        close_event_atomic(g_queue_event_atomic);
        g_stop_event = nullptr;
        g_queue_event = nullptr;
        CloseHandle(g_write_event); g_write_event = nullptr;
        CloseHandle(g_io_event); g_io_event = nullptr;
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(g_write_mutex);
        g_pipe = pipe;
    }
    g_server_running.store(true);

    DWORD thread_fault = 0;
    if (test_fault(L"ipc_start_server_thread", &thread_fault) ||
        test_fault(L"ipc_start_writer_thread", &thread_fault)) {
        probe_set_last_error(LogComponent::Ipc, ProbeOperation::CreateThread, thread_fault,
                             "IPC thread creation injected test failure");
        probe_counters().ipc_start_failures.fetch_add(1);
        {
            std::lock_guard<std::mutex> lock(g_write_mutex);
            g_pipe = INVALID_HANDLE_VALUE;
        }
        CloseHandle(pipe);
        close_event_atomic(g_stop_event_atomic);
        close_event_atomic(g_queue_event_atomic);
        g_stop_event = nullptr;
        g_queue_event = nullptr;
        CloseHandle(g_write_event); g_write_event = nullptr;
        CloseHandle(g_io_event); g_io_event = nullptr;
        g_server_running.store(false);
        return false;
    }

    try {
        g_server_thread = std::thread(server_thread_proc);
        try {
            g_writer_thread = std::thread(writer_thread_proc);
        } catch (...) {
            g_stop_requested.store(true);
            if (g_stop_event) SetEvent(g_stop_event);
            if (g_server_thread.joinable()) g_server_thread.join();
            throw;
        }
    } catch (const std::exception& e) {
        probe_set_last_error(LogComponent::Ipc, ProbeOperation::CreateThread, ERROR_NOT_ENOUGH_MEMORY,
                             "failed to start IPC worker thread: %s", e.what());
        probe_counters().ipc_start_failures.fetch_add(1);
        {
            std::lock_guard<std::mutex> lock(g_write_mutex);
            if (g_pipe != INVALID_HANDLE_VALUE) {
                CloseHandle(g_pipe);
                g_pipe = INVALID_HANDLE_VALUE;
            }
        }
        close_event_atomic(g_stop_event_atomic);
        close_event_atomic(g_queue_event_atomic);
        g_stop_event = nullptr;
        g_queue_event = nullptr;
        CloseHandle(g_write_event); g_write_event = nullptr;
        CloseHandle(g_io_event); g_io_event = nullptr;
        g_server_running.store(false);
        return false;
    } catch (...) {
        probe_set_last_error(LogComponent::Ipc, ProbeOperation::CreateThread, ERROR_GEN_FAILURE,
                             "failed to start IPC worker thread (unknown exception)");
        probe_counters().ipc_start_failures.fetch_add(1);
        {
            std::lock_guard<std::mutex> lock(g_write_mutex);
            if (g_pipe != INVALID_HANDLE_VALUE) {
                CloseHandle(g_pipe);
                g_pipe = INVALID_HANDLE_VALUE;
            }
        }
        close_event_atomic(g_stop_event_atomic);
        close_event_atomic(g_queue_event_atomic);
        g_stop_event = nullptr;
        g_queue_event = nullptr;
        CloseHandle(g_write_event); g_write_event = nullptr;
        CloseHandle(g_io_event); g_io_event = nullptr;
        g_server_running.store(false);
        return false;
    }

    g_threads_started.store(true);
    LOG_INFO(LogComponent::Ipc, ProbeOperation::IpcStart,
             "IPC server started on %ls with local-only DACL and one-client limit",
             LOCANO_PROBE_PIPE_NAME_W);
    return true;
}

void ipc_stop() {
    HANDLE stop = g_stop_event_atomic.load();
    if (stop) SetEvent(stop);
    g_stop_requested.store(true);

    const auto self_id = std::this_thread::get_id();
    if (g_server_thread.joinable()) {
        if (g_server_thread.get_id() != self_id) {
            g_server_thread.join();
        } else {
            LOG_WARN(LogComponent::Ipc, ProbeOperation::IpcStop,
                     "ipc_stop called from IPC server thread; skipping self-join");
            return;
        }
    }
    if (g_writer_thread.joinable()) {
        if (g_writer_thread.get_id() != self_id) {
            g_writer_thread.join();
        } else {
            LOG_WARN(LogComponent::Ipc, ProbeOperation::IpcStop,
                     "ipc_stop called from IPC writer thread; skipping self-join");
            return;
        }
    }

    // Signal any writer waiting on queue_event before closing it.
    if (g_queue_event) SetEvent(g_queue_event);
    g_handshake.store(false);
    g_connected.store(false);
    g_server_running.store(false);
    g_threads_started.store(false);

    g_queue_event_atomic.store(nullptr);
    g_stop_event_atomic.store(nullptr);
    if (g_pipe != INVALID_HANDLE_VALUE) {
        std::lock_guard<std::mutex> lock(g_write_mutex);
        if (g_pipe != INVALID_HANDLE_VALUE) {
            if (!CloseHandle(g_pipe)) {
                LOG_WARN_ERR(LogComponent::Ipc, ProbeOperation::CloseHandle, GetLastError(),
                             "CloseHandle leftover pipe handle failed");
            }
            g_pipe = INVALID_HANDLE_VALUE;
        }
    }
    if (g_stop_event) { CloseHandle(g_stop_event); g_stop_event = nullptr; }
    if (g_queue_event) { CloseHandle(g_queue_event); g_queue_event = nullptr; }
    if (g_write_event) { CloseHandle(g_write_event); g_write_event = nullptr; }
    if (g_io_event) { CloseHandle(g_io_event); g_io_event = nullptr; }
    g_stop_requested.store(false);
    LOG_INFO(LogComponent::Ipc, ProbeOperation::IpcStop, "IPC server stopped");
}

void ipc_signal_stop_from_dllmain() {
    // Loader-lock-safe: only atomic load + SetEvent, no locks, no logging.
    HANDLE stop = g_stop_event_atomic.load();
    if (stop) SetEvent(stop);
    g_stop_requested.store(true);
}

bool ipc_is_server_running() {
    return g_server_running.load();
}

bool ipc_is_connected() {
    return g_connected.load();
}

bool ipc_is_handshake_completed() {
    return g_handshake.load();
}

bool ipc_send_tensor_event(const LocanoTensorEvent& event) {
    return send_message(LocanoIpcMessageType::TensorEvent, &event,
                        static_cast<int32_t>(sizeof(event)), true);
}

bool ipc_send_capture_status() {
    LocanoCaptureStatus status;
    telemetry_build_capture_status(status);
    return send_message(LocanoIpcMessageType::CaptureStatus, &status,
                        static_cast<int32_t>(sizeof(status)), true);
}

void ipc_notify_handshake_completed() {
    HANDLE q = g_queue_event_atomic.load();
    if (q) SetEvent(q);
}

void ipc_notify_events_available() {
    HANDLE q = g_queue_event_atomic.load();
    if (q) SetEvent(q);
}
