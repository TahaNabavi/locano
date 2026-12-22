// diag.cpp - central counters, last-error capture and human readable names.

#include <windows.h>
#include <cstdio>
#include <cstdarg>
#include <cstring>
#include <mutex>
#include <string>

#include "locano_probe_internal.h"

ProbeCounters& probe_counters() {
    static ProbeCounters counters;
    return counters;
}

namespace {

std::mutex g_error_mutex;
char g_last_error_operation[64] = {0};
char g_last_error_message[256] = {0};
std::atomic<bool> g_interception_observed{false};

} // namespace

const char* log_level_name(LogLevel level) {
    switch (level) {
        case LogLevel::Trace:    return "TRACE";
        case LogLevel::Debug:    return "DEBUG";
        case LogLevel::Info:     return "INFO";
        case LogLevel::Warn:     return "WARN";
        case LogLevel::Error:    return "ERROR";
        case LogLevel::Critical: return "CRITICAL";
        default:                 return "UNKNOWN";
    }
}

const char* log_component_name(LogComponent component) {
    switch (component) {
        case LogComponent::Bootstrap:      return "BOOTSTRAP";
        case LogComponent::DllLoader:      return "DLL_LOADER";
        case LogComponent::ExportResolver: return "EXPORT_RESOLVER";
        case LogComponent::Interceptor:    return "INTERCEPTOR";
        case LogComponent::Ipc:            return "IPC";
        case LogComponent::Telemetry:      return "TELEMETRY";
        case LogComponent::TensorCapture:  return "TENSOR_CAPTURE";
        case LogComponent::Shutdown:       return "SHUTDOWN";
        default:                           return "UNKNOWN";
    }
}

const char* probe_operation_name(ProbeOperation operation) {
    switch (operation) {
        case ProbeOperation::None:                  return "none";
        case ProbeOperation::LoadOriginalDll:       return "LoadOriginalDll";
        case ProbeOperation::VerifyOriginalIdentity:return "VerifyOriginalIdentity";
        case ProbeOperation::ResolveExport:         return "ResolveExport";
        case ProbeOperation::CreateEvent:           return "CreateEvent";
        case ProbeOperation::CreateNamedPipe:       return "CreateNamedPipe";
        case ProbeOperation::ConnectNamedPipe:      return "ConnectNamedPipe";
        case ProbeOperation::ReadFile:              return "ReadFile";
        case ProbeOperation::WriteFile:             return "WriteFile";
        case ProbeOperation::GetOverlappedResult:   return "GetOverlappedResult";
        case ProbeOperation::CancelIoEx:            return "CancelIoEx";
        case ProbeOperation::DisconnectNamedPipe:   return "DisconnectNamedPipe";
        case ProbeOperation::CloseHandle:           return "CloseHandle";
        case ProbeOperation::CreateThread:          return "CreateThread";
        case ProbeOperation::Sha256File:            return "Sha256File";
        case ProbeOperation::LogInit:               return "LogInit";
        case ProbeOperation::IpcStart:              return "IpcStart";
        case ProbeOperation::IpcStop:               return "IpcStop";
        case ProbeOperation::InvalidMessage:        return "InvalidMessage";
        case ProbeOperation::InvalidConfig:         return "InvalidConfig";
        case ProbeOperation::ModulePath:            return "ModulePath";
        case ProbeOperation::PinModule:             return "PinModule";
        case ProbeOperation::WaitForSingleObject:   return "WaitForSingleObject";
        case ProbeOperation::GetModuleFileName:     return "GetModuleFileName";
        case ProbeOperation::CaptureConfig:         return "CaptureConfig";
        case ProbeOperation::ModuleIdentity:        return "ModuleIdentity";
        default:                                    return "unknown";
    }
}

void probe_set_last_error(LogComponent component, ProbeOperation operation,
                          uint32_t win32_error, const char* format, ...) {
    char message[256] = {0};
    if (format) {
        va_list args;
        va_start(args, format);
        _vsnprintf_s(message, sizeof(message), _TRUNCATE, format, args);
        va_end(args);
        message[sizeof(message) - 1] = '\0';
    }
    {
        std::lock_guard<std::mutex> lock(g_error_mutex);
        _snprintf_s(g_last_error_operation, sizeof(g_last_error_operation), _TRUNCATE, "%s",
                    probe_operation_name(operation));
        _snprintf_s(g_last_error_message, sizeof(g_last_error_message), _TRUNCATE, "%s", message);
    }
    ProbeCounters& c = probe_counters();
    c.last_win32_error.store(win32_error);
    c.last_error_component.store(static_cast<int32_t>(component));
    c.last_error_operation.store(static_cast<int32_t>(operation));
    log_write(LogLevel::Error, component, operation, win32_error, "%s", message);
}

void probe_copy_last_error_strings(char op_out[64], char msg_out[256]) {
    std::lock_guard<std::mutex> lock(g_error_mutex);
    if (op_out) {
        _snprintf_s(op_out, 64, _TRUNCATE, "%s", g_last_error_operation);
    }
    if (msg_out) {
        _snprintf_s(msg_out, 256, _TRUNCATE, "%s", g_last_error_message);
    }
}

void probe_mark_interception_observed() {
    g_interception_observed.store(true);
}

bool probe_is_interception_observed() {
    return g_interception_observed.load();
}
