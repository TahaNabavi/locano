// log.cpp - thread-safe structured logger with persistent per-process file.
//
// Format:
//   <UTC ISO-8601 with ms> [LEVEL] component=<COMP> op=<op> errno=<win32>
//   err="<description>" pid=<pid> tid=<tid> state=<STATE> msg="<message>"
//
// File location: next to the DLL as locano-probe-<pid>.log, falling back to
// %LOCALAPPDATA%\Locano\logs\locano-probe-<pid>.log. Files are rotated at
// open time if larger than 4 MiB and capped at 8 MiB per process. Every line
// also goes to OutputDebugStringA. Logging never throws across C boundaries
// and is never called from DllMain.

#include <windows.h>
#include <cstdio>
#include <cstdarg>
#include <cstring>
#include <string>
#include <mutex>
#include <chrono>
#include <ctime>
#include <cwctype>

#include "locano_probe_internal.h"
#include "win_util.h"

namespace {

constexpr uint64_t kRotateBytes = 4ull * 1024ull * 1024ull;
constexpr uint64_t kMaxLogBytes = 8ull * 1024ull * 1024ull;
constexpr size_t   kLineMax = 2048;

struct LogState {
    std::mutex mutex;
    bool initialized = false;
    HANDLE file = INVALID_HANDLE_VALUE;
    std::string path_utf8;
    uint64_t bytes_written = 0;
    bool limit_reached = false;
    LogLevel min_level = LogLevel::Info;
};

LogState& log_state() {
    static LogState state;
    return state;
}

LogLevel parse_level(const wchar_t* text) {
    if (!text || !*text) return LogLevel::Info;
    std::wstring v(text);
    for (auto& ch : v) ch = static_cast<wchar_t>(towupper(ch));
    if (v == L"TRACE") return LogLevel::Trace;
    if (v == L"DEBUG") return LogLevel::Debug;
    if (v == L"INFO") return LogLevel::Info;
    if (v == L"WARN" || v == L"WARNING") return LogLevel::Warn;
    if (v == L"ERROR") return LogLevel::Error;
    if (v == L"CRITICAL" || v == L"FATAL") return LogLevel::Critical;
    return LogLevel::Info;
}

LogLevel read_log_level_from_env() {
    wchar_t buf[64];
    const DWORD n = GetEnvironmentVariableW(L"LOCANO_PROBE_LOG_LEVEL", buf,
                                            static_cast<DWORD>(sizeof(buf) / sizeof(buf[0])));
    if (n == 0 || n >= sizeof(buf) / sizeof(buf[0])) return LogLevel::Info;
    return parse_level(buf);
}

HANDLE open_log_file_near(const std::wstring& dir, std::string* path_utf8, uint64_t* existing_size) {
    if (dir.empty()) return INVALID_HANDLE_VALUE;
    wchar_t name[96];
    std::swprintf(name, sizeof(name) / sizeof(name[0]), L"locano-probe-%lu.log",
                  static_cast<unsigned long>(GetCurrentProcessId()));
    std::wstring path = dir;
    if (!path.empty() && path.back() != L'\\') path.push_back(L'\\');
    path += name;

    const std::wstring ext = locano_win::to_extended_path(path);
    WIN32_FILE_ATTRIBUTE_DATA attrs{};
    if (GetFileAttributesExW(ext.c_str(), GetFileExInfoStandard, &attrs) &&
        !(attrs.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
        ULARGE_INTEGER size;
        size.HighPart = attrs.nFileSizeHigh;
        size.LowPart = attrs.nFileSizeLow;
        if (size.QuadPart > kRotateBytes) {
            const std::wstring rotated = ext + L".1";
            MoveFileExW(ext.c_str(), rotated.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
        }
    }

    HANDLE h = CreateFileW(ext.c_str(), FILE_APPEND_DATA | SYNCHRONIZE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return INVALID_HANDLE_VALUE;

    LARGE_INTEGER size{};
    if (GetFileSizeEx(h, &size) && size.QuadPart > kRotateBytes) {
        // Rotation failed or raced (file locked by another reader); start fresh.
        CloseHandle(h);
        DeleteFileW(ext.c_str());
        h = CreateFileW(ext.c_str(), FILE_APPEND_DATA | SYNCHRONIZE,
                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                        nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) return INVALID_HANDLE_VALUE;
        size.QuadPart = 0;
    }
    *existing_size = (size.QuadPart > 0) ? static_cast<uint64_t>(size.QuadPart) : 0;
    *path_utf8 = locano_win::wide_to_utf8(path);
    return h;
}

void format_utc_timestamp(char* out, size_t cap) {
    using namespace std::chrono;
    const auto now = system_clock::now();
    const auto ms = duration_cast<milliseconds>(now.time_since_epoch()) % 1000;
    const std::time_t t = system_clock::to_time_t(now);
    std::tm tm{};
    gmtime_s(&tm, &t);
    std::snprintf(out, cap, "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ",
                  tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                  tm.tm_hour, tm.tm_min, tm.tm_sec, static_cast<int>(ms.count()));
}

void write_file_line_locked(LogState& state, const char* line, size_t len) {
    if (state.file == INVALID_HANDLE_VALUE) return;
    if (state.limit_reached) return;
    if (state.bytes_written + len > kMaxLogBytes) {
        static const char notice[] =
            "{\"level\":\"WARN\",\"component\":\"BOOTSTRAP\",\"operation\":\"LogInit\","
            "\"message\":\"log file size limit reached; further file output suppressed\"}\r\n";
        DWORD written = 0;
        WriteFile(state.file, notice, static_cast<DWORD>(sizeof(notice) - 1), &written, nullptr);
        state.limit_reached = true;
        return;
    }
    DWORD written = 0;
    if (!WriteFile(state.file, line, static_cast<DWORD>(len), &written, nullptr)) {
        // Logging failures must never take down the target process.
        return;
    }
    state.bytes_written += written;
}

} // namespace

void log_init(const wchar_t* module_path) {
    try {
        LogState& state = log_state();
        std::lock_guard<std::mutex> lock(state.mutex);
        if (state.initialized) return;

        state.min_level = read_log_level_from_env();
        const DWORD pid = GetCurrentProcessId();
        std::string path_utf8;
        uint64_t existing = 0;
        HANDLE h = INVALID_HANDLE_VALUE;

        if (module_path && *module_path) {
            std::wstring module(module_path);
            const size_t slash = module.find_last_of(L"\\/");
            const std::wstring dir = slash == std::wstring::npos ? L"" : module.substr(0, slash);
            h = open_log_file_near(dir, &path_utf8, &existing);
        }
        if (h == INVALID_HANDLE_VALUE) {
            wchar_t local[1024] = {0};
            const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", local,
                                                    static_cast<DWORD>(sizeof(local) / sizeof(local[0])));
            std::wstring base;
            if (n > 0 && n < sizeof(local) / sizeof(local[0])) {
                base.assign(local, n);
            } else {
                wchar_t temp[1024] = {0};
                const DWORD tn = GetTempPathW(static_cast<DWORD>(sizeof(temp) / sizeof(temp[0])), temp);
                if (tn > 0 && tn < sizeof(temp) / sizeof(temp[0])) base.assign(temp, tn);
            }
            if (!base.empty()) {
                if (base.back() == L'\\') base.pop_back();
                const std::wstring dir = base + L"\\Locano\\logs";
                locano_win::ensure_directory_recursive(dir);
                h = open_log_file_near(dir, &path_utf8, &existing);
            }
        }

        state.file = h;
        state.path_utf8 = path_utf8;
        state.bytes_written = h != INVALID_HANDLE_VALUE ? existing : 0;
        state.initialized = true;

        if (h != INVALID_HANDLE_VALUE) {
            char line[512];
            const int n = std::snprintf(line, sizeof(line),
                "{\"timestamp\":\"\",\"level\":\"INFO\",\"component\":\"BOOTSTRAP\","
                "\"operation\":\"LogInit\",\"pid\":%lu,\"tid\":%lu,"
                "\"message\":\"log file opened\",\"path\":\"%s\"}\r\n",
                static_cast<unsigned long>(pid), static_cast<unsigned long>(GetCurrentThreadId()),
                path_utf8.c_str());
            if (n > 0) {
                const size_t len = static_cast<size_t>(n) < sizeof(line) ? static_cast<size_t>(n) : sizeof(line) - 1;
                DWORD written = 0;
                if (WriteFile(h, line, static_cast<DWORD>(len), &written, nullptr)) {
                    state.bytes_written += written;
                }
            }
        }
    } catch (...) {
        // Never propagate from logging.
    }
}

void log_get_path(char* out_utf8, size_t cap) {
    if (!out_utf8 || cap == 0) return;
    out_utf8[0] = '\0';
    try {
        LogState& state = log_state();
        std::lock_guard<std::mutex> lock(state.mutex);
        if (cap > 0) {
            _snprintf_s(out_utf8, cap, _TRUNCATE, "%s", state.path_utf8.c_str());
        }
    } catch (...) {
        out_utf8[0] = '\0';
    }
}

void log_write(LogLevel level, LogComponent component, ProbeOperation operation,
               uint32_t win32_error, const char* format, ...) {
    try {
        LogState& state = log_state();
        char message[512] = {0};
        if (format) {
            va_list args;
            va_start(args, format);
            _vsnprintf_s(message, sizeof(message), _TRUNCATE, format, args);
            va_end(args);
            message[sizeof(message) - 1] = '\0';
        }

        LogLevel min_level;
        {
            std::lock_guard<std::mutex> lock(state.mutex);
            if (!state.initialized) {
                // Logging before explicit bootstrap: keep OutputDebugString only.
                min_level = state.min_level;
            } else {
                min_level = state.min_level;
            }
        }
        if (static_cast<int32_t>(level) < static_cast<int32_t>(min_level)) return;

        char timestamp[40];
        format_utc_timestamp(timestamp, sizeof(timestamp));
        const std::string error_text = locano_win::win32_error_text(win32_error);

        // Escape quotes/newlines in message and error text for a stable single line.
        auto sanitize = [](char* s) {
            for (char* p = s; *p; ++p) {
                if (*p == '\r' || *p == '\n' || *p == '\t') *p = ' ';
                if (*p == '"') *p = '\'';
            }
        };
        sanitize(message);
        std::string err_clean = error_text;
        sanitize(&err_clean[0]);

        char line[kLineMax];
        int n = std::snprintf(line, sizeof(line),
            "%s [%s] component=%s op=%s errno=%lu err=\"%s\" pid=%lu tid=%lu state=%s msg=\"%s\"\n",
            timestamp, log_level_name(level), log_component_name(component),
            probe_operation_name(operation), static_cast<unsigned long>(win32_error),
            err_clean.c_str(), static_cast<unsigned long>(GetCurrentProcessId()),
            static_cast<unsigned long>(GetCurrentThreadId()), probe_state_name(probe_get_state()),
            message);
        if (n < 0) return;
        size_t len = static_cast<size_t>(n);
        if (len >= sizeof(line)) len = sizeof(line) - 1;

        OutputDebugStringA(line);

        std::lock_guard<std::mutex> lock(state.mutex);
        if (!state.initialized) return;
        write_file_line_locked(state, line, len);
    } catch (...) {
        // Never propagate from logging.
    }
}
