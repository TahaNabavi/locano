// win_util.h - small Win32 helpers shared by logger and lifecycle code.

#ifndef LOCANO_PROBE_WIN_UTIL_H
#define LOCANO_PROBE_WIN_UTIL_H

#include <windows.h>
#include <string>
#include <cstdio>

namespace locano_win {

// Convert a normal absolute Win32 path to an extended-length path suitable for
// CreateFileW/LoadLibraryExW even when longer than MAX_PATH.
inline std::wstring to_extended_path(const std::wstring& path) {
    if (path.empty()) return path;
    if (path.rfind(L"\\\\?\\", 0) == 0) return path;
    if (path.rfind(L"\\\\", 0) == 0) {
        return L"\\\\?\\UNC\\" + path.substr(2);
    }
    return L"\\\\?\\" + path;
}

inline std::wstring strip_extended_prefix(const std::wstring& path) {
    if (path.rfind(L"\\\\?\\UNC\\", 0) == 0) {
        return L"\\\\" + path.substr(8);
    }
    if (path.rfind(L"\\\\?\\", 0) == 0) {
        return path.substr(4);
    }
    return path;
}

inline std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return std::string();
    const int needed = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()),
                                           nullptr, 0, nullptr, nullptr);
    if (needed <= 0) return std::string();
    std::string out(static_cast<size_t>(needed), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()),
                        &out[0], needed, nullptr, nullptr);
    return out;
}

inline std::wstring utf8_to_wide(const char* s) {
    if (!s || !*s) return std::wstring();
    const int needed = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (needed <= 0) return std::wstring();
    std::wstring out(static_cast<size_t>(needed - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, &out[0], needed);
    return out;
}

inline std::string win32_error_text(DWORD err) {
    if (err == 0) return std::string("The operation completed successfully.");
    char* buffer = nullptr;
    const DWORD flags = FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                        FORMAT_MESSAGE_IGNORE_INSERTS;
    const DWORD n = FormatMessageA(flags, nullptr, err, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
                                   reinterpret_cast<LPSTR>(&buffer), 0, nullptr);
    if (n == 0 || !buffer) {
        char fallback[64];
        std::snprintf(fallback, sizeof(fallback), "Win32 error %lu", static_cast<unsigned long>(err));
        return std::string(fallback);
    }
    std::string s(buffer, n);
    LocalFree(buffer);
    // Trim trailing CR/LF/period noise but keep the text readable.
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ')) s.pop_back();
    return s;
}

inline DWORD get_module_path_w(HMODULE module, std::wstring* out) {
    if (!out) return ERROR_INVALID_PARAMETER;
    std::wstring buffer(260, L'\0');
    for (;;) {
        const DWORD n = GetModuleFileNameW(module, &buffer[0], static_cast<DWORD>(buffer.size()));
        if (n == 0) return GetLastError();
        if (n < buffer.size() - 1) {
            buffer.resize(n);
            *out = buffer;
            return 0;
        }
        if (buffer.size() >= 32768) {
            return ERROR_INSUFFICIENT_BUFFER;
        }
        buffer.resize(buffer.size() * 2);
    }
}

inline bool ensure_directory_recursive(const std::wstring& dir) {
    if (dir.empty()) return false;
    std::wstring current;
    size_t i = 0;
    // Preserve extended prefix / drive root.
    if (dir.rfind(L"\\\\?\\UNC\\", 0) == 0) {
        // CreateDirectoryW accepts extended paths; walk components after prefix.
        current = L"\\\\?\\UNC\\";
        i = 8;
    } else if (dir.rfind(L"\\\\?\\", 0) == 0) {
        current = L"\\\\?\\";
        i = 4;
    } else if (dir.size() >= 3 && dir[1] == L':' && dir[2] == L'\\') {
        current = dir.substr(0, 3);
        i = 3;
    } else if (dir.rfind(L"\\\\", 0) == 0) {
        current = L"\\\\";
        i = 2;
    }
    while (i <= dir.size()) {
        const size_t slash = dir.find(L'\\', i);
        const std::wstring part = slash == std::wstring::npos ? dir.substr(i) : dir.substr(i, slash - i);
        if (!part.empty()) {
            if (!current.empty() && current.back() != L'\\') current.push_back(L'\\');
            current += part;
            if (!CreateDirectoryW(current.c_str(), nullptr)) {
                const DWORD err = GetLastError();
                if (err != ERROR_ALREADY_EXISTS) return false;
            }
        }
        if (slash == std::wstring::npos) break;
        i = slash + 1;
    }
    return true;
}

inline DWORD read_env_dword(const wchar_t* name, DWORD fallback) {
    wchar_t buf[64];
    const DWORD n = GetEnvironmentVariableW(name, buf, static_cast<DWORD>(sizeof(buf) / sizeof(buf[0])));
    if (n == 0 || n >= sizeof(buf) / sizeof(buf[0])) return fallback;
    wchar_t* end = nullptr;
    const unsigned long v = wcstoul(buf, &end, 10);
    if (end == buf) return fallback;
    return static_cast<DWORD>(v);
}

} // namespace locano_win

#endif // LOCANO_PROBE_WIN_UTIL_H
