// lifecycle.cpp - Thread-safe one-time initialization, original DLL loading,
// export resolution, identity verification, shutdown and diagnostics.

#include <windows.h>
#include <bcrypt.h>
#include <cstring>
#include <cstdio>
#include <string>
#include <vector>
#include <mutex>
#include <condition_variable>
#include <atomic>

#include "locano_probe_internal.h"
#include "protocol.h"
#include "win_util.h"

// ---------------------------------------------------------------------------
// Original DLL and resolved function pointers (shared with interceptor)
// ---------------------------------------------------------------------------

HMODULE g_orig_ggml_base = nullptr;
ggml_backend_sched_set_eval_callback_fn orig_ggml_backend_sched_set_eval_callback = nullptr;
ggml_backend_tensor_get_fn              orig_ggml_backend_tensor_get = nullptr;
ggml_time_us_fn                         orig_ggml_time_us = nullptr;
ggml_nelements_fn                       orig_ggml_nelements = nullptr;
ggml_nbytes_fn                          orig_ggml_nbytes = nullptr;
ggml_op_name_fn                         orig_ggml_op_name = nullptr;
ggml_type_name_fn                       orig_ggml_type_name = nullptr;
ggml_backend_name_fn                    orig_ggml_backend_name = nullptr;
ggml_backend_sched_get_tensor_backend_fn orig_ggml_backend_sched_get_tensor_backend = nullptr;
ggml_backend_buffer_is_host_fn          orig_ggml_backend_buffer_is_host = nullptr;
ggml_version_fn                         orig_ggml_version = nullptr;

namespace {

std::atomic<HMODULE> g_self_module{nullptr};
std::atomic<int32_t> g_state{static_cast<int32_t>(LocanoProbeState::Uninitialized)};
std::mutex g_lifecycle_mutex;
std::condition_variable g_lifecycle_cv;
thread_local bool t_in_lifecycle = false;
std::atomic<bool> g_dll_detached{false};
std::atomic<bool> g_exports_required_ok{false};
std::atomic<uint64_t> g_init_tick_ms{0};

std::mutex g_identity_mutex;
std::wstring g_self_path_w;
std::string g_proxy_path_utf8;
std::string g_proxy_sha256;
std::string g_orig_path_utf8;
std::string g_orig_sha256;
std::string g_orig_version;

void copy_identity(char proxy_path[1024], char proxy_sha[65],
                   char orig_path[1024], char orig_sha[65], char orig_version[64]) {
    std::lock_guard<std::mutex> lock(g_identity_mutex);
    if (proxy_path) _snprintf_s(proxy_path, 1024, _TRUNCATE, "%s", g_proxy_path_utf8.c_str());
    if (proxy_sha)  _snprintf_s(proxy_sha, 65, _TRUNCATE, "%s", g_proxy_sha256.c_str());
    if (orig_path)  _snprintf_s(orig_path, 1024, _TRUNCATE, "%s", g_orig_path_utf8.c_str());
    if (orig_sha)   _snprintf_s(orig_sha, 65, _TRUNCATE, "%s", g_orig_sha256.c_str());
    if (orig_version) _snprintf_s(orig_version, 64, _TRUNCATE, "%s", g_orig_version.c_str());
}

void clear_original_pointers() {
    orig_ggml_backend_sched_set_eval_callback = nullptr;
    orig_ggml_backend_tensor_get = nullptr;
    orig_ggml_time_us = nullptr;
    orig_ggml_nelements = nullptr;
    orig_ggml_nbytes = nullptr;
    orig_ggml_op_name = nullptr;
    orig_ggml_type_name = nullptr;
    orig_ggml_backend_name = nullptr;
    orig_ggml_backend_sched_get_tensor_backend = nullptr;
    orig_ggml_backend_buffer_is_host = nullptr;
    orig_ggml_version = nullptr;
    g_orig_ggml_base = nullptr;
    g_exports_required_ok.store(false);
}

uintptr_t module_base(HMODULE mod) {
    return reinterpret_cast<uintptr_t>(mod);
}

size_t module_image_size(HMODULE mod) {
    if (!mod) return 0;
    const auto* base = reinterpret_cast<const uint8_t*>(mod);
    IMAGE_DOS_HEADER dos{};
    std::memcpy(&dos, base, sizeof(dos));
    if (dos.e_magic != IMAGE_DOS_SIGNATURE || dos.e_lfanew <= 0 || dos.e_lfanew > 0x10000) return 0;
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos.e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) return 0;
    return nt->OptionalHeader.SizeOfImage;
}

bool validate_pe_machine(HMODULE mod, WORD expected_machine, const char* label) {
    if (!mod) return false;
    const auto* base = reinterpret_cast<const uint8_t*>(mod);
    IMAGE_DOS_HEADER dos{};
    std::memcpy(&dos, base, sizeof(dos));
    if (dos.e_magic != IMAGE_DOS_SIGNATURE || dos.e_lfanew <= 0 || dos.e_lfanew > 0x10000) {
        probe_set_last_error(LogComponent::DllLoader, ProbeOperation::ModuleIdentity,
                             ERROR_BAD_EXE_FORMAT, "%s: invalid DOS header", label);
        return false;
    }
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos.e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) {
        probe_set_last_error(LogComponent::DllLoader, ProbeOperation::ModuleIdentity,
                             ERROR_BAD_EXE_FORMAT, "%s: invalid PE signature", label);
        return false;
    }
    if (nt->FileHeader.Machine != expected_machine) {
        probe_set_last_error(LogComponent::DllLoader, ProbeOperation::ModuleIdentity,
                             ERROR_BAD_EXE_FORMAT, "%s: unexpected PE machine 0x%04X (expected 0x%04X)",
                             label, nt->FileHeader.Machine, expected_machine);
        return false;
    }
    return true;
}

bool pointer_inside_module(const void* ptr, HMODULE mod) {
    if (!ptr || !mod) return false;
    const size_t size = module_image_size(mod);
    if (size == 0) return false;
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t b = module_base(mod);
    return p >= b && p < b + size;
}

bool sha256_file_hex(const std::wstring& path, std::string* out_hex, DWORD* out_err) {
    if (out_err) *out_err = 0;
    if (!out_hex) return false;
    out_hex->clear();
    const std::wstring ext = locano_win::to_extended_path(path);

    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    HANDLE file = INVALID_HANDLE_VALUE;
    std::vector<UCHAR> object;
    UCHAR digest[32] = {0};
    bool ok = false;
    DWORD err = 0;

    auto fail = [&](DWORD e) {
        err = e ? e : ERROR_GEN_FAILURE;
        return false;
    };

    do {
        NTSTATUS st = BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0);
        if (st < 0) { fail(ERROR_GEN_FAILURE); break; }
        DWORD obj_len = 0, cb = 0, hash_len = 0;
        st = BCryptGetProperty(alg, BCRYPT_OBJECT_LENGTH, reinterpret_cast<PUCHAR>(&obj_len),
                               sizeof(obj_len), &cb, 0);
        if (st < 0) { fail(ERROR_GEN_FAILURE); break; }
        st = BCryptGetProperty(alg, BCRYPT_HASH_LENGTH, reinterpret_cast<PUCHAR>(&hash_len),
                               sizeof(hash_len), &cb, 0);
        if (st < 0 || hash_len != sizeof(digest)) { fail(ERROR_GEN_FAILURE); break; }
        object.resize(obj_len);
        st = BCryptCreateHash(alg, &hash, object.data(), obj_len, nullptr, 0, 0);
        if (st < 0) { fail(ERROR_GEN_FAILURE); break; }

        file = CreateFileW(ext.c_str(), GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (file == INVALID_HANDLE_VALUE) { fail(GetLastError()); break; }

        std::vector<UCHAR> buffer(64 * 1024);
        for (;;) {
            DWORD got = 0;
            if (!ReadFile(file, buffer.data(), static_cast<DWORD>(buffer.size()), &got, nullptr)) {
                fail(GetLastError());
                break;
            }
            if (got == 0) break;
            st = BCryptHashData(hash, buffer.data(), got, 0);
            if (st < 0) { fail(ERROR_GEN_FAILURE); break; }
        }
        if (err != 0) break;
        st = BCryptFinishHash(hash, digest, sizeof(digest), 0);
        if (st < 0) { fail(ERROR_GEN_FAILURE); break; }

        static const char hex[] = "0123456789abcdef";
        out_hex->resize(64);
        for (size_t i = 0; i < sizeof(digest); ++i) {
            (*out_hex)[i * 2] = hex[(digest[i] >> 4) & 0x0F];
            (*out_hex)[i * 2 + 1] = hex[digest[i] & 0x0F];
        }
        ok = true;
    } while (false);

    if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    if (hash) BCryptDestroyHash(hash);
    if (alg) BCryptCloseAlgorithmProvider(alg, 0);
    if (!ok && out_err) *out_err = err;
    return ok;
}

bool env_expected_hash(const wchar_t* name, std::string* out) {
    wchar_t buf[256] = {0};
    const DWORD n = GetEnvironmentVariableW(name, buf, static_cast<DWORD>(sizeof(buf) / sizeof(buf[0])));
    if (n == 0 || n >= sizeof(buf) / sizeof(buf[0])) return false;
    std::string s = locano_win::wide_to_utf8(buf);
    for (auto& ch : s) {
        if (ch == '\r' || ch == '\n' || ch == ' ') continue;
        if (ch >= 'A' && ch <= 'F') ch = static_cast<char>(ch - 'A' + 'a');
    }
    // Trim whitespace from ends
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
    if (s.empty()) return false;
    *out = s;
    return true;
}

struct ExportSpec {
    const char* name;
    bool required;
    void** slot;
};

bool resolve_exports() {
    const ExportSpec specs[] = {
        { "ggml_backend_sched_set_eval_callback", true,
          reinterpret_cast<void**>(&orig_ggml_backend_sched_set_eval_callback) },
        { "ggml_backend_tensor_get", true,
          reinterpret_cast<void**>(&orig_ggml_backend_tensor_get) },
        { "ggml_time_us", false, reinterpret_cast<void**>(&orig_ggml_time_us) },
        { "ggml_nelements", false, reinterpret_cast<void**>(&orig_ggml_nelements) },
        { "ggml_nbytes", false, reinterpret_cast<void**>(&orig_ggml_nbytes) },
        { "ggml_op_name", false, reinterpret_cast<void**>(&orig_ggml_op_name) },
        { "ggml_type_name", false, reinterpret_cast<void**>(&orig_ggml_type_name) },
        { "ggml_backend_name", false, reinterpret_cast<void**>(&orig_ggml_backend_name) },
        { "ggml_backend_sched_get_tensor_backend", false,
          reinterpret_cast<void**>(&orig_ggml_backend_sched_get_tensor_backend) },
        { "ggml_backend_buffer_is_host", false,
          reinterpret_cast<void**>(&orig_ggml_backend_buffer_is_host) },
        { "ggml_version", false, reinterpret_cast<void**>(&orig_ggml_version) },
    };

    const HMODULE self = g_self_module.load();
    uint64_t resolved = 0, missing = 0;
    bool required_ok = true;

    for (const auto& spec : specs) {
        *spec.slot = nullptr;
        SetLastError(0);
        FARPROC proc = GetProcAddress(g_orig_ggml_base, spec.name);
        const DWORD err = proc ? 0 : GetLastError();
        if (!proc) {
            ++missing;
            if (spec.required) {
                required_ok = false;
                probe_set_last_error(LogComponent::ExportResolver, ProbeOperation::ResolveExport,
                                     err ? err : ERROR_PROC_NOT_FOUND,
                                     "missing required export %s from ggml-base-orig.dll", spec.name);
            } else {
                LOG_WARN_ERR(LogComponent::ExportResolver, ProbeOperation::ResolveExport,
                             err ? err : ERROR_PROC_NOT_FOUND,
                             "optional export %s not found in ggml-base-orig.dll", spec.name);
            }
            continue;
        }
        void* p = reinterpret_cast<void*>(proc);
        if (pointer_inside_module(p, self)) {
            ++missing;
            if (spec.required) required_ok = false;
            probe_set_last_error(LogComponent::ExportResolver, ProbeOperation::ResolveExport,
                                 ERROR_INVALID_FUNCTION,
                                 "refusing export %s: resolved address %p points into the proxy itself",
                                 spec.name, p);
            continue;
        }
        *spec.slot = p;
        ++resolved;
        LOG_DEBUG(LogComponent::ExportResolver, ProbeOperation::ResolveExport,
                  "resolved %s %s at %p", spec.required ? "required" : "optional", spec.name, p);
    }

    probe_counters().exports_resolved.store(resolved);
    probe_counters().exports_missing.store(missing);
    g_exports_required_ok.store(required_ok);
    LOG_INFO(LogComponent::ExportResolver, ProbeOperation::ResolveExport,
             "export resolution complete: required_ok=%d resolved=%llu missing=%llu (required=2 optional=9)",
             required_ok ? 1 : 0, static_cast<unsigned long long>(resolved),
             static_cast<unsigned long long>(missing));

    if (!required_ok) {
        // No interception wrapper may call into partially resolved state.
        if (g_orig_ggml_base) {
            FreeLibrary(g_orig_ggml_base);
        }
        clear_original_pointers();
        return false;
    }
    return true;
}

bool load_original_and_identify(const std::wstring& self_path) {
    const size_t slash = self_path.find_last_of(L"\\/");
    const std::wstring dir = slash == std::wstring::npos ? L"" : self_path.substr(0, slash);
    const std::wstring expected = dir.empty() ? L"ggml-base-orig.dll" : dir + L"\\ggml-base-orig.dll";
    const std::wstring extended = locano_win::to_extended_path(expected);

    const HMODULE self = g_self_module.load();
    SetLastError(0);
    HMODULE orig = LoadLibraryExW(extended.c_str(), nullptr,
                                  LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    const DWORD load_err = orig ? 0 : GetLastError();
    if (!orig) {
        probe_counters().original_dll_load_failures.fetch_add(1);
        probe_set_last_error(LogComponent::DllLoader, ProbeOperation::LoadOriginalDll, load_err,
                             "LoadLibraryExW failed for %ls", expected.c_str());
        return false;
    }

    if (orig == self) {
        probe_counters().original_dll_load_failures.fetch_add(1);
        probe_set_last_error(LogComponent::DllLoader, ProbeOperation::ModuleIdentity,
                             ERROR_INVALID_HANDLE,
                             "original DLL handle equals proxy module handle (recursion guard)");
        return false;
    }

    std::wstring loaded_path_raw;
    const DWORD path_err = locano_win::get_module_path_w(orig, &loaded_path_raw);
    if (path_err != 0) {
        probe_set_last_error(LogComponent::DllLoader, ProbeOperation::ModulePath, path_err,
                             "GetModuleFileNameW failed for loaded original DLL");
        FreeLibrary(orig);
        return false;
    }
    // GetModuleFileNameW returns the extended path (\\?\) when the module was
    // loaded with one; normalize before comparing/logging.
    const std::wstring loaded_path = locano_win::strip_extended_prefix(loaded_path_raw);
    const std::wstring expected_norm = locano_win::strip_extended_prefix(expected);
    if (_wcsicmp(loaded_path.c_str(), expected_norm.c_str()) != 0) {
        probe_set_last_error(LogComponent::DllLoader, ProbeOperation::ModuleIdentity,
                             ERROR_INVALID_NAME,
                             "loaded ggml-base-orig.dll from unexpected path: %ls (expected %ls)",
                             loaded_path.c_str(), expected_norm.c_str());
        FreeLibrary(orig);
        probe_counters().original_dll_load_failures.fetch_add(1);
        return false;
    }

    if (!validate_pe_machine(orig, IMAGE_FILE_MACHINE_AMD64, "ggml-base-orig.dll")) {
        FreeLibrary(orig);
        probe_counters().original_dll_load_failures.fetch_add(1);
        return false;
    }

    std::string orig_sha;
    DWORD hash_err = 0;
    if (!sha256_file_hex(loaded_path, &orig_sha, &hash_err)) {
        LOG_WARN_ERR(LogComponent::DllLoader, ProbeOperation::Sha256File, hash_err,
                     "could not compute SHA256 of original DLL (%ls)", loaded_path.c_str());
    }
    std::string proxy_sha;
    if (!sha256_file_hex(self_path, &proxy_sha, &hash_err)) {
        LOG_WARN_ERR(LogComponent::DllLoader, ProbeOperation::Sha256File, hash_err,
                     "could not compute SHA256 of proxy DLL (%ls)", self_path.c_str());
    }

    std::string expected_orig;
    if (env_expected_hash(L"LOCANO_PROBE_EXPECTED_ORIGINAL_SHA256", &expected_orig)) {
        if (orig_sha.empty() || _stricmp(orig_sha.c_str(), expected_orig.c_str()) != 0) {
            probe_set_last_error(LogComponent::DllLoader, ProbeOperation::VerifyOriginalIdentity,
                                 ERROR_CRC,
                                 "original DLL SHA256 mismatch: actual=%s expected=%s",
                                 orig_sha.empty() ? "<unreadable>" : orig_sha.c_str(),
                                 expected_orig.c_str());
            FreeLibrary(orig);
            probe_counters().original_dll_load_failures.fetch_add(1);
            return false;
        }
    }

    const std::string loaded_utf8 = locano_win::wide_to_utf8(loaded_path);
    const std::string self_utf8 = locano_win::wide_to_utf8(self_path);
    {
        std::lock_guard<std::mutex> lock(g_identity_mutex);
        g_self_path_w = self_path;
        g_proxy_path_utf8 = self_utf8;
        g_proxy_sha256 = proxy_sha;
        g_orig_path_utf8 = loaded_utf8;
        g_orig_sha256 = orig_sha;
    }

    g_orig_ggml_base = orig;
    LOG_INFO(LogComponent::DllLoader, ProbeOperation::LoadOriginalDll,
             "loaded original DLL path=%s sha256=%s proxy_sha256=%s",
             loaded_utf8.c_str(), orig_sha.empty() ? "<unavailable>" : orig_sha.c_str(),
             proxy_sha.empty() ? "<unavailable>" : proxy_sha.c_str());

    if (!resolve_exports()) return false;

    if (orig_ggml_version) {
        const char* v = nullptr;
        try {
            v = orig_ggml_version();
        } catch (...) {
            v = nullptr;
        }
        char version_buf[64] = {0};
        if (v) _snprintf_s(version_buf, sizeof(version_buf), _TRUNCATE, "%s", v);
        {
            std::lock_guard<std::mutex> lock(g_identity_mutex);
            g_orig_version = version_buf;
        }
        LOG_INFO(LogComponent::DllLoader, ProbeOperation::ModuleIdentity,
                 "original ggml version=%s", version_buf[0] ? version_buf : "<unavailable>");
    }
    return true;
}

// Performs initialization with g_lifecycle_mutex held by the initializing
// thread. Never touches g_state directly; caller transitions INITIALIZING ->
// READY/FAILED.
bool initialize_locked() {
    g_init_tick_ms.store(GetTickCount64());
    g_dll_detached.store(false);

    HMODULE self = g_self_module.load();
    if (!self) {
        HMODULE h = nullptr;
        if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                               GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCWSTR>(&probe_dll_attach), &h)) {
            self = h;
            g_self_module.store(h);
        }
    }
    if (!self) {
        probe_set_last_error(LogComponent::Bootstrap, ProbeOperation::ModuleIdentity,
                             ERROR_MOD_NOT_FOUND, "could not determine proxy module handle");
        return false;
    }

    std::wstring self_path;
    DWORD path_err = locano_win::get_module_path_w(self, &self_path);
    if (path_err != 0) {
        probe_set_last_error(LogComponent::Bootstrap, ProbeOperation::ModulePath, path_err,
                             "GetModuleFileNameW failed for proxy module");
        return false;
    }
    log_init(self_path.c_str());
    LOG_INFO(LogComponent::Bootstrap, ProbeOperation::None,
             "bootstrap begin pid=%lu proxy=%ls build=%s commit=%s",
             static_cast<unsigned long>(GetCurrentProcessId()), self_path.c_str(),
             LOCANO_PROBE_BUILD_VERSION, LOCANO_PROBE_SOURCE_COMMIT);

    // Pin the proxy module for the life of the process. This is done lazily
    // (outside loader lock), so DllMain never needs to join threads or free
    // libraries when a host calls FreeLibrary; the forwarded exports also
    // remain valid while forwarded calls can still happen.
    HMODULE pin_handle = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                            GET_MODULE_HANDLE_EX_FLAG_PIN,
                            reinterpret_cast<LPCWSTR>(&probe_dll_attach), &pin_handle)) {
        LOG_WARN_ERR(LogComponent::Bootstrap, ProbeOperation::PinModule, GetLastError(),
                     "GetModuleHandleExW(PIN) failed; host must call locano_probe_shutdown before FreeLibrary");
    } else {
        LOG_DEBUG(LogComponent::Bootstrap, ProbeOperation::PinModule,
                  "proxy module pinned for process lifetime");
    }

    if (!validate_pe_machine(self, IMAGE_FILE_MACHINE_AMD64, "locano_probe proxy")) {
        return false;
    }

    if (!load_original_and_identify(self_path)) {
        return false;
    }

    interception_init_once();

    if (!ipc_start()) {
        LOG_CRITICAL(LogComponent::Bootstrap, ProbeOperation::IpcStart, GetLastError(),
                     "IPC server failed to start; probe initialization failed "
                     "(original forwarding pointers remain available)");
        // Keep the resolved original pointers loaded so intercepted exports
        // can still forward while the probe state is FAILED.
        return false;
    }

    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// DllMain hooks (loader-lock-safe: no locks, logging, loading or joining)
// ---------------------------------------------------------------------------

void probe_dll_attach(HMODULE self) {
    g_self_module.store(self);
}

void probe_dll_detach(bool process_terminating) {
    (void)process_terminating;
    g_dll_detached.store(true);
    // Best-effort wake-up only. Threads are never joined and libraries are
    // never freed from DllMain. The proxy is pinned during lazy init, so an
    // explicit FreeLibrary cannot unmap it out from under worker threads.
    ipc_signal_stop_from_dllmain();
    interception_mark_stopped();
}

// ---------------------------------------------------------------------------
// Lifecycle state machine
// ---------------------------------------------------------------------------

bool probe_ensure_initialized() {
    const int32_t fast = g_state.load();
    if (fast == static_cast<int32_t>(LocanoProbeState::Ready)) return true;
    if (fast == static_cast<int32_t>(LocanoProbeState::Failed) ||
        fast == static_cast<int32_t>(LocanoProbeState::Stopped) ||
        fast == static_cast<int32_t>(LocanoProbeState::Stopping)) {
        return false;
    }
    if (t_in_lifecycle) return false; // reentrant call during init/shutdown

    std::unique_lock<std::mutex> lock(g_lifecycle_mutex);
    int32_t state = g_state.load();
    if (state == static_cast<int32_t>(LocanoProbeState::Ready)) return true;
    if (state == static_cast<int32_t>(LocanoProbeState::Failed) ||
        state == static_cast<int32_t>(LocanoProbeState::Stopped) ||
        state == static_cast<int32_t>(LocanoProbeState::Stopping)) {
        return false;
    }
    if (state == static_cast<int32_t>(LocanoProbeState::Initializing)) {
        g_lifecycle_cv.wait(lock, [] {
            const int32_t s = g_state.load();
            return s != static_cast<int32_t>(LocanoProbeState::Initializing);
        });
        return g_state.load() == static_cast<int32_t>(LocanoProbeState::Ready);
    }

    // UNINITIALIZED -> INITIALIZING
    t_in_lifecycle = true;
    g_state.store(static_cast<int32_t>(LocanoProbeState::Initializing));
    probe_counters().init_attempts.fetch_add(1);

    bool ok = false;
    try {
        ok = initialize_locked();
    } catch (const std::exception& e) {
        probe_set_last_error(LogComponent::Bootstrap, ProbeOperation::IpcStart, ERROR_GEN_FAILURE,
                             "unhandled exception during initialization: %s", e.what());
        ok = false;
    } catch (...) {
        probe_set_last_error(LogComponent::Bootstrap, ProbeOperation::IpcStart, ERROR_GEN_FAILURE,
                             "unknown exception during initialization");
        ok = false;
    }

    if (ok) {
        g_state.store(static_cast<int32_t>(LocanoProbeState::Ready));
        const uint32_t flags = 0; // computed dynamically for logging below
        (void)flags;
        LOG_INFO(LogComponent::Bootstrap, ProbeOperation::ModuleIdentity,
                 "probe initialization succeeded; state=READY (proxy pinned, IPC available)");
    } else {
        probe_counters().init_failures.fetch_add(1);
        g_state.store(static_cast<int32_t>(LocanoProbeState::Failed));
        char op[64] = {0}, msg[256] = {0};
        probe_copy_last_error_strings(op, msg);
        LOG_CRITICAL(LogComponent::Bootstrap, ProbeOperation::None,
                     static_cast<uint32_t>(probe_counters().last_win32_error.load()),
                     "probe initialization FAILED: op=%s message=%s", op, msg);
    }

    t_in_lifecycle = false;
    g_lifecycle_cv.notify_all();
    lock.unlock();
    return ok;
}

void probe_shutdown() {
    if (t_in_lifecycle) return; // reentrant call during init/shutdown
    std::unique_lock<std::mutex> lock(g_lifecycle_mutex);
    int32_t state = g_state.load();
    if (state == static_cast<int32_t>(LocanoProbeState::Initializing)) {
        g_lifecycle_cv.wait(lock, [] {
            return g_state.load() != static_cast<int32_t>(LocanoProbeState::Initializing);
        });
        state = g_state.load();
    }
    if (state == static_cast<int32_t>(LocanoProbeState::Stopping)) {
        g_lifecycle_cv.wait(lock, [] {
            return g_state.load() == static_cast<int32_t>(LocanoProbeState::Stopped);
        });
        return;
    }
    if (state == static_cast<int32_t>(LocanoProbeState::Stopped)) return;

    const bool was_ready = state == static_cast<int32_t>(LocanoProbeState::Ready);
    const bool was_failed = state == static_cast<int32_t>(LocanoProbeState::Failed);
    const bool was_uninitialized = state == static_cast<int32_t>(LocanoProbeState::Uninitialized);
    (void)was_failed;

    t_in_lifecycle = true;
    g_state.store(static_cast<int32_t>(LocanoProbeState::Stopping));
    lock.unlock();

    try {
        if (!was_uninitialized) {
            ipc_stop(); // idempotent; joins server/writer threads outside DllMain
            tensor_capture_clear_config();
            interception_mark_stopped();
        }
    } catch (...) {
        // Shutdown must be idempotent and must not throw across C ABI.
    }

    lock.lock();
    g_state.store(static_cast<int32_t>(LocanoProbeState::Stopped));
    t_in_lifecycle = false;
    g_lifecycle_cv.notify_all();
    lock.unlock();

    if (was_ready) {
        LOG_INFO(LogComponent::Shutdown, ProbeOperation::IpcStop,
                 "probe shutdown complete; state=STOPPED (original DLL kept loaded for forwarded exports)");
    } else if (was_uninitialized) {
        LOG_DEBUG(LogComponent::Shutdown, ProbeOperation::None,
                  "probe shutdown requested before initialization; state=STOPPED");
    }
}

int probe_get_state() {
    return static_cast<int>(g_state.load());
}

bool probe_is_ready() {
    return g_state.load() == static_cast<int32_t>(LocanoProbeState::Ready);
}

uint32_t probe_uptime_ms() {
    const uint64_t start = g_init_tick_ms.load();
    if (start == 0) return 0;
    const uint64_t now = GetTickCount64();
    const uint64_t diff = now >= start ? now - start : 0;
    return diff > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(diff);
}

bool probe_wait_for_ready_or_terminal(DWORD timeout_ms) {
    std::unique_lock<std::mutex> lock(g_lifecycle_mutex);
    const bool signaled = g_lifecycle_cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [] {
        const int32_t s = g_state.load();
        return s == static_cast<int32_t>(LocanoProbeState::Ready) ||
               s == static_cast<int32_t>(LocanoProbeState::Failed) ||
               s == static_cast<int32_t>(LocanoProbeState::Stopped);
    });
    return signaled;
}

const char* probe_state_name(int state) {
    switch (static_cast<LocanoProbeState>(state)) {
        case LocanoProbeState::Uninitialized: return "UNINITIALIZED";
        case LocanoProbeState::Initializing:  return "INITIALIZING";
        case LocanoProbeState::Ready:         return "READY";
        case LocanoProbeState::Stopping:      return "STOPPING";
        case LocanoProbeState::Stopped:       return "STOPPED";
        case LocanoProbeState::Failed:        return "FAILED";
        default:                              return "UNKNOWN";
    }
}

void lifecycle_get_identity(char proxy_path[1024], char proxy_sha[65],
                            char orig_path[1024], char orig_sha[65],
                            char orig_version[64]) {
    copy_identity(proxy_path, proxy_sha, orig_path, orig_sha, orig_version);
}

int probe_fill_diagnostics(LocanoProbeDiagnostics* out) {
    if (!out) return 0;
    if (out->struct_size != static_cast<int32_t>(sizeof(LocanoProbeDiagnostics))) {
        return 0;
    }
    std::memset(out, 0, sizeof(*out));
    out->struct_size = static_cast<int32_t>(sizeof(LocanoProbeDiagnostics));
    out->protocol_version = LOCANO_PROBE_PROTOCOL_VERSION;
    out->state = g_state.load();

    ProbeCounters& c = probe_counters();
    uint32_t flags = LOCANO_FLAG_DLL_LOADED;
    if (g_orig_ggml_base != nullptr) flags |= LOCANO_FLAG_ORIGINAL_DLL_LOADED;
    if (g_exports_required_ok.load()) flags |= LOCANO_FLAG_EXPORTS_RESOLVED;
    if (probe_is_ready()) flags |= LOCANO_FLAG_PROBE_INITIALIZED;
    if (ipc_is_server_running()) flags |= LOCANO_FLAG_IPC_SERVER_RUNNING;
    if (ipc_is_connected()) flags |= LOCANO_FLAG_IPC_CLIENT_CONNECTED;
    if (ipc_is_handshake_completed()) flags |= LOCANO_FLAG_HANDSHAKE_COMPLETED;
    if (probe_is_interception_observed()) flags |= LOCANO_FLAG_INTERCEPTION_OBSERVED;
    if (tensor_capture_is_enabled()) flags |= LOCANO_FLAG_TENSOR_CAPTURE_ENABLED;
    if (c.tensor_events_sent.load() > 0) flags |= LOCANO_FLAG_TENSOR_EVENTS_RECEIVED;
    if (g_state.load() == static_cast<int32_t>(LocanoProbeState::Failed)) {
        flags |= LOCANO_FLAG_INIT_FAILED;
    }
    out->flags = flags;
    out->last_error_component = c.last_error_component.load();
    out->last_error_operation_id = c.last_error_operation.load();
    out->pid = static_cast<uint32_t>(GetCurrentProcessId());
    out->uptime_ms = probe_uptime_ms();
    out->last_win32_error = c.last_win32_error.load();
    out->init_attempts = c.init_attempts.load();
    out->init_failures = c.init_failures.load();
    out->original_dll_load_failures = c.original_dll_load_failures.load();
    out->exports_resolved = c.exports_resolved.load();
    out->exports_missing = c.exports_missing.load();
    out->required_exports_total = 2;
    out->optional_exports_total = 9;
    out->ipc_connection_attempts = c.ipc_connection_attempts.load();
    out->ipc_connections_accepted = c.ipc_connections_accepted.load();
    out->ipc_disconnects = c.ipc_disconnects.load();
    out->ipc_handshake_failures = c.ipc_handshake_failures.load();
    out->ipc_handshakes_completed = c.ipc_handshakes_completed.load();
    out->ipc_server_errors = c.ipc_server_errors.load();
    out->ipc_start_failures = c.ipc_start_failures.load();
    out->ipc_messages_sent = c.ipc_messages_sent.load();
    out->ipc_messages_received = c.ipc_messages_received.load();
    out->ipc_read_failures = c.ipc_read_failures.load();
    out->ipc_write_failures = c.ipc_write_failures.load();
    out->ipc_invalid_messages = c.ipc_invalid_messages.load();
    out->ipc_bytes_sent = c.ipc_bytes_sent.load();
    out->ipc_bytes_received = c.ipc_bytes_received.load();
    out->interception_export_calls = c.interception_export_calls.load();
    out->interception_tensor_get_calls = c.interception_tensor_get_calls.load();
    out->interception_callback_ask_calls = c.interception_callback_ask_calls.load();
    out->interception_callback_exec_calls = c.interception_callback_exec_calls.load();
    out->tensor_events_generated = c.tensor_events_generated.load();
    out->tensor_events_sent = c.tensor_events_sent.load();
    out->tensor_events_dropped = c.tensor_events_dropped.load();
    out->tensor_capture_failures = c.tensor_capture_failures.load();
    out->pending_events = static_cast<uint64_t>(tensor_capture_pending());

    log_get_path(out->log_path, sizeof(out->log_path));
    copy_identity(out->proxy_path, out->proxy_sha256, out->original_path,
                  out->original_sha256, out->original_version);
    _snprintf_s(out->build_version, sizeof(out->build_version), _TRUNCATE, "%s",
                LOCANO_PROBE_BUILD_VERSION);
    _snprintf_s(out->build_commit, sizeof(out->build_commit), _TRUNCATE, "%s",
                LOCANO_PROBE_SOURCE_COMMIT);
    probe_copy_last_error_strings(out->last_error_operation, out->last_error_message);
    return 1;
}
