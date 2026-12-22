// ggml_interceptor.cpp - Manually intercepted ggml-base exports
//
// 1. ggml_backend_sched_set_eval_callback (ordinal 148):
//    Installs a per-scheduler wrapper callback that chains the original
//    callback and observes real scheduler eval callbacks. The tensor layout
//    comes from ggml_abi.h (exact snapshot of llama.cpp a67758a88).
// 2. ggml_backend_tensor_get (ordinal 160):
//    Calls the original implementation and optionally records a bounded
//    tensor snapshot from the host destination buffer provided by the caller.
//
// Notes:
//   * Tensor payloads captured from the eval callback are fetched through the
//     original ggml_backend_tensor_get export, so both host and device
//     tensors can be copied safely (device->host copy). Payload capture is
//     bounded by the client's max_tensor_bytes and only runs when the client
//     has enabled capture; otherwise the wrapper only answers scheduler
//     ask-phase queries without forcing per-node synchronization.
//   * All exceptions are contained; the original ABI behavior is preserved.

#include <windows.h>
#include <cstring>
#include <cstdio>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "locano_probe_internal.h"

namespace {

struct CallbackEntry {
    void* sched = nullptr;
    GGML_BACKEND_EVAL_CALLBACK original_cb = nullptr;
    void* original_user_data = nullptr;
};

std::mutex g_entries_mutex;
// Entry pointers are stable (unique_ptr heap objects) for the process lifetime:
// the original scheduler may still hold our wrapper pointer until a new
// callback is set or the scheduler is destroyed.
std::unordered_map<void*, std::unique_ptr<CallbackEntry>> g_entries;
constexpr size_t kMaxSchedulerEntries = 1024;

std::atomic<bool> g_logged_first_callback{false};
std::atomic<bool> g_logged_tensor_get_path{false};
std::atomic<bool> g_logged_missing_forwarder{false};

void copy_bounded(char* dst, size_t cap, const char* src) {
    if (!dst || cap == 0) return;
    if (!src) src = "";
    _snprintf_s(dst, cap, _TRUNCATE, "%s", src);
    dst[cap - 1] = '\0';
}

void copy_tensor_name(const ggml_tensor* t, char* dst, size_t cap) {
    if (!dst || cap == 0) return;
    dst[0] = '\0';
    if (!t) return;
    size_t n = 0;
    while (n < locano_ggml_abi::GGML_MAX_NAME && n + 1 < cap && t->name[n] != '\0') {
        dst[n] = t->name[n];
        ++n;
    }
    dst[n] = '\0';
}

int32_t parse_layer_index(const char* name) {
    if (!name) return -1;
    const char* p = std::strstr(name, "blk.");
    if (!p) return -1;
    p += 4;
    if (*p < '0' || *p > '9') return -1;
    int64_t value = 0;
    while (*p >= '0' && *p <= '9') {
        value = value * 10 + (*p - '0');
        if (value > 100000) return -1;
        ++p;
    }
    return static_cast<int32_t>(value);
}

void build_meta(void* sched, ggml_tensor* t, LocanoTensorMeta* meta) {
    std::memset(meta, 0, sizeof(*meta));
    copy_tensor_name(t, meta->name, sizeof(meta->name));
    meta->op = t ? t->op : -1;
    meta->type = t ? t->type : static_cast<int32_t>(LocanoTensorType::Unknown);
    meta->layer_index = parse_layer_index(meta->name);

    int32_t ndim = 0;
    int64_t nelements = 1;
    bool nelements_known = t != nullptr;
    if (t) {
        for (int i = 0; i < locano_ggml_abi::GGML_MAX_DIMS; ++i) {
            if (t->ne[i] > 0) {
                ++ndim;
                meta->dims[i] = t->ne[i];
                if (nelements > INT64_MAX / t->ne[i]) {
                    nelements_known = false;
                } else {
                    nelements *= t->ne[i];
                }
            } else {
                meta->dims[i] = 0;
            }
        }
        if (!nelements_known) nelements = 0;
        if (orig_ggml_nelements) {
            const int64_t n = orig_ggml_nelements(t);
            if (n >= 0) nelements = n;
        }
        meta->nelements = nelements;

        int64_t nbytes = 0;
        if (orig_ggml_nbytes) {
            const size_t nb = orig_ggml_nbytes(t);
            nbytes = static_cast<int64_t>(nb);
        } else if (ndim > 0) {
            const size_t last = static_cast<size_t>(ndim - 1);
            const uint64_t nb = static_cast<uint64_t>(t->nb[last]) * static_cast<uint64_t>(t->ne[last]);
            nbytes = nb > static_cast<uint64_t>(INT64_MAX) ? 0 : static_cast<int64_t>(nb);
        }
        meta->nbytes = nbytes;
    }
    meta->ndim = ndim;

    const char* backend_name = nullptr;
    if (sched && orig_ggml_backend_sched_get_tensor_backend && orig_ggml_backend_name) {
        void* backend = orig_ggml_backend_sched_get_tensor_backend(sched, t);
        if (backend) backend_name = orig_ggml_backend_name(backend);
    }
    if ((!backend_name || !*backend_name) && t && t->buffer &&
        orig_ggml_backend_buffer_is_host) {
        backend_name = orig_ggml_backend_buffer_is_host(t->buffer) ? "CPU" : "device";
    }
    copy_bounded(meta->backend, sizeof(meta->backend), backend_name ? backend_name : "unknown");
}

CallbackEntry* register_entry(void* sched, GGML_BACKEND_EVAL_CALLBACK callback, void* user_data) {
    std::lock_guard<std::mutex> lock(g_entries_mutex);
    auto it = g_entries.find(sched);
    if (it != g_entries.end()) {
        it->second->original_cb = callback;
        it->second->original_user_data = user_data;
        return it->second.get();
    }
    if (g_entries.size() >= kMaxSchedulerEntries) return nullptr;
    auto entry = std::make_unique<CallbackEntry>();
    entry->sched = sched;
    entry->original_cb = callback;
    entry->original_user_data = user_data;
    CallbackEntry* raw = entry.get();
    g_entries.emplace(sched, std::move(entry));
    probe_counters().scheduler_instances_tracked.fetch_add(1);
    return raw;
}

bool locano_eval_callback(ggml_tensor* t, bool ask, void* user_data) {
    // Default ABI-preserving result: do not request observation on ask; do not
    // cancel graph execution on the exec phase when no original callback exists.
    bool result = ask ? false : true;
    CallbackEntry* entry = static_cast<CallbackEntry*>(user_data);
    GGML_BACKEND_EVAL_CALLBACK original_cb = nullptr;
    void* original_ud = nullptr;
    void* sched = nullptr;
    try {
        if (entry) {
            std::lock_guard<std::mutex> lock(g_entries_mutex);
            original_cb = entry->original_cb;
            original_ud = entry->original_user_data;
            sched = entry->sched;
        }
        if (original_cb) {
            try {
                result = original_cb(t, ask, original_ud);
            } catch (...) {
                probe_counters().tensor_capture_failures.fetch_add(1);
                LOG_ERROR(LogComponent::Interceptor, ProbeOperation::None, ERROR_GEN_FAILURE,
                          "original eval callback threw on %s phase; preserving safe default",
                          ask ? "ask" : "exec");
                result = ask ? false : true;
            }
        }
        if (!probe_is_ready()) return result;
        probe_mark_interception_observed();
        if (!t) return result;

        LocanoTensorMeta meta;
        build_meta(sched, t, &meta);

        if (ask) {
            probe_counters().interception_callback_ask_calls.fetch_add(1);
            // Ask phase: request per-node observation only when capture is
            // enabled and this tensor matches the client's filter/backends.
            if (tensor_capture_wants(meta)) {
                probe_counters().callback_ask_true.fetch_add(1);
                probe_counters().capture_candidates.fetch_add(1);
                if (!g_logged_first_callback.exchange(true)) {
                    LOG_INFO(LogComponent::Interceptor, ProbeOperation::None,
                             "first real scheduler eval callback observed (tensor=%s op=%d type=%d backend=%s)",
                             meta.name, meta.op, meta.type, meta.backend);
                }
                return true;
            }
            probe_counters().callback_ask_false.fetch_add(1);
            probe_counters().capture_filter_rejections.fetch_add(1);
            return result;
        }

        // Exec phase: tensor compute is complete and synchronized by scheduler.
        probe_counters().interception_callback_exec_calls.fetch_add(1);
        probe_counters().callback_exec_calls.fetch_add(1);

        LocanoTensorEvent event;
        int32_t copy_size = 0;
        if (tensor_capture_prepare(meta, &event, &copy_size)) {
            if (copy_size > 0) {
                if (orig_ggml_backend_tensor_get && t->data &&
                    (t->buffer || (t->view_src && t->view_src->buffer))) {
                    const size_t bounded = static_cast<size_t>(copy_size) >
                                           sizeof(event.capture_data)
                                               ? sizeof(event.capture_data)
                                               : static_cast<size_t>(copy_size);
                    orig_ggml_backend_tensor_get(t, event.capture_data, 0, bounded);
                    event.capture_size = static_cast<int32_t>(bounded);
                    probe_counters().tensor_get_successes.fetch_add(1);
                } else {
                    probe_counters().tensor_capture_failures.fetch_add(1);
                    probe_counters().tensor_get_failures.fetch_add(1);
                    LOG_DEBUG(LogComponent::TensorCapture, ProbeOperation::None,
                              "payload capture skipped for tensor=%s (data/buffer/orig tensor_get unavailable)",
                              meta.name);
                }
            }
            tensor_capture_commit(event);
            probe_counters().events_enqueued.fetch_add(1);
        }
        // tensor_capture_prepare returning false means capture is disabled or
        // the tensor was filtered/rate-limited - not a failure.
        return result;
    } catch (...) {
        probe_counters().tensor_capture_failures.fetch_add(1);
        LOG_ERROR(LogComponent::Interceptor, ProbeOperation::None, ERROR_GEN_FAILURE,
                  "exception in eval callback wrapper; returning default result");
        return ask ? false : true;
    }
}

} // namespace

void interception_init_once() {
    // Entries are created lazily by the intercepted setter. Nothing dynamic is
    // constructed from DllMain.
}

void interception_mark_stopped() {
    // The wrapper stays installed in live schedulers so graph execution keeps
    // working; probe_is_ready() becomes false and capture is disabled.
}

// ---------------------------------------------------------------------------
// Intercepted: ggml_backend_sched_set_eval_callback (ordinal 148)
// ---------------------------------------------------------------------------

extern "C" __declspec(dllexport) void __cdecl ggml_backend_sched_set_eval_callback(
    void* sched, GGML_BACKEND_EVAL_CALLBACK callback, void* user_data) {
    try {
        const bool ready = probe_ensure_initialized();
        probe_counters().interception_export_calls.fetch_add(1);
        probe_counters().scheduler_setter_calls.fetch_add(1);
        if (!orig_ggml_backend_sched_set_eval_callback) {
            if (!g_logged_missing_forwarder.exchange(true)) {
                probe_set_last_error(LogComponent::Interceptor, ProbeOperation::ResolveExport,
                                     ERROR_PROC_NOT_FOUND,
                                     "ggml_backend_sched_set_eval_callback cannot be forwarded: original export unresolved");
            }
            return;
        }
        if (!ready) {
            // Initialization failed or probe was stopped: preserve llama.cpp
            // behavior exactly by forwarding the caller's callback directly.
            orig_ggml_backend_sched_set_eval_callback(sched, callback, user_data);
            return;
        }
        CallbackEntry* entry = register_entry(sched, callback, user_data);
        if (!entry) {
            probe_counters().tensor_capture_failures.fetch_add(1);
            LOG_ERROR(LogComponent::Interceptor, ProbeOperation::None, ERROR_NOT_ENOUGH_MEMORY,
                      "scheduler callback table full; forwarding %s callback without observation",
                      "unwrapped");
            orig_ggml_backend_sched_set_eval_callback(sched, callback, user_data);
            return;
        }
        probe_counters().scheduler_wrappers_installed.fetch_add(1);
        orig_ggml_backend_sched_set_eval_callback(sched, locano_eval_callback, entry);
        LOG_DEBUG(LogComponent::Interceptor, ProbeOperation::None,
                  "installed scheduler eval callback wrapper (sched=%p had_original_callback=%d)",
                  sched, callback ? 1 : 0);
    } catch (...) {
        probe_counters().tensor_capture_failures.fetch_add(1);
        LOG_ERROR(LogComponent::Interceptor, ProbeOperation::None, ERROR_GEN_FAILURE,
                  "exception in ggml_backend_sched_set_eval_callback wrapper");
    }
}

// ---------------------------------------------------------------------------
// Intercepted: ggml_backend_tensor_get (ordinal 160)
// ---------------------------------------------------------------------------

extern "C" __declspec(dllexport) void __cdecl ggml_backend_tensor_get(
    const ggml_tensor* tensor, void* data, size_t offset, size_t size) {
    try {
        const bool ready = probe_ensure_initialized();
        probe_counters().interception_export_calls.fetch_add(1);
        if (!orig_ggml_backend_tensor_get) {
            if (!g_logged_missing_forwarder.exchange(true)) {
                probe_set_last_error(LogComponent::Interceptor, ProbeOperation::ResolveExport,
                                     ERROR_PROC_NOT_FOUND,
                                     "ggml_backend_tensor_get cannot be forwarded: original export unresolved");
            }
            return;
        }

        // Preserve original behavior unconditionally first.
        orig_ggml_backend_tensor_get(tensor, data, offset, size);

        if (!ready) return;
        probe_counters().interception_tensor_get_calls.fetch_add(1);
        probe_counters().tensor_get_calls.fetch_add(1);
        probe_mark_interception_observed();

        if (!g_logged_tensor_get_path.exchange(true)) {
            char name[128];
            copy_tensor_name(tensor, name, sizeof(name));
            LOG_DEBUG(LogComponent::Interceptor, ProbeOperation::None,
                      "first real ggml_backend_tensor_get call observed (tensor=%s offset=%zu size=%zu)",
                      name, offset, size);
        }

        if (!tensor || !data || size == 0) return;

        LocanoTensorMeta meta;
        build_meta(nullptr, const_cast<ggml_tensor*>(tensor), &meta);
        // The host destination buffer holds exactly `size` valid bytes.
        if (meta.nbytes <= 0 || static_cast<size_t>(meta.nbytes) > size) {
            meta.nbytes = static_cast<int64_t>(size);
        }

        LocanoTensorEvent event;
        int32_t copy_size = 0;
        if (tensor_capture_prepare(meta, &event, &copy_size)) {
            if (copy_size > 0) {
                size_t bounded = static_cast<size_t>(copy_size);
                if (bounded > sizeof(event.capture_data)) bounded = sizeof(event.capture_data);
                if (bounded > size) bounded = size;
                std::memcpy(event.capture_data, data, bounded);
                event.capture_size = static_cast<int32_t>(bounded);
            }
            tensor_capture_commit(event);
        }
    } catch (...) {
        probe_counters().tensor_capture_failures.fetch_add(1);
        LOG_ERROR(LogComponent::Interceptor, ProbeOperation::None, ERROR_GEN_FAILURE,
                  "exception in ggml_backend_tensor_get wrapper");
    }
}
