// tensor_capture.cpp - Capture configuration, filtering, rate limiting and
// bounded event queue for locano_probe.

#include <windows.h>
#include <cstring>
#include <cstdio>
#include <string>
#include <vector>
#include <deque>
#include <mutex>
#include <atomic>
#include <algorithm>

#include "locano_probe_internal.h"

namespace {

struct CaptureState {
    std::mutex mutex;
    bool enabled = false;
    int32_t max_tensors_per_second = 0;
    int32_t max_tensor_bytes = LOCANO_PROBE_MAX_CAPTURE_BYTES;
    int32_t max_pending_events = 1000;
    int32_t capture_cpu = 1;
    int32_t capture_cuda = 1;
    std::string name_filter;
    std::vector<int32_t> op_filter_values;
    std::string op_filter_text;
    int64_t last_capture_time_us = 0;
};

CaptureState& capture_state() {
    static CaptureState state;
    return state;
}

std::mutex g_queue_mutex;
std::deque<LocanoTensorEvent> g_event_queue;
std::atomic<int64_t> g_next_tensor_id{1};

int64_t monotonic_us() {
    if (orig_ggml_time_us) {
        const int64_t v = orig_ggml_time_us();
        if (v >= 0) return v;
    }
    static const int64_t start = []() -> int64_t {
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        return f.QuadPart > 0 ? f.QuadPart : 1;
    }();
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    return static_cast<int64_t>((now.QuadPart * 1000000LL) / start);
}

std::string trim_token(const char* begin, const char* end) {
    while (begin < end && (*begin == ' ' || *begin == '\t')) ++begin;
    while (end > begin && (end[-1] == ' ' || end[-1] == '\t')) --end;
    return std::string(begin, static_cast<size_t>(end - begin));
}

bool name_matches(const std::string& filter, const char* tensor_name) {
    if (filter.empty()) return true;
    const std::string name(tensor_name ? tensor_name : "");
    size_t start = 0;
    while (start <= filter.size()) {
        size_t end = filter.find(',', start);
        if (end == std::string::npos) end = filter.size();
        std::string token = trim_token(filter.data() + start, filter.data() + end);
        if (!token.empty() && name.find(token) != std::string::npos) return true;
        if (end == filter.size()) break;
        start = end + 1;
    }
    return false;
}

bool backend_is_accelerator(const char* backend) {
    if (!backend || !*backend) return false;
    if (_stricmp(backend, "CPU") == 0) return false;
    if (_stricmp(backend, "host") == 0) return false;
    if (_strnicmp(backend, "CPU", 3) == 0) return false;
    return true;
}

bool backend_allowed_locked(const CaptureState& st, const char* backend) {
    return backend_is_accelerator(backend) ? (st.capture_cuda != 0) : (st.capture_cpu != 0);
}

bool meta_matches_locked(const CaptureState& st, const LocanoTensorMeta& meta) {
    if (!backend_allowed_locked(st, meta.backend)) return false;
    if (!name_matches(st.name_filter, meta.name)) return false;
    if (!st.op_filter_values.empty()) {
        if (std::find(st.op_filter_values.begin(), st.op_filter_values.end(), meta.op) ==
            st.op_filter_values.end()) {
            return false;
        }
    }
    return true;
}

void copy_string_field(char* dst, size_t cap, const char* src) {
    if (!dst || cap == 0) return;
    if (!src) src = "";
    _snprintf_s(dst, cap, _TRUNCATE, "%s", src);
    dst[cap - 1] = '\0';
}

} // namespace

bool tensor_capture_set_config(const LocanoCaptureConfig* config, const char** reason) {
    const char* validation_reason = nullptr;
    if (!locano_validate_capture_config(config, &validation_reason)) {
        if (reason) *reason = validation_reason;
        probe_set_last_error(LogComponent::TensorCapture, ProbeOperation::InvalidConfig, ERROR_INVALID_PARAMETER,
                             "rejected capture config: %s", validation_reason ? validation_reason : "invalid");
        return false;
    }

    probe_counters().capture_config_received.fetch_add(1);

    // Parse op filter tokens (validated above, so this cannot fail).
    std::vector<int32_t> ops;
    const char* filter = config->op_filter;
    if (filter[0] != '\0') {
        const char* p = filter;
        while (*p) {
            const char* comma = std::strchr(p, ',');
            const char* end = comma ? comma : p + std::strlen(p);
            int32_t value = 0;
            if (locano_parse_filter_token(p, end, &value)) ops.push_back(value);
            if (!comma) break;
            p = comma + 1;
        }
    }

    CaptureState& st = capture_state();
    bool disabled = false;
    {
        std::lock_guard<std::mutex> lock(st.mutex);
        st.enabled = config->enabled != 0;
        probe_counters().capture_config_enabled.fetch_add(st.enabled ? 1 : 0);
        st.max_tensors_per_second = config->max_tensors_per_second;
        st.max_tensor_bytes = config->max_tensor_bytes;
        st.max_pending_events = config->max_pending_events;
        st.capture_cpu = config->capture_cpu;
        st.capture_cuda = config->capture_cuda;
        st.name_filter.assign(config->name_filter);
        st.op_filter_text.assign(config->op_filter);
        st.op_filter_values = std::move(ops);
        st.last_capture_time_us = 0;
        disabled = !st.enabled;
    }

    if (disabled) tensor_capture_clear_queue();
    LOG_INFO(LogComponent::TensorCapture, ProbeOperation::CaptureConfig,
             "capture config applied enabled=%d max_tensors_per_second=%d max_tensor_bytes=%d "
             "max_pending_events=%d capture_cpu=%d capture_cuda=%d name_filter_len=%zu op_filter_len=%zu",
             config->enabled, config->max_tensors_per_second, config->max_tensor_bytes,
             config->max_pending_events, config->capture_cpu, config->capture_cuda,
             std::strlen(config->name_filter), std::strlen(config->op_filter));
    if (reason) *reason = nullptr;
    return true;
}

void tensor_capture_clear_config() {
    CaptureState& st = capture_state();
    {
        std::lock_guard<std::mutex> lock(st.mutex);
        st.enabled = false;
    }
    tensor_capture_clear_queue();
}

void tensor_capture_get_status(int32_t* tensors_captured, int32_t* events_dropped) {
    const uint64_t generated = probe_counters().tensor_events_generated.load();
    const uint64_t dropped = probe_counters().tensor_events_dropped.load();
    if (tensors_captured) {
        *tensors_captured = generated > 0x7FFFFFFFull ? 0x7FFFFFFF : static_cast<int32_t>(generated);
    }
    if (events_dropped) {
        *events_dropped = dropped > 0x7FFFFFFFull ? 0x7FFFFFFF : static_cast<int32_t>(dropped);
    }
}

void tensor_capture_fill_status(LocanoCaptureStatus* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    const uint64_t generated = probe_counters().tensor_events_generated.load();
    const uint64_t dropped = probe_counters().tensor_events_dropped.load();
    out->tensors_captured = generated > 0x7FFFFFFFull ? 0x7FFFFFFF : static_cast<int32_t>(generated);
    out->events_dropped = dropped > 0x7FFFFFFFull ? 0x7FFFFFFF : static_cast<int32_t>(dropped);
    out->capture_enabled = tensor_capture_is_enabled() ? 1 : 0;
    out->pending_events = tensor_capture_pending();
    out->events_sent = probe_counters().tensor_events_sent.load();
    out->events_generated = generated;
}

bool tensor_capture_is_enabled() {
    CaptureState& st = capture_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.enabled;
}

bool tensor_capture_wants(const LocanoTensorMeta& meta) {
    CaptureState& st = capture_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    if (!st.enabled) return false;
    return meta_matches_locked(st, meta);
}

bool tensor_capture_prepare(const LocanoTensorMeta& meta, LocanoTensorEvent* out_event,
                            int32_t* copy_size) {
    if (!out_event) return false;
    if (copy_size) *copy_size = 0;

    const int64_t now = monotonic_us();
    int32_t max_bytes = 0;
    int32_t max_pending = 1000;

    CaptureState& st = capture_state();
    {
        std::lock_guard<std::mutex> lock(st.mutex);
        if (!st.enabled || !meta_matches_locked(st, meta)) return false;

        if (st.max_tensors_per_second > 0) {
            const int64_t interval = 1000000LL / st.max_tensors_per_second;
            if (st.last_capture_time_us != 0 && now >= st.last_capture_time_us &&
                now - st.last_capture_time_us < interval) {
                probe_counters().tensor_events_dropped.fetch_add(1);
                return false;
            }
            st.last_capture_time_us = now;
        }
        max_bytes = st.max_tensor_bytes;
        max_pending = st.max_pending_events;
    }
    (void)max_pending;

    std::memset(out_event, 0, sizeof(*out_event));
    out_event->version = LOCANO_PROBE_PROTOCOL_VERSION;
    out_event->timestamp_us = now;
    out_event->tensor_id = g_next_tensor_id.fetch_add(1);
    out_event->op = meta.op;
    out_event->type = meta.type;
    out_event->ndim = meta.ndim < 0 ? 0 : (meta.ndim > 8 ? 8 : meta.ndim);
    out_event->nelements = meta.nelements;
    for (int i = 0; i < 8; ++i) out_event->dims[i] = (i < 4) ? meta.dims[i] : 0;
    copy_string_field(out_event->name, sizeof(out_event->name), meta.name);
    copy_string_field(out_event->backend, sizeof(out_event->backend), meta.backend);
    out_event->layer_index = meta.layer_index;

    // Track CPU vs CUDA capture attempts based on backend classification.
    const bool is_cuda = backend_is_accelerator(meta.backend);
    if (is_cuda) {
        probe_counters().cuda_capture_attempts.fetch_add(1);
    } else {
        probe_counters().cpu_capture_attempts.fetch_add(1);
    }

    int64_t copy = 0;
    if (meta.nbytes > 0 && max_bytes > 0) {
        copy = std::min<int64_t>(meta.nbytes, max_bytes);
        copy = std::min<int64_t>(copy, static_cast<int64_t>(sizeof(out_event->capture_data)));
    } else if (meta.nbytes > 0 && max_bytes == 0) {
        // max_tensor_bytes == 0 means the client explicitly disabled payload capture
        // (metadata-only). Count as size rejection.
        probe_counters().capture_size_rejections.fetch_add(1);
    }
    out_event->capture_size = 0; // set by interceptor after payload fetch
    if (copy_size) *copy_size = static_cast<int32_t>(copy);

    probe_counters().tensor_events_generated.fetch_add(1);
    return true;
}

void tensor_capture_commit(const LocanoTensorEvent& event) {
    CaptureState& st = capture_state();
    bool overflow = false;
    int32_t max_pending = 1000;
    {
        std::lock_guard<std::mutex> lock(st.mutex);
        max_pending = st.max_pending_events;
    }
    if (max_pending < 1) max_pending = 1;

    {
        std::lock_guard<std::mutex> lock(g_queue_mutex);
        while (static_cast<int32_t>(g_event_queue.size()) >= max_pending) {
            g_event_queue.pop_front();
            probe_counters().tensor_events_dropped.fetch_add(1);
            overflow = true;
        }
        g_event_queue.push_back(event);
        // Count successful enqueue (CPU vs CUDA) based on backend.
        const bool is_cuda = backend_is_accelerator(event.backend);
        if (is_cuda) {
            probe_counters().cuda_capture_successes.fetch_add(1);
        } else {
            probe_counters().cpu_capture_successes.fetch_add(1);
        }
        probe_counters().events_enqueued.fetch_add(1);
    }
    (void)overflow;
    ipc_notify_events_available();
}

bool tensor_capture_pop_event(LocanoTensorEvent* out) {
    if (!out) return false;
    std::lock_guard<std::mutex> lock(g_queue_mutex);
    if (g_event_queue.empty()) return false;
    *out = g_event_queue.front();
    g_event_queue.pop_front();
    return true;
}

int32_t tensor_capture_pending() {
    std::lock_guard<std::mutex> lock(g_queue_mutex);
    const size_t n = g_event_queue.size();
    return n > 0x7FFFFFFFu ? 0x7FFFFFFF : static_cast<int32_t>(n);
}

void tensor_capture_clear_queue() {
    std::lock_guard<std::mutex> lock(g_queue_mutex);
    g_event_queue.clear();
}
