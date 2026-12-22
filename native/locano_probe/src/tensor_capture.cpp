// tensor_capture.cpp - Capture configuration, filtering, rate limiting and
// bounded event queue for locano_probe.

#include <windows.h>
#include <string.h>
#include <string>
#include <vector>
#include <mutex>
#include <queue>
#include <atomic>
#include <chrono>

#include "locano_probe_internal.h"

// ---------------------------------------------------------------------------
// Capture state
// ---------------------------------------------------------------------------

static std::atomic<bool>    g_capture_enabled{false};
static std::atomic<int32_t> g_tensors_captured{0};
static std::atomic<int32_t> g_events_dropped{0};
static std::atomic<int64_t> g_next_tensor_id{0};

static std::atomic<int32_t> g_max_pending_events{1000};
static std::atomic<int32_t> g_max_tensor_bytes{4096};
static std::atomic<int32_t> g_max_tensors_per_second{0};
static std::atomic<int64_t> g_last_capture_time_us{0};

static std::atomic<int32_t> g_capture_cpu{1};
static std::atomic<int32_t> g_capture_cuda{1};

// Filters are written from the IPC thread and read from the compute thread.
// A small spin lock keeps them consistent without blocking for long.
static std::mutex g_filter_mutex;
static char g_name_filter[256] = {0};
static char g_op_filter[256] = {0};

static std::mutex g_queue_mutex;
static std::queue<LocanoTensorEvent> g_event_queue;

// ---------------------------------------------------------------------------
// Filter helpers
// ---------------------------------------------------------------------------

static bool name_matches_filter(const char* name) {
    std::string filter;
    {
        std::lock_guard<std::mutex> lock(g_filter_mutex);
        filter.assign(g_name_filter);
    }
    if (filter.empty()) return true;

    const std::string name_str(name ? name : "");
    size_t start = 0;
    while (start < filter.size()) {
        size_t end = filter.find(',', start);
        if (end == std::string::npos) end = filter.size();
        const std::string token = filter.substr(start, end - start);
        if (!token.empty() && name_str.find(token) != std::string::npos) {
            return true;
        }
        start = end + 1;
    }
    return false;
}

static bool op_matches_filter(int32_t op) {
    std::string filter;
    {
        std::lock_guard<std::mutex> lock(g_filter_mutex);
        filter.assign(g_op_filter);
    }
    if (filter.empty()) return true;

    size_t start = 0;
    while (start < filter.size()) {
        size_t end = filter.find(',', start);
        if (end == std::string::npos) end = filter.size();
        const std::string token = filter.substr(start, end - start);
        if (!token.empty()) {
            try {
                if (std::stoi(token) == op) return true;
            } catch (...) {
            }
        }
        start = end + 1;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

void tensor_capture_set_config(const LocanoCaptureConfig* config) {
    if (!config) return;

    g_capture_enabled.store(config->enabled != 0);
    g_max_tensors_per_second.store(config->max_tensors_per_second);
    g_max_tensor_bytes.store(config->max_tensor_bytes);
    g_max_pending_events.store(config->max_pending_events);
    g_capture_cpu.store(config->capture_cpu);
    g_capture_cuda.store(config->capture_cuda);

    {
        std::lock_guard<std::mutex> lock(g_filter_mutex);
        strncpy_s(g_name_filter, sizeof(g_name_filter), config->name_filter, _TRUNCATE);
        strncpy_s(g_op_filter, sizeof(g_op_filter), config->op_filter, _TRUNCATE);
    }

    if (!config->enabled) {
        std::lock_guard<std::mutex> lock(g_queue_mutex);
        while (!g_event_queue.empty()) g_event_queue.pop();
    }
}

void tensor_capture_get_status(int32_t* tensors_captured, int32_t* events_dropped) {
    if (tensors_captured) *tensors_captured = g_tensors_captured.load();
    if (events_dropped)   *events_dropped   = g_events_dropped.load();
}

// ---------------------------------------------------------------------------
// Record a captured tensor event
// ---------------------------------------------------------------------------

void tensor_capture_record(const char* tensor_name, int32_t op, int64_t nelements,
                           int32_t type, const char* backend, int32_t layer_index) {
    if (!g_capture_enabled.load()) return;
    if (!name_matches_filter(tensor_name)) return;
    if (!op_matches_filter(op)) return;

    // Rate limiting (0 = unlimited)
    const int32_t max_per_second = g_max_tensors_per_second.load();
    if (max_per_second > 0) {
        const int64_t now = orig_ggml_time_us ? orig_ggml_time_us() : 0;
        const int64_t last = g_last_capture_time_us.load();
        const int64_t min_interval = 1000000LL / max_per_second;
        if (now - last < min_interval) {
            g_events_dropped.fetch_add(1);
            return;
        }
        g_last_capture_time_us.store(now);
    }

    LocanoTensorEvent event;
    memset(&event, 0, sizeof(event));
    event.version = LOCANO_PROBE_PROTOCOL_VERSION;
    event.timestamp_us = orig_ggml_time_us ? orig_ggml_time_us() : 0;
    event.tensor_id = g_next_tensor_id.fetch_add(1);
    event.op = op;
    event.type = type;
    event.ndim = 0; // tensor metadata is read heuristically; dims not populated yet
    event.nelements = nelements;
    strncpy_s(event.name, sizeof(event.name), tensor_name ? tensor_name : "unknown", _TRUNCATE);
    strncpy_s(event.backend, sizeof(event.backend), backend ? backend : "unknown", _TRUNCATE);
    event.layer_index = layer_index;
    event.capture_size = 0;

    // Bounded queue: drop the oldest event when full.
    LocanoTensorEvent to_send;
    bool have_event = false;
    {
        std::lock_guard<std::mutex> lock(g_queue_mutex);
        const int32_t max_pending = g_max_pending_events.load();
        if (max_pending > 0 && static_cast<int32_t>(g_event_queue.size()) >= max_pending) {
            g_event_queue.pop();
            g_events_dropped.fetch_add(1);
        }
        g_event_queue.push(event);
        if (ipc_is_connected()) {
            to_send = g_event_queue.front();
            g_event_queue.pop();
            have_event = true;
        }
    }

    g_tensors_captured.fetch_add(1);

    // Send outside the lock: pipe writes may block briefly.
    if (have_event) {
        ipc_send_tensor_event(to_send);
    }
}
