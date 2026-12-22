// ggml_abi.h - exact ABI snapshot of the GGML structs used by the probe.
//
// Source: llama.cpp commit a67758a88d22396fb8b392224b348794d904892d
//         ggml/include/ggml.h, ggml/include/ggml-backend.h
//
// This file vendors ONLY the layout/signature facts the proxy needs. It does
// not include or modify upstream llama.cpp sources and does not require
// rebuilding llama.cpp. The static_asserts below fail at compile time if the
// layout ever drifts from the snapshot.

#ifndef LOCANO_PROBE_GGML_ABI_H
#define LOCANO_PROBE_GGML_ABI_H

#include <cstdint>
#include <cstddef>

namespace locano_ggml_abi {

constexpr int GGML_MAX_DIMS      = 4;
constexpr int GGML_MAX_SRC       = 10;
constexpr int GGML_MAX_OP_PARAMS = 64;
constexpr int GGML_MAX_NAME      = 64;

// enum ggml_type: int32_t in the C ABI.
enum GgmlType : int32_t {
    GGML_TYPE_F32 = 0,
    GGML_TYPE_F16 = 1,
    GGML_TYPE_Q4_0 = 2,
    GGML_TYPE_Q4_1 = 3,
    GGML_TYPE_Q5_0 = 6,
    GGML_TYPE_Q5_1 = 7,
    GGML_TYPE_Q8_0 = 8,
    GGML_TYPE_Q8_1 = 9,
    GGML_TYPE_Q2_K = 10,
    GGML_TYPE_Q3_K = 11,
    GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q5_K = 13,
    GGML_TYPE_Q6_K = 14,
    GGML_TYPE_Q8_K = 15,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ1_S = 19,
    GGML_TYPE_IQ4_NL = 20,
    GGML_TYPE_IQ3_S = 21,
    GGML_TYPE_IQ2_S = 22,
    GGML_TYPE_IQ4_XS = 23,
    GGML_TYPE_I8 = 24,
    GGML_TYPE_I16 = 25,
    GGML_TYPE_I32 = 26,
    GGML_TYPE_I64 = 27,
    GGML_TYPE_F64 = 28,
    GGML_TYPE_IQ1_M = 29,
    GGML_TYPE_BF16 = 30,
    GGML_TYPE_TQ1_0 = 34,
    GGML_TYPE_TQ2_0 = 35,
    GGML_TYPE_MXFP4 = 39,
    GGML_TYPE_NVFP4 = 40,
    GGML_TYPE_Q1_0 = 41,
    GGML_TYPE_Q2_0 = 42,
    GGML_TYPE_F8_E4M3 = 43,
    GGML_TYPE_PTQ1_0 = 143,
};

// Layout of struct ggml_tensor (ggml.h, commit a67758a88).
struct ggml_tensor {
    int32_t               type;
    void*                 buffer;
    int64_t               ne[GGML_MAX_DIMS];
    size_t                nb[GGML_MAX_DIMS];
    int32_t               op;
    int32_t               op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    int32_t               flags;
    struct ggml_tensor*   src[GGML_MAX_SRC];
    struct ggml_tensor*   view_src;
    size_t                view_offs;
    void*                 data;
    char                  name[GGML_MAX_NAME];
    void*                 extra;
    char                  padding[8];
};

static_assert(sizeof(void*) == 8, "locano_probe supports x64 only");
static_assert(sizeof(ggml_tensor) == 336, "ggml_tensor size changed from ABI snapshot");
static_assert(offsetof(ggml_tensor, type) == 0, "ggml_tensor.type offset mismatch");
static_assert(offsetof(ggml_tensor, buffer) == 8, "ggml_tensor.buffer offset mismatch");
static_assert(offsetof(ggml_tensor, ne) == 16, "ggml_tensor.ne offset mismatch");
static_assert(offsetof(ggml_tensor, nb) == 48, "ggml_tensor.nb offset mismatch");
static_assert(offsetof(ggml_tensor, op) == 80, "ggml_tensor.op offset mismatch");
static_assert(offsetof(ggml_tensor, op_params) == 84, "ggml_tensor.op_params offset mismatch");
static_assert(offsetof(ggml_tensor, flags) == 148, "ggml_tensor.flags offset mismatch");
static_assert(offsetof(ggml_tensor, src) == 152, "ggml_tensor.src offset mismatch");
static_assert(offsetof(ggml_tensor, view_src) == 232, "ggml_tensor.view_src offset mismatch");
static_assert(offsetof(ggml_tensor, view_offs) == 240, "ggml_tensor.view_offs offset mismatch");
static_assert(offsetof(ggml_tensor, data) == 248, "ggml_tensor.data offset mismatch");
static_assert(offsetof(ggml_tensor, name) == 256, "ggml_tensor.name offset mismatch");
static_assert(offsetof(ggml_tensor, extra) == 320, "ggml_tensor.extra offset mismatch");

} // namespace locano_ggml_abi

#endif // LOCANO_PROBE_GGML_ABI_H
