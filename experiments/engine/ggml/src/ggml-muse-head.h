#pragma once

#include "ggml-backend.h"

// Private to the Muse context and its synchronous CPU projection. No global
// stream, model pointer, or cross-request ownership in the thread pool.
struct ggml_muse_head {
    ggml_backend_t device;
    struct ggml_cgraph * graph;
    struct ggml_tensor * input;
    struct ggml_tensor * output;
    bool active;
};

// The normal MUL_MAT precision and hint occupy the first two words.
#define GGML_MUSE_SPLIT_TAG 0x4d534531
