#pragma once
#include "common.cuh"
bool ggml_cuda_prism_q4_decode_supported(const ggml_tensor * dst);
void ggml_cuda_prism_q4_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
