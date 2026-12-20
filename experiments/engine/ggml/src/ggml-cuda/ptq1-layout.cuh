#pragma once
#include "common.cuh"

// Raw ternary digits are unsigned; Q8 activation bytes are signed.
static __device__ __forceinline__ int ggml_cuda_dp4a_us(const unsigned int a, const int b, int c) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(c) : "r"(a), "r"(b), "r"(c));
    return c;
#else
    const uint8_t * a8 = (const uint8_t *) &a;
    const int8_t  * b8 = (const int8_t *)  &b;
    return c + (int) a8[0]*b8[0] + (int) a8[1]*b8[1] + (int) a8[2]*b8[2] + (int) a8[3]*b8[3];
#endif
}

#define GGML_CUDA_PTQ1_Q8_GROUP_KB     32
#define GGML_CUDA_PTQ1_Q8_WORDS_PER_KB 36
#define GGML_CUDA_PTQ1_Q8_GROUP_WORDS  (GGML_CUDA_PTQ1_Q8_GROUP_KB * GGML_CUDA_PTQ1_Q8_WORDS_PER_KB)
#define GGML_CUDA_PTQ1_K_PAD           (GGML_CUDA_PTQ1_Q8_GROUP_KB * QK_PTQ1_0)

// Word offset (within one activation column) of word w (0..7 = qs words, 8 = ds) of block_q8_1 ib.
static constexpr __host__ __device__ int ggml_cuda_ptq1_q8_word(int ib, int w) {
    const int kb   = ib >> 2;
    const int sub  = ib & 3;
    const int g    = kb >> 5;
    const int lane = kb & 31;
    const int ww   = w < 8 ? sub * 8 + w : 32 + sub;
    return g * GGML_CUDA_PTQ1_Q8_GROUP_WORDS + ww * GGML_CUDA_PTQ1_Q8_GROUP_KB + lane;
}

static inline bool ggml_cuda_batch_invariant() {
    static const bool enabled = getenv("GGML_CUDA_BATCH_INVARIANT") != nullptr;
    return enabled;
}
