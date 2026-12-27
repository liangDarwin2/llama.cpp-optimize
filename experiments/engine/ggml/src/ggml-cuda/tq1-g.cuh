#pragma once

#include "common.cuh"
#include "convert.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <mma.h>
#endif

// Each half warp owns one contiguous 58-byte block. Lane j produces column
// 16*c+j for all sixteen gain groups, reusing the same three packed bytes.
struct tq1_g_lane {
    unsigned lo, hi, tail, gains;
    float a, b;
    int last;

    static __device__ __forceinline__ int digit(unsigned q, unsigned p) {
        return int(((q*p & 255u)*3u) >> 8) - 1;
    }

    __device__ __forceinline__ tq1_g_lane(const block_tq1_g & x, int j) {
        lo   = x.qs[j];
        hi   = x.qs[j + 16];
        tail = x.qs[j + 32];
        gains = x.g[0] | (unsigned(x.g[1]) << 8) | (unsigned(x.g[2]) << 16) | (unsigned(x.g[3]) << 24);
        a = exp2f((int(x.s[0])-128)*(1.0f/24.0f));
        b = exp2f((int(x.s[1])-128)*(1.0f/24.0f));
        last = digit(x.qh[j & 3], (0x1b090301u >> (8*(j >> 2))) & 255);
    }

    __device__ __forceinline__ int scaled_digit(int c) const {
        // The four gains in units of 0.02 fit in a single register.
        const int gain = int((0x4a382b1fu >> (8*((gains >> (2*c)) & 3))) & 255);
        const int d = c < 10 ? c/2 : c-10;
        const unsigned p = d == 0 ? 1 : d == 1 ? 3 : d == 2 ? 9 : d == 3 ? 27 : 81;
        const unsigned q = c >= 10 ? tail : (c & 1) ? hi : lo;
        return gain * (c == 15 ? last : digit(q, p));
    }

    __device__ __forceinline__ float weight(int c) const {
        return scaled_digit(c) * (c < 8 ? a : b) * 0.02f;
    }
};

// Decode directly from packed weights without materializing an FP16 matrix.
template<int threads>
static __global__ void tq1_g_mv(const block_tq1_g * __restrict__ w, const float * __restrict__ x,
                                float * __restrict__ y, int blocks) {
    const int row = blockIdx.x;
    const int j = threadIdx.x & 15;
    x += int64_t(blockIdx.y)*blocks*256;
    w += int64_t(row)*blocks;
    float sum = 0.0f;
    for (int i = threadIdx.x/16; i < blocks; i += threads/16) {
        const tq1_g_lane q(w[i], j);
        // Factor the two log scales out of the inner loop.
        float lo = 0, hi = 0;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            lo = fmaf(float(q.scaled_digit(c)),   x[i*256 + c*16 + j], lo);
            hi = fmaf(float(q.scaled_digit(c+8)), x[i*256 + c*16 + j + 128], hi);
        }
        sum = fmaf(lo, q.a, sum);
        sum = fmaf(hi, q.b, sum);
    }
    __shared__ float partial[threads/32];
    sum = block_reduce<block_reduce_method::SUM, threads>(sum, partial);
    if (threadIdx.x == 0) {
        y[int64_t(blockIdx.y)*gridDim.x + row] = sum * 0.02f;
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// A CTA shares a (16*tiles) x 256 tile of unpacked weights across up to 256 tokens.
// Keep accumulators in FP32. Only activations need a temporary device buffer.
template<int warps, int tiles = 1>
static __global__ void tq1_g_mm(const block_tq1_g * __restrict__ w, const half * __restrict__ x,
                                float * __restrict__ y, int blocks, int m, int n) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int stride = 256 + 16;
    __shared__ __align__(32) half tile[tiles*16*stride];
    const int row = blockIdx.x*16*tiles;
    const int warp = threadIdx.x/32;
    const int col = (blockIdx.y*warps + warp)*16;
    const int k = blocks*256;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[tiles];
#pragma unroll
    for (int t = 0; t < tiles; ++t) wmma::fill_fragment(acc[t], 0.0f);
    for (int i = 0; i < blocks; ++i) {
        __syncthreads();
#pragma unroll 1
        for (int r = threadIdx.x/16; r < tiles*16; r += warps*2) {
            const int j = threadIdx.x & 15;
            const tq1_g_lane q(w[int64_t(row + r)*blocks + i], j);
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                tile[r*stride + c*16 + j] = __float2half(q.weight(c));
            }
        }
        __syncthreads();
        if (col < n) {
#pragma unroll 4
            for (int u = 0; u < 256; u += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
                wmma::load_matrix_sync(b, x + int64_t(col)*k + i*256 + u, k);
#pragma unroll
                for (int t = 0; t < tiles; ++t) {
                    wmma::load_matrix_sync(a, tile + t*16*stride + u, stride);
                    wmma::mma_sync(acc[t], a, b, acc[t]);
                }
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < tiles; ++t) {
        if (col + 16 <= n) {
            wmma::store_matrix_sync(y + int64_t(col)*m + row + t*16, acc[t], m, wmma::mem_col_major);
        } else if (col < n) {
            // Only one warp can own a partial tile. Reuse dead weight storage.
            float * tmp = reinterpret_cast<float *>(tile) + t*256;
            wmma::store_matrix_sync(tmp, acc[t], 16, wmma::mem_col_major);
            __syncwarp();
            for (int i = threadIdx.x % 32; i < (n-col)*16; i += 32) {
                y[int64_t(col + i/16)*m + row + t*16 + i%16] = tmp[i];
            }
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}
#endif

static void ggml_cuda_mul_mat_tq1_g(ggml_backend_cuda_context & ctx, const ggml_tensor * a,
                                    const ggml_tensor * b, ggml_tensor * dst) {
    const int k = a->ne[0], m = a->ne[1], n = b->ne[1];
    const auto * w = (const block_tq1_g *) a->data;
    const auto * x = (const float *) b->data;
    auto * y = (float *) dst->data;
    cudaStream_t stream = ctx.stream();
    GGML_ASSERT(k % 256 == 0);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (m % 16 == 0 && n > 3 && ggml_cuda_info().devices[ctx.device].cc >= GGML_CUDA_CC_VOLTA) {
        const int padded = (n+15)/16*16;
        ggml_cuda_pool_alloc<half> tmp(ctx.pool(), int64_t(padded)*k);
        ggml_get_to_fp16_cuda(GGML_TYPE_F32)(x, tmp.get(), int64_t(n)*k, stream);
        if (padded != n) {
            CUDA_CHECK(cudaMemsetAsync(tmp.get() + int64_t(n)*k, 0, (padded-n)*k*sizeof(half), stream));
        }
        if (m % 64 == 0 && n > 128) {
            tq1_g_mm<16,4><<<dim3(m/64, (n+255)/256), 512, 0, stream>>>(w, tmp.get(), y, k/256, m, n);
        } else if (m % 64 == 0 && n > 64) {
            tq1_g_mm<8,4><<<dim3(m/64, (n+127)/128), 256, 0, stream>>>(w, tmp.get(), y, k/256, m, n);
        } else if (m % 32 == 0) {
            tq1_g_mm<8,2><<<dim3(m/32, (n+127)/128), 256, 0, stream>>>(w, tmp.get(), y, k/256, m, n);
        } else {
            tq1_g_mm<8><<<dim3(m/16, (n+127)/128), 256, 0, stream>>>(w, tmp.get(), y, k/256, m, n);
        }
        return;
    }
#endif
    for (int offset = 0; offset < n; offset += 65535) {
        const dim3 grid(m, n-offset > 65535 ? 65535 : n-offset);
        tq1_g_mv<32><<<grid, 32, 0, stream>>>(w, x + int64_t(offset)*k, y + int64_t(offset)*m, k/256);
    }
}
