// Single-token Q4_0 attention for the 24:4 GQA layout. Split the context
// across threads and share each packed K/V row among all six queries.
#pragma once
#include "quants.h"
#include <cstdlib>
#include <cstring>
#include <immintrin.h>

static inline __m256i bonsai_unpack_q4(const block_q4_0 & b) {
    const __m128i x = _mm_loadu_si128((const __m128i *) b.qs);
    const __m256i both = _mm256_set_m128i(_mm_srli_epi16(x, 4), x);
    return _mm256_and_si256(both, _mm256_set1_epi8(15));
}

static inline float bonsai_sum8(__m256 x) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a)));
}

static bool bonsai_q4_decode(const ggml_compute_params * params, ggml_tensor * dst) {
    constexpr int D = 256, G = 6, B = D/32, tile = 8;
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * mask = dst->src[3];
    static const bool enabled = [] {
        const char * mode = std::getenv("LLAMA_BONSAI_CPU_KV");
        return mode && std::strcmp(mode, "1") == 0;
    }();
    if (!enabled || params->use_ref || dst->op != GGML_OP_FLASH_ATTN_EXT ||
        q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_Q4_0 || v->type != GGML_TYPE_Q4_0 ||
        q->ne[0] != D || q->ne[1] != 1 || q->ne[2] != 24 || q->ne[3] != 1 ||
        k->ne[0] != D || k->ne[1] < 512 || k->ne[2] != 4 || k->ne[3] != 1 ||
        !ggml_are_same_shape(k, v) || dst->type != GGML_TYPE_F32 || dst->nb[1] != D*sizeof(float) ||
        dst->src[4] || dst->src[5] || dst->src[6] || dst->src[7] ||
        (mask && (mask->type != GGML_TYPE_F16 || mask->ne[0] < k->ne[1] ||
                  mask->ne[2] != 1 || mask->ne[3] != 1 || mask->nb[0] != sizeof(ggml_fp16_t)))) {
        return false;
    }
    float op[3];
    memcpy(op, dst->op_params, sizeof(op));
    if (op[1] != 0 || op[2] != 0) {
        return false;
    }
    const auto * mp = mask ? (const ggml_fp16_t *) mask->data : nullptr;
    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    const int nth = params->nth, ith = params->ith;
    const int64_t chunk = (k->ne[1] + nth - 1)/nth;
    const int64_t end = std::min((ith + 1)*chunk, k->ne[1]);
    float * partials = (float *) params->wdata + nth*(3*D + CACHE_LINE_SIZE_F32);

    for (int group = 0; group < 4; ++group) {
        alignas(32) __m256i query[B][G], offset[B][G];
        float qs[B][G], maximum[G], sum[G] = {};
        alignas(32) float acc[G][D] = {};
        for (int h = 0; h < G; ++h) {
            block_q8_0 tmp[B];
            quantize((const float *) ((const char *) q->data + (group*G+h)*q->nb[2]), tmp, D);
            maximum[h] = -INFINITY;
            for (int b = 0; b < B; ++b) {
                qs[b][h] = GGML_CPU_FP16_TO_FP32(tmp[b].d);
                query[b][h] = _mm256_loadu_si256((const __m256i *) tmp[b].qs);
                // dpbusd uses unsigned nibbles. Subtract 8*sum(query) in integer space.
                offset[b][h] = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(),
                                                        _mm256_set1_epi8(8), query[b][h]);
            }
        }
        for (int64_t first = ith*chunk; first < end; first += tile) {
            const int count = (int) std::min<int64_t>(tile, end-first);
            float score[tile][G], peak[G];
            memcpy(peak, maximum, sizeof(peak));
            for (int i = 0; i < count; ++i) {
                const float bias = mp ? GGML_CPU_FP16_TO_FP32(mp[first+i]) : 0.f;
                if (bias == -INFINITY) {
                    std::fill_n(score[i], G, -INFINITY);
                    continue;
                }
                const auto * key = (const block_q4_0 *) ((const char *) k->data + (first+i)*k->nb[1] + group*k->nb[2]);
                __m256 dot[G] = {};
                for (int b = 0; b < B; ++b) {
                    const __m256i x = bonsai_unpack_q4(key[b]);
                    const float d = GGML_CPU_FP16_TO_FP32(key[b].d);
                    for (int h = 0; h < G; ++h) {
                        const __m256i prod = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), x, query[b][h]);
                        const __m256 f = _mm256_cvtepi32_ps(_mm256_sub_epi32(prod, offset[b][h]));
                        dot[h] = _mm256_fmadd_ps(f, _mm256_set1_ps(d*qs[b][h]), dot[h]);
                    }
                }
                for (int h = 0; h < G; ++h) {
                    score[i][h] = bonsai_sum8(dot[h])*op[0] + bias;
                    peak[h] = std::max(peak[h], score[i][h]);
                }
            }
            for (int h = 0; h < G; ++h) {
                if (peak[h] > maximum[h]) {
                    const float factor = expf(maximum[h]-peak[h]);
                    ggml_vec_scale_f32(D, acc[h], factor);
                    sum[h] *= factor;
                    maximum[h] = peak[h];
                }
            }
            for (int i = 0; i < count; ++i) {
                if (score[i][0] == -INFINITY) {
                    continue;
                }
                float weight[G];
                for (int h = 0; h < G; ++h) {
                    weight[h] = expf(score[i][h] - maximum[h]);
                    sum[h] += weight[h];
                }
                const auto * val = (const block_q4_0 *) ((const char *) v->data + (first+i)*v->nb[1] + group*v->nb[2]);
                for (int b = 0; b < B; ++b) {
                    const __m256i x = _mm256_sub_epi8(bonsai_unpack_q4(val[b]), _mm256_set1_epi8(8));
                    const float d = GGML_CPU_FP16_TO_FP32(val[b].d);
                    const __m128i lo = _mm256_castsi256_si128(x), hi = _mm256_extracti128_si256(x, 1);
                    const __m256 f[4] = {
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)),
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))),
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)),
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))),
                    };
                    for (int h = 0; h < G; ++h) {
                        const __m256 w = _mm256_set1_ps(weight[h]*d);
                        for (int j = 0; j < 4; ++j) {
                            float * y = acc[h] + 32*b + 8*j;
                            _mm256_store_ps(y, _mm256_fmadd_ps(w, f[j], _mm256_load_ps(y)));
                        }
                    }
                }
            }
        }
        for (int h = 0; h < G; ++h) {
            float * p = partials + ((group*G+h)*nth+ith)*(D+2);
            p[0] = maximum[h];
            p[1] = sum[h];
            memcpy(p+2, acc[h], D*sizeof(float));
        }
    }
    ggml_barrier(params->threadpool);
    ggml_flash_attn_ext_reduce_partials(params, dst, nth, chunk);
    return true;
}
