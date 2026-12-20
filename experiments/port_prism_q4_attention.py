from pathlib import Path
import re
base=Path(__file__).parent
src=Path(r'C:/Users/liang/Downloads/workspace/llama.cpp-prism/ggml/src/ggml-cuda')
dst=base/'engine/ggml/src/ggml-cuda'
# Isolate the older kernel ABI; only the checked 256-wide Q4 decode entry is exported.
common=src.joinpath('fattn-common.cuh').read_text(encoding='utf-8')
mma=src.joinpath('fattn-mma-f16.cuh').read_text(encoding='utf-8')
mma=mma[:mma.index('#define DECL_FATTN_MMA_F16_CASE(')]
def clean(s):
    return re.sub(r'^#(?:include|pragma once).*\n','',s,flags=re.M)
common=clean(common);mma=clean(mma)
common=re.sub(r'void ggml_cuda_flash_attn_ext_compact_mask\(.*?;',
              'using ::ggml_cuda_flash_attn_ext_compact_mask;',common,flags=re.S)
prefix='''// Prism Q4 decode attention, adapted from llama.cpp-prism a2da853 (MIT).
// This separate translation unit keeps the source kernel ABI away from the current indexed/banded kernels.
#include "common.cuh"
#include "convert.cuh"
#include "vecdotq.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "fattn-prism-q4.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
void ggml_cuda_flash_attn_ext_compact_mask(const ggml_tensor *, int32_t *, int32_t *, int32_t, int32_t, int32_t, cudaStream_t);
namespace prism_q4_decode {
'''
suffix='''
} // namespace prism_q4_decode
#endif

bool ggml_cuda_prism_q4_decode_supported(const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(dst);
    return false;
#else
    static const bool enabled = getenv("GGML_CUDA_PRISM_Q4_FA") && atoi(getenv("GGML_CUDA_PRISM_Q4_FA")) != 0;
    if (!enabled || dst->op != GGML_OP_FLASH_ATTN_EXT || dst->src[5] || dst->src[6] || dst->src[7]) return false;
    const auto * q=dst->src[0]; const auto * k=dst->src[1]; const auto * v=dst->src[2]; const auto * mask=dst->src[3];
    if (!q || !k || !v || !mask || dst->src[4] || !ggml_is_contiguous(mask)) return false;
    if (ggml_cuda_info().devices[ggml_cuda_get_device()].cc != GGML_CUDA_CC_BLACKWELL) return false;
    float max_bias=0,softcap=0;
    memcpy(&max_bias,(const float *) dst->op_params+1,sizeof(float));
    memcpy(&softcap,(const float *) dst->op_params+2,sizeof(float));
    if (max_bias != 0 || softcap != 0 || ggml_get_op_params_i32(dst,4) != 0) return false;
    return q->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        q->ne[0] == 256 && k->ne[0] == 256 && v->ne[0] == 256 &&
        q->ne[1] >= 1 && q->ne[1] <= 2 && q->ne[3] == 1 && k->ne[3] == 1 && v->ne[3] == 1 &&
        k->ne[2] > 0 && q->ne[2] == 6*k->ne[2] && v->ne[2] == k->ne[2] &&
        k->ne[1] == v->ne[1] && k->ne[1] % 256 == 0 &&
        mask->type == GGML_TYPE_F16 && mask->ne[2] == 1 && mask->ne[3] == 1 && mask->ne[0] == k->ne[1] && mask->ne[1] >= q->ne[1] &&
        k->type == GGML_TYPE_Q4_0 && v->type == GGML_TYPE_Q4_0 &&
        ggml_cuda_is_aligned(q,16) && ggml_cuda_is_aligned(k,4) && ggml_cuda_is_aligned(v,4);
#endif
}

void ggml_cuda_prism_q4_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    GGML_ASSERT(ggml_cuda_prism_q4_decode_supported(dst));
    prism_q4_decode::ggml_cuda_flash_attn_ext_mma_f16_case<256,256,4,2,GGML_TYPE_Q4_0>(ctx,dst);
#else
    GGML_UNUSED_VARS(ctx,dst);
#endif
}
'''
dst.joinpath('fattn-prism-q4.cu').write_text(prefix+common+'\n'+mma+suffix,encoding='utf-8')
dst.joinpath('fattn-prism-q4.cuh').write_text('''#pragma once
#include "common.cuh"
bool ggml_cuda_prism_q4_decode_supported(const ggml_tensor * dst);
void ggml_cuda_prism_q4_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
''',encoding='utf-8')
p=dst/'fattn.cu';s=p.read_text(encoding='utf-8')
s=s.replace('#include "fattn.cuh"','#include "fattn.cuh"\n#include "fattn-prism-q4.cuh"',1)
anchor='void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {\n    ggml_cuda_set_device(ctx.device);'
assert anchor in s
s=s.replace(anchor,anchor+'''
    if (ggml_cuda_prism_q4_decode_supported(dst)) {
        ggml_cuda_prism_q4_decode(ctx, dst);
        return;
    }''',1)
p.write_text(s,encoding='utf-8')
