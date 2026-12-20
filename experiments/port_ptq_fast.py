"""Run only after the basic PTQ CPU/CUDA tests pass."""
from pathlib import Path
import re
exec((Path(__file__).parent/'port_ptq_core.py').read_text(encoding='utf-8').split("f='ggml/include/ggml.h'")[0])
f='ggml/src/ggml-cuda/ptq1-layout.cuh'
source=read(S/'ggml/src/ggml-cuda/common.cuh')
start=source.index('#define GGML_CUDA_PTQ1_Q8_GROUP_KB')
end=source.index('\ntemplate<>',start)
write(f,'#pragma once\n#include "common.cuh"\n\n'+function('ggml/src/ggml-cuda/common.cuh','ggml_cuda_dp4a_us')+source[start:end]+'''\nstatic inline bool ggml_cuda_batch_invariant() {
    static const bool enabled = getenv("GGML_CUDA_BATCH_INVARIANT") != nullptr;
    return enabled;
}
''')
f='ggml/src/ggml-cuda/mmvq-ptq1_0.cuh'
write(f,read(S/f).replace('#include "common.cuh"','#include "ptq1-layout.cuh"'))

# Separate quantizer entry leaves every existing type's activation layout unchanged.
f='ggml/src/ggml-cuda/quantize.cu'
source=function(f,'quantize_q8_1')
# Keep only the two PTQ layouts, with the unmodified codec and exact integer sum.
for layout in ['GGML_CUDA_Q8_1_PQ2','GGML_CUDA_Q8_1_Q1B']:
    start=source.index('    if constexpr (layout == '+layout+') {')
    pos=source.index('{',start);depth=1;end=pos+1
    while depth:
        if source[end]=='{':depth+=1
        if source[end]=='}':depth-=1
        end+=1
    source=source[:start]+source[end:]
source=source.replace('quantize_q8_1(', 'quantize_ptq1_q8_1(')
source=source.replace('layout == GGML_CUDA_Q8_1_PT','!soa').replace('layout == GGML_CUDA_Q8_1_SOA_ISUM','soa')
block='\n#include "ptq1-layout.cuh"\n\ntemplate <bool soa>\n__launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1)\n'+source
block+='''
void quantize_ptq1_q8_1_cuda(const float * x, void * vy, bool soa,
        int64_t ne00, int64_t s01, int64_t ne0, int64_t ne1, cudaStream_t stream) {
    GGML_ASSERT(ne0 % (soa ? GGML_CUDA_PTQ1_K_PAD : QK_PTQ1_0) == 0);
    const dim3 blocks((ne0 + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE, ne1, 1);
    const dim3 threads(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    const ggml_cuda_kernel_launch_params lp(blocks, threads, 0, stream);
    const uint3 ne2 = init_fastdiv_values(1);
    if (soa) {
        ggml_cuda_kernel_launch(quantize_ptq1_q8_1<true>, lp, x, vy, ne00, s01, int64_t(0), int64_t(0), ne0, uint32_t(ne1), ne2);
    } else {
        ggml_cuda_kernel_launch(quantize_ptq1_q8_1<false>, lp, x, vy, ne00, s01, int64_t(0), int64_t(0), ne0, uint32_t(ne1), ne2);
    }
}
'''
write(f,read(T/f)+block)
f='ggml/src/ggml-cuda/mmvq.cu'
insert(f,'#include <cstdint>','#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)\n#include "mmvq-ptq1_0.cuh"\nvoid quantize_ptq1_q8_1_cuda(const float *, void *, bool, int64_t, int64_t, int64_t, int64_t, cudaStream_t);\n#endif\n')
anchor='    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);'
block='''#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // Prism's dedicated layouts are local to plain 2D PTQ calls. Other types,
    // batched/broadcast matrices and unsupported fusions keep the AoS fallback.
    static const bool ptq_fast = [] {
        const char * e = getenv("GGML_CUDA_PTQ1_FAST");
        return !e || atoi(e) != 0;
    }();
    const bool ptq_fusion_ok = !fusion_local.shared_up && !fusion_local.x_scale && !fusion_local.gate_scale &&
        (!fusion_local.gate || fusion_local.glu_op == GGML_GLU_OP_SWIGLU ||
         fusion_local.glu_op == GGML_GLU_OP_GEGLU || fusion_local.glu_op == GGML_GLU_OP_SWIGLU_OAI) &&
        (ne11 == 1 || (!fusion_local.x_bias && !fusion_local.gate_bias));
    if (ptq_fast && src0->type == GGML_TYPE_PTQ1_0 && !ids && ne02 == 1 && ne03 == 1 &&
            ne12 == 1 && ne13 == 1 && ne11 >= 1 && ne11 <= 8 && ptq_fusion_ok &&
            (uintptr_t) src0->data % 4 == 0 && (uintptr_t) fusion_local.gate % 4 == 0) {
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        const int bpr = ne00 / QK_PTQ1_0;
        const bool ks_shape = ne11 == 1 && ne01 >= 4096 &&
            ((bpr > 32 && bpr < 64) || (bpr > 128 && bpr <= 160 && !fusion_local.gate));
        const bool ks_device = (cc >= GGML_CUDA_CC_HOPPER && cc < GGML_CUDA_CC_BLACKWELL) || cc == GGML_CUDA_CC_BLACKWELL;
        const bool soa = ks_shape && ks_device && !ggml_cuda_batch_invariant() && ggml_cuda_ptq1_0_ks_enabled();
        const int64_t padded = GGML_PAD(ne10, soa ? GGML_CUDA_PTQ1_K_PAD : MATRIX_ROW_PADDING);
        ggml_cuda_pool_alloc<char> q(ctx.pool(), ne11 * padded * sizeof(block_q8_1) / QK8_1);
        quantize_ptq1_q8_1_cuda(src1_d, q.get(), soa, ne10, src1->nb[1] / ts_src1, padded, ne11, stream);
        if (soa) {
            const bool handled = mul_mat_vec_ptq1_0_ks_switch(src0->data, q.get(), fusion_local, dst_d,
                ne00, ne01, src0->nb[1] / ts_src0, stream);
            GGML_ASSERT(handled);
            return;
        }
        if (mul_mat_vec_ptq1_0_pt_switch(src0->data, q.get(), fusion_local, dst_d, ne00, ne01, ne11,
                src0->nb[1] / ts_src0, padded / QK8_1, dst->nb[1] / ts_dst, 1, 1, stream)) {
            return;
        }
        // A large shared-memory requirement can reject the PT kernel. Requantize
        // below into AoS before using the generic kernel; never mix layouts.
    }
#endif
'''
insert(f,anchor,block)
print('Prism PT/KS kernels and isolated activation layouts ported.')
