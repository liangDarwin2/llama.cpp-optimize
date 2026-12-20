from pathlib import Path
import re
# Load only the helpers; the core migration is intentionally not executed again.
exec((Path(__file__).parent/'port_ptq_core.py').read_text(encoding='utf-8').split("f='ggml/include/ggml.h'")[0])

f='tests/CMakeLists.txt'
replace(f,'\nllama_add_test(test-ptq1_0-element-map)\n','\n')
anchor='    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)'
insert(f,anchor,'    llama_build_and_test(test-ptq1_0-element-map.cpp LABEL behavior LINK ggml)\n    llama_build_and_test(test-ptq1_0-cuda-dot.cpp LABEL behavior LINK ggml)')
f='tests/test-ptq1_0-cuda-dot.cpp'; write(f,read(S/f))

f='ggml/src/ggml-cuda/common.cuh'
block=function(f,'ptq1_0_trit')+'\ntemplate<>\nstruct ggml_cuda_type_traits<GGML_TYPE_PTQ1_0> {\n    static constexpr int qk = QK_PTQ1_0;\n    static constexpr int qr = QR_PTQ1_0;\n    static constexpr int qi = QI_PTQ1_0;\n    static constexpr int bs = sizeof(block_ptq1_0);\n};\n'
insert(f,'template<>\nstruct ggml_cuda_type_traits<GGML_TYPE_Q4_0>',block)
f='ggml/src/ggml-cuda/dequantize.cuh'
insert(f,'static __device__ __forceinline__ void dequantize_q4_0(',function(f,'dequantize_ptq1_0'))
f='ggml/src/ggml-cuda/getrows.cu'
s=read(S/f); m=re.search(r'        case GGML_TYPE_PTQ1_0:.*?            break;',s,re.S)
insert(f,'        case GGML_TYPE_Q2_0:',m[0])
f='ggml/src/ggml-cuda/convert.cu'
s=read(S/f); start=s.index('#if !defined(GGML_USE_HIP)\ntemplate <typename dst_t>'); end=s.index('\n#endif',start)+7
insert(f,'//================================== k-quants',s[start:end])
s=read(T/f)
pattern=r'        case GGML_TYPE_Q2_0:\n            return ([^;]+);'
def conv(m):
    a=m[1].replace('QK2_0','QK_PTQ1_0').replace('QR2_0','QR_PTQ1_0').replace('dequantize_q2_0','dequantize_ptq1_0')
    if 'cont_cuda' in a:
        b='        case GGML_TYPE_PTQ1_0:\n#if !defined(GGML_USE_HIP)\n            return dequantize_row_ptq1_0_cuda;\n#else\n            return '+a+';\n#endif\n'
    else: b='        case GGML_TYPE_PTQ1_0:\n            return '+a+';\n'
    return b+m[0]
s,n=re.subn(pattern,conv,s); assert n==6,n; write(f,s)
f='ggml/src/ggml-cuda/vecdotq.cuh'
insert(f,'#define VDR_Q2_0_Q8_1_MMVQ', '') if False else None
write(f,read(T/f)+'\n#define VDR_PTQ1_0_Q8_1_MMVQ 4\n#define VDR_PTQ1_0_Q8_1_MMQ 2\n\n'+'''// Portable AoS fallback. The optimized PTQ kernels use their own activation layouts.
static __device__ __forceinline__ float vec_dot_ptq1_0_q8_1(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1,
        const int & kbx, const int & iqs) {
    const block_ptq1_0 * bq = (const block_ptq1_0 *) vbq + kbx;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int dot = 0;
#pragma unroll
        for (int e = 0; e < 32; ++e) {
            dot += ptq1_0_trit(bq, k * 32 + e) * (int) bq8_1[iqs + k].qs[e];
        }
        acc += __low2float(bq8_1[iqs + k].ds) * (float) dot;
    }
    return (float) bq->d * acc;
}
''')
f='ggml/src/ggml-cuda/mmvq.cu'
s=read(T/f)
for line in s.splitlines():
    if 'case GGML_TYPE_Q2_0:' in line and 'return' in line:
        insert(f,line,line.replace('Q2_0','PTQ1_0').replace('q2_0','ptq1_0'))
m=re.search(r'        case GGML_TYPE_Q2_0:\n.*?            break;',s,re.S)
insert(f,m[0],m[0].replace('Q2_0','PTQ1_0'))

f='ggml/src/ggml-cuda/mmq-load-tiles.cuh'
block='template <ggml_type type, int J, bool fallback>\n'+function(f,'ggml_cuda_mmq_load_tiles_ptq1_0')
insert(f,'template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q4_0(', '#if !defined(GGML_USE_HIP)\n'+block+'#endif\n')
f='ggml/src/ggml-cuda/mmq-config-ampere.cuh'
anchor=next(x for x in read(T/f).splitlines() if 'CASE(GGML_TYPE_Q4_0' in x)
insert(f,anchor,source_lines(f,r'CASE\(GGML_TYPE_PTQ1_0'))
f='ggml/src/ggml-cuda/mmq.cuh'
s=read(T/f)
replace(f,'        case GGML_TYPE_Q2_0:\n','        case GGML_TYPE_PTQ1_0:\n        case GGML_TYPE_Q2_0:\n',s.count('        case GGML_TYPE_Q2_0:\n')) if False else None
# First layout selector; remaining selectors have distinct complete case bodies.
idx=s.index('        case GGML_TYPE_Q2_0:\n'); s=s[:idx]+'        case GGML_TYPE_PTQ1_0:\n'+s[idx:]; write(f,s)
replace(f,'        case GGML_TYPE_Q2_0:    return MMQ_DP4A_TXS_Q8_0;', '        case GGML_TYPE_PTQ1_0:  return MMQ_DP4A_TXS_Q8_0;\n        case GGML_TYPE_Q2_0:    return MMQ_DP4A_TXS_Q8_0;')
for indent in ['            ','        ']:
    source=read(S/f)
    matches=list(re.finditer(r'^'+indent+r'case GGML_TYPE_PTQ1_0:\n'+indent+r'    return ggml_cuda_mmq_util_funcs\(.*?;',source,re.M|re.S))
    assert len(matches)==1,(indent,len(matches))
    anchor=indent+'case GGML_TYPE_Q4_0:\n'+indent+'    return ggml_cuda_mmq_util_funcs('
    insert(f,anchor,'#if !defined(GGML_USE_HIP)\n'+matches[0][0]+'\n#endif')
insert(f,'extern DECL_MMQ_CASE(GGML_TYPE_Q4_0);','#if !defined(GGML_USE_HIP)\nextern DECL_MMQ_CASE(GGML_TYPE_PTQ1_0);\n#endif')
f='ggml/src/ggml-cuda/mmq.cu'
source=read(S/f); block=re.search(r'        case GGML_TYPE_PTQ1_0:.*?            break;',source,re.S)[0]
insert(f,'        case GGML_TYPE_Q4_0:\n            mul_mat_q_case', '#if !defined(GGML_USE_HIP)\n'+block+'\n#endif')
anchor='    switch (type) {\n        case GGML_TYPE_Q1_0:'
replace(f,anchor,'    switch (type) {\n#if !defined(GGML_USE_HIP)\n        case GGML_TYPE_PTQ1_0:\n            mmq_supported = turing_mma_available(cc);\n            break;\n#endif\n        case GGML_TYPE_Q1_0:')
f='ggml/src/ggml-cuda/template-instances/mmq-instance-ptq1_0.cu'; write(f,read(S/f))
f='ggml/src/ggml-cuda/template-instances/generate_cu_files.py'
replace(f,'TYPES_MMQ = [','TYPES_MMQ = [\n    "GGML_TYPE_PTQ1_0",')
f='ggml/src/ggml-cuda/ggml-cuda.cu'
s=read(T/f); n=s.count('                    case GGML_TYPE_Q2_0:')
replace(f,'                    case GGML_TYPE_Q2_0:','                    case GGML_TYPE_PTQ1_0:\n                    case GGML_TYPE_Q2_0:',n)
replace(f,'        // fallback to cpu buffer\n','        static const bool require_pinned = ggml_cuda_env_flag("GGML_CUDA_REQUIRE_PINNED");\n        if (require_pinned) {\n            GGML_LOG_ERROR("%s: pinned host allocation failed; pageable fallback is disabled\\n", __func__);\n            return nullptr;\n        }\n        // fallback to cpu buffer\n')
print('PTQ1 CUDA base paths and pinned guard applied.')
