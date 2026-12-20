from pathlib import Path
import re
exec((Path(__file__).parent/'port_ptq_core.py').read_text(encoding='utf-8').split("f='ggml/include/ggml.h'")[0])
f='tests/test-backend-ops.cpp'
s=read(T/f)
s=s.replace('    GGML_TYPE_Q2_0,','    GGML_TYPE_PTQ1_0,\n    GGML_TYPE_Q2_0,')
anchor='    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));'
assert anchor in s
cases='''    // Prism PTQ1: actual Bonsai K widths, row tails, decode and prefill.
    for (int64_t n : {1, 2, 3, 4, 5, 6, 7, 8, 16, 33, 256}) {
        for (int64_t k : {128, 1024, 5120, 6144, 17408}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_PTQ1_0, GGML_TYPE_F32, 67, n, k, {1, 1}, {1, 1}));
        }
    }
    for (int64_t m : {4096, 4097}) {
        for (int64_t k : {5120, 6144, 17408}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_PTQ1_0, GGML_TYPE_F32, m, 1, k, {1, 1}, {1, 1}));
        }
    }
    for (int64_t n : {1, 3, 8}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_PTQ1_0, GGML_TYPE_F32, 7, n, 2048, {2, 2}, {2, 1}));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_PTQ1_0, GGML_TYPE_F32, 4, 2, false, 70, n, 2048));
    }
'''
s=s.replace(anchor,cases+anchor); write(f,s)
f='tests/test-quantize-fns.cpp'
s=read(T/f).replace('type == GGML_TYPE_Q2_0    ?','type == GGML_TYPE_PTQ1_0  ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :\n                type == GGML_TYPE_Q2_0    ?')
s=s.replace('type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0 || type == GGML_TYPE_Q2_0','type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0 || type == GGML_TYPE_Q2_0 || type == GGML_TYPE_PTQ1_0')
write(f,s)
print('PTQ1 matrix/tail/multi-token test coverage added.')
