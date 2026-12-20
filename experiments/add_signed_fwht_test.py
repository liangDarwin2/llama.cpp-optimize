from pathlib import Path
p=Path(__file__).parent/'engine/tests/test-backend-ops.cpp'
s=p.read_text(encoding='utf-8')
anchor='// FP4 W4A8 path (GGML_PREC_Q8 on src1 disallows 4-bit activations)'
test='''// Compare signed rotation against the CPU matrix reference with odd row counts.
struct test_signed_fwht : public test_mul_mat_hadamard {
    int cols;
    explicit test_signed_fwht(int cols) : test_mul_mat_hadamard(), cols(cols) {}
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, 1024, 1024);
        ggml_set_name(a, "a");
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 5120, cols);
        ggml_set_name(x, "x");
        ggml_tensor * signs = ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, 5120);
        ggml_set_name(signs, "signs");
        ggml_tensor * product = ggml_mul(ctx, x, signs);
        ggml_tensor * reshaped = ggml_reshape_2d(ctx, product, 1024, 5 * cols);
        ggml_tensor * out = ggml_mul_mat(ctx, a, reshaped);
        ggml_mul_mat_set_hint(out, GGML_HINT_SRC0_IS_HADAMARD);
        return out;
    }
    std::string op_desc(ggml_tensor *) override { return "SIGNED_FWHT"; }
};

'''
assert anchor in s;s=s.replace(anchor,test+anchor,1)
anchor='    test_cases.emplace_back(new test_mul_mat_hadamard('
i=s.index(anchor);s=s[:i]+'''    for (int cols : {1, 7, 64}) {
        test_cases.emplace_back(new test_signed_fwht(cols));
    }
'''+s[i:];p.write_text(s,encoding='utf-8')
