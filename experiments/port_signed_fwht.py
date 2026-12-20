from pathlib import Path
root=Path(__file__).parent/'engine'
p=root/'ggml/src/ggml-cuda/fwht.cu'
s=p.read_text(encoding='utf-8')
start=s.index('template <int N, int NT, typename T>')
end=s.index('template <typename T>',start)
kernel=s[start:end].replace('fwht_cuda_block(', 'fwht_cuda_block_signed(')
kernel=kernel.replace('const float scale) {','const float scale, const float * signs, const int n_blk) {')
kernel=kernel.replace('ggml_cuda_cast<float>(src[i * NT + tid]) * scale',
    '(ggml_cuda_cast<float>(src[i * NT + tid]) * signs[(r % n_blk) * N + i * NT + tid]) * scale')
host='''
bool ggml_cuda_op_fwht_signed_ptq(ggml_backend_cuda_context & ctx, const ggml_tensor * src,
                                const ggml_tensor * signs, ggml_tensor * dst) {
    if (src->type != GGML_TYPE_F32 || signs->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(src) || !ggml_is_contiguous(signs) || !ggml_is_contiguous(dst) ||
        dst->ne[0] != 1024 || signs->ne[0] % 1024 != 0 || ggml_nelements(src) != ggml_nelements(dst)) {
        return false;
    }
    // Keep each output row separate from other rows' inputs, including reused graph buffers.
    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t x = (uintptr_t) a->data, y = (uintptr_t) b->data;
        return x < y + ggml_nbytes(b) && y < x + ggml_nbytes(a);
    };
    if (overlaps(signs, dst) || (src->data != dst->data && overlaps(src, dst))) {
        return false;
    }
    const int64_t rows = ggml_nelements(dst) / 1024;
    const ggml_cuda_kernel_launch_params lp(dim3((unsigned) rows, 1, 1), dim3(512, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(fwht_cuda_block_signed<1024, 512, float>, lp,
        (const float *) src->data, (float *) dst->data, rows, 1.0f / 32.0f,
        (const float *) signs->data, (int) (signs->ne[0] / 1024));
    return true;
}
'''
p.write_text(s+'\n// Signed load fusion adapted from Prism; the existing unsigned kernels stay unchanged.\n'+kernel+host,encoding='utf-8')
p=root/'ggml/src/ggml-cuda/fwht.cuh'
p.write_text(p.read_text(encoding='utf-8')+'\nbool ggml_cuda_op_fwht_signed_ptq(ggml_backend_cuda_context & ctx, const ggml_tensor * src,\n                                const ggml_tensor * signs, ggml_tensor * dst);\n',encoding='utf-8')
p=root/'ggml/src/ggml-cuda/ggml-cuda.cu';s=p.read_text(encoding='utf-8')
anchor='static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {'
idx=s.index('    ggml_tensor * node = cgraph->nodes[i];',s.index(anchor))
fusion='''    // Fuse Prism's signed 1024-wide rotation without an intermediate sign-multiply pass.
    static const bool signed_fwht = getenv("GGML_CUDA_SIGNED_FWHT") && atoi(getenv("GGML_CUDA_SIGNED_FWHT")) != 0;
    if (signed_fwht && ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT }, { i + 2 })) {
        const ggml_tensor * mul = cgraph->nodes[i];
        const ggml_tensor * reshape = cgraph->nodes[i + 1];
        ggml_tensor * mm = cgraph->nodes[i + 2];
        const ggml_tensor * x = mul->src[0];
        const ggml_tensor * signs = mul->src[1];
        if (ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
            mm->src[0]->type == GGML_TYPE_F32 && mm->src[1] == reshape && reshape->src[0] == mul &&
            signs->ne[1] == 1 && signs->ne[2] == 1 && signs->ne[3] == 1 &&
            signs->ne[0] == x->ne[0] && mul->type == GGML_TYPE_F32 &&
            ggml_cuda_op_fwht_signed_ptq(*cuda_ctx, x, signs, mm)) {
            return 2;
        }
    }

'''
s=s[:idx]+fusion+s[idx:];p.write_text(s,encoding='utf-8')
