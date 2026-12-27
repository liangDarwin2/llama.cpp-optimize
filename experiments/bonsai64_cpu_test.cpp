// Compare single-token GQA against the ggml CPU reference. Only aggregate
// errors and timing are printed. No model, inference service or cache is used.
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(int n, int threads, int mask_mode, bool permuted) {
    ggml_context * ctx = ggml_init({100ull << 20, nullptr, false});
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, 24);
    auto * mask = mask_mode ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, 1) : nullptr;
    std::mt19937 rnd(241);
    for (int i = 0; i < 24*256; ++i) {
        ((float *)q->data)[i] = (int(rnd()%2001) - 1000)*.001f;
    }
    if (mask) {
        for (int i = 0; i < n; ++i) {
            const bool skip = mask_mode == 2 || (i%13 == 0 || i >= n-23 || i < n/6);
            ((ggml_fp16_t *)mask->data)[i] = ggml_fp32_to_fp16(skip ? -INFINITY : -(i%7)*0.0625f);
        }
    }
    auto kv = [&] {
        auto * t = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, 256, permuted ? 4 : n, permuted ? n : 4);
        auto * p = (unsigned char *)t->data;
        for (size_t off = 0; off < ggml_nbytes(t); off += 18) {
            ggml_fp16_t d = ggml_fp32_to_fp16((int(rnd()%513)-256)*.001f);
            memcpy(p+off,&d,sizeof(d));
            for (int j=2; j<18; j+=4) {
                uint32_t bits=rnd();
                memcpy(p+off+j,&bits,4);
            }
        }
        return permuted ? ggml_permute(ctx,t,0,2,1,3) : t;
    };
    auto * k = kv();
    auto * v = kv();
    auto * out = ggml_flash_attn_ext(ctx,q,k,v,mask,1.f/16.f,0,0);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,out);
    auto plan = ggml_graph_plan(graph,threads,nullptr);
    std::vector<uint8_t> scratch(plan.work_size);
    plan.work_data = scratch.data();
    auto run = [&](bool ref) {
        plan.use_ref = ref;
        const auto t0 = std::chrono::steady_clock::now();
        if (ggml_graph_compute(graph,&plan) != GGML_STATUS_SUCCESS) std::exit(2);
        return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
    };
    auto * y = (float *)out->data;
    run(true);
    std::vector<float> expected(y,y+ggml_nelements(out));
    run(false);
    double max_abs=0, error=0, signal=0;
    for (size_t i=0; i<expected.size(); ++i) {
        const double delta = double(y[i])-expected[i];
        if (!std::isfinite(delta)) std::exit(3);
        max_abs = std::max(max_abs,std::abs(delta));
        error += delta*delta;
        signal += double(expected[i])*expected[i];
    }
    const double rel = std::sqrt(error/std::max(1.e-24,signal));
    std::printf("n=%d threads=%d mask=%d permuted=%d max_abs=%.3g relative_l2=%.3g",n,threads,mask_mode,int(permuted),max_abs,rel);
    if (max_abs > 2.e-5 || rel > 5.e-5) std::exit(4);
    if (n == 65536) {
        std::vector<double> base, fast;
        for (int i=0;i<7;++i) {
            base.push_back(run(true));
            fast.push_back(run(false));
        }
        std::sort(base.begin(),base.end());
        std::sort(fast.begin(),fast.end());
        std::printf(" reference=%.3f ms optimized=%.3f ms",base[3],fast[3]);
    }
    std::puts("");
    ggml_free(ctx);
}
int main() {
#ifdef _WIN32
    _putenv_s("LLAMA_BONSAI_CPU_KV", "1");
#else
    setenv("LLAMA_BONSAI_CPU_KV", "1", 1);
#endif
    ggml_cpu_init();
    check(512,1,0,false);
    check(769,3,1,true);
    check(2048,8,2,true);
    check(4096,8,1,false);
    check(65536,8,1,true);
}
