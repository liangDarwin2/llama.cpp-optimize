// Measure a single real Muse projection using the deployed ggml CUDA backend.
// Input rows: GGUF absolute byte offset, type, columns, rows. No trace files.
#include "ggml-cuda.h"
#include "ggml-alloc.h"
#include <cupti.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <mutex>
#include <string>

static std::mutex lock;
static std::vector<uint64_t> ns;
static std::string kernel;
static void CUPTIAPI request(uint8_t **buf, size_t *size, size_t *limit) {
    *size = 512*1024;
    *buf = (uint8_t *)malloc(*size);
    *limit = 0;
}
static void CUPTIAPI done(CUcontext, uint32_t, uint8_t *buf, size_t, size_t valid) {
    std::lock_guard<std::mutex> guard(lock);
    CUpti_Activity *rec = nullptr;
    while (cuptiActivityGetNextRecord(buf,valid,&rec) == CUPTI_SUCCESS) {
        if (rec->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        const auto *k = (const CUpti_ActivityKernel13 *)rec;
        if (k->name && strstr(k->name,"mul_mat_vec_q") && k->end > k->start) {
            kernel = k->name;
            ns.push_back(k->end-k->start);
        }
    }
    free(buf);
}
static void check(CUptiResult result) {
    if (result != CUPTI_SUCCESS) {
        const char *s = nullptr;
        cuptiGetResultString(result,&s);
        fprintf(stderr,"CUPTI error %s\n",s);
        exit(2);
    }
}
int main(int argc, char **argv) {
    if (argc != 2) return 1;
    FILE *f = fopen(argv[1],"rb");
    if (!f) return 2;
    check(cuptiActivityRegisterCallbacks(request,done));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    auto dev = ggml_backend_cuda_init(0);
    if (!dev) return 3;
    long long off;
    int type,n,m;
    while (scanf("%lld%d%d%d",&off,&type,&n,&m)==4) {
        auto ctx = ggml_init({4*1024*1024,nullptr,true});
        auto w = ggml_new_tensor_2d(ctx,(ggml_type)type,n,m);
        auto v = ggml_new_tensor_1d(ctx,GGML_TYPE_F32,n);
        auto o = ggml_mul_mat(ctx,w,v);
        auto g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g,o);
        auto buf = ggml_backend_alloc_ctx_tensors(ctx,dev);
        const size_t bytes = ggml_nbytes(w);
        std::vector<unsigned char> data(bytes);
        if (!buf || _fseeki64(f,off,SEEK_SET) || fread(data.data(),1,bytes,f)!=bytes) return 4;
        std::vector<float> input(n);
        for (int j=0;j<n;++j) input[j]=(j%173 - 86)*0.015625f;
        ggml_backend_tensor_set(w,data.data(),0,bytes);
        ggml_backend_tensor_set(v,input.data(),0,n*sizeof(float));
        for (int i=0;i<96;++i) {
            if (ggml_backend_graph_compute(dev,g)!=GGML_STATUS_SUCCESS) return 5;
        }
        ggml_backend_synchronize(dev);
        check(cuptiActivityFlushAll(0));
        {
            std::lock_guard<std::mutex> guard(lock);
            if (ns.size()!=96) {
                fprintf(stderr,"Expected 96 MMVQ kernels; saw %zu\n",ns.size());
                return 6;
            }
            std::sort(ns.begin()+16,ns.end());
            double t = (ns[55]+ns[56])/2.;
            printf("%s %d x %d, %zu bytes, %.2f us %.1f GB/s %.82s\n",ggml_type_name(w->type),n,m,bytes,t/1000,bytes/t,kernel.c_str());
            ns.clear();
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    ggml_backend_free(dev);
    fclose(f);
    return 0;
}
