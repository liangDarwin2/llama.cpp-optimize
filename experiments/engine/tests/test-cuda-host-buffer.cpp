#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-cpp.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

// Opt-in diagnostic, not part of CTest. Time just the scheduler's two host
// uploads for one full Inkling Q4 K/V pair, with the same stream and shapes.
static int measure_hkv_copy() {
    ggml_backend_ptr gpu(ggml_backend_cuda_init(0));
    ggml_context_ptr ctx(ggml_init({ 4*ggml_tensor_overhead(), nullptr, true }));
    if (!gpu || !ctx) return 1;
    auto * k = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, 1024, 262144);
    auto * v = ggml_dup_tensor(ctx.get(), k);
    ggml_backend_buffer_ptr device(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cuda_buffer_type(0)));
    if (!device) return 1;
    const size_t bytes = ggml_nbytes(k);
    for (auto * type : { ggml_backend_cpu_buffer_type(), ggml_backend_cuda_host_buffer_type() }) {
        ggml_backend_buffer_ptr host(ggml_backend_buft_alloc_buffer(type, 2*bytes));
        if (!host || ggml_backend_buffer_get_type(host.get()) != type) return 1;
        auto * src = static_cast<unsigned char *>(ggml_backend_buffer_get_base(host.get()));
        for (size_t i = 0; i < 2*bytes; ++i) src[i] = (unsigned char)(i*29 + (i >> 21));
        std::vector<double> times;
        for (int i = -3; i < 32; ++i) {
            auto begin = std::chrono::steady_clock::now();
            ggml_backend_tensor_set_async(gpu.get(), k, src, 0, bytes);
            ggml_backend_tensor_set_async(gpu.get(), v, src+bytes, 0, bytes);
            ggml_backend_synchronize(gpu.get());
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-begin).count();
            if (i >= 0) times.push_back(ms);
        }
        std::vector<unsigned char> back(bytes);
        for (auto * tensor : { k, v }) {
            ggml_backend_tensor_get(tensor, back.data(), 0, bytes);
            if (std::memcmp(src + (tensor == k ? 0 : bytes), back.data(), bytes)) return 1;
        }
        std::sort(times.begin(), times.end());
        std::printf("HKV %s 288 MiB copy: median=%.3f ms p95=%.3f ms, bytes verified\n",
                    ggml_backend_buffer_name(host.get()), (times[15]+times[16])*0.5, times[30]);
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s pinned|fallback|reject|hkv-copy\n", argv[0]);
        return 1;
    }
    if (strcmp(argv[1], "hkv-copy") == 0) return measure_hkv_copy();
    const bool reject = strcmp(argv[1], "reject") == 0;
    const bool pinned = strcmp(argv[1], "pinned") == 0;
    if (!reject && !pinned && strcmp(argv[1], "fallback") != 0) {
        return 1;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_cuda_host_buffer_type();
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, 4096);
    if (reject) {
        const bool failed = buffer != nullptr;
        ggml_backend_buffer_free(buffer);
        return failed ? 1 : 0;
    }
    if (buffer == nullptr) {
        return 1;
    }
    const bool is_pinned = ggml_backend_buffer_get_type(buffer) == buft;
    const bool failed = is_pinned != pinned;
    ggml_backend_buffer_free(buffer);
    return failed ? 1 : 0;
}
