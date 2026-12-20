#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cstdio>
#include <cstring>

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s pinned|fallback|reject\n", argv[0]);
        return 1;
    }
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
