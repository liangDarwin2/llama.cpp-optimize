#include "../src/hkv-lite.h"
#include <random>

// Run in Release as well. An assert() alone disappears under NDEBUG.
#define CHECK_HKV(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s failed at line %d\n", #expr, __LINE__); return 1; \
} } while (0)

static int check_index(ggml_type type) {
    constexpr int pages = (262144 - hkv::recent - hkv::sink)/hkv::block;
    const int end = pages*hkv::block + hkv::sink;
    const auto * ops = ggml_get_type_traits(type);
    std::vector<uint8_t> rows(pages*ggml_row_size(type, hkv::dim));
    const size_t stride = rows.size()/pages;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> noise(-1.f, 1.f);
    std::array<float, hkv::dim*hkv::group> q;
    std::generate(q.begin(), q.end(), [&] { return noise(rng); });
    for (int b = 0; b < pages; ++b) {
        float x[hkv::dim];
        for (int d = 0; d < hkv::dim; ++d) x[d] = b == 2111 ? 5*q[d] : noise(rng);
        ops->from_float_ref(x, rows.data()+stride*b, hkv::dim);
    }
    auto read = [&](int pos, float * k) {
        ops->to_float(rows.data()+stride*((pos-hkv::sink)/hkv::block), k, hkv::dim);
    };
    hkv::config cfg(false);
    hkv::index test(pages), reference(pages);
    int pos = end + hkv::recent;
    test.update(end, q.data(), pos, 1, 0, cfg, read);
    cfg.scan = true;
    reference.update(end, q.data(), pos, 1, 0, cfg, read);
    cfg.scan = false;
    std::vector<hkv::score> truth;
    for (int b = 0; b < pages; ++b) {
        float k[hkv::dim];
        read(hkv::sink + b*hkv::block, k);
        float best = -INFINITY;
        for (int g = 0; g < hkv::group; ++g) {
            auto * u = q.data()+g*hkv::dim;
            double dot = 0;
            for (int d = 0; d < hkv::dim; ++d) dot += double(k[d])*u[d];
            CHECK_HKV(test.fine[b].rank(u).first >= dot);
            CHECK_HKV(test.coarse[b/hkv::fanout].rank(u).first >= dot);
            best = std::max(best, float(dot));
        }
        truth.push_back({best,b});
    }
    std::sort(truth.begin(), truth.end());
    int hits = 0;
    for (int i = 0; i < hkv::keep; ++i) {
        CHECK_HKV(std::binary_search(reference.selected.begin(), reference.selected.end(), truth[i].id));
        hits += std::binary_search(test.selected.begin(), test.selected.end(), truth[i].id);
    }
    CHECK_HKV(std::binary_search(test.selected.begin(), test.selected.end(), 2111));
    // These synthetic pages are constant, so the fine box is a point.
    CHECK_HKV(hits == hkv::keep);
    std::printf("%s %d pages, planted key found, page overlap %d/%d\n", ggml_type_name(type), pages, hits, hkv::keep);
    test.update(end, q.data(), ++pos, 1, 0, cfg, read);
    CHECK_HKV(test.hits == 1);
    for (float & x : q) x = -x;
    test.update(end, q.data(), ++pos, 1, 0, cfg, read);
    CHECK_HKV(test.refreshes == 2);
    test.update(end, q.data(), ++pos, 1, 1, cfg, read);
    CHECK_HKV(test.refreshes == 3);
    // Fixed intervals and maximum adaptive interval with a stable query.
    for (int f : { 1, 8, 16, 32, 0 }) {
        cfg.refresh = f;
        hkv::index small(20);
        for (int t = 0; t < 97; ++t) {
            small.update(hkv::sink + 20*hkv::block, q.data(), 4096+t, 1, 0, cfg, read);
            small.uncertain = false;
        }
        CHECK_HKV(small.refreshes == 1u + 96u/(f ? f : 32));
    }
    return 0;
}

// A non-degenerate case. Every token differs. A future key scores higher
// than every valid page but must never be read. Separate heads have different
// winners at three depths. Only the planted pages are required to be found.
static int check_depths() {
    constexpr int pages = 512;
    constexpr int end = hkv::sink + pages*hkv::block;
    hkv::config cfg(false);
    cfg.sparse = true;
    hkv::layer state(cfg, 29, 65536);
    std::array<float, hkv::dim*hkv::group> q{};
    for (int g = 0; g < hkv::group; ++g) q[g*hkv::dim+g] = 1;
    for (int h = 0; h < hkv::heads; ++h) {
        const int b = (h%3 == 0 ? 2 : h%3 == 1 ? 242 : 486) + h;
        bool leaked = false;
        auto read = [&](int pos, float * x) {
            leaked |= pos >= end || pos < hkv::sink;
            for (int d = 0; d < hkv::dim; ++d) x[d] = float((pos*11+d*79)%67 - 33)/64;
            if (pos == hkv::sink + b*hkv::block + 17) x[h%3] = 8;
            if (pos >= end) x[0] = 100;
        };
        auto & ix = state.by_head[h];
        ix.update(end, q.data(), end+hkv::recent, 256, 0, cfg, read);
        CHECK_HKV(!leaked);
        CHECK_HKV(std::binary_search(ix.selected.begin(), ix.selected.end(), b));
        CHECK_HKV(std::adjacent_find(ix.selected.begin(), ix.selected.end()) == ix.selected.end());
    }
    return 0;
}

int main() {
    CHECK_HKV(check_depths() == 0);
    CHECK_HKV(check_index(GGML_TYPE_Q4_0) == 0);
    CHECK_HKV(check_index(GGML_TYPE_Q8_0) == 0);
    return 0;
}
