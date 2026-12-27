#pragma once

#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace hkv {
constexpr int dim = 128, heads = 8, group = 3;
constexpr int block = 64, fanout = 16, sink = 64;
constexpr int recent = 2048, recall = 1024;
constexpr int keep = recall/block;
constexpr size_t mib = 1024*1024;

inline int option(const char * key, int fallback, int lo, int hi) {
    const char * s = std::getenv(key);
    if (!s) return fallback;
    char * end = nullptr;
    const long value = std::strtol(s, &end, 10);
    if (!*s || *end || value < lo || value > hi) throw std::invalid_argument(key);
    return int(value);
}

struct config {
    int layers = 0, refresh = 0, budget = 1024;
    bool sparse = false, prefill = false, scan = false;
    explicit config(bool enabled = true) {
        if (!enabled) return;
        const char * mode = std::getenv("LLAMA_HKV_MODE");
        if (mode && !std::strcmp(mode, "off")) return;
        if (mode && std::strcmp(mode, "ram-only")) throw std::invalid_argument("LLAMA_HKV_MODE");
        // Existing engines remain dense until a placement is requested.
        layers = option("LLAMA_HKV_LAYERS", mode ? 3 : 0, 0, 8);
        budget = option("LLAMA_HKV_RAM_MIB", 1024, 1, 2048);
        refresh = option("LLAMA_HKV_REFRESH", 0, 0, 32);
        const std::string policy = std::getenv("LLAMA_HKV_POLICY") ? std::getenv("LLAMA_HKV_POLICY") : "full";
        scan = policy == "scan";
        prefill = policy == "chunk";
        sparse = policy == "decode" || scan || prefill;
        if (!sparse && policy != "full") throw std::invalid_argument("LLAMA_HKV_POLICY");
    }
};

// Bounds refer to the *stored*, dequantized key. Never use these to
// certify ordering of original floats or to prune the reference scan.
struct box {
    float lo[dim], hi[dim];
    void init() {
        std::fill_n(lo, dim, std::numeric_limits<float>::infinity());
        std::fill_n(hi, dim, -std::numeric_limits<float>::infinity());
    }
    void extend(const float * l, const float * h) {
        for (int d = 0; d < dim; ++d) {
            lo[d] = std::min(lo[d], l[d]);
            hi[d] = std::max(hi[d], h[d]);
        }
    }
    std::pair<float,float> rank(const float * q) const {
        double upper = 0, middle = 0, mag = 0;
        for (int d = 0; d < dim; ++d) {
            double term = double(q[d])*(q[d] >= 0 ? hi[d] : lo[d]);
            upper += term;
            mag += std::abs(term);
            middle += double(q[d])*(double(lo[d]) + hi[d]);
        }
        return {std::nextafter(float(upper + mag*1e-12), std::numeric_limits<float>::infinity()), float(middle*0.5)};
    }
};

struct score {
    float value;
    int id;
    bool operator<(const score & b) const {
        return value == b.value ? id < b.id : value > b.value;
    }
};

struct index {
    std::vector<box> fine, coarse;
    std::vector<score> upper, mid, exact, bounds;
    std::vector<int> candidates, groups;
    std::array<int, keep> selected{};
    std::array<float, group*dim> anchor{};
    int built = 0, last = -1, age = 0;
    uint64_t queries = 0, refreshes = 0, hits = 0, bytes = 0;
    bool uncertain = false;
    uint64_t epoch = 0;

    explicit index(int blocks) : fine(blocks), coarse((blocks+fanout-1)/fanout) {
        upper.reserve(blocks);
        mid.reserve(blocks);
        exact.reserve(blocks);
        bounds.reserve(coarse.size());
        candidates.reserve(2*blocks);
        groups.reserve(2*coarse.size());
    }

    float shortlist(const std::vector<box> & boxes, int count, const float * q,
                   const std::vector<int> * parents, int limit, std::vector<int> & ids) {
        upper.clear();
        mid.clear();
        auto add = [&](int b) {
            float u = -INFINITY, m = -INFINITY;
            for (int g = 0; g < group; ++g) {
                auto r = boxes[b].rank(q + g*dim);
                u = std::max(u, r.first);
                m = std::max(m, r.second);
            }
            upper.push_back({u, b});
            mid.push_back({m, b});
        };
        if (!parents) {
            for (int b = 0; b < count; ++b) add(b);
        } else {
            for (int p : *parents)
                for (int b = p*fanout; b < std::min(count, (p+1)*fanout); ++b) add(b);
        }
        ids.clear();
        float cutoff = INFINITY;
        for (auto * channel : { &upper, &mid }) {
            int n = std::min<int>(limit, channel->size());
            std::partial_sort(channel->begin(), channel->begin()+n, channel->end());
            cutoff = std::min(cutoff, n == limit ? (*channel)[n-1].value : -INFINITY);
            for (int i = 0; i < n; ++i) ids.push_back((*channel)[i].id);
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        }
        return cutoff;
    }

    template<class Read>
    void update(int end, const float * q, int pos, int nq, uint64_t generation,
                const config & cfg, const Read & read) {
        ++queries;
        const int count = (end-sink)/block;
        const bool discontinuity = last != pos || epoch != generation || count < built;
        if (discontinuity) built = 0;
        epoch = generation;
        last = pos + nq;
        float k[dim];
        for (; built < count && !cfg.scan; ++built) {
            box & b = fine[built];
            b.init();
            for (int t = 0; t < block; ++t) {
                read(sink + built*block+t, k);
                b.extend(k, k);
            }
            box & s = coarse[built/fanout];
            if (!(built%fanout)) s.init();
            s.extend(b.lo, b.hi);
        }
        bool refresh = cfg.scan || discontinuity || nq > 1 || age >= (cfg.refresh ? cfg.refresh : 32);
        if (!refresh && cfg.refresh == 0) {
            for (int g = 0; g < group; ++g) {
                float aa = 0, ab = 0, bb = 0;
                for (int d = g*dim; d < (g+1)*dim; ++d) {
                    aa += q[d]*q[d];
                    ab += q[d]*anchor[d];
                    bb += anchor[d]*anchor[d];
                }
                if (ab < 0.90f*std::sqrt(aa*bb) || aa*bb == 0) refresh = true;
            }
            if (uncertain && age >= 8) refresh = true;
        }
        if (!refresh) {
            ++hits;
            ++age;
            return;
        }
        ++refreshes;
        age = 1;
        std::copy_n(q, group*dim, anchor.data());
        candidates.clear();
        if (cfg.scan) {
            for (int b = 0; b < count; ++b) candidates.push_back(b);
        } else {
            shortlist(coarse, (count+fanout-1)/fanout, q, nullptr, 8, groups);
            bounds = upper;
            const float cutoff = shortlist(fine, count, q, &groups, keep*2, candidates);
            // A super-box bounds both fine channels. A loose box may make
            // the second pass visit all fine boxes, but never silently drop
            // a competitive branch just because the super shortlist filled.
            const size_t initial = groups.size();
            for (const auto & s : bounds) {
                if (s.value >= cutoff && !std::binary_search(groups.begin(), groups.begin()+initial, s.id)) {
                    groups.push_back(s.id);
                }
            }
            if (groups.size() != initial) shortlist(fine, count, q, &groups, keep*2, candidates);
        }
        exact.clear();
        // Rank a page by the maximum dequantized QK score over its tokens
        // and the three query heads sharing this KV head.
        for (int b : candidates) {
            float best = -INFINITY;
            for (int t = 0; t < block; ++t) {
                read(sink + b*block+t, k);
                for (int g = 0; g < group; ++g) {
                    double dot = 0;
                    for (int d = 0; d < dim; ++d) dot += double(q[g*dim+d])*k[d];
                    best = std::max(best, float(dot));
                }
            }
            exact.push_back({best, b});
        }
        GGML_ASSERT(exact.size() >= keep);
        std::partial_sort(exact.begin(), exact.begin()+std::min<size_t>(keep+1,exact.size()), exact.end());
        uncertain = exact.size() > keep && exact[keep-1].value - exact[keep].value < 0.02f*std::abs(exact[0].value);
        for (int i = 0; i < keep; ++i) selected[i] = exact[i].id;
        std::sort(selected.begin(), selected.end());
    }
};

struct layer {
    config cfg;
    std::vector<index> by_head;
    std::atomic<uint64_t> generation{1};
    int slot;
    explicit layer(const config & c, int il, int capacity) : cfg(c), slot(il) {
        if (cfg.sparse) {
            by_head.reserve(heads);
            for (int i = 0; i < heads; ++i) by_head.emplace_back(capacity/block);
        }
    }
    ~layer() {
        uint64_t q = 0, r = 0, h = 0, b = 0;
        for (auto & idx : by_head) {
            q += idx.queries;
            r += idx.refreshes;
            h += idx.hits;
            b += idx.bytes;
        }
        if (q) std::fprintf(stderr, "HKV slot=%d head_queries=%llu refresh=%llu reuse=%llu packed_bytes=%llu ssd_write=0\n",
                slot, (unsigned long long)q, (unsigned long long)r, (unsigned long long)h, (unsigned long long)b);
    }
};

// A contiguous causal tail means all selected pages are older than the
// relative-bias extent. Keep every position within that extent unchanged.
// The first query alone chooses the shared pages. Later queries must never
// affect an earlier row, even indirectly via the shared selection.
inline void gather(ggml_tensor * dst, int ith, int nth, void * opaque) {
    auto & state = *static_cast<layer *>(opaque);
    const ggml_tensor * k = dst->src[0], * v = dst->src[1], * q = dst->src[2];
    const int pos = int(*static_cast<const int64_t *>(dst->src[3]->data));
    const int tail = int(dst->ne[1]) - sink - recall;
    const int end = int(k->ne[2]) - tail;
    GGML_ASSERT(end >= sink + recall && end + 1024 <= pos);
    auto decode = ggml_get_type_traits(k->type)->to_float;
    for (int h = ith; h < heads; h += nth) {
        index & idx = state.by_head[h];
        float query[group*dim];
        for (int g = 0; g < group; ++g) {
            std::memcpy(query+g*dim, (const char *)q->data+(h*group+g)*q->nb[1], dim*sizeof(float));
        }
        idx.update(end, query, pos, int(q->ne[2]), state.generation.load(), state.cfg, [&](int row, float * out) {
            decode((const char *)k->data + row*k->nb[2] + h*k->nb[1], out, dim);
        });
        for (int plane = 0; plane < 2; ++plane) {
            const ggml_tensor * src = plane ? v : k;
            const auto * in = (const char *)src->data + h*src->nb[1];
            auto * out = (char *)dst->data + plane*dst->nb[2] + h*src->nb[1];
            for (int r = 0; r < dst->ne[1]; ++r) {
                int from = r;
                if (r >= sink + recall) from = end + r - sink - recall;
                else if (r >= sink) from = sink + idx.selected[(r-sink)/block]*block + (r-sink)%block;
                std::memcpy(out + r*dst->nb[1], in + from*src->nb[2], src->nb[1]);
            }
            idx.bytes += dst->ne[1]*src->nb[1];
        }
    }
}
} // namespace hkv
