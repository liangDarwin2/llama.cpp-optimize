#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

// Paired teacher-forcing experiment. Keep all logits in memory. No prompt,
// generated text, KV snapshot or file other than the named GGUF is needed.
static void set_option(const char * k, const char * v) {
#ifdef _WIN32
    if (_putenv_s(k, v)) throw std::runtime_error(k);
#else
    if (setenv(k, v, 1)) throw std::runtime_error(k);
#endif
}

using logits = std::vector<float>;
constexpr int default_prompt = 5120, samples = 64;
constexpr int long_prompt = 127*2048;

static std::vector<logits> evaluate(llama_model * model, const std::vector<llama_token> & ids,
        const char * mode, const char * policy, ggml_type type, bool one_slot = false,
        int steps = samples, bool pin = true, int ubatch = 512, int prompt = default_prompt) {
    set_option("LLAMA_HKV_MODE", mode);
    set_option("LLAMA_HKV_POLICY", policy);
    set_option("LLAMA_HKV_LAYERS", one_slot ? "1" : "4");
    set_option("LLAMA_HKV_PIN_MIB", one_slot && pin ? "320" : "0");
    auto cp = llama_context_default_params();
    const bool long_run = prompt == long_prompt;
    cp.n_ctx = long_run ? 262144 : 8192;
    cp.n_threads = cp.n_threads_batch = 8;
    // Compare only the physical microbatch. Both Prefill variants receive
    // the same 2048-token logical batches, output positions and teacher tokens.
    const int batch_size = ubatch == 512 ? 512 : 2048;
    cp.n_ubatch = ubatch;
    cp.n_batch = batch_size;
    if (prompt % batch_size || prompt + steps > (int) cp.n_ctx) throw std::runtime_error("test shape");
    cp.n_outputs_max = 2;
    cp.swa_full = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = type;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) throw std::runtime_error("context creation");
    auto * batch = llama_batch_ext_init(ctx);
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto get = [&](int i) {
        auto * l = llama_get_logits_ith(ctx, i);
        if (!l || !std::all_of(l, l+vocab, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("invalid logits");
        return logits(l, l+vocab);
    };
    auto run = [&](int pos, int n, bool perturb) {
        llama_batch_ext_clear(batch);
        for (int j = 0; j < n; ++j) {
            llama_pos p = pos+j;
            int i = llama_batch_ext_add_token(batch, 0, perturb && p > prompt-batch_size ? ids[p-123] : ids[p]);
            if (i < 0 || !llama_batch_ext_set_pos(batch, i, &p) ||
                !llama_batch_ext_set_output_logits(batch, i, j == n-1 || p == prompt-batch_size))
                throw std::runtime_error("batch");
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) throw std::runtime_error("inference");
    };
    using clock = std::chrono::steady_clock;
    auto start = clock::now();
    for (int i = 0; i < prompt; i += batch_size) {
        run(i, batch_size, false);
        if (long_run && ((i + batch_size) % 8192 == 0 || i + batch_size == prompt)) {
            llama_synchronize(ctx);
            double elapsed = std::chrono::duration<double>(clock::now()-start).count();
            std::printf("HKV quality ub=%d pp=%d/%d avg=%.2f t/s\n",
                        ubatch, i+batch_size, prompt, (i+batch_size)/elapsed);
            std::fflush(stdout);
        }
    }
    auto first = get(0);
    auto boundary = clock::now();
    std::vector<logits> result;
    result.push_back(get(-1));
    for (int i = 1; i < steps; ++i) {
        run(prompt+i-1, 1, false);
        result.push_back(get(-1));
        if (long_run && (i % 32 == 0 || i == steps-1)) {
            double elapsed = std::chrono::duration<double>(clock::now()-boundary).count();
            std::printf("HKV quality ub=%d tg=%d/%d avg=%.2f t/s\n", ubatch, i, steps-1, i/elapsed);
            std::fflush(stdout);
        }
    }
    double pp = std::chrono::duration<double>(boundary-start).count();
    double tg = std::chrono::duration<double>(clock::now()-boundary).count();
    std::printf("HKV %s/%s slots=%d pin_budget=%d ub=%d pp%d=%.2f tg%d=%.2f t/s (logit copy included)\n",
        mode, policy, one_slot ? 1 : 4, one_slot && pin ? 320 : 0, ubatch, prompt, prompt/pp, steps-1, (steps-1)/tg);
    std::fflush(stdout);
    if (std::string(policy) == "chunk" || (ubatch == 2048 && !long_run)) {
        llama_memory_clear(llama_get_memory(ctx), false);
        for (int i = 0; i < prompt; i += batch_size) run(i, batch_size, true);
        auto replay = get(0);
        float worst = 0;
        for (int j = 0; j < vocab; ++j) worst = std::max(worst, std::abs(first[j]-replay[j]));
        std::printf("HKV future perturbation max_logit_delta=%.8g\n", worst);
        if (worst > 1e-4f) throw std::runtime_error("causality regression");
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    return result;
}

static double logz(const logits & x) {
    auto m = *std::max_element(x.begin(), x.end());
    double sum = 0;
    for (double v : x) sum += std::exp(v-m);
    return m + std::log(sum);
}

int main(int argc, char ** argv) try {
    const bool long_run = argc == 4 && std::string(argv[3]) == "--compare-prefill-256k";
    const bool prefill = long_run || (argc == 4 && std::string(argv[3]) == "--compare-prefill");
    const bool paired = prefill || (argc == 4 && std::string(argv[3]) == "--compare-layouts");
    const int prompt = long_run ? long_prompt : prefill ? 6144 : default_prompt;
    if ((argc != 3 && !paired) || (std::string(argv[2]) != "q4_0" && std::string(argv[2]) != "q8_0")) return 2;
    ggml_backend_load_all();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;
    llama_model_tensor_buft_override cpu[] = {
        { R"(blk\.(0|1|2|3|4|5|15|16|17|18|19|20|21|22|23)\.ffn_(gate_up|down)_exps)", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr }
    };
    const char * fast_experts = R"(blk\.(0|1|2|3|4|5|13|14|15|16|17|18|19|20|21|22|23)\.ffn_(gate_up|down)_exps)";
    if (prefill) cpu[0].pattern = fast_experts;
    mp.tensor_buft_overrides = cpu;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    std::string text;
    for (int i = 0; i < (long_run ? 16000 : 500); ++i) {
        text += "namespace module_" + std::to_string(i) + " { int limit(int n) { return n < " +
            std::to_string(i*37%251) + " ? n : 0; } }\n";
    }
    std::vector<llama_token> ids(text.size()+16);
    int n = llama_tokenize(llama_model_get_vocab(model), text.data(), int(text.size()), ids.data(), int(ids.size()), true, false);
    const int steps = paired ? 256 : samples;
    std::vector<int> probes;
    if (n < prompt+steps) throw std::runtime_error("input too short");
    if (paired || !std::getenv("LLAMA_HKV_REPEAT_TEST")) {
        const std::string tail =
            "\n// file: src/registry.cpp\n"
            "std::optional<Entry> Registry::lookup(std::string_view key) const {\n"
            "    std::shared_lock guard(mutex_);\n"
            "    auto it = records_.find(key);\n"
            "    if (it == records_.end() || it->second.expires_at <= Clock::now()) {\n"
            "        return std::nullopt;\n"
            "    }\n"
            "    return it->second;\n"
            "}\n"
            "// file: tests/lookup.cpp\n"
            "TEST(Registry, ExpiredEntryIsHidden) {\n"
            "    Registry registry;\n"
            "    registry.insert(\"queue\", Entry{.limit = module_14::limit(57), .expires_at = Clock::now()});\n"
            "    EXPECT_FALSE(registry.lookup(\"queue\").has_value());\n"
            "}\n"
            "// file: tools/snapshot.cpp\n"
            "auto snapshot(const Registry & r, std::span<const std::string> keys) {\n"
            "    std::map<std::string, Entry> result;\n"
            "    for (const auto & key : keys) {\n"
            "        if (auto found = r.lookup(key)) result.emplace(key, *found);\n"
            "    }\n"
            "    return result;\n"
            "}\n"
            "// file: tools/export.py\n"
            "def export_records(registry, clock, writer):\n"
            "    active = {key: item.limit for key, item in registry.items() if item.expires_at > clock()}\n"
            "    writer.write(json.dumps(active, sort_keys=True))\n"
            "    return len(active)\n"
            "# Compare the count before replacing the public snapshot.\n"
            "assert export_records(records, now, stream) == 7\n"
            "def summarize(entries):\n"
            "    values = [item.limit for item in entries if item.enabled]\n"
            "    return {'count': len(values), 'total': sum(values), 'max': max(values, default=0)}\n"
            "def test_empty():\n"
            "    assert summarize([]) == {'count': 0, 'total': 0, 'max': 0}\n";
        const int start = long_run ? prompt : prompt-40;
        n = llama_tokenize(llama_model_get_vocab(model), tail.data(), int(tail.size()),
                           ids.data()+start, int(ids.size())-start, false, false);
        if (n < prompt-start+steps) throw std::runtime_error("test tail too short");
    }
    if (long_run) {
        // Three next-token retrieval probes at known depths, followed by
        // the same code continuation in both runs. No external text or KV.
        auto encode = [&](const std::string & s) {
            std::vector<llama_token> out(s.size()+16);
            int count = llama_tokenize(llama_model_get_vocab(model), s.data(), int(s.size()), out.data(),
                                       int(out.size()), false, false);
            if (count <= 0) throw std::runtime_error("probe tokenization");
            out.resize(count);
            return out;
        };
        const char * names[] = { "orchid_shard", "cedar_shard", "quartz_shard" };
        const char * values[] = { "7", "3", "8" };
        auto prefix = encode("\n// Verify the three shard constants defined above.\nstatic_assert(orchid_shard == ");
        std::vector<llama_token> suffix;
        for (int i = 0; i < 3; ++i) {
            auto decl = encode("\ninline constexpr int " + std::string(names[i]) + " = " + values[i] + ";\n");
            std::copy(decl.begin(), decl.end(), ids.begin()+prompt*(1+4*i)/10);
            probes.push_back(int(suffix.size()));
            auto digit = encode(values[i]);
            if (digit.size() != 1) throw std::runtime_error("probe value must be one token");
            suffix.push_back(digit.front());
            auto next = encode(i < 2 ? ");\nstatic_assert(" + std::string(names[i+1]) + " == " : ");\n");
            suffix.insert(suffix.end(), next.begin(), next.end());
        }
        // Move the entire code tail after the probes, keeping its initial context.
        std::copy(prefix.begin(), prefix.end(), ids.begin()+prompt-prefix.size());
        ids.insert(ids.begin()+prompt, suffix.begin(), suffix.end());
    }
    const auto type = std::string(argv[2]) == "q8_0" ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_0;
    auto ref = evaluate(model, ids, paired ? "ram-only" : "off", "full", type, prefill, steps,
                        true, prefill ? 1024 : 512, prompt);
    const std::vector<std::string> policies = prefill ?
            std::vector<std::string>{"reference", "prefill-2048"} : paired ?
            std::vector<std::string>{"reference", "decode-layout"} :
            std::vector<std::string>{"off", "full", "decode", "chunk"};
    for (const auto & name : policies) {
        const char * policy = name.c_str();
        if (name == "decode-layout" || name == "prefill-2048") {
            llama_model_free(model);
            cpu[0].pattern = fast_experts;
            model = llama_model_load_from_file(argv[1], mp);
            if (!model) return 2;
        }
        const bool baseline = name == "off" || name == "reference";
        std::vector<logits> candidate;
        if (!baseline) candidate = evaluate(model, ids, "ram-only", paired ? "full" : policy, type, paired,
                                            steps, true, prefill ? 2048 : 512, prompt);
        const auto & rows = baseline ? ref : candidate;
        double kl = 0, nll = 0;
        int agree = 0;
        for (int i = 0; i < steps; ++i) {
            const auto & a = ref[i];
            const auto & b = rows[i];
            double za = logz(a), zb = logz(b);
            nll += zb-b[ids[prompt+i]];
            agree += (std::max_element(a.begin(),a.end())-a.begin()) ==
                     (std::max_element(b.begin(),b.end())-b.begin());
            for (size_t j = 0; j < a.size(); ++j)
                kl += std::exp(a[j]-za)*((a[j]-za)-(b[j]-zb));
        }
        std::printf("HKV %s %s PPL=%.6f KL=%.9g top1=%d/%d\n", argv[2], policy,
            std::exp(nll/steps), kl/steps, agree, steps);
        for (size_t j = 0; j < probes.size(); ++j) {
            const int i = probes[j];
            const auto & row = rows.at(i);
            const auto target = ids[prompt+i];
            const auto rank = 1 + std::count_if(row.begin(), row.end(), [&](float s) {return s > row[target];});
            std::printf("HKV %s depth=%d%% rank=%d target_p=%.6f\n", policy, int(10+40*j),
                        int(rank), std::exp(row[target]-logz(row)));
        }
        std::fflush(stdout);
        if (name == "decode-layout") {
            // Drop the touched mmap working set before creating another
            // context. Keep the RAM safety floor and expert placement fixed.
            ref.clear();
            llama_model_free(model);
            model = llama_model_load_from_file(argv[1], mp);
            if (!model) return 2;
            auto pageable = evaluate(model, ids, "ram-only", "full", type, true, steps, false);
            float worst = 0;
            for (int i = 0; i < steps; ++i) {
                for (size_t j = 0; j < rows[i].size(); ++j) {
                    worst = std::max(worst, std::abs(rows[i][j]-pageable[i][j]));
                }
            }
            std::printf("HKV pin vs pageable rows=%d max_logit_delta=%.8g\n", steps, worst);
            if (worst > 1e-4f) throw std::runtime_error("pinned transport regression");
        }
    }
    llama_model_free(model);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "HKV check failed: %s\n", e.what());
    return 1;
}
