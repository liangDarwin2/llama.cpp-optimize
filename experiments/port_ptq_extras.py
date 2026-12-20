from pathlib import Path
import re
exec((Path(__file__).parent/'port_ptq_core.py').read_text(encoding='utf-8').split("f='ggml/include/ggml.h'")[0])
f='tests/test-cuda-host-buffer.cpp'; write(f,read(S/f))
f='tests/CMakeLists.txt'; s=read(S/f); block=s[s.index('if (GGML_CUDA)'):s.index('\nendif()')+8]
insert(f,'llama_add_compile_flags()',block)
f='src/llama-quant.cpp'
replace(f,'        case GGML_TYPE_Q2_0:', '        case GGML_TYPE_PTQ1_0:\n        case GGML_TYPE_Q2_0:')
replace(f,'ftype == LLAMA_FTYPE_MOSTLY_Q2_0)', 'ftype == LLAMA_FTYPE_MOSTLY_Q2_0 || ftype == LLAMA_FTYPE_MOSTLY_PTQ1_0)')
insert(f,'        case LLAMA_FTYPE_MOSTLY_Q2_0: return GGML_TYPE_Q2_0;', '        case LLAMA_FTYPE_MOSTLY_PTQ1_0: return GGML_TYPE_PTQ1_0;')
# We do not run the quantizer on user weights. Preserve the source safety requirement
# when the new output type is explicitly requested through the quantization API.
s=read(T/f)
idx=s.find('metadata[i].target_type')
print('quantizer metadata first occurrence',idx)

# A router preset must be able to scope the Bonsai environment to its own child.
# Only these four local deployment flags are accepted, not arbitrary process settings.
f='common/arg.cpp'
anchor='    // arguments below won\'t be treated as CLI args, only preset options'
block='''    // Local model-router deployment flags. Never alter the router's environment.
    for (const auto & env : {
            std::pair<const char *, const char *>("env-attn-rot-disable", "__PRESET_ENV_ATTN_ROT_DISABLE"),
            {"env-require-pinned", "__PRESET_ENV_REQUIRE_PINNED"},
            {"env-mmap-trim-gpu", "__PRESET_ENV_MMAP_TRIM_GPU"},
            {"env-inkling-banded", "__PRESET_ENV_INKLING_BANDED"}}) {
        args.push_back(common_arg(
            {env.first}, "0|1", "model child environment flag (preset only)",
            [](common_params &, const std::string &) { /* unused */ }
        ).set_env(env.second).set_preset_only());
    }
'''
insert(f,anchor,block)
f='tools/server/server-models.cpp'
anchor='        child_env.push_back(std::string(SERVER_ENV_ROUTER_PORT) + "=" + std::to_string(base_params.port));'
block='''        // Apply per-model flags to the child only; switching models must not leak
        // Bonsai's attention rotation policy into Inkling or other architectures.
        for (const auto & flag : {
                std::pair<const char *, const char *>("__PRESET_ENV_ATTN_ROT_DISABLE", "LLAMA_ATTN_ROT_DISABLE"),
                {"__PRESET_ENV_REQUIRE_PINNED", "GGML_CUDA_REQUIRE_PINNED"},
                {"__PRESET_ENV_MMAP_TRIM_GPU", "LLAMA_MMAP_TRIM_GPU"},
                {"__PRESET_ENV_INKLING_BANDED", "LLAMA_INKLING_BANDED"}}) {
            std::string value;
            if (inst.meta.preset.get_option(flag.first, value)) {
                if (value != "0" && value != "1") {
                    throw std::invalid_argument(std::string(flag.first) + " must be 0 or 1");
                }
                set_child_env(child_env, flag.second, value);
            }
        }
'''
insert(f,anchor,block)
print('Pinned tests, quant type mapping and scoped router environment added.')
