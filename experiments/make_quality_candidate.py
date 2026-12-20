import importlib.util
from pathlib import Path
root=Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location('router_config',root/'ModelRouter/configure.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
models=mod.presets()
for name in ['glm-4.7-flash','gpt-oss-20b','qwen3-coder-30b-a3b-instruct']:
    models[name].update({'cache-type-k':'q4_0','cache-type-v':'q4_0','fit-target':'256','ubatch-size':'512'})
for name in ['gemma-4-12b-it','qwen3.5-9b']:
    models[name].update({'cache-type-k':'q8_0','cache-type-v':'q8_0'})
(root/'experiments/models-quality-q8-candidate.ini').write_text(mod.render(models),encoding='utf-8')
