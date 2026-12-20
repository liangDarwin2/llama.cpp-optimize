import importlib.util
import argparse
from pathlib import Path
root=Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location('router_config',root/'ModelRouter/configure.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
models=mod.presets()
ap=argparse.ArgumentParser()
ap.add_argument('--reserve',default='512')
ap.add_argument('--ubatch',default='512')
ap.add_argument('--output',default='models-moe-q4-candidate.ini')
args=ap.parse_args()
for name in ['glm-4.7-flash','gpt-oss-20b','qwen3-coder-30b-a3b-instruct']:
    models[name].update({'cache-type-k':'q4_0','cache-type-v':'q4_0','fit-target':args.reserve,'ubatch-size':args.ubatch})
(root/'experiments'/args.output).write_text(mod.render(models),encoding='utf-8')
