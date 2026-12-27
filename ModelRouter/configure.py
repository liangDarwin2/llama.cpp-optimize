"""Generate local presets once at startup; never write model/KV/state data."""
import argparse
import os
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
MODEL_DIR = Path(r'C:\Users\liang\Downloads\gguf')
TEMPLATE = Path(r'C:\Users\liang\llama-config\qwen35-patched.jinja')
DS9_DIR = 'deepseek-v41-flash-1017-distill-9b'
DS9 = 'deepseek-v4.1-flash-1017-distill-qwen-9b'
BONSAI_FILE = 'Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf'
BONSAI_STEM = Path(BONSAI_FILE).stem.lower()
INKLING_IQ2_FILE = 'Inkling-2-Mini-AD-IQ2_XXS.gguf'
INKLING_IQ2_256K = 'inkling-2-mini-ad-256k'
MUSE15 = 'muse-glimmer-1.5-30b'
MUSE15_IQ2 = MUSE15 + '-iq2-xxs'
PULI_FILE = 'Loyal-Puli-1.5-30B-TQ1_G.gguf'
MUSE_FILES = {
    'muse-glimmer-30b': 'Muse-Glimmer-30B-UD-IQ2_XXS.gguf',
    'muse-glimmer-1.5-30b': 'Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf',
}

def model_name(stem):
    name=stem.lower()
    if name == BONSAI_STEM:
        return 'qwen3.8-27b'
    name=re.sub(r'-(?:ud-)?(?:iq\d|q\d|tq\d|ptq\d|bf16|f16|mxfp4).*$', '', name)
    if name.startswith('meta-llama-'):
        name=name.removeprefix('meta-').removesuffix('-hf')
    return name

def inkling_iq2_256k(path):
    if path.name != INKLING_IQ2_FILE:
        raise ValueError('Unexpected Inkling IQ2_XXS filename')
    # Mirror hkv-lite-256k.ps1. The router checks VRAM at each worker launch.
    ubatch = '1024' if os.environ.get('LLAMA_INKLING_IQ2_LOW_VRAM') == '1' else '2048'
    return {'model': str(path.resolve()), 'fit': 'off', 'n-gpu-layers': '99',
            'alias': INKLING_IQ2_256K, 'ctx-size': '262144', 'fit-ctx': '262144',
            'override-tensor': r'blk\.(0|1|2|3|4|5|13|14|15|16|17|18|19|20|21|22|23)\.ffn_(gate_up|down)_exps=CPU',
            'hkv-mode': 'ram-only', 'hkv-layers': '1', 'hkv-ram-mib': '1792',
            'hkv-pin-mib': '320', 'hkv-policy': 'full', 'hkv-refresh': '0',
            'cache-prompt': 'true', 'context-shift': 'false',
            'cache-type-k': 'q4_0', 'cache-type-v': 'q4_0', 'ctx-checkpoints': '2',
            'batch-size': '2048', 'ubatch-size': ubatch, 'no-host': 'false',
            'env-attn-rot-disable': '0', 'env-require-pinned': '0', 'env-prism-q4-fa': '0',
            'env-trim-mapped-experts': '0', 'env-inkling-banded': '1',
            'temp': '1.0', 'top-p': '1.0', 'top-k': '0', 'min-p': '0'}

def add_puli(public, model_dir):
    path = model_dir / 'loyal-puli' / PULI_FILE
    if not path.is_file():
        return
    if MUSE15 in public:
        old = public[MUSE15]
        alias = MUSE15_IQ2 if Path(old['model']).name == MUSE_FILES[MUSE15] else Path(old['model']).stem.lower()
        if alias in public:
            raise ValueError(f'Duplicate preset: {alias}')
        public[alias] = dict(old, alias=alias)
    public[MUSE15] = {
        'model': str(path.resolve()), 'alias': MUSE15, 'fit': 'off', 'n-gpu-layers': '99',
        'ctx-size': '131072', 'fit-ctx': '131072', 'ctx-checkpoints': '0',
        'cache-type-k': 'q4_0', 'cache-type-v': 'q4_0', 'batch-size': '2048', 'ubatch-size': '512',
        'override-tensor': r'^output\.weight$=CPU', 'no-host': 'true',
        'env-attn-rot-disable': '0', 'env-require-pinned': '0',
        'env-inkling-banded': '0', 'env-prism-q4-fa': '1',
    }

def presets(model_dir=MODEL_DIR):
    result = {}
    inkling = model_dir / 'inkling-2-mini' / 'Inkling-2-Mini-UD-Q2_K_XL.gguf'
    paths = list(model_dir.glob('*.gguf'))
    if inkling.is_file():
        # Prefer the dedicated copy over an old file with the same name.
        paths = [p for p in paths if p.name.lower() != inkling.name.lower()]
        paths.append(inkling)
    for path in sorted(paths, key=lambda p: p.name.lower()):
        if path.name.lower().startswith('mmproj-'):
            continue
        shard = re.search(r'-(\d{5})-of-\d{5}\.gguf$', path.name)
        if shard and shard[1] != '00001':
            continue
        name = path.stem
        if path.name == INKLING_IQ2_FILE:
            result[name] = inkling_iq2_256k(path)
            continue
        if any(c in name for c in '\r\n[]'):
            raise ValueError(f'Invalid preset name: {name!r}')
        opts = {'model': str(path.resolve()), 'fit': 'on', 'fit-target': '1024', 'fit-ctx': '65536',
                'cache-type-k': 'q4_0', 'cache-type-v': 'q4_0', 'batch-size': '2048', 'ubatch-size': '512',
                'no-host': 'true', 'env-attn-rot-disable': '0', 'env-require-pinned': '0',
                'env-inkling-banded': '0', 'env-prism-q4-fa': '0'}
        low = name.lower()
        if low == BONSAI_STEM:
            if not TEMPLATE.is_file():
                raise FileNotFoundError(f'Bonsai chat template missing: {TEMPLATE}')
            opts.update({'alias': 'qwen3.8-27b', 'fit': 'off', 'n-gpu-layers': '99',
                         'batch-size': '512', 'ubatch-size': '256', 'no-host': 'false',
                         'ctx-checkpoints': '1', 'no-cache-idle-slots': 'true',
                         'reasoning': 'auto', 'reasoning-effort': 'default', 'reasoning-format': 'deepseek',
                         'chat-template-file': str(TEMPLATE), 'env-attn-rot-disable': '1', 'env-require-pinned': '1'})
        elif low.startswith('inkling-2-mini-ud-q2_k_xl'):
            opts.update({'alias': 'inkling-2-mini', 'fit': 'off', 'n-gpu-layers': '99',
                         'override-tensor': r'blk\.([0-6]|9|1[89]|2[0-3])\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU',
                         'ctx-size': '131072', 'fit-ctx': '131072', 'ctx-checkpoints': '2',
                         'cache-type-k': 'q4_0', 'cache-type-v': 'q4_0', 'no-host': 'false',
                         'env-trim-mapped-experts': '1',
                         'env-inkling-banded': '1', 'temp': '1.0', 'top-p': '1.0', 'top-k': '0', 'min-p': '0'})
            if path == inkling:
                # All three visits to the loop core (6..17) use GPU experts.
                opts['override-tensor'] = r'blk\.([0-5]|1[89]|2[0-3])\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU'
                projector = path.with_name('mmproj-F16.gguf')
                if projector.is_file():
                    # Reserve VRAM for the 128K KV cache. Bound CPU vision scratch space.
                    opts.update({'mmproj': str(projector.resolve()), 'mmproj-offload': 'false',
                                 'image-max-tokens': '512'})
                else:
                    print(f'Inkling text only: missing {projector}')
        elif low.startswith('glm-4.7-flash'):
            opts.update({'alias': 'glm-4.7-flash', 'fit-target': '256', 'ubatch-size': '1024'})
        elif low.startswith('gpt-oss-20b'):
            opts.update({'alias': 'gpt-oss-20b', 'ctx-size': '131072', 'fit-ctx': '131072',
                         'fit-target': '256', 'ubatch-size': '1024', 'env-trim-mapped-experts': '1'})
        elif model_name(name) == 'lfm3-1.7b':
            opts.update({'ctx-size': '262144', 'fit-ctx': '262144',
                         'cache-type-k': 'q8_0', 'cache-type-v': 'q8_0'})
        elif low.startswith('qwen3-coder-30b-a3b'):
            opts.update({'fit-target': '128', 'batch-size': '512', 'ubatch-size': '128'})
        elif low.startswith('qwen3.6-35b-a3b'):
            opts.update({'fit-target': '128', 'batch-size': '1024', 'ubatch-size': '1024',
                         'env-trim-mapped-experts': '1'})
        if low.startswith('ternary-bonsai') and low != BONSAI_STEM:
            opts['child-engine'] = 'prism'
        canonical=model_name(name)
        opts['alias']=canonical
        result[name] = opts
    # Prefer the dedicated Inkling pair, otherwise keep the newest quantization.
    inkling_path = str(inkling.resolve())
    grouped={}
    for stem,opts in result.items():grouped.setdefault(opts['alias'],[]).append((stem,opts))
    public={}
    for alias,items in grouped.items():
        items.sort(key=lambda item: (item[1]['model'] == inkling_path or Path(item[1]['model']).name == BONSAI_FILE,
                                     Path(item[1]['model']).stat().st_mtime_ns), reverse=True)
        for i,(stem,opts) in enumerate(items):
            key=alias if i==0 else stem.lower()
            if i:opts['alias']=key
            if key == 'qwen3.8-27b' and Path(opts['model']).name == BONSAI_FILE:
                opts.update({'ctx-size': '65536', 'fit-ctx': '65536', 'ctx-checkpoints': '0',
                             'batch-size': '1024', 'ubatch-size': '512'})
            if MUSE_FILES.get(key) == Path(opts['model']).name:
                # All attention and KV stay on CUDA. Leave extra VRAM headroom
                # for the 1.5 export by placing FFNs 35-51 on CPU (0-12 on v1).
                cpu_ffn = r'(3[5-9]|4[0-9]|5[01])' if key == 'muse-glimmer-1.5-30b' else r'([0-9]|1[0-2])'
                opts.update({'ctx-size': '131072', 'fit-ctx': '131072', 'fit': 'off',
                             'fit-target': '256', 'n-gpu-layers': '99',
                             'override-tensor': rf'^output\.weight$=CPU,blk\.{cpu_ffn}\.ffn_(gate|up|down)\.weight=CPU',
                             'ubatch-size': '256', 'ctx-checkpoints': '1',
                             # Seven guesses plus the sampled token fit the Muse 2 x 4 verification kernel.
                             'spec-type': 'ngram-simple', 'spec-ngram-simple-size-n': '6',
                             'spec-ngram-simple-size-m': '7'})
            if key == 'glm-4.7-flash':
                opts.update({'ctx-size': '131072', 'fit-ctx': '131072', 'fit-target': '128',
                             'ubatch-size': '1024', 'env-trim-mapped-experts': '1'})
            public[key]=opts
    # Pair only the dedicated 9B export with the projector in its own directory.
    ds9 = model_dir / DS9_DIR / 'DeepSeek-V4.1-Flash-1017-Distill-Qwen-9B-Q4_K_M.gguf'
    if ds9.is_file() and DS9 not in public:
        opts = {'model': str(ds9.resolve()), 'alias': DS9, 'fit': 'on', 'fit-target': '384',
                'ctx-size': '131072', 'fit-ctx': '131072', 'ctx-checkpoints': '1',
                'temp': '1.0', 'top-p': '0.95', 'top-k': '20', 'min-p': '0.0',
                'presence-penalty': '1.5', 'repeat-penalty': '1.0',
                'cache-type-k': 'q4_0', 'cache-type-v': 'q4_0', 'batch-size': '2048',
                'ubatch-size': '256', 'no-host': 'true', 'env-attn-rot-disable': '0',
                'env-require-pinned': '0', 'env-inkling-banded': '0', 'env-prism-q4-fa': '0'}
        projector = ds9.with_name('mmproj-F16.gguf')
        if projector.is_file():
            opts.update({'mmproj': str(projector.resolve()), 'mmproj-offload': 'false',
                         'image-max-tokens': '512'})
        else:
            print(f'{DS9} text only: missing {projector}')
        public[DS9] = opts
    add_puli(public, model_dir)
    if not public:
        raise RuntimeError(f'No GGUF models in {model_dir}')
    return public

def render(models):
    common = {'ctx-size': '65536', 'parallel': '1', 'flash-attn': 'on', 'load-mode': 'mmap',
              'cache-ram': '0', 'ctx-checkpoints': '2', 'jinja': 'true', 'no-repack': 'true',
              'threads': '8', 'threads-batch': '8', 'cpu-mask': '5555', 'cpu-mask-batch': '5555',
              'cpu-strict': '1', 'cpu-strict-batch': '1', 'env-mmap-trim-gpu': '1', 'load-on-startup': 'false'}
    lines = ['version = 1', '']
    for name, opts in [('*', common), *models.items()]:
        lines.append(f'[{name}]')
        for k, v in opts.items():
            if '\n' in v or '\r' in v:
                raise ValueError('Multiline option not allowed')
            lines.append(f'{k} = {v}')
        lines.append('')
    return '\n'.join(lines)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=Path, default=MODEL_DIR)
    parser.add_argument('--output', type=Path, default=HERE/'models.ini')
    args = parser.parse_args()
    models = presets(args.model_dir)
    if INKLING_IQ2_256K in models:
        print(f'{INKLING_IQ2_256K}: context=262144, HorizonKV-Lite RAM-only, full history, vision=off')
    text = render(models)
    # Startup-only small configuration write; unchanged configuration is not rewritten.
    if not args.output.exists() or args.output.read_text(encoding='utf-8') != text:
        args.output.write_text(text, encoding='utf-8', newline='\n')
    print(f'{len(models)} local models; default context=65536; at most one resident model.')
    if 'qwen3.8-27b' in models:
        print('Bonsai 2.5 27B: context={}'.format(models['qwen3.8-27b'].get('ctx-size', '65536')))
    for name in MUSE_FILES:
        if name in models:
            print(f"{name}: context={models[name].get('ctx-size', '65536')}")
    if MUSE15_IQ2 in models:
        print(f"{MUSE15}: Loyal Puli TQ1_G, IQ2_XXS alias={MUSE15_IQ2}")
    if DS9 in models:
        opts = models[DS9]
        print(f"{DS9}: context={opts.get('ctx-size', '65536')}, vision={'CPU' if 'mmproj' in opts else 'off'}")
    if 'glm-4.7-flash' in models:
        print('GLM 4.7 Flash: context={}'.format(models['glm-4.7-flash']['ctx-size']))
    if 'gpt-oss-20b' in models:
        opts = models['gpt-oss-20b']
        print('GPT-OSS 20B: context={}'.format(opts['ctx-size']))
    if 'inkling-2-mini' in models:
        opts = models['inkling-2-mini']
        print('Inkling 2 Mini: context={}, vision={}'.format(
            opts.get('ctx-size', '65536'), 'CPU' if 'mmproj' in opts else 'off'))
