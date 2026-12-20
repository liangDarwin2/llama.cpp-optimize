'''Short, guarded in-memory n-gram comparisons using the deployed Muse engine.'''
import sys
from pathlib import Path
import hashlib, json, os, subprocess, time
import inkling_vision_check as check
from inkling_vision_check import root, router

sys.path.insert(0,str(router))
import configure

prompts = {
    'qa': 'Question: Why does a clear winter night often get colder than a cloudy night? Explain the physics in detail.\nAnswer: ',
    'code': 'from dataclasses import dataclass\n\n@dataclass\nclass Order:\n    sku: str\n    price: float\n    quantity: int\n    currency: str\n    sale_id: str\n    status: str\n    country: str\n\n    def to_dict(self):\n        return {\n            "sku": self.sku,\n            "price": self.price,\n',
    'copy': 'Copy this text exactly, without any changes.\nInput: The first train departed from the northern platform before sunrise. A passenger left a cotton umbrella on the bench. The station master turned on the lamps, checked the signal and walked back to the office. A notebook with a faded red cover was lying open on the desk beside an old clock.\nOutput: The first train departed from the northern',
}

def benchmark(label, ini, name, engine=router):
    env = dict(os.environ, CUDA_CACHE_DISABLE='1', LLAMA_MMAP_PREFETCH='0', LLAMA_ROUTER_BONSAI='1')
    for key in ('LLAMA_ARG_LOG_FILE','LLAMA_ARG_SLOT_SAVE_PATH','LLAMA_TRIM_MAPPED_EXPERTS'):
        env.pop(key,None)
    exe = engine/'bonsai/llama-server.exe'
    proc = subprocess.Popen([exe,'--models-preset',ini,'--models-max','1','--models-autoload',
        '--host','127.0.0.1','--port','18091'],env=env,stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
    guard = check.RouterChildGuard(proc,engine/'muse/llama-server.exe')
    guard.thread.start()
    results = dict(label=label,checks=[])
    try:
        for _ in range(60):
            if proc.poll() is not None:
                raise RuntimeError('router exited')
            try:
                models = check.request('v1/models')['data']
                break
            except OSError:
                time.sleep(.25)
        else:
            raise TimeoutError('local router not ready')
        assert name in [m['id'] for m in models]
        check.request('models/load',dict(model=name))
        for task,prompt in prompts.items():
            res=check.request('completion',dict(model=name,prompt=prompt,temperature=0,seed=42,
                cache_prompt=False,n_predict=48,ignore_eos=False))
            t=res['timings']
            assert not res.get('truncated') and t['cache_n']==0 and t['predicted_n']>0
            row=dict(action=task,timings=t,hash=hashlib.sha256(res['content'].encode()).hexdigest()[:16])
            print(label,row,flush=True)
            results['checks'].append(row)
    finally:
        try:
            if proc.poll() is None:
                check.request('models/unload',dict(model=name))
        finally:
            try:
                results['guard']=guard.finish()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(10)
    assert not results['guard']['error']
    (root/('mdec-'+label+'.json')).write_text(json.dumps(results,indent=2),encoding='utf8')

if sys.argv[1:]==['qa']:
    # Temporary hardlinks keep both versions isolated without copying model files or CUDA DLLs.
    import tempfile
    prompts = {'qa':prompts['qa'], 'zh':'问题：为什么海边城市的昼夜温差通常比内陆城市小？请从物理角度解释。\n回答：'}
    backup = router/'rollback-before-muse-decode'
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        ref = Path(tmp)
        for folder in ('muse','bonsai'):
            (ref/folder).mkdir()
            for f in (router/folder).iterdir():
                if f.suffix.lower() in ('.dll','.exe'):
                    old = backup/folder/f.name
                    os.link(old if old.exists() else f,ref/folder/f.name)
        for ver,tag in [('15','1.5-'),('10','')]:
            name='muse-glimmer-'+tag+'30b'
            benchmark('qa'+ver+'-before',backup/'models.ini',name,ref)
            benchmark('qa'+ver+'-after',router/'models.ini',name)
    sys.exit(0)

for job in sys.argv[1:]:
    ver,n,m=job.split(',')
    name='muse-glimmer-'+('1.5-' if ver=='15' else '')+'30b'
    opts=configure.presets()[name]
    for key in ('spec-type', 'spec-ngram-simple-size-n', 'spec-ngram-simple-size-m'):
        opts.pop(key,None)
    if int(n):
        opts.update({'spec-type':'ngram-simple','spec-ngram-simple-size-n':n,'spec-ngram-simple-size-m':m})
    label=f'ng{ver}-{n}-{m}'
    ini=root/('mdec-'+label+'.ini')
    ini.write_text(configure.render({name:opts}),encoding='utf8')
    benchmark(label,ini,name)
