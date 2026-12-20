"""Short local Muse A/B using existing write, RAM and VRAM guards."""
import sys, tempfile, os
from pathlib import Path
jobs=sys.argv[1:]
sys.argv=sys.argv[:1]
import muse_ngram_check as runner
from muse_ngram_check import router, root
runner.prompts={'qa':runner.prompts['qa'],'zh':'问题：为什么海边城市的昼夜温差通常比内陆城市小？请从物理角度解释。\n回答：'}
import collections, threading, hashlib, json, time, subprocess
import inkling_vision_check as check
def benchmark(label, ini, name, engine=router):
    env = dict(os.environ, CUDA_CACHE_DISABLE='1', LLAMA_MMAP_PREFETCH='0', LLAMA_ROUTER_BONSAI='1')
    for key in ('LLAMA_ARG_LOG_FILE','LLAMA_ARG_SLOT_SAVE_PATH','LLAMA_TRIM_MAPPED_EXPERTS'):
        env.pop(key,None)
    exe = engine/'bonsai/llama-server.exe'
    proc = subprocess.Popen([exe,'--models-preset',ini,'--models-max','1','--models-autoload',
        '--host','127.0.0.1','--port','18091'],env=env,stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    logs=collections.deque(maxlen=10)
    cosines=[]
    events=[]
    def drain():
        for line in proc.stdout:
            s=line.decode('utf8','replace').strip()
            logs.append(s)
            if 'muse check: cosine' in s:
                cosines.append(float(s.split()[-1]))
                continue
            if 'muse check:' in s:
                events.append(s)
            if any(t in s for t in ['Muse output','Muse returned','n_ctx_slot =','muse check','GGML_ASSERT','CUDA error']):
                print(s,flush=True)
    threading.Thread(target=drain,daemon=True).start()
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
        for task,prompt in runner.prompts.items():
            res=check.request('completion',dict(model=name,prompt=prompt,temperature=0,seed=42,
                cache_prompt=False,n_predict=32 if task=="cross" else 6 if task in ("short","again") else 48,ignore_eos=task=="cross"))
            t=res['timings']
            assert not res.get('truncated') and t['cache_n']==0 and t['predicted_n']>0
            row=dict(action=task,timings=t,hash=hashlib.sha256(res['content'].encode()).hexdigest()[:16])
            print(label,row,flush=True)
            results['checks'].append(row)
    except Exception:
        print(list(logs), flush=True)
        raise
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
    if 'LLAMA_MUSE_CHECK' in env:
        print('checks',len(cosines), min(cosines, default=None), flush=True)
        results['cosines']=cosines
        results['events']=events
        assert cosines and all(c>0.998 for c in cosines)
        if 'LLAMA_MUSE_TEST_BOUNDARY' in env:
            assert sum('staged' in s for s in events)>=2
            assert any('returned space' in s for s in events)
            assert results['checks'][0]['hash']==results['checks'][-1]['hash']
    (root/('mdec-'+label+'.json')).write_text(json.dumps(results,indent=2),encoding='utf8')


for job in jobs:
    label,version,variant=job.split(':')
    name='muse-glimmer-'+('1.5-' if version=='15' else '')+'30b'
    if os.getenv('LLAMA_MUSE_TEST_BOUNDARY'):
        runner.prompts={'short': 'What is the capital of France? The answer is',
                        'cross': ' blue'*235+'\nWrite an explanation of how to grow tea in a mountain garden.\n',
                        'again': 'What is the capital of France? The answer is'}
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        engine = Path(tmp)
        for folder in ('muse','bonsai'):
            (engine/folder).mkdir()
            for f in (router/folder).iterdir():
                if f.suffix.lower() not in ('.dll','.exe'): continue
                path=f
                if folder=='muse' and f.name in ('ggml-base.dll','ggml-cpu.dll','llama.dll'):
                    if variant=='before': path=router/'rollback-before-muse-schedule'/folder/f.name
                    if variant=='dev': path=root/'build-ptq-sm120/bin'/f.name
                os.link(path,engine/folder/f.name)
        ini=router/'models.ini'
        if label=='mixed':
            ini=engine/'models.ini'
            txt=(router/'models.ini').read_text(encoding='utf8')
            marker='['+name+']\n'
            ini.write_text(txt.replace(marker,marker+'threads = 16\ncpu-mask = ff5555\n'),encoding='utf8')
        if label=='late16':
            assert version=='15'
            ini=engine/'models.ini'
            txt=(router/'models.ini').read_text(encoding='utf8')
            assert txt.count('3[5-9]|4[0-9]|5[01]')==1
            ini.write_text(txt.replace('3[5-9]|4[0-9]|5[01]','3[6-9]|4[0-9]|5[01]'),encoding='utf8')
        benchmark('sched-'+label+version,ini,name,engine)
