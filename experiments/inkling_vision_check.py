"""Local-only router checks with the existing RAM, GPU and write guards."""
import base64
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib

from router_child_guard import RouterChildGuard

root = Path(__file__).resolve().parent
router = root.parent / 'ModelRouter'
name = 'inkling-2-mini'
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(path, data=None):
    req = urllib.request.Request('http://127.0.0.1:18091/' + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={'Content-Type': 'application/json'})
    try:
        with opener.open(req, timeout=1500 if path == 'completion' else 900) as res:
            return json.load(res)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(exc.read().decode()[:500]) from exc


def colors(reverse):
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind+data))
    a, b = bytes((255,0,0)), bytes((0,0,255))
    if reverse:
        a, b = b, a
    scan = bytes(1) + a*128 + b*128
    png = bytes.fromhex('89504E470D0A1A0A') + chunk(b'IHDR',struct.pack('>IIBBBBB',256,128,8,2,0,0,0))
    png += chunk(b'IDAT',zlib.compress(scan*128)) + chunk(b'IEND', b'')
    return 'data:image/png;base64,' + base64.b64encode(png).decode()


def run(label, exe, ini, fused, actions, name=name, prefix='inkling-vision-'):
    env = dict(os.environ, CUDA_CACHE_DISABLE='1', LLAMA_MMAP_PREFETCH='0', LLAMA_INKLING_FUSED_CLIP=fused)
    for key in ('LLAMA_ARG_LOG_FILE','LLAMA_ARG_SLOT_SAVE_PATH','LLAMA_TRIM_MAPPED_EXPERTS'):
        env.pop(key, None)
    if exe.parent == router/'oss20':
        env['LLAMA_ROUTER_OSS20'] = '1'
    if exe.parent == router/'glm47':
        env['LLAMA_ROUTER_GLM47'] = '1'
    if exe.parent == router/'bonsai':
        env['LLAMA_ROUTER_BONSAI'] = '1'
    if exe.parent == router/'muse':
        env['LLAMA_ROUTER_MUSE'] = '1'
    proc = subprocess.Popen([exe,'--models-preset',ini,'--models-max','1','--models-autoload',
        '--host','127.0.0.1','--port','18091'], env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    expected = exe
    if exe.parent in (router/'oss20', router/'glm47', router/'muse', router/'bonsai'):
        folder = {'gpt-oss-20b':'oss20', 'qwen3.8-27b':'bin/prism'}
        if exe.parent in (router/'glm47', router/'muse', router/'bonsai'):
            folder['glm-4.7-flash'] = 'glm47'
        if exe.parent == router/'bonsai':
            folder['qwen3.8-27b'] = 'bonsai'
            folder['muse-glimmer-1.5-30b'] = 'muse'
        if exe.parent in (router/'muse', router/'bonsai'):
            folder['muse-glimmer-30b'] = 'muse'
        expected = router/folder.get(name, 'bin')/'llama-server.exe'
    guard = RouterChildGuard(proc, expected)
    guard.thread.start()
    logs = deque(maxlen=100)
    results = dict(label=label, exe=str(exe), ini=str(ini), fused=fused, checks=[])
    def drain():
        last = time.monotonic()
        for raw in proc.stdout:
            line = raw.decode(errors='replace').strip()
            logs.append(line)
            if 'Bonsai:' in line or 'Bonsai prefix level' in line or 'Native Q4' in line or 'n_ctx_slot' in line or 'loaded multimodal model' in line or ('CUDA0' in line and 'buffer size' in line):
                print(line,flush=True)
            if 'prompt processing, n_tokens' in line and time.monotonic()-last > 45:
                print(line,flush=True)
                last = time.monotonic()
    threading.Thread(target=drain,daemon=True).start()
    try:
        for _ in range(60):
            if proc.poll() is not None:
                raise RuntimeError('router exited')
            try:
                listing = request('v1/models')['data']
                break
            except OSError:
                time.sleep(.25)
        results['models'] = [m['id'] for m in listing]
        assert name in results['models']
        request('models/load',dict(model=name))
        for action in actions:
            if action.startswith('image'):
                reverse = action == 'image2'
                msg = [{'type':'image_url','image_url':{'url':colors(reverse)}},
                       {'type':'text','text':'What are the two colors, left to right? Answer only the two color names in order.'}]
                res = request('v1/chat/completions',dict(model=name,temperature=0,max_tokens=384,
                    cache_prompt=False,messages=[dict(role='user',content=msg)]))
                answer = res['choices'][0]['message']['content'] or ''
                a,b = ('blue','red') if reverse else ('red','blue')
                row = dict(action=action,answer=answer,correct=0<=answer.lower().find(a)<answer.lower().find(b),
                           usage=res['usage'])
            else:
                speed = action.startswith('speed')
                n = int(action.removeprefix('speed'))
                question = 'The blue cabinet access code is WILLOW-78524. Remember it.\\n@@FILL@@\\nWhat is the blue cabinet access code? Answer with the code.'
                if n > 32768 or speed:
                    question = question.replace('\\n', '\n')
                long_oss = name == 'gpt-oss-20b' and n > 32768
                if long_oss:
                    question = ('The unique label of the new telescope in this museum is CEDAR-75461.\n'
                                '@@FILL@@\nWhat is the label of the new telescope? Answer with just its label.')
                prompt = request('apply-template',dict(model=name,messages=[dict(role='user',content=question)]))['prompt']
                def tok(s, special=False):
                    return request('tokenize',dict(model=name,content=s,add_special=special,parse_special=True))['tokens']
                head,tail = prompt.split('@@FILL@@')
                start,end = tok(head,True),tok(tail)
                unit = tok(' Archive record: staff counted chairs and tables in the main hall. ' if long_oss else
                           ' Archive record: routine inventory, no secret in this paragraph. ')
                tokens = (start+unit*(n//len(unit)+1))[:n-len(end)] + end
                predict = 128 if speed else (384 if n>32768 else 96)
                res = request('completion',dict(model=name,prompt=tokens,temperature=0,seed=42,
                    cache_prompt=False,n_predict=predict,ignore_eos=speed or n<=32768))
                t = res['timings']
                if speed:
                    assert t['predicted_n']==predict
                row = dict(action=n,timings=t,truncated=res.get('truncated'),hash=hashlib.sha256(res['content'].encode()).hexdigest()[:16],
                           tail=res['content'][-100:],retrieved='WILLOW-78524' in res['content'].split('<|content_text|>')[-1])
                if long_oss:
                    final = res['content'].partition('<|channel|>final<|message|>')[2]
                    row['retrieved'] = 'CEDAR-75461' in final
                    row['normalized_match'] = 'CEDAR-75461' in final.replace('\u2011','-').replace('\u2010','-')
                if name == 'glm-4.7-flash' and not speed:
                    final = res['content'].rpartition('</think>')[-1].strip()
                    row['retrieved'] = 'WILLOW-78524' in final
                    row['exact_answer'] = final == 'WILLOW-78524'
                assert not res.get('truncated') and t['prompt_n']==n and t['cache_n']==0
            results['checks'].append(row)
            print(label,row,flush=True)
    except Exception as exc:
        results.update(error=str(exc),logs=list(logs)[-18:])
        print(results['logs'][-4:],flush=True)
        raise
    finally:
        if proc.poll() is None:
            try:
                request('models/unload',dict(model=name))
            except Exception:
                pass
        try:
            results['guard'] = guard.finish()
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(10)
        print(results['guard'],flush=True)
        (root / (prefix+label+'.json')).write_text(json.dumps(results,indent=2),encoding='utf-8')
    assert not results['guard']['error']


if __name__ == '__main__':
    for job in sys.argv[1:]:
        label, binary, config, switch, *actions = job.split(',')
        exe = (router if binary == 'live' else root/'build-ptq-sm120')/'bin/llama-server.exe'
        ini = router/'models.ini' if config=='default' else root/f'inkling-vision-{config}.ini'
        run(label,exe,ini,switch,actions)
