"""Sequential model smoke tests; no log/report writes until all model processes exit."""
import ast
import argparse
from collections import deque
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import urllib.request
import urllib.error
from router_validate import Child, children
from ptq_monitor import Monitor

ROOT=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--models',nargs='+')
    ap.add_argument('--max-tokens',type=int,default=768)
    ap.add_argument('--temperature',type=float,default=0)
    ap.add_argument('--benchmark-tokens',type=int,default=0)
    ap.add_argument('--benchmark-predict',type=int,default=128)
    ap.add_argument('--benchmark-timeout',type=int,default=300)
    ap.add_argument('--benchmark-only',action='store_true')
    ap.add_argument('--benchmark-text',type=Path,help='Use a local UTF-8 text as the filler instead of repeated sentences')
    ap.add_argument('--exe',type=Path,default=ROOT.parent/'ModelRouter/bin/llama-server.exe')
    ap.add_argument('--preset',type=Path,default=ROOT.parent/'ModelRouter/models.ini')
    ap.add_argument('--output',type=Path,default=ROOT/'models-output-validation.json')
    args=ap.parse_args()
    env=os.environ.copy();env.update(CUDA_CACHE_DISABLE='1',LLAMA_MMAP_PREFETCH='0')
    env['PATH']=r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;'+env['PATH']
    for key in ['LLAMA_ARG_LOG_FILE','LLAMA_ARG_SLOT_SAVE_PATH']:env.pop(key,None)
    cmd=[str(args.exe),'--models-preset',str(args.preset),
         '--models-max','1','--models-autoload','--host','127.0.0.1','--port','18090']
    proc=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    logs=deque(maxlen=3000);mons={};stop=threading.Event();watch_errors=[]
    def drain():
        next_progress = time.monotonic() + 60
        for line in iter(proc.stdout.readline,b''):
            line = line.decode('utf-8','replace').rstrip()
            logs.append(line)
            if 'prompt processing, n_tokens' in line and time.monotonic() >= next_progress:
                print(line, flush=True)
                next_progress = time.monotonic() + 60
    reader=threading.Thread(target=drain,daemon=True);reader.start()
    def watch():
        while not stop.wait(.2):
            try:
                live=children(proc.pid)
                for pid in live:
                    if pid not in mons:
                        child=Child(pid);mon=Monitor(child);mons[pid]=(child,mon);mon.thread.start()
                if len(live)>1:
                    watch_errors.append('More than one model child')
                    for child,mon in mons.values():
                        if child.poll() is None:child.terminate()
                    return
            except Exception as e:watch_errors.append(str(e));return
    watcher=threading.Thread(target=watch,daemon=True);watcher.start()
    def req(path,data=None,timeout=300):
        request=urllib.request.Request('http://127.0.0.1:18090'+path,
            data=None if data is None else json.dumps(data,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(request,timeout=timeout) as r:return json.load(r)
        except urllib.error.HTTPError as e:raise RuntimeError(f'HTTP {e.code}: {e.read().decode()[:2000]}')
    results=[];names=[]
    try:
        for _ in range(100):
            try:names=[x['id'] for x in req('/v1/models',timeout=2)['data']];break
            except Exception:
                if proc.poll() is not None:raise RuntimeError('router exited')
                time.sleep(.2)
        else:raise RuntimeError('router startup timeout')
        # Inkling first. Bonsai has its own long/context/protocol test suite.
        names=sorted((n for n in names if n!='qwen3.8-27b'),key=lambda n:(n!='inkling-2-mini',n))
        if args.models:names=[n for n in names if n in args.models]
        for name in names:
            row={'model':name,'tests':[]};results.append(row)
            try:
                req('/models/load',{'model':name})
                for label,prompt in ([] if args.benchmark_only else [
                    ('chinese','请用中文简短回答两个问题：17+25等于多少？“上午14点”这个时间说法哪里不对？'),
                    ('code','Write a Python function is_prime(n). Handle n < 2 correctly. Return only the final Python code, without an explanation.')]):
                    start=time.monotonic()
                    response=req('/v1/chat/completions',{'model':name,'messages':[{'role':'user','content':prompt}],
                        'max_tokens':args.max_tokens,'temperature':args.temperature,'seed':42,'cache_prompt':False})
                    choice=response['choices'][0];content=choice['message'].get('content') or ''
                    item={'name':label,'wall_seconds':time.monotonic()-start,'response':response,
                          'nonempty':bool(content.strip()),'truncated':choice.get('finish_reason')=='length'}
                    if label=='chinese':
                        item['contains_expected_answer']='42' in content and ('下午' in content or '24小时' in content or '24 小时' in content)
                    else:
                        blocks=re.findall(r'```(?:python)?\s*\n(.*?)```',content,re.S)
                        code=blocks[0] if blocks else content
                        try:
                            tree=ast.parse(code)
                            item['python_syntax_ok']=True
                            item['is_prime_defined']=any(isinstance(n,ast.FunctionDef) and n.name=='is_prime' for n in tree.body)
                        except SyntaxError:item['python_syntax_ok']=False
                    row['tests'].append(item)
                    print(name,label,'content=',len(content),'truncated=',item['truncated'],flush=True)
                if args.benchmark_tokens:
                    count=args.benchmark_tokens
                    marker='__MOE_FILLER_398159__'
                    formatted=req('/apply-template',{'model':name,'messages':[{'role':'user','content':
                        'The blue cabinet access code is LANTERN-58329. Remember it.\n'+marker+
                        '\nWhat is the blue cabinet access code? Answer with the code.'}]})['prompt']
                    head,tail=formatted.split(marker)
                    def tok(text,special=False):return req('/tokenize',{'model':name,'content':text,'add_special':special,'parse_special':True})['tokens']
                    begin=tok(head,True);end=tok(tail)
                    if args.benchmark_text:
                        unit=tok(args.benchmark_text.read_text(encoding='utf-8')[:12*count])
                        if len(unit) < count-len(begin)-len(end):
                            raise ValueError('Benchmark text too short for a non-repeating prompt')
                    else:
                        unit=tok(' Archive record: routine inventory, no secret in this paragraph. ')
                    tokens=(begin+unit*(count//len(unit)+1))[:count-len(end)]+end
                    response=req('/completion',{'model':name,'prompt':tokens,'n_predict':args.benchmark_predict,'temperature':0,'seed':42,'cache_prompt':False},timeout=args.benchmark_timeout)
                    row['benchmark']={'input_tokens':len(tokens),'timings':response.get('timings'),
                        'content':response.get('content'),'retrieved':'LANTERN-58329' in response.get('content','')}
                    print(name,'benchmark',json.dumps(row['benchmark']['timings']),flush=True)
                row['load_logs']=[x for x in logs if 'n_ctx_slot' in x][-1:]
            except Exception as e:
                row['error']=str(e);row['log_tail']=list(logs)[-25:]
                print(name,'ERROR',str(e)[:300],flush=True)
            finally:
                if args.benchmark_tokens:
                    row['memory_logs'] = [line for line in list(logs) if any(key in line for key in
                        ('model buffer size', 'compute buffer size', 'KV buffer size', 'RS buffer size',
                         'created context checkpoint', 'offloaded ', 'projected ', 'free memory'))][-80:]
                try:req('/models/unload',{'model':name},timeout=30)
                except Exception:pass
                deadline=time.monotonic()+30
                while children(proc.pid) and time.monotonic()<deadline:time.sleep(.2)
                if children(proc.pid):raise RuntimeError('child failed to exit before next model')
    finally:
        stop.set();watcher.join(3)
        for child,mon in mons.values():
            if child.poll() is None:child.terminate()
        if proc.poll() is None:proc.terminate()
        proc.wait(15);reader.join(3)
        report={'command':cmd,'results':results,'watch_errors':watch_errors,
                'children':{str(pid):mon.summary() for pid,(child,mon) in mons.items()},'log_tail':list(logs)[-20:]}
        for child,mon in mons.values():child.close()
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print('saved',args.output,flush=True)
    return int(bool(watch_errors) or any('error' in r for r in results))

if __name__=='__main__':raise SystemExit(main())
