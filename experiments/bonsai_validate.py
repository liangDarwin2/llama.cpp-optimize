"""Run one Bonsai validation session, retaining logs/samples only in RAM until exit."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import urllib.request
from ptq_monitor import Monitor, SystemCounters
from memory_win import sample

ROOT=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--exe',type=Path,default=ROOT/'build-ptq-sm120/bin/llama-server.exe')
    ap.add_argument('--output',type=Path,default=ROOT/'bonsai-validation.json')
    ap.add_argument('--long',action='store_true')
    ap.add_argument('--ks',choices=['0','1'],default='1')
    ap.add_argument('--fast',choices=['0','1'],default='1')
    ap.add_argument('--benchmark-only',action='store_true')
    ap.add_argument('--router-cpu-profile',action='store_true')
    ap.add_argument('--router',action='store_true')
    ap.add_argument('--expect-router-child',type=Path)
    ap.add_argument('--token-counts',type=int,nargs='+')
    ap.add_argument('--gpu-telemetry',action='store_true')
    args=ap.parse_args()
    if args.expect_router_child and not args.router:ap.error('--expect-router-child requires --router')
    env=os.environ.copy();env.update(CUDA_CACHE_DISABLE='1',GGML_CUDA_REQUIRE_PINNED='1',GGML_CUDA_NO_PINNED='0',
        LLAMA_ATTN_ROT_DISABLE='1',LLAMA_MMAP_TRIM_GPU='1',LLAMA_MMAP_PREFETCH='0',GGML_CUDA_PTQ1_KS=args.ks)
    env['PATH']=r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;'+env['PATH']
    env['GGML_CUDA_PTQ1_FAST']=args.fast
    env.pop('LLAMA_ARG_LOG_FILE',None)
    env.pop('LLAMA_ARG_SLOT_SAVE_PATH',None)
    cmd=[str(args.exe),'-m',r'C:\Users\liang\Downloads\gguf\Ternary-Bonsai-2-27B-PTQ1_0.gguf',
        '--alias','bonsai-test','-c','65536','-ngl','99','--fit','off','-ctk','q4_0','-ctv','q4_0','-fa','on',
        '-rea','auto','--reasoning-effort','default','--reasoning-format','deepseek','-b','512','-ub','256',
        '-np','1','-cram','0','-ctxcp','1','--load-mode','mmap','--no-cache-idle-slots','--jinja',
        '--host','127.0.0.1','--port','18089','--chat-template-file',r'C:\Users\liang\llama-config\qwen35-patched.jinja']
    report={'command':cmd,'environment':{k:env[k] for k in ['CUDA_CACHE_DISABLE','GGML_CUDA_REQUIRE_PINNED','LLAMA_ATTN_ROT_DISABLE','LLAMA_MMAP_TRIM_GPU','LLAMA_MMAP_PREFETCH','GGML_CUDA_PTQ1_KS']},'tests':[]}
    if args.router_cpu_profile:
        cmd.extend(['--threads','8','--threads-batch','8','--cpu-mask','5555','--cpu-mask-batch','5555',
                    '--cpu-strict','1','--cpu-strict-batch','1','--no-repack'])
    if args.router:
        # Match the user's BAT: child-specific settings must come from its preset.
        for key in ['GGML_CUDA_REQUIRE_PINNED','GGML_CUDA_NO_PINNED','LLAMA_ATTN_ROT_DISABLE',
                    'LLAMA_MMAP_TRIM_GPU','GGML_CUDA_PTQ1_KS','GGML_CUDA_PTQ1_FAST']:
            if key not in os.environ:env.pop(key,None)
        cmd=[str(ROOT.parent/'ModelRouter/bin/llama-server.exe'),'--models-preset',str(ROOT.parent/'ModelRouter/models.ini'),
             '--models-max','1','--models-autoload','--host','127.0.0.1','--port','18089']
        report['command']=cmd
        report['environment']={k:v for k,v in report['environment'].items() if k in env}
    sysc=SystemCounters();time.sleep(1);report['idle_system_counters']=sysc.sample();sysc.close()
    report['idle_memory']=sample(0)
    if 'GGML_CUDA_PTQ1_FAST' in env:report['environment']['GGML_CUDA_PTQ1_FAST']=env['GGML_CUDA_PTQ1_FAST']
    for key in ['GGML_CUDA_PRISM_Q4_FA','GGML_CUDA_SIGNED_FWHT','GGML_CUDA_Q4_DECODE_MMA',
                'GGML_CUDA_FWHT_FUSION','GGML_CUDA_NORM_FWHT_FUSION','GGML_CUDA_NORM_FWHT_Q8',
                'GGML_CUDA_GDN_FUSION','GGML_CUDA_GDN_GATHER_FUSION',
                'GGML_CUDA_DISABLE_GRAPHS','GGML_CUDA_GRAPH_CHUNK_SIZE','GGML_CUDA_GRAPH_OPT','GGML_CUDA_BONSAI_DIAG']:
        if key in env:report['environment'][key]=env[key]
    logs=deque(maxlen=1800)
    proc=subprocess.Popen(cmd,env=env,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW)
    guard=None
    if args.expect_router_child:
        from router_child_guard import RouterChildGuard
        guard=RouterChildGuard(proc,args.expect_router_child)
        guard.thread.start()
    gpu_proc=None;gpu_rows=[]
    if args.gpu_telemetry:
        gpu_proc=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,pstate,clocks.current.graphics,clocks.current.memory,power.draw,temperature.gpu,utilization.gpu,memory.used',
            '--format=csv,noheader,nounits','--loop-ms=500'],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
        def gpu_drain():
            for line in iter(gpu_proc.stdout.readline,b''):gpu_rows.append(line.decode().strip())
        gpu_reader=threading.Thread(target=gpu_drain,daemon=True);gpu_reader.start()
    def drain():
        for line in iter(proc.stdout.readline,b''):logs.append(line.decode('utf-8','replace').rstrip())
    reader=threading.Thread(target=drain,daemon=True);reader.start()
    mon=Monitor(proc);mon.thread.start()
    def req(path,data=None,timeout=1800):
        if args.router and data is not None:
            data={**data,'model':'qwen3.8-27b'}
        request=urllib.request.Request('http://127.0.0.1:18089'+path,
            data=None if data is None else json.dumps(data,ensure_ascii=False).encode(),
            headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=timeout) as response:return json.load(response)
    try:
        deadline=time.monotonic()+240
        while time.monotonic()<deadline:
            if proc.poll() is not None:raise RuntimeError(f'server exited {proc.returncode}: {mon.reason}')
            try:
                if req('/health',timeout=2).get('status')=='ok':break
            except Exception:pass
            time.sleep(.5)
        else:raise RuntimeError('startup timed out')
        if args.router:
            if guard:
                names=[item['id'] for item in req('/v1/models')['data']]
                if 'qwen3.8-27b' not in names:raise ValueError(f'missing Bonsai alias in listing: {names}')
                report['models']=names
            req('/models/load',{'model':'qwen3.8-27b'})
        else:
            report['props']=req('/props')
        chat_cases=[] if args.benchmark_only else [('chinese','请简要解释为什么天空通常呈蓝色。用中文回答。'),
                            ('code','Write a Python function is_prime(n) with correct handling of n < 2. Give a brief explanation.')]
        for name,prompt in chat_cases:
            start=time.monotonic()
            result=req('/v1/chat/completions',{'model':'bonsai-test','messages':[{'role':'user','content':prompt}],
                'temperature':0,'seed':42,'max_tokens':768,'stream':False,'cache_prompt':False})
            report['tests'].append({'name':name,'wall_seconds':time.monotonic()-start,'response':result})
            if guard and not result['choices'][0]['message'].get('content','').strip():
                raise RuntimeError(f'{name}: missing final answer')
            print(name,json.dumps(result.get('timings',result.get('usage',{}))),flush=True)
        # Native endpoint reports uncached prompt/decode timings. Use unique content.
        for count in (args.token_counts or ([2048,62000] if args.long else [2048])):
            sentence=' Archive record: this paragraph contains routine inventory information and no secret. '
            unit=req('/tokenize',{'content':sentence,'add_special':False})['tokens']
            marker='__PTQ_BENCH_FILLER_684219__'
            formatted=req('/apply-template',{'messages':[{'role':'user','content':
                'The access code for the blue cabinet is LANTERN-58329. Remember it.\n'+marker+
                '\nWhat is the access code for the blue cabinet? Answer with the code.'}]})['prompt']
            head,tail=formatted.split(marker)
            beginning=req('/tokenize',{'content':head,'add_special':True,'parse_special':True})['tokens']
            end=req('/tokenize',{'content':tail,'add_special':False,'parse_special':True})['tokens']
            tokens=(beginning+(unit*((count//len(unit))+1)))[:count-len(end)]+end
            start=time.monotonic()
            result=req('/completion',{'prompt':tokens,'n_predict':256,'temperature':0,'seed':42,'cache_prompt':False})
            report['tests'].append({'name':f'uncached-retrieval-{count}','wall_seconds':time.monotonic()-start,
                'input_tokens':len(tokens),'content':result.get('content'),'timings':result.get('timings'),
                'truncated':result.get('truncated'),'retrieved':'LANTERN-58329' in result.get('content','')})
            print(f'retrieval-{count}',json.dumps(report['tests'][-1]),flush=True)
            if guard and (result.get('truncated') is not False or result['timings']['cache_n'] != 0 or
                          result['timings']['prompt_n'] != count or 'LANTERN-58329' not in result['content'].split('</think>')[-1]):
                raise RuntimeError(f'{count}-token check failed')
        if guard:
            report['protocols']={}
            response=req('/v1/responses',{'input':'Reply only READY.','max_output_tokens':256,'store':False,'temperature':0})
            report['protocols']['responses']={'object':response.get('object'),'status':response.get('status')}
            if response.get('object')!='response' or response.get('status')!='completed':
                raise RuntimeError('Responses API did not return a completed response')
            response=req('/v1/messages',{'messages':[{'role':'user','content':'Reply only READY.'}],
                                         'max_tokens':256,'temperature':0})
            report['protocols']['anthropic']={'type':response.get('type'),'stop_reason':response.get('stop_reason')}
            if response.get('type')!='message' or not response.get('content'):
                raise RuntimeError('Messages API did not return a message')
    except Exception as e:
        report['error']=str(e)
        print('ERROR',e,flush=True)
    finally:
        if args.router and proc.poll() is None:
            try:
                req('/models/unload',{'model':'qwen3.8-27b'},timeout=15)
                time.sleep(2)
            except Exception:pass
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(15)
            except subprocess.TimeoutExpired:proc.kill();proc.wait(10)
        reader.join(5);report['monitor']=mon.summary();report['exit_code']=proc.returncode
        if guard:
            report['router_child']=guard.finish()
            if guard.error:report['error']=report.get('error') or guard.error
        if gpu_proc is not None:
            gpu_proc.terminate();gpu_proc.wait(5);gpu_reader.join(3)
            report['gpu_telemetry_csv']=gpu_rows
        report['log_tail']=list(logs)[-45:]
        report['memory_configuration_logs']=[x for x in logs if any(t in x for t in ['buffer size','n_ctx','type_k','type_v','offloaded'])]
        report['diagnostics']=[x for x in logs if 'BONSAI_DIAG' in x]
        report['io_note']='Process write I/O includes pipes and sockets. System disk writes/page output include background apps; these counters do not establish zero SSD writes.'
        # Only after model exit: compact report, no KV/state or complete sampling trace.
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print('saved',args.output,report['monitor'],flush=True)
    return 1 if report.get('error') or mon.reason else 0
if __name__=='__main__':raise SystemExit(main())
