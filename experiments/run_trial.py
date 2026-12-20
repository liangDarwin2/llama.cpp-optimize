"""Own one server process; stop only that process after measurements."""
import argparse, subprocess, pathlib, time, sys, os, urllib.request, json, threading

p=argparse.ArgumentParser()
p.add_argument('--exe',required=True)
p.add_argument('--model',default=r'C:\Users\liang\Downloads\gguf\Inkling-2-Mini-UD-IQ1_S.gguf')
p.add_argument('--alias',default='inkling-2-mini')
p.add_argument('--name',required=True)
p.add_argument('--ub',type=int,default=128)
p.add_argument('--threads',type=int,default=16)
p.add_argument('--batch-threads',type=int)
p.add_argument('--mask')
p.add_argument('--kv',default='q4_0')
p.add_argument('--lengths',default='512,2048,4096')
p.add_argument('--generate',type=int,default=32)
p.add_argument('--load-mode',default='mmap')
p.add_argument('--validate',action='store_true')
p.add_argument('--reference')
p.add_argument('--dense',action='store_true')
p.add_argument('--no-pinned',action='store_true')
p.add_argument('--no-host',action='store_true')
p.add_argument('--no-repack',action='store_true')
p.add_argument('--trim-mmap',action='store_true')
p.add_argument('--functional',action='store_true')
p.add_argument('--long',action='store_true')
p.add_argument('--functional-max-tokens',type=int,default=128)
p.add_argument('--auto-fit',action='store_true')
p.add_argument('--fit-target',type=int,default=1024)
p.add_argument('--checkpoints',type=int,default=0)
p.add_argument('--chat-cache-test',action='store_true')
p.add_argument('--offload',default=r'blk\.([0-5]|1[89]|2[0-3])\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU')
a=p.parse_args()
root=pathlib.Path(__file__).resolve().parent
exe=pathlib.Path(a.exe).resolve()
trial=root/a.name
trial.mkdir(exist_ok=False)
args=[str(exe),'-m',r'C:\Users\liang\Downloads\gguf\Inkling-2-Mini-UD-IQ1_S.gguf','-a','inkling-2-mini','-c','65536','-ngl','99','--fit','off','-ot',a.offload,'-ctk',a.kv,'-ctv',a.kv,'-fa','on','-b','2048','-ub',str(a.ub),'-np','1','--jinja','--host','127.0.0.1','--port','18083','-t',str(a.threads),'-tb',str(a.threads),'--cache-ram','0','--ctx-checkpoints','0','-lv','4','--load-mode',a.load_mode]
env=os.environ.copy()
args[args.index('-m')+1]=a.model
args[args.index('-a')+1]=a.alias
args[args.index('--ctx-checkpoints')+1]=str(a.checkpoints)
if a.auto_fit:
    for flag in ['-ngl','-ot']:
        i=args.index(flag);del args[i:i+2]
    args[args.index('--fit')+1]='on'
    args+=['--fit-target',str(a.fit_target),'--fit-ctx','65536']
if a.dense:env['LLAMA_INKLING_BANDED']='0'
if a.no_pinned:env['GGML_CUDA_NO_PINNED']='1'
if a.trim_mmap:env['LLAMA_MMAP_TRIM_GPU']='1'
if a.batch_threads:args[args.index('-tb')+1]=str(a.batch_threads)
if a.mask:args+=['--cpu-mask',a.mask,'--cpu-mask-batch',a.mask,'--cpu-strict','1','--cpu-strict-batch','1']
if a.no_host:args+=['--no-host']
if a.no_repack:args+=['--no-repack']
env['PATH']=r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;'+env['PATH']
(trial/'config.json').write_text(json.dumps(vars(a)|{'argv':args},indent=2))
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def main():
    server=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,cwd=exe.parent,creationflags=0x08000000)
    log_chunks=[]
    def collect_log():
        while chunk:=server.stdout.read(65536):log_chunks.append(chunk)
    reader=threading.Thread(target=collect_log);reader.start()
    (trial/'pid.txt').write_text(str(server.pid))
    try:
        for _ in range(180):
            if server.poll() is not None: raise RuntimeError(f'server exited {server.returncode}; see {trial}')
            try:
                with opener.open('http://127.0.0.1:18083/health',timeout=2) as r:
                    if r.status==200: break
            except Exception: time.sleep(1)
        else: raise TimeoutError('server readiness')
        if a.chat_cache_test:
            command=[sys.executable,str(root/'chat_cache_test.py'),'--port','18083','--output',str(trial/'chat-cache.json'),'--pid',str(server.pid),'--length',a.lengths]
            command+=['--model',a.alias,'--max-tokens',str(a.functional_max_tokens)]
        elif a.functional:
            command=[sys.executable,str(root/'functional.py'),'--port','18083','--output',str(trial/'functional.json')]
            if a.long:command+=['--long']
            command+=['--max-tokens',str(a.functional_max_tokens)]
            command+=['--model',a.alias]
        elif a.validate:
            command=[sys.executable,str(root/'validate.py'),'--port','18083','--output',str(trial/'validation.zip')]
            if a.reference:command+=['--reference',a.reference]
        else:
            command=[sys.executable,str(root/'benchmark.py'),'--port','18083','--lengths',a.lengths,'--output',str(trial/'results.jsonl'),'--pid',str(server.pid),'--generate',str(a.generate)]
        subprocess.run(command,check=True)
    finally:
        server.terminate()
        try: server.wait(timeout=20)
        except subprocess.TimeoutExpired: server.kill();server.wait()
        reader.join()
        (trial/'server.log').write_bytes(b''.join(log_chunks))

if __name__=='__main__':main()
