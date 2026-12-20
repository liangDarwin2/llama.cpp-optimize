"""Fixed token inputs, no prompt reuse; stdlib-only local server benchmark."""
import argparse, json, time, urllib.request, pathlib, subprocess, threading, atexit

p = argparse.ArgumentParser()
p.add_argument('--port', type=int, default=18082)
p.add_argument('--lengths', default='512,2048,4096,8192,16384,32768,64512')
p.add_argument('--output', required=True)
p.add_argument('--generate', type=int, default=32)
p.add_argument('--pid', type=int, default=0)
a = p.parse_args()
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
base = f'http://127.0.0.1:{a.port}'
def request(path, data=None):
    req = urllib.request.Request(base+path, data=None if data is None else json.dumps(data).encode(), headers={'Content-Type':'application/json'})
    return opener.open(req, timeout=3600)

with request('/health') as r: print(r.read().decode(), flush=True)
text = ''.join(f'Record {i}: The copper key is stored in drawer {i%97}. Verify the record carefully.\n' for i in range(20000))
with request('/tokenize', {'content':text, 'add_special':False}) as r: tokens=json.load(r)['tokens']
out=pathlib.Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
results=[]
def save_results():
    with out.open('a',encoding='utf-8') as f:
        f.write(''.join(json.dumps(result,ensure_ascii=False)+'\n' for result in results))
atexit.register(save_results)
for sequence_index,n in enumerate(map(int,a.lengths.split(','))):
    samples=[]; stop=threading.Event()
    def monitor():
        gpu_counters=None
        if a.pid:
            from memory_win import GPUCounters
            gpu_counters=GPUCounters(a.pid)
        while not stop.is_set():
            try:
                row=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,power.draw','--format=csv,noheader,nounits'],text=True,creationflags=0x08000000).strip()
                mem={}
                if a.pid:
                    from memory_win import sample
                    mem=sample(a.pid)
                    mem.update(gpu_counters.sample())
                samples.append({'time':time.time(),'gpu':row,**mem})
            except Exception as e: samples.append({'error':str(e)})
            stop.wait(.5)
        if gpu_counters:gpu_counters.close()
    t=threading.Thread(target=monitor);t.start()
    started=time.perf_counter(); first=None; events=[]
    try:
        with request('/completion', {'prompt':tokens[:n], 'n_predict':a.generate,'temperature':0,'seed':1234,'cache_prompt':False,'stream':True,'ignore_eos':True,'n_probs':5}) as r:
            for line in r:
                if line.startswith(b'data: '):
                    ev=json.loads(line[6:]); events.append(ev)
                    if first is None and (ev.get('tokens') or ev.get('content')): first=time.perf_counter()-started
        result={'sequence_index':sequence_index,'length_requested':n,'wall_seconds':time.perf_counter()-started,'ttft_seconds':first,'events':events,'samples':samples,'cache_prompt':False}
        results.append(result)
        print(json.dumps({'n':n,'ttft':first,'timings':events[-1].get('timings'),'peak_gpu_MiB':max(float(s['gpu'].split(',')[0]) for s in samples if 'gpu' in s)}),flush=True)
    except Exception as error:
        results.append({'sequence_index':sequence_index,'length_requested':n,'error':repr(error),'samples':samples})
        raise
    finally:
        stop.set();t.join()
