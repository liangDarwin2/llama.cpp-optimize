"""Isolated synthetic Bonsai benchmark. No model directory scan, file cache or transcript."""
import argparse, http.client, json, os, random, socket, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptq_monitor import Monitor, sample

WINDOW = 65536

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sizes', type=int, nargs='+')
    ap.add_argument('--ub', type=int, default=512)
    ap.add_argument('--gen', type=int, default=64)
    ap.add_argument('--mtp', action='store_true')
    ap.add_argument('--generic', action='store_true')
    ap.add_argument('--installed', action='store_true')
    ap.add_argument('--cpu-kv', action='store_true')
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    exe = (root / ('ModelRouter/puli' if args.installed else 'experiments/build-puli-sm120/bin')) / 'llama-server.exe'
    weights = Path(r'C:\Users\liang\Downloads\gguf\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf')
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    env = {k: os.environ[k] for k in ('SystemRoot','WINDIR','TEMP','TMP','PATH') if k in os.environ}
    env['PATH'] = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;' + env['PATH']
    env.update(CUDA_CACHE_DISABLE='1', LLAMA_BONSAI_128='1', LLAMA_ATTN_ROT_DISABLE='1',
               GGML_CUDA_REQUIRE_PINNED='1', LLAMA_MMAP_TRIM_GPU='1', LLAMA_MMAP_PREFETCH='0')
    if args.generic:
        env['GGML_BONSAI_SKIP_40'] = '1'
    if args.cpu_kv:
        env['LLAMA_BONSAI_CPU_KV'] = '1'
    cmd = [str(exe), '-m', str(weights), '--host','127.0.0.1','--port',str(port),
           '--alias','qwen3.8-27b','-ub',str(args.ub)]
    cmd += (f'-c {WINDOW} -ngl 99 --fit off -ctk q4_0 -ctv q4_0 -fa on -b 1024 -np 1 -cram 0 -ctxcp 0 '
            '--threads 8 --threads-batch 8 --cpu-mask 5555 --cpu-mask-batch 5555 '
            '--cpu-strict 1 --cpu-strict-batch 1 --no-repack --load-mode mmap --no-cache-idle-slots '
            '--no-context-shift --offline --no-webui --no-mmproj --log-disable').split()
    if args.mtp:
        cmd += ['--spec-type','draft-mtp','--spec-draft-n-max','2',
                '--spec-draft-type-k','q4_0','--spec-draft-type-v','q4_0']
    def call(body=None):
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=900 if body else 3)
        try:
            if body is None:
                conn.request('GET','/health')
            else:
                conn.request('POST','/completion',json.dumps(body),{'Content-Type':'application/json'})
            resp = conn.getresponse()
            if body is None:
                return resp.status == 200
            if resp.status != 200:
                raise RuntimeError(f'HTTP {resp.status}')
            return json.load(resp)
        finally:
            conn.close()
    if sample(os.getpid())['system_available_MiB'] < 4200:
        raise RuntimeError('Insufficient RAM headroom')
    proc = subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
    mon = Monitor(proc)
    mon.thread.start()
    try:
        start = time.monotonic()
        while proc.poll() is None and time.monotonic()-start < 100:
            try:
                if call():
                    break
            except OSError:
                pass
            time.sleep(.25)
        else:
            raise RuntimeError(f'load failed {proc.poll()}')
        print('Ready',round(time.monotonic()-start,2),flush=True)
        for n in args.sizes:
            assert 0 < n <= WINDOW - args.gen
            rng = random.Random(n)
            data = dict(prompt=[rng.randrange(1000,24000) for _ in range(n)],cache_prompt=False,
                        n_predict=args.gen,temperature=0,ignore_eos=True,seed=42,
                        response_fields=['timings','truncated','tokens_evaluated','tokens_predicted'])
            print('Testing',n,flush=True)
            res = call(data)
            t = res['timings']
            print(n, {k:round(v,3) for k,v in t.items() if isinstance(v,(int,float))},
                  'truncated',res['truncated'],flush=True)
            assert t['cache_n'] == 0 and t['prompt_n'] == n and t['predicted_n'] == args.gen
            # With shifting disabled the server marks the last available
            # position before checking the generation budget (server-context.cpp).
            assert not res['truncated'] or n + args.gen == WINDOW
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait()
        print(mon.summary(),flush=True)
        if mon.reason:
            raise RuntimeError(mon.reason)

if __name__ == '__main__':
    main()
