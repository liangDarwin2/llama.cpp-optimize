"""Let Nsight stop collection before terminating the server, so CUPTI flushes."""
import pathlib,json,subprocess,os,time,sys,urllib.request
root=pathlib.Path(__file__).resolve().parent
config=json.loads((root/'trim-q4-u1024-t8/config.json').read_text())
args=config['argv'];args[args.index('--port')+1]='18084'
env=os.environ.copy();env['LLAMA_MMAP_TRIM_GPU']='1'
env['PATH']=r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;'+env['PATH']
nsys=r'C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe'
cmd=[nsys,'profile','--trace=cuda,nvtx,cublas','--sample=none','--cpuctxsw=none','--cuda-graph-trace=node','--duration=25','--kill=true','--output='+str(root/'profile-complete'),'--force-overwrite=true']+args
proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,cwd=pathlib.Path(args[0]).parent,creationflags=0x08000000)
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
try:
    for _ in range(20):
        if proc.poll() is not None:raise RuntimeError('profiler exited before readiness')
        try:
            with opener.open('http://127.0.0.1:18084/health',timeout=1) as r:
                if r.status==200:break
        except Exception:time.sleep(.5)
    subprocess.run([sys.executable,str(root/'benchmark.py'),'--port','18084','--lengths','2048','--generate','128','--output',str(root/'profile-complete-client.jsonl')],check=True)
finally:
    output,_=proc.communicate(timeout=90)
    (root/'profile-complete.log').write_bytes(output)
    print('profiler exit',proc.returncode,flush=True)
