"""Start exactly the current BAT's server command; no inference log files."""
import pathlib,shlex,subprocess,os,json,time,urllib.request,sys
r=pathlib.Path(__file__).resolve().parent.parent
lines=(r/'start-inkling.bat').read_text().splitlines()
parts=[];collect=False
for line in lines:
 if line.startswith('"%~dp0llama-server.exe"'):collect=True
 if collect:
  parts.append(line.rstrip().removesuffix('^').strip())
  if not line.rstrip().endswith('^'):break
command=' '.join(parts).replace('%~dp0',str(r)+'\\').replace('%*','')
args=[v[1:-1] if v.startswith('"') and v.endswith('"') else v for v in shlex.split(command,posix=False)]
env=os.environ.copy();env['PATH']=r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;'+env['PATH'];env['LLAMA_MMAP_TRIM_GPU']='1';env['LLAMA_INKLING_BANDED']='1'
server=subprocess.Popen(args,stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT,env=env,cwd=r,creationflags=0x08000008)
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
try:
 for _ in range(120):
  if server.poll() is not None:raise RuntimeError(f'Server exited {server.returncode}')
  try:
   with opener.open('http://127.0.0.1:18081/health',timeout=2) as response:
    if response.status==200:break
  except Exception:time.sleep(1)
 else:raise TimeoutError('Server readiness')
except Exception:
 if server.poll() is None:server.terminate()
 raise
(r/'experiments/inkling-q2xl-running.json').write_text(json.dumps({'pid':server.pid,'argv':args,'model_sha256':(r/'experiments/inkling-q2xl.sha256').read_text().split()[0]},indent=2))
print('Running current BAT configuration; PID',server.pid,flush=True)
subprocess.run([sys.executable,str(r/'experiments/functional.py'),'--port','18081','--max-tokens','512','--output',str(r/'experiments/inkling-q2xl-functional.json')],check=True)
