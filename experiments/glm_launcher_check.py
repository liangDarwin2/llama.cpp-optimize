"""Exercise the delivered PowerShell launcher, then stop only its own server."""
import pathlib,subprocess,sys,time,urllib.request,threading,json,argparse
p=argparse.ArgumentParser();p.add_argument('--name',default='glm-delivered-functional');p.add_argument('--model',default=r'C:\Users\liang\Downloads\gguf\GLM-4.7-Flash-Q2_K.gguf');p.add_argument('--alias',default='glm-4.7-flash');p.add_argument('--kv',default='q8_0');p.add_argument('--ub',type=int,default=1024);p.add_argument('--reasoning',default='none');a=p.parse_args()
r=pathlib.Path(__file__).resolve().parent
trial=r/a.name;trial.mkdir(exist_ok=False)
cmd=['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(r.parent/'MoE/start-moe.ps1'),'-ModelPath',a.model,'-Alias',a.alias,'-KVType',a.kv,'-UBatch',str(a.ub),'-Port','18083']
proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,cwd=r.parent,creationflags=0x08000000)
chunks=[]
def reader():
 while chunk:=proc.stdout.read(65536):chunks.append(chunk)
t=threading.Thread(target=reader);t.start()
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
pid=None
try:
 for _ in range(180):
  if proc.poll() is not None:raise RuntimeError('launcher exited before readiness')
  try:
   with opener.open('http://127.0.0.1:18083/health',timeout=2) as response:
    if response.status==200:break
  except Exception:time.sleep(1)
 else:raise TimeoutError('launcher readiness')
 ps=f"Get-CimInstance Win32_Process -Filter 'ParentProcessId={proc.pid}' | Where-Object {{$_.Name -eq 'llama-server.exe'}} | Select-Object -ExpandProperty ProcessId"
 pid=int(subprocess.check_output(['powershell.exe','-NoProfile','-Command',ps],text=True).strip())
 print('Delivered launcher healthy; server PID',pid,flush=True)
 subprocess.run([sys.executable,str(r/'functional.py'),'--model',a.alias,'--reasoning',a.reasoning,'--port','18083','--max-tokens','512','--long','--output',str(trial/'functional.json')],check=True)
 subprocess.run([sys.executable,str(r/'chat_cache_test.py'),'--model',a.alias,'--reasoning',a.reasoning,'--port','18083','--max-tokens','512','--pid',str(pid),'--length','8192','--output',str(trial/'chat-cache.json')],check=True)
finally:
 if pid:
  subprocess.run(['powershell.exe','-NoProfile','-Command',f'Stop-Process -Id {pid} -ErrorAction SilentlyContinue'],check=False)
 else:
  subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 try:proc.wait(timeout=15)
 except subprocess.TimeoutExpired:proc.terminate()
 t.join(timeout=10)
 (trial/'server.log').write_bytes(b''.join(chunks))
