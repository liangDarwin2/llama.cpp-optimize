"""Temporary in-memory diagnostic proxy. Never writes chat bodies or checkpoints to disk."""
import collections,threading,json,time,pathlib,subprocess,os,http.client,http.server,hashlib,sys
from memory_win import sample,GPUCounters
root=pathlib.Path(__file__).resolve().parent
cfg=json.loads((root/'trim-q8-u1024/config.json').read_text());args=cfg['argv']
args[0]=str(root.parent/'llama-server.exe')
args[args.index('--port')+1]='18084';args[args.index('--ctx-checkpoints')+1]='2'
env=os.environ.copy();env['LLAMA_MMAP_TRIM_GPU']='1';env['PATH']=r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;'+env['PATH']
events=collections.deque(maxlen=4000);lock=threading.Lock();serial=0
def event(kind,**data):
 global serial
 with lock:
  serial+=1;events.append({'seq':serial,'time':time.time(),'kind':kind,**data})
server=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,cwd=root.parent,creationflags=0x08000000)
def logs():
 for raw in iter(server.stdout.readline,b''):
  line=raw.decode('utf-8',errors='replace').strip()
  if any(x in line for x in ['print_timing:','processing task','selected slot','context checkpoint','forcing full prompt','cache reuse','stop processing:','POST /v1/','n_ctx_per_seq','KV buffer size','compute buffer size']):event('server',line=line)
threading.Thread(target=logs,daemon=True).start()
class Handler(http.server.BaseHTTPRequestHandler):
 protocol_version='HTTP/1.1'
 def log_message(self,*unused):pass
 def do_GET(self):self.handle_request()
 def do_POST(self):self.handle_request()
 def do_OPTIONS(self):self.handle_request()
 def handle_request(self):
  if self.path.startswith('/_diagnostic'):
   if self.client_address[0] not in ('127.0.0.1','::1'):
    self.send_response(403);self.send_header('Content-Length','0');self.end_headers();return
   with lock:data={'server_pid':server.pid,'server_exit':server.poll(),'memory':sample(server.pid),'events':list(events)}
   b=json.dumps(data).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b);return
  body=self.rfile.read(int(self.headers.get('Content-Length','0')))
  if body:
   try:
    d=json.loads(body);messages=d.get('messages',[])
    event('request',path=self.path,body_bytes=len(body),body_sha256=hashlib.sha256(body).hexdigest(),stream=d.get('stream'),cache_prompt=d.get('cache_prompt','default'),max_tokens=d.get('max_tokens'),tool_count=len(d.get('tools',[])),messages=[{'role':m.get('role'),'chars':len(json.dumps(m,ensure_ascii=False)),'sha256':hashlib.sha256(json.dumps(m,sort_keys=True).encode()).hexdigest()} for m in messages])
   except Exception:event('request',path=self.path,body_bytes=len(body))
  conn=http.client.HTTPConnection('127.0.0.1',18084,timeout=900)
  try:
   headers={k:v for k,v in self.headers.items() if k.lower() not in ['host','connection','transfer-encoding','content-length']};headers['Content-Length']=str(len(body));headers['Connection']='close'
   conn.request(self.command,self.path,body=body,headers=headers);r=conn.getresponse()
   self.send_response(r.status)
   for k,v in r.getheaders():
    if k.lower() not in ['connection','transfer-encoding','content-length']:self.send_header(k,v)
   self.send_header('Transfer-Encoding','chunked');self.end_headers()
   while chunk:=r.read1(16384):
    self.wfile.write(f'{len(chunk):X}\r\n'.encode()+chunk+b'\r\n');self.wfile.flush()
   self.wfile.write(b'0\r\n\r\n');self.wfile.flush();event('response',status=r.status,path=self.path)
  except (BrokenPipeError,ConnectionResetError):event('client_disconnected',path=self.path)
  except Exception as e:event('proxy_error',error=str(e));self.close_connection=True
  finally:conn.close()
try:
 print('API listener 0.0.0.0:18081; diagnostics localhost only; backend PID',server.pid,flush=True)
 http.server.ThreadingHTTPServer(('0.0.0.0',18081),Handler).serve_forever()
finally:
 server.terminate();server.wait(timeout=20)
