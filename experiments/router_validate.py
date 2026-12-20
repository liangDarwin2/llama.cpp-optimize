"""Exercise the native router and protocol endpoints; no Python proxy is used."""
import ctypes as c
import argparse
from ctypes import wintypes as w
from collections import deque
import json, os, subprocess, threading, time, urllib.request
from pathlib import Path
from ptq_monitor import Monitor

ROOT=Path(__file__).resolve().parent
K=c.WinDLL('kernel32',use_last_error=True)
class Entry(c.Structure):
    _fields_=[('size',w.DWORD),('usage',w.DWORD),('pid',w.DWORD),('heap',c.c_size_t),
              ('module',w.DWORD),('threads',w.DWORD),('parent',w.DWORD),('priority',w.LONG),('flags',w.DWORD),('name',w.WCHAR*260)]
K.CreateToolhelp32Snapshot.argtypes=[w.DWORD,w.DWORD];K.CreateToolhelp32Snapshot.restype=w.HANDLE
K.Process32FirstW.argtypes=[w.HANDLE,c.POINTER(Entry)];K.Process32NextW.argtypes=K.Process32FirstW.argtypes
K.OpenProcess.argtypes=[w.DWORD,w.BOOL,w.DWORD];K.OpenProcess.restype=w.HANDLE
K.GetExitCodeProcess.argtypes=[w.HANDLE,c.POINTER(w.DWORD)]
K.TerminateProcess.argtypes=[w.HANDLE,w.UINT];K.CloseHandle.argtypes=[w.HANDLE]
def children(parent):
    snap=K.CreateToolhelp32Snapshot(2,0);result=[]
    if snap==c.c_void_p(-1).value:raise RuntimeError('process snapshot unavailable')
    try:
        e=Entry();e.size=c.sizeof(e);ok=K.Process32FirstW(snap,c.byref(e))
        while ok:
            if e.parent==parent and e.name.lower()=='llama-server.exe':result.append(e.pid)
            ok=K.Process32NextW(snap,c.byref(e))
    finally:K.CloseHandle(snap)
    return result
class Child:
    def __init__(self,pid):
        self.pid=pid;self.h=K.OpenProcess(0x1001,False,pid)
        if not self.h:raise RuntimeError('cannot monitor child')
    def poll(self):
        code=w.DWORD()
        if not K.GetExitCodeProcess(self.h,c.byref(code)):return -1
        return None if code.value==259 else code.value
    def terminate(self):K.TerminateProcess(self.h,1)
    def close(self):K.CloseHandle(self.h)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'router-validation.json')
    parser.add_argument('--switch-model', default='qwen3.5-9b')
    settings = parser.parse_args()
    report_path = settings.output
    env=os.environ.copy();env.update(CUDA_CACHE_DISABLE='1',LLAMA_MMAP_PREFETCH='0')
    for key in ['LLAMA_ARG_LOG_FILE','LLAMA_ARG_SLOT_SAVE_PATH']:env.pop(key,None)
    env['PATH']=r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;'+env['PATH']
    command=[str(ROOT.parent/'ModelRouter/bin/llama-server.exe'),'--models-preset',str(ROOT.parent/'ModelRouter/models.ini'),
        '--models-max','1','--models-autoload','--host','0.0.0.0','--port','18090']
    p=subprocess.Popen(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    logs=deque(maxlen=2000); monitors={};stop=threading.Event();errors=[];peak_children=0
    def drain():
        for line in iter(p.stdout.readline,b''):logs.append(line.decode('utf-8','replace').rstrip())
    reader=threading.Thread(target=drain,daemon=True);reader.start()
    def watch():
        nonlocal peak_children
        while not stop.wait(.15):
            try:
                live=children(p.pid);peak_children=max(peak_children,len(live))
                for pid in live:
                    if pid not in monitors:
                        child=Child(pid);mon=Monitor(child);monitors[pid]=(child,mon);mon.thread.start()
                if len(live)>1:
                    errors.append('More than one live model subprocess')
                    for child,mon in monitors.values():
                        if child.poll() is None:child.terminate()
                    return
            except Exception as e:errors.append(str(e));return
    watcher=threading.Thread(target=watch,daemon=True);watcher.start()
    def req(path,data=None,stream=False):
        request=urllib.request.Request('http://127.0.0.1:18090'+path,
            data=None if data is None else json.dumps(data).encode(),
            headers={'Content-Type':'application/json','anthropic-version':'2023-06-01','x-api-key':'local-test'})
        with urllib.request.urlopen(request,timeout=300) as r:
            if stream:
                events=[];data_events=[]
                for raw in r:
                    line=raw.decode('utf-8').strip()
                    if line.startswith('event:'):events.append(line[6:].strip())
                    if line.startswith('data:'):
                        item=line[5:].strip()
                        if item=='[DONE]':events.append('[DONE]')
                        else:data_events.append(json.loads(item))
                return {'events':events,'data':data_events}
            return json.load(r)
    results=[];names=[]
    try:
        for _ in range(120):
            if p.poll() is not None:raise RuntimeError('router startup failed')
            try:
                listing=req('/v1/models');break
            except Exception:time.sleep(.25)
        else:raise RuntimeError('router did not start')
        names=[m['id'] for m in listing['data']]
        assert 'qwen3.8-27b' in names and settings.switch_model in names,names
        results.append({'endpoint':'GET /v1/models','models':names})
        results.append({'endpoint':'GET /models','response':req('/models')})
        model='qwen3.8-27b'
        chat={'model':model,'messages':[{'role':'user','content':'Reply with the word READY.'}], 'max_tokens':512,'temperature':0}
        results.append({'endpoint':'POST /v1/chat/completions','response':req('/v1/chat/completions',chat)})
        print('Chat Completions OK',flush=True)
        results.append({'endpoint':'POST /v1/responses','response':req('/v1/responses',
            {'model':model,'input':'What is 2 + 3?','max_output_tokens':512,'store':False})})
        stream=req('/v1/responses',{'model':model,'input':'What is 3 + 4?','max_output_tokens':512,'stream':True,'store':False},True)
        assert 'response.completed' in stream['events'],stream['events']
        results.append({'endpoint':'POST /v1/responses (SSE)','response':stream})
        print('Responses JSON/SSE OK',flush=True)
        # A different protocol and model triggers actual eviction/loading.
        messages={'model':settings.switch_model,'messages':[{'role':'user','content':'Reply with the word READY.'}],'max_tokens':512}
        results.append({'endpoint':'POST /v1/messages','response':req('/v1/messages',messages)})
        stream=req('/v1/messages',{**messages,'stream':True},True)
        assert 'message_stop' in stream['events'],stream['events']
        results.append({'endpoint':'POST /v1/messages (SSE)','response':stream})
        print('Anthropic JSON/SSE and model switch OK',flush=True)
        results.append({'endpoint':'GET /models after switch','response':req('/models')})
        results.append({'endpoint':'POST /models/unload','response':req('/models/unload',{'model':settings.switch_model})})
        results.append({'endpoint':'POST /models/load','response':req('/models/load',{'model':model})})
        stream=req('/v1/chat/completions',{**chat,'stream':True},True)
        assert '[DONE]' in stream['events']
        results.append({'endpoint':'POST /v1/chat/completions (SSE)','response':stream})
        print('Explicit unload/load and Chat SSE OK',flush=True)
    except Exception as e:errors.append(str(e));print('ERROR',e,flush=True)
    finally:
        for name in names:
            try:req('/models/unload',{'model':name})
            except Exception:pass
        deadline=time.monotonic()+15
        while children(p.pid) and time.monotonic()<deadline:time.sleep(.2)
        stop.set();watcher.join(3)
        for child,mon in monitors.values():
            if child.poll() is None:child.terminate()
        if p.poll() is None:p.terminate()
        p.wait(10);reader.join(3)
        reports={str(pid):mon.summary() for pid,(child,mon) in monitors.items()}
        for child,mon in monitors.values():child.close()
        report={'command':command,'errors':errors,'max_live_model_processes':peak_children,'children':reports,
                'results':results,'log_tail':list(logs)[-35:]}
        report_path.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
        print('saved',report_path,'errors=',errors,'max resident children=',peak_children,flush=True)
    return int(bool(errors) or any(x['abort_reason'] for x in reports.values()))
if __name__=='__main__':raise SystemExit(main())
