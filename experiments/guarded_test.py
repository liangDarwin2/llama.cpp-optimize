"""Bounded test runner: in-memory logs, passive counters, report after process exit."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from ptq_monitor import Monitor

ap=argparse.ArgumentParser()
ap.add_argument('--report',type=Path,required=True)
ap.add_argument('--timeout',type=int,default=900)
ap.add_argument('command',nargs=argparse.REMAINDER)
a=ap.parse_args()
env=os.environ.copy();env['CUDA_CACHE_DISABLE']='1';env['PATH']=r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;'+env['PATH']
env.pop('LLAMA_ARG_LOG_FILE',None)
logs=deque(maxlen=2500);failures=[]
start=time.monotonic()
p=subprocess.Popen(a.command,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
def drain():
    for line in iter(p.stdout.readline,b''):
        line=line.decode('utf-8','replace').rstrip();logs.append(line)
        if any(s in line for s in ['FAIL','error:', 'mismatch','NMSE =','not supported']):
            if len(failures)<100:failures.append(line)
t=threading.Thread(target=drain,daemon=True);t.start()
m=Monitor(p);m.thread.start()
timed_out=False
try:p.wait(a.timeout)
except subprocess.TimeoutExpired:
    timed_out=True;p.terminate();p.wait(15)
t.join(5)
report={'command':a.command,'exit_code':p.returncode,'wall_seconds':time.monotonic()-start,
        'timed_out':timed_out,'monitor':m.summary(),'failures_or_skips':failures,'tail':list(logs)[-30:]}
a.report.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False))
raise SystemExit(1 if p.returncode or m.reason or timed_out else 0)
