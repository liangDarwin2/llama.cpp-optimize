"""Chat/retry cache probes. States and responses stay in RAM; one final report write."""
import argparse,json,pathlib,urllib.request,time,threading,subprocess
from memory_win import sample,GPUCounters
p=argparse.ArgumentParser();p.add_argument('--port',type=int);p.add_argument('--pid',type=int);p.add_argument('--output');p.add_argument('--length',type=int,default=8192);p.add_argument('--model',default='inkling-2-mini');p.add_argument('--max-tokens',type=int,default=256);p.add_argument('--reasoning',default='none');a=p.parse_args()
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def post(path,data):
 req=urllib.request.Request(f'http://127.0.0.1:{a.port}'+path,json.dumps(data).encode(),{'Content-Type':'application/json'})
 with opener.open(req,timeout=600) as r:return json.load(r)
filler='The archive contains ordinary notes about weather, gardens, and library shelves.\n'
count=len(post('/tokenize',{'content':filler,'add_special':False})['tokens'])
base=[{'role':'system','content':'Answer briefly and accurately.'},{'role':'user','content':filler*(a.length//count)+'\nThe secret code is SILVER-7391. Reply with only that code.'}]
rows=[];samples=[];stop=threading.Event()
def monitor():
 gpu=GPUCounters(a.pid)
 try:
  while not stop.is_set():
   s={'time':time.time(),**sample(a.pid),**gpu.sample()}
   samples.append(s);stop.wait(.25)
 finally:gpu.close()
t=threading.Thread(target=monitor);t.start()
def chat(name,messages,cache=True):
 start=time.perf_counter();r=post('/v1/chat/completions',{'model':a.model,'messages':messages,'temperature':0,'seed':1234,'max_tokens':a.max_tokens,'cache_prompt':cache,'reasoning_effort':a.reasoning})
 row={'name':name,'wall_s':time.perf_counter()-start,'timings':r.get('timings'),'usage':r.get('usage'),'choice':r['choices'][0],'memory':sample(a.pid)}
 rows.append(row);print(json.dumps({k:row[k] for k in ['name','wall_s','timings','usage']},ensure_ascii=True),flush=True)
 return r['choices'][0]['message']
try:
 first=chat('first_cold',base)
 chat('same_first_retry',base)
 history=base+[{'role':'assistant','content':first.get('content') or ''},{'role':'user','content':'What was the secret code? Reply with only the code.'}]
 second=chat('second_turn_no_reasoning',history)
 history+= [{'role':'assistant','content':second.get('content') or ''},{'role':'user','content':'Repeat the code once more.'}]
 chat('third_turn',history)
 chat('third_turn_uncached_control',history,False)
 # A separate title/helper task can evict a single live slot even during a UI's first turn.
 chat('title_helper',[{'role':'user','content':'Give a short title for a conversation about a secret code.'}])
 chat('first_after_unrelated_task',base)
finally:
 stop.set();t.join()
 result={'rows':rows,'samples':samples,'peaks':{k:max((s.get(k,0) for s in samples),default=0) for k in ['rss_MiB','private_MiB','gpu_process_dedicated_MiB','gpu_process_shared_MiB']}}
 pathlib.Path(a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
