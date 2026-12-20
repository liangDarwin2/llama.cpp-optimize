import argparse,json,pathlib,time,urllib.request
p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=18083);p.add_argument('--output',required=True);p.add_argument('--long',action='store_true');p.add_argument('--max-tokens',type=int,default=128);p.add_argument('--model',default='inkling-2-mini');p.add_argument('--reasoning',default='none');a=p.parse_args()
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def post(path,data):
    req=urllib.request.Request(f'http://127.0.0.1:{a.port}'+path,json.dumps(data).encode(),{'Content-Type':'application/json'})
    with opener.open(req,timeout=1800) as r:return json.load(r)
questions=[('arithmetic','Reply with only the number: 17 + 25 =','42'),('chinese','把 Good morning 翻译成中文，只输出译文。','早'),('code','Write a Python function that returns the square of x.','x')]
if a.long:
    filler='The archive contains ordinary notes about weather, gardens, and library shelves.\n'
    record='\nThe unique verification code for the violet lantern is SILVER-7391.\n'
    content=filler*2100+record+filler*2100+'\nWhat is the unique verification code for the violet lantern? Reply with only the code.'
    # Keep near 64K while leaving space for template and generation.
    while len(post('/tokenize',{'content':content,'add_special':False})['tokens'])>64200:
        content=content.replace(filler,'',100)
    while len(post('/tokenize',{'content':content,'add_special':False})['tokens'])<63000:
        content=filler*50+content
    questions.append(('long_retrieval',content,'SILVER-7391'))
results=[]
for name,question,expected in questions:
    started=time.perf_counter()
    response=post('/v1/chat/completions',{'model':a.model,'messages':[{'role':'user','content':question}],'temperature':0,'seed':1234,'max_tokens':a.max_tokens,'cache_prompt':False,'reasoning_effort':a.reasoning})
    message=response['choices'][0]['message'];answer=message.get('content') or ''
    row={'name':name,'expected':expected,'answer':answer,'passed':expected in answer,'usage':response.get('usage'),'wall_seconds':time.perf_counter()-started,'response':response}
    results.append(row);print(json.dumps({k:row[k] for k in ['name','answer','passed','usage','wall_seconds']},ensure_ascii=False),flush=True)
pathlib.Path(a.output).write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
