"""Compare full next-token distributions at fixed teacher-forced prefixes.

This is a numerical regression probe, not a general quality benchmark.
The small probability archive is written once after the whole probe.
"""
import argparse,array,json,math,pathlib,urllib.request,zipfile,io
p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=18083);p.add_argument('--output',required=True);p.add_argument('--reference');a=p.parse_args()
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def post(path,data):
    req=urllib.request.Request(f'http://127.0.0.1:{a.port}'+path,json.dumps(data).encode(),{'Content-Type':'application/json'})
    with opener.open(req,timeout=1800) as r:return json.load(r)
prompts=[
    'The capital of France is',
    'Question: What is 17 + 25? Answer:',
    'def factorial(n):\n    if n <= 1:\n        return 1\n    return',
    '请将“Good morning”翻译成中文：',
    'A ball is placed in the red box. The red box is inside the cupboard. Where is the ball? It is',
    'The sequence is 2, 4, 8, 16, 32,',
]
records=[];vectors=[]
for idx,prompt in enumerate(prompts):
    # Include a long prefill probe to exercise quantized banded attention.
    if idx>=3:prompt=('The notebook contains observations about trees, rivers, and clouds.\n'*120)+prompt
    tokens=post('/tokenize',{'content':prompt,'add_special':False})['tokens']
    r=post('/completion',{'prompt':tokens,'n_predict':1,'temperature':0,'seed':1234,'cache_prompt':False,'n_probs':201024,'post_sampling_probs':False,'return_tokens':True,'ignore_eos':True})
    probs=r['completion_probabilities'][0]['top_logprobs']
    size=max(x['id'] for x in probs)+1
    v=array.array('f',[0.0])*size
    for x in probs:v[x['id']]=math.exp(x['logprob'])
    total=sum(v);v=array.array('f',(x/total for x in v))
    records.append({'index':idx,'input_tokens':tokens,'content':r['content'],'vocab_size':size,'mass_before_normalization':total,'probability_count':len(probs)})
    vectors.append(v)
    print(json.dumps({'index':idx,'n_tokens':len(tokens),'vocab_size':size,'content':r['content']},ensure_ascii=False),flush=True)
report={'records':records}
if a.reference:
    comparisons=[]
    with zipfile.ZipFile(a.reference) as z:
        ref=json.loads(z.read('metadata.json'))
        for i,v in enumerate(vectors):
            assert records[i]['input_tokens']==ref['records'][i]['input_tokens']
            b=array.array('f');b.frombytes(z.read(f'{i}.f32'));assert len(b)==len(v)
            kl=sum(x*math.log(x/max(y,1e-38)) for x,y in zip(b,v) if x>0)
            comparisons.append({'index':i,'kl_reference_to_candidate':kl,'max_probability_delta':max(abs(x-y) for x,y in zip(b,v)),'top1_equal':max(range(len(b)),key=b.__getitem__)==max(range(len(v)),key=v.__getitem__)})
    report['comparison']=comparisons
    print(json.dumps(comparisons),flush=True)
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED) as z:
    z.writestr('metadata.json',json.dumps(report,ensure_ascii=False))
    for i,v in enumerate(vectors):z.writestr(f'{i}.f32',v.tobytes())
pathlib.Path(a.output).write_bytes(buf.getvalue())
