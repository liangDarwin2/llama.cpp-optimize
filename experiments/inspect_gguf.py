"""Read metadata and tensor directory only; never map or modify weights."""
import struct, json, pathlib, re, argparse
p=argparse.ArgumentParser();p.add_argument('--model',default=r'C:\Users\liang\Downloads\gguf\Inkling-2-Mini-UD-IQ1_S.gguf');p.add_argument('--output',default=str(pathlib.Path(__file__).with_name('model-metadata.json')));a=p.parse_args()
model=pathlib.Path(a.model)
with model.open('rb') as f:
    def read(fmt):return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
    def string():return f.read(read('Q')).decode('utf-8',errors='replace')
    def value(t):
        if t==8:return string()
        if t==9:
            st,n=read('I'),read('Q')
            return [value(st) for _ in range(n)]
        return read({0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[t])
    assert f.read(4)==b'GGUF'
    version,nt,nk=read('I'),read('Q'),read('Q')
    meta={}
    for _ in range(nk):
        key=string();v=value(read('I'))
        if not key.startswith('tokenizer.'):meta[key]=v
    tensors=[]
    for _ in range(nt):
        name=string(); dims=[read('Q') for _ in range(read('I'))]
        tensors.append(dict(name=name,dims=dims,type=read('I'),offset=read('Q')))
    alignment=meta.get('general.alignment',32)
    data_start=(f.tell()+alignment-1)//alignment*alignment
ordered=sorted(tensors,key=lambda x:x['offset'])
pattern=re.compile(r'blk\.([0-5]|1[89]|2[0-3])\.ffn_(up|down|gate_up|gate)_(ch|)exps')
by_layer={}
for i,t in enumerate(ordered):
    end=ordered[i+1]['offset'] if i+1<len(ordered) else model.stat().st_size-data_start
    t['padded_bytes']=end-t['offset']
    if 'exps' in t['name']:
        t['cpu_override']=bool(pattern.search(t['name']))
        layer=t['name'].split('.')[1]
        by_layer[layer]=by_layer.get(layer,0)+t['padded_bytes']
result=dict(version=version,metadata=meta,tensors=ordered,expert_bytes_by_layer=by_layer)
pathlib.Path(a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'metadata':meta,'expert_MiB_by_layer':{k:round(v/2**20,2) for k,v in by_layer.items()}},indent=2))
