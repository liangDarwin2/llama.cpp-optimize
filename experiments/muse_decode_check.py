"""Compare CPU projections on the installed Muse weights without dumping tensors."""
import contextlib
import ctypes as C
import hashlib
import io
import json
import os
from pathlib import Path
import random
import runpy
import statistics
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
model = Path(r'C:\Users\liang\Downloads\gguf\Muse-Glimmer-30B-UD-IQ2_XXS.gguf')

class Params(C.Structure):
    _fields_ = [('size', C.c_size_t), ('data', C.c_void_p), ('no_alloc', C.c_bool)]

def bench(folder, model, nt):
    assert C.windll.kernel32.SetProcessAffinityMask(C.c_void_p(-1), 0x5555 if nt==8 else 0xFF5555)
    sys.argv = ['inspect_gguf.py','--model',str(model),'--output',os.devnull]
    with contextlib.redirect_stdout(io.StringIO()):
        gguf = runpy.run_path(str(root/'inspect_gguf.py'))
    base = C.CDLL(str(root.parent/'ModelRouter/muse/ggml-base.dll'))
    cpu = C.CDLL(str(folder/'ggml-cpu.dll'))
    ptr, i, n = C.c_void_p, C.c_int, C.c_int64
    def fn(lib, name, ret, *args):
        f = getattr(lib,'ggml_'+name)
        f.restype, f.argtypes = ret, args
        return f
    fn(cpu,'cpu_init',None)()
    init = fn(base,'init',ptr,Params)
    free = fn(base,'free',None,ptr)
    graph = fn(base,'new_graph',ptr,ptr)
    tensor = fn(base,'new_tensor_2d',ptr,ptr,i,n,n)
    mul = fn(base,'mul_mat',ptr,ptr,ptr,ptr)
    data = fn(base,'get_data',ptr,ptr)
    size = fn(base,'nbytes',C.c_size_t,ptr)
    expand = fn(base,'build_forward_expand',None,ptr,ptr)
    compute = fn(cpu,'graph_compute_with_ctx',i,ptr,ptr,i)
    rng = random.Random(175)
    rows = {}
    with model.open('rb') as f:
        for t in gguf['tensors']:
            names = {'output.weight'}
            if '1.5' in model.name:
                names.update({'blk.0.ffn_up.weight', 'blk.0.ffn_down.weight', 'blk.8.ffn_down.weight',
                              'blk.12.ffn_up.weight', 'blk.34.ffn_up.weight'})
            if t['name'] not in names:
                continue
            k, m = t['dims'][:2]
            for batch in [int(os.getenv('MUSE_CHECK_BATCH','1'))]:
                ctx = init(Params(t['padded_bytes']+192*2**20,None,False))
                try:
                    g = graph(ctx)
                    a = tensor(ctx,t['type'],k,m)
                    b = tensor(ctx,0,k,batch)
                    f.seek(gguf['data_start']+t['offset'])
                    assert size(a) <= t['padded_bytes']
                    assert f.readinto((C.c_char*size(a)).from_address(data(a))) == size(a)
                    v = (C.c_float*8192)(*(rng.uniform(-3,3) for _ in range(8192)))
                    for off in range(0,size(b),C.sizeof(v)):
                        C.memmove(data(b)+off,v,min(C.sizeof(v),size(b)-off))
                    out = mul(ctx,a,b)
                    split = batch==8 and os.getenv('MUSE_SPLIT_REF')=='1' and t['type'] in (18,21,22)
                    if split:
                        ref_input = tensor(ctx,0,k,4)
                        out = mul(ctx,a,ref_input)
                    expand(g,out)
                    times = []
                    digest_obj = hashlib.sha256()
                    for it in range(2 if split else 6 if batch>1 else 12):
                        if split:
                            C.memmove(data(ref_input),data(b)+it*size(ref_input),size(ref_input))
                        start = time.perf_counter()
                        assert compute(ctx,g,nt)==0
                        times.append(1000*(time.perf_counter()-start))
                        if split or it==0: digest_obj.update((C.c_char*size(out)).from_address(data(out)))
                    key = t['name']+'/'+str(t['type'])
                    digest = digest_obj.hexdigest()
                    rows[key] = [digest, round(statistics.median(times[1:]),3)]
                finally:
                    free(ctx)
    assert len(rows)==len(names)
    return rows

if __name__=='__main__':
    if len(sys.argv)>1:
        folder,nt=Path(sys.argv[1]),int(sys.argv[2])
        results=bench(folder,model.with_name(model.name.replace('Glimmer-','Glimmer-1.5-')),nt)
        results.update(bench(folder,model,nt))
        print(json.dumps(results))
    else:
        def measure(folder, nt, switch='1'):
            env = dict(os.environ,GGML_CPU_MUSE_GLIMMER=switch,MUSE_SPLIT_REF=str(int(folder==baseline)))
            result = subprocess.check_output([sys.executable,'-B',__file__,str(folder),str(nt)],env=env)
            return json.loads(result)
        baseline=root.parent/'ModelRouter/rollback-before-muse-decode/muse'
        tuned=root/'build-ptq-sm120/bin'
        original=measure(baseline,8)
        new=measure(tuned,8)
        mixed=measure(tuned,16) if os.getenv('MUSE_CHECK_BATCH','1')=='1' else new
        for key,(digest,ms) in original.items():
            print(key,digest==new[key][0]==mixed[key][0],ms,new[key][1],mixed[key][1])
        assert all(original[k][0]==v[0]==mixed[k][0] for k,v in new.items())
