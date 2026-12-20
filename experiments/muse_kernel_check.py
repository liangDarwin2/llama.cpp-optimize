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

def bench(folder):
    sys.argv = ['inspect_gguf.py','--model',str(model),'--output',os.devnull]
    with contextlib.redirect_stdout(io.StringIO()):
        gguf = runpy.run_path(str(root/'inspect_gguf.py'))
    base = C.CDLL(str(folder/'ggml-base.dll'))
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
            if t['name'] not in {'blk.0.ffn_up.weight','blk.0.ffn_down.weight',
                                  'blk.0.attn_q.weight','blk.0.attn_output.weight'}:
                continue
            k, m = t['dims']
            for batch in [1, 64, 256]:
                ctx = init(Params(184*2**20,None,False))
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
                    expand(g,out)
                    times = []
                    for it in range(6 if batch==1 else 4):
                        start = time.perf_counter()
                        assert compute(ctx,g,8)==0
                        times.append(1000*(time.perf_counter()-start))
                    key = t['name']+'/'+str(batch)
                    digest = hashlib.sha256((C.c_char*size(out)).from_address(data(out))).hexdigest()
                    rows[key] = [digest, round(statistics.median(times[1:]),3)]
                finally:
                    free(ctx)
    assert len(rows)==12
    return rows

if __name__=='__main__':
    if len(sys.argv)>1:
        print(json.dumps(bench(Path(sys.argv[1]))))
    else:
        def measure(folder, switch):
            env = dict(os.environ,GGML_CPU_MUSE_GLIMMER=switch)
            result = subprocess.check_output([sys.executable,'-B',__file__,str(folder)],env=env)
            return json.loads(result)
        original = measure(root.parent/'ModelRouter/bin','0')
        tuned = measure(root/'build-ptq-sm120/bin','1')
        for key,(digest,ms) in original.items():
            print(key, digest==tuned[key][0], ms, tuned[key][1])
        assert all(original[k][0]==v[0] for k,v in tuned.items())
        (root/'muse-kernels.json').write_text(json.dumps(dict(original=original,tuned=tuned),indent=2))
