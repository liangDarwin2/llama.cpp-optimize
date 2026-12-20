"""Check gate/up/SwiGLU fusion on the installed Muse weights without dumping tensors."""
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
    swiglu = fn(base,'swiglu_split',ptr,ptr,ptr,ptr)
    ctx=init(Params(150*2**20,None,False))
    try:
        index = {t['name']:t for t in gguf['tensors']}
        layer = 35 if '1.5' in model.name else 0
        g = graph(ctx)
        x = tensor(ctx,0,6656,1)
        with model.open('rb') as f:
            def weight(which):
                t=index[f'blk.{layer}.ffn_{which}.weight']
                w=tensor(ctx,t['type'],*t['dims'][:2])
                f.seek(gguf['data_start']+t['offset'])
                assert f.readinto((C.c_char*size(w)).from_address(data(w)))==size(w)
                return w
            a=mul(ctx,weight('gate'),x)
            b=mul(ctx,weight('up'),x)
        z=swiglu(ctx,a,b)
        expand(g,z)
        hashes=[]
        for _ in range(4):
            samples=(C.c_float*6656)(*(rng.uniform(-3,3) for _ in range(6656)))
            C.memmove(data(x),samples,size(x))
            assert compute(ctx,g,nt)==0
            hashes.append(hashlib.sha256((C.c_char*size(z)).from_address(data(z))).hexdigest())
        return hashes
    finally:
        free(ctx)

if len(sys.argv)>1:
    folder,nt=Path(sys.argv[1]),int(sys.argv[2])
    results=bench(folder,model.with_name(model.name.replace('Glimmer-','Glimmer-1.5-')),nt)
    results+=bench(folder,model,nt)
    print(json.dumps(results))
else:
    def measure(folder,nt):
        env=dict(os.environ,GGML_CPU_MUSE_GLIMMER='1',GGML_CPU_DISABLE_FUSION='0')
        return json.loads(subprocess.check_output([sys.executable,'-B',__file__,str(folder),str(nt)],env=env))
    base=measure(root.parent/'ModelRouter/rollback-before-muse-schedule/muse',8)
    for n in (1,8,16):
        result=measure(root/'build-ptq-sm120/bin',n)
        assert result==base
        print(n,'threads:',len(result),'identical outputs')
