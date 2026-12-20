"""Compare actual built CPU codecs against the read-only Prism reference DLL."""
import ctypes as c
from pathlib import Path
import random
import struct
import json

ROOT=Path(__file__).resolve().parent
paths=[ROOT/'build-ptq-sm120/bin/ggml-base.dll',Path(r'C:\Users\liang\Downloads\workspace\llama.cpp-prism\build\bin\ggml-base.dll')]
class Init(c.Structure):
    _fields_=[('size',c.c_size_t),('buffer',c.c_void_p),('no_alloc',c.c_bool)]
libs=[]
for p in paths:
    lib=c.CDLL(str(p))
    lib.ggml_init.argtypes=[Init];lib.ggml_init.restype=c.c_void_p
    lib.ggml_free.argtypes=[c.c_void_p]
    ctx=lib.ggml_init(Init(0,None,True)); assert ctx
    lib.ggml_free(ctx)
    lib.ggml_type_size.argtypes=[c.c_int];lib.ggml_type_size.restype=c.c_size_t
    lib.ggml_blck_size.argtypes=[c.c_int];lib.ggml_blck_size.restype=c.c_int64
    assert lib.ggml_type_size(143)==28 and lib.ggml_blck_size(143)==128
    lib.dequantize_row_ptq1_0.argtypes=[c.c_void_p,c.c_void_p,c.c_int64]
    lib.quantize_row_ptq1_0_ref.argtypes=[c.c_void_p,c.c_void_p,c.c_int64]
    libs.append(lib)
r=random.Random(4701)
cases=0
for blocks in [1,2,8,40,48,136]:
    for trial in range(50):
        raw=b''.join(bytes(r.randrange(256) for _ in range(26))+struct.pack('<e',r.uniform(-2,2)) for _ in range(blocks))
        inp=c.create_string_buffer(raw)
        outputs=[(c.c_float*(128*blocks))() for _ in libs]
        for lib,out in zip(libs,outputs):lib.dequantize_row_ptq1_0(inp,out,128*blocks)
        assert bytes(outputs[0])==bytes(outputs[1]),(blocks,trial,'dequant')
        floats=(c.c_float*(128*blocks))(*(r.uniform(-1,1) for _ in range(128*blocks)))
        packed=[c.create_string_buffer(28*blocks) for _ in libs]
        for lib,out in zip(libs,packed):lib.quantize_row_ptq1_0_ref(floats,out,128*blocks)
        assert packed[0].raw==packed[1].raw,(blocks,trial,'quant')
        cases+=1
print(json.dumps({'codec_cases':cases,'source_target_bit_exact':True,'block_size':128,'bytes':28,'type':143}))
