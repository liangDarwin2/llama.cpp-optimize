"""Selective, auditable PTQ1 port from the read-only Prism checkout."""
from pathlib import Path
import re

S = Path(r'C:\Users\liang\Downloads\workspace\llama.cpp-prism')
T = Path(__file__).parent / 'engine'

def read(p): return p.read_text(encoding='utf-8')
def write(f, s): (T / f).write_text(s, encoding='utf-8', newline='\n')
def replace(f, a, b, count=1):
    s = read(T/f)
    assert s.count(a) == count, (f, a, s.count(a), count)
    write(f, s.replace(a,b))
def function(f, name):
    s = read(S/f)
    m = re.search(r'^.*\b' + re.escape(name) + r'\([^;]*?\)\s*\{', s, re.M)
    assert m, (f,name)
    # Functions in this port have closing braces at column zero.
    end = s.index('\n}', m.end()) + 2
    return s[m.start():end] + '\n'
def insert(f, anchor, text): replace(f,anchor,text+'\n'+anchor)
def source_lines(f, pattern):
    return '\n'.join(x for x in read(S/f).splitlines() if re.search(pattern,x))+'\n'

f='ggml/include/ggml.h'
replace(f, '        GGML_TYPE_COUNT   = 44,', '        GGML_TYPE_PTQ1_0  = 143, // Prism private, 128 weights in 28 bytes\n        GGML_TYPE_COUNT   = 144,')
insert(f, '        GGML_FTYPE_MOSTLY_Q2_0    = 28,', '        GGML_FTYPE_MOSTLY_PTQ1_0 = 129, // Prism group-128 ternary')
f='ggml/src/ggml-common.h'
s=read(S/f); start=s.index('#define QK_PTQ1_0'); end=s.index('\n',s.index('"wrong ptq1_0 block size/padding");',start))
insert(f,'#define QK4_0 32',s[start:end])
insert(f,'#define QI4_0 ', '') if False else None
replace(f,'#define QR2_0 1','#define QR2_0 1\n\n#define QI_PTQ1_0 (QK_PTQ1_0 / 32)\n#define QR_PTQ1_0 1')
f='ggml/src/ggml-quants.h'
insert(f,'// Dequantization',source_lines(f,r'GGML_API.*ptq1_0'))
f='ggml/src/ggml-quants.c'
s=read(S/f); start=s.index('// ====================== PTQ1_0'); end=s.index('size_t quantize_q4_0(',start)
insert(f,'size_t quantize_q4_0(',s[start:end])
replace(f,'        case GGML_TYPE_TQ1_0:', '        case GGML_TYPE_PTQ1_0:\n            {\n                VALIDATE_ROW_DATA_D_F16_IMPL(block_ptq1_0, data, nb);\n            } break;\n        case GGML_TYPE_TQ1_0:')
for f in ['ggml/src/ggml.c','ggml/src/ggml-cpu/ggml-cpu.c']:
    s=read(S/f); start=s.index('    [GGML_TYPE_PTQ1_0]'); end=s.index('\n    },',start)+7
    block=s[start:end]
    if 'ggml-cpu' in f:
        block=re.sub(r'#if defined \(__ARM_FEATURE_MATMUL_INT8\).*?#endif', '        .nrows                    = 1,', block, flags=re.S)
    insert(f,'    [GGML_TYPE_Q4_0] = {',block)
f='ggml/src/ggml.c'
insert(f,'        case GGML_FTYPE_MOSTLY_Q5_0:',source_lines(f,r'case GGML_FTYPE_MOSTLY_PTQ1_0').rstrip()) if False else None
for pattern,anchor in [(r'case GGML_FTYPE_MOSTLY_PTQ1_0','        case GGML_FTYPE_MOSTLY_Q2_0:'),(r'case GGML_TYPE_PTQ1_0: result','        case GGML_TYPE_Q2_0:    result')]:
    s=read(T/f); line=next(x for x in s.splitlines() if anchor in x)
    insert(f,line,source_lines(f,pattern).rstrip())
f='ggml/src/ggml-cpu/quants.h'
insert(f,'// Quantization',source_lines(f,r'^void .*ptq1_0'))
f='ggml/src/ggml-cpu/quants.c'
insert(f,'void quantize_row_q4_0(',function(f,'quantize_row_ptq1_0'))
insert(f,'void ggml_vec_dot_q4_0_q8_0_generic(',function(f,'ggml_vec_dot_ptq1_0_q8_0_generic'))
f='ggml/src/ggml-cpu/arch-fallback.h'
replace(f,'#pragma once','#pragma once\n\n// PTQ1 uses the portable reference on all CPU architectures.\n#define ggml_vec_dot_ptq1_0_q8_0_generic ggml_vec_dot_ptq1_0_q8_0')
f='ggml/src/ggml-cpu/ops.cpp'
s=read(T/f); n=s.count('        case GGML_TYPE_Q2_0:')
replace(f,'        case GGML_TYPE_Q2_0:','        case GGML_TYPE_PTQ1_0:\n        case GGML_TYPE_Q2_0:',n)
f='include/llama.h'
insert(f,'        LLAMA_FTYPE_GUESSED = 1024,',source_lines(f,r'LLAMA_FTYPE_MOSTLY_PTQ1_0').rstrip())
f='src/llama-model-loader.cpp'
for pattern,anchor in [(r'case LLAMA_FTYPE_MOSTLY_PTQ1_0','        case LLAMA_FTYPE_MOSTLY_Q2_0:'),(r'case GGML_TYPE_PTQ1_0','            case GGML_TYPE_Q2_0:')]:
    line=next(x for x in read(T/f).splitlines() if anchor in x)
    insert(f,line,source_lines(f,pattern).rstrip())
f='gguf-py/gguf/constants.py'
for pattern,anchor in [(r'^    PTQ1_0 ',r'^    Q2_0 '),(r'^    MOSTLY_PTQ1_0 ',r'^    MOSTLY_Q2_0 '),(r'^    GGMLQuantizationType.PTQ1_0:',r'^    GGMLQuantizationType.Q2_0:')]:
    line=next(x for x in read(T/f).splitlines() if re.search(anchor,x))
    text=source_lines(f,pattern).rstrip()
    if 'MOSTLY_PTQ' in text: text=text.replace('129','143') # Published GGUF file type, as in llama.h.
    insert(f,line,text)
f='tests/test-ptq1_0-element-map.cpp'
assert not (T/f).exists()
write(f,read(S/f))
f='tests/CMakeLists.txt'
write(f,read(T/f)+'\nllama_add_test(test-ptq1_0-element-map)\n')
print('PTQ1 core/CPU port applied; no source checkout writes.')
