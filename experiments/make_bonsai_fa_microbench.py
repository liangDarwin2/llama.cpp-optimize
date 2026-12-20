"""Export small synthetic attention workloads for each engine's own enum ABI."""
from pathlib import Path
import re
import struct

root = Path(__file__).resolve().parent
for name, checkout in [('target', root/'engine'),
                       ('prism', Path(r'C:/Users/liang/Downloads/workspace/llama.cpp-prism'))]:
    header = (checkout/'ggml/include/ggml.h').read_text(encoding='utf-8')
    enum = header.split('enum ggml_op {', 1)[1].split('};', 1)[0]
    enum = re.sub(r'/\*.*?\*/|//[^\n]*', '', enum, flags=re.S)
    names = [s.strip() for s in enum.split(',') if s.strip()]
    value = -1
    for item in names:
        parts = item.split('=')
        value = int(parts[1].strip(), 0) if len(parts) == 2 else value + 1
        if parts[0].strip() == 'GGML_OP_FLASH_ATTN_EXT':
            op = value
            break
    else:
        raise ValueError('Attention operator missing')
    lines = []
    for kv in [2048, 16384, 62208]:
        # F32 Q, Q4_0 K/V and F16 mask, exactly Bonsai's 24Q/4KV heads.
        sources = [(0, [256, 1, 24, 1], [4, 1024, 1024, 24576]),
                   (2, [256, kv, 4, 1], [18, 144, 144*kv, 576*kv]),
                   (2, [256, kv, 4, 1], [18, 144, 144*kv, 576*kv]),
                   (1, [kv, 1, 1, 1], [2, 2*kv, 2*kv, 2*kv])]
        scale = struct.unpack('i', struct.pack('f', 1/16))[0]
        values = [op, 0, 256, 24, 1, 1, 5, scale, 0, 0, 10, 0, 4]
        for typ, ne, nb in sources:
            values += [typ, *ne, *nb]
        lines.append(' '.join(map(str, values)) + f' bonsai-kv-{kv}')
    (root/f'bonsai-fa-{name}.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
