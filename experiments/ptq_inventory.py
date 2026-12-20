import pathlib,difflib,json,re
src=pathlib.Path(r'C:\Users\liang\Downloads\workspace\llama.cpp-prism')
dst=pathlib.Path(__file__).resolve().parent/'engine'
out=dst.parent/'ptq-port';out.mkdir(exist_ok=True)
files=[]
for folder in ['ggml/include','ggml/src','src','include','tests','gguf-py/gguf']:
 for p in (src/folder).rglob('*'):
  if not p.is_file() or p.suffix not in ['.c','.cpp','.h','.cuh','.cu','.py','.txt']:continue
  rel=p.relative_to(src).as_posix()
  if any('/'+x+'/' in '/'+rel for x in ['ggml-sycl','ggml-vulkan','ggml-metal','ggml-hexagon']):continue
  s=p.read_text(encoding='utf-8',errors='replace')
  if not re.search('ptq1|require_pinned',s,re.I):continue
  d=(dst/rel).read_text(encoding='utf-8') if (dst/rel).exists() else ''
  diff=''.join(difflib.unified_diff(d.splitlines(True),s.splitlines(True),fromfile='a/'+rel,tofile='b/'+rel,n=3))
  (out/(rel.replace('/','__')+'.diff')).write_text(diff,encoding='utf-8')
  files.append({'file':rel,'source_lines':len(s.splitlines()),'target_lines':len(d.splitlines()),'diff_lines':len(diff.splitlines())})
(out/'inventory.json').write_text(json.dumps(files,indent=2))
for f in files:print(f)
