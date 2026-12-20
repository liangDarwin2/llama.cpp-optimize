"""Match Ninja's include prefix to the compiler's actual output bytes.

This host has only the Chinese MSVC resource pack; CMake 4.5 decodes its
CP936 prefix incorrectly. No compiler or machine setting is changed.
"""
import pathlib,subprocess,re,sys
build=pathlib.Path(sys.argv[1]).resolve()
probe=build/'deps-probe.c';probe.write_text('#include <stddef.h>\nint dependency_probe;\n')
r=subprocess.run(['cl','/nologo','/showIncludes','/c',str(probe),'/Fo'+str(build/'deps-probe.obj')],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True)
prefix=None
for line in r.stdout.splitlines():
    m=re.search(rb'[A-Za-z]:[\\/].*\.h',line)
    if m:
        prefix=line[:m.start()].rstrip();break
if not prefix:raise RuntimeError(repr(r.stdout))
rules=build/'CMakeFiles'/'rules.ninja'
data=rules.read_bytes()
data,n=re.subn(rb'(?m)^msvc_deps_prefix = [^\r\n]*',lambda _:b'msvc_deps_prefix = '+prefix,data)
if n!=1:raise RuntimeError(f'expected one MSVC dependency prefix, got {n}')
rules.write_bytes(data)
print('Matched MSVC include prefix bytes:',prefix.hex())
