import ctypes as c,struct,json
k=c.WinDLL('kernel32',use_last_error=True)
size=c.c_ulong()
k.GetSystemCpuSetInformation(None,0,c.byref(size),None,0)
buf=c.create_string_buffer(size.value)
if not k.GetSystemCpuSetInformation(buf,size,c.byref(size),None,0):raise c.WinError(c.get_last_error())
data=buf.raw;offset=0;rows=[]
while offset<len(data):
    length,typ=struct.unpack_from('<II',data,offset)
    if not length:break
    if typ==0:
        ident,group,logical,core,llc,numa,efficiency,flags=struct.unpack_from('<IHBBBBBB',data,offset+8)
        rows.append(dict(id=ident,group=group,logical=logical,core=core,efficiency=efficiency))
    offset+=length
print(json.dumps(rows,indent=2))
