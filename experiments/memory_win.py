import ctypes as c
from ctypes import wintypes as w

class Counters(c.Structure):
    _fields_=[('cb',w.DWORD),('PageFaultCount',w.DWORD)]+[(x,c.c_size_t) for x in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage','PrivateUsage']]
class Status(c.Structure):
    _fields_=[('length',w.DWORD),('load',w.DWORD)]+[(x,c.c_ulonglong) for x in ['total','available','total_page','available_page','total_virtual','available_virtual','extended']]
class IO(c.Structure):
    _fields_=[(x,c.c_ulonglong) for x in ['read_ops','write_ops','other_ops','read_bytes','write_bytes','other_bytes']]
k=c.WinDLL('kernel32',use_last_error=True)
ps=c.WinDLL('psapi',use_last_error=True)
k.OpenProcess.restype=w.HANDLE
k.OpenProcess.argtypes=[w.DWORD,w.BOOL,w.DWORD]
k.CloseHandle.argtypes=[w.HANDLE]
ps.GetProcessMemoryInfo.argtypes=[w.HANDLE,c.POINTER(Counters),w.DWORD]
k.GetProcessIoCounters.argtypes=[w.HANDLE,c.POINTER(IO)]
k.GetProcessTimes.argtypes=[w.HANDLE,c.POINTER(w.FILETIME),c.POINTER(w.FILETIME),c.POINTER(w.FILETIME),c.POINTER(w.FILETIME)]
def sample(pid):
    s=Status();s.length=c.sizeof(s);k.GlobalMemoryStatusEx(c.byref(s))
    result={'system_used_MiB':(s.total-s.available)/2**20,'system_available_MiB':s.available/2**20}
    h=k.OpenProcess(0x410,False,pid)
    if h:
        try:
            m=Counters();m.cb=c.sizeof(m)
            if ps.GetProcessMemoryInfo(h,c.byref(m),m.cb):
                result.update(rss_MiB=m.WorkingSetSize/2**20,private_MiB=m.PrivateUsage/2**20,peak_rss_MiB=m.PeakWorkingSetSize/2**20)
            io=IO()
            if k.GetProcessIoCounters(h,c.byref(io)):
                result['process_io']={name:getattr(io,name) for name,_ in IO._fields_}
            times=[w.FILETIME() for _ in range(4)]
            if k.GetProcessTimes(h,*[c.byref(t) for t in times]):
                result['cpu_seconds']=sum((t.dwHighDateTime<<32)+t.dwLowDateTime for t in times[2:])/1e7
        finally:k.CloseHandle(h)
    return result

class GPUCounters:
    class Value(c.Structure):
        _fields_=[('status',w.DWORD),('value',c.c_double)]
    class Item(c.Structure):pass
    Item._fields_=[('name',w.LPWSTR),('value',Value)]
    def __init__(self,pid):
        self.pid=pid;self.pdh=c.WinDLL('pdh');self.query=w.HANDLE();self.handles={}
        self.pdh.PdhOpenQueryW.argtypes=[w.LPCWSTR,c.c_size_t,c.POINTER(w.HANDLE)]
        self.pdh.PdhAddEnglishCounterW.argtypes=[w.HANDLE,w.LPCWSTR,c.c_size_t,c.POINTER(w.HANDLE)]
        self.pdh.PdhCollectQueryData.argtypes=[w.HANDLE]
        self.pdh.PdhCloseQuery.argtypes=[w.HANDLE]
        self.pdh.PdhGetFormattedCounterArrayW.argtypes=[w.HANDLE,w.DWORD,c.POINTER(w.DWORD),c.POINTER(w.DWORD),c.c_void_p]
        if self.pdh.PdhOpenQueryW(None,0,c.byref(self.query)):return
        for name in ['Shared Usage','Dedicated Usage']:
            handle=w.HANDLE()
            if self.pdh.PdhAddEnglishCounterW(self.query,fr'\GPU Process Memory(*)\{name}',0,c.byref(handle))==0:self.handles[name]=handle
        self.pdh.PdhCollectQueryData(self.query)
    def sample(self):
        result={}
        if not self.handles:return {'gpu_process_counters':'unavailable'}
        self.pdh.PdhCollectQueryData(self.query)
        for name,handle in self.handles.items():
            size=w.DWORD();count=w.DWORD()
            self.pdh.PdhGetFormattedCounterArrayW(handle,0x200,c.byref(size),c.byref(count),None)
            if not size.value:continue
            buf=c.create_string_buffer(size.value)
            if self.pdh.PdhGetFormattedCounterArrayW(handle,0x200,c.byref(size),c.byref(count),buf)==0:
                items=c.cast(buf,c.POINTER(self.Item)); values=[items[i].value.value for i in range(count.value) if items[i].name.startswith(f'pid_{self.pid}_') and items[i].value.status in (0,1)]
                if values:result['gpu_process_'+name.split()[0].lower()+'_MiB']=sum(values)/2**20
        return result
    def close(self):
        if self.query:self.pdh.PdhCloseQuery(self.query)
