"""Passive Windows counters. All samples stay in memory until the child exits.

Process I/O includes pipe/socket writes, and system disk writes include other apps.
Neither is an attribution of SSD writes to the model alone.
"""
import ctypes as c
from ctypes import wintypes as w
import threading
import time
from memory_win import sample, GPUCounters

class SystemCounters:
    class Value(c.Structure):
        _fields_=[('status',w.DWORD),('value',c.c_double)]
    def __init__(self):
        self.p=c.WinDLL('pdh'); self.query=w.HANDLE(); self.handles={}
        self.p.PdhOpenQueryW.argtypes=[w.LPCWSTR,c.c_size_t,c.POINTER(w.HANDLE)]
        self.p.PdhAddEnglishCounterW.argtypes=[w.HANDLE,w.LPCWSTR,c.c_size_t,c.POINTER(w.HANDLE)]
        self.p.PdhCollectQueryData.argtypes=[w.HANDLE]
        self.p.PdhGetFormattedCounterValue.argtypes=[w.HANDLE,w.DWORD,c.c_void_p,c.POINTER(self.Value)]
        self.p.PdhCloseQuery.argtypes=[w.HANDLE]
        if self.p.PdhOpenQueryW(None,0,c.byref(self.query)): raise RuntimeError('PDH query unavailable')
        for key,path in {'system_disk_write_Bps':r'\PhysicalDisk(_Total)\Disk Write Bytes/sec',
                         'system_pages_output_ps':r'\Memory\Pages Output/sec'}.items():
            h=w.HANDLE(); rc=self.p.PdhAddEnglishCounterW(self.query,path,0,c.byref(h))
            if rc: raise RuntimeError(f'PDH counter unavailable: {path}: {rc}')
            self.handles[key]=h
        self.p.PdhCollectQueryData(self.query)
    def sample(self):
        self.p.PdhCollectQueryData(self.query); out={}
        for key,h in self.handles.items():
            v=self.Value()
            if not self.p.PdhGetFormattedCounterValue(h,0x200,None,c.byref(v)) and v.status in (0,1):out[key]=v.value
        return out
    def close(self):
        if self.query:self.p.PdhCloseQuery(self.query)

class Monitor:
    def __init__(self,proc):
        self.proc=proc;self.rows=[];self.reason=None;self.stop=threading.Event()
        self.thread=threading.Thread(target=self.run,daemon=True)
    def run(self):
        gpu=None;sys=None;start=last=time.monotonic();page_bytes=0;high_write=0
        try:
            gpu=GPUCounters(self.proc.pid);sys=SystemCounters()
            while not self.stop.wait(.5) and self.proc.poll() is None:
                now=time.monotonic();row={'seconds':now-start,**sample(self.proc.pid),**gpu.sample(),**sys.sample()}
                page_bytes+=row.get('system_pages_output_ps',0)*(now-last)*4096;last=now
                row['system_page_output_est_bytes']=page_bytes
                self.rows.append(row)
                high_write=high_write+1 if row.get('system_disk_write_Bps',0)>32*2**20 else 0
                if row['system_available_MiB']<2048:self.reason='available physical RAM below 2 GiB'
                elif page_bytes>16*2**20:self.reason='system page output exceeded 16 MiB (not process-attributed)'
                elif row.get('gpu_process_shared_MiB',0)>512:self.reason='GPU shared allocation above 512 MiB'
                elif high_write>=6:self.reason='system disk writes above 32 MiB/s for 3 seconds (not process-attributed)'
                elif row.get('process_io',{}).get('write_bytes',0)>8*2**20:self.reason='process write I/O above 8 MiB, including pipes/sockets'
                if self.reason:
                    self.proc.terminate();break
        except Exception as e:
            self.reason=f'monitor failed: {e}'
            if self.proc.poll() is None:self.proc.terminate()
        finally:
            if gpu:gpu.close()
            if sys:sys.close()
    def summary(self):
        self.stop.set();self.thread.join(5)
        keys=['rss_MiB','private_MiB','gpu_process_dedicated_MiB','gpu_process_shared_MiB','system_disk_write_Bps','system_page_output_est_bytes']
        out={'abort_reason':self.reason,'samples':len(self.rows),'peak':{k:max((r.get(k,0) for r in self.rows),default=0) for k in keys}}
        out['min_available_MiB']=min((r['system_available_MiB'] for r in self.rows),default=None)
        out['process_write_io_bytes_including_pipes']=max((r.get('process_io',{}).get('write_bytes',0) for r in self.rows),default=0)
        return out
