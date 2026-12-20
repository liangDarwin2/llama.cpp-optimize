"""One production-preset request with read-only Windows/NVIDIA telemetry."""
import csv
import ctypes as c
import datetime
import json
import os
import subprocess
import threading
import time
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from memory_win import sample
from ptq_monitor import Monitor
from router_job_validate import until, launcher_pid, children, Child, PORT, listening, request

ROOT = Path(__file__).resolve().parent
MODEL = 'qwen3.6-35b-a3b'
U = c.c_uint


class Util(c.Structure):
    _fields_ = [('gpu', U), ('memory', U)]


class Fan(c.Structure):
    _fields_ = [('version', U), ('fan', U), ('rpm', U)]


def main():
    if listening():
        raise RuntimeError('test port occupied')
    nv = c.CDLL(str(Path(os.environ['SystemRoot'])/'System32/nvml.dll'))
    dev = c.c_void_p()
    if nv.nvmlInit_v2() or nv.nvmlDeviceGetHandleByIndex_v2(0, c.byref(dev)):
        raise RuntimeError('NVML sensor init failed')

    def number(name, *args):
        value = U()
        rc = getattr(nv, name)(dev, *args, c.byref(value))
        return value.value if rc == 0 else None

    fans = number('nvmlDeviceGetNumFans') or 1
    phase = 'idle'
    rows, transitions = [], []
    started = time.monotonic()
    start_date = datetime.datetime.now().astimezone().isoformat()
    stop = threading.Event()
    shell = child = monitor = None
    logs = deque(maxlen=100)
    timings = {}
    errors = []

    def mark(value):
        nonlocal phase
        phase = value
        transitions.append((value, round(time.monotonic()-started, 3)))
        print(value, flush=True)

    def sample_loop():
        prev_cpu = None
        while not stop.is_set():
            tick = time.monotonic()
            row = {'s': round(tick-started, 3), 'phase': phase}
            try:
                row['gpu_C'] = number('nvmlDeviceGetTemperature', 0)
                mw = number('nvmlDeviceGetPowerUsage')
                row['gpu_W'] = round(mw/1000, 2) if mw is not None else None
                util = Util()
                if not nv.nvmlDeviceGetUtilizationRates(dev, c.byref(util)):
                    row.update(gpu_util_pct=util.gpu, gpu_mem_busy_pct=util.memory)
                row['gpu_MHz'] = number('nvmlDeviceGetClockInfo', 0)
                for i in range(fans):
                    row[f'fan{i}_pct'] = number('nvmlDeviceGetFanSpeed_v2', i)
                    f = Fan(c.sizeof(Fan) | (1 << 24), i, 0)
                    read_rpm = getattr(nv, 'nvmlDeviceGetFanSpeedRPM', None)
                    if read_rpm and read_rpm(dev, c.byref(f)) == 0:
                        row[f'fan{i}_rpm'] = f.rpm
                info = sample(child.pid if child and child.poll() is None else 0)
                row['ram_available_MiB'] = round(info['system_available_MiB'])
                cpu = info.get('cpu_seconds')
                if cpu is not None:
                    row['model_RSS_MiB'] = round(info['rss_MiB'])
                    if prev_cpu is not None:
                        row['model_cpu_equivalent_cores'] = round((cpu-prev_cpu[1])/(tick-prev_cpu[0]), 2)
                    prev_cpu = (tick, cpu)
                rows.append(row)
            except Exception as e:
                errors.append(str(e))
                return
            stop.wait(max(0, .5 - (time.monotonic() - tick)))

    mark('idle')
    sensors = threading.Thread(target=sample_loop, daemon=True)
    sensors.start()
    summary = {}
    try:
        time.sleep(10)
        if errors or len(rows) < 5 or rows[-1].get('fan0_pct') is None:
            raise RuntimeError('fan sensor unavailable before test')
        mark('router_start')
        shell = subprocess.Popen([os.environ['ComSpec'], '/d', '/c', 'start-model-router.bat',
                                  '--host', '127.0.0.1', '--port', str(PORT)],
                                 cwd=ROOT.parent/'ModelRouter', stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 creationflags=subprocess.CREATE_NO_WINDOW)
        def drain():
            for line in shell.stdout:
                logs.append(line.decode('utf-8', 'replace').strip())
        threading.Thread(target=drain, daemon=True).start()
        launcher = until(lambda: launcher_pid(shell.pid))
        router = until(lambda: next(iter(children(launcher)), None))
        until(listening)
        mark('load')
        with ThreadPoolExecutor(1) as pool:
            loading = pool.submit(request, '/models/load', {'model': MODEL})
            child = Child(until(lambda: next(iter(children(router)), None)))
            monitor = Monitor(child)
            monitor.thread.start()
            loading.result()
        def tokens(text, special=False):
            return request('/tokenize', {'model': MODEL, 'content': text, 'add_special': special, 'parse_special': True})['tokens']
        template = request('/apply-template', {'model': MODEL, 'messages': [{'role':'user','content':
            'Review the following C++ source.\n__SOURCE_HERE__\nExplain its design and memory management in a detailed technical review.'}]})['prompt']
        mark('prepare')
        head, tail = template.split('__SOURCE_HERE__')
        begin, end = tokens(head, True), tokens(tail)
        source = (ROOT/'engine/src/llama-model.cpp').read_text(encoding='utf-8')
        n = 32768
        filler = tokens(source[:160000])
        prompt = begin + filler[:n-len(begin)-len(end)] + end
        assert len(prompt) == n
        body = {'model': MODEL, 'prompt': prompt, 'n_predict': 1024, 'temperature': 0,
                'seed': 42, 'cache_prompt': False, 'stream': True}
        req = urllib.request.Request(f'http://127.0.0.1:{PORT}/completion',
                                     data=json.dumps(body).encode(), headers={'Content-Type':'application/json'})
        mark('prefill')
        with urllib.request.urlopen(req, timeout=480) as response:
            for line in response:
                if not line.startswith(b'data:') or line.strip().endswith(b'[DONE]'):
                    continue
                msg = json.loads(line[5:])
                if phase == 'prefill' and (msg.get('content') or msg.get('tokens')):
                    mark('decode')
                if msg.get('timings'):
                    timings = msg['timings']
        mark('unload')
        request('/models/unload', {'model': MODEL})
        until(lambda: child.poll() is not None)
        if not timings or timings.get('prompt_n') != n:
            raise RuntimeError(f'Completion timings not confirmed: {timings}')
    except Exception as e:
        errors.append(repr(e))
    finally:
        if shell:
            if shell.poll() is None:
                shell.terminate()
            shell.wait(10)
        if child:
            until(lambda: child.poll() is not None)
        if monitor:
            summary = monitor.summary()
        mark('cooldown')
        time.sleep(45)
        stop.set()
        sensors.join()
        nv.nvmlShutdown()
        if child:
            child.close()
        prefix = ROOT/'qwen35-fan-once'
        with prefix.with_suffix('.csv').open('w', encoding='utf-8', newline='') as f:
            out = csv.DictWriter(f, list(dict.fromkeys(k for row in rows for k in row)))
            out.writeheader()
            out.writerows(rows)
        meta = {'start_local': start_date, 'model': MODEL, 'transitions': transitions, 'sampling_period_s': .5,
                'gpu_fans_reported_or_probed': fans, 'timings': timings, 'guard': summary, 'errors': errors,
                'timing_log': [line for line in logs if 'eval time' in line or 'total time' in line]}
        prefix.with_suffix('.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
        print(json.dumps(meta), flush=True)
    return int(bool(errors or summary.get('abort_reason')))


if __name__ == '__main__':
    raise SystemExit(main())
