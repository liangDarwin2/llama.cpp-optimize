"""Verify that only descendants of the test BAT are reclaimed on forced exits."""
import ctypes
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from ptq_monitor import Monitor
from router_validate import Child, Entry, K, children


ROOT = Path(__file__).resolve().parent
PORT = 18102


def launcher_pid(parent):
    snap = K.CreateToolhelp32Snapshot(2, 0)
    if snap == ctypes.c_void_p(-1).value:
        raise ctypes.WinError()
    try:
        entry = Entry()
        entry.size = ctypes.sizeof(entry)
        ok = K.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            if entry.parent == parent and entry.name.lower() == 'router-launcher.exe':
                return entry.pid
            ok = K.Process32NextW(snap, ctypes.byref(entry))
    finally:
        K.CloseHandle(snap)


def until(call, seconds=30):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        result = call()
        if result:
            return result
        time.sleep(.1)
    raise TimeoutError(call)


def request(path, data=None):
    payload = json.dumps(data).encode() if data else None
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}' + path, data=payload,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=70) as response:
        return json.load(response)


def listening():
    try:
        with socket.create_connection(('127.0.0.1', PORT), timeout=.3):
            return True
    except OSError:
        return False


def exercise(target):
    if listening():
        raise RuntimeError('Test port already occupied')
    bat = ROOT.parent / 'ModelRouter/start-model-router.bat'
    startup = subprocess.STARTUPINFO()
    startup.dwFlags = subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = subprocess.SW_HIDE
    flags = subprocess.CREATE_NEW_CONSOLE if target == 'ctrl-c' else subprocess.CREATE_NO_WINDOW
    shell = subprocess.Popen([os.environ['ComSpec'], '/d', '/c', bat.name,
                              '--host', '127.0.0.1', '--port', str(PORT)], cwd=bat.parent,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             startupinfo=startup, creationflags=flags)
    owned = []
    monitor = None
    try:
        supervisor = Child(until(lambda: launcher_pid(shell.pid)))
        owned.append(supervisor)
        router = Child(until(lambda: next(iter(children(supervisor.pid)), None)))
        owned.append(router)
        until(listening)
        # Load asynchronously so monitoring starts while the weights are being mapped.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as executor:
            loading = executor.submit(request, '/models/load', {'model': 'qwen3.6-35b-a3b'})
            worker = Child(until(lambda: next(iter(children(router.pid)), None)))
            owned.append(worker)
            monitor = Monitor(worker)
            monitor.thread.start()
            loading.result()
        answer = request('/completion', {'model': 'qwen3.6-35b-a3b', 'prompt': '1 + 1 =',
                                        'n_predict': 1, 'temperature': 0})
        if answer['timings']['predicted_n'] != 1:
            raise RuntimeError('Model failed the one-token readiness check')
        if worker.poll() is not None:
            raise RuntimeError('Model worker exited before shutdown test')
        start = time.monotonic()
        if target == 'ctrl-c':
            sender = subprocess.run([sys.executable, '-B', __file__, '--send-ctrl-c', str(shell.pid)],
                                    creationflags=subprocess.CREATE_NO_WINDOW, capture_output=True)
            if sender.returncode:
                raise RuntimeError(f'Ctrl+C sender failed: {sender.stderr!r}')
        else:
            {'bat': shell, 'launcher': supervisor, 'router': router}[target].terminate()
        until(lambda: all(h.poll() is not None for h in owned), 10)
        until(lambda: not listening(), 5)
        result = {'terminated': target, 'exit_seconds': round(time.monotonic() - start, 3),
                  'model_pid': worker.pid, 'generated_tokens': 1, 'all_servers_exited': True, 'port_released': True}
        if monitor.reason:
            raise RuntimeError(monitor.reason)
        return result
    finally:
        if shell.poll() is None:
            shell.terminate()
        shell.wait(10)
        for handle in reversed(owned):
            if handle.poll() is None:
                handle.terminate()
        if monitor:
            monitor.summary()
        for handle in owned:
            handle.close()


if __name__ == '__main__':
    if sys.argv[1:2] == ['--send-ctrl-c']:
        K.FreeConsole()
        if not K.AttachConsole(int(sys.argv[2])) or not K.SetConsoleCtrlHandler(None, True):
            raise ctypes.WinError(ctypes.get_last_error())
        if not K.GenerateConsoleCtrlEvent(0, 0):
            raise ctypes.WinError(ctypes.get_last_error())
        time.sleep(.2)
        K.FreeConsole()
        sys.exit(0)
    results = [exercise(target) for target in ('ctrl-c', 'bat', 'launcher', 'router')]
    data = json.dumps(results, indent=2)
    (ROOT / 'router-job-validation.json').write_text(data, encoding='utf-8')
    print(data)
