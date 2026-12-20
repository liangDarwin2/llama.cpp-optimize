"""Monitor one local router's model process, including its executable identity."""
import ctypes
from ctypes import wintypes
from pathlib import Path
import threading

from ptq_monitor import Monitor
from router_validate import Child, K, children


def image_path(child):
    query = K.QueryFullProcessImageNameW
    query.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    path = ctypes.create_unicode_buffer(32768)
    size = wintypes.DWORD(len(path))
    if not query(child.h, 0, path, ctypes.byref(size)):
        raise ctypes.WinError(ctypes.get_last_error())
    return Path(path.value).resolve()


class RouterChildGuard:
    def __init__(self, parent, expected):
        self.parent = parent
        self.expected = expected.resolve()
        self.seen = {}
        self.peak = 0
        self.error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)

    def _watch(self):
        try:
            while not self.stop.wait(0.15) and self.parent.poll() is None:
                live = children(self.parent.pid)
                self.peak = max(self.peak, len(live))
                for pid in live:
                    if pid in self.seen:
                        continue
                    child = Child(pid)
                    monitor = Monitor(child)
                    self.seen[pid] = (child, monitor, None)
                    monitor.thread.start()
                    image = image_path(child)
                    self.seen[pid] = (child, monitor, str(image))
                    if image != self.expected:
                        raise RuntimeError(f'unexpected model executable: {image}')
                if len(live) > 1 or len(self.seen) > 1:
                    raise RuntimeError('Bonsai child overlapped or restarted during the test')
                for _, monitor, _ in self.seen.values():
                    if monitor.reason:
                        raise RuntimeError(monitor.reason)
        except Exception as exc:
            self.error = str(exc)
            for child, _, _ in self.seen.values():
                if child.poll() is None:
                    child.terminate()
            if self.parent.poll() is None:
                self.parent.terminate()

    def finish(self):
        self.stop.set()
        self.thread.join()
        reports = {}
        try:
            for pid, (child, monitor, image) in self.seen.items():
                if child.poll() is None:
                    child.terminate()
                report = monitor.summary()
                reports[pid] = dict(report, image=image)
                if report['abort_reason'] or not report['samples']:
                    self.error = self.error or report['abort_reason'] or 'no model samples'
        finally:
            for child, _, _ in self.seen.values():
                child.close()
        if self.peak != 1:
            self.error = self.error or 'expected exactly one live model child'
        return {'expected_image': str(self.expected), 'max_live_children': self.peak,
                'children': reports, 'error': self.error}
