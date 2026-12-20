"""Exercise the standalone Bonsai BAT without binding any public interface."""
from pathlib import Path
import json, os, subprocess, time
from router_child_guard import RouterChildGuard
from router_job_validate import children, until, PORT, listening, request

root = Path(__file__).resolve().parent
router = root.parent/'ModelRouter'
name = 'qwen3.8-27b'
def main():
    assert not listening()
    proc = subprocess.Popen([os.environ['ComSpec'], '/d','/c','start-bonsai-only.bat',
         '--host','127.0.0.1','--port',str(PORT)],cwd=router,creationflags=subprocess.CREATE_NO_WINDOW,
         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    guard = RouterChildGuard(proc,router/'bonsai/llama-server.exe')
    guard.thread.start()
    report = {}
    try:
        def ready():
            if proc.poll() is not None:
                raise RuntimeError(guard.error or 'standalone launcher exited')
            try:
                return request('/health')['status']=='ok'
            except OSError:
                return False
        until(ready,60)
        props = request('/props')
        report['n_ctx'] = props['default_generation_settings']['n_ctx']
        assert report['n_ctx']==131072
        assert name in [item['id'] for item in request('/v1/models')['data']]
        message = '请只用数字回答：17 加 25 等于几？'
        res = request('/v1/chat/completions',dict(model=name,messages=[dict(role='user', content=message)],
                    temperature=0,max_tokens=384,cache_prompt=False))
        choice = res['choices'][0]
        report.update(answer=choice['message']['content'],stop=choice['finish_reason'],usage=res['usage'])
        assert '42' in (report['answer'] or '') and report['stop']=='stop'
    finally:
        report['guard'] = guard.finish()
        if proc.poll() is None:
            proc.terminate()
        proc.wait(10)
        until(lambda:not listening())
        (root/'b27-standalone.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(report)
    assert not guard.error

if __name__=='__main__':
    main()
