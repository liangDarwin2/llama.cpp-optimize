"""Exercise the installed BAT with a long image + text request on loopback."""
import json
import os
import socket
import subprocess
import threading
import time

from inkling_vision_check import colors, request, root, router
from oss20_router_check import worker
from router_child_guard import RouterChildGuard, image_path
from router_job_validate import Child, children, launcher_pid, until

name = 'deepseek-v4.1-flash-1017-distill-qwen-9b'


def listening():
    with socket.socket() as sock:
        sock.settimeout(.2)
        return sock.connect_ex(('127.0.0.1', 18091)) == 0


def chat(count, reverse):
    unit = ' Archive record: staff counted chairs and tables in the main hall.'
    text = 'The unique museum ticket is MAPLE-62931. Remember this ticket.\n' + unit*count
    content = [
        {'type':'text', 'text':text + '\n'},
        {'type':'image_url', 'image_url':{'url':colors(reverse)}},
        {'type':'text', 'text':'Give the ticket from the first line and both colors in the picture, left to right. Reply with only the ticket and the two color names.'},
    ]
    before = time.monotonic()
    result = request('v1/chat/completions', dict(model=name, temperature=0, seed=42,
        max_tokens=384, cache_prompt=False, messages=[dict(role='user',content=content)]))
    choice = result['choices'][0]
    answer = choice['message']['content'] or ''
    a, b = ('blue','red') if reverse else ('red','blue')
    row = dict(usage=result['usage'], timings=result.get('timings'), answer=answer,
               ticket_ok='MAPLE-62931' in answer, image_ok=0 <= answer.lower().find(a) < answer.lower().find(b),
               stop=choice['finish_reason'], elapsed=round(time.monotonic()-before, 2))
    print(row, flush=True)
    return row


def main():
    assert not listening()
    report = {'routes':{}, 'checks':[]}
    shell = subprocess.Popen([os.environ['ComSpec'], '/d', '/c', 'start-model-router.bat',
        '--host','127.0.0.1','--port','18091','--verbosity','4'], cwd=router,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW)
    def drain():
        last = time.monotonic()
        for raw in shell.stdout:
            s = raw.decode(errors='replace').strip()
            if ('n_ctx_slot' in s or 'loaded multimodal model' in s or 'prompt eval time' in s or
                    ('prompt processing, n_tokens' in s and time.monotonic()-last > 40)):
                print(s, flush=True)
                last = time.monotonic()
    threading.Thread(target=drain,daemon=True).start()
    proc = guard = None
    try:
        parent = until(lambda: launcher_pid(shell.pid))
        proc = Child(until(lambda: next(iter(children(parent)),None)))
        until(listening)
        assert image_path(proc) == worker('muse-glimmer-30b')
        for item in request('models')['data']:
            alias, args = item['id'], item['status']['args']
            report['routes'][alias] = args[0]
            assert str(worker(alias)) == args[0]
            if alias == name:
                assert args[args.index('--ctx-size')+1] == '131072'
                assert '--mmproj' in args
        assert name in report['routes']
        guard = RouterChildGuard(proc, worker(name))
        guard.thread.start()
        request('models/load', dict(model=name))
        for n in (1, 11):
            report['checks'].append(chat(n,n==11))
        first, second = [r['usage']['prompt_tokens'] for r in report['checks']]
        step, rem = divmod(second-first,10)
        assert step > 0 and rem == 0
        repeats = 1 + (130688-first)//step
        target = first+(repeats-1)*step
        print('Expected prompt tokens',target,flush=True)
        row = chat(repeats,False)
        report['checks'].append(row)
        request('models/unload', dict(model=name))
        until(lambda: not children(proc.pid))
        assert row['usage']['prompt_tokens'] == target
        assert row['usage']['prompt_tokens_details']['cached_tokens'] == 0
        assert all(r['ticket_ok'] and r['image_ok'] and r['stop']=='stop' for r in report['checks'])
    finally:
        if guard:
            report['guard'] = guard.finish()
            print(report['guard'],flush=True)
        if shell.poll() is None:
            shell.terminate()
        shell.wait(10)
        if proc:
            proc.close()
        until(lambda: not listening())
        (root/'ds9-vision-long.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    assert not guard.error


if __name__ == '__main__':
    main()
