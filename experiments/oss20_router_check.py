"""Check the installed launcher, child executable paths and sequential unload."""
import json
import os
from pathlib import Path
import subprocess
import sys

from inkling_vision_check import colors
from router_job_validate import Child, PORT, launcher_pid, until, children, listening, request
from router_child_guard import RouterChildGuard, image_path

root = Path(__file__).resolve().parent
router = root.parent / 'ModelRouter'


def worker(name):
    folder = {'gpt-oss-20b': 'oss20', 'glm-4.7-flash': 'glm47',
              'muse-glimmer-30b': 'muse', 'muse-glimmer-1.5-30b': 'muse', 'qwen3.8-27b': 'bonsai'}.get(name, 'bin')
    return router/folder/'llama-server.exe'


def main(names):
    assert not listening()
    state = {'routes': {}, 'checks': []}
    bat = 'start-model-router.bat'
    state['launcher'] = bat
    shell = subprocess.Popen([os.environ['ComSpec'], '/d', '/c', bat,
                              '--host', '127.0.0.1', '--port', str(PORT)], cwd=router,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
    process = None
    try:
        supervisor = until(lambda: launcher_pid(shell.pid))
        process = Child(until(lambda: next(iter(children(supervisor)), None)))
        until(listening)
        assert image_path(process) == worker('qwen3.8-27b')
        for model in request('/models')['data']:
            name = model['id']
            args = model['status']['args']
            state['routes'][name] = args[0]
            assert Path(args[0]) == worker(name), (name, args[0])
            if name in ('qwen3.8-27b', 'glm-4.7-flash', 'muse-glimmer-30b', 'muse-glimmer-1.5-30b'):
                state[name+'_context'] = int(args[args.index('--ctx-size') + 1])
                assert state[name+'_context'] == 131072
        assert set(names) <= state['routes'].keys()
        print(state['routes'], flush=True)
        for name in names:
            guard = RouterChildGuard(process, worker(name))
            guard.thread.start()
            row = {'model': name}
            try:
                message = '17 + 25 = ? Return the integer only.'
                if name == 'inkling-2-mini':
                    message = [{'type':'image_url', 'image_url':{'url':colors(True)}},
                               {'type':'text', 'text':'What are the two colors, left to right? Reply only with the two colors.'}]
                result = request('/v1/chat/completions', dict(model=name, messages=[dict(role='user', content=message)],
                    temperature=0, max_tokens=1024 if name == 'xing4_0-29b' else 384, cache_prompt=False))
                row['finish_reason'] = result['choices'][0].get('finish_reason')
                row['usage'] = result.get('usage')
                answer = result['choices'][0]['message']['content'] or ''
                row['answer'] = answer
                row['ok'] = (0 <= answer.lower().find('blue') < answer.lower().find('red')
                             if name == 'inkling-2-mini' else '42' in answer)
                request('/models/unload', dict(model=name))
                until(lambda: not children(process.pid))
            finally:
                row['guard'] = guard.finish()
                state['checks'].append(row)
                print(name, row.get('answer'), guard.error, flush=True)
            assert not guard.error
        assert all(row['ok'] for row in state['checks'])
    finally:
        if shell.poll() is None:
            shell.terminate()
        shell.wait(10)
        if process:
            process.close()
        until(lambda: not listening())
        report = 'muse15-router-check.json' if 'muse-glimmer-1.5-30b' in names else 'b27-router-check.json'
        (root/report).write_text(json.dumps(state, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main(sys.argv[1:] or ['lfm3-1.7b', 'glm-4.7-flash', 'gpt-oss-20b', 'inkling-2-mini', 'qwen3.8-27b', 'llama-3.1-8b-instruct'])
