"""Loopback-only launcher tests. Keep all prompts and samples in memory."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from ds9_vision_check import listening
from inkling_vision_check import request, root, router
from router_child_guard import RouterChildGuard, image_path
from router_job_validate import Child, children, launcher_pid, until

name = 'muse-glimmer-30b'
exe = router/'muse/llama-server.exe'

def test_chat(length):
    # Calibrate against the running model's own chat template and tokenizer.
    head = 'The museum telescope label is CEDAR-75461.\n'
    tail = '\nWhat was the museum telescope label on the first line? Give only the label.'
    unit = ' Archive record: staff counted chairs and tables in the main hall.'
    def body(text):
        return dict(model=name, messages=[dict(role='user',content=text)],
                    chat_template_kwargs={'reasoning_strength':'low'})
    def count(n):
        text = request('apply-template',body(head + unit*n + tail))['prompt']
        return len(request('tokenize',dict(model=name,content=text,add_special=True,parse_special=True))['tokens'])
    start = count(1)
    step = count(2)-start
    repeats = max(1,1+(length-start)//step)
    expected = start + (repeats-1)*step
    print('expected prompt',expected,flush=True)
    res = request('v1/chat/completions',dict(**body(head+unit*repeats+tail),temperature=0,
                  seed=42,cache_prompt=False,max_tokens=384))
    answer = res['choices'][0]['message']['content'] or ''
    return dict(expected=expected,usage=res['usage'],timings=res['timings'],answer=answer[-120:],
                retrieved='CEDAR-75461' in answer,stop=res['choices'][0]['finish_reason'])

def main(label, lengths):
    assert not listening()
    report = {'routes':{}, 'checks':[]}
    shell = subprocess.Popen([os.environ['ComSpec'],'/d','/c','start-model-router.bat',
        '--host','127.0.0.1','--port','18091','--verbosity','4'], cwd=router,
        stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    def drain():
        last = time.monotonic()
        for raw in shell.stdout:
            text = raw.decode(errors='replace').strip()
            if ('n_ctx_slot' in text or 'CUDA0 model buffer' in text or 'CUDA0 KV buffer' in text or
                    ('prompt processing, n_tokens' in text and time.monotonic()-last>45)):
                print(text, flush=True)
                last = time.monotonic()
    threading.Thread(target=drain,daemon=True).start()
    proc = guard = None
    try:
        parent = until(lambda: launcher_pid(shell.pid))
        proc = Child(until(lambda: next(iter(children(parent)),None)))
        until(listening)
        assert image_path(proc) == router/'bonsai/llama-server.exe'
        for item in request('models')['data']:
            alias,args = item['id'],item['status']['args']
            report['routes'][alias] = args[0]
            folder = {name:'muse','muse-glimmer-1.5-30b':'muse','gpt-oss-20b':'oss20','glm-4.7-flash':'glm47','qwen3.8-27b':'bonsai'}.get(alias,'bin')
            assert Path(args[0]) == router/folder/'llama-server.exe', (alias,args[0])
            if alias == name:
                assert args[args.index('--ctx-size')+1] == '131072'
                assert '--mmproj' not in args
                report['args'] = args
        assert name in report['routes']
        print(len(report['routes']),'routes OK',flush=True)
        if not lengths:
            return
        guard = RouterChildGuard(proc,exe)
        guard.thread.start()
        request('models/load',dict(model=name))
        for length in lengths:
            row = test_chat(length)
            print(row,flush=True)
            report['checks'].append(row)
            assert row['timings']['cache_n']==0
            assert abs(row['usage']['prompt_tokens']-row['expected'])<=1
        request('models/unload',dict(model=name))
        until(lambda:not children(proc.pid))
    finally:
        if guard:
            report['guard']=guard.finish()
            print(report['guard'],flush=True)
        if shell.poll() is None:
            shell.terminate()
        shell.wait(10)
        if proc:
            proc.close()
        until(lambda:not listening())
        (root/f'muse-{label}.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    assert not guard.error

if __name__=='__main__':
    main(sys.argv[1],list(map(int,sys.argv[2:])))
