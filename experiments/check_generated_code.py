"""Run only restricted arithmetic is_prime samples, in a bounded child process."""
import ast
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import types

def child():
    code=json.loads(sys.stdin.read())
    tree=ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node,(ast.ImportFrom,ast.ClassDef,ast.With,ast.AsyncFunctionDef,ast.Global,ast.Nonlocal,ast.Lambda,ast.Try,ast.Raise)):
            raise ValueError('Unsupported construct')
        if isinstance(node,ast.Import) and any(a.name!='math' or a.asname for a in node.names):raise ValueError('Unsupported import')
        if isinstance(node,ast.Name) and node.id.startswith('__'):raise ValueError('Private identifier')
        if isinstance(node,ast.Attribute) and not (isinstance(node.value,ast.Name) and node.value.id=='math' and node.attr in ['sqrt','isqrt']):
            raise ValueError('Unsupported attribute')
        if isinstance(node,ast.Call):
            if not (isinstance(node.func,ast.Name) and node.func.id in ['range','int','abs','all','any','is_prime'] or isinstance(node.func,ast.Attribute)):
                raise ValueError('Unsupported call')
    tree.body=[n for n in tree.body if not isinstance(n,ast.Import)]
    ns={'__builtins__':{'range':range,'int':int,'abs':abs,'all':all,'any':any,'bool':bool},
        'math':types.SimpleNamespace(sqrt=math.sqrt,isqrt=math.isqrt)}
    exec(compile(tree,'<generated-prime>','exec'),ns)
    failed=[]
    for n in range(-5,501):
        expected=n>=2 and all(n%d for d in range(2,math.isqrt(max(0,n))+1))
        if ns['is_prime'](n)!=expected:failed.append(n)
    print(json.dumps({'cases':506,'failed':failed}))

def main():
    results=[]
    for file in sys.argv[1:]:
        data=json.loads(Path(file).read_text(encoding='utf-8'))
        groups=data.get('results',[{'model':'bonsai','tests':data.get('tests',[])}])
        for group in groups:
            for test in group.get('tests',[]):
                if test.get('name')!='code':continue
                content=test['response']['choices'][0]['message'].get('content') or ''
                if not content.strip():continue
                blocks=re.findall(r'```(?:python)?\s*\n(.*?)```',content,re.S)
                code=blocks[0] if blocks else content
                row={'source':file,'model':group['model']}
                try:
                    run=subprocess.run([sys.executable,'-I','-B',str(Path(__file__).resolve()),'--child'],
                        input=json.dumps(code),text=True,capture_output=True,timeout=3,creationflags=subprocess.CREATE_NO_WINDOW)
                    row.update(json.loads(run.stdout) if run.returncode==0 else {'error':run.stderr[-400:]})
                except Exception as e:row['error']=str(e)
                results.append(row)
    out=Path(__file__).parent/'generated-code-checks.json'
    out.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(results,ensure_ascii=False))

if __name__=='__main__':
    if sys.argv[1:]==['--child']:child()
    else:main()
