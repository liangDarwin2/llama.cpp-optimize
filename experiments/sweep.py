"""Sequential bounded parameter trials; never run two models concurrently."""
import subprocess,sys,pathlib,argparse
p=argparse.ArgumentParser();p.add_argument('phase',choices=['ub','cpu','memory','kv']);a=p.parse_args()
root=pathlib.Path(__file__).resolve().parent
base=[sys.executable,str(root/'run_trial.py'),'--exe',str(root/'build-sm120/bin/llama-server.exe'),'--lengths','512,2048,4096']
trials={
 'ub':[(f'isolated-q4-u{u}',['--ub',str(u)]) for u in [64,128,192,256,384,1024]],
 'cpu':[(f'isolated-q4-u512-t{t}',['--ub','512','--threads',str(t)]) for t in [8,12,24]]+ [('isolated-q4-u512-p8',['--ub','512','--threads','8','--mask','5555'])],
 'memory':[('isolated-q4-u512-none',['--ub','512','--load-mode','none'])],
 'kv':[(f'isolated-{kv}-u512',['--ub','512','--kv',kv]) for kv in ['q8_0','f16']],
}[a.phase]
for name,flags in trials:
    print('TRIAL',name,flush=True)
    subprocess.run(base+['--name',name]+flags,check=True)
