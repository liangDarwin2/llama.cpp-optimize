import subprocess,sys,pathlib
root=pathlib.Path(__file__).resolve().parent
new=str(root/'build-sm120/bin/llama-server.exe')
old=str(root.parent/'llama-server.exe')
jobs=[
 ['--exe',new,'--name','trim-q4-u2048','--ub','2048','--threads','8','--mask','5555','--trim-mmap','--lengths','512,2048,8192'],
 ['--exe',new,'--name','final-q8-functional','--ub','1024','--threads','8','--mask','5555','--trim-mmap','--kv','q8_0','--functional','--long'],
 ['--exe',new,'--name','final-q4-functional','--ub','1024','--threads','8','--mask','5555','--trim-mmap','--functional','--long'],
 ['--exe',old,'--name','reference-q8-validation','--kv','q8_0','--validate'],
 ['--exe',new,'--name','final-q8-validation','--ub','1024','--threads','8','--mask','5555','--trim-mmap','--kv','q8_0','--validate','--reference',str(root/'reference-q8-validation/validation.zip')],
 ['--exe',old,'--name','reference-clean-long','--lengths','512,2048,64512'],
]
for job in jobs:
 print('START',job,flush=True)
 subprocess.run([sys.executable,str(root/'run_trial.py')]+job,check=True)
