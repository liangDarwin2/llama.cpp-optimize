import pathlib,shutil,datetime,json,hashlib
r=pathlib.Path(__file__).resolve().parent.parent
b=r/'backups'/('before-checkpoints-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S'));b.mkdir()
names=['start-inkling.bat','start-inkling-q4-low-memory.bat','start-inkling-model.ps1','experiments/start-inkling-q8.bat','experiments/start-inkling-q4-low-memory.bat']
m=json.loads((r/'experiments/deployment.json').read_text())
for n in names:
 p=r/n;s=p.read_text();old='--ctx-checkpoints 0' if p.suffix=='.bat' else "'--ctx-checkpoints', '0'";new=old.replace('0','2')
 assert old in s,n
 shutil.copy2(p,b/n.replace('/','_'));p.write_text(s.replace(old,new),encoding='utf-8')
 if n in m['new']:m['new'][n]=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
(r/'experiments/deployment.json').write_text(json.dumps(m,indent=2))
print('Updated launchers; previous settings:',b)
