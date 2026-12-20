"""Back up the entire old binary family before installing the verified build."""
import pathlib,hashlib,json,shutil,datetime,subprocess
root=pathlib.Path(__file__).resolve().parent.parent
source=root/'experiments/build-sm120/bin'
backup=root/'backups'/datetime.datetime.now().strftime('original-%Y%m%d-%H%M%S')
backup.mkdir(parents=True,exist_ok=False)
def digest(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
old=[p for p in root.iterdir() if p.is_file() and (p.suffix.lower() in ('.exe','.dll') or p.name in ('start-inkling.bat','BUILD_INFO.txt'))]
new=[p for p in source.iterdir() if p.is_file() and p.suffix.lower() in ('.exe','.dll')]
assert any(p.name=='llama-server.exe' for p in new)
manifest={'backup':str(backup),'source_commit':subprocess.check_output(['git','-C',str(root/'experiments/engine'),'rev-parse','HEAD'],text=True).strip(),'old':{},'new':{}}
for p in old:
 shutil.copy2(p,backup/p.name)
 assert digest(p)==digest(backup/p.name)
 manifest['old'][p.name]=digest(p)
# Only verified, individually named files in the workspace root are removed.
for p in old:
 assert p.resolve().parent==root and (backup/p.name).is_file()
 if p.suffix.lower() in ('.exe','.dll'):p.unlink()
for p in new:
 shutil.copy2(p,root/p.name)
 assert digest(p)==digest(root/p.name)
 manifest['new'][p.name]=digest(p)
shutil.copy2(root/'experiments/start-inkling-q8.bat',root/'start-inkling.bat')
shutil.copy2(root/'experiments/start-inkling-q4-low-memory.bat',root/'start-inkling-q4-low-memory.bat')
manifest['new']['start-inkling.bat']=digest(root/'start-inkling.bat')
manifest['new']['start-inkling-q4-low-memory.bat']=digest(root/'start-inkling-q4-low-memory.bat')
(root/'BUILD_INFO.txt').write_text('Local Inkling 2 Mini optimized build\nCommit: '+manifest['source_commit']+'\nSource: experiments/engine\nBuild: experiments/build-sm120.cmd\nCUDA 13.5.37; MSVC 19.52; SM120a native; Release\nReport: experiments/PERFORMANCE-REPORT.txt\nOriginal binaries and BUILD_INFO: '+str(backup)+'\n',encoding='utf-8')
manifest['new']['BUILD_INFO.txt']=digest(root/'BUILD_INFO.txt')
shutil.copy2(root/'experiments/engine/LICENSE',root/'ENGINE_LICENSE.txt')
manifest['new']['ENGINE_LICENSE.txt']=digest(root/'ENGINE_LICENSE.txt')
(backup/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
(root/'experiments/deployment.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps({'backup':str(backup),'installed':len(new),'commit':manifest['source_commit']}))
