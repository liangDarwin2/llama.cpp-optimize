import pathlib,json,re,csv,sys
root=pathlib.Path(__file__).resolve().parent
rows=[]
for file in sorted(root.glob('*/results.jsonl')):
    log=file.with_name('server.log').read_text(encoding='utf-8',errors='replace')
    buffers={}
    for device,kind,value in re.findall(r'(CUDA0|CUDA_Host|CPU_Mapped|CPU)\s+(model|KV|compute|RS) buffer size\s*=\s*([\d.]+) MiB',log):
        key=device+'_'+kind+'_MiB'
        buffers[key]=buffers.get(key,0)+float(value) if kind=='model' or kind=='KV' else max(buffers.get(key,0),float(value))
    for line in file.read_text(encoding='utf-8').splitlines():
        r=json.loads(line)
        row={'trial':file.parent.name,'n':r['length_requested'],'sequence_index':r.get('sequence_index',0),**buffers}
        if 'error' in r:row['error']=r['error'];rows.append(row);continue
        timings=r['events'][-1]['timings']
        row.update(pp=timings['prompt_per_second'],tg=timings['predicted_per_second'],ttft=r['ttft_seconds'],cache_n=timings['cache_n'],prompt_n=timings['prompt_n'])
        samples=r['samples']
        for key in ['rss_MiB','private_MiB','system_used_MiB','gpu_process_shared_MiB','gpu_process_dedicated_MiB']:
            values=[s[key] for s in samples if key in s]
            row['peak_'+key]=max(values) if values else None
        for idx,key in enumerate(['gpu_total_MiB','gpu_util_pct','gpu_power_W']):
            values=[float(s['gpu'].split(',')[idx]) for s in samples if 'gpu' in s]
            row['peak_'+key]=max(values) if values else None
        rows.append(row)
fields=list(dict.fromkeys(k for row in rows for k in row))
with (root/'results-summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
for row in rows:print(json.dumps(row))
