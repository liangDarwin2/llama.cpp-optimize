import sqlite3,pathlib,json,collections
root=pathlib.Path(__file__).resolve().parent
c=sqlite3.connect(root/'profile-complete.sqlite')
rows=c.execute('select k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName').fetchall()
cut=max(e for s,e,n in rows if n.startswith('void mul_mat_q<'))
result={'decode_boundary_ns':cut,'boundary_method':'Last quantized matrix-matrix kernel; approximate phase boundary, not an NVTX range.'}
for label,selected in [('all_including_load',rows),('decode_after_last_mmq',[r for r in rows if r[0]>=cut])]:
 total=sum(e-s for s,e,n in selected);groups=collections.defaultdict(lambda:[0,0])
 for s,e,n in selected:
  family=n.split('<')[0].removeprefix('void ')
  groups[family][0]+=e-s;groups[family][1]+=1
 result[label]={'kernels':len(selected),'kernel_sum_ms':total/1e6,'span_ms':(max(r[1] for r in selected)-min(r[0] for r in selected))/1e6,'families':[{'name':k,'percent':v[0]/total*100,'ms':v[0]/1e6,'calls':v[1]} for k,v in sorted(groups.items(),key=lambda p:-p[1][0])[:12]]}
result['copies_by_second']=c.execute('select start/1000000000,copyKind,count(*),sum(bytes)/1048576.0,sum(end-start)/1e6 from CUPTI_ACTIVITY_KIND_MEMCPY group by 1,2').fetchall()
(root/'profile-analysis.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='copies_by_second'},indent=2))
