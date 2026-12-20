import pathlib,json,hashlib
r=pathlib.Path(__file__).resolve().parent
names=['glm-q8-auto-u256','glm-q8-auto-u512','glm-q8-auto-u1024-pageable','glm-q8-auto-u1024-long']
lines=[]
for name in names:
 f=r/name/'results.jsonl'
 if not f.exists():continue
 for line in f.read_text(encoding='utf-8').splitlines():
  x=json.loads(line)
  if 'events' not in x:lines.append(f'{name}: ERROR {x.get("error")}');continue
  t=x['events'][-1]['timings'];s=x['samples']
  gpu=max(float(v['gpu'].split(',')[0]) for v in s if 'gpu' in v)
  rss=max(v.get('rss_MiB',0) for v in s);available=min(v.get('system_available_MiB',1e9) for v in s)
  lines.append(f'{name}, input={x["length_requested"]}, cache={t["cache_n"]}, pp={t["prompt_per_second"]:.2f}, tg={t["predicted_per_second"]:.2f}, GPU_total_MiB={gpu:.0f}, RSS_MiB={rss:.0f}, min_system_available_MiB={available:.0f}')
validation={}
f=r/'glm-delivered-functional/functional.json'
if f.exists():validation['functional']=[{k:x[k] for k in ['name','answer','passed','usage','wall_seconds']} for x in json.loads(f.read_text(encoding='utf-8'))]
f=r/'glm-delivered-functional/chat-cache.json'
if f.exists():
 x=json.loads(f.read_text(encoding='utf-8'))
 validation['chat_cache']=[{'name':row['name'],'timings':row['timings'],'answer':row['choice']['message'].get('content'),'finish_reason':row['choice']['finish_reason']} for row in x['rows']]
 validation['cache_test_memory_peaks']=x['peaks']
report='''GLM-4.7-Flash Q2_K / 通用 MoE 交付报告
2026-11-29

启动：MoE/start-glm-4.7-flash.bat。通用模型选择或拖放：MoE/start-moe.bat。
新启动文件全部在MoE目录，Inkling原BAT未改动。没有启动任何长期驻留的诊断代理。
继续使用已实际编译并部署的引擎 ebb6ab984c9a4714deb0061993839fbd80bea78b。
本轮没有修改内核或模型数学逻辑，也没有必要为已有GLM支持重新编译；优化点为权重分配、微批量和只读映射配置。
源码仍在 experiments/engine；Windows加载后回收GPU权重只读映射页的通用补丁也用于本模型。

模型与配置：
GGUF原文件11344720224字节，general.architecture=deepseek2，GLM4.7 Flash MLA布局。
47层，1个前置dense层，46个MoE层；每层64专家、激活4，另有共享专家。没有减少激活专家或跳层。
每个MoE层稀疏专家权重约208.5MiB。不能套用Inkling的循环层CPU/GPU分配正则。
上下文65536，Q8 KV，batch2048，ubatch1024，8个P核线程，--fit on --fit-target 1024。
--fit-ctx 同时固定65536，不为适配更大的权重暗中降低上下文。
模型路径和权重量化类型不写死在通用脚本；根据GGUF元数据与张量类型使用正常CPU/CUDA分派。
--no-host 关闭模型host-buffer路径；不代表完全没有CUDA临时host缓冲。
--cache-ram 0，--ctx-checkpoints 2。仅需要检查点的架构才创建检查点；普通可回退KV模型可能不产生它。
API绑定0.0.0.0:18081，GLM别名glm-4.7-flash，沿用OpenAI兼容API和模型chat template。

磁盘保证范围：
CPU专家通过原GGUF只读mmap读取，GPU部分在显存。加载代码使用GENERIC_READ、PAGE_READONLY、FILE_MAP_READ。
CPU专家不因显存不足而序列化到新磁盘文件；不引入expert swap、runtime quantization、slot/save或磁盘KV缓存。
RAM压力大时Windows可丢弃原文件的干净映射页，之后重新读GGUF。没有必要将这些权重回写。
不能把系统分页、杀毒和其他程序写盘等同于模型权重写回；未修改全局环境、分页文件、注册表或驱动。
推理启动脚本不重定向日志到磁盘；合成benchmark报告在测试结束时保存一次。

性能迭代：
ub256初始方案warm 2K Prefill约222t/s；ub512约543t/s；ub1024+no-host约756t/s，8K约773t/s。
自动适配会随可用显存与缓冲需求调整CPU/GPU放置，因此这些是整套配置比较，不能单独把全部收益归给某一个参数。
ub1024短测GPU权重3745.44MiB，Q8 MLA KV1797.77MiB，GPU计算缓冲397.02MiB，host临时缓冲160.03MiB。
这些数字是某次适配结果，不保证每次启动得到完全相同的权重分配。
输入越长，全局注意力计算量增加，Prefill和Decode都下降；以完整长输入测量为准。
首个512请求含冷启动/模型页读取/内核预热开销，不能与后续warm请求混合声称固定速度。
所有吞吐测试cache_prompt=false，cache_n=0，没有用提示词缓存命中提高Prefill成绩。
每请求decode32tokens，未计算统计置信区间。整卡显存每0.5s采样，含桌面和其他程序，不等于精确瞬时峰值。

原始实测（pp/tg单位tokens/s；GPU_total/RSS单位MiB）：
'''+ '\n'.join(lines)+'''

内存限制：
本机16GB RAM，测试期间空闲物理内存一度低于100MiB；允许重读原GGUF并不代表完全消除RAM压力。
RSS约7GiB以上，其他进程、驱动与系统也消耗RAM。性能会随其他程序占用和文件缓存冷热而波动。
权重映射是干净文件页，因此可重读，但不承诺整个Windows零分页或零写盘。
测试通过只覆盖本次状态，不保证同时再开大型应用仍能保持同样表现。

功能和多轮缓存实测：
'''+json.dumps(validation,ensure_ascii=False,indent=2)+'''

GPT-OSS 20B：
当前引擎 src/models/openai-moe.cpp 包含24层20B模型识别，CUDA和CPU均有MXFP4实现。
本机没有GPT-OSS GGUF，因此仅确认源码与编译功能路径存在，不宣称已完成其模型加载、质量、吞吐或64K内存测试。
下载后可以用通用BAT选择它；失败会显示错误，不自动降低精度/上下文，也不自动创建磁盘交换文件。
新GGUF类型或未来架构仍可能需要升级引擎。更大模型不保证与GLM相同的内存占用和速度。
回退：本轮只新增MoE启动目录与测试辅助脚本，根目录原Inkling BAT和二进制保留。
'''
(r.parent/'MoE/PERFORMANCE-REPORT.txt').write_text(report,encoding='utf-8')
files=['MoE/start-moe.ps1','MoE/start-moe.bat','MoE/start-glm-4.7-flash.bat','llama-server.exe','llama-server-impl.dll','ggml-cuda.dll','llama.dll']
manifest={name:hashlib.file_digest((r.parent/name).open('rb'),'sha256').hexdigest() for name in files}
(r.parent/'MoE/manifest.json').write_text(json.dumps(manifest,indent=2))
print('MoE report and hashes saved')
