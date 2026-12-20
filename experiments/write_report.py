import pathlib,json,csv,zipfile,subprocess
r=pathlib.Path(__file__).resolve().parent
subprocess.run([__import__('sys').executable,str(r/'summarize.py')],stdout=subprocess.DEVNULL,check=True)
rows=list(csv.DictReader((r/'results-summary.csv').open(encoding='utf-8-sig')))
names=['reference-clean-long','trim-q4-u1024-t8','trim-long','trim-q8-u1024','trim-q4-u2048']
table=['trial,input_tokens,prefill_tps,decode_tps,whole_GPU_MiB,process_RSS_MiB,private_commit_MiB,shared_GPU_MiB']
for x in rows:
 if x['trial'] in names:
  table.append(','.join([x['trial'],x['n']]+[f'{float(x[k]):.2f}' for k in ['pp','tg','peak_gpu_total_MiB','peak_rss_MiB','peak_private_MiB','peak_gpu_process_shared_MiB']]))
checks={}
for name in ['final-q8-functional','final-q4-functional','final-q4-functional-512']:
 f=r/name/'functional.json'
 if f.exists():checks[name]=[{k:x[k] for k in ['name','passed','answer','usage']} for x in json.loads(f.read_text(encoding='utf-8'))]
for name in ['trim-validation','final-q8-validation']:
 f=r/name/'validation.zip'
 if f.exists():
  with zipfile.ZipFile(f) as z:checks[name]=json.loads(z.read('metadata.json')).get('comparison')
text='''Inkling 2 Mini / RTX 5060 8GB 实测优化报告
日期：2026-11-26。所有路径以本报告所在目录 experiments 为相对基准。

交付与启动
默认 ../start-inkling.bat：保留磁盘上原启动脚本的 Q8 KV 精度，ctx=65536，ubatch=1024，8 个 P 核工作线程。
独立 ../start-inkling-q4-low-memory.bat：使用用户任务附件中的 Q4 KV 配置，额外降低约 600 MiB 显存。它是显式精度配置，不声称与 Q8 质量完全一致。
启动脚本沿用端口 18081、原绑定地址、原采样参数和模型路径。OpenAI API 保留。
跨量化通用启动器 ../start-inkling-model.ps1 接受 -ModelPath 参数，可分别指定 -KvType、-UBatch；默认Q8 KV。它使用 --fit on 自动重分配权重，预留1024MiB显存，明确固定 -c 65536 和 --fit-ctx 65536，不为适配更大权重降低上下文。
通用启动器没有固定 IQ1_S 的层放置正则；自动放置未必是循环层性能最优方案。当前 .bat 是已有模型的实测布局。
通用启动器本轮完成参数解析与源码约束检查，尚未实测自动放置流程；优先交付使用已验证的当前模型 .bat。
源码优化按张量类型和模型元数据运行，没有硬编码 IQ1_S 权重尺寸、专家数、量化块字节数。ggml保持多种权重类型的正常分派。
跨量化兼容仅指此引擎已支持的GGUF张量类型与Inkling架构；未来新增格式可能需要更新引擎。尚未下载其他量化模型，不能声称它们已逐一通过整模型实测，也不能保证更大的模型在16GiB RAM/8GiB VRAM上同速运行。
../rollback-inkling.ps1 恢复完整旧二进制族和旧启动脚本；运行前关闭本目录服务器。deployment.json 记录备份绝对路径、每个文件 SHA256 和源码提交。
旧版其他工具也保存在该备份目录。移走旧 CPU 后端 DLL 是为了防止新服务器自动发现并混用旧 DLL。
最终交付版已覆盖原目录，运行日志确认 build 4 (ebb6ab9)，全部已部署文件SHA256与构建产物一致。deployed-q8-smoke 中算术、中文、代码3项API测试均通过。测试服务已退出，可以直接启动默认脚本。

实现与来源
原 llama.cpp-master 是没有 Inkling 实现的源码快照，未改动用户原源码。可复现源码位于 engine，分支 inkling-5060-memory。
基底为 Unsloth PR386 c67efb295da0d9d787a3d90ba9af728e752af456，包含 banded attention、量化 KV 直接计算、掩码共享和计算图/临时缓冲修复。
https://github.com/unslothai/llama.cpp/pull/386
本地提交 b71eff9：移植 PR395 的旧 GGUF Inkling 布局兼容。https://github.com/unslothai/llama.cpp/pull/395
本地提交 94475f6：增加 LLAMA_INKLING_BANDED=0 诊断开关，默认保留 banded 路径。诊断用途，不记作性能收益。
本地提交 ebb6ab9：Windows 只读 mmap GPU 权重页面回收。LLAMA_MMAP_TRIM_GPU=1 时，在同步上传完成后对内部完整页调用 VirtualUnlock，保留映射，允许干净页离开进程工作集。
其配对实验 isolated-q4-u1024 与 trim-q4-u1024-t8 中，工作集从约 8.1 GiB 降至约 4.1 GiB；线程不同，因此不将吞吐差异归因于此补丁。相同 ub128/t16 的六组概率验证确认补丁本身逐值一致。
https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualunlock

不写专家到硬盘
没有实现磁盘专家交换、专家缓存文件或运行时专家回写。CPU 专家常驻只读模型映射，GPU 专家在显存。
回收的是加载阶段 GPU 权重在 RAM 中的干净映射副本；模型文件只读，无须回写。推理时不重复执行此回收路径。
测试日志在内存中收集后一次写入，启动脚本不重定向逐 token 日志到文件。
Windows 自身仍可能在全系统内存紧张时分页；没有修改分页文件或系统设置，也不能承诺系统整体零写盘。process_io 计数含管道等，不能当作 SSD 写入量。

硬件与构建
i7-14650HX，8P+8E，24 逻辑线程；16GiB DDR5-5600；RTX5060 8151MiB WDDM，SM12.0，PCIe4 x8，驱动610.88。
实际 CUDA Toolkit13.5.37，MSVC19.52.37029，CMake4.5.0，Ninja；并非由驱动显示的 CUDA 版本推断。
build-sm120.cmd 编译 Release，CUDA120a-real，GGML_NATIVE、AVX_VNNI。只设置构建/启动子进程环境，不设置全局环境变量。
此本地构建关闭 CURL/OpenSSL：原有 HTTP OpenAI API 保留，但不提供该构建自身的远程下载/HTTPS TLS 功能。原预编译工具完整保留在备份。
fix_msvc_deps.py 修复本机中文 MSVC /showIncludes 前缀与 CMake/Ninja 依赖跟踪不匹配，避免改了源码却没有重编译。
旧二进制已经是 SM120，收益不能归因于从非原生架构切换。

模型结构与放置
24 物理层；核心6..17循环3次，总48执行层；128专家、激活8；40个SWA执行层窗口1024，8个全局注意力执行层。
只共享原本可共享的循环权重，KV/递归状态按执行层保留。未跳层、减少专家、截断注意力、改权重。
原CPU/GPU放置正则保持：核心循环专家在GPU，外围专家在CPU。GPU权重4181.81MiB，CPU权重3211.39MiB。
模型虽命名 IQ1_S，实际是混合量化：仅6个 IQ1_S 张量，包含大量 Q2_0、IQ2_XXS 等；因此没有盲目只优化 IQ1_S。

迭代结论
旧版 ub128 计算缓冲约1684MiB；新版 ub128 约236MiB，ub1024约430MiB。腾出的显存允许扩大 prefill batch。
ub64/128/192/256/384/512/1024 均有独立结果；新 ub512 约650–680 t/s，ub1024约900 t/s。
CPU 8/12/16/24线程及P核绑定已比较；8个P核单线程 decode较好。
无mmap+锁页主存路径虽局部更快，但private commit约10.4GiB、共享GPU计数约3.3GiB；它不代表必然GPU溢出，但不适合作为本任务默认。保留readonly mmap trim路径。
ub2048达到约1083 t/s(2K)/1069 t/s(8K)，但显存约6.9GiB(Q4)，decode略降，未作为省内存默认，也未宣称其64K已验证。
Q8与Q4在ub1024下prefill接近；默认Q8延续现有磁盘脚本，Q4作为独立省显存选项。
--cache-ram 0、--ctx-checkpoints 0 限制额外主存缓存；多会话恢复可能需要重新计算。这不降低上下文容量。

测量方法和限制
benchmark.py 使用确定的 token ID 长度，cache_prompt=false，核对cache_n=0；512首轮包含冷启动因素，后续是模型/内核已热、提示词未缓存的结果。
每个吞吐请求生成32 token，因此decode是短样本；profiling另外生成128token。独立实验一次运行，未报告置信区间，不把小幅波动当确定收益。
nvidia-smi每0.5秒采样整卡显存（含桌面），不是逐分配精确峰值；RSS/Private Commit/共享GPU分别记录，不混为一个内存指标。
原 baseline-results.jsonl 的32K与编译重叠，不能作为公平对照；旧版64K当时未完成。reference-clean-long 为后续独立补测。
早期 native-dense-validation 因编译依赖错误未真正切换，弃用；native-dense-validation-fixed 才是有效诊断。
早期 native-* 的工作目录会发现旧 CPU DLL，isolated-* 和 trim-* 已隔离；部署后只保留匹配的新 DLL。

实测数据（MiB；所有配置上下文65536）
'''+ '\n'.join(table)+'''

正确性与质量边界
banded-correctness.log：364/364 CUDA Banded Attention 算子测试通过，与CPU参考比较。
architecture-correctness.log：3/3 Inkling 架构测试通过，NMSE约2.8e-7至4.3e-7。
trim-validation：同一新引擎开启/关闭内存回收，6个位置完整约20万词表概率逐值一致，KL=0、最大差=0。
旧/新引擎并非逐位相同。Q4初次回归6个位置top1均相同，但KL约0.00023–0.04356；切到dense仍有差异，不能把所有差异都归因于banded。
这组小样本和API用例只能验证回归与基本功能，不能证明所有任务质量无退化；没有声称完成大语料困惑度或全面能力测评。
最终Q8旧新版概率比较和Q4/Q8 API短任务、近64K中段信息检索结果如下：
Q4首次近64K检索在128输出token预算下返回空正文、finish_reason=length；思考内容已找到正确代码。为优先交付用户试用，增加输出预算的复验尚未执行；Q4仅列为独立实验配置，默认交付使用通过该测试的Q8。
'''+json.dumps(checks,ensure_ascii=False,indent=2)+'''

Profiling及停止位置
profile-complete.nsys-rep 是完成收尾的Nsight采样；profile-trim.nsys-rep因强制结束丢失decode尾部，仅供排查，不作最终证据。
profile-analysis.json 以最后一个MMQ核为近似decode边界（不是精确NVTX分段）：decode约3.64秒，GPU kernel时间和约2.39秒。
decode量化矩阵向量约37%、浮点矩阵向量约10.6%、广播逐元素约8.9%、attention约6.7%；约77万次kernel实例，很多在CUDA graph内部，并不等于77万次CPU launch。
CUDA API总表包含模型加载，不能把其Memcpy/同步占比直接解释为推理PCIe瓶颈。该采样说明后续需研究细粒度融合、混合执行依赖和MMV，不足以断言硬件绝对上限已达到。
主要显存缓冲与主存重复驻留已处理；更大batch继续提升prefill但违背当前省内存/decode权衡，因此选择已完整验证的1024版本。本次没有承诺已穷尽所有CUDA优化。
所有性能结论来自实际测量，未把提示词缓存当作Prefill加速。
'''
(r/'PERFORMANCE-REPORT.txt').write_text(text,encoding='utf-8')
print('Report written',r/'PERFORMANCE-REPORT.txt')
