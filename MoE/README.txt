GLM当前有两个独立入口：start-glm-4.7-flash.bat 使用Q8 KV；start-glm-4.7-flash-q4-kv.bat 使用Q4 KV。两者均为64K上下文。GPT-OSS与Inkling未修改。

最新配置：GPT-OSS 20B 已改回65536上下文，K/V缓存均为q4_0；通用选择器同样适用，显式参数优先。GLM保持原64K配置。本次仅核对启动参数，尚未完成此Q4 KV组合的运行验证。

当前启动配置（2026-11-29更新）：
GPT-OSS 20B 专用BAT及通用选择器默认8192上下文；GLM两个KV版本均保持65536。显式传入 -Context 时以该参数为准。
GPT-OSS已完成64K容量下的8K输入吞吐测试；新8K容量的具体内存和性能不能直接套用旧报告。
GLM Q4 KV已完成长输入吞吐测试，质量对照尚未完成，Q8启动文件保留。
通用脚本已加入 --no-repack，避免CPU重排权重的大型私有副本。以下原始说明和报告为历史测试记录。

MoE 本地启动（RTX 5060 8GB / 16GB RAM）

GLM-4.7-Flash-Q2_K：双击 start-glm-4.7-flash.bat。
其他引擎已支持的GGUF：双击 start-moe.bat，按编号选择模型；也可以把GGUF拖到 start-moe.bat 上。
模型列表来自 C:\Users\liang\Downloads\gguf。GPT-OSS 20B 下载后可按此方式选择。
GPT-OSS 的架构、MXFP4 CPU/CUDA路径在当前源码中存在，但本机暂没有它的GGUF，尚未实测。

局域网API：http://本机局域网IP:18081/v1
GLM专用BAT的模型名：glm-4.7-flash
通用BAT的模型名：GGUF文件名去掉.gguf后缀；也可从 /v1/models 获取。
同一时间只启动一个模型服务。启动脚本不会关闭其他已有服务器。
Inkling的启动脚本保留在上一层目录，未改动。

默认配置：65536上下文、Q8 KV、batch2048、ubatch1024、8个P核工作线程、2个内存检查点。
--fit on 自动按可用显存分配权重，目标预留1024MiB；估算不等于峰值保证。
上下文明确固定，适配时不自动降低上下文或KV精度，不修改GGUF量化。
脚本支持 -Context、-KVType、-UBatch、-ReserveMiB、-Port 等显式参数；不同模型需重新实测。
原始模型量化与KV精度是两回事。没有把其他量化模型转换成Q2_K。

权重与磁盘：
CPU专家使用原GGUF的只读mmap，GPU权重上传完成后回收干净映射页面。
没有专家写回、磁盘交换文件、运行时量化文件或会话自动保存。
内存紧张时，可以丢弃干净文件页，再从原GGUF读取。这会增加读盘和延迟，但无需写回这些权重。
检查点只存在RAM。关闭服务后不会保存会话状态。
脚本只输出控制台日志，没有文件重定向。
Windows的分页文件、杀毒程序和其他程序的写入不由此启动脚本控制，未更改系统分页/注册表/全局环境。

依赖：上一级目录的已编译 llama-server.exe 与匹配DLL、当前CUDA13.5运行库。
脚本仅临时设置子进程PATH，PowerShell ExecutionPolicy Bypass只作用于该次启动，不修改全局策略。
该通用方案仍是针对本机5060和14650HX构建，不能视为任意硬件通用二进制。

内存限制：本机只有16GB RAM，GLM文件约10.57GiB。当前混合运行会逼近物理内存容量。
大量其他程序同时占用内存时，性能可能明显下降；更大的MoE不保证以相同速度运行。
本目录的 PERFORMANCE-REPORT.txt 记录实际测试结果与限制。




