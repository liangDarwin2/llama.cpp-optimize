本地动态模型服务（2026-12-23）
Inkling 长文本测试入口
双击 start-model-router.bat，在客户端选择 inkling-2-mini-512k。它使用纯文本 Q2 权重，单并发，总窗口 524288 token，输入和输出共享。请为生成预留空间。
该入口使用 Q4_0 稀疏全局 KV，最多保留 16384 个全局位置，局部窗口保持 1024。历史内容可能被淘汰。数据表检索、代码和多轮任务应先对比原入口。性能与限制见 ..\experiments\kvstudy\REPORT.md。
原入口 inkling-2-mini 仍使用 bin 下的引擎、131072 上下文和视觉模块。完全切回原路由时，关闭服务并双击 start-model-router-original.bat。两种启动方式会各自重新生成 models.ini，使用同一端口。

Model Router 的 qwen3.8-27b 使用 Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf，路由和推理程序均位于 puli 子目录。当前 64K 测速、内存和限制见 bonsai25-64k-report.md。

启动
双击 start-model-router.bat。客户端地址 http://本机局域网IP:18081/v1。
BAT 使用同目录的 router-launcher.exe，把本次路由和它启动的模型子进程放进专属 Windows Job Object。关闭 BAT 窗口、按 Ctrl+C 或强制终止启动器/路由都能回收该进程树。启动器的构建入口是 build-router-launcher.bat。
服务监听 0.0.0.0，模型请求里的 model 决定加载对象。先退出旧模型再加载新模型，最多一个模型子进程。
启动时不预加载模型。GET /v1/models 或 /models 返回可选模型。
独立入口 start-bonsai-only.bat 仍运行旧版 Bonsai 2。使用 2.5 请启动 start-model-router.bat。两份 BAT 使用同一端口，不要同时启动。
本次没有改防火墙规则；其他电脑能否连接仍取决于已有网络规则。

接口（均复用 llama.cpp 原生实现）
POST /v1/chat/completions：OpenAI Chat，JSON/SSE。
POST /v1/responses：OpenAI Responses，JSON/SSE。
POST /v1/messages：Anthropic Messages，JSON/SSE。
POST /v1/messages/count_tokens：原生路由已注册，未单独实测。
POST /models/load 和 /models/unload，JSON 如 {"model":"qwen3.8-27b"}。
卸载接口本身异步返回；后续加载会等待旧进程退出。
Responses 不支持非空 previous_response_id；客户端需自行携带对话历史。
这是本地兼容接口，不能视为全部云端 API 功能的实现。

模型及配置
扫描 C:\Users\liang\Downloads\gguf 下的 GGUF，启动时生成 models.ini。
Inkling 2 Mini 优先使用 inkling-2-mini 子目录里的 Inkling-2-Mini-UD-Q2_K_XL.gguf 和 mmproj-F16.gguf。
DeepSeek 蒸馏版的模型 ID 为 deepseek-v4.1-flash-1017-distill-qwen-9b。只在 deepseek-v41-flash-1017-distill-9b 子目录配对 DeepSeek-V4.1-Flash-1017-Distill-Qwen-9B-Q4_K_M.gguf 和 mmproj-F16.gguf。使用 bin 原引擎，131072 token 总窗口、Q4_0 K/V、单个内存检查点、batch 2048、ubatch 256、fit-target 384 MiB。
两个视觉模型都只使用各自目录中的投影文件。缺少投影文件时保留纯文本模式。
视觉编码器使用 CPU，每张图最多 512 个视觉 token，大图会缩小。图像、文本和生成内容共用 131072 token 窗口。16 GB 内存下仍需留意系统分页。
Inkling 2 Mini 使用 SM120 融合算子处理 Q、K 和相对位置向量裁剪。启动前设置 LLAMA_INKLING_FUSED_CLIP=0 可以只关闭这个算子，保留原有注意力和视觉配置。
只有上述 Bonsai 2.5 文件使用别名 qwen3.8-27b 和专用聊天模板。其他 Bonsai 文件按文件名生成模型名，默认使用 GGUF 内置模板。
实际可选模型以 /v1/models 返回为准。已有 MoE 模型输出及性能验证详见 moe-optimization-report.txt。
lfm3-1.7b 使用 262144 token 上下文、Q8_0 K/V。Inkling 2 Mini（UD-Q2_K_XL）、GPT-OSS 20B 和 GLM 4.7 Flash 均使用 131072 token、Q4_0 K/V、只读专家页回收和两个内存检查点。未单列配置的模型默认 65536 token、Q4 KV。每个模型单并发。
Windows 下 GPT-OSS 20B 和 Inkling 2 Mini 在大批次执行期间也会检查可用内存。可用物理内存低于 2560 MiB 时允许 Windows 回收干净的专家映射页。
GPT-OSS 的 128K 窗口由输入和输出共享。当前文件名为 gpt-oss-20b-Q4_0.gguf，专家权重为 MXFP4。专用 CPU 解码路径要求 AVX2、AVX-VNNI、2880 x 2880 权重、32 个专家中选 4 个和单 token。预填充继续使用自动分配和原有 GPU 计算。
GLM 使用 fit-target=128 MiB，GPT-OSS 使用 fit-target=256 MiB。两者均使用 ubatch=1024。
GLM 4.7 Flash 的 Q2_K、Q3_K 专家使用 AVX-VNNI 批量计算和单 token 解码。可用内存低于 2368 MiB 时，后台线程分批释放只读专家映射页，保留映射。此机制可能增加 GGUF 读取。128K 窗口由输入与输出共享。
Muse Glimmer 30B 的模型 ID 为 muse-glimmer-30b。对应文件 Muse-Glimmer-30B-UD-IQ2_XXS.gguf。131072 token 窗口由输入和输出共享，Q4_0 K/V，batch 2048，ubatch 256。所有注意力层及 KV 放在 GPU，第 0 至 12 层的前馈矩阵和输出权重放在 CPU，短对话时由 CPU 和 GPU 分担输出计算。使用固定分配，显存紧张时请先关闭占用显存较多的应用。无需视觉文件。
Muse Glimmer 1.5 30B 的模型 ID 为 muse-glimmer-1.5-30b，对应文件 Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf。与旧版共用 muse 引擎、131072 token 总窗口、Q4_0 K/V 和纯文本配置。为给显存留出余量，1.5 将输出层及第 35 至 51 层的前馈矩阵放在 CPU。使用原 start-model-router.bat 启动即可。
两版 Muse 采用专用 CPU 量化矩阵向量内核，使用 ngram-simple 在本次会话内寻找连续 6 个 token 的匹配，最多推测 7 个 token，由主模型验证。复述和重复模板可能明显提速，普通问答不一定命中。未配置磁盘草稿、模型副本或磁盘 KV 缓存。上一次优化实测见 muse-decode-report.md。
两版 Muse 都已启用并行输出和前馈算子融合。初始全局 KV 不超过 4096 个位置时，单 token 解码可将输出权重的一部分暂放到 KV 暂时不用的显存。全局 KV 超过 8192 个位置之前会释放占用，恢复 CPU 完整输出，保留 131072 总窗口。测试见 muse-schedule-report.md。
要单独撤销本次调度改动，先关闭路由，将 rollback-before-muse-schedule 下的 README.txt 和 muse 子目录中的 llama.dll、ggml-cpu.dll、SHA256SUMS.txt 复制回对应位置。
如需继续回退，在撤销调度改动并关闭路由后，将 rollback-before-muse-decode 中的 configure.py、models.ini、README.txt 及 muse 子目录内的 ggml-cpu.dll、SHA256SUMS.txt 复制回对应位置，即可恢复上一次的 Muse 设置。
Qwen3-Coder-30B-A3B 和 Qwen3.6-35B-A3B 使用 65536 上下文、Q4_0 K/V、fit-target=128 MiB、batch=512、ubatch=128。16 GB 机器上可用物理内存紧张时，测试保护可能中止生成。
Bonsai 2.5 27B 的输入与输出共享 65536 token。K 和 V 均用 Q4_0，启用 Flash Attention，保留原聊天模板。batch 1024、ubatch 512，关闭上下文检查点。默认将 16 个全注意力层的 KV 全部放在显存中。文件内含 MTP 层，默认关闭推测解码。
子目录中的 Inkling 将循环核心第 6 到 17 层的专家放到 GPU，其余层的专家放到 CPU，保留 banded 注意力。通用模型使用原生 fit，最低上下文仍为 65536。
多个量化版本同名时，Inkling 优先采用上述子目录指定文件，Bonsai 优先采用上述完整文件名。其他模型由最新文件取得规范名称，其他版本以文件名作为选择项。
新增 GGUF 后重启 BAT 刷新列表。configure.py 仅在配置改变时写小型 INI。

磁盘与内存
权重使用只读 mmap；卸载释放进程资源，不把权重、专家或 KV 写回磁盘。
CUDA_CACHE_DISABLE=1；不配置日志文件、KV/state/prompt 持久化；内存检查点不保存到磁盘。
LLAMA_MMAP_PREFETCH=0 关闭 Windows 整文件预读，按需读；LLAMA_MMAP_TRIM_GPU=1 回收上传后不再需驻留的只读映射页，保留映射。
Bonsai 的 CUDA 主机缓冲保留 GGML_CUDA_REQUIRE_PINNED=1。显存紧张时可在启动 Router 前设置 LLAMA_BONSAI_CPU_KV=1，把最后两层全注意力 KV 放在普通主存。此模式保留 CUDA 预填充，单 token 时由 CPU 直接处理主存 KV，节省约 144 MiB 显存，生成速度会下降。未配置磁盘交换缓存。
测试用的“可用 RAM 低于 2 GiB 停止”来自 experiments/ptq_monitor.py，普通 BAT 没有加入此监测器。
不能承诺整机零写盘：Windows、其他应用或内存压力造成的分页不受本程序完全控制。
详细实测及限制见 performance-report.txt。

源码与构建
当前有效源码在 ..\experiments\engine，分支 port-prism-ptq1。
start-model-router.bat 使用 puli\llama-server.exe 作为路由。LLAMA_ROUTER_BONSAI=1 仅在 BAT 内设置。路由只对上述文件的 qwen3.8-27b 子进程启用 LLAMA_BONSAI_128=1。独立启动入口也会设置该变量。
muse-glimmer-30b 和 muse-glimmer-1.5-30b 使用 muse 并启用 GGML_CPU_MUSE_GLIMMER。glm-4.7-flash 继续使用 glm47 并启用 GGML_CPU_GLM47_FLASH。gpt-oss-20b 继续使用 oss20 并启用 GGML_CPU_GPTOSS20_VNNI。当前其余模型使用 bin。各专用程序的校验清单为 SHA256SUMS.txt。
实测数据见 muse-glimmer-report.md、glm-4.7-flash-report.md 和 gpt-oss-20b-report.md。
构建入口 ..\experiments\build-ptq-sm120.cmd；输出 ..\experiments\build-ptq-sm120\bin。
bin 保留原有服务器，校验清单见 binaries-sha256.txt。bin\prism 仅留作回滚和兼容其他文件名的旧预设。当前所有模型的启动与切换均无需访问外部 Prism 项目。
CUDA 13.5、MSVC 19.52、Release、SM120a 原生代码；CUDA bin 路径仅在 BAT 的 setlocal 内设置。

回滚
退出服务，恢复 rollback-before-muse15 下的 configure.py、models.ini、README.txt 及 bonsai 子目录可撤销 1.5 专用路由。通用扫描仍会发现 GGUF 目录中的文件。
退出服务，复制 rollback-before-bonsai128 里的五个文件回本目录可恢复切换前的状态。旧引擎无需重新编译。
关闭路由，将 rollback-before-muse 内的 start-model-router.bat、configure.py、models.ini 和 README.txt 复制回本目录可以撤销 Muse 优化。原有四套引擎无需替换。旧版配置生成器仍会按通用预设扫描 GGUF 根目录。
退出服务后，将 rollback-before-ds9 内的 configure.py、models.ini 和 README.txt 复制回本目录即可恢复添加 DeepSeek 9B 前的设置。更早的备份不包含该模型。
退出服务后，将 rollback-before-glm47 内的 start-model-router.bat、configure.py、models.ini 和 README.txt 复制回本目录可以单独撤销 GLM 优化并保留 GPT-OSS。无需替换 DLL。
恢复 rollback-before-oss20-vnni 内的同名四个文件会同时撤销 GLM 和 GPT-OSS 优化。
恢复本次部署前的引擎时，先关闭路由，将 rollback-before-inkling-vision 内的 llama.dll 和 ggml-cuda.dll 一起复制回 bin，并恢复该备份中的校验清单。若要用旧专家分配且保留图像支持，将 configure.py 中专用子目录分支的 override-tensor 设置移除，重新启动时会自动生成配置。
退出服务，运行 start-router-all-ported.bat 可恢复本次修改前的 8be6450 路由和冻结预设。
停止此 BAT，恢复使用原来的启动脚本/二进制即可；原 Prism、原权重及旧启动文件未覆盖。
PTQ 基础可用版本备份位于 ..\experiments\ptq-basic-bin，提交 868c5cb。
仅排查快速 CUDA 内核时，在启动前设 GGML_CUDA_PTQ1_FAST=0；此时速度明显降低。
代码提交：868c5cb（格式及基本 CPU/CUDA）、d2591fd（快速内核/Windows mmap）、283fcf0（模型路由）。
不要将新旧 DLL 混用；需要版本替换时应整体替换对应运行目录。
