# HorizonKV-Lite · Inkling 2 Mini 256K

## 交付范围

Windows 11，RTX 5060 8 GiB（驱动 610.88，CUDA 13.5，SM 12.0），主存 16 GiB。使用 `Inkling-2-Mini-AD-IQ2_XXS.gguf`（10,508,660,320 字节），RAM-only。没有修改模型、页面文件或原启动器。实验特性需要显式开启，配套启动脚本默认用全历史。

原引擎基线另有本地回退分支。使用 `--hkv-mode off` 关闭 HKV。脚本的 Original 和 FastDecode 均已启用 HKV。FastPrefill 保留 FastDecode 的布局，依据启动前可用显存选择 Prefill 微批。

## 256K Prefill 优化

固定 FastDecode 的模型、权重放置、量化、单序列、完整历史和逻辑批 2048。将两次 1024 的物理微批合成一次 2048，减少图执行及重复传输次数。没有调整候选集、裁剪层或更改 Decode 算法。两次独立的单轮合成测试均从空上下文开始，到达绝对位置 262143。详见 [1024 微批](tests/hkv-256k-fast-decode.csv) 与 [2048 微批](tests/hkv-256k-fast-prefill.csv)。

| 观测值 | FastDecode | FastPrefill |
|---|---:|---:|
| 131072 位置累计 Prefill，tok/s | 469.67 | 605.40 |
| 262016 输入 Prefill，tok/s | 401.75 | 502.79 |
| 最后一批，tok/s | 309.82 | 372.92 |
| 128 步 Decode，tok/s | 13.08 | 12.98 |
| Prefill / Decode，秒 | 652.18 / 9.78 | 521.13 / 9.86 |
| Decode P50 / P95 / P99，ms | 75.67 / 77.26 / 106.24 | 75.97 / 78.44 / 109.93 |
| CUDA 计算缓冲 / SWA，MiB | 529.38 / 90 | 879.43 / 135 |
| 批次可用 RAM 最低采样，MiB | 2532 | 2464 |

Prefill 吞吐增加 25.15%，输入处理缩短 131.05 秒。Decode 吞吐下降 0.76%，两阶段总耗时从 661.96 降到 530.99 秒。单次运行无法确定小幅 Decode 差异是否稳定。应用层 KV 归档写入为 0 B。运行中曾采到 GPU 剩余 148 MiB，显存余量有限。

### 微批与因果检查

在 8192 容量下用相同合成 C++ 和 Python 输入，6144 个输入 token 和 255 个已知后续 token，比较 256 行全词表分布。1024 微批的 Prefill / Decode 为 326.01 / 26.26 tok/s，PPL 1.927293。2048 微批为 407.44 / 25.08 tok/s，PPL 1.924584。KL 为 0.013592 nat，Top-1 一致 246/256。清空状态后用早先位置的 token 替换末批首个查询之后的输入，重算首个查询，最大绝对 logit 差为 0。这只能验证本例的因果性，不能推断两种配置逐位一致。

FastPrefill 本机服务以 262144 容量、2048 微批成功加载。健康检查和 2304 个合成 ID 的推理均返回 HTTP 200。生成第 79 个 token 时 Prefill 221.12、Decode 累计 25.36 tok/s。服务已关闭。短请求验证与压力测试分开。

### 接近 256K 的代码和长距离检索对照

`-Action Compare256K` 使用相同 GGUF、262144 容量、260096 个合成输入 token 和 255 步固定后续 token。同一进程的两个阶段按 1024、2048 顺序运行，阶段之间释放并重新加载模型。重复 C++ 模块构成背景，在 10%、50%、90% 的深度分别放入一个不同名字的整数常量，最后通过三个 static_assert 预测各自的单个数字，随后预测代码。使用教师强制，后一个问题能看到之前的正确答案。比较 256 行全词表分布，方向为 1024 到 2048，计时含 logits 复制。

| 指标 | 1024 微批 | 2048 微批 |
|---|---:|---:|
| 65536 位置累计 Prefill，tok/s | 484.87 | 662.83 |
| 131072 位置累计 Prefill，tok/s | 450.09 | 608.98 |
| 196608 位置累计 Prefill，tok/s | 418.83 | 553.39 |
| 260096 输入 Prefill，tok/s | 388.82 | 507.00 |
| Decode 255 步，tok/s | 12.78 | 12.93 |
| 条件 PPL | 2.193505 | 2.175655 |
| 平均 KL，nat | 0 | 0.01310946 |
| Top-1 与参考一致 | 256/256 | 247/256 |
| 10% 正确数字排名 / 概率 | 1 / 0.962067 | 1 / 0.967647 |
| 50% 正确数字排名 / 概率 | 1 / 0.998317 | 1 / 0.997675 |
| 90% 正确数字排名 / 概率 | 1 / 0.998045 | 1 / 0.999216 |

两组均命中三个检索点。2048 微批在此样本的条件 PPL 略低，9 个位置的最高分 token 发生变化。这是一次合成长输入上的定点预测，不能推断多跳、真实代码修复、工具调用或自由生成能力无损。速度对照与前面的随机 ID Bench 分开，复测应固定输入与计时范围。

## 256K Decode 优化实测

在同一台 RTX 5060 上分别做一次全历史 RAM-only 长测。Original 是上一阶段留存的基线，FastDecode 为本轮重编的引擎。两者使用相同模型和合成负载，单序列、Q4_0 K/V、FA、8 线程、batch 2048、ubatch 1024、无预热。逐批同步，读取末行 logits 做有限性检查，单步连续跑到绝对位置 262143。全历史策略没有稀疏刷新周期。测试没有对自然语言输出做采样。原始分段数据见 [Original](tests/hkv-256k-ram-only.csv) 和 [FastDecode](tests/hkv-256k-fast-decode.csv)。

| 指标 | Original | FastDecode |
|---|---:|---:|
| Prefill 262016，tok/s | 420.69 | 401.75 |
| Prefill，秒 | 622.82 | 652.18 |
| 最后一批 Prefill，tok/s | 308.14 | 309.82 |
| Decode 128 步，tok/s | 5.79 | 13.08 |
| Decode，秒 | 22.11 | 9.78 |
| P50 / P95 / P99，ms | 170.83 / 181.79 / 206.95 | 75.67 / 77.26 / 106.24 |
| 两阶段合计，秒 | 644.93 | 661.96 |
| 全局 KV 在 RAM / VRAM，MiB | 1152 / 1152 | 288 / 2016 |
| CUDA 权重 / 计算缓冲，MiB | 4408.45 / 602.12 | 3709.83 / 529.38 |
| 批次采样可用 RAM 最低值，MiB | 2536 | 2532 |
| 应用层 KV 归档写入，B | 0 | 0 |

Decode 速度达到原来的 2.26 倍，8 个连续 16 步区间为 12.31–13.35 tok/s。Prefill 平均下降 4.50%，本次从空上下文到 128 步结束总耗时增加 17.03 秒。经常复用长前缀且重视后续生成速度的场景可手动选择 FastDecode。从头读长输入且只生成短回复时建议保留 Original。单次顺序测试存在冷页和系统调度影响，不能据此推算真实服务 TTFT 或多轮收益。

FastDecode 将 3 个 KV 槽移回显存，每步末端主机上传的全局 KV 理论量减少 75%，额外占用 864 MiB KV 显存。SWA 仍占 90 MiB，运行期间有一次采样显存剩余 629 MiB。权重和计算缓冲的变化也影响总显存。上述传输量仅按 KV 形状计算，未包含专家和其他数据，未采集 PCIe 硬件计数。

`test-cuda-host-buffer hkv-copy` 用两个 144 MiB 的 Q4_0 张量测量单对 K/V 上传和同步。预热 3 次，计时 32 次，普通 RAM 中位 / P95 为 30.456 / 32.397 ms，CUDA 锁页为 24.244 / 24.533 ms。两组读回逐字节相同。此微测仅说明传输差异，整模增益还包括权重和 KV 放置变化。锁页、回退、拒绝分配及 HKV 索引共 4 项 CTest 通过。

### 布局变更的质量对照

`-Action Compare` 在 8192 容量、512 微批、相同 GGUF 和 Q4_0 K/V 上做全历史配对。预填充 5120 个合成代码 token，再按相同序列逐步喂入 255 个 token，保留 256 行全词表 logits。按 Original 到 FastDecode 的方向计算平均 KL，PPL 仅覆盖预测位置。速度包括复制 logits 的时间。

| 布局 | Prefill tok/s | Decode tok/s | 条件 PPL | KL，nat | Top-1 与 Original 一致 |
|---|---:|---:|---:|---:|---:|
| Original | 273.35 | 26.91 | 1.910052 | 0 | 256/256 |
| FastDecode | 245.73 | 25.11 | 1.896331 | 0.00745272 | 251/256 |

同一 FastDecode 权重和 KV 放置下，关闭锁页后得到 218.56 / 25.46 tok/s，256 行全词表 logits 与打开锁页时的最大绝对差为 0。首次尝试第三组时模型映射仍在占用物理内存，创建上下文触发内存保护并中止。调整测试工具，在第三组之前释放并重新加载模型，未修改保护阈值。复测三组全部完成。

短样本没有显示新布局的速度优势。两种布局的 Top-1 有 5 个位置不同，小样本 PPL 略低不足以证明模型能力不变。保留默认 Original，256K 的多跳、代码、工具调用和跨轮任务质量仍需独立验证。

FastDecode 服务用 262144 容量在本机临时端口 49381 启动，健康检查和合成推理均返回 HTTP 200。仅检验统计输出，输入 512 个合成 ID、生成 80 步。生成第 54 个 token 时观测到 Prefill 62.51、Decode 累计 26.05、最近约一秒 27.28 tok/s。这是冷启动短请求。临时服务已停止。

## 运行

在工作区根目录使用 PowerShell。下列命令使用已经编译的 `experiments/build-puli-sm120/bin`，不会替换工作区根目录的服务程序。

```powershell
$M = 'C:\models\Inkling-2-Mini-AD-IQ2_XXS.gguf' # 替换为实际 GGUF 路径
$Run = '.\experiments\engine\scripts\hkv-lite-256k.ps1'
& $Run -Model $M -Action Check
& $Run -Model $M -Layout FastPrefill -Action Plan
& $Run -Model $M -Layout FastPrefill -Action Server
& $Run -Model $M -Layout FastPrefill -Action Bench
& $Run -Model $M -Action ComparePrefill
& $Run -Model $M -Action Compare256K
& $Run -Model $M -Layout FastDecode -Action Server
& $Run -Model $M -Layout FastDecode -Action Bench
& $Run -Model $M -Action Compare
& $Run -Model $M -Action Bench
& $Run -Model $M -Action Quality
& $Run -Model $M -Action Server
```

按需逐条运行，先停止前台服务再跑测试。Server 默认监听本机 `127.0.0.1:18081`，可用 `-Port` 修改。Bench 计算 262016 个输入和 128 个单步解码，总共 262144 个位置。Compare 在同一 GGUF 上对比两种全历史布局和锁页开关。Quality 单独比较原引擎与三种 HKV 策略，固定使用旧专家布局。

* `-Layout FastPrefill` 限全历史。`Plan` 只检查启动参数。Server 和 Bench 用 nvidia-smi 检查单卡可用显存，确认至少 7168 MiB 时用 2048 微批，否则警告并用 1024。该阈值按本机测量，无法防止其他工作负载稍后占用显存。先核对启动输出的实际 ubatch。ComparePrefill 和 Compare256K 固定比较两个微批，后者需要能容纳 2048 微批的环境。
* `-Layout Original` 是脚本默认值。全局槽 5、11、17、23 在 RAM，物理层 6 到 14 的专家权重在 GPU。
* `-Layout FastDecode` 仅允许 `-Policy full`。全局槽 5 在 RAM，其余七槽在 GPU。将物理层 13、14 的专家权重移到主机，保留所有专家、循环访问、SWA、全局历史、Q4_0 K/V 和 Flash Attention。没有增加稀疏裁剪。两种布局均用 `--fit off` 固定权重放置。单槽前缀复用沿用引擎逻辑，`--cache-ram 0` 关闭服务器额外的整份提示缓存，保留两份原生局部检查点。256K 是输入和输出共享的容量，已禁用 context shift。
* 脚本设置 `LLAMA_HKV_RATES=1`。服务端在 Prefill 的批次间报告已处理速度，生成时每约一秒报告 Prefill、Decode 累计速度和近期 Decode 速度。首个采样 token 来自最后一批输入，排除在 Decode 步数之外。统计沿用原有计时点。

| 参数 | 脚本值 | 作用 |
|---|---|---|
| `--hkv-mode` | `ram-only` | 可用 `off` 禁用。未提供新选项的现有程序照旧运行 |
| `--hkv-layers` | 4 / 1 | 按槽号选择前 N 个全局层，范围 0 到 8。单独开启模式时默认 3 |
| `--hkv-pin-mib` | 0 / 320 | 对应 `LLAMA_HKV_PIN_MIB`，上限 384 MiB。默认 0。全历史主机 KV 总量在限额以内时，尝试直接用 CUDA 锁页内存保存它，不分配第二份副本。超限使用普通主机内存。启动时检查实际缓冲区类型 |
| `--hkv-ram-mib` | 1792 | 新放入 RAM 的 KV 及索引上限，1 到 2048 MiB，裸参数默认 1024。其他权重和工作区另计 |
| `--hkv-policy` | `full` | `full` 完整注意力。`decode` 只在单步近似召回。`chunk` 也允许多 Token 近似。`scan` 对单步穷举所有冷页评分，仍只取 16 页 |
| `--hkv-refresh` | 0 | 0 按方向和分数间隔自适应，上限 32 步。1 到 32 为固定间隔。仅对近似模式生效 |
| `-ctk / -ctv` | `q4_0` | 支持同类型 Q4_0 或 Q8_0。Q8_0 在 256K 四槽需要 2176 MiB，超出上限，不能直接照搬此配置 |

脚本可用 `-Policy decode -Refresh 8` 进行实验，`-Policy chunk` 属于高风险质量实验。参数在进程内通过 `LLAMA_HKV_MODE / LAYERS / RAM_MIB / POLICY / REFRESH` 对应环境变量传递，各变量都有 `LLAMA_HKV_` 前缀。使用独立进程，避免同进程混合不同配置。`LLAMA_HKV_METER=1` 仅供 llama-bench 的单序列合成解码使用，按实际需要预留一行输出，逐批同步并检查最后一行 logits，输出区间及累计速度、位置和可用内存，解码每 16 步报告一次。不得将开启同步计量的结果直接和不同参数的老版本比较。

## 源码与语义

* GGUF 和 `src/models/inkling2-loop.cpp` 一致。物理 0–5 为前段，6–17 循环 3 次，18–23 为尾段。第 2、3 遍分别用槽 24–35、36–47。全局槽执行次序为 5、11、17、29、35、41、47、23。其余 40 个槽保持 SWA 窗口 1024。卷积状态长度参数为 4。24 个查询头、8 个 KV 头、每头 128 维。RoPE 维度为 0。相对位置向量 16 维、作用范围 1024，保留位置相关缩放、动态 sink、K/V 旋转和原来的卷积。
* `src/llama-kv-cache.{h,cpp}` 使用原生 GGML 固定大小量化张量。每槽 K、V 各 1024 元素/Token，Q4_0 每 32 值 18 字节，每对每位置 1152 字节，262144 个位置正好 288 MiB。Q8_0 每对每位置 2176 字节。full 的 RAM 槽包括该层所有位置，不额外保存整份副本。上下文自有状态，单序列限制，近似检索按逻辑槽、KV 头分别索引，清理、截断、移动和状态恢复触发失效。
* `src/models/inkling2.cpp` 继续调用原生 CUDA banded Flash Attention。连续完整历史用原有因果规则。CPU 上的 K/V 由调度器分层传输到 CUDA，量化 tile 在内核中解码并在线归一化。完整路径每次仍要传输所选层的可见历史。重复访问 CPU 专家时为只读权重创建独立图叶子，复用同一映射地址，使临时 CUDA 拷贝可以在一次访问后释放。没有修改权重。保留原 LoRA、MoE cache 分派。`src/llama-graph.{h,cpp}` 对稀疏图复用复核连续位置。
* `src/hkv-lite.h` 实验索引按 64 Token 一页、16 页一组，存储实际解量化后的 min/max。上界采用双精度累加和向外舍入，只相对所存的量化向量。按上界和中点并集检索，复查仍能竞争的组，按三个共享头的最大逐 Token 点积分数重排。固定预算近似结果没有原权重或原浮点 Key 的精确性保证。松散的组上界可能退化为全细索引扫描。
* 近似路径保留前 64、2048 近期预算（含最多 255 个填充位置）、本块和 16 个召回页。候选全部在相对偏置带之外，保留尾部相对距离和每个查询的因果 mask。只有连续、从位置 0 开始的单序列尾部可以压紧。联合候选仅由首个查询的各头决定，后续查询不能影响更早的结果。它不等价于每个查询独立检索。默认 full 完全跳过该裁剪。自适应刷新以锚点余弦 0.90、候选边界间隔和最大年龄为依据，记录复用次数，未把复用率作为反馈。
* `common/arg.cpp` 提供服务参数，`tools/llama-bench/llama-bench.cpp` 增加自选实时统计。`src/llama-context.cpp` 在推进任一类缓存前检查 Windows 可用物理内存及提交余量，两者较小值低于 1536 MiB 时返回失败。建立池时另外保留 3072 MiB 余量。检查不能保证 Windows 不会回收工作集。

## 参考项目与适配

研究时 GitHub HEAD 为 [ashhart/HKV v0.3.0，c4f6dca](https://github.com/ashhart/HKV/commit/c4f6dca86d3561062c38acea929e9e09b0f889af)。审阅了指定的六个源文件、相关测试和四份结果，未在本机运行 MLX 或复现其全部套件。

| 上游文件 | 取舍 |
|---|---|
| [l4_archive.py](https://github.com/ashhart/HKV/blob/c4f6dca86d3561062c38acea929e9e09b0f889af/palimpsest/mlx_x0/l4_archive.py) | 上游把 int8 行解码后按块取极值，再将边界向外量化。这里沿用 GGML 的 Q4_0 / Q8_0，边界保留 float，免去一次块级量化。预算筛选和穷举分开 |
| [engine.py](https://github.com/ashhart/HKV/blob/c4f6dca86d3561062c38acea929e9e09b0f889af/palimpsest/mlx_x0/engine.py) | 分层淘汰需要保证同一位置在注意力中只出现一次。参考路径按逻辑层整层放置。实验路径分开 sink、冷页和近期范围，不直接移植其旋转位置或学习门控 |
| [flash_decode.py](https://github.com/ashhart/HKV/blob/c4f6dca86d3561062c38acea929e9e09b0f889af/palimpsest/mlx_x0/flash_decode.py) | 在线更新最大值、分母和加权和。沿用本分支 CUDA 向量、MMA 以及 split merge，保留每查询动态 sink。没有新增独立 CUDA 融合核 |
| [allocate.py](https://github.com/ashhart/HKV/blob/c4f6dca86d3561062c38acea929e9e09b0f889af/palimpsest/compiler/allocate.py) | 按层和 KV 组的检索质量、局部近似误差分配离散预算。缺本模型的逐访问校准数据，先固定容量。未假设共享物理权重的三个访问有相同重要性 |
| [qwen4_hkv.py](https://github.com/ashhart/HKV/blob/c4f6dca86d3561062c38acea929e9e09b0f889af/palimpsest/mlx_x0/qwen4_hkv.py) | 借鉴 Super-Box、因果约束、刷新和回退。Inkling 无 QSAIndexer，禁止用未来 Query 联合裁掉当前候选 |
| [torch_mla.py](https://github.com/ashhart/HKV/blob/c4f6dca86d3561062c38acea929e9e09b0f889af/horizonkv/torch_mla.py) | 参考按查询分片、可见前缀和刷新错峰。其吸收式 MLA 潜变量不适用于 Inkling 的 GQA |

参考 [MLX 回归](https://github.com/ashhart/HKV/blob/c4f6dca86d3561062c38acea929e9e09b0f889af/tests/test_mlx_x0.py)、[分块 Prefill](https://github.com/ashhart/HKV/blob/c4f6dca86d3561062c38acea929e9e09b0f889af/tests/test_x0_prefill.py)、[QBox](https://github.com/ashhart/HKV/blob/c4f6dca86d3561062c38acea929e9e09b0f889af/tests/test_qbox.py)、[Torch MLA](https://github.com/ashhart/HKV/blob/c4f6dca86d3561062c38acea929e9e09b0f889af/tests/test_torch_mla.py)、[通用接口](https://github.com/ashhart/HKV/blob/c4f6dca86d3561062c38acea929e9e09b0f889af/tests/test_horizonkv_universal.py) 与 [审计用例](https://github.com/ashhart/HKV/blob/c4f6dca86d3561062c38acea929e9e09b0f889af/tests/test_audit_regressions.py)。本地重点测试量化行上界、穷举对照、位置变化、刷新周期、三种目标深度、独立头和未来扰动。

[上游 1M 结果](https://github.com/ashhart/HKV/blob/c4f6dca86d3561062c38acea929e9e09b0f889af/reports/phase10_v030_1m_receipt.json) 使用 Qwen4/MLX，模型峰值 GPU 内存 32.189 GiB，不能用活动注意力的局部占用推算本机显存。[分组外推和 KL](https://github.com/ashhart/HKV/blob/c4f6dca86d3561062c38acea929e9e09b0f889af/reports/phase9_groundbreaking_receipt.json)、[64K 编程评测](https://github.com/ashhart/HKV/blob/c4f6dca86d3561062c38acea929e9e09b0f889af/reports/phase9_coding_agent_qwen4_64k_receipt.json) 与 [610K 单层 CPU 合成 MLA](https://github.com/ashhart/HKV/blob/c4f6dca86d3561062c38acea929e9e09b0f889af/reports/phase9_torch_mla_610k_cpu_receipt.json) 的模型、评估跨度和硬件均不同。下表只列本机结果。

## 构建和测试记录

在 VS 2026 x64 开发者终端进入 `experiments/engine`，已有 Ninja Release 构建目录启用了 CUDA `120a-real`。本机之前的 Ninja 对中文 MSVC 头文件依赖识别不完整，曾因增量构建留下旧对象而在初始化时崩溃。已重编 45 个 llama 目标文件。干净构建可用下列命令，运行脚本时将 `-Bin` 指向相应输出目录。

```powershell
cmake -S . -B ../build-hkv-sm120 -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a-real -DGGML_NATIVE=ON -DGGML_AVX_VNNI=ON -DGGML_CUDA_FA_QUANTS=q4_0-q4_0 -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build ../build-hkv-sm120 --parallel 3 --target llama-server llama-bench test-hkv-lite test-hkv-inkling test-cuda-host-buffer
ctest --test-dir ../build-hkv-sm120 -R 'test-hkv-lite|test-cuda-host-buffer' --output-on-failure
& ../build-hkv-sm120/bin/test-cuda-host-buffer.exe hkv-copy
```

* 改动前，同源码重编的 `llama-bench`，Q4_0 K/V、FA on、8 线程、batch 2048、ubatch 512、mmap、repack 0、fit target 1024 MiB、fit ctx 8192、1 轮。pp8192 为 509.18 t/s，独立 tg128 为 21.54 t/s。先前已有的另一份二进制同参数测得 532.20 和 21.57。独立 tg128 从短上下文开始。
* 初始自动放置在 256K 可能把大量层退回 CPU，一次试跑可用 RAM 降至 571 MiB，已中断。禁用 op offload 后短测 pp4608+tg40 合计 69.69 t/s。未采用上述配置。按访问分离临时权重后，自动放置、ubatch 512、4 槽实验 chunk、6144 输入和 64 解码为 203.95 和 19.77 t/s。该结果在索引改进前取得，不能当成长上下文 Decode。
* 最终 256K 容量测试以实测固定权重放置、全历史 Q4、ubatch 1024、单输出行、无 warmup 运行。分段结果包含系统启动后的冷页开销，途中有轻量测试编译。`llama-bench` 处理合成 token ID，解码为逐步喂入合成 token，不是自然语言生成质量测试。每个批次核查最后一行 logits 有限性。

### 256K 实测

| 阶段 | 已处理 | 区间 t/s | 累计 t/s | 阶段累计秒 | 可用 RAM MiB |
|---|---:|---:|---:|---:|---:|
| prefill | 8192 | 641.44 | 434.65 | 18.85 | 2650 |
| prefill | 32768 | 579.34 | 554.72 | 59.07 | 2744 |
| prefill | 65536 | 528.62 | 552.57 | 118.60 | 2623 |
| prefill | 131072 | 420.05 | 504.48 | 259.82 | 3149 |
| prefill | 196608 | 356.47 | 460.49 | 426.95 | 2912 |
| prefill | 229376 | 340.62 | 440.68 | 520.51 | 2782 |
| prefill | 262016 | 308.14 | 420.69 | 622.82 | 2629 |
| decode | 16 | 5.71 | 5.71 | 2.80 | 2574 |
| decode | 64 | 5.81 | 5.81 | 11.02 | 2545 |
| decode | 128 | 5.74 | 5.79 | 22.11 | 2578 |

长测到达位置 262143，进程退出码 0。128 步解码 P50 为 170.83 ms、P95 为 181.79 ms、P99 为 206.95 ms。Prefill 用时 622.82 秒，与服务端真实 TTFT 有别。完整标量记录见 [136 个批次观测值](tests/hkv-256k-ram-only.csv)。这里的 8K 到 224K 是同一轮运行的检查点。没有用短测的 Decode 代替长上下文 Decode。

全局 KV 共 2304 MiB，CPU 1152 MiB，CUDA 1152 MiB。SWA 90 MiB 在 CUDA。相对 8 个全局槽都驻 GPU，静态全局 KV 显存少 50%，节约 1152 MiB。CUDA 权重缓冲区 4408.45 MiB，CUDA 计算缓冲区 602.12 MiB，CUDA_Host 计算缓冲区 23.05 MiB。以上是分配量。长测中可用物理内存按批次采样最低 2536 MiB。显存采样曾剩 657 MiB，未测进程精确峰值。全历史 Decode 需要把 4 槽 K/V 逐层传到设备，末端理论量约 1152 MiB/步，未测硬件 PCIe 计数器。

长测启动后补充了运行时内存检查、实际层设备检查、索引预算细化和近似检索二次筛选。长测使用全历史，不经过近似索引。最终二进制重编后另做短测，不将长测视为最终二进制的再次长跑。

### SSD 与系统内存

本阶段没有文件归档器、磁盘索引、KV 快照定时器或 Hybrid 后备路径，HKV 的会话、每日以及每万 Token 应用层 KV 写入均为 0 B，归档读取和重复归档均为 0。新代码没有访问设备 SMART/NVMe，不能据此断言系统物理写入或 NAND 写入为零。模型映射、编译、标量 CSV 和本报告独立于 KV 写入。Windows 仍可能发生工作集回收和分页。未修改系统页面文件。

### 质量和正确性

最终 `test-hkv-inkling` 使用 Q4_0、相同 GGUF、固定专家放置、8192 容量、512 微批、滚动 SWA、单序列。输入是程序化生成的 C++ 模块和注册表实现。预填充 5120 个 Token，随后逐步喂入 63 个已知 Token，比较 64 行词表分布。PPL 是这 64 个位置的条件困惑度，KL 方向为原引擎到候选分布，单位 nat。包含读取 logits 的时间。按固定顺序各运行一次，原引擎首先运行，冷启动、缓存热度和调度不同。速度仅供诊断。

| 策略 | Prefill t/s | Decode t/s | PPL | 平均 KL | Top-1 一致 |
|---|---:|---:|---:|---:|---:|
| off | 308.72 | 29.38 | 1.432508 | 0 | 64/64 |
| full | 420.34 | 27.24 | 1.444035 | 0.006807 | 62/64 |
| decode | 423.06 | 25.56 | 1.462277 | 0.006508 | 62/64 |
| chunk | 423.69 | 25.56 | 1.451273 | 0.006251 | 61/64 |

* full 保留全部历史。主机量化写入和 banded Decode 与原来的设备量化及 dense Decode 存在算子差异。输出未达到逐位一致。不能由这个小样本推定 Agent、工具调用或 256K 质量无损。第一轮的重复代码过于简单，三种策略均为 64/64，未用作选型依据。
* chunk 在清空上下文后改变最后一块中首个查询之后的 511 个 Token，重跑得到首个查询的全词表 logits 最大绝对差 0。该项只覆盖本例。在这轮 chunk 测试中 CUDA_Host 工作区实际为 20.03 MiB，高于预留的 10.56 MiB。decode 模式四槽合计 2016 个按头计的查询，1983 次刷新，复用 33 次。短测没有显示稀疏路径的 Decode 速度收益，默认选择 full。
* `test-hkv-lite` 通过 CTest。4063 页的合成常量页上，初始仅筛选固定数量的 Super-Box，Q4 和 Q8 与穷举的重合度分别为 4/16 和 2/16。追加上界复查后均为 16/16。还验证了八头、三种检索深度、不可读未来范围、量化行上下界、清理失效、方向突变和 1/8/16/32 步间隔。常量页使细框退化成点，该结果不代表实际模型召回率。
* 最终版用 256 MiB 预算尝试四槽 Q4 256K，按预期在分配前明确报错并退出，无磁盘回退。配套 Server 脚本使用本机临时测试端口 49381 成功加载，启动进程内的 `/health` 返回 200，已停止测试服务。跨隔离命令的健康探测未连接成功。本机外部客户端连通性未经验证。

## 尚未验收

本阶段验证了 256K、全历史、零应用层 KV 归档写入和合成长代码上的微批对照。尚未完成 256K 同配置原版配对基线、全部刷新周期的整模矩阵、等效原版 HKV、多轮命中率、多跳、实际跨文件任务、工具调用、PCIe 实测和系统分页计数。没有启用 512K、1M 或 SSD。未实现 GPU 常驻冷热页置换、独立 pinned 双缓冲传输、跨请求归档、Tomography 自动预算及多查询独立候选并集。默认方案优先完整历史，长上下文 Decode 仍受传输和注意力扫描限制。
