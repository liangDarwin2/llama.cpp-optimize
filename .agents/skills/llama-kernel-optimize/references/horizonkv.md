# HorizonKV-Lite · 256K RAM-only

适用于本项目的 Inkling 2 Mini、单序列、单张 CUDA 卡。迁移到新模型时，重新测量注意力类型、KV 字节数、逻辑层访问顺序和可用显存。先确认模型和工程路径已经授权。使用程序生成的 token、代码和计时量即可验证，不读取真实会话。

## 判断瓶颈

1. 从 GGUF 和 `src/models/inkling2-loop.cpp` 交叉核对物理层与缓存槽。此模型的物理层 6–17 执行三次，权重共享，KV 和卷积状态独立。全局槽按执行顺序为 5、11、17、29、35、41、47、23。选取前 N 个 RAM 槽时按槽号排序，所以四槽是 5、11、17、23。其余 40 槽继续用 1024 窗口 SWA。该模型使用相对位置、位置缩放和动态 sink。不要给它添加 RoPE。
2. 用 `每位置字节 = KV头数 × 每头维度 / 块长 × (K块字节 + V块字节)` 估算整对 K/V。8 头 × 128 维，Q4_0 的块长 32、块大小 18 B，得到每位置 1152 B，262144 位置共 288 MiB/槽。8 槽合计 2304 MiB。Q8_0 每槽 544 MiB，须重新算预算。分开记录权重、全局 KV、SWA、计算缓冲及运行时余量。
3. 若全历史单步受主机读取限制，先比较增加显存常驻 KV 和减少 GPU 专家权重的净成本。检查各层访问次数和传输量，保留全部专家路由。四个主机槽变成一个，末端每步理论 KV 上传从 1152 降为 288 MiB。另测实际传输和端到端延迟。不要把估算当作 PCIe 计数器。
4. 若 Prefill 受重复搬运和图执行开销影响，固定专家、KV、逻辑批和注意力，将每批的两个物理微批合成一个。检查计算缓冲和 SWA 环扩大后的余量。大批可能切换 CUDA 分派，按当前源码验证 [裁剪融合](inkling.md) 和 [注意力](attention-methods.md) 是否命中。保留逐查询因果约束及绝对位置，单步 Decode 仍走原图。

## 选择本机配置

以下为 Windows、RTX 5060 8 GiB、16 GiB RAM、Mini AD IQ2_XXS 的实验配置。脚本在 `experiments/engine/scripts/hkv-lite-256k.ps1`，配套构建位于 `experiments/build-puli-sm120/bin`。以下三组均为全历史、K/V Q4_0、Flash Attention、单序列、逻辑批 2048。

| Layout | RAM 槽数 | GPU 专家物理层 | 微批 | 使用场景 |
|---|---:|---|---:|---|
| Original | 4 | 6–14 | 1024 | 脚本默认，复现旧布局 |
| FastDecode | 1 | 6–12 | 1024 | 兼顾长上下文生成与显存余量 |
| FastPrefill | 1 | 6–12 | 2048 或 1024 | 尽量降低长输入耗时，核对启动时实际选择 |

- `src/llama-kv-cache.cpp` 为全局槽建立固定池。后两种方案只接受 `full`，用 320 MiB 锁页上限容纳 288 MiB KV。查看实际 CUDA_Host 分配。锁页池直接承载原张量，避免再建一份拷贝。用 `test-cuda-host-buffer.exe hkv-copy` 比较普通和锁页上传并校验字节。
- 2048 微批使计算缓冲从约 529 增至 879 MiB，SWA 从 90 增至 135 MiB。FastPrefill 启动前要求能确认单卡空闲至少 7168 MiB，否则提示并使用 FastDecode 微批。这个门槛只针对本机测得的分配量，不能保证运行期间永远有余量。内存压力或吞吐剧烈波动时优先退回 1024，复核 Windows 可用物理内存和提交余量。保持启动建池与运行时内存保护，不修改页面文件。
- 保持 `--hkv-mode ram-only`、`--cache-ram 0` 和单槽前缀复用，不额外落盘、复制 KV 或开启整份快照。模型、量化、位置和完整因果前缀均兼容才能复用。应用层 KV 归档写入 0 B 不代表设备总写入或系统分页为零。

## 复现和验收

在工作区根目录运行。先把 `$Model` 设为用户授权的本机 GGUF 路径。每次只运行一组，先结束自己的前台测试服务。

```powershell
$Run = '.\experiments\engine\scripts\hkv-lite-256k.ps1'
& $Run -Model $Model -Action Check
& $Run -Model $Model -Layout FastPrefill -Action Plan
& $Run -Model $Model -Layout FastDecode -Action Bench
& $Run -Model $Model -Layout FastPrefill -Action Bench
& $Run -Model $Model -Action ComparePrefill
& $Run -Model $Model -Action Compare256K
& $Run -Model $Model -Layout FastPrefill -Action Server
```

- `Plan` 不加载模型。确认实际微批后再解释速度。Bench 运行 262016 个合成输入和 128 次单步解码，最终绝对位置 262143。用 `LLAMA_HKV_METER` 分别读两段的区间、均速、累计用时和尾延迟。混合 t/s、短上下文生成、真实 TTFT 各自单列。用户要求实时反馈时，报告当前位置和 Prefill、Decode 两项，尚未开始的阶段注明基线。服务用 `LLAMA_HKV_RATES=1`，第一枚采样来自 Prefill。
- `Compare` 隔离专家与 KV 布局、锁页效果。`ComparePrefill` 对照 1024/2048 微批，扰动未来 token 并比较更早的全词表输出。`Compare256K` 用 260096 个合成输入、255 步已知后续 token 比较 256 行 logits 的条件 PPL、平均 KL、Top-1 一致率和三个深度的目标排名。两种配对测试固定微批，不走启动器自动降档。先确认余量。单次教师强制测试无法证明自由生成或 Agent 能力不变。

## 本机历史基线

单次 Bench 的 Prefill / Decode 均速以 tok/s 计。Original 为 420.69 / 5.79，FastDecode 为 401.75 / 13.08，FastPrefill 的 2048 微批为 502.79 / 12.98。后两组的 Prefill 耗时分别为 652.18 和 521.13 秒，Decode P95 分别为 77.26 和 78.44 ms。先检查实际布局、微批、可用显存与负载，再比较新结果。复测细节见工程的 `experiments/engine/REPORT.md` 和 `experiments/engine/tests/hkv-256k-*.csv`。

在另一组 260096 个合成代码输入的配对测试中，1024 和 2048 微批分别测得 388.82 / 12.78 与 507.00 / 12.93 tok/s。两组在 10%、50%、90% 深度均将目标数字排在首位。条件 PPL 由 2.193505 变为 2.175655，Top-1 一致 247/256，平均 KL 为 0.01310946 nat。相同的全历史与量化策略仍可能得到不同的下一 token，复测时要同时报告分布和任务正确率。

## 实验性索引的边界

仅在任务明确要求近似召回时，另测 `src/hkv-lite.h`。64 token 一页，每 16 页一个 Super-Box。各 KV 头独立按实际解量化的 min/max 估算点积上界，与中点通道合并，复查仍有竞争力的组，再用量化 Key 重排。上界只覆盖当前存储精度。`scan` 穷举页得分后仍限 16 页。固定候选、按首个查询选页的 `chunk` 都是近似方案。固定 1/8/16/32 和自适应刷新需验证实际刷新次数。前缀截断、状态恢复、位置移动必须失效，不能混用不同循环、头或序列的历史。

完整路径使用原生 CUDA banded Flash Attention，保留动态 sink 和因果遮罩。若改成分层归一化，按 [分组注意力](attention-methods.md) 合并局部最大值、指数和与加权输出，同一位置和 sink 只计一次。
