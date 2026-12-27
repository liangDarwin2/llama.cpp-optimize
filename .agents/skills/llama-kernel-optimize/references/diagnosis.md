# 从陌生模型定位到一处可改的代码

## 1. 把模型结构翻译成算子

选择一次完整的合成预填充和稳定生成阶段的若干步。若目标是批处理，另测实际并发与微批。不要以模型总参数量替代实际每步执行量。先画出以下边界，再决定在哪一层改。

| 计算阶段 | 常见符号或搜索词 | 确认问题 |
|---|---|---|
| 构图 | Linear、MatMul、MUL_MAT、FFN、GLU | 权重共享吗，gate 和 up 各是谁，是否已经融合 |
| 专家 | topk、gather、scatter、MUL_MAT_ID、grouped GEMM | 一次有几个 token，按槽还是按专家组织，路由权重何时相乘 |
| 归一化和注意力 | norm、scale、scaled dot product、attention | 归一化公式、轴、掩码、偏置、头分组与输出布局 |
| 设备与分派 | supports_op、dispatch、kernel selection、fallback | 哪个设备认领，输入是否先转换，是否因形状走慢路径 |
| 执行 | vec_dot、gemv、gemm、tile、reduce、copy、wait | 内层真实工作量、启动次数、等待与工作区 |

在 llama.cpp 项目里，历史路径从 `experiments/engine` 下的 `src/models/` 追到 `ggml/src/ggml-cpu/` 或 `ggml/src/ggml-cuda/`。其他框架从实际模块、编译后的图或后端分派表追踪。若执行器只有闭源库接口，能改的通常是输入形状、合法融合、库调用与算子选择。没有内核源码时别承诺重写了库内部。

## 2. 计量哪些量

建议给授权的合成测试加仅统计数字的计数器。按 `阶段、设备、算子、权重类型、激活类型、形状、步长类别、实现名` 聚合。拆分层名只在需要定位放置或重复层时做。不要记录输入内容或完整张量。

```text
stage,op,backend,implementation,K,M,N,calls,convert_us,kernel_us,copy_us,wait_us
decode,linear,cpu,base,4096,11008,1,20,160,4200,0,100
```

这是一条虚构的整步汇总，各时间列已经累计 20 次，不能再乘 20。若采集的是每次时间，则先乘实际次数。分解数据要说明起止点，避免把已经包含内核执行的等待时间再加一次。

- CPU 用单调时钟测一批完整调用。计时线程需要等最后的工作线程完成。先量空计时器和测试框架，再决定重复次数。对比热数据与轮换权重，单个小矩阵反复跑容易高估真实收益。
- GPU 用流内事件测指定区间，预热后成批提交。主机钟单独量从输入就绪到输出可用的时间。跨流场景在实际依赖汇合点结束。CPU 提交时长不能充当 GPU 执行时长。
- 分开测编译、首次图捕获、反复重放与稳定执行。给分派入口统计 `eligible、selected、completed、fallback_reason`，图重放另计。断言“成功走快路径”应有执行证据。
- 预填充按实际处理的有效输入数，生成按完成的有效输出数。采样逻辑会改变后续路由时用相同合成 token 序列对照。输入长度固定，另统计实际处理的列数分布和尾批。

## 3. 从数字选第一项实验

先求目标算子在串行关键路径上的占比 f。设局部加速倍数 s，新增不可重叠成本为 Δ，原步长为 T。假定其余计算不变，预估 `T_new = T × (1−f+f/s) + Δ`。在多个设备并行时，对重叠区按最长分支和汇合等待重算。

**算例**。每步 20 ms，目标累计 6 ms，指望快 1.5 倍，增加 0.3 ms 转换。新步长约 `20−6+6/1.5+0.3=18.3 ms`。单流吞吐从 50 约到 54.64 token/s。另一个内核即便加速十倍但只占 0.2 ms，最多仅省 0.18 ms。先做第一项。若那 6 ms 整段藏在 GPU 的另一分支之下，先测能否缩短汇合点。

| 迹象 | 一次只改一个因素 | 不能直接推出的结论 |
|---|---|---|
| N=1 时线程增加后很快饱和 | 固定矩阵，改线程数与行块，测轮换数据 | 只凭 CPU 利用率不能认定带宽饱和 |
| 解码耗时随 K 成阶梯变化 | 在合法块边界两侧测相邻 K，统计无效 lane | 最小 K 不一定最快 |
| 一次很多小算子 | 保持相同输入输出，先只融合单对节点 | launch 数变少不保证整图更快 |
| 单算子变快，整步没变 | 对比命中率、转换、等待、回传和额外工作区 | 不要用更多特化掩盖没有进入候选分支 |
| 专家数量很大，实际选中很少 | 对比构造分组、索引搬运与实际点积 | 总专家数不等于每个 token 的乘法次数 |
| 长输入明显变慢 | 固定 Q 形状，扫 L，分开测打分、归约和输出 | 不能将所有长输入问题都归于同一层 |

估计读取量时，连续整块权重一遍为 `M×(K/B)×S` 字节，B 是每块元素数，S 是实际块字节含元数据。再计变换、中间张量和拷贝。只在 K 整除 B 时用该式。有行填充时区分实际访问与分配跨度。有效字节数除以时间是逻辑吞吐，分层缓存和多次读取会让它不同于外部内存流量。

## 4. 将实验接入新后端

```text
dispatch(op, inputs, output, context):
    if reference_mode or experiment_disabled:
        return base(op, original_inputs)
    if not supported_math_or_device(op, context):
        return base(op, original_inputs)
    if not supported_shape_layout_alignment_aliasing(inputs, output):
        return base(op, original_inputs)
    plan = choose_measured_variant(actual_shape, device, available_workspace)
    if no_plan or workspace_unavailable:
        return base(op, original_inputs)
    prepare_inputs_using(plan.layout)
    submit_and_validate(plan)
    publish_output_after_required_dependency()
```

能力声明与实际发射共用守卫，防止先选专用布局再发现内核拒绝。回退要从原始输入或匹配布局重新准备。提交前失败通常能直接回退，异步任务已经提交或部分写入后，要先处理在途写入、失败状态与原输入是否仍可读。不能在同一缓冲上与失败任务并发重算。

### 交给另一位实现者的信息

写明函数入口和可修改范围、基准版本、工作区来源与上界、每个线程读写范围、屏障位置、引用计数或生命周期、合法回退条件。一个假设配一个可关的分支。先在隔离测试构建验证，再按用户授权范围处理正式环境。看不到某个必要条件时缩小支持范围，不要假定所有张量连续。
