# 跨模型推理算子优化手册

单文件版，适用于能阅读普通文本的助手。各节只依赖本文内容。无需访问原项目或内部会话。使用时先读第一节，选择一项计算，查第二节的固定例子和对应方法，最后按第九节验收。六篇历史模型案例在完整技能包中，复现下面的通用方法无需这些附件。

如果上下文较短，每次只提供第一节、一个相关样例、对应方法和验收要求。附录程序可交给具备 Python 执行能力的环境。

1. [新模型的推理算子优化](#start)
2. [六组合成对照与完整演练](#examples)
3. [热点定位与分派](#diagnosis)
4. [CPU 投影与点积](#cpu)
5. [GPU 分工与分块](#gpu)
6. [MoE 专家乘法](#moe)
7. [图融合与输出投影](#fusion)
8. [分组注意力](#attention)
9. [正确性与性能验收](#verify)
10. [可选的 Python 参考程序](#python)

<a id="start"></a>

## 1. 新模型的推理算子优化

本文所有方法及样例均在本文件内。无需知道原项目、历史会话或特定助手的命令。先运行本文的通用流程，遇到具体问题再读相应方法。历史模型案例只用于对照。

### 1. 先判定需要复现到哪一层

| 目标 | 最少需要什么 | 通过的证据 |
|---|---|---|
| 理解并复现计算 | 本文、方法页、[合成样例](#examples) | 能手算样例，或运行独立参考程序得到规定结果 |
| 在另一种后端重写同类算子 | 目标算子的输入输出约定、实现或扩展接口、编译运行环境 | 与独立参考逐项比较，目标分支及回退分支确实执行 |
| 证明新模型更快 | 实际模型或授权测试版本、目标硬件、原版和候选版、同条件负载 | 同一模型的单核、整图和整模配对测量 |

只有聊天接口时可完成计算推导和测试设计。没有底层执行权限时，明确写出缺少哪一层证据。不得把理论节省、历史数字或参考程序用时填入新模型实测栏。若只需方案，按用户指定范围结束。

### 2. 交给任意助手的起始指令

可将以下文字和本文件一起交给另一模型。只能粘贴文本时，附第一节、对应方法、复现样例和验收要求。不要假设对方有工具或已读其他文件。

> 按这份手册优化我指定模型的推理算子。先从我授权的代码或合成测量中列出实际张量、后端、热点和参考实现。选一个最值得先改的算子，写出原循环、优化循环、节省项、额外成本、进入条件和回退路径。先跑或手算相应的公开合成例，再按目标模型的真实形状重建用例。能改代码时保留原实现，单独切换候选并验证正确性与速度。没有运行条件时给出可执行的复测步骤和未测项。只报告有证据支持的收益。

### 3. 建立目标算子记录

按 [定位与分派](#diagnosis) 找出真正耗时的路径。下表的未知项填“未知”，说明如何获取。无需真实会话、客户端文件、请求正文或私人日志。

| 项目 | 要填写的内容 |
|---|---|
| 目标 | 首次预填充、单步生成、批吞吐或其他阶段，目标负载与不可改变的精度、内存限制 |
| 执行 | 实际构建、设备、指令集、工作线程或设备流、算子符号、上下游节点 |
| 张量 | 逻辑维度、物理步长和单位、数据类型、块长与块字节数、偏移、对齐、广播、别名 |
| 成本 | 每步调用次数、转换、主核、同步、拷贝、关键路径占用、临时区峰值 |
| 参考 | 可独立运行的旧函数或标量定义、允许的数值误差、必须保持的副作用 |

统一记号为 `Y[n,m] = Σ_k X[n,k] × W[m,k]`。K 是归约宽度，M 是输出行数，N 是本次实际输入列数。常规行主序显示 `X[N,K]、W[M,K]、Y[N,M]`，GGML 的 `ne[0]` 在前，对应 `[K,N]、[K,M]、[M,N]`。先核对真实逻辑轴，不因框架显示顺序不同而转置数据。

### 4. 按现象选择方法

| 实测现象 | 优先做的一个实验 | 详细步骤 |
|---|---|---|
| 不确定走哪个后端，或改完速度不变 | 对一个实际形状统计分派、调用与端到端时间 | [定位、成本估算与回退](#diagnosis) |
| CPU 单列点积慢，激活反复加载，整数缩放很多 | 两行共享激活，或拆开长累加链，分别测 | [CPU 行列复用与 SIMD](#cpu) |
| GPU 小批量空闲多，大批量出现转换开销 | 计算每行工作单元与尾部，比较直接读和共享分块 | [GPU 分工与矩阵分块](#gpu) |
| 单 token 专家层仍花时间分组和搬运 | 保持点积不变，先用路由槽直接分派 | [MoE 专家调度](#moe) |
| 同一输入被量化两次，或小算子之间反复落地 | 共享一次转换，或让同一工作组完成生产和消费 | [图融合与异构投影](#fusion) |
| 大输出层拖慢逐字生成 | 测两侧速度和固定开销，按完整输出行切分 | [图融合与异构投影](#fusion) |
| 多个查询头重复读取同一输入，长序列线程不足 | 按共享头组复用，按序列分片，合并局部 softmax | [分组注意力](#attention) |

若目标模型没有对应结构，跳过该方法。遇到新算子也沿用“写清数学定义 → 找重复工作 → 改循环或数据流 → 限定适用范围 → 做对照”的步骤。不要照抄案例中的型号、维度、开关或阈值。

### 5. 实施和验收

1. 从 [跨模型复现指南](#examples) 选最小例子。可使用 `python scripts/check_ops.py --self-test`。没有 Python 也能用文中的输入和预期输出。
2. 将同一例子换成目标形状，至少保留快路径、边缘形状和合法回退各一例。对照测试要使用独立实现。先证明数值，再比较性能。
3. 根据 [验收流程](#verify) 做单因素 A/B。记录未通过和未测项。无稳定收益时缩小分派范围或撤回。
4. 交付一份其他人能重跑的记录，包含代码差异、环境、实际命令、输入生成方法、原始标量、容差、进入与回退次数、结论和复原方法。不要提供未经授权的数据。

<a id="examples"></a>

## 2. 六组合成对照与完整演练

### 1. 怎样让两位实现者得到可比较的结果

只需要这份文字就能复现下列小算例。所有下标从 0 起，矩阵按行列出，输入与期望输出是普通数字数组。默认不加偏置，不做额外归一化。若框架使用另一种布局，先转成这里的逻辑顺序再比较。测试数值很小，目的是暴露错误。它们不能代表设备吞吐。

将附录程序保存为 scripts/check_ops.py，在它的上一级项目目录使用 Python 3.8 或以上版本可直接运行 [参考脚本](#python)。只用标准库，不访问模型、网络、配置或运行中的服务。

```shell
python scripts/check_ops.py --self-test
python scripts/check_ops.py --case gqa
echo "[[-1,1,-1],[4,1,1]]" | python scripts/check_ops.py --check linear
```

第一条用固定期望值分别比对朴素实现与改写后的循环，额外跑 24 组分片、掩码和尺度组合。第二条输出指定样例的 JSON 输入与期望结果。第三条示范如何传入候选结果。实际接入时把示例数组换成目标实现真实返回的数组。`--check` 要求形状相同、元素有限且 `|误差|≤1e−6+1e−6×|参考|`，错误时退出码为 1 并指示首个不符的位置。该阈值仅适用于本文六个小例子。

**没有脚本运行能力时**，使用下列手算结果，先给出自己计算的中间值和数组，再比对。只核对纸面推导就标为“手算对照”，不能称为编译、运行或性能验证。另一模型能运行 Python 但没有目标设备时，报告“参考算法已运行，目标内核未测”。

### 2. 六组可手算的输入和输出

#### linear · 行列复用、尾行和输出拆分

```text
X = [[1,2,-1],[0,1,2]]
W = [[1,0,2],[-1,1,0],[2,-1,1]]
Y[n,m] = dot(X[n], W[m])
Y = [[-1,1,-1],[4,1,1]]
```

先逐项点积，再把 W 按 1 行与 2 行分开计算。第一组得到 `[[-1],[4]]`，第二组得到 `[[1,-1],[1,1]]`。每个 n 分别拼接。若按两个缓冲整体顺序拼接再 reshape，第一列之后就会错位。

#### affine · 整数点积和零点补偿

```text
u=[1,4,3,6]   zw=3   sw=0.5
v=[2,1,5,0]   zx=2   sx=0.25
w_i=sw*(u_i-zw)   x_i=sx*(v_i-zx)
```

原始整数点积 21，sum(u)=14，sum(v)=8。修正后 `21−3×8−2×14+4×3×2=−7`。乘两个尺度，结果数组 `[-0.875]`。另用直接展开的 w 和 x 对照。换成分组尺度时逐组执行这个公式，不能把不同组的尺度移到总和之外。

#### moe · 重复专家、独立激活、空槽、还原顺序

```text
W0=[[1,0],[0,1]]  W1=[[2,0],[0,2]]  W2=[[1,1],[1,-1]]
ids=[2,0,2,-1]
X=[[1,2],[3,4],[-1,2],[9,9]]
gate=[0.25,0.25,0.5,0]
```

每槽 r 使用 `X[r]` 和对应专家。此例约定 −1 槽清零。槽 0 和 2 用同一专家，却给出不同结果。检查输出时把四个槽和末尾加权和作为五行返回。

```text
[[3,-1],[3,4],[1,-3],[0,0],[2,-0.75]]
```

如果实际内核只给每槽结果，在测试适配层用同样 gate 计算末行。原模型采用另一种空槽或归约规则时按原语义补自己的测试。

#### ffn · 共享输入与门控顺序

```text
x=[1,2]
Wg=[[2,-1],[1,0],[-1,0]]
Wu=[[-1,0],[0,1],[1,1]]
g=[0,1,-1]    u=[-1,2,3]
y=SiLU(g)*u
y=[0,1.4621171572600098,-0.8068242641099853]
```

只对 g 应用 `z/(1+exp(−z))`。先分别输出两个投影，再改成同一行内完成。交换节点出现顺序而保持 g 与 u 的角色，结果应不变。若目标使用 GELU 或其他门控，请另写对应参考，不能将本例输出作为目标期望。

#### clip · 行归约加缩放

```text
threshold=8
X=[[0,0],[3,4],[0,8],[6,8],[-6,8]]
Y=[[0,0],[3,4],[0,8],[4.8,6.4],[-4.8,6.4]]
```

逐行计算 `8*x/max(||x||₂,8)`。前三行不变，后两行乘 0.8。改变阈值和乘数使二者不同时，检验仅支持相等条件的融合是否拒绝。

#### gqa · 头映射与局部 softmax 合并

单个查询位置，四个标量查询头，两个共享头，每个值向量有两项。查询头 h 使用 `floor(h/2)` 组。第 i 项分数为 `q[h]×k[group,i]×ln(2)`。有效掩码为 0 时直接排除。全遮挡约定返回零向量。

```text
q = [1,-1,1,0]
k = [[0,1,2],[1,0,-1]]
v = [[[1,0],[0,2],[3,1]], [[2,2],[4,0],[0,8]]]
valid = [[1,1,1],[1,0,1],[0,1,1],[1,1,1]]
```

头 0 的未归一化权重比为 1∶2∶4，结果为 `[13/7,8/7]`。头 1 的有效权重比为 4∶0∶1。头 2 是 0∶2∶1。头 3 是 1∶1∶1。完整结果为

```text
[[1.8571428571428572,1.1428571428571428],[1.4,0.2],
 [2.6666666666666665,2.6666666666666665],[2,3.3333333333333335]]
```

先按所有位置一次求和，再按第一行与后两行分片。只平均两个局部结果会失败。按 [分片归约方法](#attention) 同时合并峰值、分母与向量。再测切成比位置数更多的片。

### 3. 把小样例扩到陌生模型

小例子通常不满足专用内核的真实守卫。不要为了命中人为放宽生产条件。先在独立测试中验证算法，再按下列方式构造与真实模型一致的输入。

1. 从计算图取实际 K/M/N、类型、步长、设备、头映射和调用条件。先写一个计算该形状的小测试驱动。若原模型过大，先缩小行数做调试，最后必须恢复原形状验证分派。
2. 用统一整数规则生成可复现的非对称输入。示例对二维矩阵令 `v(i,j,s)=(((17*i+31*j+13*s) mod 29)−14)/16`。取非负整数 i、j，X 用 s=1，W 用 s=2，不同专家用 s=3+e。按逻辑坐标填充再映射至物理布局。该简单周期序列只用于调试，另加随机、多尺度、末尾尖峰与极值测试。
3. 使用目标格式原有转换函数生成合法输入。输入格式受限时在合法元素范围内填充。若两实现对激活都做量化，先给它们相同的已转换激活测核心算术，再分别包含转换测整个算子。
4. 设候选行块 R、列块 C。测 `R−1,R,R+1` 与 `C−1,C,C+1` 中的正值。若 K 只能按块长 B 变化，取最邻近的合法 K 和相邻两侧的块数。不能把非法形状返回错误当作快路径回退成功。
5. 保留一个真实可命中形状和只改一项的合法回退形状。记录候选命中次数、拒绝原因、参考实现实际调用点和最差偏差的逻辑坐标。最后按 [验收页](#verify) 做测时。

### 4. 完整演练示例

**假设任务**。新模型某个 CPU 层实际给出 `K=3072、M=4099、N∈{1,5,64}`，量化块长 32。它未出现在历史案例里。以下是实验设计，没有实测速度。

1. **检查分派**。按 N 单独记录进入逐行 GEMV 还是 tiled GEMM，并统计输入转换是否已经在行循环外。如果已共享，不重复改这一项。
2. **提出两个候选**。N=1 试 R=2 的行复用。N=5 试 C=4 的列复用加一列尾部。N=64 先保留批量库。计算每行 96 块，M 的尾行不能丢。完整循环见 [CPU 方法](#cpu)。
3. **设置基准和反例**。单线程参考用原逐行函数。分别换算子不换布局、换布局含转换、换完整图。把 N 调为 2、3、4、5、6、64，M 调为 4098、4099、4100。确认尾行和尾列只写一次。
4. **验收**。逐项比较输出，检查回退确实进入原实现。再以实际调用频率加权算每步能节省多少。若 N=1 有稳定收益而 N=5 没有，只保留 N=1。没有测试环境就将该建议保留为候选。
5. **交付**。写明原路径、改动、使用条件、完整命令、编译参数、实际形状、测试结果和回退方式。其他实现者据此能在相同条件下重复实验，设备不同则重新测交叉点。

<a id="diagnosis"></a>

## 3. 热点定位与分派

### 1. 把模型结构翻译成算子

选择一次完整的合成预填充和稳定生成阶段的若干步。若目标是批处理，另测实际并发与微批。不要以模型总参数量替代实际每步执行量。先画出以下边界，再决定在哪一层改。

| 计算阶段 | 常见符号或搜索词 | 确认问题 |
|---|---|---|
| 构图 | Linear、MatMul、MUL_MAT、FFN、GLU | 权重共享吗，gate 和 up 各是谁，是否已经融合 |
| 专家 | topk、gather、scatter、MUL_MAT_ID、grouped GEMM | 一次有几个 token，按槽还是按专家组织，路由权重何时相乘 |
| 归一化和注意力 | norm、scale、scaled dot product、attention | 归一化公式、轴、掩码、偏置、头分组与输出布局 |
| 设备与分派 | supports_op、dispatch、kernel selection、fallback | 哪个设备认领，输入是否先转换，是否因形状走慢路径 |
| 执行 | vec_dot、gemv、gemm、tile、reduce、copy、wait | 内层真实工作量、启动次数、等待与工作区 |

在 llama.cpp 项目里，历史路径从 `experiments/engine` 下的 `src/models/` 追到 `ggml/src/ggml-cpu/` 或 `ggml/src/ggml-cuda/`。其他框架从实际模块、编译后的图或后端分派表追踪。若执行器只有闭源库接口，能改的通常是输入形状、合法融合、库调用与算子选择。没有内核源码时别承诺重写了库内部。

### 2. 计量哪些量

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

### 3. 从数字选第一项实验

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

### 4. 将实验接入新后端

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

#### 交给另一位实现者的信息

写明函数入口和可修改范围、基准版本、工作区来源与上界、每个线程读写范围、屏障位置、引用计数或生命周期、合法回退条件。一个假设配一个可关的分支。先在隔离测试构建验证，再按用户授权范围处理正式环境。看不到某个必要条件时缩小支持范围，不要假定所有张量连续。

<a id="cpu"></a>

## 4. CPU 投影与点积

适用于 GEMV、少列矩阵乘、FFN 和大词表投影。先用 [样例 linear](#examples) 核对轴和行列顺序。下面讨论已有数值格式上的计算，保持原有输入输出精度。

### 1. 从循环嵌套推导复用方向

基准是每对 (n,m) 调用一次长度 K 的点积。若每次都单独做激活转换、权重解码、分块尺度乘法，前三项可能在高层循环里反复发生。先标注数据只依赖哪些下标。

| 数据或操作 | 依赖 | 可以移到哪里 | 前提 |
|---|---|---|---|
| 输入转换或量化 | n、K 块 | 输出行循环外 | 所有使用者要求完全相同的尺度、块长、舍入和格式 |
| 权重解包和子尺度 | m、K 块 | 输入列循环外 | 多列用同一权重，解包结果能留在寄存器或局部块内 |
| 激活块及其部分和 | n、K 块 | 相邻行共用 | 行边界、激活尺度与偏移约定相同 |
| bias | m 或广播维 | 一次完整归约结束后 | bias 在原图位置不能跨过非线性或重复添加 |
| 水平归约 | n、m | 内层向量循环末端 | 部分和不会溢出，允许该归约次序 |

#### 选择行块 R、列块 C 和累加链 U

- N=1。固定 C=1，先比较 R=1、2、4。每加载一块激活与 R 行相乘，分别使用各行尺度。若时间被权重读取占满，增大 R 的收益可能很小。
- N 较小。比较 C=1、2、4、8，先从单行多列开始。每个权重块解开后立即消费 C 列。不同列激活的尺度、部分和分别保存。相同列独立结果正确后再比较多列结果。
- 串行依赖长。先在 R=C=1 测 U=1、2、4。将第 b 块累加到 `b mod U` 对应链。保留偏移和乘积项的正确组合。若原实现要求逐位相同，应按原有归约树组织，或关闭会改变求和次序的路径。
- N 足够大。与已有批量库或 tiled 内核一起比。新路径只接管稳定获益区间。不同 CPU ISA、权重类型与步长各自确定交叉点。

**资源预算**。独立向量累加器至少约 `R×C×U` 个，另有激活、权重、尺度、索引、符号和临时寄存器。R=2、C=4、U=2 就有 16 个累加器，若目标只提供 16 个相应向量寄存器，几乎必然需要缩小组合或分阶段算。检查编译结果中循环内的栈加载和写回，再判定是否保留。

### 2. 一个可移植的微内核骨架

```text
A = convert_once_if_needed(X)
for m0 in 0..M step R:
    for n0 in 0..N step C:
        r = min(R, M-m0)
        c = min(C, N-n0)
        sums[r,c,U] = 0
        for b in valid_blocks(K):
            a[0:c] = load_activation_block(A, n0, c, b)
            for i in 0..r-1:
                w = load_and_decode_block(W, m0+i, b)
                for j in 0..c-1:
                    sums[i,j,b mod U] += full_block_contribution(w, a[j])
        for i,j in valid_output_pairs:
            Y[n0+j,m0+i] = reduce_in_defined_order(sums[i,j,:])
```

这里 `full_block_contribution` 包括此块所有修正与尺度。若希望跨块累计整数，先证明尺度与零点一致，或推迟到按相同尺度分组后再求和。最后不足 R 或 C 的块用标量尾部、更小内核或合法掩码，不能靠读下一个张量填满向量。

**合成推导演示**。K=3072、M=4099、N=5、块长 32。每行 96 块，R=2、C=4、U=2。完整行对 2049 组，尾行 1。输入列分成 4+1。若基准每对输出都解包，逻辑权重解码次数为 `4099×5×96=1,967,520`。改后为 `4099×2×96=787,008`，逻辑激活加载次数为 `2050×5×96=984,000`。这是循环层面的上限估算。若实际基准已经复用，按真实基准重算。

### 3. 先证明整数数学，再替换指令

设一个合法子组中 `w=sw×(u−zw)`、`x=sx×(v−zx)`。该组贡献为

```text
sw*sx*(sum(u*v) - zw*sum(v) - zx*sum(u) + count*zw*zx)
```

如果使用 `w=sw*u+mw` 且激活为 `sx*v`，则附加项为 `mw*sx*sum(v)`。若激活元数据已经存了 `sx*sum(v)`，不能再乘一次 sx。实际格式可能把 min 存为正数再相减，依据参考函数确定符号。

1. 写一组标量参考，逐子组输出点积、零点修正与最终尺度。用全正激活和偏移非零的权重，避免抵消掩盖缺项。
2. 明确指令对两个操作数的有符号性、位宽、是否饱和以及每 lane 归约项数。把带符号激活平移为 `a+128` 后，必须减 `128×sum(w)`。若权重已单独加偏移，回到上式检查交叉项。
3. 对有饱和的 int16 成对乘加，估 `2×max_abs(u)×max_abs(v)`。例如 255 与 64 的上界为 32640，255 与 127 可到 64770。后者要换扩大位宽的指令序列或拆分，尾部转成 int32 不能修复此前的饱和。负数最小值取反也要单独验证。
4. 对 int32 累加按每 lane 实际项数、最大整数乘积和中间尺度算上界。必要时中途扩位或分阶段转浮点。把 min 项、偏移项与主项分别做范围分析。
5. 尺度预乘只能在不会溢出、不会串到相邻字节且子组共享尺度时使用。把预乘移到 C 列外，再与原模板在相同输入上比较。浮点重排导致差异时先按容差验收，再判断性能。

### 4. 线程调度和临时区

- **均匀核心、均匀任务**。以完整行块为分配单位。令 `P=ceil(M/R)`，线程 t 处理 `floor(P*t/T),floor(P*(t+1)/T))` 的行块。最后一块裁剪到 M。总块少于线程数也要参与必要屏障。
- **异构核心或成本不均**。每线程先处理自己的首块，后续用原子游标领取多块。量化共享输入并初始化游标后再同步。按每线程结束时间试验领取粒度，过小争用，过大拖尾。不要让每个标量乘积都触发原子操作。
- **工作区**。按实际转换后每列大小、对齐和线程私有数据计算。共享激活读多写一次，避免多个线程反复量化同一列。每个线程写独立输出区域。小输出让相邻线程频繁写同一缓存行时改分区。
- **决定保留哪条变体**。先比较基础版、仅复用、仅多链、两者同时，再扫线程数。测 R、C、U 的边界前后各一例和轮换权重。若大矩阵明显回退，只保留小 N 路径。

原项目可对照 [GPT-OSS 的两行、Muse 的四列、Puli 的四条累加链 和 GLM 的子尺度处理。这些数字是各自的候选值，不作为其他设备的默认值。

<a id="gpu"></a>

## 5. GPU 分工与分块

先复现 [linear 和分行样例](#examples)。确认目标设备子组宽度 W、每块线程与共享存储上限、矩阵指令支持的输入类型和对齐。以下用 CUDA 的 warp、CTA、shared memory 表述。同类后端应按自身子组、工作组、局部存储和同步语义重算。W=32 只是算例。

### 1. 判断瓶颈在单列还是多列

按实际 N 分组，先测原分派、现有库和候选。不要用模型全局 batch 代替本次矩阵的 N。

| 条件 | 第一个候选 | 为什么 | 最容易遗漏的成本 |
|---|---|---|---|
| N=1，权重压缩，M 足够大 | 每个子组做一行或几行，直接从压缩权重累加 | 避免展开整矩阵后再读 | 解包指令、极少有效 lane、额外归约 |
| N 很小，激活列共享权重 | 每个权重片计算 C 列 | 一次解码对应多列输出 | 寄存器增加，列尾不足 |
| N 较大，支持矩阵指令 | 协作解包权重到共享区，用多个 warp 处理不同列 | CTA 内复用同一权重片 | 激活转换、padding、屏障、占用降低 |
| M 很小，K 很大 | 比较单行多 warp 与跨 CTA 分 K | 增加可并行工作 | 局部结果暂存和二次归约 |

#### 从 K 推导候选分工

设每个 lane 负责一个逻辑工作单元，单元覆盖 B 个标量。整块格式先检查 `K%B==0`。每行 U=K/B 个工作单元。若每行独占一个 warp 并循环处理，理论有效比例 `U/(ceil(U/W)×W)`。这只衡量尾轮浪费，不等同于实际设备利用率。

**新形状示例**。K=6144、B=128、W=32，则 U=48。一行两轮，有效比例 75%。最少可以将 `W/gcd(U,W)=2` 行凑成 96 项，交给三个 warp。线程编号 t 对应 `row=t//48`、`unit=t%48`。两个结果各自需要跨 warp 合并。若增加的中间存储和同步抵消了尾轮节省，就保留原分派。

- 可把每个 lane 的局部积写入 `partial[row,unit]`，同步后由一个 warp 读取一行，lane l 负责 `l,l+W,...`。用原要求的顺序归约并只写一次结果。
- 若最小整数铺满方案超出设备资源，缩小行组，允许尾部掩码，或改让一个 lane 处理半个块。别为了铺满而启动超大 CTA。
- 对少量热点宽度可专门实例化。支持条件包括逻辑宽度、实际跨度、指针对齐、融合的 bias/gate 类型和目标架构，不能只看 K。
- 若使用异步拷贝，先提交权重拷贝，同时准备互不依赖的激活，再等待拷贝完成并让所有读者同步。复用缓冲前还需确保上一轮读取已经结束。没有相应硬件能力就使用普通加载或老内核。

### 2. 多列走共享分块

定义 CTA 覆盖 `BM×BN` 输出，每轮推进 BK。单个 warp 或线程组负责其中一个子片。让 A 的输出行片与 B 的输入列片从各自真实步长读入，避免为了写出方便而悄悄交换转置。

```text
for each CTA output tile:
    initialize accumulators once
    for k0 in 0..K step BK:
        cooperative_load_or_decode_weight_tile()
        load_or_stage_activation_tile()
        synchronize_before_consumption()
        for each instruction-sized K fragment:
            accumulate_valid_fragments()
        synchronize_before_reusing_storage()
    write_only_valid_output_rows_and_columns()
```

1. 在寄存器或共享区现场解包。权重已用于多个 token 时才可能摊平展开成本。全量临时矩阵会同时增加显存峰值和写后再读。
2. 先按计算指令所需的片尺寸、权重块边界、向量加载对齐选 BK。量化块边界必须可精确处理。BK 不整除时，按原数学语义补零或显式处理尾部，不能把“原始字节为零”当作“反量化为零”。
3. 依照设备能力与精度要求选乘积和累加类型。例如输入 half、累加 FP32 需要证明允许这次舍入。原本要求 FP32 乘法时，不能仅为速度降低乘积精度。
4. 估计每 CTA 共享存储。若权重与激活都存入共享区，单缓冲约为 `BM×(BK+padW)×bytesW + BN×(BK+padX)×bytesX`，另计归约和对齐。只将实际双缓冲的部分加倍。若激活直接从全局加载，则去掉第二项。
5. 示例 BM=32、BN=64、BK=128、padW=8、padX=0、两侧均为 2 B，单缓冲为 `8704+16384=25088 B`。双缓冲两侧要 50176 B，另有临时区。若超过单 CTA 限额，先减 BN、取消双缓冲或仅暂存权重。即便放得下，也要核对活跃线程块、寄存器和 spill。
6. 只读 padding 需证明已初始化。末尾片可借用生命周期已经结束的共享空间暂存完整片，再按实际边界逐项写出。不能让一部分线程提前返回而剩余线程仍执行工作组屏障。

### 3. 选择交叉点，防止错误回退

- 固定 M 和 K，先粗扫 N=1、2、4、8、16、32 直至实际微批。若候选在 8 和 16 之间反转，补测 9 至 15 和生产形状。小于噪声的差异保留原实现。为每个数据类型与架构记录独立交叉点。
- 同时比较 `T转换+T主核+T收尾` 与原路径。同一布局可以跨多个消费者复用时只计一次，但要证明无额外复制和同步。
- 分别测 M=BM−1、BM、BM+1，N=BN−1、BN、BN+1，K 取合法块边界和候选分工变化点。增加不对齐切片、首地址对齐但行步长不对齐、最后一个有效元素非零的情况。
- 候选准备了特殊激活布局时，要么在准备之前完成所有守卫，要么回退时从原始输入重新转换。不能让普通内核直接读专用排列。
- 验证跨 CTA 分 K 的部分和只在最终归约后加一次 bias、非线性或残差。需要可重复结果时，采用固定归约次序，并对照原有精度约定。

原项目对照 Bonsai 的非整 warp 宽度 和 Puli 的矩阵分块。基础核已有时优先复用，独立验证新增调度是否有净收益。

<a id="moe"></a>

## 6. MoE 专家乘法

### 1. 先还原目标算子的真实语义

使用 E 表示可选专家数，R 表示每个 token 的路由槽数，T 表示实际 token 数，A 表示每个 token 的激活列数。令 `ids[t,r]` 为槽 r 选择的专家。先从原实现确认输出是每槽矩阵 `Y[t,r,m]`，还是已经按 gate 权重求和的 `Z[t,m]`。共享专家、无效槽、重复 ID、专家偏置和 gate 的位置都要分别确认。

```text
for each (t,r):
    e = ids[t,r]
    if this is a defined empty slot: apply original empty-slot rule
    else:
        validate 0 <= e < E
        a = activation_index(t,r)
        Y[t,r,:] = W[e] × X[t,a,:]
if reference reduces slots here:
    Z[t,:] = sum_r gate[t,r] * Y[t,r,:]
```

常见 A=1 时所有槽共享激活。A=R 时各槽激活不同，尤其要检查下行投影。其他广播规则按原实现，不能随意套上 `r%A`。若系统已经把 token 排序，要保存反向位置映射。原来要输出所有槽时，不能提前约掉 R 这一维。

### 2. 按实际负载选直接路由或专家分组

有效路由条数为 P，专家 e 被选中 `n_e` 次。总计算约 `2×P×M×K` 浮点等效运算，不含额外激活与路由。对每个微批统计 P、活跃专家数、`max(n_e)`、每专家列数分布，再比较以下方法。

| 情况 | 候选 | 需要复测 |
|---|---|---|
| T=1、R 小、每槽只有一列 | 查一次 ids，直接按槽和行块算 | 省去分组后，线程空闲与激活量化占比 |
| T 小但热点专家重复 | 仅将重复访问聚成小列块 | 减少权重解包能否覆盖打包和散写 |
| T 较大、每个活跃专家有多列 | 计数、前缀和、紧凑收集、分组 GEMM、恢复顺序 | 索引构造和搬运占比，热点专家拖尾 |
| 少数专家高度集中 | 热专家用批量，冷专家保留直接路径 | 两条路径是否重复计算、漏写、顺序错乱 |

#### 直接路径

1. 激活先按原约定准备好共享或逐槽的转换结果，完成写入后同步。设一个任务计算 H 个输出行。用 `ceil(M/H)` 个行块，按线程静态分配或从任务队列领取。小 R 而 M 大时只按槽分线程会让空闲线程过多。
2. 示例以字节步长表示矩阵地址。权重起点为 `baseW + e*strideExpert + m0*strideRow`。输出起点为 `baseY + t*strideToken + r*strideSlot + m0*strideOutputRow`。对量化矩阵单独核对行步长与小块数。每个槽输出按原位置写回。
3. 令 `end=min(m0+H,M)`。成对内核不能覆盖单个尾行时交回逐行实现。空槽只在原语义规定时清零。重复 ID 如果激活或 gate 不同，仍然要生成各自的输出。
4. 对需要归约槽位的图，优先让一个工作单元拥有某个输出行的全部槽，或先写独立部分和再归约。对共享结果做无同步加法会产生竞争。

#### 分组路径

建立 `count[e]`，对专家计数做排他前缀和得到连续区间，将每个有效 (t,r) 写到唯一位置，连同原 token、路由槽、激活列及 gate 对应关系一起保存。对专家 e 计算 `K×M` 权重和 `n_e` 列激活，再按反向映射散写。按工作量划分热点专家的输出行或列，不能让极大专家独占一个工作任务。给场景相同的原分组实现作对照，避免重新实现已经成熟的路径。

### 3. 用合成例检验，再做消融

[moe 样例](#examples) 中 E=3、R=4、同一专家出现在两个槽且激活不同。要同时比逐槽结果和最终求和。再测 A=1、R=1、R=3/5、连续空槽、相同专家占满、所有专家均匀、T=1 与 2 的分界。无效 ID 采用原错误处理，不将非法编号映射到有效专家。

A 用原调度和原点积。B 只替换调度。C 在 B 的基础上替换行微内核。D 可在原调度下使用同一新点积时再补测。报告每步调度、输入转换、乘法与还原的独立时间，另测整个专家层。若模型的绝大部分专家计算已在 GPU，CPU 的局部收益可能不在关键路径。

参考 GPT-OSS 单 token 快路径、GLM 的专家点积、[CPU 微内核](#cpu)。

<a id="fusion"></a>

## 7. 图融合与输出投影

先列图中的每条输入边、实际读者、最后使用位置和输出别名。按“共享一次转换、让中间量留在局部、利用特殊结构、按独立输出并行”四种机会分别验证。多项一起改之前至少保留可单独关掉各项的测试方式。

### 1. 共享转换，合并双投影和激活

例子：`g=Wg×x`、`u=Wu×x`、`y=act(g)⊙u`。如果两路都在内部转换同一输入，原路径会重复处理 x。先核实权重、量化方式、偏置、激活类型和结果输出形状。相同内存地址不足以证明是同一个逻辑输入，还需形状、步长、偏移、精度和读取时刻一致。

**第一步只共享转换**。检查两路需要的激活类型、块长、比例、舍入、排列和 padding 全部相容。若一支需要另一种排列，只考虑共享相同的前半段。多线程按有效转换块数 B 分配，线程 t 写 `[floor(tB/T),floor((t+1)B/T))`。所需工作区至少是转换后实际字节数，含对齐余量，不够时回退。所有写者完成后才允许读取，分到空范围的线程也参加屏障。

**第二步在同一行片完成投影和非线性**。保证同一个工作单元拥有对应的两路行，且该行的 K 归约已完成。对两个不同输出宽度、存在交错 gate 布局、上游把 gate 和 up 拼在一起的情况，先从原图推导映射。不要按节点出现顺序猜激活的是哪一路。

```text
q = convert_once(x)
publish(q)
for independent tile of output rows:
    g = dot_rows(Wg, q, tile) + original_gate_bias
    u = dot_rows(Wu, q, tile) + original_up_bias
    if another reader needs either tensor: store its original value
    y[tile] = original_activation(g) * u
publish_after_all_tiles_finish()
```

SwiGLU 通常使用 `SiLU(g)=g/(1+exp(−g))`。原实现有截断、偏移、斜率或近似函数时沿用。输入很大时用原版稳定实现。若两条投影分属不同设备，先比较新增传输与省下的转换，不能直接跨后端并成一个内核。

**第三步才考虑消掉中间写回**。还有外部读者、调试输出、原地别名时，仍要保留对应输出或拒绝融合。若 g、u 都不再需要，两路各 M×N 个元素，每元素 s 字节，消除写入和读取的逻辑上限约 `4MNs` 字节。仍写回时只计算真正省掉的访问。对比基准、只共享转换、合并执行但保留写回、完全消去中间值，逐步确认哪一项有效。

### 2. 行归约后紧接逐元素变换

适合范数、缩放、裁剪等短链。先写出完整表达式。`x/max(norm(x),ε)`、`x/sqrt(sum(x²)+ε)` 和 `x/sqrt(mean(x²)+ε)` 是三种不同计算。归一化轴、eps 的位置、缩放和偏移顺序都算语义。

针对 `y=t*x/max(norm(x),t)` 且 `t>0`，每个工作组读一行，将元素留在寄存器，局部累加平方，组内求和，再乘 `t/sqrt(max(sum(x²),t²))`。宽度不足子组时填零参与归约，只写有效元素。宽度大时每线程处理 `lane+j*W`。多子组一行要有部分和、全组同步和结果广播。若寄存器压力导致溢出，可切成两遍读或恢复通用实现。

- 测全零、模长刚低于、等于、高于 t、负元素、只在最后一个 lane 非零、行跨度不等于行宽。算例见 [clip](#examples)。
- 将乘数改为与阈值不同，让原中间量再被另一节点使用。仅实现裁剪特例的快路径此时必须拒绝。
- 估计收益时单独比较小 N 的启动开销和大 N 的中间带宽。循环层按实际执行次数计，图捕获和重放也要分开。

### 3. 结构化变换

若图中出现固定正交变换、置换或逐元素符号调整，先确认语义与精度。普通方阵不能根据宽度猜测为 Hadamard 矩阵。必要时以授权的构图标记、权重性质及基向量对照共同证明。

对符合已知顺序的 2 的幂宽 Hadamard 变换，使用分级蝶形 `(a,b)→(a+b,a−b)`，每级步长倍增。正交归一化因子只应用一次，保留原矩阵存储精度的舍入。若有符号、置换或分组，严格保持其在变换之前或之后的位置。组内用 lane 交换，跨组用共享区和屏障。下一步量化必须在计算完该量化组的全部值和尺度后进行。对照基向量、全一、正负交替和稠密参考。融合单个小变换的收益小于噪声时保持原状。

### 4. 输出层按行拆到两种设备

适用于输出行互相独立、两侧可读取同一输入、结果必须恢复完整顺序的投影。将前 `M−g` 行给 CPU，后 g 行给 GPU。这样避免切 K 带来的跨设备求和。不能在拿到半份词表后提前执行全局 softmax 或全局 top-k。

**估算初始分界**。实测两侧不同工作量的时间，近似为 `Tcpu=c0+c×(M−g)`、`Tgpu=g0+d×g`。g0、d 含实际可重叠的传输成本。不可重叠的公共工作另计。两支相等时

```text
g* = (c0 + c*M - g0) / (c+d)
Tstep ≈ Tserial + max(Tcpu,Tgpu) + Tjoin
```

示例 M=10000、c0=0、c=0.8 μs/行、g0=1000 μs、d=0.2 μs/行，初值 g=7000，理想两支各 2400 μs。若最多放 6000 行，按 128 行对齐可先测 5888，再测相邻可行点。完全 CPU 和完全 GPU 若可行要单独测，端点没有未使用分支的启动成本。非线性明显时直接用实测表选点。

**同步协议**。提交 GPU 后确认提交结果再发布行边界。CPU 只排除已成功提交的后缀。CPU 线程计算前缀，待 GPU 后缀可用后放回正确偏移，所有写入完成再通知下游。如果提交前失败则完整 CPU 回退。若提交后异步失败，不能读取部分结果，要先确认设备状态和在途写入已结束，再决定安全重算或返回错误。

**验收**。用 [linear 样例](#examples) 按 1+2 行拆分，检查前缀末行、后缀首行和每列偏移。对行主序 `Y[N,M]`，每个 n 的后缀起点都不同，多列时不能把所有 GPU 结果直接追加到整块 CPU 输出之后。测 g=0、1、M−1、M、对齐边界、连续不同输入、模拟提交失败。计入回传与同步后没有改善就关闭拆分。

真实案例见 Muse、Inkling、Puli 和 Bonsai。

<a id="attention"></a>

## 8. 分组注意力

只处理打分、归一化和加权求和的计算。例子按单个查询位置描述。多个位置同时计算时，位置、头、批次各自持有独立的 softmax 状态。

### 1. 先推导头映射

令 Hq 为查询头数、Hs 为共享头数，D 为点积维度，Dv 为值向量维度，L 为参与计算的序列长度。若模型采用均匀连续分组且 Hq 能被 Hs 整除，则 `G=Hq/Hs`，查询头 h 读取 `s=floor(h/G)`。有些模型采用交错或显式映射，先核实构图。Hq=Hs 时 G=1，不存在跨头复用，仍可尝试长序列分片。

必须保留 `score=scale×dot(q,k)+bias+mask` 的实际定义。有 softcap、额外位置项、特殊归一化或额外分母贡献时，要完整支持或回退。不同查询头可能有不同 mask，只有确认完全相同时才能让一个头的遮挡判断代表整组。

### 2. 交换循环顺序以复用输入

原先逐查询头扫描 L 行，每个共享头对应的数据被反复读取和转换。改为依次加载一个共享头的输入行块，交给同组多个查询。组内每个查询保留独立的最大值、指数和、累加向量。

```text
for shared_head s:
    for subgroup H of queries mapped to s:
        initialize state[h] for every h in H
        for tile of valid positions:
            load/convert each key row once for H
            compute dot and apply the original transforms per h
            load/convert each needed value row once for H
            update each state[h] with its own scores
        normalize and write back to the original query-head indices
```

若每次处理 C 个查询头，理想共享行转换次数从 G 降为 `ceil(G/C)`。点积次数不变。G 很大时不必一次处理完。每个工作单元仅 FP32 输出累加至少占 `4×C×Dv` 字节，若同时保留 S 行分数还需 `4×S×C` 字节，另计查询、临时变量和对齐。

**新形状示例**。Hq=40、Hs=8、D=128、Dv=96，则 G=5。比较 C=1、2、4、5，C=2 时分 2+2+1，C=4 时为 4+1。C=5 仅输出状态就需 1920 B，S=8 时另加 160 B 分数。检查整组常驻是否导致寄存器溢出、局部存储带宽上升或并行组数太少。不能把 D 当作 Dv 分配结果。

### 3. 长序列并行的稳定合并

对每个头、每个分片，用 `m` 表示最大有效分数，`l` 表示按 m 缩放的指数和，`a` 表示未归一化的加权向量。空状态用 `l=0` 单独标记。读取新有效分数 s 及值 v 时

```text
first valid item: m=s, l=1, a=v
otherwise:
    u = max(m,s)
    old = exp(m-u)
    new = exp(s-u)
    a = old*a + new*v
    l = old*l + new
    m = u
```

使用小块更新时，先求旧最大值和整块有效分数中的最大值 u。把旧分母和向量统一乘 `exp(m−u)`，再加入所有 `exp(s_i−u)` 对应项。无需按每个峰值重缩放一次。负无穷掩码与空片不参与，避免 `−∞−(−∞)`。

对两个非空分片 A、B

```text
m = max(mA,mB)
l = exp(mA-m)*lA + exp(mB-m)*lB
a = exp(mA-m)*aA + exp(mB-m)*aB
result = a/l    # 所有分片合并之后才除一次
```

有一片空就返回另一片。全空按原实现处理，示例约定返回零向量。分片局部的已归一化输出不能直接取平均。额外的全局分母项只在原语义要求的位置计一次。浮点归并不严格满足结合律，要求确定性时固定次序。

### 4. 并行与测试

- 当批次、查询位置和头数已经足够铺满设备，优先保留单片。并行任务不足时再试按 L 拆分。T 个分片的片 t 取 `[floor(L*t/T),floor(L*(t+1)/T))`，无效尾行不能访问。局部结果按批次、查询位置、头、片编号独立放置。
- 每个查询位置每个批次至少要 `Hq×T×(Dv+2)×4` 字节保存 FP32 局部状态，额外计对齐。写完后同步，按原头序合并。对比 T=1、2、4 与当前线程或设备并行度，计入二次归约。
- 用 [gqa 样例](#examples) 对照密集参考与分片版本，再换成目标的头映射。构造组间值显著不同、头间 mask 不同、分片最大值相差很大、前一片全空、全行遮挡、长度 S−1/S/S+1、分片多于有效行的情况。
- 对低精度点积，用相同转换后的操作数对比整数中间量和尺度。权重读取共享时，不能共享本应独立的查询修正和掩码。用高精度密集版区分模型允许的近似误差与分组错误。
- 报告每层和整模型两组数字。若 CPU 算子变快但放在 GPU 仍更快，保留 CPU 快路径给真正需要它的负载。

参考 Bonsai 共享六头 与 Puli 共享十六头。这两个分组比各自取决于模型结构。

<a id="verify"></a>

## 9. 正确性与性能验收

用此流程检验一项具体改动。先证明目标形状进入了代码，再对照数值，最后解释单核时间如何传导到整个模型。第 2 节是 llama.cpp 项目命令，其他后端按它们自己的测试框架实现相同的正例、反例和回退检查。

### 1. 将模型用例缩减为能触发快路径的最小图

先做 [可手算与可执行的六组样例](#examples)。将合成张量替换为目标形状后，做三组测试。第一组使用快路径能接受的最小合法形状。第二组在真实热点宽度上验证数值和命中。第三组只改一个守卫条件，验证合法输入走原路径且结果一致。若分支只支持某种元素类型或设备，测试中保持其余条件不变。下面是历史案例，供构造反例时参考。

| 模型 | 正例 | 只改变一个条件的反例 | 建议检查的中间结果 |
|---|---|---|---|
| Muse | 两次同输入投影接 SwiGLU，K=6656、M=19968，N=1 | 把一支改为另一个输入，或改变 GLU 类型 | 两个投影、最终激活、工作区、实际屏障次数 |
| GPT-OSS | MXFP4 2880×2880，四个专家槽 | 保持同样权重，改为多个 token | 分区首尾、重复专家槽、奇偶累加和 |
| GLM | gate/up 与 down 投影分别命中 | 保留算子，改成另一种权重类型 | min 修正、符号高位、实际进入的 tiled 模板 |
| Inkling | 宽 128、24 头，eps 与 scale 相同 | 只改变 scale | 裁剪前后范数、额外读者是否保留 |
| Bonsai | 24 头分成四组，D=256，L=513 | L=511 | 每个头的峰值、分母、分片归并结果 |
| Puli | 32 查询头、2 共享头，D=128，L=4096 | L=3840 或两个查询位置 | 分组交界、注意力结果、实际模板 |

只记录形状、类型、设备、算子名、命中次数、耗时和误差等统计。先用合成输入。给模型特化路径加入仅测试用的计数器，分别计进入、执行成功、回退。图捕获时主机计数只说明构图选择，重放次数另计。对模型名或环境开关敏感的路径，每组使用新进程，避免静态变量沿用旧值。

### 2. llama.cpp 的示例命令

在本项目以 `experiments/engine` 为源码根，先检查 `tests/CMakeLists.txt` 和 `tests/test-backend-ops.cpp`。下面是已有内核测试入口示例，构建目录选未使用的独立目录。仅 CPU 环境可改为 `-DGGML_CUDA=OFF`。每步检查返回值，失败时不调用旧程序。

```powershell
$build = 'build-op-check'
cmake -S . -B $build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=ON -DGGML_CPU=ON -DGGML_CUDA=ON
cmake --build $build --config Release --target test-backend-ops test-tiled-mulmat
ctest --test-dir $build -C Release --no-tests=error --output-on-failure -R '^test-tiled-mulmat$'
```

进入本次构建产出的可执行文件目录。下列示例的设备名为 CUDA0，先按实际枚举结果核对。使用 `-o` 选图或算子、`-p` 选参数。检查实际选中数，跳过和未命中都不能当作通过。

```powershell
$op = '.\test-backend-ops.exe'
& $op test -b CUDA0 -o 'INKLING_CLIP'
& $op test -b CUDA0 -o 'BONSAI_PROJECTION,MUL_MAT_HADAMARD'
& $op test -b CUDA0 -o 'MUL_MAT' -p 'tq1_g'
& $op test -b CUDA0 -o 'FLASH_ATTN_EXT' -p 'q4_0'
```

这些命令只提供已有覆盖。Inkling 的 `test_inkling_clip` 直接标注测试节点，不能证明整模构图也加了标记。Bonsai 投影还要在模型开关、图融合候选与实际形状都满足时确认命中。通用注意力用例未必具备 Puli 的 32:2 或 Bonsai 的 24:4 形状。缺少时显式增加测试图。

### 独立参考与候选如何比较

用独立的参考构建与候选构建，或在一个测试程序里明确选择原函数与专用函数。两端使用同一份合成权重和激活。先验证激活量化，再把相同的中间结果喂给两边。直接比较候选与自身只会得到假通过。

```text
for case in 正例 + 边界 + 回退例:
    生成可复现的非对称输入和独立的输出缓冲
    记录参考函数逐行输出
    for 线程数 in [1, 3, 8, 16]:
        用哨兵初始化输出和边界，重置测试计数
        运行候选，检查是否按预期进入或跳过
        逐行、逐列、逐专家槽对比，检查哨兵
        报告最大误差及其位置，保留最小失败形状
```

重点检查 `params->use_ref` 是否确实绕过目标函数。例如 Puli 的 6656 宽点积在函数内部特化，外层切回普通行调度仍可能调用同一个函数。用旧版符号或明确保留的参考实现作对照。

### 3. 数值与图语义

#### 误差怎样判读

先检查 NaN、Inf、形状、越界和漏写。布局、整数项、声明逐字节等价的路径使用精确比较。FMA、浮点归约顺序和 FP16 tile 会带来差异，记录最差位置、最大绝对误差、相对误差及 NMSE。对接近零的参考值使用绝对误差，参考全零单列处理。

```text
max_abs = max(abs(candidate - ref))
rel_i   = abs(candidate[i]-ref[i]) / max(abs(ref[i]), floor)
NMSE    = sum((candidate-ref)^2) / sum(ref^2)     # 参考能量非零时
```

前置确定容差，优先沿用目标测试类的判据与实际误差定义。例如本项目 `test_bonsai_signed_projection` 的 `max_nmse_err()` 为 5e-4，仅限该例。出现偏差先分离数据表示和运算路径，不用放宽门槛来消除失败。

整图比较完整词表 logits、top-k 排名及概率分布。用稳定的 log-softmax 求 `KL(P_ref || P_new)`，选择相同的 token 位置与词表顺序。Inkling 早期六个首选 token 一致，KL 仍约为 0.00023 至 0.044。关闭候选注意力后差异仍存在，后续应改用同一构建作开关对照。跨版本差异不能直接归因于一个内核。

对每种融合添加一个额外读取中间值的消费者。若融合消去该中间值，就应拒绝融合。若仍写回中间值，逐项比较并验证生存期和别名。词表并行路径验证提交失败回退、输出分界和全量 logits，不能只查前几个 token。

### 4. 把单核收益换算成整模预算

1. 固定模型及量化、计算图、设备分配、CPU 指令集与线程、微批、输入长度、输出长度、采样方式。记录实际使用的构建和开关。用不含会话内容的合成样本，至少分开短输入和目标长输入。固定输入再测不同 N。
2. 预热后交替 A/B、B/A。可以先跑三组看离散程度，差异接近噪声时增补轮次。保留每组原始标量和配对变化，报告中位数与范围。编译和其他测试与性能采样错开。冷启动与连续运行分列。
3. 用 `总耗时/调用次数` 报单算子 μs，`实际处理数/对应阶段秒数` 报 token/s。延迟降低用 `1−B/A`，吞吐提升用 `B/A−1`。生成过短、提前终止或截断时单列，不能把少做的工作算作提速。
4. 例子为估算。若原 Decode 每步 25 ms，某类算子累计 10 ms，内核快 2 倍且其他不变，则约 20 ms/步，40 → 50 token/s。若实测仍为 25 ms，先查实际命中次数、额外量化与同步、工作迁移到 CPU、图复用及关键路径重叠。
5. 输出波动时使用相同合成 token 序列的 teacher forcing 做计算回归。自由生成另测完整性。负载含循环层或 MoE 时统计实际调用与每层活跃专家分布，不能靠参数量估算每步计算。

计 GPU 时间时，用同一 stream 的 CUDA event 分别测转换和主核，预热后成批提交再等待结束 event。另用主机计时测输出就绪的完整路径。每次 launch 后强制全设备同步会掩盖原有并行。CPU 与 GPU 重叠部分按关键路径核算。

### 5. 区分算子收益与设备分工

**用四组拆开算子与放置**。同一批输入下跑 A 旧内核旧放置、B 新内核旧放置、C 旧内核新放置、D 新内核新放置。B 对 A 与 D 对 C 是两种放置下的算子收益。C 对 A 与 D 对 B 是放置收益。若只跑 A、D，只能报告组合结果。

### 6. 让另一位实现者能独立重跑

在交付记录中保留下面的最小信息。仅用合成数据和授权实验结果。源代码只有本地改动时记录补丁和基准版本，不能只写分支名。命令在执行前核对路径和目标，避免指向正式环境。

```text
算子与图        数学定义、形状、布局、每步调用数、相邻节点与别名
环境            CPU/GPU 型号与可用指令、编译器、版本、优化开关、线程或流
输入            生成公式或种子与生成器版本、输入类型、量化参数、数据顺序
构建与执行      原版与候选的完整构建命令、运行命令、实际分派与开关
比较方法        参考函数、最大误差与位置、容差、通过/跳过/未执行项
原始测量        每组独立标量、计时单位、预热与重复、交替顺序、同步位置
回退            触发条件、如何关闭候选、如何证明命中旧路径
```

相同人或不同助手重复运行时，先对照形状、实际执行路径、命中数和输入生成规则。数值不一致先找首个不同的中间量。速度不同先对齐测量边界、设备、线程与负载。新设备上重新选择分派阈值。没有执行证据的栏位明确写“未测”。

#### 对用户总结时保留这些字段

```text
目标阶段与负载    模型、类型、设备、K/M/N、实际输入与输出数
候选路径          源码符号、节省项、命中次数、未命中原因
正确性            参考实现、通过/失败/跳过数、最差误差与位置
性能              A/B 配对数据、内核与含转换耗时、PP、TG、资源峰值
决策              保留的形状、撤回的形状、回退开关、未测项
```

出现错误分派、越界、非有限值、明显数值回归或触发既定资源保护时停止放大负载。保留可复现的最小合法形状，优先收紧守卫或恢复原路径。没有证明稳定加速的特化保持为候选。

<a id="python"></a>

## 10. 可选的 Python 参考程序

将整个代码块另存为 `scripts/check_ops.py`，按第二节运行。该程序只核对数学结果，不能证明任何硬件上的加速。

```python
"""Portable synthetic operator checks. Python 3.8+, standard library only.

The two implementations are arithmetic examples, not optimized device kernels.
Candidate output is a JSON array on stdin. No files or model data are loaded.
"""
import argparse
import json
import math
import sys

# Each case has literal inputs and independently specified expected output.
CASES = {
    "linear": (
        dict(x=[[1, 2, -1], [0, 1, 2]], w=[[1, 0, 2], [-1, 1, 0], [2, -1, 1]]),
        [[-1, 1, -1], [4, 1, 1]],
    ),
    "affine": (
        dict(u=[1, 4, 3, 6], v=[2, 1, 5, 0], zw=3, zx=2, sw=0.5, sx=0.25),
        [-0.875],
    ),
    "moe": (
        dict(w=[[[1, 0], [0, 1]], [[2, 0], [0, 2]], [[1, 1], [1, -1]]],
             ids=[2, 0, 2, -1], x=[[1, 2], [3, 4], [-1, 2], [9, 9]],
             gate=[0.25, 0.25, 0.5, 0]),
        [[3, -1], [3, 4], [1, -3], [0, 0], [2, -0.75]],
    ),
    "ffn": (
        dict(x=[1, 2], wg=[[2, -1], [1, 0], [-1, 0]], wu=[[-1, 0], [0, 1], [1, 1]]),
        [0, 1.4621171572600098, -0.8068242641099853],
    ),
    "clip": (
        dict(x=[[0, 0], [3, 4], [0, 8], [6, 8], [-6, 8]], threshold=8),
        [[0, 0], [3, 4], [0, 8], [4.8, 6.4], [-4.8, 6.4]],
    ),
    "gqa": (
        dict(q=[1, -1, 1, 0], k=[[0, 1, 2], [1, 0, -1]],
             v=[[[1, 0], [0, 2], [3, 1]], [[2, 2], [4, 0], [0, 8]]],
             scale=math.log(2), valid=[[1, 1, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]]),
        [[13/7, 8/7], [7/5, 1/5], [8/3, 8/3], [2, 10/3]],
    ),
}


def dot(a, b):
    if len(a) != len(b):
        raise ValueError("incompatible dot operands")
    return math.fsum(v * w for v, w in zip(a, b))


def silu(x):
    return x / (1 + math.exp(-x)) if x >= 0 else x * math.exp(x) / (1 + math.exp(x))


def linear(x, w, variant):
    if not variant:
        return [[dot(row, a) for row in w] for a in x]
    # Two-row tiles, including a one-row prefix. Split the output at row 1.
    y = [[] for _ in x]
    for lo, hi in ((0, 1), (1, len(w))):
        for m in range(lo, hi, 2):
            tile = w[m:min(m + 2, hi)]
            for n, a in enumerate(x):
                acc = [0] * len(tile)
                for k, value in enumerate(a):
                    for i, row in enumerate(tile):
                        acc[i] += row[k] * value
                y[n].extend(acc)
    return y


def affine(u, v, zw, zx, sw, sx, variant):
    if not variant:
        return [dot([(a - zw) * sw for a in u], [(b - zx) * sx for b in v])]
    return [sw * sx * (dot(u, v) - zw * sum(v) - zx * sum(u) + len(u) * zw * zx)]


def moe(w, ids, x, gate, variant):
    out = [[0] * len(w[0]) for _ in ids]
    if any(e < -1 or e >= len(w) for e in ids):
        raise ValueError("invalid expert")
    # Compare expert-group order against direct slot order.
    slots = range(len(ids)) if variant else sorted(range(len(ids)), key=ids.__getitem__)
    for r in slots:
        if ids[r] != -1:
            out[r] = [dot(row, x[r]) for row in w[ids[r]]]
    return out + [[dot(col, gate) for col in zip(*out)]]


def ffn(x, wg, wu, variant):
    if not variant:
        g = [dot(row, x) for row in wg]
        u = [dot(row, x) for row in wu]
        return [silu(a) * b for a, b in zip(g, u)]
    return [silu(dot(a, x)) * dot(b, x) for a, b in zip(wg, wu)]


def clip(x, threshold, variant):
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    out = []
    for row in x:
        if variant:
            factor = threshold / math.sqrt(max(dot(row, row), threshold ** 2))
        else:
            norm = math.sqrt(dot(row, row))
            factor = 1 if norm <= threshold else threshold / norm
        out.append([v * factor for v in row])
    return out


def merge(left, right):
    if left is None or right is None:
        return right if left is None else left
    ma, la, a = left
    mb, lb, b = right
    peak = max(ma, mb)
    p, q = math.exp(ma - peak), math.exp(mb - peak)
    return peak, p * la + q * lb, [p * x + q * y for x, y in zip(a, b)]


def gqa(q, k, v, scale, valid, variant, parts=2):
    # One query position. Scalar q and k, vector v.
    group, length, width = len(q) // len(k), len(k[0]), len(v[0][0])
    if not variant:
        out = []
        for h, query in enumerate(q):
            s = h // group
            scores = [scale * query * key for key in k[s]]
            peak = max((z for z, ok in zip(scores, valid[h]) if ok), default=0)
            weights = [math.exp(z - peak) if ok else 0 for z, ok in zip(scores, valid[h])]
            out.append([dot(weights, col) / (sum(weights) or 1) for col in zip(*v[s])])
        return out
    states = [None] * len(q)
    for s in range(len(k)):
        heads = range(s * group, (s + 1) * group)
        for t in range(parts):
            local = [None] * len(q)
            for i in range(length * t // parts, length * (t + 1) // parts):
                key, value = k[s][i], v[s][i]
                for h in heads:
                    if valid[h][i]:
                        local[h] = merge(local[h], (scale * q[h] * key, 1, value))
            for h in heads:
                states[h] = merge(states[h], local[h])
    return [[u / state[1] for u in state[2]] if state else [0] * width for state in states]


FUNCTIONS = dict(linear=linear, affine=affine, moe=moe, ffn=ffn, clip=clip, gqa=gqa)


def compare(actual, expected, path="output", atol=1e-6, rtol=1e-6):
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"{path}: expected array length {len(expected)}")
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f"{path}[{i}]", atol, rtol)
    elif (type(actual) not in (int, float) or not math.isfinite(actual)
          or abs(actual - expected) > atol + rtol * abs(expected)):
        raise ValueError(f"{path}: expected {expected}, got {actual!r}")


def self_test():
    for name, (data, expected) in CASES.items():
        for variant in (False, True):
            compare(FUNCTIONS[name](**data, variant=variant), expected, name, 1e-12, 1e-12)
        print(f"PASS {name}")
    data, _ = CASES["gqa"]
    for validity in (data["valid"], [[0, 0, 0]] * 4, [[0, 0, 1]] * 4):
        for scale in (math.log(2), 1000):
            d = dict(data, valid=validity, scale=scale)
            for parts in (1, 2, 3, 5):
                compare(gqa(**d, variant=True, parts=parts), gqa(**d, variant=False),
                        "gqa-partial", 1e-12, 1e-12)
    print("PASS 24 attention partition/mask/scale combinations")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--case", choices=CASES, help="emit synthetic inputs and expected values")
    mode.add_argument("--check", choices=CASES, help="read candidate JSON array from stdin")
    args = p.parse_args()
    if args.self_test:
        self_test()
    elif args.case:
        data, expected = CASES[args.case]
        print(json.dumps(dict(inputs=data, expected=expected), allow_nan=False))
    else:
        try:
            compare(json.load(sys.stdin), CASES[args.check][1])
        except (ValueError, OverflowError) as exc:
            print(f"FAIL {exc}", file=sys.stderr)
            return 1
        print("PASS", args.check)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```
