# 分组注意力的共享计算与分片归约

只处理打分、归一化和加权求和的计算。例子按单个查询位置描述。多个位置同时计算时，位置、头、批次各自持有独立的 softmax 状态。

## 1. 先推导头映射

令 Hq 为查询头数、Hs 为共享头数，D 为点积维度，Dv 为值向量维度，L 为参与计算的序列长度。若模型采用均匀连续分组且 Hq 能被 Hs 整除，则 `G=Hq/Hs`，查询头 h 读取 `s=floor(h/G)`。有些模型采用交错或显式映射，先核实构图。Hq=Hs 时 G=1，不存在跨头复用，仍可尝试长序列分片。

必须保留 `score=scale×dot(q,k)+bias+mask` 的实际定义。有 softcap、额外位置项、特殊归一化或额外分母贡献时，要完整支持或回退。不同查询头可能有不同 mask，只有确认完全相同时才能让一个头的遮挡判断代表整组。

## 2. 交换循环顺序以复用输入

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

## 3. 长序列并行的稳定合并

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

## 4. 并行与测试

- 当批次、查询位置和头数已经足够铺满设备，优先保留单片。并行任务不足时再试按 L 拆分。T 个分片的片 t 取 `[floor(L*t/T),floor(L*(t+1)/T))`，无效尾行不能访问。局部结果按批次、查询位置、头、片编号独立放置。
- 每个查询位置每个批次至少要 `Hq×T×(Dv+2)×4` 字节保存 FP32 局部状态，额外计对齐。写完后同步，按原头序合并。对比 T=1、2、4 与当前线程或设备并行度，计入二次归约。
- 用 [gqa 样例](reproduce.md) 对照密集参考与分片版本，再换成目标的头映射。构造组间值显著不同、头间 mask 不同、分片最大值相差很大、前一片全空、全行遮挡、长度 S−1/S/S+1、分片多于有效行的情况。
- 对低精度点积，用相同转换后的操作数对比整数中间量和尺度。权重读取共享时，不能共享本应独立的查询修正和掩码。用高精度密集版区分模型允许的近似误差与分组错误。
- 报告每层和整模型两组数字。若 CPU 算子变快但放在 GPU 仍更快，保留 CPU 快路径给真正需要它的负载。

参考 [Bonsai 共享六头](bonsai.md) 与 [Puli 共享十六头](puli.md)。这两个分组比各自取决于模型结构。
