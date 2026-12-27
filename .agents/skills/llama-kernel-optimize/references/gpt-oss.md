# GPT-OSS 20B · 单 token 专家投影

**目标算子**为 CPU 上的 `MUL_MAT_ID`。原来的通用实现要处理多个 token 对多个专家的分组和任务分配。这里每步只有一个 token、四个路由槽。项目把这段固定工作直接分到行对上，再用同一个激活块计算相邻两行。

## 1. 证明可以省掉分组

在 `ggml/src/ggml-cpu/ggml-cpu.c` 查 `ggml_cpu_gptoss20_vnni` 与 `oss20`。在输入量化完毕、通用专家分组之前选择快路径。

- 编译目标支持 AVX2 和 AVX-VNNI，开关 `GGML_CPU_GPTOSS20_VNNI=1`，非参考模式。权重 MXFP4，K=M=2880，32 个专家，第四维为 1。权重与结果连续。
- 输入为 F32，宽度 2880，第二维为 1 或 4，其余两维均为 1。前者四个专家共享激活，后者每槽一列。两种都是单 token 的合法情况。
- ids 为一行四个连续 I32。路由槽数与专家数是两个量。只读当前四个槽，不建 32 个专家对应的分组表。输入有多个 token 或路由槽数改变时走原分组。

### 线程如何领活

```text
barrier_after_activation_quantization()
first = 2 * floor((M/2) * ith / nth)
end   = 2 * floor((M/2) * (ith+1) / nth)
for i in 0..3:
    e = ids[i]
    out = dst + i*M + first           # float 元素
    if e == -1: 清零当前槽 [first,end) 并继续
    校验 0 <= e < E
    w = base_bytes + e*nb02 + first*nb01
    a = q_blocks + (i % ne11) * (K/QK_activation)
    rows(out, w, a, end-first)
```

固定行对能让 GPT-OSS 的两行共享一次激活加载。M 是偶数时每线程的行数均为偶数，线程过多可能拿到零行。若扩展至奇数 M，明确处理尾行或回退。输出按路由槽写，按专家编号写会打乱 gate 的加权顺序。

例如 ids 为 `[7,2,7,-1]`，槽 0、2 读相同专家。输入为四列时它们分别用激活 0、2，输出要分别写回槽 0、2。槽 3 在所有线程负责的行范围内清零。按专家索引写回、对重复 ID 去重、直接跳过空槽而未清零，三者都会破坏结果。

## 2. 两行共享激活，四条独立累加链

在 `ggml/src/ggml-cpu/arch/x86/quants.c` 看 `ggml_gptoss20_mxfp4_rows`。

每行 2880/32=90 块，Q8_0 与 MXFP4 块长相等。展开两行的 nibble 后用 `kvalues_fp4` 查表，同一个 Q8_0 块分别与两行做整数乘加。每行独立加载 E8M0 指数，保留 `GGML_CPU_E8M0_TO_FP32_HALF` 与原 FP4 表的尺度约定。偶块与奇块用两个累加器，最后相加，保持 AVX2 基准归约顺序。用相邻行截然不同的指数检出复用错尺度。

```text
for r in range(first, end, 2):
    A_even, A_odd, B_even, B_odd = 0
    for block_pair in 0..44:
        for parity in [0,1]:
            k = 2*block_pair + parity
            q, dx = load_activation_once(k)
            u, du = expand_row(r,   k)
            v, dv = expand_row(r+1, k)
            A[parity] += dx*du * dot(u, q)
            B[parity] += dx*dv * dot(v, q)
    out[r]   = horizontal_sum(A_even + A_odd)
    out[r+1] = horizontal_sum(B_even + B_odd)
```

从逐行调用改为行对循环后，两行合计从逻辑上读取 180 次激活块变成 90 次。权重仍要读 180 块，不能据此预测速度翻倍。四条累加链降低单条指令链的依赖。进一步增加到四行之前看寄存器溢出、热点指令与输出行数能否整除。

## 3. 对照设计与历史结论

1. 用同一份量化后的激活，先将两行函数与逐行 `ggml_vec_dot_mxfp4_q8_0` 比较，分别让奇数块和偶数块非零，再让第二行尺度明显不同。
2. 将直接路由和两行点积拆开。A 用原分组和原点积，B 直接分派但仍逐行点积，C 直接分派加两行。B−A 表明省掉调度的效果，C−B 表明内核贡献。每组包含量化与 barrier 的总时间另计。
3. 测 1、3、8、16 线程。记录首尾行与分区交界、每槽最大绝对误差、所有槽的结果、MUL_MAT_ID 次数和每 token 时间。再用多 token 验证正常回退。
4. 历史 4K 输入下，整套配置从 Prefill 1239、Decode 30.1 变为 1699、36.8 token/s。两次窗口配置分别为 64K、128K，且另有运行参数变化。这个单 token 分支无法解释整个 Prefill 增幅，历史记录也不足以给出两行点积的独立加速比例。
