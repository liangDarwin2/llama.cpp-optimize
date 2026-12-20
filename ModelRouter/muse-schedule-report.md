# 两版 Muse 的普通问答解码

保持现有纯文本预设、131072 个 token 的窗口、Q4_0 KV、8 个性能核和 ngram-simple 6/7。正式路由仅更新 muse 目录中的 llama.dll、ggml-cpu.dll 和 SHA256SUMS.txt。配置生成器及预设未变。

## 中英文短问答

在本机 i7-14650HX、16 GiB DDR5、RTX 5060 8 GiB 上，用相同中英文问题测两轮，先旧后新，再先新后旧。英文 26 个输入 token，中文 27 个。每次 temperature=0，输出 48 个 token，提示缓存命中数为零。每一版每组共计 188 个首 token 后的解码间隔，合并速度用间隔总数除以四次解码总时间计算。表中均为 token/s，不含加载及首 token 时间。

| 模型 | 改动前 | 改动后 | 变化 | 新版四次范围 |
|---|---:|---:|---:|---:|
| Muse Glimmer 30B | 9.32 | 10.50 | +12.6% | 9.71–11.11 |
| Muse Glimmer 1.5 | 8.18 | 9.27 | +13.3% | 8.47–10.34 |

英文没有推测候选。中文每次提出 14 个候选并接受 7 个。两轮同题生成文本的摘要与原引擎一致。设备运行状态会影响速度，个别单项略慢。上述数字只适用于这组短输入。

| 模型 | 第一轮原版 | 第一轮新版 | 第二轮新版 | 第二轮原版 |
|---|---|---|---|---|
| 30B | [9.77 / 10.11](../experiments/mdec-sched-base10.json) | [9.71 / 10.29](../experiments/mdec-sched-final10.json) | [10.99 / 11.11](../experiments/mdec-sched-rev10.json) | [8.50 / 9.07](../experiments/mdec-sched-ref10.json) |
| 1.5 | [8.08 / 9.16](../experiments/mdec-sched-base15.json) | [9.50 / 10.34](../experiments/mdec-sched-final15.json) | [8.47 / 8.96](../experiments/mdec-sched-rev15.json) | [7.46 / 8.21](../experiments/mdec-sched-ref15.json) |

## 核心实现

- [CPU 融合](../experiments/engine/ggml/src/ggml-cpu/ggml-cpu.c)让相邻的上投影与门控投影只量化一次输入。每个线程在同一组 128 行里算完两路，再直接执行 SwiGLU。该路径限定为两版 Muse 使用的单 token、6656 × 19968、IQ2_S 或 IQ3_S 矩阵。[真实权重对比](../experiments/muse_fusion_check.py)在 1、8、16 线程共 24 项逐字节相同。
- [缓存与分配](../experiments/engine/src/llama-kv-cache.cpp)和[调度](../experiments/engine/src/llama-context.cpp)将 202048 行输出权重分给两个设备。短对话中 GPU 暂存旧版 83200 行 Q6_K 或 1.5 版 159744 行 IQ3_S。GPU 异步计算这部分，CPU 同时计算其余行。主线程在后续节点读取前合并结果。未修改模型文件或重新量化，GPU 和 CPU 的激活量化及浮点运算不同，任意提示下的输出不保证逐位相同。
- 仅使用 13 个全局注意力层 K、V 后部未占用的区域，不动局部注意力缓存。开始暂存时全局 KV 占用上限 4096，已有暂存可以用到 8192。超过 8192 时先同步并清空借用区，再写入新 KV，输出恢复全 CPU。多 token 验证沿用原路径。保留 CPU 前馈融合。设置 LLAMA_MUSE_DISABLE_SPLIT=1 并重启可以单独关闭输出拆分。
- 在 [30B](../experiments/mdec-sched-edge10.json) 和 [1.5](../experiments/mdec-sched-edge15.json) 上用测试开关把借用边界降到 256，在 250 个输入后生成 32 个 token，检查显存归还与再次启用。两侧相同短提示的输出摘要一致，抽样行与 CPU 对照的最低余弦相似度高于 0.9999。未跑实际 128K 长输入。

## 隔离与写盘

八次对照的推理进程写入计数合计 54307 字节，包含管道和套接字。整机分页输出估计合计 7.31 MiB，无法直接归因于模型。没有新增运行时文件日志、权重副本或磁盘 KV 缓存。编译、备份和测试汇总有一次性写入。其他五套引擎的 47 个清单文件均通过 SHA-256 校验。[正式路由检查](../experiments/mdec-sched-router.json)验证启动参数和模型切换。

关闭路由后可将 rollback-before-muse-schedule/muse 下的 llama.dll、ggml-cpu.dll 和 SHA256SUMS.txt 恢复到 muse 目录。README.txt 也保留了原件。源码改动前的副本在 experiments/before-muse-schedule。
