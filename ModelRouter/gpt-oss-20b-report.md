# GPT-OSS 20B 本机实测

在 i7-14650HX、RTX 5060 8 GiB、16 GiB 内存上测试了本机的 gpt-oss-20b-Q4_0.gguf。专家权重为 MXFP4。总窗口 131072 tokens，由输入和生成内容共享。使用 Q4_0 KV、单并发、自动显存适配、2048 批次和 1024 微批次。

## 速度

| 输入 tokens | 预填充 tokens/s | 解码 tokens/s | 预填充秒数 | 生成 tokens |
|---:|---:|---:|---:|---:|
| 2048 | 1471.1 | 37.0 | 1.39 | 128 |
| 4096 | 1698.7 | 36.8 | 2.41 | 128 |
| 65536 | 1405.2 | 26.2 | 46.64 | 74 |
| 130688 | 1177.6 | 20.7 | 110.98 | 71 |

短测在 512 tokens 预热后固定生成 128 tokens。长测用重复的档案文字填充，检索开头的编号，自然停止。四档均无提示缓存命中或截断。64K 逐字正确。接近 128K 时回复为 `CEDAR‑75461`，使用 U+2011 连字符，严格比对未通过，统一连字符后与 `CEDAR-75461` 一致。单项检索不能代表复杂长文质量。

原 64K 配置在 2K 测得 909.4 / 33.6，4K 测得 1238.6 / 30.1。只扩大到 128K 的旧引擎在 4K 测得 992.5 / 26.9。结果受文件缓存、后台负载和权重分配影响。优化包括减少回收近期使用的专家页和单 token 的 AVX-VNNI 双行点积，不能把全部提升归给算子。固定 13 层 CPU 专家和 1536 微批次触发共享显存保护，均未采用。

## 资源和隔离

近 128K 测试峰值专用显存 6938 MiB，共享显存 382 MiB，最低可用内存 2654 MiB。推理子进程写入计数含管道共 15658 字节。整机分页输出估计为 2.21 MiB，短测和 64K 测试为零。未观察到频繁写盘。Windows 的分页计数无法等同于进程对 SSD 的实际写入量。

只有该预设使用 oss20 下的推理程序及 DLL。原 bin、bin/prism 校验一致。Inkling 图片顺序识别、Bonsai、LFM、Llama、GLM、Qwen Coder 和 GPT-OSS 的简短请求通过。Xing 的默认正文为空，新旧路由返回消息的哈希与原始补全一致。

原始记录见[原 64K](../experiments/oss20-old64.json)、[只扩窗](../experiments/oss20-base128.json)、[短测](../experiments/oss20-isolated-short.json)、[64K](../experiments/oss20-isolated-mid.json)、[近 128K](../experiments/oss20-isolated-long.json)、[路由测试](../experiments/oss20-router-check.json)和[补测](../experiments/oss20-router-extra.json)。
