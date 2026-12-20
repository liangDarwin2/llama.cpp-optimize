# llama.cpp Optimize

[中文](#中文) · [English](#english)

## 中文

本项目基于 [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) 开发，推理引擎从 [Unsloth 的 llama.cpp 分支](https://github.com/unslothai/llama.cpp) 演进而来。这些优化面向算力、显存和内存有限、希望在消费级电脑上运行本地模型的用户。项目以 Windows、RTX 5060 8 GiB 和 16 GiB 系统内存为调优环境，重点是低显存下的长上下文、量化算子和多模型路由。下列优化由 GPT-6.3 Astra 在 Codex 中协助实现和验证。Astra 是开发助手，表中列出的是实际运行的模型。

### Astra 优化

| 模型 | 已实现的改动 |
| --- | --- |
| **Inkling 2 Mini** | 将循环核心的专家计算留在 GPU，启用带状注意力和匹配子图的 CUDA 融合路径。使用 Q4 KV 缓存与 128K 总窗口，视觉投影器在 CPU 上运行，每张图最多 512 个视觉 token。4K 同轮对照的 prefill 提升约 32.8%，decode 提升约 27.4%，主要收益来自专家层放置。 |
| **GPT-OSS 20B** | 为 MXFP4 专家增加 AVX-VNNI 双行点积，减少对近期使用的只读专家映射页的回收，使用 Q4 KV 支持 128K。2K 输入的 prefill/decode 从 909.4 / 33.6 提升到 1471.1 / 37.0 tok/s，原配置为 64K。 |
| **GLM 4.7 Flash** | 使用 Q2_K/Q3_K 向量计算和按内存压力回收只读专家页，在 16 GiB 主存上完成近 128K 测试。4K 输入下，新 128K 配置为 758.0 / 38.3 tok/s，原 64K 配置为 1023.9 / 44.0 tok/s。 |
| **Ternary Bonsai 2 27B** | 兼容 Prism PTQ1_0，移植 SM120 投影和 Q4 注意力路径，并在显存与主存之间按上下文长度分配 KV。与原 Prism 对照，2K–4K prefill 提升约 6%–8%，decode 下降约 7%。长上下文需要经 PCIe 访问部分 KV，decode 随之下降。 |
| **Muse Glimmer 30B 和 1.5** | 针对量化投影优化 CPU 分块和 n-gram 验证。单 token 的上投影和门控投影共用一次输入量化并融合 SwiGLU。短上下文中，GPU 借用空闲全局 KV 显存，与 CPU 并行计算词表输出。开始借用的上限为 4096 token，占用超过 8192 token 时归还借用区，输出层恢复全 CPU。 |
| **DeepSeek V4.1 Flash Distill Qwen 9B** | 为专用 GGUF 配对 CPU 视觉投影器，配置 128K 和 Q4 KV。130678 token 的合成图文测试通过了早期标记检索和颜色识别。 |

路由按模型隔离工作进程及环境变量，并在显式切换时等待旧模型退出。另有针对 Qwen3.6-35B-A3B 的只读专家页回收和批次调优。测试配置关闭 CUDA 磁盘缓存，权重用只读映射，KV 和提示状态保留在内存。Windows 仍可能在系统内存紧张时分页。

### 本机实测

测试设备为 Windows、Core i7-14650HX、16 GiB RAM 和 RTX 5060 8 GiB。下表的单位为 **tok/s（prefill / decode）**。近 128K 一般使用 130688 个输入 token，给输出预留位置。各行使用各自的模型预设和测试输入，吞吐量会随请求和系统负载变化。

| 模型 | 2K 输入 | 近 128K 输入 |
| --- | ---: | ---: |
| Inkling 2 Mini UD-Q2_K_XL | 583.2 / 37.1 | 429.4 / 24.1 |
| GPT-OSS 20B Q4_0 GGUF | 1471.1 / 37.0 | 1177.6 / 20.7 |
| GLM 4.7 Flash Q2_K | 615.6 / 38.6 | 195.5 / 10.8 |
| Ternary Bonsai 2 27B PTQ1_0 | 831.4 / 52.2 | 427.4 / 5.14 |
| DeepSeek V4.1 Flash Distill Qwen 9B Q4_K_M | 2613.6 / 65.5 | 1663.9 / 36.1（含图片） |

Muse 的两轮中英文短问答中，30B 的 decode 从 **9.32** 提高到 **10.50 tok/s**，1.5 从 **8.18** 提高到 **9.27 tok/s**。预设仍为 128K，最终调度版本未复测真实 8K 以上的吞吐量。长文检索是功能验证。GPT-OSS 的近 128K 样本用的是非断行连字符，统一字符后匹配，严格比对未通过。

## English

This project is built on [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), with an inference engine derived from [Unsloth's llama.cpp fork](https://github.com/unslothai/llama.cpp). These optimizations are for users who want to run models locally on consumer hardware with limited compute, VRAM, and system RAM. The tuning target is a Windows PC with an RTX 5060 8 GiB and 16 GiB of RAM, with an emphasis on long contexts, quantized kernels, and multi-model routing. GPT-6.3 Astra assisted with implementing and validating the changes in Codex. The tables name the models that actually ran.

### Astra-assisted optimizations

| Model | Implemented changes |
| --- | --- |
| **Inkling 2 Mini** | Keeps loop-core expert computation on the GPU, enables banded attention, and uses a fused CUDA path for matching graphs. The 128K window uses a Q4 KV cache. The vision projector runs on the CPU with a limit of 512 vision tokens per image. In the paired 4K test, prefill rose by about 32.8% and decode by 27.4%, mainly due to expert placement. |
| **GPT-OSS 20B** | Adds a two-row AVX-VNNI dot product for MXFP4 experts, reduces eviction of recently used read-only expert pages, and supports a 128K window with Q4 KV. At 2K input, prefill/decode rose from 909.4 / 33.6 to 1471.1 / 37.0 tok/s against the original 64K configuration. |
| **GLM 4.7 Flash** | Uses vectorized Q2_K/Q3_K computation and reclaims read-only expert pages under memory pressure. The near-128K test completed with 16 GiB of RAM. At 4K input, the new 128K configuration reached 758.0 / 38.3 tok/s, while the previous 64K configuration reached 1023.9 / 44.0 tok/s. |
| **Ternary Bonsai 2 27B** | Adds Prism PTQ1_0 compatibility, SM120 projection kernels, and Q4 attention. KV placement shifts between VRAM and system RAM as context grows. Against the original Prism worker, 2K–4K prefill improved by roughly 6%–8% and decode fell by about 7%. At long contexts, accessing part of the KV cache over PCIe reduces decode throughput. |
| **Muse Glimmer 30B and 1.5** | Improves CPU tiling for quantized projections and n-gram candidate verification. Single-token up and gate projections share input quantization and fuse SwiGLU. At short contexts, the GPU borrows unused global KV space to compute part of the output projection in parallel with the CPU. Borrowing starts at up to 4096 occupied tokens. Above 8192, the space is returned and the output projection runs entirely on the CPU. |
| **DeepSeek V4.1 Flash Distill Qwen 9B** | Pairs the designated GGUF with a CPU vision projector and configures a 128K window with Q4 KV. A 130678-token synthetic text-and-image test retrieved an early marker and identified image colors. |

The router scopes worker processes and environment settings to each model. It waits for the previous worker to exit on explicit model switches. Qwen3.6-35B-A3B also received read-only expert-page reclamation and batch tuning. Tested presets use read-only weight mappings, disable the CUDA disk cache, and keep KV and prompt state in memory. Windows may still page under system memory pressure.

### Local benchmark results

Tests ran on Windows with a Core i7-14650HX, 16 GiB RAM, and an RTX 5060 8 GiB. Values are **tok/s (prefill / decode)**. Near-128K tests generally used 130688 input tokens, leaving room for output. Each row reflects its own preset and workload. Throughput varies with the request and system load.

| Model | 2K input | Near-128K input |
| --- | ---: | ---: |
| Inkling 2 Mini UD-Q2_K_XL | 583.2 / 37.1 | 429.4 / 24.1 |
| GPT-OSS 20B Q4_0 GGUF | 1471.1 / 37.0 | 1177.6 / 20.7 |
| GLM 4.7 Flash Q2_K | 615.6 / 38.6 | 195.5 / 10.8 |
| Ternary Bonsai 2 27B PTQ1_0 | 831.4 / 52.2 | 427.4 / 5.14 |
| DeepSeek V4.1 Flash Distill Qwen 9B Q4_K_M | 2613.6 / 65.5 | 1663.9 / 36.1 (with images) |

In two rounds of short English and Chinese Q&A, Muse 30B decode rose from **9.32** to **10.50 tok/s**, and 1.5 rose from **8.18** to **9.27 tok/s**. Both presets retain a 128K window. The final scheduler's throughput above 8K was not retested with actual long inputs. Long-context retrieval is a functional check. GPT-OSS returned a nonbreaking hyphen in the near-128K retrieval test, so the answer matched after normalization and failed the exact comparison.

## 构建与目录 / Build and layout

在已配置 MSVC、Ninja 和支持 `120a` 的 CUDA Toolkit 的 Windows 开发终端运行以下命令。其他 GPU 需要设置对应的 CUDA 架构。请自行准备 GGUF 和所需的视觉投影器。

Run the following commands in a Windows developer shell with MSVC, Ninja, and a CUDA Toolkit that supports `120a`. Set the matching CUDA architecture for other GPUs. Supply your own GGUF weights and vision projector as needed.

```powershell
cmake -S experiments/engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a-real -DGGML_AVX_VNNI=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
cmake --build build --config Release --target llama-server llama-bench
.\build\bin\llama-server.exe -m "C:\path\to\model.gguf" -c 8192 --host 127.0.0.1
```

- [experiments/engine](experiments/engine) 包含修改后的引擎源码和[上游构建说明](experiments/engine/docs/build.md) / modified engine source and [upstream build instructions](experiments/engine/docs/build.md).
- [ModelRouter](ModelRouter) 包含 Windows 启动器源码、预设生成器和历史测试报告 / Windows launcher source, preset generator, and historical benchmark reports. 路由脚本保留原测试机的路径及工作进程布局，需先按本机环境调整 / The router scripts retain the test machine's paths and worker layout. Adjust them for your environment.
- [experiments](experiments) 包含验证工具、补丁和部分基准记录 / validation tools, patches, and selected benchmark records.
- [许可证 / License](experiments/engine/LICENSE) 为上游 MIT 许可证 / upstream MIT license. 仓库只发布源码、配置与文档。可执行文件、库、模型权重和本地备份不随仓库分发 / The repository contains source, configuration, and documentation. Executables, libraries, model weights, and local backups are excluded.

用 `python ModelRouter/configure.py --model-dir <GGUF_DIR>` 生成本地预设。Bonsai 预设还需要在生成器中指定本地 Jinja 聊天模板路径。历史报告会保留原本的回滚路径和测试文件名，部分文件只存在于原测试机。

Generate local presets with `python ModelRouter/configure.py --model-dir <GGUF_DIR>`. The Bonsai preset also needs a local Jinja chat template path in the generator. Historical reports retain their original rollback paths and benchmark filenames. Some files exist only on the original test machine.
