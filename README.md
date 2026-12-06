# JK-EP

JK-EP 是用于 MoE 推理的 Expert Parallel 后端，提供 Token 路由、跨卡通信、
专家计算、FP8 量化和通信计算流水线，支持独立调试及 vLLM 集成。
Python 发行包和模块统一命名为 `jkep`，环境变量使用 `JKEP_` 前缀；
vLLM 插件包括 `jkep`、`jkep_simple`、`jkep_validation` 和 `jkep_debug`。

## 包含什么

- **固定容量 NCCL EP**：Token-Owner 去重分发、专家计算、目标 Rank 局部加权归约、结果返回与恢复。
- **FP8 W8A16**：E4M3FN 专家权重，按输出通道或二维块缩放；SM89 路径在 Kernel 内解量化为 BF16 参与 dot。
- **通信计算流水线**：输入切 Chunk，两个 slot、CUDA Stream/Event 编排，支持 CUDA Graph 捕获和回放。
- **vLLM 适配**：自定义 MoE Runner、真实 Qwen3-30B-A3B 调试入口、compile + 分段 Graph 实验入口。
- 独立 PyTorch Reference、正确性检查、Benchmark，以及已有实验的报告摘要。

```text
JK-EP/
├── jkep/                       基础实现、简化前向、Triton Kernel、vLLM 适配
├── experiments/workspace_reuse/ 长输入、融合元数据、FP8、Chunk 流水线核心
├── experiments/prefill_piecewise/ compile / Graph 实验和 Benchmark
├── reference/                  独立 PyTorch Reference
├── test/                       模拟前向与真实引擎入口
├── checks/                     正确性检查
├── benchmarks/                 独立基准
├── tools/                      打包、调试与辅助工具
├── reports/                    历史报告摘要（原始大文件保留在完整实验工作区）
├── debug_qwen3_30B_A3B_jkep.py 单主进程 LLM -> vLLM 内部创建四个 worker
├── direct_runtime.py           上述入口对应的自定义 MoE Runner 注册
└── docs/third_party/           第三方来源说明及历史资料归档
```

`workspace_reuse` 是沿用的历史目录名，当前主要存放扩展后端代码；不代表重新启用了已删除的
跨层 workspace 缓存、Graph 生命周期管理或 R3 执行策略。

## 环境与安装

在本目录使用 Python 3.12、兼容 CUDA 的 PyTorch/Triton 环境。已有 GPU 验证主要使用
RTX 4090、PyTorch 2.13.0+cu129、Triton 3.7.1、vLLM 0.32.0。
完整引擎入口依赖特定版本的 vLLM 私有 API，不能据此推断任意新版本可直接运行。

```bash
cd /path/to/JK-EP
# 在已有配好 CUDA/PyTorch/Triton 的虚拟环境中执行，避免重新替换环境依赖。
python -m pip install --no-deps --no-build-isolation -e .
```

模拟 MoE 不需要安装 vLLM。依赖清单见 `requirements.txt`；完整引擎附加依赖见
`requirements-vllm.txt`。历史环境清单保存在 `docs/third_party/upstream/requirements.txt`。
发行包包含 `experiments` 和 `direct_runtime`，避免安装后找不到扩展计算路径。

## 先从模拟前向调试

以下每条命令独立运行，均需两张空闲 NVIDIA GPU 和 NCCL；不加载真实模型、不启动 vLLM。
GPU 编号可通过 `CUDA_VISIBLE_DEVICES` 调整。

```bash
# 小输入、固定容量 EP：先理解 dispatch / A2A / expert / combine。
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  test/debug_ep_forward.py

# 两个 slot，N32 / Chunk8，共四个 Chunk；CUDA Graph 回放和 Reference 对照。
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  test/debug_moe_pipeline.py --tokens 32 --chunk-size 8 --show-values

# FP8 通道缩放。
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  test/debug_moe_quantization.py --scale-layout row --show-values

# FP8 块缩放与流水线同时开启；默认小尺寸也能展示尾块的处理。
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  test/debug_moe_pipeline.py --quantization block --block-shape 128 128 --show-values
```

入口讲解：[量化](MOE_QUANTIZATION_GUIDE.md)、[通信计算流水线](MOE_PIPELINE_GUIDE.md)、
[逐张量数据流](EP_FORWARD_TENSORS.md)、[基础简化前向](SIMPLE.md)。
VS Code 的 `.vscode/launch.json` 提供模拟量化、模拟流水线和完整引擎三类入口；
先选择配置了所需依赖的 Python 解释器。

## 调试真实 vLLM 引擎

四张空闲 GPU，完整 Qwen3-30B-A3B 权重，使用已验证的 vLLM 0.32.0 环境：

```bash
python debug_qwen3_30B_A3B_jkep.py \
  --model /path/to/Qwen3-30B-A3B --gpus 0,1,2,3 \
  --execution-mode hybrid --variant base --pause-before-generate
```

这个入口是**单主进程执行 `LLM(...)`，由 vLLM 初始化内部创建四个 GPU worker**，
不是预先 torchrun 启动四个引擎。默认 Attention TP4 / DP1、专家 EP4；
`hybrid` 使用 compile + FULL_AND_PIECEWISE，Prefill 与 Decode 使用对应 Graph 路径。
可分别改为 `--variant pipeline` 或 `--variant fp8` 观察扩展后端；
此入口没有组合这两个 variant，组合路径先用上面的模拟例子学习。

不加载模型的配置预览：

```bash
python debug_qwen3_30B_A3B_jkep.py --dry-run
```

初始化和 `generate` 断点直接放在根目录该脚本中；MoE 边界在
`direct_runtime.py`、`jkep/integration/simple_runner.py`，计算核心在
`jkep/model/moe_simple.py`、`experiments/workspace_reuse/core.py` 和 `pipeline.py`。
更多说明见 [单主进程调试](VLLM_MP_DEBUG.md) 和 [引擎执行链路](VLLM_ENGINE_DEBUG.md)。

## 长 Prefill 性能实验

该实验入口沿用另一套已验证的 TP2 / DP2 / EP4 配置，由 torchrun 管理 Rank；
它与上面的单主进程调试入口用途不同。
每 DP 输入 8192 Token，TP 分工后每 EP 来源 Rank 为 4096 行；Chunk2048 对应两轮。

```bash
python experiments/prefill_piecewise/run.py \
  --model /path/to/Qwen3-30B-A3B --output results/pipeline-8192 \
  --backend simple --variant pipeline --mode piecewise \
  --gpus 0,1,2,3 --tp 2 --dp 2 \
  --max-batched-tokens 8192 --max-model-len 9216 \
  --capture-sizes 128 8192 --chunk-size 2048 --pipeline-budget-mib 4096 \
  --kv-cache-mib 1024 --warmup 2 --repeats 8 --cases prefill_b1_s8192
```

以另一个全新的输出目录运行相同命令、将 `--variant pipeline` 改为 `--variant fused`，
得到不分块的整批对照。详细方法见
[长输入 Benchmark](experiments/prefill_piecewise/LARGE_PIPELINE.md)。
历史测量摘要位于 [reports](reports/README.md)，不代表本次打包重新完成了性能测量。

## 验证

在安装 PyTorch 的环境里，可先执行不需要 GPU 的检查：

```bash
CUDA_VISIBLE_DEVICES='' python -m unittest \
  checks.test_moe_debug_entries \
  experiments.workspace_reuse.test_quantization \
  experiments.workspace_reuse.test_pipeline_resources \
  experiments.prefill_piecewise.test_backend_options -v
```

第三方来源与历史资料见 [来源说明](docs/third_party/README.md)。历史 H100/DeepEP
测量与本地 RTX 4090 实验分别记录，不能互相替代。
模型权重、虚拟环境、编译缓存、原始 Profiler 大文件和未完成的新实验没有打入此目录。
