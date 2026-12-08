# JK-EP

面向 MoE 推理的 Expert Parallel 后端：固定容量 NCCL All-to-All、Token-Owner
去重、Triton Grouped GEMM、FP8 W8A16，以及双缓冲通信计算流水线。
提供独立运行示例和 vLLM 适配，Python 包名为 `jkep`。

## 功能

- **Token redistribution**：按目标 rank 去重打包，输入向量、专家编号和路由权重一次发送。
- **专家计算**：按专家重排，融合 Gate/Up + SwiGLU，Down projection 应用路由权重。
- **FP8 W8A16**：E4M3FN 专家权重，支持按行或二维块 scale，Kernel 内解量化。
- **流水线**：仅保留最终的 **2 slot / 1 NCCL communicator** 调度，支持 CUDA Graph。
  启动阶段允许下一块去程与当前块计算重叠，稳态允许上一块回程与下一块计算重叠。
- **vLLM 集成**：MoE Runner 插件、Qwen3 MoE 示例、可选 compile/Graph Prefill 实验。

这是实验性推理后端；vLLM 适配使用私有 API。现有验证环境为 Python 3.12、
PyTorch 2.13.0+cu129、Triton 3.7.1、vLLM 0.32.0、RTX 4090。
完整模型集成、合成单层结果和生产服务性能属于不同验证范围。

## 目录

```text
JKEP/
├── jkep/                 可安装的运行库
│   ├── backends/         融合前向、FP8、最终双 slot 流水线
│   ├── distributed/      EP 映射、打包与通信
│   ├── kernels/          Triton Kernel 和 Grouped GEMM
│   ├── model/            Router 与 MoE 编排
│   ├── integration/      vLLM 插件、Runner 与调试适配
│   └── profiler/         NVTX 与可选阶段计时
├── examples/             独立 MoE、量化、流水线和真实模型示例
├── benchmarks/           最终实现的单层性能与 Timeline 采集
├── tests/                少量启动、权重格式、资源和依赖检查
├── experiments/          可选 vLLM compile/Graph Prefill 实验
├── docs/                 架构、使用指南、重叠示意图和来源说明
└── tools/                仓库检查、源码导出和 VS Code 辅助工具
```

历史三 slot / 双 NCCL 实现、独立 PyTorch Reference 和旧对比套件不在当前发行版中。
核心库不会导入 `examples/` 或 `tests/`；示例的输出检查不等同于独立数值正确性证明。

## 安装

在已经配置兼容 CUDA/PyTorch/Triton 的环境中执行：

```bash
python -m pip install --no-deps --no-build-isolation -e .
```

基础依赖见 [requirements.txt](requirements.txt)；可选引擎依赖见
[requirements-vllm.txt](requirements-vllm.txt)。单层 MoE 示例不需要 vLLM 或模型权重。

## 快速运行

从仓库根目录启动；下列命令需要两张空闲 NVIDIA GPU，GPU 编号按实际情况选择：

```bash
# 固定容量 EP 前向
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 examples/debug_ep_forward.py

# 四个 chunk、双 slot、单 NCCL 组，捕获并回放 CUDA Graph
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  examples/debug_moe_pipeline.py --tokens 32 --chunk-size 8 --show-values

# FP8 专家：row 或 block 缩放
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  examples/debug_moe_quantization.py --scale-layout row
```

完整 Qwen3-30B-A3B 模型示例需要四张 GPU 和已安装的 vLLM；先预览配置：

```bash
python examples/debug_qwen3_30B_A3B_jkep.py --dry-run
python examples/debug_qwen3_30B_A3B_jkep.py \
  --model /path/to/Qwen3-30B-A3B --gpus 0,1,2,3 --variant pipeline --execution-mode eager
```

该入口为单主进程，由 vLLM 初始化内部 worker；无需 torchrun。
Attention 使用 TP4，MoE 专家使用 EP4，单个专家权重不做 TP 切分。

## 检查与性能

```bash
python tools/check_repository.py
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m unittest discover -s tests -v

# 双卡合成 MoE：每 rank 8192 token，Chunk2048
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 \
  benchmarks/benchmark_pipeline.py --tokens 8192 --chunks 2048 \
  --output results/pipeline-8192.json
```

结果目录、模型权重和原始 profiler 文件不提交。性能计时使用 CUDA Event，并取最慢 rank；
重叠需要从 GPU Timeline 判断。见 [流水线与 profiling](docs/guides/pipeline.md)。

更多说明：[文档索引](docs/README.md)、[架构](docs/architecture.md)、
[FP8](docs/guides/quantization.md)、[vLLM](docs/guides/vllm-integration.md)、
[长 Prefill](docs/guides/large-prefill.md)、[贡献指南](CONTRIBUTING.md)。

第三方代码来源和授权记录见 [来源说明](docs/third_party/README.md)；本次整理未新增许可证授权。
