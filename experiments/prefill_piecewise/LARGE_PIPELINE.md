# 大输入 MoE 流水线实验

先脱离 vLLM，直接生成 BF16 输入、FP32 路由权重和本地专家权重，测完整单层 EP forward。
不调整真正的 vLLM 调度器，不把请求长文本与单次来源 Token 数混淆。

`experiments/workspace_reuse/core.py` 的实验前向取消 N≤256 约束；基线短批次
`ep_forward_simple`、默认 vLLM 入口仍保留历史范围，避免扩展影响已验证的学习基线。
N>256 使用 `large_dispatch.py`：每owner每128 Token块计数，GPU前缀和，再按块写出
稳定owner顺序的消息。无Host计数回读，仍是单个uint8输入A2A和一个BF16返回A2A。
实际最大N受显存、索引容量及编译资源约束；本轮检查到8192，不宣称无限输入。

大输入触发基线H100长Tile，原stage4 down需147456字节shared memory，4090仅101376。
实验路径在该设备把长Tile降为stage2，保留BM/BN/BK；同步、串行分块、流水线共同
使用此规则。这是资源适配，不是新的负载调优模块，也不改变基线全局Tile表。

## 三条对照

- whole：整批同步前向，两次A2A。
- serial：使用相同Chunk、双slot、Tile、padding与拷贝，逐块同步执行。
- pipeline：相同Chunk，通信Stream/Event使下一块分发与当前块计算重叠。

每条都捕获CUDA Graph，计时只测replay；输出、输入及路由在计时外验证。
不要只比较whole与pipeline，就将全部收益归因于overlap；需要serial对照与Timeline。

从jkep目录，先确认两张卡无其他计算进程：

```bash
PY=/path/to/vllm/.venv/bin/python
CUDA_VISIBLE_DEVICES=0,2 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=. OMP_NUM_THREADS=1 \
NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo \
"$PY" -m torch.distributed.run --standalone --nproc-per-node=2 -m \
  experiments.prefill_piecewise.check_large_pipeline \
  --output results/new-large-pipeline-check

CUDA_VISIBLE_DEVICES=0,2 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=. OMP_NUM_THREADS=1 \
NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo \
"$PY" -m torch.distributed.run --standalone --nproc-per-node=2 -m \
  experiments.prefill_piecewise.benchmark_large_pipeline \
  --tokens 256 512 1024 2048 4096 8192 --chunks 256 512 1024 2048 \
  --repeats 12 --output results/new-large-pipeline-scan.json
```

复测一个有效配置，使用新进程和相反的候选顺序：

```bash
CUDA_VISIBLE_DEVICES=0,2 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=. OMP_NUM_THREADS=1 \
NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo \
"$PY" -m torch.distributed.run --standalone --nproc-per-node=2 -m \
  experiments.prefill_piecewise.benchmark_large_pipeline \
  --tokens 8192 --chunks 2048 --repeats 40 --reverse \
  --output results/new-large-pipeline-repeat.json
```

默认H2048/F768/E128/Top8，随机种子固定；N是每来源Rank的Token数。每次replay后取
CUDA Event最大Rank延迟，候选按轮转/反序交替执行，保留全部原始样本与各Rank数值差异。
Graph对象仅服务这次基准，不引入产品Graph缓存管理器；沿用捕获NCCL后落盘再退出的
历史测试边界，不作为正常vLLM关闭流程的验证。

## Nsight Systems

```bash
CUDA_VISIBLE_DEVICES=0,2 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=. OMP_NUM_THREADS=1 \
NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo \
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
  --output results/new-large-pipeline-nsys \
  "$PY" -m torch.distributed.run --standalone --nproc-per-node=2 -m \
  experiments.prefill_piecewise.benchmark_large_pipeline \
  --tokens 8192 --chunks 2048 --profile --repeats 1 \
  --output results/new-large-pipeline-nsys.json
```

分别查看R6_whole、R6_serial、R6_pipeline的GPU时间线。Nccl SendRecv的驻留包含跨Rank
等待，区间重叠不等于网络持续有用传输；Profiler改变时序，最终延迟使用独立无profiler样本。
初扫失败、退化配置、独立复测和重叠指标定义都见[实测报告](../../reports/large-pipeline-20261203/REPORT.md)。
