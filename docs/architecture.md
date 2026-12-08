# 架构

核心数据流：Router/Top-K → 按目标 rank 打包 → 输入 All-to-All →
本地专家计算 → 结果 All-to-All → 恢复顺序与加权合并。

## Runtime

`jkep/model/moe_simple.py` 是短输入固定容量前向。
`jkep/backends/core.py` 提供大输入、融合 metadata 和 FP8 计算。
`jkep/backends/pipeline.py` 在同一计算逻辑上实现最终双 slot 调度；
`jkep/backends/executor.py` 为 vLLM 管理权重准备、流水线实例和显式缓冲预算。
Kernel 在 `jkep/kernels/`，框架私有 API 依赖集中在 `jkep/integration/`。

运行库不依赖测试或示例。PyTorch 用于张量管理、权重准备和必要的布局操作；
删除独立 Reference 不等于完全消除运行时 PyTorch。

## Tensor Contract

设每来源 token 数为 N，EP size 为 P，每个 rank 持有 L 个专家，
hidden size 为 H，专家中间维度为 F，Top-K 为 K，每目标通信容量为 C。

- 输入 `x[N,H]`：连续 CUDA BF16，保持来源 token 顺序。
- 路由 `ids[N,K]` / `weights[N,K]`：整数全局专家编号 / FP32，Top-K 尚未展开。
- 权重 `w13[L,2F,H]` / `w2[L,H,F]`：本地完整专家，BF16 或带 scale 的 FP8Weight。
- 输入通信：每 rank `send/received[P*C, 2H+8K]` uint8；每行是 BF16 激活、
  INT32 专家 ID、FP32 路由权重的共享存储视图，按目标/来源 rank 分段。
- 专家分支：最多 `P*C*K` 行，按本地专家顺序组织。
- 返回通信：`partials/returned[P*C,H]` BF16，每个 owner 行先汇总本地专家贡献。
- 输出 `[N,H]` BF16，使用 `restore` 恢复来源顺序并合并不同目标 rank 的贡献。

均匀放置要求 `num_experts % ep_size == 0`。目标 rank 为 `expert_id // L`，
本地专家编号为 `expert_id % L`。EP group 与全局 world 不必相同。

## Pipeline Lifetime

两个 slot 保持独立通信缓冲、恢复索引和事件；专家计算 scratch 可以共享，
因为 compute 始终在同一 main stream 顺序执行。每个 chunk 的所有 Top-K 选择一起处理。
所有 rank 使用一致的来源行数和轮数，尾块、空来源也参加 collective。

`ready`、`received`、`computed`、`returned` 分别连接打包、输入通信、专家计算、返回通信。
`Work.wait()` 将 NCCL 完成依赖接到调用流，事件再把可读状态传给消费者。
最后 drain 通信流，以保证输出可用顺序和 CUDA Graph fork/join。

专家计算 scratch 的共享不允许同时在不同计算流上调用同一流水线实例。
流水线预算只统计显式张量，不包含权重、输出、排序临时空间、NCCL 资源或 Graph 内存池。

## Entry Points

- `examples/`：模拟输入和真实模型执行，不内置独立 PyTorch 对照。
- `tests/`：安装边界、CLI、权重存储和分布式依赖检查。
- `benchmarks/`：最终实现的 whole / 同分块 serial / pipeline 测量，避免将切块收益误归因于 overlap。
- `experiments/prefill_piecewise/`：显式开启的长 Prefill、compile 与 Graph 实验。
