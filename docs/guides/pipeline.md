# 双 slot、单 NCCL 流水线

实现：[pipeline.py](../../jkep/backends/pipeline.py)。
仅保留最终调度；同一个 EP group 内的去程、回程共用 NCCL communicator。

## 调度

P 为打包，F 为去程 All-to-All，C 为专家重排/GEMM/局部归约，R 为回程 All-to-All，B 为合并输出。
四个 chunk 的 collective 顺序在所有 rank 上一致：

```text
F0 → F1 → R0 → F2 → R1 → F3 → R2 → R3
```

`main` 上先提交下一块计算，再等待上一块返回并 Combine，最后才复用旧 slot：

```text
P0 → P1 → 等F0 → C0 → 等F1 → C1 → 等R0 → B0 → P2
   → 等F2 → C2 → 等R1 → B1 → P3 → 等F3 → C3 → 等R2 → B2 → 等R3 → B3
```

启动阶段允许 `F1/C0` 重叠，稳态允许 `R0/C1`、`R1/C2`、`R2/C3` 重叠。
因为 `C1 → B0 → P2` 都在 main 上，`F2` 不能与 `C1` 重叠；这里并未同时覆盖去程和回程。
看 [重叠示意图](../visualizations/updated-moe-pipeline-preview.html)。图中条长不代表实测时间。

## Stream、Event 与缓冲复用

主流执行 pack、compute 和 combine；额外 comm stream 组织通信依赖。
实际 NCCL Kernel 通常在框架内部 NCCL 流上执行，不能把 Python comm stream 与 Kernel 流直接等同。

- `ready`：pack 完成，通信可读 send。
- `received`：输入 A2A 完成，计算可读 received。
- `computed`：专家结果生成，返回通信可读 partials。
- `returned`：返回 A2A 完成，combine 可读 returned。

`work.wait()` 默认建立当前 CUDA 流等待 NCCL 完成的依赖；它不是单纯等待 CPU 句柄。
事件 `record` 本身不会自动检查另一条 NCCL 流是否完成。
slot 0 服务 chunk 0/2，slot 1 服务 chunk 1/3；combine 读取旧结果后才允许下一次 pack。

两个 slot 的通信区各自独立，计算 scratch 共享；所有专家 compute 在 main 顺序执行。
完整 chunk 直接从原输入切片打包，尾块才使用 slot 输入暂存区清零、填充。
最终 combine 直接写输出切片，避免多一次中间输出复制。

## 运行

从仓库根目录执行，至少两张空闲 NVIDIA GPU：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  examples/debug_moe_pipeline.py --tokens 32 --chunk-size 8 --show-values

CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  examples/debug_moe_pipeline.py --tokens 19 --chunk-size 8 --top-k 1 --empty-rank 0

CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  tests/check_pipeline_return.py --output results/return-order
```

最后一条注入 GPU 延迟来检查“下一块计算不被上一块回程阻塞”，不是性能测量。
示例只做输出 shape/dtype/device/有限值检查，不提供独立 Reference 数值验收。

## Nsight Systems

每 rank 8192 行、Chunk2048、四轮的 BF16 合成单层：

```bash
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 \
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
  --output results/pipeline-timeline \
  python -m torch.distributed.run --standalone --nproc-per-node=2 \
  benchmarks/benchmark_pipeline.py --tokens 8192 --chunks 2048 \
  --profile --repeats 1 --output results/pipeline-timeline.json
```

查看 whole / serial / pipeline NVTX 范围，展开同一 GPU 的各 Stream Kernel 行，
比较 SendRecv 与 grouped GEMM 是否在时间上相交。All Streams 是汇总，不要重复计数。
Graph 回放可能使用内部执行流；不能按 Stream 数量推断 slot 数量。
NCCL 驻留包括跨 rank 等待，重叠不等于链路持续有效传输。
性能结论应使用另外的无 profiler CUDA Event 多样本结果。
