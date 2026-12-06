# MoE 通信计算流水线：实现、调试与简历表述

更新：2026-12-04。学习入口：[test/debug_moe_pipeline.py](test/debug_moe_pipeline.py)。
当前重点是 **长 Prefill 的 MoE 流水线收益**；大并发纯 Decode 的收益测试已暂缓。
本次学习按用户要求，**默认只用小输入跑通流程**：每来源32个Token、Chunk8，
两个缓冲区交替处理四个Chunk（四轮）；不是四个缓冲区。
无需先运行长输入或性能基准；文中的大尺寸命令仅供以后选用。

## 1. 从串行前向到 Chunk 流水线

整批执行一层 MoE 时，主要顺序是：

```text
打包全部来源Token → 分发A2A → 计算本地专家 → 返回A2A → 恢复来源顺序
```

流水线将**每个来源 Rank 的输入行**按 Chunk 切分。一行 Token 的 K 个专家分支
保持在同一 Chunk，不把 Top-K 分支拆散。每个 Chunk 仍执行完整的 dispatch、
两次 A2A、专家计算和 combine；用不同 Stream 让下一块分发与当前块专家计算重叠。

增加分块会增加通信调用、padding、拷贝、排序和同步开销，所以不保证更快。
需要足够的独立计算工作覆盖通信，且 Chunk 要足够大以维持 GEMM 效率。

## 2. Rank、Token 与缓冲结构

记 P 为 EP rank 数，N 为本来源 Rank 的输入行数，H/F 为模型/专家隐藏维，
E 为全局专家数，L=E/P，K 为 Top-K，C 为固定 Chunk 行容量。
要求 E%P=0；owner=`expert_id//L`，local expert=`expert_id%L`。

学习入口只有 EP，WORLD 就是 EP 组；global rank=EP rank，local rank 决定本地 GPU。
每张 GPU 保存 L 个完整专家 `[L,2F,H]`、`[L,H,F]`，没有专家内部 TP。

输入：

- `x`：连续 BF16 `[N,H]`，来源 Token 顺序。
- `ids`：int32 `[N,K]`，全局专家号，Top-K 未展开。
- `w`：FP32 `[N,K]`，与 ids 一一对应。
- `source_rows`：长度 P 的 Host 整数元组，各 rank 完全一致，描述所有来源的 N。

每个 slot 中：

- `x/ids/w`：补齐到 C 行的单块输入；尾块不足部分使用合法 ID 和零权重。
- `ws.send` / `received`：uint8 `[P*C, 2H+8K]`。每条消息包含 BF16 Token H 列、
  int32 专家号 K 列和 FP32 routing weight K 列；按目标 owner 划分 P 个等容量段。
- `ws.restore`：int64 `[P,C]`，当前块各来源行到目标消息行的映射，无贡献处为 -1。
- `ws.local_ids/origin/position`：接收后的本地专家编号、稳定排序与逆映射。
- `ws.packed_tokens`：BF16 `[P*C*K,H]`，按本地专家排序的预留计算布局，含无效容量。
- `ws.activated`：BF16 `[P*C*K,F]`，gate/up+SwiGLU 的中间结果。
- `ws.partials` / `returned`：BF16 `[P*C,H]`，owner 合并 K 分支后返回来源。
- 最终 `result`：BF16 `[N,H]`，各 Chunk 输出复制到原始来源行区间。

固定容量支持 CUDA Graph，但**容量不等于有效行数**。每个目标 GPU 的真实专家
负载由所有来源的路由共同决定，不等于该 GPU 自己的来源 N。

## 3. 两个 slot、两条流与四类 Event

`ChunkPipeline` 持有两个独立 slot，当前块使用 `slots[i%2]`。
缓冲区数量与Chunk数量是两回事：N32/Chunk8需要处理四块，顺序使用slot0、slot1、
slot0、slot1；昨天N8192/Chunk2048也是四块，始终只有两个slot。
计算和输入打包在调用方当前 Stream 上，通信编排使用 `self.comm`。
NCCL 还可能使用自己的内部 Stream，不应理解成所有底层 GPU 工作只有两条流。

每个 slot 的 Event 语义：

1. `ready`：计算流完成 pack；通信流等待它后，才能读取 send buffer。
2. `received`：分发 A2A 完成的依赖已接入通信流；计算流等待后才能读 received。
3. `computed`：专家计算完成；通信流等待后才能读取 partials 发回。
4. `returned`：返回 A2A 完成；计算流等待后才能 combine 并写最终输出。

`async_op=True` 发起通信；`Work.wait()` 将 NCCL 完成依赖接入当前通信流，
再由 Event 把 ready 关系传给计算流。它不等于在 Python 中等待整个 GPU 空闲，
也不能单凭 async_op 就声称已经 overlap。

## 4. 当前实现的实际调度顺序

记 F_i 为第 i 块分发 A2A，E_i 为专家计算，R_i 为返回 A2A。所有 rank 在同一
NCCL communicator 上必须遵守相同 collective 顺序：

```text
F0 → F1 → R0 → F2 → R1 → F3 → R2 → R3
```

四轮情况下的概念示意，格子宽度不代表真实耗时：

```text
通信：F0 | F1        | R0 | F2        | R1 | F3        | R2 | R3
计算：   | E0        |    | E1        |    | E2        |    | E3
          ↑可能重叠↑       ↑可能重叠↑       ↑可能重叠↑
```

这个版本主要追求 **F_(i+1) 与 E_i 的重叠**，没有宣称任意分发/计算/返回都完全并行。
计算流在每块返回后等待并 combine；最后 `main.wait_stream(self.comm)` 完成 drain，
也将分叉通信流接回捕获流。

slot0 处理块0、块2；slot1 处理块1、块3。提交块2时，块0的返回与combine已经
按计算流依赖排在前面，因此不会提前覆盖块0仍需读取的缓冲。输出另有独立存储，
不会因为 slot 复用被下一块覆盖。这里是流水线必要双缓冲，没有恢复已删除的
跨层/跨图 workspace 缓存优化。

轮数为 `max(1, ceil(max(source_rows)/C))`。空来源或提前耗尽的来源也参与全部轮次，
用零权重 padding 保持一致 collective 顺序；不能按自己的有效 N 提前退出。

## 5. 推荐源码阅读与断点

```text
test/debug_moe_pipeline.py::main
  → ChunkPipeline(...)                             分配两个slot/通信流/Event
  → capture_forward
      → forward_pipeline                           在预热时F11
          → ChunkPipeline.forward
              → launch_forward(0)
              → 循环：等待received
                       提交下一块launch_forward
                       当前块compute
                       当前块返回A2A
                       等待returned、combine
              → main.wait_stream(comm)
  → copy_ 更新同地址输入/路由
  → graph.replay
  → 与整批优化前向、独立Torch Reference比较
```

推荐断点 P1 看 slot 布局，P2 跟入循环观察 i、`i%2`、begin/count 和 Event 关系，
P3 看输出。预热发生在 capture 前，可以用 Python debugger 单步；实际 Graph
回放不会重新执行 Python 循环，需要 Nsight Systems 看 GPU 执行顺序。

重点源文件：

- [pipeline.py](experiments/workspace_reuse/pipeline.py)：分块、双缓冲、Stream/Event 编排。
- [core.py](experiments/workspace_reuse/core.py)：pack、专家重排序、计算、combine。
- [large_dispatch.py](experiments/workspace_reuse/large_dispatch.py)：大输入的块计数/前缀和/稳定打包。
- [reference/moe.py](reference/moe.py)：独立 Torch/NCCL 语义对照。
- [benchmark_large_pipeline.py](experiments/prefill_piecewise/benchmark_large_pipeline.py)：正式三路径基准。

## 6. 服务器启动与 VS Code 调试

服务器 gpu-server；打开 `/path/to/JK-EP`。
GPU 号按空闲情况填写，运行完不恢复任何占位进程。

```bash
cd /path/to/JK-EP
export PYTHONPATH=. OMP_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=/path/to/vllm/.venv/bin/python

# 小尺寸四轮：每来源32行，Chunk8，默认H64/F96/E8/Top2。
CUDA_VISIBLE_DEVICES=0,1 "$PY" -m torch.distributed.run --standalone --nproc-per-node=2 \
  test/debug_moe_pipeline.py --show-values --output results/debug-pipeline-new

# 尾块+空来源；rank0不能退出通信，rank1按8/8/3分三块。
CUDA_VISIBLE_DEVICES=0,1 "$PY" -m torch.distributed.run --standalone --nproc-per-node=2 \
  test/debug_moe_pipeline.py --tokens 19 --chunk-size 8 --top-k 1 --empty-rank 0 \
  --output results/debug-pipeline-tail-new

# 相同分块但关闭重叠，方便看通信与计算先后关系。
CUDA_VISIBLE_DEVICES=0,1 "$PY" -m torch.distributed.run --standalone --nproc-per-node=2 \
  test/debug_moe_pipeline.py --serial --output results/debug-serial-new

# 已有有效基准的单层Qwen专家尺寸：每来源8192，Chunk2048，四轮。
# 跳过慢速Torch参考，但仍换输入并与整批优化前向严格逐值比较。
CUDA_VISIBLE_DEVICES=0,1 "$PY" -m torch.distributed.run --standalone --nproc-per-node=2 \
  test/debug_moe_pipeline.py --tokens 8192 --chunk-size 2048 \
  --hidden-size 2048 --expert-hidden-size 768 --num-experts 128 --top-k 8 \
  --pipeline-budget-mib 2048 --skip-torch-reference --output results/debug-long-new
```

VS Code 选择“MoE流水线：模拟前向 + CUDA Graph”，使用服务器已有 Python 环境。
配置开启 `subProcess=true` 跟入 torchrun worker。某个 rank 暂停时其余 rank 可能
等待 collective；不要在调试暂停中误判为通信死锁。默认超时1800秒。

默认每次运行3次换输入回放，对整批优化前向要求 atol=rtol=0，对独立 Torch Reference
要求 atol=rtol=0.02，并检查 shape/dtype/device/有限值。该入口不测延迟、不代表生产压测。
它不调用 torch.compile：没有 Transformer 框架可以编译，直接观察 MoE 的 Graph 边界。
真实 Prefill 的 torch.compile+PIECEWISE 证据见第8节。

### 同时开启专家量化

在同一个入口加 `--quantization row`（通道scale）或 `--quantization block`
（默认128×128块scale），即可把FP8专家权重交给双缓冲流水线的本地计算。
权重与scale在capture前准备，通信仍为BF16 Token/int32 ID/FP32路由权重。

```bash
CUDA_VISIBLE_DEVICES=0,1 "$PY" -m torch.distributed.run --standalone --nproc-per-node=2 \
  test/debug_moe_pipeline.py --quantization row --tokens 8192 --chunk-size 2048 \
  --hidden-size 2048 --expert-hidden-size 768 --num-experts 128 --top-k 8 \
  --pipeline-budget-mib 4096 --measure-quantization-error \
  --output results/debug-quantized-pipeline-new
```

这个组合默认仍做独立Torch Reference，不要求跳过；相同分块和整批的BF16解量化
路径都要求逐值一致。`--measure-quantization-error`单独报告相对原BF16专家的误差，
不预设模型质量合格阈值。执行时保留多份权重供检查，不代表量化部署的最小显存。
模拟单层组合与vLLM执行器的不同variant是两个接口；整模型组合需要后续单独适配。
实际验证记录见[组合报告](reports/quantized-pipeline-20261204/README.md)。

## 7. 用 Nsight Systems 看真正的重叠

把上述单层长输入命令放入 nsys，并加 `--profile`：

```bash
CUDA_VISIBLE_DEVICES=0,1 nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
  --output results/debug-pipeline-nsys-new \
  "$PY" -m torch.distributed.run --standalone --nproc-per-node=2 \
  test/debug_moe_pipeline.py --tokens 8192 --chunk-size 2048 \
  --hidden-size 2048 --expert-hidden-size 768 --num-experts 128 --top-k 8 \
  --pipeline-budget-mib 2048 --skip-torch-reference --profile --replays 1
```

预热、JIT、capture、数值对照不在 profiler 区间；只采集额外3次 Graph replay。
搜索 `DEBUG_PIPELINE_GRAPH`，展开每张 GPU 的 NCCL 与 GEMM Kernel 行。
`CHUNK_i_COMM/COMPUTE` 的 Python NVTX 标注发生在捕获/编排时，不会在每次 replay
重新执行；回放内部需要 `--cuda-graph-trace=node` 查看 GPU 节点。

Profiler 会改变时序，不能把带 profiler 的调试运行当作稳态性能结果。需要正式比较
时使用现有三条路径：whole、同 Chunk 串行 serial、pipeline，防止把 Tile/分块变化
的收益全部归因于 overlap。

## 8. 已有收益与简历写法

已有两类证据，必须保留各自范围：

- **合成单层**：双RTX4090、EP2、每来源N8192、Chunk2048、H2048/F768/E128/Top8、
  BF16、CUDA Graph；两个独立进程共80样本，最慢Rank中位数25.09ms→21.10ms，
  相对整批延迟降低15.88%，相对同块串行降低14.86%。Nsight Systems 看到通信和
  计算区间交叠，按NCCL驻留区间统计约34.3%～34.9%，包含NCCL等待时间。
  见[单层实测](reports/large-pipeline-20261203/REPORT.md)。
- **真实完整模型 Prefill**：Qwen3-30B-A3B 48层、四RTX4090、TP2/DP2/EP4、
  torch.compile+PIECEWISE；框架每DP16384 token、每来源8192行、Chunk2048。
  确定性编译修复后，完整请求到完成中位延迟3763.850ms→3541.660ms，降低5.90%。
  8192框架token降低3.29%，4096框架token慢约0.47%。不是HTTP服务吞吐，也不是
  所有输入都加速。见[完整模型复测](reports/deterministic-fix-perf-20261203/REPORT.md)。

可写成一条项目经历：

> 实现 CUDA Graph 兼容的 MoE 分块通信计算流水线，采用双缓冲与 Stream/Event
> 管理 NCCL All-to-All、专家计算和返回依赖；在双4090大输入单层基准中将前向延迟
> 降低约15.9%，通过 Nsight Systems 验证通信计算重叠；接入 vLLM 的
> torch.compile+PIECEWISE 后，Qwen3-30B-A3B 指定长Prefill配置端到端延迟降低约5.9%。

不要把单层15.9%写成整模型吞吐提升，也不要把历史Prefill结果推广成8192路Decode
加速。纯Decode的大并发收益已按用户决定暂缓，待更大显存设备再测。

面试时应能解释：来源行数与接收专家行数的区别、collective顺序为什么必须一致、
Event如何保证slot可复用、为什么小Chunk会退化、为何需要serial对照与Timeline。

## 9. 生命周期与本次验证记录

`--pipeline-budget-mib` 只约束两个slot的显式张量，不包括权重、排序临时空间、
Graph私有池和分配器预留。改变N或Chunk导致图拓扑变化时需要重新捕获。
捕获NCCL后沿用项目测试的“落盘、同步、`os._exit`”退出方式，未验证引擎正常销毁。

本次入口的实际功能验证见
[debug-moe-features-20261204](reports/debug-moe-features-20261204/README.md)。
