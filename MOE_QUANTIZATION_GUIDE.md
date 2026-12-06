# MoE 专家量化适配：实现、调试与简历表述

更新：2026-12-04。学习入口：[test/debug_moe_quantization.py](test/debug_moe_quantization.py)。
本文讲的是当前已经实现的 **FP8 E4M3FN 权重存储 + BF16 激活/专家计算（W8A16）**。

## 1. 解决的问题与实际边界

MoE 虽然每个 Token 只激活 Top-K 个专家，仍要保存所有专家权重。当前功能压缩
routed expert 的 gate/up/down 权重，并让后端能正确消费 FP8 字节和对应 scale。
Attention、embedding、Router、routing weights、Token 通信均不在本功能的量化范围。

执行时，从显存读取 FP8 权重，在 Kernel 内乘 scale 并舍入成 BF16，然后进行
BF16 Tensor Core dot、FP32 累加。**不是 W8A8，也不是原生 FP8 dot。**
因此可以讨论专家权重存储减少，尚不能声称 FP8 Tensor Core 带来了计算加速。

量化和通信计算流水线在现有 vLLM 实验执行器中仍是不同 variant。
模拟单层入口新增了组合开关：`test/debug_moe_pipeline.py --quantization row`，
也可用 `block` 并指定 `--block-shape`。组合正确性检查的范围与结果见
[组合验证记录](reports/quantized-pipeline-20261204/README.md)，不等于完成整模型组合适配。

## 2. 权重、scale 和输入的结构

记 P 为 EP GPU 数，E 为全局专家数，L=E/P 为本地专家数，N 为本来源 Rank 的输入行数，
H 为 hidden size，F 为 expert intermediate size，K 为 Top-K。要求 E 能被 P 整除。

- `x`：连续 BF16 `[N,H]`，原始来源 Token 顺序，Top-K 尚未展开。
- `expert_ids`：int32 `[N,K]`，全局专家编号，范围 `[0,E)`。
- `routing_weights`：FP32 `[N,K]`，每行对应 K 个分支的系数。
- `w13`：本地完整专家的 `[L,2F,H]`，前 F 行是 gate，后 F 行是 up。
- `w2`：本地完整专家的 `[L,H,F]`，是 down projection。
- `FP8Weight.values`：与原矩阵相同 shape 的连续 `float8_e4m3fn`，每元素 1 字节。
- row scale：连续 FP32 `[L,O]`，O 是对应权重的输出维度。
- block scale：连续 FP32 `[L,ceil(O/BO),ceil(I/BI)]`，BO/BI 是输出/输入块大小。

例如 gate/up 是 `[64,1536,2048]`、block 为 128×128，则 scale 是 `[64,12,16]`。
这些张量位于同一 GPU。调试脚本不建立 TP/DP 子组，每张 GPU 只保存自己的完整专家。

## 3. 数学过程：量化、解量化与专家计算

row 量化按每个输出行独立选择 scale：

```text
s[l,o] = max_i(abs(W[l,o,i])) / 448
全零行：s=1
Q[l,o,i] = E4M3FN(clamp(W[l,o,i]/s[l,o], -448, 448))

W_dequant[l,o,i] = BF16(FP32(Q[l,o,i]) * s[l,o])
```

block 量化将 amax 范围换成 BO×BI 子块，最后一块可以不足完整大小。
学习入口中的 `quantize_block_for_demo` 只负责准备模拟权重；正式后端读取 block
FP8 时不做这段量化循环。

以一行原始权重 `[1, -2, 0]` 为例，s=2/448，归一化后约 `[224,-448,0]`，
存为 FP8。Kernel 读取这些字节后乘回 s，再舍入为 BF16，供矩阵乘使用。

每个本地专家的计算仍是：

```text
gate = BF16(x @ W_gate.T)
up   = BF16(x @ W_up.T)
activated = BF16(BF16(SiLU(gate)) * up)
down = FP32_accumulate(activated @ W_down.T)
branch = BF16(down * routing_weight)
```

后续先在 owner 上合并本地分支，再返回来源 Rank，按来源行恢复与合并。
FP8 路径只替换权重读取，不更改路由、通信与恢复索引语义。

## 4. 代码调用链与推荐断点

```text
test/debug_moe_quantization.py::main
  → quantize_bounded / quantize_block_for_demo       准备 FP8 与 scale
  → 可选 save_expert_checkpoint/load_expert_checkpoint
  → dequantize_reference                           仅为检查生成 BF16 对照
  → capture_forward                               预热与捕获
      → forward_quantized
          → core.ep_forward
              → FixedMoEBuffers.forward
                  → pack → NCCL A2A → compute → NCCL A2A → combine
                                      ↓
                          quantized_gemm.gate_up_kernel
                          quantized_gemm.down_kernel
  → copy_ 更新固定输入地址中的内容
  → graph.replay
  → 与同量化权重的显式 BF16 路径、独立 Torch Reference 比较
```

推荐按入口中 Q1～Q4 标注下断点：

1. Q1 看 `original_up`、`qu.values`、`qu.scales`。明确 storage dtype 与计算 dtype。
2. Q2 看 `dequant_up`，核对 FP8×scale 的轴和 gate/up 顺序。
3. Q3 在预热时 F11 进入 `core.compute`，看 FP8 dtype 分支及 Kernel 参数。
4. Q4 看回放输出。CUDA Graph replay 不会重新进入 Python forward，Python 断点
   不会逐 replay 命中；Triton 内部的执行需要用源码/编译产物或 GPU profiler 观察。

Kernel 的 `_bf16_dot_operand` 显式固定 BF16 舍入边界。在实测 SM89/Triton3.7.1 中，
它避免编译器从 FP8 load 追溯布局而选择不同 dot 操作数布局。`is_pure=False` 是
编译分析约束，不是 CUDA Event、内存栅栏或流同步。

相关源文件：

- [quantization.py](experiments/workspace_reuse/quantization.py)：格式、scale 适配与 Torch Reference。
- [quantized_gemm.py](experiments/workspace_reuse/quantized_gemm.py)：Kernel 内解量化与专家计算。
- [core.py](experiments/workspace_reuse/core.py)：固定通信布局和 dtype 分支。
- [fp8_checkpoint.py](experiments/workspace_reuse/fp8_checkpoint.py)：sidecar 文件与拓扑校验。
- [executor.py](experiments/workspace_reuse/executor.py)：vLLM 适配时的权重替换，学习入口不依赖它。

## 5. 服务器启动与单步调试

服务器 gpu-server 上项目目录是 `/path/to/JK-EP`。
以下从项目目录执行；Python 使用该服务器已有环境，GPU 号按实际空闲资源修改。
无需模型下载、vLLM 启动或 KV cache。两张 GPU 就能观察真实 NCCL EP。

```bash
cd /path/to/JK-EP
export PYTHONPATH=. OMP_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=/path/to/vllm/.venv/bin/python

# 默认：每来源16行、H64/F96/E8/Top2；3次换输入的Graph回放。
CUDA_VISIBLE_DEVICES=0,1 "$PY" -m torch.distributed.run --standalone --nproc-per-node=2 \
  test/debug_moe_quantization.py --show-values --output results/debug-quant-row-new

# 非整块权重、Top8、空来源rank0，并保存/重新加载每rank专家sidecar。
CUDA_VISIBLE_DEVICES=0,1 "$PY" -m torch.distributed.run --standalone --nproc-per-node=2 \
  test/debug_moe_quantization.py --tokens 7 --hidden-size 66 --expert-hidden-size 95 \
  --top-k 8 --scale-layout block --block-shape 17 19 --empty-rank 0 \
  --save-experts results/debug-quant-sidecars-new --output results/debug-quant-block-new

# Qwen3-30B-A3B 专家尺寸，随机权重，不是完整30B模型。
CUDA_VISIBLE_DEVICES=0,1 "$PY" -m torch.distributed.run --standalone --nproc-per-node=2 \
  test/debug_moe_quantization.py --tokens 16 --hidden-size 2048 \
  --expert-hidden-size 768 --num-experts 128 --top-k 8 \
  --output results/debug-quant-qwen-shape-new
```

VS Code Remote SSH 打开服务器项目目录，选择该 Python 环境，在 Run and Debug
选择“MoE量化：模拟前向 + CUDA Graph”。配置设置 `subProcess=true`，以跟入
torchrun 的 worker；调试器暂停某个 rank 时其他 rank 可能在 NCCL 中等待。
默认进程组超时 1800 秒，需要更长时间可以传 `--timeout-seconds`。

`--show-values` 只打印最多前 4 行、前 8 列，不把整块权重拷回 CPU。
`--routing hot` 用来观察所有 Token 发向 owner0；`local` 只发向本 rank。
这两种模式要求 K≤L，以保证 Top-K 内没有重复专家。

## 6. CUDA Graph 与调试显存

权重量化/导入、scale 校验、文件 I/O、首次 JIT 都在 capture 前完成。
图捕获固定 shape、地址和 Kernel 拓扑；每次用 `copy_` 改输入和路由内容。
替换权重/scale 的存储地址或改变布局，需要重新捕获，不能直接复用旧图。

调试入口为了对照，**同时保留原 BF16、FP8、显式解量化 BF16 权重**；
这不是最小显存部署。输出的 `expert_storage_reduction` 只比较“专家权重张量的理论
持有字节”，不代表进程显存降低比例。

相同专家矩阵从 BF16 的每元素 2 字节变成 FP8 的 1 字节，再加 FP32 scale，
大矩阵的专家存储通常接近减半。row scale 的占比随输入维 I 增大而减少。
vLLM 当前仍先加载 BF16 基座再替换专家，因此未消除首次加载峰值。

学习脚本使用独立 CUDA Graph，不调用 torch.compile；这验证的是 MoE 边界和
回放行为，不代替整模型 compile+PIECEWISE 的兼容性验证。捕获 NCCL 后沿用
已有测试“落盘、同步、`os._exit`”的退出边界，不证明引擎正常销毁流程。

## 7. 正确性证据与简历写法

必须分开两个问题：

- **后端是否正确执行同一份量化权重？** 与显式解量化后的相同权重比较。
- **量化后模型质量是否足够？** 与原 BF16 模型比较任务质量、困惑度等。

当前已完成第一个问题的所列回归：SM89 上 EP2/EP4 共 258 条按 rank 的 Graph
回放记录，对相同量化权重的 BF16 路径逐值一致；含 row/block scale、Top1/2/8、
空来源/零权重、倾斜路由、尾 block 和 Qwen 专家尺寸。
独立 Torch Reference 的 GEMM/激活实现不同，入口以 atol=rtol=0.02 检查；它不要求
与自定义 Kernel 逐值一致。同量化权重的优化 BF16 基线则固定要求 atol=rtol=0。

原始证据见[SM89量化验收报告](reports/quantization-sm89-20261203/README.md)。
尚未验收整模型量化质量、修复后的真实 vLLM 量化服务、量化性能以及其他设备/编译器。

可用简历表述：

> 实现 MoE 专家 W8A16 量化适配，支持 E4M3FN 权重、显式通道/分块 scale 与按
> EP Rank 保存的专家 checkpoint；在 Triton grouped GEMM 内融合权重解量化，保持
> BF16 激活及 NCCL 通信协议，支持 CUDA Graph 回放；在 RTX4090 的 EP2/EP4
> 回归中，相对相同量化权重的显式 BF16 路径，258 条回放记录逐值一致。

不要把上述结果写成“整模型无损量化”“显存整体减半”或“FP8 推理加速已验证”。
面试时重点能解释 scale 的轴、gate/up 拼接、舍入边界、Graph 地址约束，以及
“实现误差”和“量化损失”的区别。

## 8. 本次入口验证

本次新增入口的实际命令、逐 rank 结果与验证范围记录在
[debug-moe-features-20261204](reports/debug-moe-features-20261204/README.md)。
入口用于学习和功能检查，未新增性能测量；性能结论仍以对应历史报告为准。
