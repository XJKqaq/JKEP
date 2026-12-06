# RTX 4090：W8A16 专家计算逐值回归

2026-12-03。服务器 RTX 4090 / SM89，torch 2.13.0+cu129，Triton 3.7.1。基线是**同一份 E4M3FN 字节和 FP32 scale 显式解量化后的 BF16 专家**。通信仍为原 NCCL 路径，没有量化激活、路由权重或通信负载。

## 功能验收结论

按现有记录，**RTX 4090 / 当前软件环境下的 W8A16 MoE 后端适配功能已实现并通过所列计算回归**。
复核原始 JSON：旧高尺度用例 6 条、EP2 84 条、EP4 168 条，共 258 条按 rank 的 Graph 回放记录，
均要求 atol=rtol=0，exact=true、max_abs=0；6 组单专家对照的 SwiGLU、down BF16/FP32 也均 exact。
相对同量化权重 Reference，没有观察到后端额外计算误差。

这里验收的是量化权重的后端执行能力。FP8 权重相对原始 BF16 权重的量化损失，
以及真实整模型质量、修复后的 vLLM 服务回归、性能和其他架构/编译器版本，仍未验收。
单专家 FP32 相对 FP64 的最大差约 5.93e-6，两条实现相同；这不代表整模型量化误差为 5.93e-6。

## 先复现，再修复

- EP2 只读载入旧 `case4.block` 两个 rank 的 sidecar，H=2048、F=768、E=128、Top-8、每来源 16 tokens。seed 713 在 rank 0/1 分别有 5/6 个元素超旧容差，和历史日志一致；见 `v3-before/`。没有用归一化 fixture 替代它。
- 隔离单专家：原 row 路径 seed 713 的 down 有 3 个 BF16 元素不同。临时只把编译产物 TTGIR 中 dot 操作数的 `kWidth=4` 改为 `2`，输入、tile、权重和调用不变，该差异消失。调换 dot 操作数并转置、仅将普通 cast 改为纯 inline PTX 转换，均未消除差异。
- 实现没有修改编译器。`quantized_gemm._bf16_dot_operand` 在 scale 乘法后用非纯 inline PTX 执行相同的 round-to-nearest BF16 转换，阻止布局分析穿过 BF16 边界追溯到 8-bit load。本次编译的两条 FP8 kernel 与两个 BF16 基准 kernel 的 `kWidth` 均为 2（`gemm.jsonl`）。这个结论针对实测编译器和设备，不承诺其他架构或版本的浮点累加顺序。

## 实际验证

- `gemm.jsonl`：N=16、H=2048、F=768，row 和 128×128 block，seeds 713/714/715；SwiGLU 输出、独立 down 的 BF16 和 FP32 输出均逐值一致，FP32 对 FP64 的独立断言也通过。
- `v3-after/`：原高尺度权重、相同 EP2 拓扑和输入，3 seeds × 2 ranks 全部逐值一致。
- `ep2/`：重放已有 v4 sidecar，42 次/rank，共 84 条严格比对；`ep4/`：4 张卡重新生成本地专家，42 次/rank，共 168 条严格比对。范围含 Top-1/2/8、零来源/零权重、倾斜路由、尾 block 以及 N=128/256 的 Qwen 专家尺寸。每条是**一个 rank 的 Graph replay**，不是独立模型数。
- EP2 `check_quantized_slots`：N=0/1/8 六条输出均 exact；scale 版本变更后拒绝回放、关闭后释放 scratch。服务器 CPU `test_quantization` 8 项通过。

## 复现命令

从服务器 `jkep-simple-vllm` 目录运行，使用该环境的 Python。先确认卡空闲；下列卡号仅为当次映射。`--expert-dir` 只读，`--output` 必须指向新的目录。省略 `--expert-dir` 会生成本次拓扑的 sidecar；旧 EP2 文件不能作为 EP4 文件使用。

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=/path/to/vllm/.venv/bin/python
CUDA_VISIBLE_DEVICES=2,4 "$PY" -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m experiments.workspace_reuse.check_quantized_ep --exact --case 4 --layout block \
  --expert-dir results/quantization-adaptation-20261203-ep2-v3/experts --output results/v3-strict-new
CUDA_VISIBLE_DEVICES=0,2,3,4 "$PY" -m torch.distributed.run --standalone --nproc-per-node=4 \
  -m experiments.workspace_reuse.check_quantized_ep --exact --output results/ep4-strict-new
```

没有测整模型 logits、困惑度、启动峰值显存或延迟，未重跑 vLLM 服务；`is_pure=False` 对性能的影响也未测量。
