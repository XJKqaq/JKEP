# FP8 专家权重适配（W8A16）

R1独立workspace缓存已删除；量化直接使用 `--variant fp8`，前向临时缓冲由CUDA Graph捕获管理。

本实验只改变 MoE 本地专家的权重存储/读取：FP8 E4M3FN 权重，BF16 激活，
Kernel 内解量化为 BF16，再用 BF16 Tensor Core 和 FP32 累加。
Router、Token 打包、两次 NCCL All-to-All、Top-K 归约及通信 dtype 保持原协议。
不把这条路径称为原生 W8A8 或 FP8 激活计算。

Prefill 使用 torch.compile + PIECEWISE CUDA Graph；decode 使用 FULL Graph。
权重导入、数值校验、文件 I/O 和首次编译必须在 capture 前完成。

## 权重与 scale

`FP8Weight` 描述本 rank 的连续权重 `[L,O,I]`。L 是本地专家数；gate/up 的
O=2F，前 F 行 gate、后 F 行 up；down 的 O=H、I=F。

`adapt_fp8_weight` 显式接收以下布局，不根据 Tensor 形状猜测：

- `tensor`：一个标量覆盖所有权重。
- `expert`：`[L]` 或 `[L,1]`，每专家一个 scale。
- `channel`：`[L,O]` 或 `[L,O,1]`，每输出通道一个 scale。
- `gate_up`：`[L,2]`，每专家 gate 和 up 各一个 scale。
- `block`：`[L,ceil(O/BO),ceil(I/BI)]`，同时给出 `(BO,BI)`。

前四种在准备阶段转换为连续 `[L,O]` FP32 scale。分块 scale 保持三维，Kernel
逐 K 子块读取，不展开整个 BF16 权重。分块路径使用固定单级流水，避免额外
scale 矩阵让原 BF16 配置超过设备 shared memory 上限；尚未做性能调优。

统一语义为 `W_bf16 = BF16(FP32(W_fp8) * scale)`。只有显式传
`scale_convention="divide"` 才取倒数。HF/vLLM 规范 block FP8 的
`weight_scale_inv` 在这个格式中是乘法反量化因子，不能见到 inv 就再取倒数。

导入会校验 shape、dtype、device、连续性以及有限/正 scale；拒绝 E5M2、FNUZ、
NaN/Inf、零/负 scale 和未声明的布局。零权重行的本实验量化器使用 scale=1。

## 专家 sidecar 与 vLLM

sidecar 是每层、每 EP rank 一个 safetensors，包含 `w13/w2` FP8 字节及其 scale，
元数据记录层名、EP rank/size、分块大小和乘法 scale 语义。文件往返不再量化。
加载时检查层名、拓扑及 `[L,2F,H]/[L,H,F]`，拒绝误用其他 rank/shape 的文件。

在 jkep 目录运行，四卡示例（GPU 号按实际空闲资源填写）：

```bash
python experiments/prefill_piecewise/run.py \
  --model /path/to/BF16-Qwen3-MoE --mode hybrid \
  --gpus 0,1,2,3 --tp 2 --dp 2 \
  --variant fp8 --save-fp8-experts /path/to/new-sidecars \
  --check-only --cases prefill_b1_s16 decode_b4 \
  --output results/new-fp8-save

python experiments/prefill_piecewise/run.py \
  --model /path/to/BF16-Qwen3-MoE --mode hybrid \
  --gpus 0,1,2,3 --tp 2 --dp 2 \
  --variant fp8 --fp8-experts /path/to/new-sidecars \
  --check-only --cases prefill_b1_s16 decode_b4 \
  --output results/new-fp8-load
```

将 `--variant fp8` 换为 `fp8_reference`，可用同一 sidecar 显式解量化后计算。
该对照保留 BF16 专家，不能代表 FP8 存储节省。默认不启用这些实验选项。

**范围：**目前仍先由 vLLM 加载 BF16 基座，再在准备阶段替换 routed expert
Parameter；Attention/embedding 等继续使用 BF16。此接口支持量化 MoE 专家，
尚未实现整个量化模型在 vLLM 中的直接加载，也没有消除加载 BF16 的峰值显存。
不能据此声称 FP8 模型启动时只需稳态显存。

## 从本地 HF FP8 checkpoint 导出

```bash
python -m experiments.workspace_reuse.export_fp8_experts \
  --model /path/to/local-Qwen3-FP8 --output /path/to/new-sidecars \
  --ep-size 4
```

转换器只读本地文件。支持 `qwen3_moe`、`quant_method=fp8`、每专家独立
`gate_proj/up_proj/down_proj.weight` 的 `[O,I]` E4M3FN，以及每投影标量 scale
或 block scale。支持单个 safetensors 或其 weight_map 分片索引。
按 `owner=expert//L` 导出连续专家，gate/up 分别保留 scale；不合并为一个 scale
进行重新量化。分块 gate/up 拼接要求 F 能被 BO 整除。

不支持 packed 专家、GPTQ/AWQ/INT4、compressed-tensors/MXFP8、激活量化和
非线性专家放置；这些格式明确报错。Attention 权重不被复制到 sidecar 中。
生产 checkpoint 还需要逐模型验证；合成文件的格式测试不等于模型质量验证。

## 正确性口径

三个问题分开验证：

1. 格式与解量化：FP8 原始字节、scale、专家/分支顺序及显式解量化权重精确一致。
2. 计算实现：同量化权重的 Kernel 与显式 BF16 解量化路径比较，记录 exact 和
   最大差值。gate/up 有多次 BF16 舍入，使用 atol=1e-5、rtol=0.016；Top-K
   归约相消测试的绝对项为 1e-3。单卡另外以独立 FP64 down matmul 检查 FP32
   输出，归一化随机 fixture 的 atol/rtol 均为 1e-5。
3. 量化质量：量化模型与原始 BF16 模型之间的 logits、任务质量/困惑度，需要
   独立模型评估。本轮格式或 Kernel 通过不能替代该评估。

**RTX 4090 回归请加 `--exact`。** 此选项对同量化权重的两条实现要求逐值一致，
不要求相对原 BF16 权重或 FP64 oracle 逐值一致。Triton 3.7.1 在旧 FP8 路径上
为 dot 操作数选择了与显式 BF16 路径不同的布局。现在在乘 scale 后显式固定
BF16 舍入边界，未更改容差。验证记录及原高尺度 sidecar 重放方式见
[4090 数值回归](../../reports/quantization-sm89-20261203/README.md)。升级编译器或更换设备后须重新验证。

从 jkep 运行检查：

```bash
CUDA_VISIBLE_DEVICES="" python -m unittest \
  experiments.workspace_reuse.test_quantization -v

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m \
  experiments.workspace_reuse.check_quantized_gemm --exact

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m \
  experiments.workspace_reuse.check_quantized_gemm --block 128 128 --exact

CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=. OMP_NUM_THREADS=1 \
  torchrun --standalone --nproc-per-node=2 -m \
  experiments.workspace_reuse.check_quantized_ep --exact --output results/new-fp8-ep2
```

独立GraphSlots管理器已删除，Graph由vLLM管理。专家权重与scale在capture前准备；
本实验不提供独立权重热更新/版本检测接口。替换地址或布局时需通过框架重建图或重启引擎。
