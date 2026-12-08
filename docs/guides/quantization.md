# FP8 W8A16

实现：[权重准备](../../jkep/backends/quantization.py)、
[量化 GEMM](../../jkep/backends/quantized_gemm.py)、
[权重文件](../../jkep/backends/fp8_checkpoint.py)。

专家权重保存为 E4M3FN，激活和中间结果保持 BF16，路由权重保持 FP32。
Kernel 读取 FP8 后，先按明确的乘法 scale 解量化为 BF16，再执行 dot，FP32 累加。
量化准备和 sidecar 加载必须在 CUDA Graph capture 之前完成。

## 格式

- `values[L,O,I]`：连续 E4M3FN，每个 rank 保存自己的完整专家。
- row/channel scale：FP32 `[L,O]`。
- block scale：FP32 `[L,ceil(O/BO),ceil(I/BI)]`，block shape 为 `(BO,BI)`。
- 加载适配还支持 tensor、expert 和 gate/up 独立 scale；必须显式声明布局和乘/除约定。
- FP8 variant 替换原 BF16 Parameter，并注册 scale，不保留额外的整矩阵 BF16 副本。

`quantize_bounded` 限制准备阶段的 FP32 临时行数。`dequantize_weights` 为权重检查提供
显式还原，不在 FP8 推理热路径中执行。没有单独的 `fp8_reference` 运行 variant。

## 示例

两张空闲 NVIDIA GPU，从仓库根目录运行：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  examples/debug_moe_quantization.py --scale-layout row --show-values

CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  examples/debug_moe_quantization.py --scale-layout block --block-shape 128 128

CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  examples/debug_moe_pipeline.py --quantization block --block-shape 128 128
```

第三条将 FP8 专家和双 slot 调度组合用于模拟单层；完整引擎仍分别选择 variant。
示例输出的存储压缩率仅统计专家 FP8 values 和 scales，不代表进程显存或模型质量。

## 权重 Sidecar

`--save-experts /path/to/sidecars` 保存并重新加载示例权重。
实际引擎通过实验入口的 `--variant fp8 --fp8-experts /path/to/sidecars` 加载已有权重，
或通过 `--save-fp8-experts` 保存准备后的权重。文件包含专家放置、shape 和 scale 信息，
加载时核对 EP rank/size；不根据文件名猜测 scale 语义。

从 Hugging Face FP8 模型导出可用：

```bash
python -m jkep.backends.export_fp8_experts --help
```
