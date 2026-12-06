"""学习 W8A16：模拟输入 -> FP8+scale 专家 -> NCCL EP -> CUDA Graph。

torchrun --standalone --nproc-per-node=2 test/debug_moe_quantization.py --show-values
默认小尺寸，不加载 vLLM/模型；--scale-layout block 展示分块 scale。
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _moe_debug import (
    add_arguments, capture_forward, compare, finish, initialize, make_inputs,
    make_weights, profile_replay, run, show_tensor, validate_arguments,
)


def quantize_block_for_demo(weight, block_shape):
    """仅为调试生成真实 block 量化 fixture，不属于后端热路径。

    BF16 连续 [L,O,I] -> E4M3FN [L,O,I] + FP32 [L,ceil(O/BO),ceil(I/BI)]。
    每块独立 amax/448；全零块 scale=1。循环处理单块，不生成整矩阵 FP32 副本。
    """
    import torch
    from experiments.workspace_reuse.quantization import adapt_fp8_weight

    l, o, i = weight.shape
    bo, bi = block_shape
    values = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
    scales = torch.empty(l, (o + bo - 1) // bo, (i + bi - 1) // bi,
                         device=weight.device, dtype=torch.float32)
    for expert in range(l):
        for row in range(0, o, bo):
            for col in range(0, i, bi):
                block = weight[expert, row:row + bo, col:col + bi].float()
                scale = block.abs().amax() / 448
                scale = torch.where(scale == 0, torch.ones_like(scale), scale)
                scales[expert, row // bo, col // bi] = scale
                values[expert, row:row + bo, col:col + bi] = (block / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return adapt_fp8_weight(values, scales, scale_layout="block", block_shape=block_shape)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser, tokens=16)
    parser.add_argument("--scale-layout", choices=("row", "block"), default="row")
    parser.add_argument("--block-shape", nargs=2, type=int, default=(128, 128), metavar=("BO", "BI"))
    parser.add_argument("--save-experts", type=Path, help="准备阶段保存并重新加载本 rank 的 safetensors sidecar")
    args = parser.parse_args()
    validate_arguments(parser, args)
    if min(args.block_shape) < 1:
        parser.error("block-shape 必须是两个正整数")

    import torch
    import torch.distributed as dist
    from experiments.workspace_reuse.core import ep_forward
    from experiments.workspace_reuse.quantization import dequantize_reference, quantize_bounded
    from reference.moe import ep_forward_reference

    device, rank, p, sizes = initialize(args)
    group, capacity = dist.group.WORLD, max(1, max(sizes))
    with torch.no_grad():
        original_up, original_down = make_weights(args, rank, p, device)
        # 断点 Q1：量化/导入在 capture 之前完成。这里只是生成模拟专家，不做模型校准。
        quantizer = quantize_bounded if args.scale_layout == "row" else (
            lambda value: quantize_block_for_demo(value, tuple(args.block_shape))
        )
        qu, qd = quantizer(original_up), quantizer(original_down)
        if args.save_experts:
            from experiments.workspace_reuse.fp8_checkpoint import load_expert_checkpoint, save_expert_checkpoint

            save_expert_checkpoint(args.save_experts, "debug.layer0", rank, p, qu, qd)
            qu, qd = load_expert_checkpoint(args.save_experts, "debug.layer0", rank, p,
                                           device=str(device), expected_shapes=(original_up.shape, original_down.shape))
        # 断点 Q2：独立 Torch 解量化，仅供检查。调试脚本故意同时保留原权重和 Reference。
        dequant_up, dequant_down = dequantize_reference(qu), dequantize_reference(qd)
        x, ids, weights = make_inputs(args, rank, p, sizes, device, args.seed)
        for name, value in (("x [来源顺序]", x), ("expert_ids [全局编号]", ids),
                            ("routing_weights", weights), ("w13_fp8", qu.values),
                            ("w13_scale", qu.scales), ("w2_fp8", qd.values), ("w2_scale", qd.scales)):
            show_tensor(name, value, values=args.show_values)

        def forward_quantized():
            # 断点 Q3：F11 -> core.compute -> quantized_gemm.gate_up_kernel/down_kernel。
            return ep_forward(x, ids, weights, qu, qd, group, capacity)

        graph, output, capture_stream = capture_forward(forward_quantized, args.warmup)
        records = []
        for replay in range(args.replays):
            # 地址保持不变、内容改变。replay 不再执行上面的 Python forward。
            for dst, src in zip((x, ids, weights), make_inputs(args, rank, p, sizes, device, args.seed + replay + 1)):
                dst.copy_(src)
            graph.replay()  # 断点 Q4：观察 output；GPU 完成后才能 .cpu()/比较。
            expected = ep_forward(x, ids, weights, dequant_up, dequant_down, group, capacity)
            record = dict(replay=replay, same_quantized_weight=compare(output, expected))
            if not args.skip_torch_reference:
                reference, _ = ep_forward_reference(x, ids, weights, dequant_up, dequant_down, group)
                record["independent_torch"] = compare(output, reference, atol=0.02, rtol=0.02)
            records.append(record)
        if args.profile:
            profile_replay(graph, "DEBUG_W8A16_GRAPH")
        bf16_bytes = sum(t.numel() * t.element_size() for t in (original_up, original_down))
        quantized_bytes = qu.storage_bytes + qd.storage_bytes
        show_tensor("output [恢复来源顺序]", output, values=args.show_values)
        finish(args, dict(feature="W8A16", source_rows=sizes, records=records,
                          scale_layout=args.scale_layout, kernel_parity_required="exact",
                          bf16_expert_bytes=bf16_bytes, fp8_with_scale_bytes=quantized_bytes,
                          expert_storage_reduction=1 - quantized_bytes / bf16_bytes,
                          debug_retains_bf16_copies=True, model_quality_measured=False))


if __name__ == "__main__":
    run(main)
