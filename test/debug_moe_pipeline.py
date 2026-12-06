"""学习双缓冲流水线：模拟输入 -> 分块 NCCL/专家计算 -> CUDA Graph。

torchrun --standalone --nproc-per-node=2 test/debug_moe_pipeline.py --show-values
默认 N32/Chunk8，两个缓冲区交替处理四个 Chunk；无 vLLM、无真实模型、无 TP/DP 子组。
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _moe_debug import (
    add_arguments, capture_forward, compare, finish, initialize, make_inputs,
    make_weights, profile_replay, quantization_error, run, show_tensor, validate_arguments,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser, tokens=32)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--pipeline-budget-mib", type=int, default=1024, help="两个 slot 显式张量的预算，不是进程总显存")
    parser.add_argument("--serial", action="store_true", help="相同分块/双slot，关闭重叠以学习对照")
    parser.add_argument("--quantization", choices=("none", "row", "block"), default="none",
                        help="显式开启 W8A16+流水线；row/block 指 scale 布局")
    parser.add_argument("--block-shape", nargs=2, type=int, default=(128, 128), metavar=("BO", "BI"))
    parser.add_argument("--measure-quantization-error", action="store_true",
                        help="额外报告相对原 BF16 专家输出的误差，不作为模型质量验收")
    args = parser.parse_args()
    validate_arguments(parser, args)
    if min(args.chunk_size, args.pipeline_budget_mib) < 1:
        parser.error("chunk-size 和 pipeline-budget-mib 必须为正整数")
    if min(args.block_shape) < 1:
        parser.error("block-shape 必须为正整数")
    if args.measure_quantization_error and args.quantization == "none":
        parser.error("measure-quantization-error 需要开启 quantization=row/block")

    import torch
    import torch.distributed as dist
    from experiments.workspace_reuse.core import ep_forward
    from experiments.workspace_reuse.pipeline import ChunkPipeline
    from reference.moe import ep_forward_reference

    device, rank, p, sizes = initialize(args)
    group, capacity = dist.group.WORLD, max(1, max(sizes))
    with torch.no_grad():
        up, down = make_weights(args, rank, p, device)
        original_up, original_down = up, down
        reference_up, reference_down = up, down
        quantized_bytes = None
        if args.quantization != "none":
            from experiments.workspace_reuse.quantization import dequantize_reference, quantize_bounded
            from debug_moe_quantization import quantize_block_for_demo

            quantizer = quantize_bounded if args.quantization == "row" else (
                lambda value: quantize_block_for_demo(value, tuple(args.block_shape))
            )
            # 准备阶段量化；图中只读固定FP8权重和scale，通信仍使用原BF16/FP32协议。
            up, down = quantizer(original_up), quantizer(original_down)
            reference_up, reference_down = dequantize_reference(up), dequantize_reference(down)
            quantized_bytes = up.storage_bytes + down.storage_bytes
        x, ids, weights = make_inputs(args, rank, p, sizes, device, args.seed)
        # 断点 P1：创建两个独立 slot 和通信流；本地专家完整，权重不做 TP 切分。
        pipeline = ChunkPipeline(args.hidden_size, args.expert_hidden_size, args.top_k,
                                 args.num_experts // p, p, args.chunk_size, device,
                                 budget_bytes=args.pipeline_budget_mib * 1024**2,
                                 overlap=not args.serial)
        for name, value in (("x [来源顺序]", x), ("expert_ids [未展开Top-K]", ids),
                            ("routing_weights", weights), ("w13 [完整本地专家]", up.values if quantized_bytes else up),
                            ("w2", down.values if quantized_bytes else down)):
            show_tensor(name, value, values=args.show_values)
        if quantized_bytes:
            show_tensor("w13_scale", up.scales, values=args.show_values)
            show_tensor("w2_scale", down.scales, values=args.show_values)
        for index, slot in enumerate(pipeline.slots):
            print(f"[rank {rank}] slot{index}: send={tuple(slot['ws'].send.shape)} uint8, "
                  f"partials={tuple(slot['ws'].partials.shape)} BF16, "
                  f"restore={tuple(slot['ws'].restore.shape)} int64", flush=True)

        def forward_pipeline():
            # 断点 P2：F11 -> pipeline.forward -> launch_forward -> compute/combine。
            # sizes 是所有 rank 一致的 Host 元组；决定统一轮数，空来源也参与。
            return pipeline.forward(x, ids, weights, up, down, group, sizes)

        graph, output, capture_stream = capture_forward(forward_pipeline, args.warmup)
        records = []
        for replay in range(args.replays):
            for dst, src in zip((x, ids, weights), make_inputs(args, rank, p, sizes, device, args.seed + replay + 1)):
                dst.copy_(src)
            graph.replay()  # 断点 P3：回放不进入 Python；用预热阶段观察 Stream/Event 编排。
            baseline = ep_forward(x, ids, weights, reference_up, reference_down, group, capacity)
            record = dict(replay=replay, whole_forward=compare(output, baseline))
            if quantized_bytes:
                # 复用同一双slot，Graph回放已经join通信流；此调用只做图外数值对照。
                # 相同分块/Tile，隔离量化Kernel；整批对照另检查分块和恢复索引。
                same_chunks = pipeline.forward(x, ids, weights, reference_up, reference_down, group, sizes)
                record["same_chunks_dequantized_bf16"] = compare(output, same_chunks)
            if not args.skip_torch_reference:
                reference, _ = ep_forward_reference(x, ids, weights, reference_up, reference_down, group)
                record["independent_torch"] = compare(output, reference, atol=0.02, rtol=0.02)
            if args.measure_quantization_error:
                original = ep_forward(x, ids, weights, original_up, original_down, group, capacity)
                record["quantization_vs_original_bf16"] = quantization_error(output, original)
            records.append(record)
        if args.profile:
            profile_replay(graph, "DEBUG_SERIAL_GRAPH" if args.serial else "DEBUG_PIPELINE_GRAPH")
        show_tensor("output [恢复来源顺序]", output, values=args.show_values)
        finish(args, dict(feature="serial_chunks" if args.serial else "pipeline",
                          source_rows=sizes, chunk_size=args.chunk_size,
                          rounds=max(1, (max(sizes) + args.chunk_size - 1) // args.chunk_size),
                          slots=len(pipeline.slots), explicit_slot_bytes=pipeline.storage_bytes,
                          records=records, baseline_parity_required="exact",
                          quantization=args.quantization, fp8_with_scale_bytes=quantized_bytes,
                          debug_retains_bf16_copies=quantized_bytes is not None,
                          model_quality_measured=False,
                          attention_and_kv_cache_included=False))


if __name__ == "__main__":
    run(main)
