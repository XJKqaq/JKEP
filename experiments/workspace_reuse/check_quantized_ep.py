"""量化专家的 NCCL + CUDA Graph 数值/生命周期检查，不采集性能。

EP=1/2/4，均匀专家放置。两次固定容量 A2A、BF16 Token 和 FP32 routing
保持原协议；仅本地权重读法改变。各 rank 按同一 cases 顺序进入 collective。
"""

import argparse
import json
import os
import sys
import traceback
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from experiments.workspace_reuse.core import ep_forward
from experiments.workspace_reuse.fp8_checkpoint import (
    load_expert_checkpoint,
    save_expert_checkpoint,
)
from experiments.workspace_reuse.quantization import (
    adapt_fp8_weight,
    assert_quantized_close,
    dequantize_reference,
    quantize_bounded,
)
from jkep.model.moe_simple import ep_forward_simple
from reference.moe import ep_forward_reference


def _fixture_weight(q, block):
    if block is None:
        return q
    bo, bi = block
    a, b, d = q.shape
    scales = (
        torch.rand(a, (b + bo - 1) // bo, (d + bi - 1) // bi, device="cuda") * 0.5
        + 0.75
    ) * q.scales.mean()
    return adapt_fp8_weight(q.values, scales, scale_layout="block", block_shape=block)


def _inputs(seed, rank, local_n, h, e, k, l):
    torch.manual_seed(seed + rank)
    x = (torch.randn(local_n, h, device="cuda") * 0.5).bfloat16()
    ids = torch.topk(torch.randn(local_n, e, device="cuda"), k, -1).indices.int()
    if seed % 3 == 0:
        ids.remainder_(l)  # 全部发送给 owner0；其余 owner 为空。
    w = torch.softmax(torch.randn(local_n, k, device="cuda"), -1)
    if seed % 3 == 1:
        w.zero_()
    return x, ids, w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expert-dir", type=Path, help="replay existing per-rank sidecars read-only"
    )
    parser.add_argument("--case", type=int, choices=range(7))
    parser.add_argument("--layout", choices=("row", "block"))
    parser.add_argument(
        "--exact",
        action="store_true",
        help="require exact parity with the explicit BF16 path",
    )
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dist.init_process_group(
        "nccl",
        timeout=timedelta(seconds=120),
        device_id=torch.device("cuda", torch.cuda.current_device()),
    )
    rank, p = dist.get_rank(), dist.get_world_size()
    group = dist.group.WORLD
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    records = []
    cases = [
        (0, 66, 95, 1, 8),
        (1, 66, 95, 1, 8),
        (7, 66, 95, 2, 8),
        (16, 66, 95, 8, 8),
        (16, 2048, 768, 8, 128),
        (128, 2048, 768, 8, 128),
        (256, 2048, 768, 8, 128),
    ]
    for case_index, (n, h, f, k, e) in enumerate(cases):
        if args.case is not None and case_index != args.case:
            continue
        if e % p:
            raise ValueError(f"E={e} must be divisible by EP={p}")
        # 空来源 rank0，其他来源保持活动，所有 rank 的容量仍相同。
        local_n = 0 if case_index == 2 and rank == 0 and p > 1 else n
        l, c = e // p, max(n, 1)
        shapes = ((l, 2 * f, h), (l, h, f))
        if args.expert_dir is None:
            torch.manual_seed(604 + rank)
            base_up, base_down = (
                quantize_bounded(
                    torch.empty(shape, device="cuda", dtype=torch.bfloat16).normal_(
                        std=std
                    )
                )
                for shape, std in zip(shapes, (h**-0.5, f**-0.5))
            )
        for block in (None, (128, 128) if h == 2048 else (17, 19)):
            layout = "row" if block is None else "block"
            if args.layout is not None and layout != args.layout:
                continue

            # 文件往返也用于实际执行；每个测试层名唯一，元数据严格匹配 rank。
            name = f"case{case_index}.{layout}"
            directory = args.expert_dir or args.output / "experts"
            if args.expert_dir is None:
                save_expert_checkpoint(
                    directory,
                    name,
                    rank,
                    p,
                    _fixture_weight(base_up, block),
                    _fixture_weight(base_down, block),
                )
            qu, qd = load_expert_checkpoint(
                directory,
                name,
                rank,
                p,
                device=f"cuda:{torch.cuda.current_device()}",
                expected_shapes=shapes,
            )
            if (qu.block_shape, qd.block_shape) != (block, block):
                raise ValueError(f"sidecar {name} must use {block=}")
            du, dd = dequantize_reference(qu), dequantize_reference(qd)

            input_shape = (rank, local_n, h, e, k, l)
            x, ids, w = _inputs(712, *input_shape)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    ep_forward(x, ids, w, qu, qd, group, c)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                actual = ep_forward(x, ids, w, qu, qd, group, c)
            for seed in (713, 714, 715):
                for dst, src in zip((x, ids, w), _inputs(seed, *input_shape)):
                    dst.copy_(src)
                graph.replay()
                expected = ep_forward_simple(x, ids, w, du, dd, group, c)
                print(
                    json.dumps(
                        {
                            "rank": rank,
                            "case": case_index,
                            "n": local_n,
                            "block": block,
                            "seed": seed,
                        }
                    ),
                    flush=True,
                )
                # Top-K 归约存在相消，绝对项独立于相对 ULP；不同于模型质量门限。
                try:
                    metrics = (
                        assert_quantized_close(actual, expected, atol=0, rtol=0)
                        if args.exact
                        else assert_quantized_close(actual, expected, atol=1e-3)
                    )
                except AssertionError as exc:
                    (args.output / f"failure-rank{rank}.json").write_text(
                        json.dumps(
                            {
                                "rank": rank,
                                "ep_size": p,
                                "case": case_index,
                                "layout": layout,
                                "seed": seed,
                                "experts": str(directory),
                                "error": str(exc),
                            },
                            indent=2,
                        )
                    )
                    raise
                if h < 2048:
                    reference, _ = ep_forward_reference(x, ids, w, du, dd, group)
                    torch.testing.assert_close(actual, reference, atol=0.02, rtol=0.02)
                records.append(
                    dict(
                        n=local_n,
                        capacity=c,
                        h=h,
                        f=f,
                        e=e,
                        k=k,
                        block=block,
                        seed=seed,
                        **metrics,
                    )
                )
            torch.cuda.synchronize()
            # 普通前向不缓存 scratch；Graph 持有捕获时分配的地址。
            del graph, actual, stream, qu, qd, du, dd
    report = {
        "status": "pass",
        "rank": rank,
        "ep_size": p,
        "expert_dir": str(args.expert_dir) if args.expert_dir else None,
        "exact_required": args.exact,
        "records": records,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "performance_measured": False,
    }
    (args.output / f"rank{rank}.json").write_text(json.dumps(report, indent=2))
    dist.barrier()
    if rank == 0:
        (args.output / "summary.json").write_text(
            json.dumps(
                {
                    "status": "pass",
                    "ranks": p,
                    "records_per_rank": len(records),
                    "graph_replays_per_record": 1,
                },
                indent=2,
            )
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except BaseException:  # noqa: BLE001 -- torchrun must terminate all ranks on a failure
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
