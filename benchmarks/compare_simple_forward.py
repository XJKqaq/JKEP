"""固定容量原版与学习版配对对照；相同输入/Kernel，计时不含校验或 JIT。

torchrun --standalone --nproc-per-node=2 benchmarks/compare_simple_forward.py --output results/simple.json
"""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 4, 32])
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--expert-hidden-size", type=int, default=768)
    parser.add_argument("--num-experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if (any(not 1 <= n <= 256 for n in args.tokens) or args.hidden_size < 2
            or args.hidden_size % 2 or args.expert_hidden_size < 1
            or not 1 <= args.top_k <= args.num_experts
            or min(args.warmup, args.repeats, args.layers) < 1):
        parser.error("require N in [1,256], positive even H, positive F/warmup/repeats/layers and 1<=K<=E")
    output = Path(args.output)
    if output.exists():
        parser.error(f"output already exists: {output}")

    import torch
    import torch.distributed as dist
    from jkep.model.deduplicated_moe import ep_forward
    from jkep.model.moe_simple import ep_forward_simple
    from jkep.model.contracts import validate_inputs
    from jkep.distributed.topology import ExpertParallelTopology

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dist.init_process_group("nccl", timeout=timedelta(seconds=300))
    try:
        rank, size = dist.get_rank(), dist.get_world_size()
        if args.num_experts % size:
            raise ValueError(f"E={args.num_experts} must be divisible by EP={size}")
        h, f, local = args.hidden_size, args.expert_hidden_size, args.num_experts // size
        torch.manual_seed(731 + rank)
        up = (torch.randn(local, 2 * f, h, device="cuda") * .02).bfloat16()
        down = (torch.randn(local, h, f, device="cuda") * .02).bfloat16()
        records = []
        with torch.no_grad():
            for n in args.tokens:
                torch.manual_seed(195 + rank + n)
                x = torch.randn(n, h, device="cuda").bfloat16()
                ids = torch.topk(torch.randn(n, args.num_experts, device="cuda"), args.top_k, -1).indices.int()
                weights = torch.softmax(torch.randn(n, args.top_k, device="cuda"), -1)
                validate_inputs(x, ids, weights, up, down, ExpertParallelTopology(args.num_experts, size, rank))

                def original():
                    return ep_forward(x, ids, weights, up, down, dist.group.WORLD,
                                      fixed_capacity=n, validate=False)[0]

                def simple():
                    return ep_forward_simple(x, ids, weights, up, down, dist.group.WORLD, n)

                torch.testing.assert_close(simple(), original(), atol=0, rtol=0)
                for _ in range(args.warmup):
                    original()
                    simple()
                torch.cuda.synchronize()
                samples = {"original": [], "simple": []}
                for repeat in range(args.repeats):
                    # 所有 Rank 采用相同 AB/BA 顺序；同步仅在测量边界和样本归约。
                    order = [("original", original), ("simple", simple)]
                    if repeat % 2:
                        order.reverse()
                    for name, run in order:
                        dist.barrier()
                        torch.cuda.synchronize()
                        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        start.record()
                        for _ in range(args.layers):
                            result = run()
                        end.record()
                        end.synchronize()
                        elapsed = torch.tensor(start.elapsed_time(end) / args.layers, device="cuda")
                        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                        samples[name].append(elapsed.item())
                        del result
                original_ms = statistics.median(samples["original"])
                simple_ms = statistics.median(samples["simple"])
                row = dict(tokens=n, batch_size=n, seq_len=1, capacity=n,
                           original_ms=original_ms, simple_ms=simple_ms,
                           simple_over_original=simple_ms / original_ms,
                           samples_ms=samples,
                           communication_payload_bytes_per_rank_including_self=size * n * (4 * h + 8 * args.top_k))
                records.append(row)
                if rank == 0:
                    print(json.dumps({k: v for k, v in row.items() if k != "samples_ms"}), flush=True)
        devices = [None] * size
        dist.all_gather_object(devices, torch.cuda.get_device_name())
        if rank == 0:
            report = dict(
                timestamp=datetime.now(timezone.utc).isoformat(), hidden_size=h, expert_hidden_size=f,
                num_experts=args.num_experts, top_k=args.top_k, ep_size=size, dtype="bfloat16",
                chunk_size=None, devices=devices, visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                torch=torch.__version__, cuda=torch.version.cuda, nccl=torch.cuda.nccl.version(),
                seed_weights=731, seed_inputs=195, warmup=args.warmup, repeats=args.repeats,
                layers_per_sample=args.layers,
                statistic="median of per-repeat maximum-rank CUDA Event ms/forward; alternating AB/BA",
                scope="eager full EP including allocations and CPU launch gaps; excludes validation, JIT and initialization",
                results=records,
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x") as handle:
                json.dump(report, handle, indent=2)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
