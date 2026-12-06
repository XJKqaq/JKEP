"""R4 局部配对基准：未融合操作组 vs 融合Kernel；不测整个MoE。

只包含两组操作：ID整理，以及Token/权重/逆索引搬运。排序、通信、GEMM、
输入生成、正确性检查、编译和capture均不计入稳态耗时。
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def summarize(samples):
    ordered = sorted(samples)

    def percentile(q):
        index = q * (len(ordered) - 1)
        low = int(index)
        return ordered[low] + (
            ordered[min(low + 1, len(ordered) - 1)] - ordered[low]
        ) * (index - low)

    return dict(
        median=statistics.median(samples),
        p10=percentile(0.1),
        p90=percentile(0.9),
        samples=samples,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[16, 64, 128, 256])
    parser.add_argument(
        "--routing", choices=("uniform", "hot"), nargs="+", default=["uniform", "hot"]
    )
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--num-experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument(
        "--ep-size",
        type=int,
        default=4,
        help="simulated receive layout; one GPU, no collective",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=80)
    parser.add_argument("--unroll", type=int, default=16)
    parser.add_argument(
        "--profile", choices=("none", "systems", "compute"), default="none"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        min(
            args.hidden_size,
            args.num_experts,
            args.top_k,
            args.ep_size,
            args.warmup,
            args.repeats,
            args.unroll,
        )
        < 1
    ):
        parser.error("dimensions/counts must be positive")
    if (
        args.hidden_size % 2
        or args.num_experts % args.ep_size
        or args.top_k > args.num_experts // args.ep_size
    ):
        parser.error("even H, E divisible by P, K<=E/P required")
    if any(not 1 <= n <= 256 for n in args.tokens):
        parser.error("tokens must be 1..256")
    if args.output.exists():
        parser.error("output must be a new file")
    import torch
    import triton
    from experiments.workspace_reuse.metadata import (
        local_ids_kernel,
        gather_metadata_kernel,
    )
    from jkep.kernels.dedup_triton import (
        _gather_rows_kernel,
        _block_h,
        split_owner_rows,
    )

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    p, h, k, l = (
        args.ep_size,
        args.hidden_size,
        args.top_k,
        args.num_experts // args.ep_size,
    )
    rows = []
    for n in args.tokens:
        for route in args.routing:
            torch.manual_seed(781 + n)
            u, r = p * n, p * n * k
            # Byte-packed receive message: BF16 tokens | int32 IDs | FP32 weights.
            # The views keep the actual message stride; contiguous inputs would hide copy cost.
            raw = torch.empty(u, 2 * h + 8 * k, device=device, dtype=torch.uint8)
            received, ids, weights = split_owner_rows(raw, h, k, torch.bfloat16)
            received.copy_(torch.randn(u, h, device=device, dtype=torch.bfloat16))
            sample_ids = (
                torch.randn(u, args.num_experts, device=device)
                .topk(k, -1)
                .indices.int()
            )
            if route == "hot":
                sample_ids.copy_(
                    torch.randn(u, l, device=device).topk(k, -1).indices.int()
                )
            valid = (
                sample_ids < l
            )  # Model owner0's valid branches, other slots are -1/0.
            ids.copy_(torch.where(valid, sample_ids, -1))
            weights.copy_(
                torch.where(
                    valid, torch.softmax(torch.randn(u, k, device=device), -1), 0
                )
            )
            local = torch.where(ids.reshape(-1) >= 0, ids.reshape(-1).long() % l, -1)
            origin = torch.argsort(local, stable=True)  # Excluded from BOTH candidates.
            begin = int((local < 0).sum())
            offsets = torch.tensor([begin], device=device, dtype=torch.int64)
            packed = torch.empty(r, h, device=device, dtype=torch.bfloat16)
            packed_weights = torch.empty(r, device=device)
            position = torch.empty(r, device=device, dtype=torch.int64)
            local_out = torch.empty(r, device=device, dtype=torch.int64)
            ids_out = torch.empty(r, device=device, dtype=torch.int32)
            bh = _block_h(h)

            def ids_unfused():
                flat = ids.reshape(-1).long()
                return torch.where(flat >= 0, flat % l, -1), ids.contiguous()

            def ids_fused():
                local_ids_kernel[(triton.cdiv(r, 256),)](
                    ids, local_out, ids_out, r, k, ids.stride(0), l, 256
                )
                return local_out, ids_out.view(u, k)

            def gather_unfused():
                out = torch.empty(r, h, device=device, dtype=torch.bfloat16)
                _gather_rows_kernel[(r, triton.cdiv(h, bh))](
                    received,
                    origin,
                    offsets,
                    out,
                    received.stride(0),
                    h,
                    k,
                    bh,
                    num_warps=4,
                )
                w = weights.reshape(-1).index_select(0, origin).contiguous()
                pos = torch.empty_like(origin)
                pos[origin] = torch.arange(r, device=device)
                return out, w, pos

            def gather_fused():
                gather_metadata_kernel[(r, triton.cdiv(h, bh))](
                    received,
                    weights,
                    origin,
                    offsets,
                    packed,
                    packed_weights,
                    position,
                    received.stride(0),
                    weights.stride(0),
                    h,
                    k,
                    bh,
                    num_warps=4,
                )
                return packed, packed_weights, position

            functions = dict(
                ids_unfused=ids_unfused,
                ids_fused=ids_fused,
                gather_unfused=gather_unfused,
                gather_fused=gather_fused,
            )

            def check(outputs):
                for left, right in zip(outputs["ids_unfused"], outputs["ids_fused"]):
                    torch.testing.assert_close(left, right, atol=0, rtol=0)
                for index, (left, right) in enumerate(
                    zip(outputs["gather_unfused"], outputs["gather_fused"])
                ):
                    # Padding prefix of packed tokens is intentionally unwritten in both kernels.
                    torch.testing.assert_close(
                        left[begin:] if index == 0 else left,
                        right[begin:] if index == 0 else right,
                        atol=0,
                        rtol=0,
                    )

            check({name: fn() for name, fn in functions.items()})
            for fn in functions.values():
                for _ in range(args.warmup):
                    fn()
            torch.cuda.synchronize()
            if args.profile == "compute":
                # Standalone launches for counter collection: no NCCL/graph replay deadlock.
                torch.cuda.profiler.start()
                for name, fn in functions.items():
                    with torch.cuda.nvtx.range("R4_" + name):
                        result = fn()
                torch.cuda.synchronize()
                torch.cuda.profiler.stop()
                rows.append(
                    dict(tokens=n, routing=route, exact=True, profiling_only=True)
                )
                continue
            graphs, outputs, streams = {}, {}, []
            for name, fn in functions.items():
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        fn()
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    for _ in range(args.unroll):
                        outputs[name] = fn()
                graphs[name] = graph
                streams.append(stream)
            for graph in graphs.values():
                for _ in range(args.warmup):
                    graph.replay()
            torch.cuda.synchronize()
            check(outputs)
            samples = {name: [] for name in graphs}
            if args.profile == "systems":
                torch.cuda.profiler.start()
                for name, graph in graphs.items():
                    with torch.cuda.nvtx.range("R4_" + name):
                        for _ in range(3):
                            graph.replay()
                        torch.cuda.synchronize()
                torch.cuda.profiler.stop()
            else:
                names = list(graphs)
                for repeat in range(args.repeats):
                    order = names[repeat % len(names) :] + names[: repeat % len(names)]
                    if repeat % 2:
                        order.reverse()
                    for name in order:
                        torch.cuda.synchronize()
                        start, end = (
                            torch.cuda.Event(enable_timing=True),
                            torch.cuda.Event(enable_timing=True),
                        )
                        start.record()
                        graphs[name].replay()
                        end.record()
                        end.synchronize()
                        samples[name].append(start.elapsed_time(end) / args.unroll)
            check(outputs)
            row = dict(
                tokens=n,
                ep_size=p,
                hidden_size=h,
                top_k=k,
                capacity=n,
                unique_receive_rows=u,
                branch_capacity=r,
                valid_branches=r - begin,
                routing=route,
                exact=True,
                measurements={
                    name: summarize(values)
                    for name, values in samples.items()
                    if values
                },
            )
            rows.append(row)
            print(
                json.dumps(
                    dict(
                        tokens=n,
                        routing=route,
                        medians_us={
                            name: value["median"] * 1000
                            for name, value in row["measurements"].items()
                        },
                    )
                ),
                flush=True,
            )
            torch.cuda.synchronize()
            for graph in graphs.values():
                graph.reset()
            del graphs, outputs, streams
    report = dict(
        scope="two isolated R4 operation groups only; no full MoE, sorting, GEMM or NCCL",
        profile=args.profile,
        rows=rows,
        repeats=args.repeats,
        unroll=args.unroll,
        warmup=args.warmup,
        timing="single-GPU Graph CUDA Event ms per operation group; rotated/reversed paired order; ordered raw samples",
        environment=dict(
            torch=torch.__version__,
            triton=triton.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            visible_gpus=os.environ.get("CUDA_VISIBLE_DEVICES"),
        ),
        source_sha256={
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                Path(__file__),
                ROOT / "experiments/workspace_reuse/metadata.py",
                ROOT / "jkep/kernels/dedup_triton.py",
            ]
        },
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
