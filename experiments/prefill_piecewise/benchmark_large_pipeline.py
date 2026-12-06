"""合成MoE大N Graph基准：整批同步、相同Chunk串行、Chunk流水线。

所有Rank相同执行顺序。时间取每轮最慢Rank，输入生成/JIT/capture/校验均不计时。
小规模探索后用新进程、反向候选顺序复测，不能只选一次最有利样本。
"""

import argparse
from datetime import timedelta
import importlib.metadata
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

import torch
import torch.distributed as dist
from experiments.workspace_reuse.core import FixedMoEBuffers
from experiments.workspace_reuse.pipeline import ChunkPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokens", nargs="+", type=int, default=[256, 512, 1024, 2048, 4096, 8192]
    )
    parser.add_argument("--chunks", nargs="+", type=int, default=[256, 512, 1024])
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--expert-hidden-size", type=int, default=768)
    parser.add_argument("--num-experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument(
        "--routing", choices=["uniform", "hot", "local"], default="uniform"
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--variant", choices=["all", "whole", "serial", "pipeline"], default="all"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be new")
    if min(*args.tokens, *args.chunks, args.repeats, args.warmup) < 1:
        parser.error("positive sizes/counts required")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dist.init_process_group("nccl", timeout=timedelta(seconds=180), device_id=device)
    rank, p = dist.get_rank(), dist.get_world_size()
    group = dist.group.WORLD
    e, h, f, k = args.num_experts, args.hidden_size, args.expert_hidden_size, args.top_k
    if e % p or k > e // p:
        raise ValueError("E divisible by EP and K<=local required")
    l = e // p
    torch.manual_seed(1701 + rank)
    up = torch.empty(l, 2 * f, h, device=device, dtype=torch.bfloat16).normal_(
        std=h**-0.5
    )
    down = torch.empty(l, h, f, device=device, dtype=torch.bfloat16).normal_(
        std=f**-0.5
    )
    report = dict(
        status="running",
        ep_size=p,
        hidden_size=h,
        expert_hidden_size=f,
        num_experts=e,
        top_k=k,
        routing=args.routing,
        triton=importlib.metadata.version("triton"),
        dtype="bfloat16",
        seed=1701,
        warmup=args.warmup,
        repeats=args.repeats,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        visible_gpus=os.environ.get("CUDA_VISIBLE_DEVICES"),
        source_sha256={
            str(path.relative_to(Path(__file__).resolve().parents[2])): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in [
                Path(__file__),
                Path(__file__).resolve().parents[1] / "workspace_reuse/core.py",
                Path(__file__).resolve().parents[1] / "workspace_reuse/pipeline.py",
                Path(__file__).resolve().parents[1]
                / "workspace_reuse/large_dispatch.py",
            ]
        },
        timing="CUDA Event single forward Graph replay, max rank each sample, rotating/reversed candidates",
        results=[],
    )
    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        if rank == 0:
            args.output.write_text(json.dumps(report, indent=2))

    save()

    def capture(fn):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            out = fn()
        for _ in range(args.warmup):
            graph.replay()
        torch.cuda.synchronize()
        return graph, out, side

    for n in args.tokens:
        sizes = (n,) * p

        def inputs(seed):
            torch.manual_seed(seed + rank)
            x = torch.randn(n, h, device=device, dtype=torch.bfloat16) * 0.5
            if args.routing == "uniform":
                ids = torch.randn(n, e, device=device).topk(k, -1).indices.int()
            else:
                ids = torch.randn(n, l, device=device).topk(k, -1).indices.int()
                if args.routing == "local":
                    ids += rank * l
            w = torch.softmax(torch.randn(n, k, device=device), -1)
            return x, ids, w

        x, ids, w = inputs(1801)
        whole = FixedMoEBuffers(n, h, f, k, l, p, n, device, fused_metadata=True)
        expected = whole.forward(x, ids, w, up, down, group)
        whole_graph, whole_out, whole_stream = capture(
            lambda whole=whole: whole.forward(x, ids, w, up, down, group)
        )
        for chunk in args.chunks:
            if chunk > n:
                continue
            serial = ChunkPipeline(
                h, f, k, l, p, chunk, device, budget_bytes=8 * 1024**3, overlap=False
            )
            pipe = ChunkPipeline(h, f, k, l, p, chunk, device, budget_bytes=8 * 1024**3)
            candidates = {
                "whole": (whole_graph, whole_out, whole_stream),
                "serial": capture(
                    lambda serial=serial: serial.forward(
                        x, ids, w, up, down, group, sizes
                    )
                ),
                "pipeline": capture(
                    lambda pipe=pipe: pipe.forward(x, ids, w, up, down, group, sizes)
                ),
            }
            # Same tensors and changed routing/input for all candidates; exact if same arithmetic.
            errors = []
            for seed in (1802, 1803):
                for dst, src in zip((x, ids, w), inputs(seed)):
                    dst.copy_(src)
                expected = whole.forward(x, ids, w, up, down, group)
                for name, (graph, out, _) in candidates.items():
                    graph.replay()
                    torch.cuda.synchronize()
                    error = float((out.float() - expected.float()).abs().max())
                    torch.testing.assert_close(out, expected, atol=0, rtol=0)
                    errors.append(
                        dict(
                            variant=name,
                            seed=seed,
                            max_abs=error,
                            exact=torch.equal(out, expected),
                        )
                    )
            samples = {name: [] for name in candidates}
            names = list(candidates)
            if args.reverse:
                names.reverse()
            if args.profile:
                dist.barrier()
                torch.cuda.profiler.start()
                for name in names:
                    if args.variant not in ("all", name):
                        continue
                    with torch.cuda.nvtx.range("R6_" + name):
                        for _ in range(3):
                            candidates[name][0].replay()
                        torch.cuda.synchronize()
                dist.barrier()
                torch.cuda.profiler.stop()
            else:
                for repeat in range(args.repeats):
                    order = names[repeat % len(names) :] + names[: repeat % len(names)]
                    if repeat % 2:
                        order.reverse()
                    for name in order:
                        dist.barrier()
                        torch.cuda.synchronize()
                        a, b = (
                            torch.cuda.Event(enable_timing=True),
                            torch.cuda.Event(enable_timing=True),
                        )
                        a.record()
                        candidates[name][0].replay()
                        b.record()
                        b.synchronize()
                        value = torch.tensor(a.elapsed_time(b), device=device)
                        dist.all_reduce(value, op=dist.ReduceOp.MAX)
                        samples[name].append(float(value))
            # Rank-aware correctness retained rather than rank0-only assertions as evidence.
            all_errors = [None] * p
            dist.all_gather_object(all_errors, errors)
            medians = {name: statistics.median(s) for name, s in samples.items() if s}
            row = dict(
                tokens=n,
                batch_size=n,
                seq_len=1,
                chunk_size=chunk,
                rounds=(n + chunk - 1) // chunk,
                medians_ms=medians,
                samples_ms=samples,
                rank_errors=all_errors,
                buffer_bytes=dict(
                    whole=whole.storage_bytes,
                    serial=serial.storage_bytes,
                    pipeline=pipe.storage_bytes,
                ),
                whole_tile=dict(down=whole.down_tile, gate_up=whole.fused_tile),
                chunk_tile=dict(
                    down=pipe.slots[0]["ws"].down_tile,
                    gate_up=pipe.slots[0]["ws"].fused_tile,
                ),
                communication_bytes_per_rank_including_self=p * n * (4 * h + 8 * k),
                chunk_communication_bytes_per_rank_including_self=p
                * chunk
                * ((n + chunk - 1) // chunk)
                * (4 * h + 8 * k),
            )
            if medians:
                row["pipeline_vs_whole"] = medians["pipeline"] / medians["whole"]
                row["pipeline_vs_serial"] = medians["pipeline"] / medians["serial"]
            report["results"].append(row)
            save()
            if rank == 0:
                print(
                    json.dumps(
                        {
                            key: val
                            for key, val in row.items()
                            if key
                            in (
                                "tokens",
                                "chunk_size",
                                "medians_ms",
                                "pipeline_vs_whole",
                                "pipeline_vs_serial",
                            )
                        }
                    ),
                    flush=True,
                )
            torch.cuda.synchronize()
            candidates["serial"][0].reset()
            candidates["pipeline"][0].reset()
            del candidates, serial, pipe
        whole_graph.reset()
        del whole_graph, whole_out, whole_stream, whole, expected
        torch.cuda.synchronize()
    report["status"] = "completed"
    save()
    dist.barrier()
    torch.cuda.synchronize()
    os._exit(0)


if __name__ == "__main__":
    main()
