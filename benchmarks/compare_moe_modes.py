"""基线NCCL固定容量MoE与简化版：eager/Graph完整EP层配对测量。

torchrun --standalone --nproc-per-node=4 benchmarks/compare_moe_modes.py --output results/modes.json
每个Graph展开layers次相同输入的完整EP前向，eager执行同样次数；不测输入拷贝。
"""

import argparse
from datetime import datetime, timedelta, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 4, 16, 32, 64, 128, 256])
    parser.add_argument("--modes", nargs="+", choices=("eager", "graph"), default=["eager", "graph"])
    parser.add_argument("--routing", nargs="+", choices=("uniform", "hot"), default=["uniform", "hot"])
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--expert-hidden-size", type=int, default=768)
    parser.add_argument("--num-experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=80)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if (any(not 1 <= n <= 256 for n in args.tokens) or args.hidden_size < 2 or args.hidden_size % 2
            or args.expert_hidden_size < 1 or not 1 <= args.top_k <= args.num_experts
            or min(args.warmup, args.layers, args.repeats) < 1):
        parser.error("require N in 1..256, even positive H, positive F/warmup/layers/repeats and 1<=Top-K<=E")
    output = Path(args.output)
    if output.exists():
        parser.error(f"output already exists: {output}")

    import torch
    import torch.distributed as dist
    import triton
    from jkep.model.deduplicated_moe import ep_forward
    from jkep.model.moe_simple import ep_forward_simple
    from jkep.model.contracts import validate_inputs
    from jkep.distributed.topology import ExpertParallelTopology

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dist.init_process_group("nccl", timeout=timedelta(seconds=180), device_id=device)
    rank, size = dist.get_rank(), dist.get_world_size()
    if args.num_experts % size:
        raise ValueError(f"E={args.num_experts} must be divisible by EP={size}")
    h, f, local = args.hidden_size, args.expert_hidden_size, args.num_experts // size
    if "hot" in args.routing and args.top_k > local:
        raise ValueError("hot routing requires Top-K<=experts_per_rank")
    torch.manual_seed(731 + rank)
    up = (torch.randn(local, 2 * f, h, device=device) * .02).bfloat16()
    down = (torch.randn(local, h, f, device=device) * .02).bfloat16()
    rows = []
    graphs_created = False

    def summarize(values):
        ordered = sorted(values)
        return dict(median=statistics.median(values), p10=ordered[int((len(values) - 1) * .1)],
                    p90=ordered[int((len(values) - 1) * .9)], samples=values)

    with torch.no_grad():
        for n in args.tokens:
            for routing in args.routing:
                def make_inputs(seed):
                    generator = torch.Generator(device=device).manual_seed(seed + rank * 100003 + n)
                    x = torch.randn(n, h, generator=generator, device=device).bfloat16()
                    logits = torch.randn(n, args.num_experts, generator=generator, device=device)
                    if routing == "hot":
                        logits[:, :local] += 100
                    ids = logits.topk(args.top_k, dim=-1).indices.int().contiguous()
                    weights = torch.softmax(torch.randn(n, args.top_k, generator=generator, device=device), -1)
                    return x, ids, weights

                x, ids, weights = make_inputs(195)
                validate_inputs(x, ids, weights, up, down, ExpertParallelTopology(args.num_experts, size, rank))

                def original():
                    return ep_forward(x, ids, weights, up, down, dist.group.WORLD,
                                      fixed_capacity=n, validate=False)[0]

                def simple():
                    return ep_forward_simple(x, ids, weights, up, down, dist.group.WORLD, n)

                def repeat(run):
                    result = None
                    for _ in range(args.layers):
                        result = run()
                    return result

                torch.testing.assert_close(simple(), original(), atol=0, rtol=0)
                runners, graph_objects, graph_outputs, capture_seconds = {}, {}, {}, {}
                for name, run in (("original", original), ("simple", simple)):
                    if "eager" in args.modes:
                        runners[name + "_eager"] = lambda run=run: repeat(run)
                    side = torch.cuda.Stream()
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        for _ in range(args.warmup):
                            repeat(run)
                    torch.cuda.current_stream().wait_stream(side)
                    torch.cuda.synchronize()
                    if "graph" in args.modes:
                        graph = torch.cuda.CUDAGraph()
                        started = time.perf_counter()
                        with torch.cuda.graph(graph):
                            graph_output = repeat(run)
                        torch.cuda.synchronize()
                        capture_seconds[name] = time.perf_counter() - started
                        graph_objects[name] = graph
                        graph_outputs[name] = graph_output
                        runners[name + "_graph"] = graph.replay
                        graphs_created = True

                # 同一Graph更换激活、ID和权重，验证三轮回放；拷贝和校验都不计时。
                for seed in (196, 197, 198):
                    new_x, new_ids, new_weights = make_inputs(seed)
                    x.copy_(new_x); ids.copy_(new_ids); weights.copy_(new_weights)
                    expected = original()
                    torch.testing.assert_close(simple(), expected, atol=0, rtol=0)
                    for name, graph in graph_objects.items():
                        graph.replay()
                        torch.testing.assert_close(graph_outputs[name], expected, atol=0, rtol=0)
                for run in runners.values():
                    for _ in range(args.warmup):
                        run()
                torch.cuda.synchronize()

                event_samples = {name: [] for name in runners}
                host_samples = {name: [] for name in runners}
                names = list(runners)
                for iteration in range(args.repeats):
                    order = names[iteration % len(names):] + names[:iteration % len(names)]
                    if iteration % 2:
                        order.reverse()
                    for name in order:
                        dist.barrier()
                        torch.cuda.synchronize()
                        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        started = time.perf_counter()
                        begin.record()
                        result = runners[name]()
                        end.record()
                        end.synchronize()
                        host_samples[name].append((time.perf_counter() - started) * 1000 / args.layers)
                        event_samples[name].append(begin.elapsed_time(end) / args.layers)
                        del result
                measured = {}
                for name in runners:
                    event = torch.tensor(event_samples[name], device=device)
                    host = torch.tensor(host_samples[name], device=device)
                    dist.all_reduce(event, op=dist.ReduceOp.MAX)
                    dist.all_reduce(host, op=dist.ReduceOp.MAX)
                    measured[name] = dict(cuda_ms=summarize(event.tolist()), wall_ms=summarize(host.tolist()))
                counts = torch.bincount(ids.long().reshape(-1), minlength=args.num_experts)
                dist.all_reduce(counts)
                row = dict(tokens=n, batch_size=n, seq_len=1, capacity=n, routing=routing,
                           ep_size=size, dtype="bfloat16", chunk_size=None,
                           hidden_size=h, expert_hidden_size=f, num_experts=args.num_experts, top_k=args.top_k,
                           exact_eager=True, exact_changed_input_graph_replays=3 if graph_objects else 0,
                           tokens_per_expert=counts.tolist(),
                           imbalance_ratio=counts.max().item() / max(counts.float().mean().item(), 1e-12),
                           payload_bytes_per_rank_including_self=size * n * (4 * h + 8 * args.top_k),
                           graph_capture_seconds_rank0=capture_seconds, measurements=measured)
                for mode in args.modes:
                    a = measured["original_" + mode]["cuda_ms"]["median"]
                    b = measured["simple_" + mode]["cuda_ms"]["median"]
                    row["simple_over_original_" + mode] = b / a
                for backend in ("original", "simple"):
                    for mode in args.modes:
                        measured[backend + "_" + mode]["global_tokens_per_second"] = (
                            size * n * 1000 / measured[backend + "_" + mode]["cuda_ms"]["median"])
                rows.append(row)
                if rank == 0:
                    print(json.dumps(dict(tokens=n, routing=routing, ep_size=size,
                        ms={name:round(value["cuda_ms"]["median"], 5) for name,value in measured.items()})), flush=True)
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.with_suffix(".progress.json").write_text(json.dumps(rows, indent=2))
                del runners, graph_objects, graph_outputs
                gc.collect()

    if rank == 0:
        sources = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in (ROOT / "jkep").rglob("*.py")}
        report = dict(timestamp=datetime.now(timezone.utc).isoformat(), device=torch.cuda.get_device_name(),
                      visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), torch=torch.__version__,
                      triton=triton.__version__, cuda=torch.version.cuda, nccl=torch.cuda.nccl.version(),
                      warmup=args.warmup, repeats=args.repeats, layers_per_sample=args.layers,
                      statistic="per-sample maximum-rank CUDA Event ms/forward; median/p10/p90; rotated AB/BA",
                      scope="full synthetic EP layer including allocation/packing/A2A/expert/combine; excludes input-copy, validation, JIT, capture",
                      graph_scope=f"one replay contains {args.layers} full EP forwards; inputs held fixed during timing",
                      teardown="graph jobs exit after synchronized all-rank result commit to avoid known c10d graph finalizer hang",
                      source_sha256=sources, results=rows)
        with output.open("x") as handle:
            json.dump(report, handle, indent=2)
    dist.barrier()
    torch.cuda.synchronize()
    if graphs_created:
        # 所有Rank已完成工作且rank0落盘。c10d Graph引用销毁存在历史hang，基准子进程直接退出。
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
