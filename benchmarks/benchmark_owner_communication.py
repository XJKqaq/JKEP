"""通信专项：真实路由计数，预打包标记载荷；不包含打包、GEMM、归约或TP通信。

五种协议用相同N/H/E/K/路由：逐分支变长、逐分支固定、owner变长合并、owner固定
分离、owner固定合并。变长split在图外预先确定，因此计时不包含动态counts交换或
Host回读，不冒充完整动态前向。固定容量padding计入实际API缓冲字节；self单列。
所有候选使用CUDA Graph，只测通信回放，每个样本跨rank取MAX。
"""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def routing_counts(n, experts, k, p, routing, seed):
    """独立CPU路由统计：[source][destination]的分支/唯一Token行数。"""
    import torch

    if experts % p or not 1 <= k <= experts:
        raise ValueError(f"requires E%P=0 and 1<=K<=E; E={experts}, P={p}, K={k}")
    local = experts // p
    if routing == "hot" and k > local:
        raise ValueError("hot needs K<=experts_per_rank for unique Top-K")
    branch, owner = [], []
    for source in range(p):
        generator = torch.Generator().manual_seed(seed + source)
        pool = local if routing == "hot" else experts
        ids = torch.randn(n, pool, generator=generator).topk(k, dim=-1).indices
        destination = ids // local
        branch.append([int((destination == rank).sum()) for rank in range(p)])
        owner.append([int((destination == rank).any(-1).sum()) for rank in range(p)])
    return branch, owner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", nargs="+", type=int, default=[16, 128, 8192])
    parser.add_argument("--routing", nargs="+", choices=("uniform", "hot"), default=["uniform", "hot"])
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--num-experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=617)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(*args.tokens, args.hidden_size, args.warmup, args.repeats) < 1 or args.hidden_size % 2:
        parser.error("positive sizes/counts and even H required")

    import torch
    import torch.distributed as dist
    from jkep.kernels.dedup_triton import split_owner_rows

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(seconds=180), device_id=device)
    rank, p = dist.get_rank(), dist.get_world_size()
    h, k = args.hidden_size, args.top_k
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    report = dict(rank=rank, ep_size=p, hidden_size=h, expert_hidden_size=None,
                  num_experts=args.num_experts, top_k=k, dtype="bfloat16",
                  chunk_size=None, seed=args.seed, warmup=args.warmup, repeats=args.repeats,
                  torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                  nccl=list(torch.cuda.nccl.version()), visible_gpus=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  timing="CUDA Graph replay of forward+return collectives, max rank each sample; median",
                  excludes=["counts exchange", "GPU to Host count readback", "pack", "GEMM", "owner reduction", "TP"],
                  input_scope="CPU synthetic unique Top-K determines counts; prepacked rank-coded payloads validate transport",
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), cases=[])

    def build(name, branch, owner, n):
        is_owner = name.startswith("owner")
        fixed = "fixed" in name
        packed = name.endswith("packed")
        matrix = owner if is_owner else branch
        capacity = n if is_owner else n * k
        send = [capacity] * p if fixed else matrix[rank]
        recv = [capacity] * p if fixed else [matrix[src][rank] for src in range(p)]
        ns, nr = sum(send), sum(recv)
        slots = k if is_owner else 1
        x = torch.full((ns, h), rank + 1, device=device, dtype=torch.bfloat16)
        ids = torch.full((ns, slots), rank + 10, device=device, dtype=torch.int32)
        weights = torch.full((ns, slots), rank + 0.25, device=device, dtype=torch.float32)
        rx = torch.empty((nr, h), device=device, dtype=x.dtype)
        ri = torch.empty((nr, slots), device=device, dtype=ids.dtype)
        rw = torch.empty((nr, slots), device=device, dtype=weights.dtype)
        returned = torch.empty((ns, h), device=device, dtype=x.dtype)
        # 已计算的返回payload替身；只验证通信，不在计时区假装执行专家/归约。
        partial = torch.full((nr, h), rank + 0.5, device=device, dtype=x.dtype)
        if packed:
            sx = torch.empty((ns, 2*h + 8*slots), device=device, dtype=torch.uint8)
            views = split_owner_rows(sx, h, slots, x.dtype)
            for dst, src in zip(views, (x, ids, weights)):
                dst.copy_(src)
            received = torch.empty((nr, sx.shape[1]), device=device, dtype=torch.uint8)

        def a2a(out, inp, sends, recvs):
            if fixed:
                dist.all_to_all_single(out, inp)
            else:
                dist.all_to_all_single(out, inp, input_split_sizes=sends, output_split_sizes=recvs)

        def run():
            if packed:
                a2a(received, sx, send, recv)
            else:
                for out, inp in ((rx, x), (ri, ids), (rw, weights)):
                    a2a(out, inp, send, recv)
            a2a(returned, partial, recv, send)

        def validate(bump=0):
            outputs = split_owner_rows(received, h, slots, x.dtype) if packed else (rx, ri, rw)
            start = 0
            for source, count in enumerate(recv):
                for out, value in zip(outputs, (source + 1 + bump, source + 10 + bump, source + 0.25 + bump)):
                    assert bool((out[start:start+count] == value).all()), (name, source)
                start += count
            start = 0
            for owner_rank, count in enumerate(send):
                assert bool((returned[start:start+count] == owner_rank + 0.5 + bump).all()), (name, owner_rank)
                start += count

        run()
        validate()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
        for _ in range(args.warmup):
            graph.replay()
        torch.cuda.synchronize()
        validate()
        # 改变相同地址的发送内容，确认图回放真的搬运新数据，而非误读预热残留。
        sources = split_owner_rows(sx, h, slots, x.dtype) if packed else (x, ids, weights)
        for tensor, value in zip(sources, (rank+3, rank+12, rank+2.25)):
            tensor.fill_(value)
        partial.fill_(rank+2.5)
        graph.replay()
        torch.cuda.synchronize()
        validate(bump=2)
        for tensor, value in zip(sources, (rank+1, rank+10, rank+0.25)):
            tensor.fill_(value)
        partial.fill_(rank+0.5)
        torch.cuda.synchronize()
        forward_per_row = 2*h + 8*slots
        # 本rank发送的分发字节 + 本rank作为目标owner发送的返回字节。
        meta = dict(capacity_per_peer=capacity if fixed else None,
                    calls_per_forward=2 if packed else 4,
                    counts_exchanges_in_measured_region=0,
                    send_rows_forward=send, send_rows_return=recv,
                    forward_send_bytes=ns*forward_per_row, return_send_bytes=nr*2*h,
                    total_send_bytes=(ns+nr)*2*h + ns*8*slots,
                    interrank_send_bytes=(ns-send[rank])*forward_per_row + (nr-recv[rank])*2*h,
                    transport_correct=True, changed_payload_graph_correct=True)
        return graph, stream, run, validate, meta

    configurations = [(n, routing) for n in args.tokens for routing in args.routing]
    if args.reverse:
        configurations.reverse()
    names = ["branch_tight_separate", "branch_fixed_separate", "owner_tight_packed",
             "owner_fixed_separate", "owner_fixed_packed"]
    for n, routing in configurations:
        branch, owner = routing_counts(n, args.num_experts, k, p, routing, args.seed)
        candidates = {name: build(name, branch, owner, n) for name in names}
        samples = {name: [] for name in names}
        order_names = names[::-1] if args.reverse else names
        for repeat in range(args.repeats):
            order = order_names[repeat % len(names):] + order_names[:repeat % len(names)]
            if repeat % 2:
                order = order[::-1]
            for name in order:
                dist.barrier()
                torch.cuda.synchronize()
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                candidates[name][0].replay()
                end.record()
                end.synchronize()
                latency = torch.tensor(begin.elapsed_time(end), device=device)
                dist.all_reduce(latency, op=dist.ReduceOp.MAX)
                samples[name].append(float(latency))
        info = {name: candidates[name][4] for name in names}
        all_info = [None] * p
        dist.all_gather_object(all_info, info)
        row = dict(tokens_per_source=n, batch_size=None, seq_len=None, routing=routing,
                   branch_counts=branch, owner_counts=owner,
                   useful_branch_vectors_all_ranks=sum(map(sum, branch)),
                   useful_owner_vectors_all_ranks=sum(map(sum, owner)),
                   rank_payloads=all_info, samples_ms=samples,
                   medians_ms={name: statistics.median(values) for name, values in samples.items()})
        report["cases"].append(row)
        (args.output/f"rank{rank}.json").write_text(json.dumps(report, indent=2))
        if rank == 0:
            print(json.dumps(dict(n=n, routing=routing, medians_ms=row["medians_ms"])), flush=True)
        del candidates
        torch.cuda.synchronize()
    report["status"] = "pass"
    (args.output/f"rank{rank}.json").write_text(json.dumps(report, indent=2))
    dist.barrier()
    torch.cuda.synchronize()
    sys.stdout.flush()
    # captured-NCCL的现有测试退出边界；不作为正常框架销毁证明。
    os._exit(0)


if __name__ == "__main__":
    main()
