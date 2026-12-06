"""大N打包/同步/分块/流水线数值检查。torchrun EP2/4，固定超时。"""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from experiments.workspace_reuse.core import FixedMoEBuffers, ep_forward
from experiments.workspace_reuse.pipeline import ChunkPipeline
from reference.moe import ep_forward_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dist.init_process_group("nccl", timeout=timedelta(seconds=180), device_id=device)
    rank, p = dist.get_rank(), dist.get_world_size()
    group = dist.group.WORLD
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    records = []
    h, f, e = 64, 96, 8
    l = e // p
    torch.manual_seed(901 + rank)
    up = torch.empty(l, 2 * f, h, device=device, dtype=torch.bfloat16).normal_(
        std=h**-0.5
    )
    down = torch.empty(l, h, f, device=device, dtype=torch.bfloat16).normal_(
        std=f**-0.5
    )
    for size, k, chunk in [
        (257, 1, 128),
        (513, 2, 256),
        (1025, 8, 512),
        (2048, 2, 1024),
        (8192, 2, 2048),
    ]:
        n = 0 if size == 513 and rank == 0 else size
        c = max(size, 1)
        sizes = tuple(0 if size == 513 and r == 0 else size for r in range(p))

        def inputs(seed):
            torch.manual_seed(seed + rank)
            x = torch.randn(n, h, device=device, dtype=torch.bfloat16) * 0.5
            ids = torch.randn(n, e, device=device).topk(k, -1).indices.int()
            if seed % 2 == 0:
                ids.zero_()
            w = torch.softmax(torch.randn(n, k, device=device), -1)
            return x, ids, w

        x, ids, w = inputs(711)
        buf = FixedMoEBuffers(n, h, f, k, l, p, c, device, fused_metadata=True)
        buf.pack(x, ids, w, up, down, group)
        # Independent owner order/metadata/padding check, no optimized packing reference.
        for owner in range(p):
            owned = ids // l == owner
            selected = owned.any(-1)
            tokens = torch.where(selected)[0]
            count = tokens.numel()
            assert int(buf.counts[owner]) == count
            restore = torch.full((n,), -1, device=device, dtype=torch.int64)
            restore[tokens] = owner * c + torch.arange(count, device=device)
            assert torch.equal(buf.restore[owner], restore)
            a = owner * c
            torch.testing.assert_close(
                buf.send_x[a : a + count], x[tokens], atol=0, rtol=0
            )
            torch.testing.assert_close(
                buf.send_ids[a : a + count],
                torch.where(owned[tokens], ids[tokens], -1),
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(
                buf.send_weights[a : a + count],
                torch.where(owned[tokens], w[tokens], 0),
                atol=0,
                rtol=0,
            )
            assert bool((buf.send_ids[a + count : a + c] == -1).all())
            assert bool((buf.send_weights[a + count : a + c] == 0).all())
        serial = ChunkPipeline(
            h, f, k, l, p, chunk, device, budget_bytes=1024**3, overlap=False
        )
        pipeline = ChunkPipeline(h, f, k, l, p, chunk, device, budget_bytes=1024**3)
        expected, _ = ep_forward_reference(x, ids, w, up, down, group)
        baseline = ep_forward(x, ids, w, up, down, group, c)
        torch.testing.assert_close(baseline, expected, atol=0.02, rtol=0.02)
        for label, fn in [
            ("synchronous", lambda: ep_forward(x, ids, w, up, down, group, c)),
            (
                "serial_chunks",
                lambda: serial.forward(x, ids, w, up, down, group, sizes),
            ),
            ("pipeline", lambda: pipeline.forward(x, ids, w, up, down, group, sizes)),
        ]:
            torch.testing.assert_close(fn(), baseline, atol=0, rtol=0)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    fn()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=s):
                actual = fn()
            for seed in (712, 713):
                for dst, src in zip((x, ids, w), inputs(seed)):
                    dst.copy_(src)
                graph.replay()
                reference = ep_forward(x, ids, w, up, down, group, c)
                torch.testing.assert_close(actual, reference, atol=0, rtol=0)
                records.append(
                    dict(
                        n=n,
                        size=size,
                        k=k,
                        chunk=chunk,
                        variant=label,
                        seed=seed,
                        exact=True,
                    )
                )
            torch.cuda.synchronize()
            graph.reset()
            # Restore the same first input before testing the next candidate.
            for dst, src in zip((x, ids, w), inputs(711)):
                dst.copy_(src)
        if rank == 0:
            print("PASS", size, k, chunk, flush=True)
    (args.output / f"rank{rank}.json").write_text(
        json.dumps(dict(status="pass", records=records), indent=2)
    )
    dist.barrier()
    if rank == 0:
        (args.output / "summary.json").write_text(
            json.dumps(
                dict(status="pass", ranks=p, records_per_rank=len(records)), indent=2
            )
        )
    dist.barrier()
    torch.cuda.synchronize()
    os._exit(0)


if __name__ == "__main__":
    main()
