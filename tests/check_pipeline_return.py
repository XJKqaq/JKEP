"""NCCL regression: a delayed return must not prevent the next chunk's compute.

Run with torchrun on EP=2/4. This injects a device delay after the first return
A2A and observes real CUDA events; it is a dependency test, not a benchmark.
Reinstating the early main.wait_event(returned) must fail the ordering check.
"""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jkep.backends.pipeline import ChunkPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(seconds=120), device_id=device)
    rank, p = dist.get_rank(), dist.get_world_size()
    if p not in (2, 4):
        raise ValueError(f"requires EP=2/4, got {p}")
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    torch.manual_seed(907 + rank)
    h, f, e, k, n, chunk = 64, 96, 8, 2, 32, 16
    up = torch.randn(e // p, 2 * f, h, device=device).bfloat16() / 8
    down = torch.randn(e // p, h, f, device=device).bfloat16() / 8
    x = torch.randn(n, h, device=device).bfloat16()
    ids = torch.randn(n, e, device=device).topk(k, -1).indices.int()
    weights = torch.randn(n, k, device=device).softmax(-1)
    pipeline = ChunkPipeline(h, f, k, e // p, p, chunk, device)
    serial = ChunkPipeline(h, f, k, e // p, p, chunk, device, overlap=False)
    args_forward = (x, ids, weights, up, down, dist.group.WORLD, (n,) * p)
    for _ in range(3):
        pipeline.forward(*args_forward)
    expected = serial.forward(*args_forward)
    torch.cuda.synchronize()

    begin = torch.cuda.Event(enable_timing=True)
    next_compute = torch.cuda.Event(enable_timing=True)
    return_ready = torch.cuda.Event(enable_timing=True)
    real_a2a = dist.all_to_all_single
    real_compute = pipeline.slots[1]["ws"].compute
    injected = False

    def observe_compute(*args):
        next_compute.record()
        return real_compute(*args)

    def delayed_a2a(output, input, **kwargs):
        nonlocal injected
        work = real_a2a(output, input, **kwargs)
        if output.data_ptr() != pipeline.slots[0]["ws"].returned.data_ptr():
            return work
        injected = True

        class DelayedWork:
            def wait(self):
                # Preserve the real NCCL dependency, then delay only its
                # consumer stream. Other GPU streams remain free to compute.
                work.wait()
                torch.cuda._sleep(100_000_000)
                return_ready.record()

        return DelayedWork()

    begin.record()
    with patch.object(dist, "all_to_all_single", delayed_a2a), patch.object(
        pipeline.slots[1]["ws"], "compute", observe_compute
    ):
        actual = pipeline.forward(*args_forward)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual.shape == x.shape and actual.dtype == x.dtype and actual.device == x.device
    assert injected
    compute_ms, return_ms = begin.elapsed_time(next_compute), begin.elapsed_time(return_ready)
    passed = compute_ms < return_ms
    row = dict(rank=rank, ep_size=p, compute1_begin_ms=compute_ms,
               delayed_return0_ready_ms=return_ms, next_compute_before_return=passed,
               output_exact=True, artificial_delay_cycles=100_000_000,
               performance_measurement=False)
    (args.output / f"rank{rank}.json").write_text(json.dumps(row, indent=2))
    all_passed = torch.tensor(int(passed), device=device)
    dist.all_reduce(all_passed, op=dist.ReduceOp.MIN)
    assert bool(all_passed), f"rank{rank}: next compute blocked by previous return: {row}"
    print(json.dumps(row), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
