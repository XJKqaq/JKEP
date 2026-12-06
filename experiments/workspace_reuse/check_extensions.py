"""Functional-only R4/R5/R6 checks, including captured pipeline replay."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dist.init_process_group("nccl", timeout=timedelta(seconds=120))
    rank, p = dist.get_rank(), dist.get_world_size()
    group = dist.group.WORLD
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    from experiments.workspace_reuse.core import FixedMoEBuffers
    from experiments.workspace_reuse.quantization import (
        quantize_reference,
        dequantize_reference,
    )
    from experiments.workspace_reuse.pipeline import ChunkPipeline
    from jkep.model.moe_simple import ep_forward_simple

    h, f, e, k = 32, 48, 8, 2
    l = e // p
    torch.manual_seed(32)
    up = torch.randn(l, 2 * f, h, device="cuda").bfloat16() / 8
    down = torch.randn(l, h, f, device="cuda").bfloat16() / 8
    up, down = up.contiguous(), down.contiguous()

    def inputs(n, seed):
        torch.manual_seed(seed + rank)
        x = (torch.randn(n, h, device="cuda") * 0.5).bfloat16()
        ids = (torch.arange(n * k, device="cuda").reshape(n, k) + seed + rank) % e
        if seed % 3 == 0:
            ids.zero_()
        w = torch.softmax(torch.randn(n, k, device="cuda"), -1)
        return x, ids, w

    records = []
    keep = []
    # R4 metadata equality, as well as complete output equality.
    for n in (0, 1, 9, 16):
        x, ids, w = inputs(n, 40 + n)
        base = FixedMoEBuffers(n, h, f, k, l, p, 16, x.device)
        fused = FixedMoEBuffers(n, h, f, k, l, p, 16, x.device, fused_metadata=True)
        a = base.forward(x, ids, w, up, down, group)
        b = fused.forward(x, ids, w, up, down, group)
        assert torch.equal(a, b), "metadata fusion changed output"
        for name in (
            "local_ids",
            "origin",
            "position",
            "offsets",
            "tile_experts",
            "tile_rows",
            "packed_weights",
            "ids_contiguous",
            "restore",
            "counts",
        ):
            assert torch.equal(getattr(base, name), getattr(fused, name)), name
        records.append(
            dict(kind="fused_metadata", n=n, exact=True, metadata_exact=True)
        )
    # R5 quantize/dequantize reference and fused dequant loads.
    qu, qd = quantize_reference(up), quantize_reference(down)
    du, dd = dequantize_reference(qu), dequantize_reference(qd)
    original_bytes = 2 * (up.numel() + down.numel())
    assert qu.storage_bytes + qd.storage_bytes < original_bytes
    max_quant_error = 0.0
    for n in (0, 1, 9):
        x, ids, w = inputs(n, 53 + n)
        ws = FixedMoEBuffers(n, h, f, k, l, p, 16, x.device, fused_metadata=True)
        actual = ws.forward(x, ids, w, qu, qd, group)
        expected = ep_forward_simple(x, ids, w, du, dd, group, 16)
        assert torch.equal(actual, expected), (
            "FP8 fused-load kernel differs from identical dequantized weights"
        )
        bf16 = ep_forward_simple(x, ids, w, up, down, group, 16)
        if n:
            error = (actual.float() - bf16.float()).abs().max().item()
            max_quant_error = max(max_quant_error, error)
            # Predeclared single-layer fixture threshold, not model quality.
            torch.testing.assert_close(actual, bf16, atol=0.05, rtol=0.1)
        records.append(dict(kind="fp8", n=n, dequant_reference_exact=True))
    records.append(
        dict(
            kind="fp8_storage",
            bf16_bytes=original_bytes,
            fp8_and_scale_bytes=qu.storage_bytes + qd.storage_bytes,
            max_layer_quant_error=max_quant_error,
            fixture_atol=0.05,
            fixture_rtol=0.1,
        )
    )
    x, ids, w = inputs(9, 71)
    quant_ws = FixedMoEBuffers(9, h, f, k, l, p, 16, x.device, fused_metadata=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            quant_ws.forward(x, ids, w, qu, qd, group)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    quant_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(quant_graph, stream=stream):
        quant_output = quant_ws.forward(x, ids, w, qu, qd, group)
    for seed in (72, 73, 74):
        for target, source in zip((x, ids, w), inputs(9, seed)):
            target.copy_(source)
        quant_graph.replay()
        expected = ep_forward_simple(x, ids, w, du, dd, group, 16)
        assert torch.equal(quant_output, expected), (
            "FP8 graph replay differs from dequantized reference"
        )
        records.append(dict(kind="fp8_graph", seed=seed, dequant_reference_exact=True))
    keep.extend([quant_ws, stream, quant_graph, qu, qd])
    # R6 empty/partial chunks and varying routes, then multi-stream graph.
    pipeline = ChunkPipeline(h, f, k, l, p, 4, up.device)
    bad_x, bad_ids, bad_w = inputs(1, 64)
    try:
        pipeline.forward(bad_x, bad_ids.float(), bad_w, up, down, group, (1,) * p)
    except ValueError:
        pass
    else:
        raise AssertionError("pipeline silently cast invalid float expert IDs")
    for size in (0, 1, 9, 16):
        n = 0 if p > 1 and rank == 0 and size == 9 else size
        sizes = tuple(0 if p > 1 and r == 0 and size == 9 else size for r in range(p))
        x, ids, w = inputs(n, 65 + size)
        actual = pipeline.forward(x, ids, w, up, down, group, sizes)
        expected = ep_forward_simple(x, ids, w, up, down, group, max(1, size))
        assert torch.equal(actual, expected), (
            "chunk pipeline changed output or lost tail"
        )
        records.append(dict(kind="pipeline", n=n, sizes=sizes, exact=True))
    x, ids, w = inputs(9, 81)
    sizes = (9,) * p
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            pipeline.forward(x, ids, w, up, down, group, sizes)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        output = pipeline.forward(x, ids, w, up, down, group, sizes)
    for seed in (82, 83, 84):
        for target, source in zip((x, ids, w), inputs(9, seed)):
            target.copy_(source)
        graph.replay()
        expected = ep_forward_simple(x, ids, w, up, down, group, 9)
        assert torch.equal(output, expected), "captured pipeline replay differs"
        records.append(dict(kind="pipeline_graph", seed=seed, exact=True))
    keep.extend([pipeline, side, graph])
    torch.cuda.synchronize()
    dist.barrier()
    import hashlib

    source_root = Path(__file__).resolve().parent
    sources = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_root.glob("*.py")
    }
    (args.output / f"rank{rank}.json").write_text(
        json.dumps(
            dict(status="pass", records=records, source_sha256=sources), indent=2
        )
    )
    dist.barrier()
    if rank == 0:
        (args.output / "summary.json").write_text(
            json.dumps(
                dict(
                    status="pass",
                    ranks=p,
                    records_per_rank=len(records),
                    timings_collected=False,
                ),
                indent=2,
            )
        )
    dist.barrier()
    print(f"rank{rank} PASS extensions {len(records)}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
