"""Functional evidence for supported BF16/NCCL simple forward, never a benchmark.

Run from jkep: torchrun --standalone --nproc-per-node=4 \
  checks/validate_simple_coverage.py --output /absolute/new/evidence-directory
Only BF16 NCCL is supported. Graphs keep N/C/shapes fixed; dynamic N and other
dtypes are unsupported. Every case records its actual input configuration.
Captured NCCL groups are deliberately not destroyed: after synchronized evidence
commit, all workers exit directly to avoid the known c10d captured-group teardown
hang. A 120-second process-group timeout and per-case watchdog bound failures.
"""

import argparse
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new directory; refuse overwrite")
    args = parser.parse_args()  # --help works without torch/Triton.
    rank = int(os.environ.get("RANK", "0"))
    records = []
    output_owned = False

    def fail(message):
        print(f"[global_rank={rank}] FAIL: {message}", file=sys.stderr, flush=True)
        if output_owned and args.output.is_dir():
            try:
                with (args.output / f"failure-rank{rank}.json").open("x") as f:
                    json.dump({"rank": rank, "error": message, "completed": records}, f, indent=2)
            except Exception:
                pass
        os._exit(1)

    signal.signal(signal.SIGALRM, lambda *_: fail("120-second watchdog expired"))
    signal.alarm(120)
    try:
        import torch
        import torch.distributed as dist
        import triton
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from jkep.model.moe_simple import ep_forward_simple
        from jkep.model.deduplicated_moe import ep_forward
        from jkep.model.contracts import validate_inputs
        from jkep.distributed.topology import ExpertParallelTopology
        from jkep.distributed.dedup import pack_token_owners_fixed
        from jkep.distributed.all_to_all import equal_split_all_to_all
        from jkep.kernels.dedup_triton import pack_token_owners_fixed_triton, split_owner_rows
        from jkep.kernels.grouped_gemm.triton_impl import build_device_plan, _tile_config
        from reference.moe import moe_reference

        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        dist.init_process_group("nccl", timeout=timedelta(seconds=120))
        world = dist.get_world_size()
        if world not in (1, 2, 4):
            raise ValueError(f"world size must be 1/2/4, got {world}")
        if rank == 0:
            args.output.mkdir(parents=True, exist_ok=False)
        dist.barrier()
        output_owned = True
        course = Path(__file__).resolve().parents[1]
        source_files = [Path(__file__), *(course / "jkep").rglob("*.py"),
                        *(course / "reference").rglob("*.py")]
        source_sha256 = {str(path.relative_to(course)): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in source_files}

        def record(kind, name, **data):
            records.append(dict(kind=kind, case=name, global_rank=rank, **data))
            print(f"[global_rank={rank}] PASS {kind}/{name}", flush=True)

        def close(actual, expected, *, exact=False):
            assert (actual.shape, actual.dtype, actual.device) == (expected.shape, expected.dtype, expected.device)
            assert bool(torch.isfinite(actual).all())
            torch.testing.assert_close(actual, expected, atol=0 if exact else .02, rtol=0 if exact else .02)
            delta = (actual.float() - expected.float()).abs()
            return float(delta.max()) if delta.numel() else 0.0

        def reject(fn):
            try:
                fn()
            except (ValueError, TypeError):
                return
            raise AssertionError("invalid input was accepted")

        # CPU guards exercise numerical validation without entering a collective.
        cpu = [torch.zeros(2, 4), torch.zeros(2, 1, dtype=torch.int64), torch.ones(2, 1),
               torch.zeros(2, 6, 4), torch.zeros(2, 4, 3)]
        for name, index, value in (("negative_id", 1, -1), ("out_of_range_id", 1, 2),
                                   ("negative_weight", 2, -1), ("nan_weight", 2, float("nan")),
                                   ("inf_weight", 2, float("inf"))):
            values = [t.clone() for t in cpu]
            values[index].fill_(value)
            reject(lambda: validate_inputs(*values, ExpertParallelTopology(2, 1, 0)))
            record("guard", name, device="cpu", rejected=True)
        for name, index in (("float_ids", 1), ("double_weights", 2), ("wrong_expert_dtype", 3)):
            values = [t.clone() for t in cpu]
            values[index] = values[index].double()
            reject(lambda: validate_inputs(*values, ExpertParallelTopology(2, 1, 0)))
            record("guard", name, device="cpu", rejected=True)

        # Every worker creates every subgroup in the same global order.
        partitions = [("ep1", [[r] for r in range(world)])]
        if world >= 2:
            partitions.append(("ep2", [[0, 2], [1, 3]] if world == 4 else [[0, 1]]))
        if world == 4:
            partitions.append(("ep4", [list(range(4))]))
        groups = []
        for label, partition in partitions:
            for members in partition:
                group = dist.new_group(members, backend="nccl", timeout=timedelta(seconds=120))
                if rank in members:
                    groups.append((label, members, group))

        def inputs(n, h, e, k, local, route, weight_mode, seed, strided=False, int32=False):
            torch.manual_seed(seed + rank)
            x = (torch.randn(n, h, device="cuda") * .5).bfloat16()
            ids = (torch.arange(n, device="cuda")[:, None]
                   + torch.arange(k, device="cuda")[None, :] * max(e // k, 1) + rank + seed) % e
            if route == "hot_owner":
                ids = ids % local
            if route == "empty_expert":
                ids.zero_()
            w = torch.softmax(torch.randn(n, k, device="cuda"), -1)
            if weight_mode == "zero":
                w.zero_()
            if weight_mode == "unnormalized":
                w = w * 3.25
            ids = ids.to(torch.int32 if int32 else torch.int64)
            if strided:
                a = torch.empty(n, k * 2, dtype=ids.dtype, device="cuda")
                b = torch.empty(n, k * 2, device="cuda")
                a[:, ::2], b[:, ::2] = ids, w
                ids, w = a[:, ::2], b[:, ::2]
            return x, ids, w

        def metadata(x, ids, w, topology, capacity):
            n, h = x.shape
            k, p, local = ids.shape[1], topology.ep_size, topology.num_local_experts
            buffer, restore, counts = pack_token_owners_fixed_triton(x, ids, w, local, p, capacity)
            rx, ri, rw = split_owner_rows(buffer, h, k, x.dtype)
            ref = pack_token_owners_fixed(x, ids, w, topology, capacity)
            assert buffer.shape == (p * capacity, 2 * h + 8 * k) and buffer.dtype == torch.uint8
            assert buffer.is_contiguous() and restore.is_contiguous() and counts.is_contiguous()
            for t, shape, dtype in ((restore, (p, n), torch.int64), (counts, (p,), torch.int32),
                                    (rx, (p * capacity, h), x.dtype), (ri, (p * capacity, k), torch.int32),
                                    (rw, (p * capacity, k), torch.float32)):
                assert t.shape == shape and t.dtype == dtype and t.device == x.device
            assert rx.stride() == ((2 * h + 8 * k) // 2, 1)
            assert ri.stride() == rw.stride() == ((2 * h + 8 * k) // 4, 1)
            torch.testing.assert_close(counts.long(), ref.send_splits, atol=0, rtol=0)
            torch.testing.assert_close(restore, ref.restore_index, atol=0, rtol=0)
            torch.testing.assert_close(ri.long(), ref.packed_expert_ids, atol=0, rtol=0)
            torch.testing.assert_close(rw, ref.packed_routing_weights, atol=0, rtol=0)
            valid = ri.ge(0).any(1)
            close(rx[valid], ref.packed_tokens[valid], exact=True)  # Never read uninitialized padding.
            # Validate the actual receiving planner, including all-padding offsets.
            received = equal_split_all_to_all(buffer, active_group)
            _, received_ids, _ = split_owner_rows(received, h, k, x.dtype)
            flat = received_ids.reshape(-1).long()
            assert bool(((flat < 0) | (flat // local == topology.ep_rank)).all())
            local_ids = torch.where(flat >= 0, flat % local, -1)
            origin = torch.argsort(local_ids, stable=True)
            inverse = torch.empty_like(origin)
            inverse[origin] = torch.arange(origin.numel(), device=x.device)
            torch.testing.assert_close(inverse[origin], torch.arange(origin.numel(), device=x.device), atol=0, rtol=0)
            plan = build_device_plan(local_ids, origin, local, _tile_config(x.dtype, flat.numel())[0])
            assert plan.offsets.shape == (local + 1,) and plan.tile_rows.shape == plan.tile_experts.shape
            assert all(t.device == x.device and t.dtype == torch.int64 and t.is_contiguous()
                       for t in (plan.offsets, plan.tile_experts, plan.tile_rows))
            offsets = plan.offsets.cpu()
            sorted_ids = local_ids[origin].cpu()
            expected = torch.searchsorted(sorted_ids, torch.arange(local + 1))
            torch.testing.assert_close(offsets, expected, atol=0, rtol=0)
            assert bool(((offsets >= 0) & (offsets <= flat.numel())).all())
            return dict(pack_counts=counts.tolist(), restore_exact=True, valid_activations_exact=True,
                        ids_weights_exact=True, receive_ownership=True, inverse_exact=True,
                        planner_offsets_exact=True, row_strides=[list(t.stride()) for t in (rx, ri, rw)],
                        padded_branch_rows=p * capacity * k,
                        down_tile=list(_tile_config(x.dtype, p * capacity * k)),
                        fused_tile=list(_tile_config(x.dtype, p * capacity * k, fused_swiglu=True)))

        for label, members, active_group in groups:
            p, ep_rank = len(members), members.index(rank)
            # Two Qwen-shape cases are additional to the small exhaustive semantic matrix.
            cases = [dict(name=f"boundary{n}", n=n, c=max(n, 1), k=(1, 2, 8)[i % 3])
                     for i, n in enumerate((0, 1, 63, 64, 65, 255, 256))]
            cases += [dict(name=name, n=n, c=c, k=k, **extra) for name, n, c, k, extra in (
                ("uneven", ep_rank + 1, p + 3, 2, {}),
                ("one_source", 3 if ep_rank == p - 1 else 0, 8, 8, {}),
                ("empty_source", 0 if ep_rank == 0 else 3, 8, 2, {}),
                ("all_zero_weights", 4, 8, 2, {"weight": "zero"}),
                ("hot_owner", 5, 8, 8, {"route": "hot_owner"}),
                ("empty_experts", 3, 8, 2, {"route": "empty_expert"}),
                ("strided_int32_unnormalized", 7, 16, 8, {"strided": True, "int32": True, "weight": "unnormalized"}),
                ("strided_int64", 4, 8, 2, {"strided": True}),
                ("one_expert_per_rank", 5, 8, min(p, 8), {"e": p}),
                ("second_dimensions", 3, 8, 2, {"h": 96, "f": 80}),
                ("non_power_of_two_topk", 7, 16, 3, {}),
            )]
            # Tile selection uses padded P*C*K, not source N. Exercise both
            # sides of every BF16 threshold, including the large tile which
            # Qwen's EP4/Top8/C<=256 configuration cannot reach.
            for threshold, topk, experts in ((2048, 16, 32), (16384, 128, 128)):
                center = threshold // (p * topk)
                for delta, edge in ((-1, "below"), (0, "at"), (1, "above")):
                    capacity = center + delta
                    assert 1 <= capacity <= 256
                    cases.append(dict(name=f"tile{threshold}_{edge}", n=min(7, capacity),
                                      c=capacity, k=topk, e=experts))
            if p == world:
                cases += [dict(name="qwen_uniform", n=3, c=8, k=8, h=2048, f=768, e=128),
                          dict(name="qwen_skew", n=2 if ep_rank else 0, c=8, k=8, h=2048, f=768, e=128, route="hot_owner")]
            for case in cases:
                signal.alarm(120)
                n, c, k = case["n"], case["c"], case["k"]
                h, f, e = case.get("h", 32), case.get("f", 48), case.get("e", 8)
                assert e % p == 0
                topology = ExpertParallelTopology(e, p, ep_rank)
                torch.manual_seed(604)
                all_up = (torch.randn(e, 2 * f, h, device="cuda") / math.sqrt(h)).bfloat16()
                all_down = (torch.randn(e, h, f, device="cuda") / math.sqrt(f)).bfloat16()
                up = all_up[ep_rank * (e // p):(ep_rank + 1) * (e // p)].contiguous()
                down = all_down[ep_rank * (e // p):(ep_rank + 1) * (e // p)].contiguous()
                config = dict(ep_size=p, ep_rank=ep_rank, members=members, n=n, capacity=c, h=h, f=f, e=e, k=k,
                              route=case.get("route", "uniform"), weight=case.get("weight", "normalized"),
                              strided=case.get("strided", False), id_dtype="int32" if case.get("int32") else "int64")
                for repeat in range(2):
                    x, ids, w = inputs(n, h, e, k, e // p, config["route"], config["weight"], 713 + repeat, config["strided"], case.get("int32", False))
                    validate_inputs(x, ids, w, up, down, topology)
                    proof = metadata(x, ids, w, topology, c) if repeat == 0 else {}
                    expected = moe_reference(x, ids, w, all_up, all_down, ep_size=p)
                    original = ep_forward(x, ids, w, up, down, active_group, fixed_capacity=c, validate=False)[0]
                    actual = ep_forward_simple(x, ids, w, up, down, active_group, c)
                    record("eager", label + "/" + case["name"], **config, repeat=repeat,
                           input_seed=713 + repeat, full_weight_seed=604,
                           exact_original_error=close(actual, original, exact=True), reference_max_error=close(actual, expected), **proof)

                # Small invalid cases are identical across ranks; no negative collective calls.
                if case["name"] == "boundary1":
                    for bad in (0, 257):
                        reject(lambda: ep_forward_simple(x, ids, w, up, down, active_group, bad))
                    x2, ids2, w2 = inputs(2, h, e, k, e // p, "uniform", "normalized", 1)
                    reject(lambda: ep_forward_simple(x2, ids2, w2, up, down, active_group, 1))
                    reject(lambda: ep_forward_simple(x.float(), ids, w, up.float(), down.float(), active_group, c))
                    reject(lambda: ep_forward_simple(x[:, :3].contiguous(), ids, w, up[:, :, :3].contiguous(), down[:, :3].contiguous(), active_group, c))
                    record("guard", label + "/invalid_simple", capacity_0=True, capacity_lt_n=True, capacity_257=True, odd_h=True, fp32=True)

                if case["name"] not in ("boundary0", "boundary1", "boundary256", "uneven", "empty_source", "all_zero_weights", "tile2048_above", "tile16384_above", "non_power_of_two_topk", "strided_int32_unnormalized"):
                    continue
                # Same static input storage is shared by both graphs, updated before every replay.
                functions = [lambda: ep_forward(x, ids, w, up, down, active_group, fixed_capacity=c, validate=False)[0],
                             lambda: ep_forward_simple(x, ids, w, up, down, active_group, c)]
                captured = []
                for function in functions:
                    side = torch.cuda.Stream()
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        for _ in range(3):
                            function()
                    torch.cuda.current_stream().wait_stream(side)
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    # CUDA capture requires a non-default stream. The same
                    # side stream already warmed the kernels/communicator;
                    # input copies and replays below remain on current stream.
                    with torch.cuda.graph(graph, stream=side):
                        output = function()
                    captured.append((graph, output))
                    graph_lifetimes.append(side)
                for replay in range(3):
                    route = "uniform" if replay == 0 else "hot_owner"
                    weight = "zero" if replay == 2 else "unnormalized"
                    fresh = inputs(n, h, e, k, e // p, route, weight, 991 + replay)
                    for target, source in zip((x, ids, w), fresh):
                        target.copy_(source)
                    validate_inputs(x, ids, w, up, down, topology)
                    for graph, _ in captured:
                        graph.replay()
                    eager_original, eager_simple = [function() for function in functions]
                    reference = moe_reference(x, ids, w, all_up, all_down, ep_size=p)
                    go, gs = [output for _, output in captured]
                    errors = [close(go, eager_original, exact=True), close(gs, eager_simple, exact=True), close(gs, go, exact=True)]
                    record("graph", label + "/" + case["name"], **{**config, "route": route, "weight": weight},
                           replay=replay, input_seed=991 + replay, full_weight_seed=604,
                           graph_eager_original_errors=errors, reference_max_error=close(gs, reference),
                           fixed_shapes=True, capture_stream="non_default_side_stream", captures_per_backend=1)
                # Keep graph objects alive until process exit; do not destroy captured groups.
                graph_lifetimes.extend(captured)
            dist.barrier()

        signal.alarm(120)
        torch.cuda.synchronize()
        dist.barrier()
        with (args.output / f"rank{rank}.json").open("x") as stream:
            json.dump(dict(status="pass", rank=rank, torch=torch.__version__, cuda=torch.version.cuda,
                           triton=triton.__version__, nccl=torch.cuda.nccl.version(),
                           gpu=torch.cuda.get_device_name(), local_rank=os.environ.get("LOCAL_RANK"),
                           visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                           source_sha256=source_sha256, records=records), stream, indent=2, allow_nan=False)
        dist.barrier()
        if rank == 0:
            evidence = [json.loads((args.output / f"rank{r}.json").read_text()) for r in range(world)]
            all_records = [entry for item in evidence for entry in item["records"]]
            with (args.output / "summary.json").open("x") as stream:
                json.dump(dict(status="pass", world_size=world, rank_files=[f"rank{r}.json" for r in range(world)],
                               records=len(all_records), supported="BF16 NCCL; static-shape graphs",
                               record_counts={kind: sum(r["kind"] == kind for r in all_records) for kind in ("guard", "eager", "graph")},
                               maximum_reference_error=max(r.get("reference_max_error", 0) for r in all_records),
                               maximum_original_error=max(r.get("exact_original_error", 0) for r in all_records),
                               maximum_graph_eager_error=max([v for r in all_records for v in r.get("graph_eager_original_errors", [])] or [0]),
                               unsupported=["other model dtypes", "dynamic graph N/C/shapes"],
                               exact_original=True, reference_atol=.02, reference_rtol=.02,
                               teardown="synchronize/barrier/commit/barrier/os._exit; captured NCCL groups not destroyed"), stream, indent=2)
        dist.barrier()
        print(f"[global_rank={rank}] ALL PASS: {len(records)} records", flush=True)
        os._exit(0)
    except BaseException:
        fail(traceback.format_exc())


graph_lifetimes = []
if __name__ == "__main__":
    main()
