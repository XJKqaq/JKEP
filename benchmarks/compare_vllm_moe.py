"""Offline TP2/DP2 comparison of original/simple MoE, eager/full decode graphs.

Run a fresh four-rank torchrun job per backend/mode. Inputs are deterministic
literal token IDs; tokenizer initialization and detokenization are disabled.
Prefill uses chunked scheduling with a 256-token budget in both modes; graph
means FULL_DECODE_ONLY with compilation NONE, so prefill remains eager.

After all rank files and the summary are committed, a final barrier precedes
os._exit(0). This avoids known c10d teardown hangs with captured collectives;
these short-lived benchmark processes deliberately do not destroy graph-owned
NCCL groups. Failures save a traceback and exit nonzero for torchrun to stop
their peers. CUDA synchronization and rank reductions occur only at sample
boundaries, outside the measured enqueue/wait interval except its final drain.
"""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time
import traceback

COURSE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COURSE))


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def build_cases(dp_rank: int, vocab_size: int, steps: int) -> list[dict]:
    """Identical shapes across DP, identical IDs across TP peers and fresh runs."""
    if dp_rank not in (0, 1) or vocab_size <= 100 or steps < 1:
        raise ValueError("require DP rank 0/1, vocab_size>100 and positive steps")
    shapes = [(f"decode_b{b}", b, 128, steps) for b in (1, 4, 16, 32)]
    shapes += [(f"prefill_b1_s{s}", 1, s, 1) for s in (128, 512, 2048)]
    shapes += [(f"prefill_b4_s{s}", 4, s, 1) for s in (512, 2048)]
    cases = []
    for name, batch, length, generated in shapes:
        prompts = []
        for index in range(batch):
            rng = random.Random(731 + 1009 * dp_rank + 97 * index)
            ids = [rng.randrange(100, min(vocab_size, 30100)) for _ in range(length)]
            prompts.append(dict(prompt_token_ids=ids))
        cases.append(dict(name=name, batch_size=batch, seq_len=length,
                          steps=generated, prompts=prompts))
    return cases


def validate_outputs(case: dict, outputs: list) -> dict:
    """Validate complete token outputs; keep unavailable engine metrics explicit."""
    from benchmarks.deepep_metrics import batch_timing, request_timing

    if len(outputs) != case["batch_size"]:
        raise RuntimeError(f"incomplete batch: expected {case['batch_size']}, got {len(outputs)}")
    tokens, requests, missing = [], [], 0
    for prompt, result in zip(case["prompts"], outputs, strict=True):
        if list(result.prompt_token_ids) != prompt["prompt_token_ids"]:
            raise RuntimeError("request order or input token IDs changed")
        if len(result.outputs) != 1:
            raise RuntimeError("benchmark requires exactly one output per request")
        ids = list(result.outputs[0].token_ids)
        if len(ids) != case["steps"]:
            raise RuntimeError(f"incomplete output: got {len(ids)}, expected {case['steps']}")
        if result.num_cached_tokens not in (None, 0):
            raise RuntimeError("prefix cache unexpectedly used")
        tokens.append(ids)
        if result.metrics is None:
            missing += 1
        else:
            requests.append(request_timing(result.metrics, len(ids)))
    return dict(token_ids=tokens, output_sha256=digest(tokens),
                request_metrics=requests, missing_request_metrics=missing,
                intervals=batch_timing(requests) if not missing else None)


def validate_replay_count(mode: str, steps: int, replay_count: int) -> None:
    if mode == "graph" and steps > 1 and replay_count < 1:
        raise RuntimeError("decode graph requested but no full-graph replay observed")
    if mode == "eager" and replay_count:
        raise RuntimeError("eager run unexpectedly replayed a CUDA graph")


def install_worker_probe(worker, backend: str, expected_layers: int, mode: str) -> dict:
    """Observe the chosen runner and V2 graph replay without adding GPU work."""
    from jkep.integration.runner import JKEPRunner
    from jkep.integration.simple_runner import SimpleEPRunner

    runner = worker.model_runner
    expected = JKEPRunner if backend == "original" else SimpleEPRunner
    inventory = []
    for name, module in runner.model.named_modules():
        if isinstance(module, JKEPRunner):
            if type(module) is not expected:
                raise RuntimeError(f"wrong runner at {name}: {type(module).__name__}")
            if module.transport != "nccl" or module.owner_fixed != "auto":
                raise RuntimeError(f"wrong transport/fixed policy at {name}")
            if module.topology.ep_size != 4 or module.tp_size != 2:
                raise RuntimeError(f"wrong TP/EP topology at {name}")
            inventory.append(dict(name=name, runner=type(module).__name__,
                                  layer_name=module.layer_name,
                                  ep_rank=module.topology.ep_rank,
                                  tp_rank=module.tp_rank, dp_rank=module.dp_rank,
                                  transport=module.transport,
                                  w13_shape=list(module.routed_experts.w13_weight.shape),
                                  w2_shape=list(module.routed_experts.w2_weight.shape)))
    if len(inventory) != expected_layers:
        raise RuntimeError(f"found {len(inventory)} custom MoE layers, expected {expected_layers}")
    if not type(runner).__module__.endswith(".gpu.model_runner"):
        raise RuntimeError(f"requires V2 runner, got {type(runner).__module__}")
    manager = runner.cudagraph_manager
    graphs = list(manager.graphs) if manager is not None else []
    if mode == "graph" and not graphs:
        raise RuntimeError("graph mode requested but V2 manager has no captured graphs")
    if mode == "eager" and graphs:
        raise RuntimeError("eager mode unexpectedly has captured graphs")
    runner._jkep_benchmark_replays = 0
    if manager is not None:
        original = manager.run_fullgraph

        def counted(*args, **kwargs):
            runner._jkep_benchmark_replays += 1
            return original(*args, **kwargs)

        manager.run_fullgraph = counted
    return dict(model_runner=f"{type(runner).__module__}.{type(runner).__name__}",
                inventory=inventory, graph_descriptors=[repr(g) for g in graphs],
                captured_token_counts=sorted({g.num_tokens for g in graphs}))


def worker_replay_count(worker) -> int:
    return worker.model_runner._jkep_benchmark_replays


def atomic_json(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def command_output(command: list[str]) -> str:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT, timeout=20).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable: {exc}"


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["original", "simple"], required=True)
    p.add_argument("--mode", choices=["eager", "graph"], required=True)
    p.add_argument("--model", required=True, help="local Qwen3 MoE checkpoint directory")
    p.add_argument("--output", required=True, help="new directory or new .json summary path")
    p.add_argument("--cases", nargs="+", help="subset of decode_b1/4/16/32, prefill_b1_s128/512/2048, prefill_b4_s512/2048")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--max-num-seqs", type=int, default=32)
    p.add_argument("--capture-sizes", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32])
    p.add_argument("--kv-cache-mib", type=int, default=512)
    return p


def main(argv=None) -> None:
    p = parser()
    a = p.parse_args(argv)
    if min(a.repeats, a.steps, a.max_num_seqs, a.kv_cache_mib) < 1 or a.warmup < 1:
        p.error("warmup/repeats/steps/max-num-seqs/kv-cache-mib must be positive")
    sizes = sorted(set(a.capture_sizes))
    if not sizes or sizes[0] < 1 or sizes[-1] > min(256, a.max_num_seqs):
        p.error("capture sizes must be in 1..min(256,max-num-seqs)")
    if int(os.environ.get("WORLD_SIZE", "0")) != 4:
        p.error("requires torchrun --nproc-per-node=4 (TP2/DP2/EP4)")
    config_path = Path(a.model) / "config.json"
    config = json.loads(config_path.read_text())
    if config.get("model_type") != "qwen3_moe":
        p.error("requires local qwen3_moe checkpoint")
    expected_layers = config["num_hidden_layers"]
    output = Path(a.output).resolve()
    summary = output if output.suffix == ".json" else output / "summary.json"
    root = output.with_name(output.stem + "_ranks") if output.suffix == ".json" else output

    os.environ.update(JKEP_BACKEND="jkep", JKEP_MODEL_FAMILY="qwen3_moe",
                      JKEP_TRANSPORT="nccl", JKEP_OWNER_FIXED="auto",
                      JKEP_RETURN_DTYPE="auto", JKEP_SHARED_STREAM="off",
                      JKEP_STAGE_TIMING="0", VLLM_PLUGINS="",
                      VLLM_MOE_SKIP_PADDING="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_USE_V2_MODEL_RUNNER="1", VLLM_BATCH_INVARIANT="1")
    os.environ.pop("JKEP_REPORT_DIR", None)
    import torch
    import torch.distributed as dist
    # 必须在导入vLLM/平台探测前绑定本Rank设备，避免启动阶段临时工作区落到默认GPU。
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    from jkep.integration.config import engine_options
    from jkep.integration.plugin import install_runner
    from jkep.integration.runner import JKEPRunner
    from jkep.integration.simple_runner import SimpleEPRunner
    from vllm import LLM, SamplingParams
    from vllm.distributed import get_dp_group, get_tp_group

    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dist.init_process_group("nccl", timeout=timedelta(seconds=300))
    rank = dist.get_rank()
    creation_error = [None]
    if rank == 0:
        try:
            if summary.exists() or root.exists():
                raise FileExistsError(f"refusing existing output: {output} / {root}")
            root.mkdir(parents=True, exist_ok=False)
        except Exception as exc:
            creation_error[0] = str(exc)
    dist.broadcast_object_list(creation_error, src=0)
    if creation_error[0]:
        raise RuntimeError(creation_error[0])
    rank_path = root / f"rank{rank}.json"
    report = dict(status="initializing", rank=rank, backend=a.backend, mode=a.mode,
                  arguments=vars(a), samples=[])
    atomic_json(rank_path, report)
    try:
        install_runner(JKEPRunner if a.backend == "original" else SimpleEPRunner)
        options = engine_options(a.model, dp_size=2, external=True, tp_size=2,
                                 cudagraph_capture_sizes=sizes if a.mode == "graph" else None)
        options.update(max_model_len=max(2304, 2048 + a.steps),
                       max_num_seqs=a.max_num_seqs, max_num_batched_tokens=256,
                       enable_chunked_prefill=True, enable_dbo=False, enable_eplb=False,
                       quantization=None, skip_tokenizer_init=True,
                       gpu_memory_utilization=0.80,
                       kv_cache_memory_bytes=a.kv_cache_mib * 1024 * 1024,
                       safetensors_load_strategy="prefetch", safetensors_prefetch_num_threads=2,
                       distributed_timeout_seconds=300, cpu_distributed_timeout_seconds=300,
                       disable_log_stats=False)
        sources = {str(f.relative_to(COURSE)): hashlib.sha256(f.read_bytes()).hexdigest()
                   for f in (COURSE / "jkep").rglob("*.py")}
        sources[str(Path(__file__).relative_to(COURSE))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        report["environment"] = dict(
            timestamp=datetime.now(timezone.utc).isoformat(), hostname=socket.gethostname(),
            torch=torch.__version__, cuda=torch.version.cuda, nccl=torch.cuda.nccl.version(),
            versions={name: metadata.version(name) for name in ("vllm", "triton")},
            gpu=torch.cuda.get_device_name(), visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            options=options, source_sha256=sources,
            checkpoint_config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
            checkpoint_files={f.name: dict(bytes=f.stat().st_size, mtime_ns=f.stat().st_mtime_ns)
                              for f in Path(a.model).glob("*.safetensors")},
            environment={key: value for key, value in os.environ.items()
                         if key.startswith(("JKEP_", "VLLM_", "NCCL_"))},
            gpu_snapshot=command_output(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.used,utilization.gpu", "--format=csv"]),
            scope="offline literal token IDs to generated token IDs; tokenizer/detokenization disabled",
            timing="wall clock enqueue + wait + final CUDA drain; engine timestamps reported separately",
            teardown="all-rank commit barrier then process exit, no captured NCCL group destruction")
        atomic_json(rank_path, report)
        reservation = os.environ.get("JKEP_GPU_RESERVATION_DIR")
        if reservation:
            if rank == 0:
                from benchmarks.reserve_benchmark_gpus import request_state
                request_state(reservation, "benchmark")
            dist.barrier()
        llm = LLM(**options)
        dp_rank, tp_rank = get_dp_group().rank_in_group, get_tp_group().rank_in_group
        report.update(dp_rank=dp_rank, tp_rank=tp_rank)
        report["backend_proof"] = llm.collective_rpc(
            install_worker_probe, args=(a.backend, expected_layers, a.mode), timeout=300)
        cases = build_cases(dp_rank, config["vocab_size"], a.steps)
        if a.cases:
            unknown = set(a.cases) - {case["name"] for case in cases}
            if unknown:
                raise ValueError(f"unknown cases: {sorted(unknown)}")
            cases = [case for case in cases if case["name"] in a.cases]
        if any(case["batch_size"] > a.max_num_seqs for case in cases):
            raise ValueError("selected batch size exceeds --max-num-seqs")
        if a.mode == "graph" and any(case["steps"] > 1 and case["batch_size"] > sizes[-1] for case in cases):
            raise ValueError("decode batch exceeds largest capture size")
        report.update(status="running", cases=cases, input_sha256=digest(cases))
        atomic_json(rank_path, report)

        def execute(case):
            llm.enqueue(case["prompts"], SamplingParams(temperature=0, seed=13,
                        max_tokens=case["steps"], ignore_eos=True, detokenize=False), use_tqdm=False)
            return llm.wait_for_completion(use_tqdm=False)

        for case in cases:
            for _ in range(a.warmup):
                validate_outputs(case, execute(case))
            reference_hash = None
            for repetition in range(a.repeats):
                before = llm.collective_rpc(worker_replay_count)
                torch.cuda.synchronize()
                dist.barrier()
                torch.cuda.synchronize()
                started = time.perf_counter()
                generated = execute(case)
                torch.cuda.synchronize()
                e2e_ms = (time.perf_counter() - started) * 1000
                after = llm.collective_rpc(worker_replay_count)
                replays = sum(after) - sum(before)
                validate_replay_count(a.mode, case["steps"], replays)
                checked = validate_outputs(case, generated)
                if reference_hash is not None and reference_hash != checked["output_sha256"]:
                    raise RuntimeError(f"nondeterministic repeated output: {case['name']}")
                reference_hash = checked["output_sha256"]
                intervals = checked["intervals"]
                local = [e2e_ms] + [intervals[key] or 0.0 if intervals else -1.0 for key in
                         ("prefill_batch_ms", "decode_batch_ms", "decode_step_ms")]
                maximum = torch.tensor(local, device="cuda", dtype=torch.float64)
                minimum = maximum.clone()
                dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
                dist.all_reduce(minimum, op=dist.ReduceOp.MIN)
                max_values, min_values = maximum.cpu().tolist(), minimum.cpu().tolist()
                max_metrics = {key: value if low >= 0 else None for key, value, low in zip(
                    ("e2e_ms", "prefill_batch_ms", "decode_batch_ms", "decode_step_ms"),
                    max_values, min_values, strict=True)}
                if case["steps"] == 1:
                    max_metrics.update(decode_batch_ms=None, decode_step_ms=None)
                unique_output = case["batch_size"] * case["steps"] * 2
                sample = dict(case=case["name"], repetition=repetition,
                              batch_size=case["batch_size"], seq_len=case["seq_len"],
                              steps=case["steps"], local_e2e_ms=e2e_ms,
                              fullgraph_replays=replays, max_rank=max_metrics,
                              unique_output_tokens=unique_output,
                              generated_tokens_per_second=unique_output / (max_values[0] / 1000),
                              input_sha256=digest(case["prompts"]), **checked)
                report["samples"].append(sample)
                atomic_json(rank_path, report)
                if rank == 0:
                    print(json.dumps(dict(case=case["name"], repetition=repetition,
                                          backend=a.backend, mode=a.mode,
                                          max_rank=max_metrics, replays=replays)), flush=True)
        report["status"] = "completed"
        atomic_json(rank_path, report)
        dist.barrier()
        if rank == 0:
            summary.parent.mkdir(parents=True, exist_ok=True)
            ranks = [json.loads((root / f"rank{r}.json").read_text()) for r in range(4)]
            if any(record["status"] != "completed" for record in ranks):
                raise RuntimeError("a rank did not commit completion")
            for left, right in ((0, 1), (2, 3)):
                if [s["output_sha256"] for s in ranks[left]["samples"]] != [s["output_sha256"] for s in ranks[right]["samples"]]:
                    raise RuntimeError(f"TP peers {left}/{right} produced different output tokens")
            from benchmarks.deepep_metrics import distribution

            grouped = []
            for case in cases:
                samples = [s for s in report["samples"] if s["case"] == case["name"]]
                metrics = {}
                for key in ("e2e_ms", "prefill_batch_ms", "decode_batch_ms", "decode_step_ms"):
                    values = [s["max_rank"][key] for s in samples]
                    metrics[key] = distribution(values) if all(v is not None and v > 0 for v in values) else None
                grouped.append(dict(case=case["name"], metrics=metrics))
            with summary.open("x") as handle:
                json.dump(dict(status="completed", backend=a.backend, mode=a.mode,
                               rank_files=[str(root / f"rank{r}.json") for r in range(4)],
                               arguments=vars(a), results=grouped,
                               statistic="median/p10/p90 of per-repetition maximum-rank intervals",
                               graph_semantics="prefill eager; only eligible decode batches replay FULL CUDA Graph"),
                          handle, indent=2, allow_nan=False)
        dist.barrier()
    except BaseException:
        report.update(status="error", error=traceback.format_exc())
        atomic_json(rank_path, report)
        raise


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
