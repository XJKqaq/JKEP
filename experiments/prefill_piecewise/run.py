"""Isolated feasibility probe; stages the library and changes only its config guard."""

import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.prefill_piecewise.backend_options import (
    add_backend_options,
    validate_backend_options,
)


def apply_staged_adaptation(text, before, after):
    """兼容原源码与已适配的独立调试包；未知版本仍快速失败。"""
    if text.count(before) == 1:
        return text.replace(before, after)
    if text.count(after) == 1:
        return text
    raise ValueError("staged source does not match the supported adapter revision")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("original", "simple"), default="simple")
    parser.add_argument(
        "--mode", choices=("eager", "compile", "piecewise", "hybrid"), required=True
    )
    parser.add_argument("--gpus", default="0,2,3,4")
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--dp", type=int, default=2)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--kv-cache-mib", type=int, default=512)
    parser.add_argument("--custom-ops", choices=("auto", "all"), default="auto")
    parser.add_argument("--opaque-eager", action="store_true")
    parser.add_argument("--prepare-only", action="store_true",
                        help="只生成可调试源码副本和command.json，不启动worker或占用GPU")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="collect values/replay proof without timing samples",
    )
    add_backend_options(parser)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--dummy-weights",
        action="store_true",
        help="synthetic framework test only; not checkpoint/model-quality evidence",
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--cases", nargs="+", help="explicit workload subset for a short smoke test"
    )
    args = parser.parse_args()
    validate_backend_options(parser, args)
    if args.verify_moe and not args.check_only:
        parser.error("verify-moe requires --check-only; verification changes execution cost")
    if min(args.warmup, args.repeats) < 1:
        parser.error("warmup/repeats must be positive")
    if len(args.gpus.split(",")) != args.tp * args.dp:
        parser.error("GPU count must equal TP*DP")
    root = Path(__file__).resolve().parents[2]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    stage = out / "source"
    shutil.copytree(
        root / "jkep",
        stage / "jkep",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    options_dir = stage / "experiments/prefill_piecewise"
    options_dir.mkdir(parents=True)
    shutil.copy2(
        Path(__file__).with_name("backend_options.py"),
        options_dir / "backend_options.py",
    )
    if args.decode_batches is not None:
        shutil.copy2(Path(__file__).with_name("decode_observer.py"), options_dir / "decode_observer.py")
    if args.variant != "base":
        shutil.copytree(
            root / "experiments/workspace_reuse",
            stage / "experiments/workspace_reuse",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    worker_path = out / "probe-worker.py"
    shutil.copy2(Path(__file__).with_name("worker.py"), worker_path)
    path = stage / "jkep/integration/runner.py"
    before = path.read_text()
    old = """comp.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
                or comp.mode != CompilationMode.NONE"""
    new = """not (
                    (comp.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY and comp.mode == CompilationMode.NONE)
                    or (comp.cudagraph_mode in (CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_AND_PIECEWISE) and comp.mode == CompilationMode.VLLM_COMPILE)
                )"""
    after = apply_staged_adaptation(before, old, new)
    old2 = "elif not cfg.model_config.enforce_eager:"
    after = apply_staged_adaptation(
        after,
        old2,
        "elif not cfg.model_config.enforce_eager and comp.mode != CompilationMode.VLLM_COMPILE:",
    )
    if args.experimental_tp4:
        old_tp = "p.tensor_parallel_size not in (1, 2)"
        debug_tp = "p.tensor_parallel_size not in (1, 2, 4) or (p.tensor_parallel_size == 4 and p.data_parallel_size != 1)"
        # 本包默认TP4仅放行DP1；EP8实验只在staged副本中放宽至DP2。
        if debug_tp in after:
            after = after.replace(debug_tp, "p.tensor_parallel_size not in (1, 2, 4)")
        else:
            after = apply_staged_adaptation(after, old_tp, "p.tensor_parallel_size not in (1, 2, 4)")
        config_path = stage / "jkep/integration/config.py"
        config_before = config_path.read_text()
        debug_config = "tp_size not in (1, 2, 4) or (tp_size == 4 and dp_size != 1)"
        if debug_config in config_before:
            config_after = config_before.replace(debug_config, "tp_size not in (1, 2, 4)")
        else:
            config_after = apply_staged_adaptation(config_before, "tp_size not in (1, 2)", "tp_size not in (1, 2, 4)")
        config_path.write_text(config_after)
        (out / "tp4-config.patch").write_text("".join(difflib.unified_diff(
            config_before.splitlines(True), config_after.splitlines(True),
            fromfile="original/config.py", tofile="experiment/config.py",
        )))
    path.write_text(after)
    (out / "guard-only.patch").write_text(
        "".join(
            difflib.unified_diff(
                before.splitlines(True),
                after.splitlines(True),
                fromfile="original/runner.py",
                tofile="experiment/runner.py",
            )
        )
    )
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=args.gpus,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        OMP_NUM_THREADS="1",
        PYTHONPATH=f"{stage}:{root}:{root / '.packages'}",
        VLLM_HOST_IP="127.0.0.1",
        NCCL_SOCKET_IFNAME="lo",
        GLOO_SOCKET_IFNAME="lo",
        HF_HUB_OFFLINE="1",
        VLLM_USE_FLASHINFER_SAMPLER="0",
        # Independent cold compiles must not benchmark-select different
        # floating-point reduction kernels for the same model and input.
        TORCHINDUCTOR_DETERMINISTIC="1",
        VLLM_CACHE_ROOT=str(out / "vllm-cache"),
        TORCHINDUCTOR_CACHE_DIR=str(out / "inductor-cache"),
    )
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={args.tp * args.dp}",
        "--max-restarts=0",
        str(worker_path),
        "--model",
        args.model,
        "--output",
        str(out),
        "--mode",
        args.mode,
        "--backend",
        args.backend,
        "--tp",
        str(args.tp),
        "--dp",
        str(args.dp),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--kv-cache-mib",
        str(args.kv_cache_mib),
        "--custom-ops",
        args.custom_ops,
    ]
    command += [
        "--variant",
        args.variant,
        "--pipeline-budget-mib",
        str(args.pipeline_budget_mib),
        "--max-pipelines",
        str(args.max_pipelines),
    ]
    command += ["--warmup", str(args.warmup), "--repeats", str(args.repeats)]
    command += [
        "--chunk-size", str(args.chunk_size),
        "--max-batched-tokens", str(args.max_batched_tokens),
        "--max-model-len", str(args.max_model_len),
        "--max-seqs", str(args.max_seqs),
        "--decode-steps", str(args.decode_steps),
        "--decode-prompt-len", str(args.decode_prompt_len),
    ]
    if args.decode_batches is not None:
        command += ["--decode-batches", *map(str, args.decode_batches)]
    if args.experimental_tp4:
        command.append("--experimental-tp4")
    if args.capture_sizes is not None:
        command += ["--capture-sizes", *map(str, args.capture_sizes)]
    if args.verify_moe:
        shutil.copy2(
            Path(__file__).with_name("verify_moe.py"), options_dir / "verify_moe.py"
        )
        command.append("--verify-moe")
    if args.dummy_weights:
        command.append("--dummy-weights")
    if args.fp8_experts:
        command += ["--fp8-experts", str(args.fp8_experts.resolve())]
    if args.save_fp8_experts:
        command += ["--save-fp8-experts", str(args.save_fp8_experts.resolve())]
    if args.opaque_eager:
        command.append("--opaque-eager")
    if args.check_only:
        command.append("--check-only")
    if args.quick:
        command.append("--quick")
    if args.cases:
        command += ["--cases", *args.cases]
    (out / "command.json").write_text(
        json.dumps(
            dict(
                command=command,
                environment={
                    k: env[k]
                    for k in ("CUDA_VISIBLE_DEVICES", "PYTHONPATH", "VLLM_CACHE_ROOT",
                              "TORCHINDUCTOR_DETERMINISTIC")
                },
                source_sha256={
                    str(file.relative_to(out)): hashlib.sha256(file.read_bytes()).hexdigest()
                    for file in sorted(out.rglob("*.py"))
                },
            ),
            indent=2,
        )
    )
    if args.prepare_only:
        print(json.dumps(dict(prepared=True, output=str(out), command_file=str(out / "command.json"))), flush=True)
        return 0
    with (out / "run.log").open("x") as log:
        process = subprocess.Popen(
            command,
            cwd=root,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=1500)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
            code = 124
    (out / "process-result.json").write_text(json.dumps(dict(exit_code=code)))
    print(json.dumps(dict(mode=args.mode, exit_code=code, output=str(out))), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
