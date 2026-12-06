"""顺序运行两轮完整模型四格对照；不同后端不同时争用GPU。

python benchmarks/run_vllm_comparison.py --model MODEL --output results/full-comparison
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--reservation-dir", help="本次占位守护目录；按需交接显存")
    parser.add_argument("--benchmark-script", choices=("compare_vllm_moe.py", "compare_vllm_boundaries.py"),
                        default="compare_vllm_moe.py")
    parser.add_argument("--wait-manifest", help="等待指定主矩阵manifest完成后再运行，避免争用GPU")
    args = parser.parse_args()
    if args.wait_manifest:
        previous = Path(args.wait_manifest)
        while True:
            if previous.exists():
                state = json.loads(previous.read_text())
                if state.get("status") == "completed":
                    break
                if any(job.get("status") == "failed" for job in state.get("jobs", [])):
                    raise RuntimeError(f"preceding matrix failed: {previous}")
            time.sleep(10)
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    course = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=args.gpus, CUDA_DEVICE_ORDER="PCI_BUS_ID",
               PYTHONPATH=str(course) + ":" + str(course / ".packages"), OMP_NUM_THREADS="1",
               HF_HUB_OFFLINE="1", VLLM_USE_FLASHINFER_SAMPLER="0", VLLM_HOST_IP="127.0.0.1",
               GLOO_SOCKET_IFNAME="lo", NCCL_SOCKET_IFNAME="lo")
    if args.reservation_dir:
        from reserve_benchmark_gpus import request_state
        env["JKEP_GPU_RESERVATION_DIR"] = args.reservation_dir
        request_state(args.reservation_dir, "hold")
    order = [("original", "eager"), ("simple", "eager"), ("simple", "graph"), ("original", "graph")]
    manifest = dict(started=datetime.now(timezone.utc).isoformat(), model=args.model,
                    gpus=args.gpus, warmup=args.warmup, repeats=args.repeats, steps=args.steps,
                    order="A B C D then D C B A, sequential fresh torchrun processes", jobs=[])
    for block in (1, 2):
        for backend, mode in (order if block == 1 else reversed(order)):
            name = f"block{block}-{backend}-{mode}"
            command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                       "--nproc-per-node=4", "--max-restarts=0", str(course / "benchmarks" / args.benchmark_script),
                       "--backend", backend, "--mode", mode, "--model", args.model,
                       "--output", str(root / name), "--warmup", str(args.warmup),
                       "--repeats", str(args.repeats), "--steps", str(args.steps)]
            item = dict(name=name, backend=backend, mode=mode, block=block, command=command,
                        started=datetime.now(timezone.utc).isoformat())
            manifest["jobs"].append(item)
            (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
            print("START", name, flush=True)
            started = time.monotonic()
            with (root / (name + ".log")).open("x") as log:
                process = subprocess.Popen(command, cwd=course, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    code = process.wait(timeout=1800)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=10)
                    item.update(status="failed", reason="timeout", exit_code=process.returncode)
                    manifest["status"] = "failed"
                    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
                    raise RuntimeError(f"job timed out: {name}")
            item.update(exit_code=code, total_wall_seconds=time.monotonic() - started)
            if args.reservation_dir:
                request_state(args.reservation_dir, "hold")
            summary = root / name / "summary.json"
            if code or not summary.exists() or json.loads(summary.read_text())["status"] != "completed":
                item["status"] = "failed"
                (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
                raise RuntimeError(f"job failed: {name}; see {root / (name + '.log')}")
            item["status"] = "completed"
            (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
            print("DONE", name, f"{item['total_wall_seconds']:.1f}s", flush=True)
    manifest.update(status="completed", finished=datetime.now(timezone.utc).isoformat())
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
