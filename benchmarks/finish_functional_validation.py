"""计时矩阵结束后独占同组GPU执行功能验证，避免校验影响性能样本。"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-manifest", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpus", default="0,2,3,4")
    args = parser.parse_args()
    previous = Path(args.wait_manifest)
    deadline = time.monotonic() + 7200
    while time.monotonic() < deadline:
        if previous.exists():
            state = json.loads(previous.read_text())
            if state.get("status") == "completed":
                break
            if any(job.get("status") == "failed" for job in state.get("jobs", [])):
                raise RuntimeError("performance matrix failed; functional queue not started")
        time.sleep(10)
    else:
        raise TimeoutError("preceding performance matrix not completed in two hours")
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    course = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=args.gpus, CUDA_DEVICE_ORDER="PCI_BUS_ID",
               PYTHONPATH=str(course) + ":" + str(course / ".packages"), OMP_NUM_THREADS="1",
               HF_HUB_OFFLINE="1", VLLM_USE_FLASHINFER_SAMPLER="0", VLLM_HOST_IP="127.0.0.1",
               GLOO_SOCKET_IFNAME="lo", NCCL_SOCKET_IFNAME="lo")
    jobs = [("core-coverage", "checks/validate_simple_coverage.py", [])]
    jobs += [(f"logits-{backend}-{mode}", "checks/validate_vllm_moe_logits.py",
              ["--backend", backend, "--mode", mode, "--model", args.model])
             for backend, mode in (("original", "eager"), ("simple", "eager"),
                                   ("simple", "graph"), ("original", "graph"))]
    manifest = dict(started=datetime.now(timezone.utc).isoformat(), gpus=args.gpus, jobs=[])
    for name, script, extra in jobs:
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4",
                   "--max-restarts=0", str(course / script), "--output", str(root / name), *extra]
        row = dict(name=name, status="running", command=command)
        manifest["jobs"].append(row)
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print("START", name, flush=True)
        with (root / (name + ".log")).open("x") as handle:
            process = subprocess.Popen(command, cwd=course, env=env, stdout=handle,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=900)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)
                row.update(status="failed", reason="timeout", exit_code=process.returncode)
                manifest["status"] = "failed"
                (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
                raise TimeoutError(name)
        row.update(exit_code=code, status="completed" if code == 0 else "failed")
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
        if code:
            manifest["status"] = "failed"
            (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
            raise RuntimeError(f"functional check failed: {name}")
        print("DONE", name, flush=True)
    manifest.update(status="completed", finished=datetime.now(timezone.utc).isoformat())
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
