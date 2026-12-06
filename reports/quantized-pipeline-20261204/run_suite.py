"""按顺序验证 W8A16+双缓冲+CUDA Graph；不测性能，不恢复GPU占位。

在服务器运行；每个任务启动前检查所用GPU没有计算进程，所有命令/退出码/源码
哈希落盘。--phase small 先验尾块/空来源，--phase long 验每来源8192的Qwen专家尺寸。
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("small", "long"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sources = ["test/debug_moe_pipeline.py", "test/_moe_debug.py", "test/debug_moe_quantization.py",
               "experiments/workspace_reuse/core.py", "experiments/workspace_reuse/pipeline.py",
               "experiments/workspace_reuse/quantized_gemm.py", "experiments/workspace_reuse/quantization.py",
               "reference/moe.py", "reference/expert.py", "reference/dispatch.py"]
    hashes = {}
    for name in sources:
        data = (args.root / name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        target = args.output / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    (args.output / "source-sha256.json").write_text(json.dumps(hashes, indent=2))
    if args.phase == "small":
        cases = [("small-row", 2, ["--quantization", "row"]),
                 ("small-block-tail-empty", 2, ["--quantization", "block", "--block-shape", "17", "19",
                  "--tokens", "19", "--chunk-size", "8", "--hidden-size", "66",
                  "--expert-hidden-size", "95", "--top-k", "8", "--empty-rank", "0"]),
                 ("small-row-hot", 2, ["--quantization", "row", "--routing", "hot", "--top-k", "1"])]
    else:
        common = ["--tokens", "8192", "--chunk-size", "2048", "--hidden-size", "2048",
                  "--expert-hidden-size", "768", "--num-experts", "128", "--top-k", "8",
                  "--pipeline-budget-mib", "4096"]
        cases = [(f"ep{p}-{layout}", p, [*common, "--quantization", layout])
                 for p in (2, 4, 8) for layout in ("row", "block")]
    records = []
    for name, p, extra in cases:
        devices = ",".join(map(str, range(p)))
        busy = subprocess.check_output(["nvidia-smi", "-i", devices, "--query-compute-apps=pid",
                                        "--format=csv,noheader,nounits"], text=True).strip()
        if busy:
            raise RuntimeError(f"GPU {devices} 已有计算进程，停止而不抢占：{busy}")
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=devices, CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONPATH=str(args.root),
                   OMP_NUM_THREADS="1", NCCL_SOCKET_IFNAME="lo", GLOO_SOCKET_IFNAME="lo")
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={p}",
                   "--max-restarts=0", "test/debug_moe_pipeline.py", "--timeout-seconds", "300",
                   "--measure-quantization-error", "--output", str(args.output / name), *extra]
        print("RUN", name, flush=True)
        entry = dict(name=name, command=command, visible_gpus=devices, status="running")
        records.append(entry)
        (args.output / "manifest.json").write_text(json.dumps(records, indent=2))
        try:
            with (args.output / f"{name}.log").open("w") as log:
                result = subprocess.Popen(command, cwd=args.root, env=env, stdout=log,
                                          stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    result.wait(timeout=600)
                except subprocess.TimeoutExpired:
                    os.killpg(result.pid, signal.SIGTERM)
                    try:
                        result.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(result.pid, signal.SIGKILL)
                        result.wait()
                    raise
            entry.update(status="pass" if result.returncode == 0 else "fail", returncode=result.returncode)
        except subprocess.TimeoutExpired:
            entry.update(status="timeout")
            raise
        finally:
            (args.output / "manifest.json").write_text(json.dumps(records, indent=2))
        print("RESULT", name, entry["status"], flush=True)
        if result.returncode:
            print((args.output / f"{name}.log").read_text()[-8000:], flush=True)
            sys.exit(result.returncode)
    print("ALL_PASS", len(records), flush=True)


if __name__ == "__main__":
    main()
