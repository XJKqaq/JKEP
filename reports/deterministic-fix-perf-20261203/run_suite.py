"""Cold-compile policy comparison on one GPU set; restore the user's holder."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    temporary.replace(path)


def inventory():
    return subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu,temperature.gpu,clocks.current.sm,power.draw",
        "--format=csv,noheader",
    ], text=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    snapshot = out / "project"
    skip = shutil.ignore_patterns("__pycache__")
    for directory in ("jkep", "checks", "experiments/workspace_reuse"):
        shutil.copytree(root / directory, snapshot / directory, ignore=skip)
    scripts = snapshot / "experiments/prefill_piecewise"
    scripts.mkdir(parents=True)
    for name in ("run.py", "worker.py", "backend_options.py", "check_long_results.py"):
        shutil.copy2(root / "experiments/prefill_piecewise" / name, scripts / name)
    # Keep all eight numerical cases. Time only three pure-prefill sizes.
    worker = scripts / "worker.py"
    before = worker.read_text()
    old = "for repeat in range(0 if args.check_only else args.repeats):"
    new = "for repeat in range(0 if args.check_only or case['name'] not in ('prefill_b1_s4096', 'prefill_b1_s8192', 'prefill_b1_s16384') else args.repeats):"
    assert before.count(old) == 1
    worker.write_text(before.replace(old, new))
    fixed = (scripts / "run.py").read_text()
    assert fixed.count('TORCHINDUCTOR_DETERMINISTIC="1"') == 1
    (scripts / "run_before_fix.py").write_text(fixed.replace(
        'TORCHINDUCTOR_DETERMINISTIC="1"', 'TORCHINDUCTOR_DETERMINISTIC="0"'
    ))
    holder_dir = Path.home() / ".local/share/gpu-idle-monitor"
    spec = importlib.util.spec_from_file_location("holder", holder_dir / "remote_control.py")
    holder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(holder)
    previous = holder.read_job(holder_dir)
    assert previous and previous["gpus"] == [0, 1, 2, 3]
    holder_profile = dict(package="/path/to/vllm/.vscode/qwen3-gpu-loop")
    records = []
    manifest = dict(
        started_at=datetime.now(timezone.utc).isoformat(),
        input_seed="make_cases Random(731 + 1009 * DP + 97 * request)",
        timing="max-rank wall-clock request-to-completion, pure prefill, Graph warmup excluded",
        timed_cases=["prefill_b1_s4096", "prefill_b1_s8192", "prefill_b1_s16384"],
        warmup=2, repeats=args.repeats, jobs=records,
        source_sha256={str(p.relative_to(snapshot)):hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted(snapshot.rglob("*.py"))},
    )
    env = os.environ.copy()
    # ZMQ adds a UUID to this path; Linux AF_UNIX paths must fit 107 bytes.
    task_tmp = Path(tempfile.mkdtemp(prefix="epperf-", dir=root.parent))
    env["TMPDIR"] = str(task_tmp)
    manifest["tmpdir"] = str(task_tmp)
    # Reverse the complete order in the second fresh-process round.
    order = [(0, "fused"), (1, "fused"), (1, "pipeline"), (0, "pipeline")]
    rounds = [order, list(reversed(order))]
    try:
        if holder.owns_job(holder_dir, previous):
            holder.terminate_job(holder_dir, previous)
        deadline = time.monotonic() + 90
        while holder.group_has_workers(previous["pid"]):
            if time.monotonic() > deadline:
                raise TimeoutError("original holder has not exited")
            time.sleep(1)
        for round_id, candidates in enumerate(rounds, 1):
            for policy, variant in candidates:
                free = inventory()
                selected = free.splitlines()[:4]
                assert all(int(row.split(",")[1].split()[0]) < 100 for row in selected), free
                name = f"r{round_id}-d{policy}-{variant}"
                directory = out / name
                launcher = scripts / ("run.py" if policy else "run_before_fix.py")
                command = [
                    sys.executable, str(launcher),
                    "--model", "/path/to/models/Qwen3-30B-A3B",
                    "--backend", "simple", "--variant", variant, "--mode", "piecewise",
                    "--gpus", "0,1,2,3", "--tp", "2", "--dp", "2",
                    "--max-batched-tokens", "16384", "--max-model-len", "17408",
                    "--capture-sizes", "128", "4096", "8192", "16384",
                    "--chunk-size", "2048", "--pipeline-budget-mib", "4096",
                    "--kv-cache-mib", "1024", "--gpu-memory-utilization", "0.9",
                    "--warmup", "2", "--repeats", str(args.repeats),
                    "--cases", "prefill_b1_s4096", "prefill_b1_s8192", "prefill_b1_s8193",
                    "prefill_b1_s16384", "prefill_b1_s16385", "prefill_b4_s2048",
                    "asymmetric_dp_long_prefill", "decode_long_prefill",
                    "--output", str(directory),
                ]
                row = dict(name=name, policy=policy, variant=variant, round=round_id,
                           command=command, resources_before=free, status="running")
                records.append(row)
                save(out / "manifest.json", manifest)
                print(json.dumps(dict(event="start", name=name)), flush=True)
                with (out / f"{name}.launch.log").open("x") as log:
                    code = subprocess.call(command, cwd=snapshot, env=env, stdout=log, stderr=subprocess.STDOUT)
                row.update(exit_code=code, status="completed" if code == 0 else "failed",
                           resources_after=inventory())
                save(out / "manifest.json", manifest)
                print(json.dumps(dict(event="finish", name=name, exit_code=code)), flush=True)
                if code:
                    raise RuntimeError(f"{name} failed with {code}")
    finally:
        # Do not free the user's cards at the end, including error exits.
        deadline = time.monotonic() + 90
        while True:
            try:
                state = holder.status(holder_dir)
                if not state.get("alive"):
                    holder.start(holder_dir, holder_profile, [0, 1, 2, 3])
                break
            except ValueError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(2)
        manifest["restoration"] = {k:holder.status(holder_dir).get(k)
                                   for k in ("state", "gpus", "pid", "alive", "log_name")}
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        save(out / "manifest.json", manifest)
        print(json.dumps(dict(event="holder_restarted", restoration=manifest["restoration"])), flush=True)


if __name__ == "__main__":
    main()
