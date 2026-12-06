"""Fresh-process ABBA Graph comparisons; require idle selected GPUs first.

No background polling or automatic launch. --dry-run prints exact commands.
Both sides use FULL_AND_PIECEWISE: prefill compiled segments, decode full graph.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--dp", type=int, default=2)
    parser.add_argument(
        "--candidate",
        choices=("fused", "fp8", "pipeline"),
        default="fused",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.model = str(Path(args.model).resolve())
    devices = args.gpus.split(",")
    if len(devices) != args.tp * args.dp or min(args.warmup, args.repeats) < 1:
        parser.error("GPU count must equal TP*DP; positive warmup/repeats")
    root = Path(__file__).resolve().parents[2]
    base = []
    candidate = ["--variant", args.candidate]
    if args.candidate == "fused":
        base = ["--variant", "base"]
    if args.candidate == "fp8":
        base = ["--variant", "fp8_reference"]
    if args.candidate == "pipeline":
        base = ["--variant", "fused"]
    jobs = []
    for block, side in ((1, "base"), (1, "candidate"), (2, "candidate"), (2, "base")):
        name = f"block{block}-{side}"
        command = [
            sys.executable,
            str(root / "experiments/prefill_piecewise/run.py"),
            "--model",
            args.model,
            "--mode",
            "hybrid",
            "--output",
            str(args.output / name),
            "--gpus",
            args.gpus,
            "--tp",
            str(args.tp),
            "--dp",
            str(args.dp),
            "--warmup",
            str(args.warmup),
            "--repeats",
            str(args.repeats),
            *(base if side == "base" else candidate),
        ]
        jobs.append(dict(name=name, side=side, block=block, command=command))
    if args.dry_run:
        print(
            json.dumps(
                dict(
                    candidate=args.candidate,
                    jobs=jobs,
                    phase_modes=dict(prefill="compile+PIECEWISE", decode="FULL"),
                ),
                indent=2,
            )
        )
        return
    snapshots = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
        text=True,
    )
    mapping = {
        line.split(",")[0].strip(): line.split(",")[1].strip()
        for line in snapshots.splitlines()
    }
    if any(d not in mapping for d in devices):
        parser.error("selected GPU not present")
    active = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    if any(
        line.split(",")[0].strip() in {mapping[d] for d in devices}
        for line in active.splitlines()
    ):
        raise RuntimeError(
            "selected GPU has a compute process; performance run deferred, no jobs launched"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        status="running",
        started=datetime.now(timezone.utc).isoformat(),
        candidate=args.candidate,
        gpus=args.gpus,
        model=args.model,
        jobs=[],
    )
    for job in jobs:
        row = dict(job, status="running")
        manifest["jobs"].append(row)
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        with (args.output / (job["name"] + ".log")).open("x") as log:
            completed = subprocess.run(
                job["command"], cwd=root, stdout=log, stderr=subprocess.STDOUT
            )
        row.update(
            status="completed" if completed.returncode == 0 else "failed",
            exit_code=completed.returncode,
        )
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        if completed.returncode:
            raise RuntimeError(f"comparison failed: {job['name']}")
    manifest["status"] = "completed"
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
