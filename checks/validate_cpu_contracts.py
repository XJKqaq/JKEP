"""Run CPU references/launch contracts and retain logs, status and source hashes."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


MODULES = (
    "checks.test_reference", "checks.test_dedup", "checks.test_extended_topology",
    "checks.test_model_config", "checks.test_benchmark_boundaries",
    "checks.test_compare_vllm_moe", "checks.test_moe_mode_benchmark",
    "checks.test_vllm_simple", "checks.test_simple_forward.SimpleDemoTests",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="existing directory; refuse to overwrite CPU evidence")
    args = parser.parse_args()
    course = Path(__file__).resolve().parents[1]
    dependencies = [course / name for name in (
        "validation/model_info.py", "test/serve.py", "test/serve_simple.py", "test/debug_ep_forward.py")]
    if not args.output.is_dir():
        parser.error("--output must be an existing functional-results directory")
    for path in dependencies:
        if not path.is_file():
            parser.error(f"missing test dependency: {path}; synchronize the repository test helpers")
    log, result_path = args.output / "cpu-tests.log", args.output / "cpu-tests.json"
    if log.exists() or result_path.exists():
        parser.error("CPU evidence exists; use a new output directory")
    command = [sys.executable, "-m", "unittest", *MODULES, "-v"]
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", JKEP_BACKEND="native", VLLM_PLUGINS="",
               OMP_NUM_THREADS="1", PYTHONPATH=str(course) + ":" + str(course / ".packages"))
    started = time.monotonic()
    try:
        completed = subprocess.run(command, cwd=course, env=env, capture_output=True, text=True, timeout=120)
        output, code = completed.stdout + completed.stderr, completed.returncode
    except subprocess.TimeoutExpired as error:
        def decode(value):
            return value.decode(errors="replace") if isinstance(value, bytes) else (value or "")
        output, code = decode(error.stdout) + decode(error.stderr) + "\nCPU suite timed out.\n", 124
    with log.open("x") as stream:
        stream.write(output)
    count = re.search(r"Ran (\d+) tests", output)
    sources = [course / "checks" / (module.split(".")[1] + ".py") for module in MODULES]
    sources += [Path(__file__), *dependencies]
    result = dict(status="pass" if code == 0 else "failed", exit_code=code,
                  tests_run=int(count.group(1)) if count else None,
                  skipped=len(re.findall(r"\.\.\. skipped ", output)),
                  timestamp=datetime.now(timezone.utc).isoformat(), command=command,
                  total_seconds=time.monotonic() - started,
                  environment={key: env[key] for key in ("CUDA_VISIBLE_DEVICES", "JKEP_BACKEND", "OMP_NUM_THREADS")},
                  source_sha256={str(path.relative_to(course)): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in sources})
    with result_path.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(output, end="")
    return code


if __name__ == "__main__":
    sys.exit(main())
