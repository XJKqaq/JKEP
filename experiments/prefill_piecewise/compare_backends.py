"""同卡 A/B/B/A 比较原版与简化版的 compile + PIECEWISE prefill。

每任务新进程；不启用二次优化。可暂停调用者确认属于自己的 gpu-idle-monitor
占用任务，整个测试结束或异常退出时均恢复原管理器。不会终止其他 GPU 进程。
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--dp", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--reservation-control", type=Path)
    parser.add_argument("--reservation-profile", type=Path)
    parser.add_argument(
        "--cases",
        nargs="+",
        default=[
            "prefill_b1_s16",
            "prefill_b1_s128",
            "prefill_b1_s256",
            "prefill_b1_s257",
            "prefill_b1_s512",
            "prefill_b1_s2048",
            "prefill_b4_s512",
        ],
    )
    args = parser.parse_args()
    selected = [int(x) for x in args.gpus.split(",")]
    if len(set(selected)) != args.tp * args.dp or min(args.warmup, args.repeats) < 1:
        parser.error(
            "unique GPU count must equal TP*DP; warmup/repeats must be positive"
        )
    if bool(args.reservation_control) != bool(args.reservation_profile):
        parser.error("reservation control/profile must be provided together")
    root = Path(__file__).resolve().parents[2]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(status="preparing", gpus=selected, mode="piecewise", jobs=[])

    def save():
        tmp = out / "manifest.tmp"
        tmp.write_text(json.dumps(manifest, indent=2))
        tmp.replace(out / "manifest.json")

    control = None
    original = None
    current = None
    interrupted = False

    def on_signal(*_):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise KeyboardInterrupt(
                "comparison interrupted; restore original reservation"
            )

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    def stop_test_tree(process):
        descendants = {process.pid}
        for _ in range(8):
            for p in Path("/proc").iterdir():
                if not p.name.isdigit():
                    continue
                try:
                    parent = int((p / "stat").read_text().rsplit(")", 1)[1].split()[1])
                    if parent in descendants and p.stat().st_uid == os.getuid():
                        descendants.add(int(p.name))
                except (FileNotFoundError, ProcessLookupError):
                    pass
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for pid in descendants:
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                continue

    save()
    try:
        if args.reservation_control:
            spec = importlib.util.spec_from_file_location(
                "reservation_control", args.reservation_control / "remote_control.py"
            )
            control = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(control)
            original = control.read_job(args.reservation_control)
            if (
                not original
                or original["gpus"] != selected
                or not control.owns_job(args.reservation_control, original)
            ):
                raise RuntimeError("reservation identity/GPU selection does not match")
            if (Path("/proc") / str(original["pid"])).stat().st_uid != os.getuid():
                raise RuntimeError("reservation belongs to another user")
            manifest["original_reservation"] = {
                k: v
                for k, v in control.status(args.reservation_control).items()
                if k not in ("log", "token", "log_name")
            }
            save()
            control.terminate_job(args.reservation_control, original)
            for _ in range(120):
                if not control.owns_job(
                    args.reservation_control, original
                ) and not control.group_has_workers(original["pid"]):
                    break
                time.sleep(0.5)
            else:
                raise TimeoutError("original reservation did not stop")
            control.ensure_free(
                selected, control.gpu_inventory(), control.compute_processes()
            )
        else:
            # gpu-idle-monitor 查询工具仅用于确认无其他计算进程；未配置时由
            # nvidia-smi 快照交给调用者审查，禁止自动清理任何已有任务。
            raise ValueError(
                "this controlled comparison requires explicit reservation handoff"
            )
        manifest["status"] = "running"
        save()
        for index, backend in enumerate(("original", "simple", "simple", "original")):
            name = f"{index + 1}-{backend}"
            command = [
                sys.executable,
                str(Path(__file__).with_name("run.py")),
                "--model",
                args.model,
                "--output",
                str(out / name),
                "--backend",
                backend,
                "--mode",
                "piecewise",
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
                "--cases",
                *args.cases,
            ]
            row = dict(name=name, backend=backend, status="running", command=command)
            manifest["jobs"].append(row)
            save()
            print("START", name, flush=True)
            start = time.monotonic()
            with (out / (name + ".log")).open("x") as log:
                current = subprocess.Popen(
                    command,
                    cwd=root,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    code = current.wait(timeout=1600)
                except BaseException:
                    stop_test_tree(current)
                    raise
            current = None
            row.update(
                exit_code=code,
                status="completed" if code == 0 else "failed",
                seconds=time.monotonic() - start,
            )
            save()
            print("DONE", name, code, flush=True)
            if code:
                raise RuntimeError(f"{name} failed; inspect {out / (name + '.log')}")
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if control is not None and original is not None:
            if control.owns_job(args.reservation_control, original):
                manifest["restoration"] = "original_still_running"
            else:
                manifest["restoration"] = "starting"
                save()
                for _ in range(90):
                    try:
                        control.ensure_free(
                            selected,
                            control.gpu_inventory(),
                            control.compute_processes(),
                        )
                        state = control.start(
                            args.reservation_control,
                            dict(package=str(args.reservation_profile)),
                            selected,
                        )
                        manifest["restoration"] = "started"
                        manifest["restored_reservation"] = {
                            k: v
                            for k, v in state.items()
                            if k not in ("log", "token", "log_name")
                        }
                        print(
                            "ORIGINAL_RESERVATION_RESTARTED", state["pid"], flush=True
                        )
                        break
                    except ValueError:
                        time.sleep(1)
                else:
                    manifest["restoration"] = "failed"
        save()


if __name__ == "__main__":
    main()
