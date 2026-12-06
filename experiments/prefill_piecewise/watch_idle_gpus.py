"""等待指定GPU全部空闲后只运行一次命令；不杀占用者，不分配GPU占位。

使用nvidia-smi只读轮询，空闲要求：每卡都存在、无计算进程、显存与利用率低于阈值。
进程列表使用GPU UUID匹配；查询异常、N/A或缺卡均视为非空闲。文件锁防止同一个
状态目录启动多个监视器。检查与CUDA加载并非原子操作，不能保证独占共享GPU。
"""

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def query_gpus(gpus, memory_limit, utilization_limit):
    """Host状态快照；无进程时仍需满足显存/利用率，不使用GPU allocation探测。"""
    def query(fields, category):
        result = subprocess.run(
            ["nvidia-smi", f"--query-{category}={fields}", "--format=csv,noheader,nounits"],
            text=True, capture_output=True, timeout=10, check=True,
        )
        return list(csv.reader(io.StringIO(result.stdout.strip()))) if result.stdout.strip() else []

    try:
        inventory = {}
        for index, uuid, memory, utilization in query("index,uuid,memory.used,utilization.gpu", "gpu"):
            inventory[int(index)] = dict(uuid=uuid.strip(), memory_mib=int(memory), utilization=int(utilization))
        processes = [dict(uuid=uuid.strip(), pid=int(pid))
                     for uuid, pid in query("gpu_uuid,pid", "compute-apps")]
        active = {p["uuid"] for p in processes}
        selected = {str(g):inventory.get(g) for g in gpus}
        idle = all(g in inventory and inventory[g]["uuid"] not in active
                   and inventory[g]["memory_mib"] <= memory_limit
                   and inventory[g]["utilization"] <= utilization_limit for g in gpus)
        return dict(idle=idle, gpus=selected, compute_processes=processes, checked_at=now())
    except (subprocess.SubprocessError, OSError, ValueError) as error:
        return dict(idle=False, error=str(error), checked_at=now())


def proc_identity(pid):
    try:
        path = Path("/proc") / str(pid)
        fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
        return dict(pid=pid, ppid=int(fields[1]), uid=path.stat().st_uid, ticks=int(fields[19]))
    except (OSError, IndexError, ValueError):
        return None


def stop_own_tree(pid):
    """只清理本次命令的已核实后代，包含torchrun/run.py新建的session。"""
    processes = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            info = proc_identity(int(entry.name))
            if info is not None:
                processes[info["pid"]] = info
    selected = {pid}
    while True:
        children = {p for p, info in processes.items() if info["ppid"] in selected}
        if children <= selected:
            break
        selected |= children
    owned = [processes[p] for p in selected if p in processes and processes[p]["uid"] == os.getuid()]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        # Signal children before their parent while PID/start-time checks still hold.
        for info in sorted(owned, key=lambda x:x["pid"] == pid):
            current = proc_identity(info["pid"])
            if current and current["uid"] == info["uid"] and current["ticks"] == info["ticks"]:
                try:
                    os.kill(info["pid"], sig)
                except ProcessLookupError:
                    pass
        if sig == signal.SIGTERM:
            time.sleep(3)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--cwd", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=float, default=1)
    parser.add_argument("--idle-samples", type=int, default=2)
    parser.add_argument("--memory-mib", type=int, default=100)
    parser.add_argument("--utilization", type=int, default=5)
    parser.add_argument("--command-timeout", type=float, default=7200)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        gpus = [int(g) for g in args.gpus.split(",")]
    except ValueError:
        parser.error("gpus must be comma-separated integer indices")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not gpus or min(gpus) < 0 or len(gpus) != len(set(gpus)) or not command:
        parser.error("unique nonnegative GPU indices and a command are required")
    if args.poll_seconds <= 0 or args.idle_samples < 1 or args.command_timeout <= 0:
        parser.error("poll-seconds, idle-samples and command-timeout must be positive")
    if args.memory_mib < 0 or not 0 <= args.utilization <= 100:
        parser.error("invalid memory/utilization thresholds")
    args.state_dir.mkdir(parents=True, exist_ok=True)
    lock = (args.state_dir / "watcher.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("another watcher already owns this state directory")
    state_path = args.state_dir / "status.json"
    if state_path.exists():
        parser.error("status already exists; use a fresh state directory")
    stopped = False

    def on_signal(signum, frame):
        nonlocal stopped
        stopped = True

    old_signals = {sig:signal.signal(sig, on_signal) for sig in (signal.SIGTERM, signal.SIGINT)}
    state = dict(status="waiting", watcher_pid=os.getpid(), watcher_identity=proc_identity(os.getpid()),
                 started_at=now(), gpus=gpus, command=command, cwd=str(args.cwd),
                 poll_seconds=args.poll_seconds, idle_samples=args.idle_samples,
                 memory_mib=args.memory_mib, utilization=args.utilization,
                 restored_holder=False)
    child = None
    consecutive = 0
    heartbeat = 0
    try:
        while not stopped:
            snapshot = query_gpus(gpus, args.memory_mib, args.utilization)
            state["last_snapshot"] = snapshot
            consecutive = consecutive + 1 if snapshot["idle"] else 0
            state["consecutive_idle"] = consecutive
            save(state_path, state)
            if consecutive >= args.idle_samples:
                # A fresh process-list check immediately before spawning; still no exclusivity guarantee.
                final = query_gpus(gpus, args.memory_mib, args.utilization)
                if final["idle"]:
                    state.update(status="starting", launch_snapshot=final, launch_at=now())
                    save(state_path, state)
                    with (args.state_dir / "benchmark.log").open("x") as log:
                        child = subprocess.Popen(command, cwd=args.cwd, stdout=log,
                                                 stderr=subprocess.STDOUT, start_new_session=True)
                        state.update(status="running", benchmark_pid=child.pid)
                        save(state_path, state)
                        print(json.dumps(dict(status="running", pid=child.pid)), flush=True)
                        started = time.monotonic()
                        while child.poll() is None and not stopped:
                            if time.monotonic() - started >= args.command_timeout:
                                state["timeout"] = True
                                stopped = True
                                break
                            time.sleep(args.poll_seconds)
                        if stopped and child.poll() is None:
                            stop_own_tree(child.pid)
                        code = child.wait(timeout=15)
                    state.update(status="cancelled" if stopped else ("completed" if code == 0 else "failed"),
                                 exit_code=code, finished_at=now())
                    save(state_path, state)
                    return code if code >= 0 else 128 - code
                consecutive = 0
            if time.monotonic() - heartbeat >= 30:
                print(json.dumps(dict(status="waiting", checked_at=snapshot["checked_at"], idle=snapshot["idle"])), flush=True)
                heartbeat = time.monotonic()
            time.sleep(args.poll_seconds)
        state.update(status="cancelled", finished_at=now())
        save(state_path, state)
        return 130
    except Exception as error:
        if child is not None and child.poll() is None:
            stop_own_tree(child.pid)
        state.update(status="failed", error=str(error), finished_at=now())
        save(state_path, state)
        raise
    finally:
        for sig, previous in old_signals.items():
            signal.signal(sig, previous)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
