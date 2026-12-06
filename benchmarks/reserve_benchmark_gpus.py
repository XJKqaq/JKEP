"""本次性能实验的显存占位：空闲时19GiB/卡，测量时仅保留3GiB静态缓冲。

占位不执行计算，不能提供硬件排他锁。只有本次编排器切换状态；不干预其他进程。
"""

import argparse
import json
import os
from pathlib import Path
import time
import uuid


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value))
    temporary.replace(path)


def request_state(directory: str | Path, state: str, timeout: float = 120) -> dict:
    """请求占位进程交接显存，并等待同一序号的确认；不在测量区间内调用。"""
    if state not in ("hold", "benchmark", "stop"):
        raise ValueError(f"unknown reservation state: {state}")
    root = Path(directory)
    sequence = uuid.uuid4().hex
    write_json(root / "command.json", dict(sequence=sequence, state=state))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ack = root / "ack.json"
        if ack.exists():
            result = json.loads(ack.read_text())
            if result["sequence"] == sequence:
                return result
        time.sleep(.05)
    raise TimeoutError(f"GPU reservation did not acknowledge {state}: {root}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True)
    args = parser.parse_args()
    import torch

    root = Path(args.directory)
    root.mkdir(parents=True, exist_ok=False)
    base, extra = [], []
    for index in range(torch.cuda.device_count()):
        base.append(torch.empty(3 * 1024**3, dtype=torch.uint8, device=f"cuda:{index}"))
    write_json(root / "owner.json", dict(pid=os.getpid(), visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        base_bytes_per_gpu=3*1024**3, idle_bytes_per_gpu=19*1024**3))
    sequence, state = "initial", "hold"
    while True:
        if state == "hold" and not extra:
            # 独立Tensor/独立进程；不会在测试迭代中读写。旧模型退出时可能短暂未释放驱动页，稍后重试。
            for index in range(torch.cuda.device_count()):
                while True:
                    try:
                        extra.append(torch.empty(16 * 1024**3, dtype=torch.uint8, device=f"cuda:{index}"))
                        break
                    except torch.OutOfMemoryError:
                        time.sleep(.2)
        elif state in ("benchmark", "stop"):
            extra.clear()
            for index in range(torch.cuda.device_count()):
                with torch.cuda.device(index):
                    torch.cuda.empty_cache()
        write_json(root / "ack.json", dict(sequence=sequence, state=state, pid=os.getpid()))
        print("RESERVATION", state, flush=True)
        if state == "stop":
            break
        while True:
            command = root / "command.json"
            if command.exists():
                value = json.loads(command.read_text())
                if value["sequence"] != sequence:
                    sequence, state = value["sequence"], value["state"]
                    break
            time.sleep(.1)


if __name__ == "__main__":
    main()
