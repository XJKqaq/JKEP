"""真实 Qwen3 MoE 学习入口：vLLM引擎 -> 自定义Runner -> NCCL EP前向。

复用已验证的compile/Graph启动器及真实权重加载，不复制适配逻辑。
默认hybrid、TP2/DP2/EP4、短Prefill+四请求Decode；不是模拟MoE，不做性能测量。
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def resolve_gpu_uuids(gpus: str) -> str:
    """将用户填写的nvidia-smi编号固定成UUID，并拒绝已被计算进程占用的卡。"""
    listing = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
    mapping = dict(tuple(value.strip() for value in row.split(",")) for row in listing.splitlines() if row.strip())
    if any(index not in mapping for index in gpus.split(",")):
        raise ValueError(f"GPU编号不存在：请求{gpus}，可见编号{list(mapping)}")
    selected = [mapping[index] for index in gpus.split(",")]
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True)
    busy = [row for row in processes.splitlines() if row.split(",")[0].strip() in selected]
    if busy:
        raise RuntimeError(f"所选GPU已有计算进程占用，请选择空闲卡：{busy}")
    return ",".join(selected)


def build_probe_arguments(args, output: Path) -> list[str]:
    """生成现有实验驱动的参数；真实模型路径/GPU号由外部提供。"""
    command = ["--model", args.model, "--output", str(output), "--gpus", args.gpus,
               "--tp", "2", "--dp", "2", "--backend", "simple", "--mode", "hybrid",
               "--variant", args.variant, "--max-batched-tokens", "128", "--max-model-len", "1024",
               "--max-seqs", "8", "--capture-sizes", "4", "16", "128",
               "--chunk-size", "16", "--pipeline-budget-mib", "4096", "--max-pipelines", "128",
               "--kv-cache-mib", str(args.kv_cache_mib), "--gpu-memory-utilization", "0.90",
               "--warmup", "1", "--repeats", "1", "--check-only",
               "--cases", "prefill_b1_s128", "decode_b4"]
    if args.prepare_only:
        command.append("--prepare-only")
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="真实Qwen3-30B-A3B本地目录")
    parser.add_argument("--gpus", required=True, help="四张空闲GPU，例如3,5,6,7；TP2/DP2/EP4")
    parser.add_argument("--variant", choices=("base", "pipeline", "fp8"), default="base",
                        help="base便于看ep_forward_simple；pipeline/fp8分别看已有扩展，不包含两者组合")
    parser.add_argument("--kv-cache-mib", type=int, default=512)
    parser.add_argument("--output", type=Path, help="新目录；默认results/debug-vllm-engine-时间戳")
    parser.add_argument("--prepare-only", action="store_true", help="仅准备源码副本，方便预先下断点；不加载模型")
    parser.add_argument("--dry-run", action="store_true", help="只打印参数；无vLLM依赖/不访问GPU/不创建目录")
    args = parser.parse_args()
    gpus = args.gpus.split(",")
    if len(gpus) != 4 or len(set(gpus)) != 4 or any(not value.isdigit() for value in gpus):
        parser.error("gpus要求四个不重复的GPU编号，例如3,5,6,7")
    if args.kv_cache_mib < 1:
        parser.error("kv-cache-mib必须为正整数")
    root = Path(__file__).resolve().parents[1]
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    output = (args.output or root / "results" / f"debug-vllm-engine-{timestamp}").resolve()
    probe_args = build_probe_arguments(args, output)
    print(json.dumps(dict(output=str(output), variant=args.variant,
                          worker=str(output / "probe-worker.py"),
                          runner=str(output / "source/jkep/integration/simple_runner.py"),
                          core=str(output / "source/jkep/model/moe_simple.py"),
                          log=str(output / "run.log"), arguments=probe_args), ensure_ascii=False, indent=2), flush=True)
    if args.dry_run:
        return 0
    # 绑定UUID消除编号排序歧义；预检不能原子预留GPU，其他任务仍可能随后进入。
    requested_gpus = args.gpus
    args.gpus = resolve_gpu_uuids(args.gpus) if not args.prepare_only else args.gpus
    probe_args = build_probe_arguments(args, output)
    print(json.dumps(dict(requested_nvidia_smi_indices=requested_gpus, cuda_visible_devices=args.gpus),
                     ensure_ascii=False), flush=True)
    # 入口断点D0：随后驱动生成独立源码副本，再由torchrun启动四个真实引擎worker。
    # subProcess=true可让debugpy跟入子进程。实际执行的是上面打印的源码副本。
    from experiments.prefill_piecewise.run import main as launch_probe

    original_argv = sys.argv
    try:
        sys.argv = ["experiments/prefill_piecewise/run.py", *probe_args]
        return launch_probe()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    sys.exit(main())
