"""用 ep_forward_simple 运行 Qwen3 MoE 的 vLLM 0.32 OpenAI 兼容服务。

默认四卡 TP2/DP2/EP4、BF16、eager。长 prefill 由框架分块，EP 始终为固定容量 NCCL。
"""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dp-size", type=int, choices=(1, 2), default=2)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-batched-tokens", type=int, default=256)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--gpu-memory-utilization", type=float, default=.90)
    parser.add_argument("--kv-cache-mib", type=int)
    parser.add_argument("--cudagraph-capture-sizes", type=int, nargs="+", help="可选：仅decode捕获，所有桶大小在1..256")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18138)
    parser.add_argument("--dry-run", action="store_true", help="只打印命令与关键环境，不导入vLLM或加载模型")
    args = parser.parse_args()
    if args.cudagraph_capture_sizes is not None and any(not 1 <= n <= 256 for n in args.cudagraph_capture_sizes):
        parser.error("cudagraph capture sizes must be within 1..256")
    if not 1 <= args.max_batched_tokens <= 256:
        parser.error("max-batched-tokens must be within 1..256 for ep_forward_simple")
    if (not 1 <= args.max_num_seqs <= args.max_batched_tokens or args.max_model_len < 1
            or not 0 < args.gpu_memory_utilization < 1 or not 1 <= args.port <= 65535
            or (args.kv_cache_mib is not None and args.kv_cache_mib < 1)):
        parser.error("require positive length/KV, 1<=max-num-seqs<=token budget, utilization in (0,1), valid port")
    environment = dict(
        VLLM_PLUGINS="jkep_simple", JKEP_BACKEND="jkep", JKEP_MODEL_FAMILY="qwen3_moe",
        JKEP_TRANSPORT="nccl", JKEP_OWNER_FIXED="auto", JKEP_RETURN_DTYPE="auto",
        JKEP_SHARED_STREAM="off", VLLM_MOE_SKIP_PADDING="0", VLLM_WORKER_MULTIPROC_METHOD="spawn",
        JKEP_STAGE_TIMING="0", OMP_NUM_THREADS="1",
    )
    command = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", args.model,
        "--served-model-name", "jkep-simple", "--dtype", "bfloat16",
        "--tensor-parallel-size", "2", "--enable-expert-parallel",
        "--all2all-backend", "allgather_reducescatter", "--moe-backend", "triton",
        "--distributed-executor-backend", "mp", "--enforce-eager", "--no-async-scheduling",
        "--enable-chunked-prefill", "--no-enable-prefix-caching", "--seed", "13",
        "--max-model-len", str(args.max_model_len), "--max-num-batched-tokens", str(args.max_batched_tokens),
        "--max-num-seqs", str(args.max_num_seqs), "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--host", args.host, "--port", str(args.port),
    ]
    if args.dp_size == 2:
        command += ["--data-parallel-size", "2", "--data-parallel-size-local", "2", "--data-parallel-backend", "mp"]
    if args.kv_cache_mib is not None:
        command += ["--kv-cache-memory-bytes", str(args.kv_cache_mib * 1024 * 1024)]
    if args.cudagraph_capture_sizes is not None:
        command.remove("--enforce-eager")
        command += ["--compilation-config", json.dumps(dict(
            mode=0, cudagraph_mode="FULL_DECODE_ONLY",
            cudagraph_capture_sizes=sorted(set(args.cudagraph_capture_sizes))))]
    if args.dry_run:
        print(json.dumps(dict(command=command, environment=environment), ensure_ascii=False, indent=2))
        return
    from jkep.integration.config import model_metadata, vllm_version

    if vllm_version() != "0.32.0":
        parser.error(f"this launcher requires vLLM 0.32.0, got {vllm_version()}")
    if model_metadata(args.model)["model_family"] != "qwen3_moe":
        parser.error("this launcher supports Qwen3 MoE only")
    os.environ.update(environment)
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
