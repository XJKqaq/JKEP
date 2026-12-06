"""单步学习 JK-EP：BF16、固定容量 NCCL、去重、融合 SwiGLU。

两张 4090：torchrun --standalone --nproc-per-node=2 test/debug_ep_forward.py
不依赖 vLLM、真实模型权重或 Peer/TMA；GPU 由外部 CUDA_VISIBLE_DEVICES 选择。
"""

import argparse
from datetime import timedelta
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=4, help="每个来源 Rank 的 Token 数 N，允许 0")
    parser.add_argument("--capacity", type=int, default=8, help="每目标固定行容量 C，所有 Rank 相同，N<=C<=256")
    parser.add_argument("--top-k", type=int, default=2, choices=(1, 2, 8))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--timeout-seconds", type=int, default=1800, help="调试暂停也计入进程组超时")
    args = parser.parse_args()
    if not 0 <= args.tokens <= args.capacity <= 256 or args.capacity < 1:
        parser.error("capacity 必须满足 0<=tokens<=capacity<=256 且 capacity>=1")
    if args.timeout_seconds <= 0:
        parser.error("timeout-seconds 必须为正整数")

    import torch
    import torch.distributed as dist
    from jkep.model.moe_simple import ep_forward_simple
    from jkep.model.contracts import validate_inputs
    from jkep.distributed.topology import ExpertParallelTopology
    from reference.moe import ep_forward_reference

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dist.init_process_group("nccl", timeout=timedelta(seconds=args.timeout_seconds))
    try:
        rank, size = dist.get_rank(), dist.get_world_size()
        e, h, f = 8, 32, 48
        if e % size:
            raise ValueError(f"num_experts={e} must be divisible by EP size={size}")
        local = e // size
        torch.manual_seed(args.seed)
        all_up = (torch.randn(e, 2 * f, h, device="cuda") * .1).bfloat16()
        all_down = (torch.randn(e, h, f, device="cuda") * .1).bfloat16()
        up = all_up[rank * local:(rank + 1) * local].contiguous()
        down = all_down[rank * local:(rank + 1) * local].contiguous()
        torch.manual_seed(args.seed + rank)
        x = torch.randn(args.tokens, h, device="cuda").bfloat16()
        # 默认 Top-2 中第一对专家在同一卡，第二对跨卡，展示可去重和不可去重的情况。
        pattern = torch.tensor([0, 1, 2, 6, 4, 5, 3, 7], device="cuda")
        ids = pattern[(torch.arange(args.tokens * args.top_k, device="cuda") + rank * 2) % e]
        ids = ids.reshape(args.tokens, args.top_k).contiguous()
        weights = torch.softmax(torch.randn(args.tokens, args.top_k, device="cuda"), -1)
        # 数值校验只在准备阶段执行；被调试的前向与原版 validate=False 路径一样不回读 GPU。
        validate_inputs(x, ids, weights, up, down, ExpertParallelTopology(e, size, rank))
        print(
            f"[global_rank={rank} local_rank={os.environ['LOCAL_RANK']} ep_rank={rank}/{size}] "
            f"N={args.tokens} C={args.capacity} H={h} F={f} E={e} K={args.top_k} "
            f"dtype={x.dtype} seed={args.seed} GPU={torch.cuda.get_device_name()} "
            f"torch={torch.__version__} CUDA={torch.version.cuda}", flush=True,
        )
        with torch.no_grad():
            # 在此处 F11，或在 model/moe_simple.py::ep_forward_simple 首行下断点。
            output = ep_forward_simple(x, ids, weights, up, down, dist.group.WORLD, args.capacity)
            expected, _ = ep_forward_reference(x, ids, weights, up, down, dist.group.WORLD)
            assert output.shape == x.shape and output.dtype == x.dtype and output.device == x.device
            torch.testing.assert_close(output, expected, atol=.02, rtol=.02)
        print(f"[rank {rank}] PASS: 独立 PyTorch/NCCL Reference 对照通过", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
