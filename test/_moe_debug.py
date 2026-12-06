"""两个学习入口共用的准备、Graph 捕获和结果检查；不依赖 vLLM。

这里不实现 MoE 算法。所有 Host 回读/打印都在 Graph 外；GPU 算法直接调用
experiments/workspace_reuse 中已验证的实现。仅初始化函数会创建 NCCL 进程组。
"""

import argparse
from datetime import timedelta
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import traceback


def add_arguments(parser: argparse.ArgumentParser, *, tokens: int) -> None:
    parser.add_argument("--tokens", type=int, default=tokens, help="每个 EP 来源 Rank 的 N，不是全局总数")
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--expert-hidden-size", type=int, default=96)
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--routing", choices=("uniform", "hot", "local"), default="uniform")
    parser.add_argument("--empty-rank", type=int, help="让指定 EP rank 的输入为零行；仍参与全部通信")
    parser.add_argument("--seed", type=int, default=713)
    parser.add_argument("--replays", type=int, default=3, help="每次换输入/路由，再回放同一张图")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--timeout-seconds", type=int, default=1800, help="多进程单步调试暂停也计入超时")
    parser.add_argument("--show-values", action="store_true", help="Graph 外打印前几行数据")
    parser.add_argument("--skip-torch-reference", action="store_true", help="大尺寸学习时跳过慢速独立 Torch 对照，仍检查优化基线")
    parser.add_argument("--profile", action="store_true", help="仅对额外的 Graph replay 开启 cudaProfilerApi 区间")
    parser.add_argument("--output", type=Path, help="可选结果目录；rank JSON 拒绝覆盖")


def validate_arguments(parser: argparse.ArgumentParser, args) -> None:
    p = int(os.environ.get("WORLD_SIZE", "1"))
    if args.tokens < 0 or args.hidden_size < 2 or args.hidden_size % 2:
        parser.error(f"要求 N>=0、H>=2 且 H 为偶数，实际 N={args.tokens}, H={args.hidden_size}")
    if args.expert_hidden_size < 1 or args.num_experts < 1 or args.num_experts % p:
        parser.error(f"要求 F>=1、E>=1 且 E%EP==0，实际 F={args.expert_hidden_size}, E={args.num_experts}, EP={p}")
    if not 1 <= args.top_k <= args.num_experts:
        parser.error(f"要求 1<=K<=E，实际 K={args.top_k}, E={args.num_experts}")
    if args.routing != "uniform" and args.top_k > args.num_experts // p:
        parser.error("hot/local 要求 Top-K 不超过本地专家数，以保证一行内专家不重复")
    if args.empty_rank is not None and not 0 <= args.empty_rank < p:
        parser.error(f"empty-rank={args.empty_rank} 必须在 [0,{p})")
    if min(args.warmup, args.replays, args.timeout_seconds) < 1:
        parser.error("warmup/replays/timeout-seconds 必须为正整数")
    if args.output and any(args.output.glob("rank*.json")):
        parser.error(f"结果目录已有 rank JSON，请使用新目录：{args.output}")


def initialize(args):
    """torchrun 的 global/local/EP rank；无 TP/DP 子组，WORLD 就是 EP 组。"""
    import torch
    import torch.distributed as dist

    if "LOCAL_RANK" not in os.environ:
        raise RuntimeError("请用 torchrun --standalone --nproc-per-node=1/2/4 启动")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dist.init_process_group("nccl", timeout=timedelta(seconds=args.timeout_seconds), device_id=device)
    rank, p = dist.get_rank(), dist.get_world_size()
    sizes = tuple(0 if r == args.empty_rank else args.tokens for r in range(p))
    print(f"[global/EP rank={rank}/{p}, local_rank={os.environ['LOCAL_RANK']}] "
          f"source_rows={sizes}, experts=[{rank * (args.num_experts // p)},"
          f"{(rank + 1) * (args.num_experts // p)})", flush=True)
    return device, rank, p, sizes


def make_weights(args, rank, p, device):
    """本 rank 完整专家矩阵：BF16 连续 [L,2F,H]、[L,H,F]，L=E/P。"""
    import torch

    torch.manual_seed(args.seed + 10000 + rank)
    l, h, f = args.num_experts // p, args.hidden_size, args.expert_hidden_size
    up = torch.empty(l, 2 * f, h, device=device, dtype=torch.bfloat16).normal_(std=h**-0.5)
    down = torch.empty(l, h, f, device=device, dtype=torch.bfloat16).normal_(std=f**-0.5)
    return up, down


def make_inputs(args, rank, p, sizes, device, seed):
    """模拟 Router 的输出：BF16 x[N,H]、int32 ids[N,K]、FP32 w[N,K]。

    Top-K 尚未展开，仍是来源 Token 顺序；每行 K 个不同全局专家号。
    hot 全发 owner0，local 只发本 rank；zero source 仍保持合法二维空 shape。
    """
    import torch

    torch.manual_seed(seed + rank)
    n, h, k, e = sizes[rank], args.hidden_size, args.top_k, args.num_experts
    x = torch.randn(n, h, device=device, dtype=torch.bfloat16) * 0.5
    candidates = e if args.routing == "uniform" else e // p
    ids = torch.randn(n, candidates, device=device).topk(k, dim=-1).indices.int()
    if args.routing == "local":
        ids += rank * (e // p)
    w = torch.softmax(torch.randn(n, k, device=device), dim=-1)
    return x, ids, w


def show_tensor(name, value, *, values=False):
    print(f"[rank {os.environ['RANK']}] {name}: shape={tuple(value.shape)}, "
          f"dtype={value.dtype}, device={value.device}, stride={value.stride()}", flush=True)
    if values:
        # 只打印局部数据；.cpu() 引起同步，绝不放进捕获或计时区间。
        sample = value.reshape(-1, value.shape[-1])[:4, :8].float().cpu().tolist()
        print(f"  sample[:4,:8]={sample}", flush=True)


def capture_forward(forward, warmup):
    """current 准备输入 -> side 预热/捕获 -> current 回放；无模型编译。"""
    import torch

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(warmup):
            forward()  # 在这里 F11，观察 Python 编排；Triton JIT/NCCL 初始化在图外。
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    # 流水线内部另有 comm stream，forward 末尾会 join，满足多流捕获要求。
    with torch.cuda.graph(graph, stream=side):
        output = forward()
    return graph, output, side


def compare(actual, expected, *, atol=0, rtol=0):
    """输出值、shape、dtype、device、有限性；仅在 Graph 外执行。"""
    import torch

    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.device == expected.device
    assert bool(torch.isfinite(actual).all() & torch.isfinite(expected).all())
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    delta = (actual.float() - expected.float()).abs()
    return dict(exact=torch.equal(actual, expected), max_abs=float(delta.max()) if delta.numel() else 0.0,
                atol=atol, rtol=rtol)


def quantization_error(actual, original):
    """同输入/路由下量化输出与原 BF16 输出的差异，仅报告，不冒充模型质量验收。

    输入均为同设备、相同 shape/dtype 的 [N,H]。不对接近零的单个元素计算相对
    百分比；relative_l2=||actual-original||2/||original||2。零参考向量时返回 None。
    """
    import torch

    assert actual.shape == original.shape and actual.dtype == original.dtype
    assert actual.device == original.device
    assert bool(torch.isfinite(actual).all() & torch.isfinite(original).all())
    a, b = actual.float(), original.float()
    delta = a - b
    error_sq = float(delta.square().sum(dtype=torch.float64))
    original_sq = float(b.square().sum(dtype=torch.float64))
    actual_sq = float(a.square().sum(dtype=torch.float64))
    dot = float((a * b).sum(dtype=torch.float64))
    n = a.numel()
    return dict(elements=n, max_abs=float(delta.abs().max()) if n else 0.0,
                rmse=(error_sq / n)**0.5 if n else 0.0,
                relative_l2=(error_sq / original_sq)**0.5 if original_sq else None,
                cosine_similarity=dot / (actual_sq * original_sq)**0.5 if actual_sq and original_sq else None,
                error_sq=error_sq, original_sq=original_sq, actual_sq=actual_sq, dot=dot,
                quality_threshold_applied=False)


def profile_replay(graph, label):
    """Nsight 只采集额外三次回放；预热、捕获、Reference 检查不在区间中。"""
    import torch
    import torch.distributed as dist

    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.profiler.start()
    with torch.cuda.nvtx.range(label):
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def finish(args, report):
    """先完整落盘，再退出；沿用该项目 captured-NCCL 调试脚本的退出边界。"""
    import torch
    import torch.distributed as dist

    report.update(status="pass", rank=dist.get_rank(), ep_size=dist.get_world_size(),
                  local_rank=int(os.environ["LOCAL_RANK"]), config=vars(args).copy(),
                  torch=torch.__version__, cuda=torch.version.cuda,
                  triton=importlib.metadata.version("triton"), gpu=torch.cuda.get_device_name(),
                  performance_measured=False, vllm_used=False, torch_compile_used=False)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / f"rank{dist.get_rank()}.json").open("x") as file:
            json.dump(report, file, ensure_ascii=False, indent=2, default=str)
    print(json.dumps(report, ensure_ascii=False, default=str), flush=True)
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()
    sys.stdout.flush()
    sys.stderr.flush()
    # 不在捕获过 NCCL 后调用 destroy_process_group；不声称验证了框架正常关闭。
    os._exit(0)


def run(main):
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        # 非零退出交给 torchrun 终止同一次任务的其余 rank，避免析构 NCCL 图时挂起。
        os._exit(1)
