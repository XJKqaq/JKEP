"""面向单步学习的固定容量 NCCL 前向，沿用基线 Triton Kernel。

只保留 BF16、Token/目标 Rank 去重、单消息分发和融合 SwiGLU。
不负责 Router、vLLM、进程组生命周期或 Graph capture。
"""

import torch
import torch.distributed as dist
import triton

from jkep.distributed.all_to_all import equal_split_all_to_all
from jkep.distributed.topology import ExpertParallelTopology
from jkep.kernels.dedup_triton import (
    FIXED_OWNER_TRITON_MAX_TOKENS,
    _block_h,
    _gather_rows_kernel,
    _reduce_owner_kernel,
    combine_owner_partials_triton,
    pack_token_owners_fixed_triton,
    split_owner_rows,
)
from jkep.kernels.grouped_gemm.triton_impl import (
    _tile_config,
    build_device_plan,
    grouped_gate_up_swiglu,
    grouped_gemm,
)
from jkep.profiler.stages import Stages


def ep_forward_simple(
    tokens: torch.Tensor,  # [N,H] 连续 CUDA BF16，原始 Token 顺序。
    expert_ids: torch.Tensor,  # [N,K] int32/int64 全局专家编号，尚未展开 Top-K。
    routing_weights: torch.Tensor,  # [N,K] FP32，原始槽位顺序。
    gate_up_weights: torch.Tensor,  # [L,2F,H] 连续 BF16，本卡的 gate/up 权重。
    down_weights: torch.Tensor,  # [L,H,F] 连续 BF16，本卡的 down 权重。
    group: dist.ProcessGroup,  # 所有参与者已初始化的 NCCL EP 组。
    capacity: int,  # C：每个来源发往每个目标的固定行容量；所有 EP Rank 必须相同。
) -> torch.Tensor:
    """固定容量去重 EP：[N,H] -> 原始顺序的 CUDA BF16 [N,H]。

    P 是 EP 组大小，L 是每 Rank 专家数，E=P*L；EP Rank r 持有 [r*L,(r+1)*L)。
    global/local rank 和设备选择由调用方管理，映射只使用 group 内的 EP rank。
    要求 1<=C<=256 且 C>=所有来源的 N；K 在 [1,E]，H 为正偶数。
    输入和权重在同一 GPU，Token/两组专家权重必须连续。ID/路由权重允许非连续。

    唯一行缓冲固定为 [P*C,H]；ID/weight 仍保留 [P*C,K] 原槽位，无效槽位
    为 -1/0。通信顺序仅为一次 uint8 合成消息 A2A 和一次 BF16 owner 部分和 A2A。
    即使 N=0 也必须参与两次通信。所有 Rank 的 H/K/C/dtype 必须一致。

    调用方须在 eager 准备阶段用 model.contracts.validate_inputs 校验数值范围、
    有限权重和形状；这里仅检查 Host 可知的布局，不读回 GPU 数据。
    Kernel 均在调用方当前 CUDA Stream 顺序执行；不创建旁路 Stream，不缓存路由，
    不在热路径全局 synchronize；中间存储由 PyTorch 管理。
    """
    p, ep_rank = dist.get_world_size(group), dist.get_rank(group)
    topology = ExpertParallelTopology(gate_up_weights.shape[0] * p, p, ep_rank)
    if dist.get_backend(group) != "nccl":
        raise ValueError(f"simple forward requires NCCL, got {dist.get_backend(group)}")
    if not tokens.is_cuda or tokens.dtype != torch.bfloat16:
        raise TypeError(f"simple forward requires CUDA BF16, got {tokens.device}/{tokens.dtype}")
    if not all(t.is_contiguous() for t in (tokens, gate_up_weights, down_weights)):
        raise ValueError("tokens and expert weights must be contiguous row-major tensors")
    n, h = tokens.shape
    k, local = expert_ids.shape[1], topology.num_local_experts
    if (
        expert_ids.shape != routing_weights.shape or expert_ids.shape[0] != n
        or expert_ids.dtype not in (torch.int32, torch.int64)
        or routing_weights.dtype != torch.float32 or not 1 <= k <= topology.num_experts
        or gate_up_weights.ndim != 3 or down_weights.ndim != 3
        or gate_up_weights.shape[1] < 2 or gate_up_weights.shape[1] % 2
        or gate_up_weights.shape[2] != h
        or down_weights.shape != (local, h, gate_up_weights.shape[1] // 2)
        or any(t.dtype != tokens.dtype for t in (gate_up_weights, down_weights))
        or any(t.device != tokens.device for t in (expert_ids, routing_weights, gate_up_weights, down_weights))
    ):
        raise ValueError("expected same-device [N,K] integer IDs/FP32 weights and BF16 [L,2F,H]/[L,H,F]")
    if not isinstance(capacity, int) or not max(n, 1) <= capacity <= FIXED_OWNER_TRITON_MAX_TOKENS:
        raise ValueError(f"capacity={capacity} must satisfy max(N={n},1)<=C<=256")
    if h % 2:
        raise ValueError(f"BF16 H={h} must be even for 4-byte aligned ID/weight fields")
    stages = Stages()

    # 1. 唯一 (Token,目的 Rank) 行；每目标固定 C 行，padding 的 ID=-1/weight=0。
    with stages.stage("DISPATCH"):
        send_buffer, restore_index, _ = pack_token_owners_fixed_triton(
            tokens, expert_ids, routing_weights, local, p, capacity
        )  # uint8 [P*C,2H+8K]；restore_index [P,N]，缺失 owner 为 -1。

    # 2. 激活/ID/FP32 权重合成一次等长 A2A；接收行按来源 EP Rank 分段。
    with stages.stage("A2A_FORWARD"):
        received_buffer = equal_split_all_to_all(send_buffer, group)
        received, ids, weights = split_owner_rows(received_buffer, h, k, tokens.dtype)
        # received [U,H] BF16、ids [U,K] int32、weights [U,K] FP32 是跨步视图，U=P*C。

    with stages.stage("EXPERT"):
        # 3. 展开的是 slot 索引；不先生成 source-major 的分支 Token 大缓冲。
        u = p * capacity
        flat_ids = ids.reshape(-1).to(torch.int64)
        local_ids = torch.where(flat_ids >= 0, flat_ids % local, -1)  # [U*K]，保持基线的原始算子及 -1 哨兵。
        origin = torch.argsort(local_ids, stable=True)  # Expert-major 行 -> 原唯一行/slot 的扁平索引。
        block_m = _tile_config(tokens.dtype, u * k)[0]  # 保留基线的显式 Tile 表；按含 padding 总行数选择。
        plan = build_device_plan(local_ids, origin, local, block_m)
        packed_tokens = torch.empty((u * k, h), device=tokens.device, dtype=tokens.dtype)
        bh = _block_h(h)
        _gather_rows_kernel[(u * k, triton.cdiv(h, bh))](
            received, origin, plan.offsets, packed_tokens, received.stride(0), h, k, bh,
            num_warps=4,
        )  # packed_tokens[p] = received[origin[p]//K]；padding 前缀不读取、不写入。
        packed_weights = weights.reshape(-1).index_select(0, origin).contiguous()  # [U*K]，同步排成 Expert-major。

        # 4. gate/up + SwiGLU 同 Kernel，直接输出 [U*K,F]；保留模型 dtype 舍入边界。
        activated = grouped_gate_up_swiglu(packed_tokens, gate_up_weights, plan)
        # 5. Down 在 FP32 累加后乘一次 FP32 权重，再写 BF16；结果仍是 Expert-major。
        weighted_branches = grouped_gemm(
            activated, down_weights, plan, output_dtype=tokens.dtype, row_weights=packed_weights
        )  # [U*K,H]；无效前缀未初始化，后续用 ID 掩码跳过。

        # 6. 每个唯一行按原 slot 顺序合成本卡部分和，不另写完整的分支接收顺序缓冲。
        position = torch.empty_like(origin)
        position[origin] = torch.arange(origin.numel(), device=origin.device)  # 原 slot -> Expert-major 行。
        owner_partials = torch.empty((u, h), device=tokens.device, dtype=tokens.dtype)
        _reduce_owner_kernel[(u, triton.cdiv(h, bh))](
            weighted_branches, position, ids.contiguous(), owner_partials, h, k, bh,
            num_warps=4, enable_fp_fusion=False,
        )  # 每分支 BF16 -> slot 顺序 FP32 累加 -> 每个 owner 部分和 BF16。

    # 7. 每个来源 C 行 BF16 部分和原路回传；不传每个分支的独立输出。
    with stages.stage("A2A_RETURN"):
        returned = equal_split_all_to_all(owner_partials, group)  # [P*C,H]，按目标 owner Rank 分段。

    # 8. restore_index 查回各 owner 部分和，按 EP Rank 升序 FP32 累加，最后写 BF16。
    with stages.stage("COMBINE"):
        output = combine_owner_partials_triton(returned, restore_index)  # [N,H]，原始 Token 顺序。
    return output
