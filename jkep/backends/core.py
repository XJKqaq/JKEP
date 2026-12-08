"""固定布局 NCCL 前向及 Graph/流水线所需的缓冲布局。

普通前向每次分配临时缓冲，CUDA Graph 捕获后由其内存池保持地址有效。
此模块没有跨调用 workspace 缓存。流水线可自行持有 FixedMoEBuffers，
其生命周期由 Stream/Event 协议负责，输出保持独立所有权。
N>256使用分块计数/前缀和打包；可运行规模仍受设备显存和索引范围约束。
"""

import torch
import torch.distributed as dist
import triton

from jkep.kernels.dedup_triton import (
    _fixed_owner_pack_kernel,
    _gather_rows_kernel,
    _reduce_owner_kernel,
    _combine_owner_kernel,
    _block_h,
    split_owner_rows,
)
from jkep.kernels.grouped_gemm.triton_impl import (
    _plan_kernel,
    _tile_config,
    grouped_gate_up_swiglu_kernel,
    grouped_gemm_kernel,
)


_WARMED_KERNELS = set()


class FixedMoEBuffers:
    """Fixed layouts: N source rows, P ranks, C rows/peer, K slots, L experts.

    Tokens/weights are contiguous same-device BF16 [N,H]/[L,2F,H]/[L,H,F].
    IDs int32/int64 [N,K] and weights FP32 [N,K] may be strided. The caller
    validates numerical ranges before capture. All ranks use equal H/F/K/C.
    Every invocation recomputes dispatch and route-dependent metadata. Stable
    sort still uses PyTorch's internal temporary storage, not owned here.
    """

    @staticmethod
    def comm_bytes(n, h, f, k, local, p, capacity):
        u = p * capacity
        return (8 * p * triton.cdiv(n, 128) if n > 256 else 0) + (
            2 * u * (2 * h + 8 * k)
            + 8 * p * n
            + 4 * p
            + 4 * u * h
        )

    @staticmethod
    def compute_scratch_bytes(n, h, f, k, local, p, capacity):
        u = p * capacity
        r = u * k
        bm = _tile_config(torch.bfloat16, r)[0]
        q = triton.cdiv(r, bm) + local - 1
        return (
            69 * r
            + 8
            + 8 * (local + 1)
            + 16 * q
            + 4 * r * h
            + 2 * r * f
        )

    @staticmethod
    def required_bytes(n, h, f, k, local, p, capacity):
        return (
            FixedMoEBuffers.comm_bytes(n, h, f, k, local, p, capacity)
            + FixedMoEBuffers.compute_scratch_bytes(n, h, f, k, local, p, capacity)
        )

    def __init__(
        self,
        n,
        h,
        f,
        k,
        local,
        p,
        capacity,
        device,
        *,
        fused_metadata=False,
        compute_scratch=None,
    ):
        if not 0 <= n <= capacity or capacity < 1 or h < 2 or h % 2:
            raise ValueError("requires 0<=N<=C, C>=1 and positive even H")
        if min(f, k, local, p) < 1 or k > p * local:
            raise ValueError("invalid F/K/local/P")
        self.n, self.h, self.f, self.k, self.local, self.p, self.c = (
            n,
            h,
            f,
            k,
            local,
            p,
            capacity,
        )
        self.device = torch.device(device)
        self.fused_metadata = fused_metadata
        self.u, self.rows = p * capacity, p * capacity * k
        self.buffers = {}

        def alloc(name, shape, dtype):
            value = torch.empty(shape, device=self.device, dtype=dtype)
            self.buffers[name] = value
            setattr(self, name, value)
            return value

        bf, fp, i64, i32 = torch.bfloat16, torch.float32, torch.int64, torch.int32
        row_bytes = 2 * h + 8 * k
        alloc("send", (self.u, row_bytes), torch.uint8)
        alloc("received", (self.u, row_bytes), torch.uint8)
        self.send_x, self.send_ids, self.send_weights = split_owner_rows(
            self.send, h, k, bf
        )
        self.recv_x, self.recv_ids, self.recv_weights = split_owner_rows(
            self.received, h, k, bf
        )
        alloc("restore", (p, n), i64)
        alloc("counts", (p,), i32)
        if n > 256:
            alloc("block_counts", (p, triton.cdiv(n, 128)), i32)
            alloc("block_starts", (p, triton.cdiv(n, 128)), i32)
        alloc("partials", (self.u, h), bf)
        alloc("returned", (self.u, h), bf)
        self.down_tile = _tile_config(bf, self.rows)
        self.fused_tile = _tile_config(bf, self.rows, fused_swiglu=True)
        # 基线长输入配置面向H100；在shared memory较小的设备，仅降低预取级数。
        # BM/BN/BK与累加顺序不变，同步、串行分块、流水线共同使用此规则。
        shared_limit = torch.cuda.get_device_properties(
            self.device
        ).shared_memory_per_block_optin
        if self.down_tile[0] == 128 and shared_limit < 147456:
            self.down_tile = (*self.down_tile[:-1], 2)
            self.fused_tile = (*self.fused_tile[:-1], 2)
        self.bm = self.down_tile[0]
        self.tiles = triton.cdiv(self.rows, self.bm) + local - 1
        if compute_scratch is not None:
            if (
                compute_scratch.rows != self.rows
                or compute_scratch.h != h
                or compute_scratch.f != f
                or compute_scratch.k != k
                or compute_scratch.local != local
                or compute_scratch.tiles != self.tiles
                or compute_scratch.device != self.device
            ):
                raise ValueError("compute_scratch geometry/device mismatch")
            for name in (
                "flat_ids",
                "ids_contiguous",
                "weights_contiguous",
                "remainder",
                "local_ids",
                "sort_values",
                "origin",
                "position",
                "valid",
                "invalid_id",
                "packed_weights",
                "ordinal",
                "offsets",
                "tile_experts",
                "tile_rows",
                "packed_tokens",
                "activated",
                "branches",
            ):
                setattr(self, name, getattr(compute_scratch, name))
            expected_bytes = self.comm_bytes(n, h, f, k, local, p, capacity)
        else:
            alloc("flat_ids", (self.u, k), i64)
            alloc("ids_contiguous", (self.u, k), i32)
            alloc("weights_contiguous", (self.u, k), fp)
            for name in ("remainder", "local_ids", "sort_values", "origin", "position"):
                alloc(name, (self.rows,), i64)
            alloc("valid", (self.rows,), torch.bool)
            self.invalid_id = torch.full((), -1, device=self.device, dtype=i64)
            self.buffers["invalid_id"] = self.invalid_id
            alloc("packed_weights", (self.rows,), fp)
            self.ordinal = torch.arange(self.rows, device=self.device)
            self.buffers["ordinal"] = self.ordinal
            alloc("offsets", (local + 1,), i64)
            alloc("tile_experts", (self.tiles,), i64)
            alloc("tile_rows", (self.tiles,), i64)
            alloc("packed_tokens", (self.rows, h), bf)
            alloc("activated", (self.rows, f), bf)
            alloc("branches", (self.rows, h), bf)
            expected_bytes = self.required_bytes(n, h, f, k, local, p, capacity)
        assert self.storage_bytes == expected_bytes

    def warmup_kernels(self, gate_up, down, group, ids_dtype=torch.int64):
        """Pre-load Triton modules and CUB sort workspace locally (no collective).

        Prevents cuModuleLoadData/cudaMalloc from acquiring the CUDA driver
        context lock while an NCCL SHM Copy-Engine collective is in flight.
        """
        if torch.cuda.is_current_stream_capturing():
            return
        key = (
            self.n,
            self.h,
            self.f,
            self.k,
            self.local,
            self.p,
            self.c,
            self.device.index,
            gate_up.dtype,
            getattr(gate_up, "block_shape", None),
            ids_dtype,
        )
        if key in _WARMED_KERNELS:
            return
        tx = torch.zeros((self.n, self.h), device=self.device, dtype=torch.bfloat16)
        tids = torch.zeros((self.n, self.k), device=self.device, dtype=ids_dtype)
        tw = torch.zeros((self.n, self.k), device=self.device, dtype=torch.float32)
        self.pack(tx, tids, tw, gate_up, down, group)
        self.received.copy_(self.send)
        self.compute(gate_up, down)
        self.returned.copy_(self.partials)
        self.combine()
        torch.cuda.synchronize(self.device)
        _WARMED_KERNELS.add(key)

    @property
    def storage_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.buffers.values())

    def pack(self, tokens, expert_ids, routing_weights, gate_up, down, group):
        n, h, f, k, p, c, l = self.n, self.h, self.f, self.k, self.p, self.c, self.local
        if (
            tokens.shape != (n, h)
            or tokens.dtype != torch.bfloat16
            or tokens.device != self.device
            or not tokens.is_contiguous()
            or expert_ids.shape != (n, k)
            or routing_weights.shape != (n, k)
            or expert_ids.dtype not in (torch.int32, torch.int64)
            or routing_weights.dtype != torch.float32
            or gate_up.shape != (l, 2 * f, h)
            or down.shape != (l, h, f)
            or any(
                t.device != self.device
                for t in (expert_ids, routing_weights, gate_up, down)
            )
            or any(
                t.dtype not in (tokens.dtype, torch.float8_e4m3fn)
                or not t.is_contiguous()
                for t in (gate_up, down)
            )
            or dist.get_world_size(group) != p
            or dist.get_backend(group) != "nccl"
        ):
            raise ValueError(
                "buffer shape/dtype/device/layout or NCCL group does not match"
            )
        if gate_up.dtype != down.dtype:
            raise ValueError("both expert matrices must use the same storage dtype")
        if gate_up.dtype == torch.float8_e4m3fn:
            from jkep.backends.quantization import FP8Weight

            for weight in (gate_up, down):
                if not isinstance(weight, FP8Weight):
                    raise ValueError(
                        "FP8 tensors require FP8Weight with explicit scale layout"
                    )
                weight.validate()
        if n > 256:
            from jkep.backends.large_dispatch import pack_into

            pack_into(
                tokens,
                expert_ids.contiguous(),
                routing_weights.contiguous(),
                l,
                p,
                c,
                self,
            )
            return
        bn = triton.next_power_of_2(max(n, 1))
        bh_pack = max(min(triton.next_power_of_2(h), 8192 // bn), 16)
        _fixed_owner_pack_kernel[(p, triton.cdiv(h, bh_pack))](
            tokens,
            expert_ids.contiguous(),
            routing_weights.contiguous(),
            self.send_x,
            self.send_ids,
            self.send_weights,
            self.restore,
            self.counts,
            n,
            c,
            self.send_x.stride(0),
            self.send_ids.stride(0),
            h,
            k,
            l,
            bn,
            triton.next_power_of_2(k),
            bh_pack,
            64,
            num_warps=4,
        )

    def compute(self, gate_up, down):
        n, h, f, k, p, c, l = self.n, self.h, self.f, self.k, self.p, self.c, self.local
        # copy_ writes directly from the received strided view into typed
        # persistent metadata; no route or expert offsets survive between calls.
        if self.fused_metadata:
            from jkep.backends.metadata import local_ids_kernel

            local_ids_kernel[(triton.cdiv(self.rows, 256),)](
                self.recv_ids,
                self.local_ids,
                self.ids_contiguous,
                self.rows,
                k,
                self.recv_ids.stride(0),
                l,
                256,
            )
        else:
            self.flat_ids.copy_(self.recv_ids)
            flat = self.flat_ids.view(-1)
            torch.ge(flat, 0, out=self.valid)
            torch.remainder(flat, l, out=self.remainder)
            torch.where(self.valid, self.remainder, self.invalid_id, out=self.local_ids)
        torch.sort(self.local_ids, stable=True, out=(self.sort_values, self.origin))
        _plan_kernel[(1,)](
            self.local_ids,
            self.origin,
            self.offsets,
            self.tile_experts,
            self.tile_rows,
            self.rows,
            l,
            1,
            self.bm,
            self.tiles,
            (self.rows + 1).bit_length(),
            triton.next_power_of_2(l + 1),
            triton.next_power_of_2(self.tiles),
            num_warps=4,
        )
        bh = _block_h(h)
        if self.fused_metadata:
            from jkep.backends.metadata import gather_metadata_kernel

            gather_metadata_kernel[(self.rows, triton.cdiv(h, bh))](
                self.recv_x,
                self.recv_weights,
                self.origin,
                self.offsets,
                self.packed_tokens,
                self.packed_weights,
                self.position,
                self.recv_x.stride(0),
                self.recv_weights.stride(0),
                h,
                k,
                bh,
                num_warps=4,
            )
        else:
            _gather_rows_kernel[(self.rows, triton.cdiv(h, bh))](
                self.recv_x,
                self.origin,
                self.offsets,
                self.packed_tokens,
                self.recv_x.stride(0),
                h,
                k,
                bh,
                num_warps=4,
            )
            self.weights_contiguous.copy_(self.recv_weights)
            torch.index_select(
                self.weights_contiguous.view(-1),
                0,
                self.origin,
                out=self.packed_weights,
            )
        bm, bnf, bk, warps, stages = self.fused_tile
        if gate_up.dtype == torch.float8_e4m3fn:
            from jkep.backends.quantized_gemm import (
                gate_up_kernel,
                down_kernel,
            )

            gate_up_kernel[(self.tiles, triton.cdiv(f, bnf))](
                self.packed_tokens,
                gate_up.values,
                gate_up.scales,
                self.activated,
                self.offsets,
                self.tile_experts,
                self.tile_rows,
                h,
                f,
                bm,
                bnf,
                bk,
                *(gate_up.block_shape or (1, 0)),
                num_warps=warps,
                # 分块 scale 为每个 K 子块加载不同矩阵，原 BF16 多级流水配置
                # 在小 shared-memory 设备也可能超限；固定单级，capture 前编译。
                num_stages=1 if gate_up.block_shape is not None else stages,
                enable_fp_fusion=False,
            )
            bm, bnd, bk, warps, stages = self.down_tile
            down_kernel[(self.tiles, triton.cdiv(h, bnd))](
                self.activated,
                down.values,
                down.scales,
                self.branches,
                self.packed_weights,
                self.offsets,
                self.tile_experts,
                self.tile_rows,
                f,
                h,
                bm,
                bnd,
                bk,
                *(down.block_shape or (1, 0)),
                num_warps=warps,
                num_stages=1 if down.block_shape is not None else stages,
                enable_fp_fusion=False,
            )
        else:
            grouped_gate_up_swiglu_kernel[(self.tiles, triton.cdiv(f, bnf))](
                self.packed_tokens,
                gate_up,
                self.activated,
                self.offsets,
                self.tile_experts,
                self.tile_rows,
                h,
                f,
                bm,
                bnf,
                bk,
                num_warps=warps,
                num_stages=stages,
            )
            bm, bnd, bk, warps, stages = self.down_tile
            grouped_gemm_kernel[(self.tiles, triton.cdiv(h, bnd))](
                self.activated,
                down,
                self.branches,
                self.offsets,
                self.tile_experts,
                self.tile_rows,
                self.packed_weights,
                True,
                f,
                h,
                bm,
                bnd,
                bk,
                num_warps=warps,
                num_stages=stages,
                enable_fp_fusion=False,
            )
        if not self.fused_metadata:
            self.position[self.origin] = self.ordinal
            self.ids_contiguous.copy_(self.recv_ids)
        _reduce_owner_kernel[(self.u, triton.cdiv(h, bh))](
            self.branches,
            self.position,
            self.ids_contiguous,
            self.partials,
            h,
            k,
            bh,
            num_warps=4,
            enable_fp_fusion=False,
        )

    def combine(self, out=None, count=None):
        n, h, p = self.n, self.h, self.p
        rows = n if count is None else count
        bh = _block_h(h)
        if out is None:
            # One owned output per invocation/graph segment; never overwrite it
            # when a later MoE invocation borrows this same scratch.
            output = torch.empty((rows, h), device=self.device, dtype=torch.bfloat16)
        else:
            output = out
        if rows:
            _combine_owner_kernel[(rows, triton.cdiv(h, bh))](
                self.returned,
                self.restore,
                output,
                n,
                h,
                p,
                bh,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return output

    def forward(self, tokens, expert_ids, routing_weights, gate_up, down, group):
        from jkep.profiler.stages import Stages

        self.warmup_kernels(gate_up, down, group, expert_ids.dtype)
        stages = Stages(timings=False)
        with stages.stage("DISPATCH"):
            self.pack(tokens, expert_ids, routing_weights, gate_up, down, group)
        with stages.stage("A2A_FORWARD"):
            dist.all_to_all_single(self.received, self.send, group=group)
        with stages.stage("EXPERT"):
            self.compute(gate_up, down)
        with stages.stage("A2A_RETURN"):
            dist.all_to_all_single(self.returned, self.partials, group=group)
        with stages.stage("COMBINE"):
            return self.combine()


def ep_forward(
    tokens: torch.Tensor,
    expert_ids: torch.Tensor,
    routing_weights: torch.Tensor,
    gate_up,
    down,
    group: dist.ProcessGroup,
    capacity: int,
    *,
    fused_metadata: bool = True,
) -> torch.Tensor:
    """无缓存实验前向：原始 [N,H] BF16 → 原始顺序 [N,H] BF16。

    ID/weight 为未展开 [N,K] int32/int64、FP32；专家权重为本 rank 的
    [L,2F,H]/[L,H,F] BF16 或 FP8Weight。同设备，Token/权重连续；固定容量
    C 在所有 rank 一致。每次调用重新分配 scratch，仅返回独立输出，
    replay 时由 CUDA Graph 使用捕获地址，不保留 Python 缓冲缓存。
    """
    n, h = tokens.shape
    buffers = FixedMoEBuffers(
        n,
        h,
        down.shape[-1],
        expert_ids.shape[-1],
        gate_up.shape[0],
        dist.get_world_size(group),
        capacity,
        tokens.device,
        fused_metadata=fused_metadata,
    )
    return buffers.forward(tokens, expert_ids, routing_weights, gate_up, down, group)
