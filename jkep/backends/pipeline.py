"""Fixed-chunk two-slot pipeline, compatible with multi-stream capture.

Collective order on the single NCCL communicator is identical on all ranks:
F0, F1, R0, F2, R1, ..., Rlast. CPU Work.wait inserts current-stream waits
for NCCL completion; CUDA events then transfer readiness to the compute stream.
One source Token's K slots always stay together. Partial/empty chunks pad legal
IDs with zero route weights. No Host device readback or per-chunk barrier.

Main queues compute(i+1) before waiting for return(i). Only after combine(i)
has consumed its returned rows may that slot be reused for forward(i+2).
Startup permits forward(1)/compute(0); steady state permits
return(i)/compute(i+1). With two slots, forward(i+2) follows combine(i),
trading the old steady-state forward/compute overlap for return/compute.
Actual concurrency and benefit depend on the workload and GPU timeline.
"""

import torch
import torch.distributed as dist
from jkep.backends.core import FixedMoEBuffers
from jkep.profiler.stages import Stages


class ChunkPipeline:
    @staticmethod
    def required_bytes(h, f, k, local, p, chunk):
        return FixedMoEBuffers.compute_scratch_bytes(
            chunk, h, f, k, local, p, chunk
        ) + 2 * (
            FixedMoEBuffers.comm_bytes(chunk, h, f, k, local, p, chunk)
            + chunk * (2 * h + 12 * k)
        )

    def __init__(
        self,
        h,
        f,
        k,
        local,
        p,
        chunk,
        device,
        budget_bytes=256 * 1024 * 1024,
        *,
        overlap=True,
    ):
        if type(chunk) is not int or chunk < 1:
            raise ValueError("chunk must be a positive Host integer")
        self.overlap = overlap
        required = self.required_bytes(h, f, k, local, p, chunk)
        if required > budget_bytes:
            raise MemoryError(f"pipeline bytes={required} exceed budget={budget_bytes}")
        self.chunk, self.h, self.k, self.p = chunk, h, k, p
        self.comm = torch.cuda.Stream(device=device)
        self.slots = []
        for idx in range(2):
            shared = self.slots[0]["ws"] if idx > 0 else None
            self.slots.append(
                dict(
                    ws=FixedMoEBuffers(
                        chunk,
                        h,
                        f,
                        k,
                        local,
                        p,
                        chunk,
                        device,
                        fused_metadata=True,
                        compute_scratch=shared,
                    ),
                    x=torch.empty(chunk, h, device=device, dtype=torch.bfloat16),
                    ids=torch.empty(chunk, k, device=device, dtype=torch.int64),
                    w=torch.empty(chunk, k, device=device),
                    ready=torch.cuda.Event(),
                    received=torch.cuda.Event(),
                    computed=torch.cuda.Event(),
                    returned=torch.cuda.Event(),
                )
            )
        self.storage_bytes = required

    def forward(self, x, ids, w, up, down, group, source_rows):
        if (
            x.ndim != 2
            or x.shape[1] != self.h
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or ids.shape != (x.shape[0], self.k)
            or w.shape != ids.shape
            or ids.dtype not in (torch.int32, torch.int64)
            or w.dtype != torch.float32
            or ids.device != x.device
            or w.device != x.device
        ):
            raise ValueError(
                "pipeline requires contiguous BF16 [N,H], integer IDs and FP32 [N,K] weights on one device"
            )
        sizes = tuple(source_rows)
        rank = dist.get_rank(group)
        if (
            len(sizes) != self.p
            or any(type(n) != int or n < 0 for n in sizes)
            or sizes[rank] != x.shape[0]
        ):
            raise ValueError(
                "source_rows must be identical global Host sizes and match local N"
            )
        rounds = max(1, (max(sizes) + self.chunk - 1) // self.chunk)
        main = torch.cuda.current_stream()
        stages = Stages(timings=False)
        result = torch.empty_like(x)

        if not self.overlap:
            # 与流水线相同Chunk、Tile、padding和双slot，只有执行顺序不同。
            for i in range(rounds):
                slot = self.slots[i % 2]
                begin = i * self.chunk
                count = max(0, min(self.chunk, x.shape[0] - begin))
                slot["x"].zero_()
                slot["ids"].zero_()
                slot["w"].zero_()
                if count:
                    slot["x"][:count].copy_(x[begin : begin + count])
                    slot["ids"][:count].copy_(ids[begin : begin + count])
                    slot["w"][:count].copy_(w[begin : begin + count])
                value = slot["ws"].forward(
                    slot["x"], slot["ids"], slot["w"], up, down, group
                )
                if count:
                    result[begin : begin + count].copy_(value[:count])
            return result

        self.slots[0]["ws"].warmup_kernels(up, down, group, ids.dtype)
        if ids.dtype != torch.int64:
            self.slots[0]["ws"].warmup_kernels(up, down, group, torch.int64)
        self.comm.wait_stream(main)

        def launch_forward(i):
            slot = self.slots[i % 2]
            begin = i * self.chunk
            count = max(0, min(self.chunk, x.shape[0] - begin))
            if count == self.chunk:
                slot["ws"].pack(
                    x[begin : begin + count],
                    ids[begin : begin + count],
                    w[begin : begin + count],
                    up,
                    down,
                    group,
                )
            else:
                slot["x"].zero_()
                slot["ids"].zero_()
                slot["w"].zero_()
                if count:
                    slot["x"][:count].copy_(x[begin : begin + count])
                    slot["ids"][:count].copy_(ids[begin : begin + count])
                    slot["w"][:count].copy_(w[begin : begin + count])
                slot["ws"].pack(slot["x"], slot["ids"], slot["w"], up, down, group)
            slot["ready"].record(main)
            with torch.cuda.stream(self.comm):
                self.comm.wait_event(slot["ready"])
                with stages.stage(f"CHUNK_{i}_COMM"):
                    work = dist.all_to_all_single(
                        slot["ws"].received, slot["ws"].send, group=group, async_op=True
                    )
                    work.wait()  # NCCL stream -> communication stream dependency.
                slot["received"].record(self.comm)

        def finish_return(i):
            # A return A2A owns partials until returned is ready. Combine reads
            # returned/restore on main; slot reuse is queued after that read.
            slot = self.slots[i % 2]
            main.wait_event(slot["returned"])
            with stages.stage(f"CHUNK_{i}_COMBINE"):
                begin = i * self.chunk
                count = max(0, min(self.chunk, x.shape[0] - begin))
                if count:
                    slot["ws"].combine(out=result[begin : begin + count], count=count)

        launch_forward(0)
        if rounds > 1:
            launch_forward(1)
        for i in range(rounds):
            slot = self.slots[i % 2]
            main.wait_event(slot["received"])
            with stages.stage(f"CHUNK_{i}_COMPUTE"):
                slot["ws"].compute(up, down)
            slot["computed"].record(main)
            if i > 0:
                # Queue this compute before the previous return wait. The
                # other slot remains live until its combine/copy is queued.
                finish_return(i - 1)
                if i + 1 < rounds:
                    launch_forward(i + 1)
            with torch.cuda.stream(self.comm):
                self.comm.wait_event(slot["computed"])
                with stages.stage(f"CHUNK_{i}_COMM"):
                    work = dist.all_to_all_single(
                        slot["ws"].returned,
                        slot["ws"].partials,
                        group=group,
                        async_op=True,
                    )
                    work.wait()
                slot["returned"].record(self.comm)
        finish_return(rounds - 1)
        main.wait_stream(self.comm)  # Drain, and join fork for CUDA capture.
        return result
