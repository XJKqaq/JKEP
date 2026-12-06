"""Opt-in executor for the vLLM compiled opaque MoE boundary."""

import torch
import torch.distributed as dist
from experiments.workspace_reuse.core import FixedMoEBuffers, ep_forward
from experiments.workspace_reuse.pipeline import ChunkPipeline
from experiments.workspace_reuse.quantization import (
    FP8Weight,
    quantize_bounded,
    dequantize_reference,
)
from experiments.workspace_reuse.resources import PipelinePool


class BackendExecutor:
    def __init__(
        self,
        variant="fused",
        chunk=16,
        pipeline_budget_bytes=256 * 1024 * 1024,
        max_pipelines=32,
        fp8_experts=None,
        save_fp8_experts=None,
    ):
        if variant not in ("fused", "fp8", "fp8_reference", "pipeline"):
            raise ValueError("unknown variant")
        self.variant, self.chunk = variant, chunk
        if (fp8_experts or save_fp8_experts) and variant not in (
            "fp8",
            "fp8_reference",
        ):
            raise ValueError(
                "FP8 expert load/save requires fp8 or fp8_reference variant"
            )
        self.fp8_experts, self.save_fp8_experts = fp8_experts, save_fp8_experts
        self.pipelines = (
            PipelinePool(pipeline_budget_bytes, max_pipelines)
            if variant == "pipeline"
            else None
        )
        self.quantized = {}
        self.weight_reports = []
        self.source_rows = None

    def set_source_rows(self, source_rows):
        """Adapter supplies canonical all-source Host sizes before this layer.

        Works for TP2/DP1 row ownership and TP1/2-DP2 alike. This executor does
        not reinterpret framework DP metadata or assume it is available.
        """
        rows = tuple(source_rows)
        if not rows or any(type(n) != int or n < 0 for n in rows):
            raise ValueError("source rows must be nonnegative Host integers")
        self.source_rows = rows

    def prepare_weights(self, layer, up, down):
        if self.variant not in ("fp8", "fp8_reference") or id(up) in self.quantized:
            return
        if up.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("FP8 conversion must finish before capture")
        original_bytes = (
            up.numel() * up.element_size() + down.numel() * down.element_size()
        )
        if self.fp8_experts:
            from experiments.workspace_reuse.fp8_checkpoint import (
                load_expert_checkpoint,
            )

            qu, qd = load_expert_checkpoint(
                self.fp8_experts,
                layer.layer_name,
                layer.topology.ep_rank,
                layer.topology.ep_size,
                device=up.device,
                expected_shapes=(up.shape, down.shape),
            )
        else:
            qu, qd = quantize_bounded(up.detach()), quantize_bounded(down.detach())
        if self.save_fp8_experts:
            from experiments.workspace_reuse.fp8_checkpoint import (
                save_expert_checkpoint,
            )

            save_expert_checkpoint(
                self.save_fp8_experts,
                layer.layer_name,
                layer.topology.ep_rank,
                layer.topology.ep_size,
                qu,
                qd,
            )
        if self.variant == "fp8":
            # Replace existing Parameters, retain registered scales in the
            # module, and release the original BF16 storages when no longer used.
            layer.routed_experts.register_buffer("_w13_fp8_scale", qu.scales)
            layer.routed_experts.register_buffer("_w2_fp8_scale", qd.scales)
            up.data = qu.values
            down.data = qd.values
            self.quantized[id(up)] = (
                FP8Weight(up, qu.scales, qu.block_shape),
                FP8Weight(down, qd.scales, qd.block_shape),
            )
        else:
            up.data = dequantize_reference(qu)
            down.data = dequantize_reference(qd)
            self.quantized[id(up)] = (up, down)
        self.weight_reports.append(
            dict(
                layer=layer.layer_name,
                original_bf16_bytes=original_bytes,
                retained_bytes=(
                    qu.storage_bytes + qd.storage_bytes
                    if self.variant == "fp8"
                    else original_bytes
                ),
                retained_bf16_expert_copy=False,
                quantization="E4M3FN W8A16; explicit multiplicative scales",
                source="checkpoint" if self.fp8_experts else "startup_quantization",
                up_block=qu.block_shape,
                down_block=qd.block_shape,
            )
        )

    def forward(self, x, ids, w, up, down, group, capacity):
        if self.variant in ("fp8", "fp8_reference"):
            if id(up) not in self.quantized:
                raise RuntimeError(
                    "prepare expert weights during profile before capture"
                )
            up, down = self.quantized[id(up)]
        if self.variant != "pipeline":
            return ep_forward(x, ids, w, up, down, group, capacity)
        if self.source_rows is None:
            raise RuntimeError(
                "adapter must supply canonical source sizes before pipeline forward"
            )
        sizes = self.source_rows
        n, h = x.shape
        p = dist.get_world_size(group)
        l = up.shape[0]
        f = down.shape[-1]
        k = ids.shape[-1]
        key = (
            id(group),
            x.device.index,
            torch.cuda.current_stream().cuda_stream,
            h,
            f,
            k,
            l,
            p,
            self.chunk,
        )
        required = 2 * (
            FixedMoEBuffers.required_bytes(self.chunk, h, f, k, l, p, self.chunk)
            + self.chunk * (2 * h + 12 * k)
        )
        pipeline = self.pipelines.acquire(
            key,
            required,
            lambda: ChunkPipeline(
                h, f, k, l, p, self.chunk, x.device, self.pipelines.budget_bytes
            ),
        )
        return pipeline.forward(x, ids, w, up, down, group, sizes)

    def describe(self):
        return dict(
            variant=self.variant,
            buffer_lifetime="pipeline_slots"
            if self.pipelines is not None
            else "per_forward",
            pipeline=self.pipelines.describe() if self.pipelines is not None else None,
            weights=self.weight_reports,
        )
