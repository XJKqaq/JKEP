"""Independent W8A16 reference: E4M3FN storage, per-output-row FP32 scale.

For finite W[L,O,I], scale=max(abs(W),I)/448 (zero row -> scale=1).
Clip normalized weights to [-448,448], round via torch.float8_e4m3fn.
Dequantize in FP32 then round to BF16 before GEMM; routing is unquantized.
"""

from dataclasses import dataclass

import torch

# gate/up -> BF16 -> SiLU -> BF16 -> mul 多次舍入，允许约两个 BF16 相对 ULP。
# 绝对项覆盖接近零时 FP32 累加的微小差异；不适用于原模型量化质量评估。
KERNEL_ATOL = 1e-5
KERNEL_RTOL = 1.6e-2


def assert_quantized_close(
    actual: torch.Tensor, reference: torch.Tensor, *, atol=KERNEL_ATOL, rtol=KERNEL_RTOL
) -> dict:
    """仅测试阶段使用，验证 shape/dtype/device/有限值和预声明数值容差。"""
    if actual.dtype != reference.dtype or actual.device != reference.device:
        raise AssertionError("quantized output dtype/device differs from reference")
    torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)
    error = (actual.float() - reference.float()).abs()
    return dict(
        exact=torch.equal(actual, reference),
        max_abs=float(error.max()) if error.numel() else 0.0,
        atol=atol,
        rtol=rtol,
    )


@dataclass(frozen=True)
class FP8Weight:
    """连续 [L,O,I] E4M3FN 权重；row scale [L,O] 或 block scale [L,Ob,Ib]。

    scale 始终表示乘法解量化因子，block_shape=(输出块大小, 输入块大小)。
    专家按本 EP rank 顺序存放，gate/up 的 O 维前半是 gate，后半是 up。
    """

    values: torch.Tensor
    scales: torch.Tensor
    block_shape: tuple[int, int] | None = None

    def validate(self, *, check_values: bool = False) -> None:
        if self.values.ndim != 3 or min(self.values.shape) < 1:
            raise ValueError(
                f"FP8 values require positive [L,O,I], got {self.values.shape}"
            )
        if self.values.dtype != torch.float8_e4m3fn or not self.values.is_contiguous():
            raise ValueError("FP8 values require contiguous torch.float8_e4m3fn")
        if (
            self.scales.dtype != torch.float32
            or self.scales.device != self.device
            or not self.scales.is_contiguous()
        ):
            raise ValueError("scales require contiguous FP32 on the weight device")
        l, o, i = self.shape
        expected = (l, o)
        if self.block_shape is not None:
            if len(self.block_shape) != 2 or any(
                type(v) is not int or v < 1 for v in self.block_shape
            ):
                raise ValueError(f"invalid block_shape={self.block_shape}")
            bo, bi = self.block_shape
            expected = (l, (o + bo - 1) // bo, (i + bi - 1) // bi)
        if self.scales.shape != expected:
            raise ValueError(
                f"scale shape={tuple(self.scales.shape)}, expected {expected}"
            )
        if check_values:
            if self.values.is_cuda and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("FP8 value validation must finish before capture")
            if not bool(torch.isfinite(self.scales).all() & (self.scales > 0).all()):
                raise ValueError("FP8 scales must be finite and strictly positive")
            if not bool(torch.isfinite(self.values.float()).all()):
                raise ValueError("FP8 weights contain NaN/Inf")

    @property
    def shape(self):
        return self.values.shape

    @property
    def device(self):
        return self.values.device

    @property
    def dtype(self):
        return self.values.dtype

    def is_contiguous(self):
        return self.values.is_contiguous() and self.scales.is_contiguous()

    @property
    def storage_bytes(self):
        return self.values.numel() + 4 * self.scales.numel()


def quantize_reference(weight):
    if (
        weight.ndim != 3
        or weight.shape[-1] < 1
        or weight.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("requires finite BF16/FP32 [L,O,I] weights")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("NaN/Inf weights are unsupported")
    fp = weight.float()
    scale = fp.abs().amax(-1) / 448
    scale = torch.where(scale == 0, torch.ones_like(scale), scale).contiguous()
    normalized = (fp / scale.unsqueeze(-1)).clamp(-448, 448)
    return FP8Weight(normalized.to(torch.float8_e4m3fn).contiguous(), scale)


def dequantize_reference(weight):
    """独立 PyTorch Reference；显式生成 [L,O,I] BF16，仅用于对照。"""
    weight.validate()
    scales = weight.scales.unsqueeze(-1)
    if weight.block_shape is not None:
        bo, bi = weight.block_shape
        scales = weight.scales.repeat_interleave(bo, 1).repeat_interleave(bi, 2)
        scales = scales[:, : weight.shape[1], : weight.shape[2]]
    return (weight.values.float() * scales).bfloat16()


def adapt_fp8_weight(
    values: torch.Tensor,
    scales: torch.Tensor,
    *,
    scale_layout: str,
    block_shape: tuple[int, int] | None = None,
    scale_convention: str = "multiply",
) -> FP8Weight:
    """加载时适配已有 FP8，不重复量化；只规范 scale，允许 CPU/CUDA。

    显式 layout：tensor 标量、expert [L]、channel [L,O]、gate_up [L,2]、
    block [L,ceil(O/BO),ceil(I/BI)]。gate_up 为每专家两个独立 scale。
    scale_convention='divide' 才取倒数；绝不根据 *_scale_inv 名称猜测。
    值校验涉及 Host 同步，必须在 capture 前调用，不能放到 replay 热路径。
    """
    if values.ndim != 3 or values.dtype != torch.float8_e4m3fn:
        raise ValueError(
            "import requires E4M3FN [L,O,I]; other FP8 encodings are unsupported"
        )
    if values.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("FP8 import must finish before capture")
    l, o, _ = values.shape
    scale = scales.to(device=values.device, dtype=torch.float32)
    if scale_convention not in ("multiply", "divide"):
        raise ValueError("scale_convention must be multiply or divide")
    if not bool(torch.isfinite(scale).all() & (scale > 0).all()):
        raise ValueError("FP8 scales must be finite and strictly positive")
    if scale_convention == "divide":
        scale = scale.reciprocal()
    if scale_layout == "tensor" and scale.numel() == 1:
        scale = scale.reshape(1, 1).expand(l, o)
    elif scale_layout == "expert" and tuple(scale.shape) in ((l,), (l, 1)):
        scale = scale.reshape(l, 1).expand(l, o)
    elif scale_layout == "gate_up" and tuple(scale.shape) == (l, 2) and o % 2 == 0:
        scale = scale.repeat_interleave(o // 2, 1)
    elif scale_layout == "channel" and tuple(scale.shape) in ((l, o), (l, o, 1)):
        scale = scale.reshape(l, o)
    elif scale_layout == "block" and block_shape is not None:
        block_shape = tuple(block_shape)
    else:
        raise ValueError(
            f"unsupported scale layout={scale_layout!r}, shape={tuple(scale.shape)} for {tuple(values.shape)}"
        )
    if scale_layout != "block" and block_shape is not None:
        raise ValueError("block_shape is only valid with block scale layout")
    q = FP8Weight(values.contiguous(), scale.contiguous(), block_shape)
    q.validate(check_values=True)
    return q


def quantize_bounded(weight, rows_per_chunk=64):
    """Startup-only quantization with bounded FP32 temporary rows.

    Returns only FP8 values/scales. Caller replaces BF16 parameter storage;
    no full-sized dequant buffer is retained in the FP8 execution path.
    This is NOT called inside capture or replay.
    """
    if type(rows_per_chunk) != int or rows_per_chunk < 1:
        raise ValueError("rows_per_chunk must be positive")
    if weight.ndim != 3 or not weight.is_contiguous():
        raise ValueError("requires contiguous [L,O,I]")
    values = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
    scales = torch.empty(weight.shape[:-1], device=weight.device, dtype=torch.float32)
    flat = weight.view(-1, weight.shape[-1])
    q = values.view_as(flat)
    s = scales.view(-1)
    for start in range(0, flat.shape[0], rows_per_chunk):
        end = min(start + rows_per_chunk, flat.shape[0])
        result = quantize_reference(flat[start:end].unsqueeze(0))
        q[start:end].copy_(result.values[0])
        s[start:end].copy_(result.scales[0])
    return FP8Weight(values, scales)
