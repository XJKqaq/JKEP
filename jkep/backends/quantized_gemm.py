"""E4M3 weight loads dequantized to BF16 in registers; FP32 accumulation.

Dequantized BF16 weights match the explicit reference; GEMM accumulation can
differ by FP32 rounding and is checked with declared BF16 tolerances. Row and
block scales are multiplied before BF16 conversion. This uses BF16 Tensor Core
dot, not native FP8 activation GEMM.
"""

import triton
import triton.language as tl


@triton.jit
def _bf16_dot_operand(value):
    # Opaque BF16 rounding boundary. With an ordinary cast, Triton 3.7.1
    # traces the dot operand back to its 8-bit load and chooses kWidth=4
    # instead of the explicit BF16 GEMM's kWidth=2 on SM89. is_pure=False
    # intentionally stops that analysis; it is not a stream/memory fence.
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16.f32 $0, $1;",
        "=h,f",
        [value],
        dtype=tl.bfloat16,
        is_pure=False,
        pack=1,
    )


@triton.jit
def gate_up_kernel(
    X,
    W,
    Scale,
    Y,
    Offsets,
    Experts,
    TileRows,
    H: tl.constexpr,
    F: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SCALE_O: tl.constexpr = 1,
    SCALE_I: tl.constexpr = 0,
):
    tile = tl.program_id(0)
    expert = tl.load(Experts + tile)
    if expert < 0:
        return
    first = tl.load(Offsets + expert)
    end = tl.load(Offsets + expert + 1)
    rows = first + tl.load(TileRows + tile) + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    if SCALE_I == 0:
        sg = tl.load(Scale + expert * 2 * F + cols, cols < F, other=1)
        su = tl.load(Scale + expert * 2 * F + F + cols, cols < F, other=1)
    gate = tl.zeros((BM, BN), tl.float32)
    up = tl.zeros((BM, BN), tl.float32)
    for b in range(tl.cdiv(H, BK)):
        ks = b * BK + tl.arange(0, BK)
        a = tl.load(
            X + rows[:, None] * H + ks[None, :],
            (rows[:, None] < end) & (ks[None, :] < H),
            other=0,
        )
        mask = (cols[None, :] < F) & (ks[:, None] < H)
        bg = tl.load(
            W + expert * 2 * F * H + cols[None, :] * H + ks[:, None], mask, other=0.0
        ).to(tl.float32)
        bu = tl.load(
            W + expert * 2 * F * H + (cols[None, :] + F) * H + ks[:, None],
            mask,
            other=0.0,
        ).to(tl.float32)
        if SCALE_I == 0:
            bg = _bf16_dot_operand(bg * sg[None, :])
            bu = _bf16_dot_operand(bu * su[None, :])
        else:
            stride_e: tl.constexpr = tl.cdiv(2 * F, SCALE_O) * tl.cdiv(H, SCALE_I)
            sg_block = tl.load(
                Scale
                + expert * stride_e
                + (cols[None, :] // SCALE_O) * tl.cdiv(H, SCALE_I)
                + ks[:, None] // SCALE_I,
                mask,
                other=1,
            )
            su_block = tl.load(
                Scale
                + expert * stride_e
                + ((F + cols[None, :]) // SCALE_O) * tl.cdiv(H, SCALE_I)
                + ks[:, None] // SCALE_I,
                mask,
                other=1,
            )
            bg = _bf16_dot_operand(bg * sg_block)
            bu = _bf16_dot_operand(bu * su_block)
        gate = tl.dot(a, bg, gate, input_precision="ieee")
        up = tl.dot(a, bu, up, input_precision="ieee")
    g = gate.to(tl.bfloat16).to(tl.float32)
    u = up.to(tl.bfloat16).to(tl.float32)
    activated = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32) * u
    tl.store(
        Y + rows[:, None] * F + cols[None, :],
        activated,
        (rows[:, None] < end) & (cols[None, :] < F),
    )


@triton.jit
def down_kernel(
    X,
    W,
    Scale,
    Y,
    Weights,
    Offsets,
    Experts,
    TileRows,
    F: tl.constexpr,
    H: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SCALE_O: tl.constexpr = 1,
    SCALE_I: tl.constexpr = 0,
):
    tile = tl.program_id(0)
    expert = tl.load(Experts + tile)
    if expert < 0:
        return
    first = tl.load(Offsets + expert)
    end = tl.load(Offsets + expert + 1)
    rows = first + tl.load(TileRows + tile) + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    if SCALE_I == 0:
        scales = tl.load(Scale + expert * H + cols, cols < H, other=1)
    acc = tl.zeros((BM, BN), tl.float32)
    for b in range(tl.cdiv(F, BK)):
        ks = b * BK + tl.arange(0, BK)
        a = tl.load(
            X + rows[:, None] * F + ks[None, :],
            (rows[:, None] < end) & (ks[None, :] < F),
            other=0,
        )
        w = tl.load(
            W + expert * H * F + cols[None, :] * F + ks[:, None],
            (cols[None, :] < H) & (ks[:, None] < F),
            other=0.0,
        ).to(tl.float32)
        if SCALE_I == 0:
            w = _bf16_dot_operand(w * scales[None, :])
        else:
            stride_e: tl.constexpr = tl.cdiv(H, SCALE_O) * tl.cdiv(F, SCALE_I)
            block_scales = tl.load(
                Scale
                + expert * stride_e
                + (cols[None, :] // SCALE_O) * tl.cdiv(F, SCALE_I)
                + ks[:, None] // SCALE_I,
                (cols[None, :] < H) & (ks[:, None] < F),
                other=1,
            )
            w = _bf16_dot_operand(w * block_scales)
        acc = tl.dot(a, w, acc, input_precision="ieee")
    weights = tl.load(Weights + rows, rows < end, other=0)
    acc = acc * weights[:, None]
    tl.store(
        Y + rows[:, None] * H + cols[None, :],
        acc,
        (rows[:, None] < end) & (cols[None, :] < H),
    )
