"""R4 stable metadata/gather fusion; no float atomics or new reduction order."""

import triton
import triton.language as tl


@triton.jit
def local_ids_kernel(
    Ids,
    LocalIds,
    ContiguousIds,
    R: tl.constexpr,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    L: tl.constexpr,
    B: tl.constexpr,
):
    index = tl.program_id(0) * B + tl.arange(0, B)
    value = tl.load(Ids + (index // K) * STRIDE + index % K, index < R, other=-1)
    tl.store(
        LocalIds + index, tl.where(value >= 0, value % L, -1).to(tl.int64), index < R
    )
    tl.store(ContiguousIds + index, value, index < R)


@triton.jit
def gather_metadata_kernel(
    Received,
    Weights,
    Origin,
    Offsets,
    Packed,
    PackedWeights,
    Position,
    RS: tl.constexpr,
    WS: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    BH: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    original = tl.load(Origin + row)
    if block == 0:
        weight = tl.load(Weights + (original // K) * WS + original % K)
        tl.store(PackedWeights + row, weight)
        tl.store(Position + original, row.to(tl.int64))
    if row >= tl.load(Offsets):
        cols = block * BH + tl.arange(0, BH)
        value = tl.load(Received + (original // K) * RS + cols, cols < H, other=0)
        tl.store(Packed + row.to(tl.int64) * H + cols, value, cols < H)
