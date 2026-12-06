"""大N固定容量去重打包：块计数 → GPU前缀和 → 分块写出，无Host计数回读。

tokens [N,H] BF16，IDs [N,K] int32/int64，weights [N,K] FP32，均同CUDA设备；
调用者提供连续输入与uint8消息的跨步输出视图。输出布局与原小N Kernel一致：
目标owner顺序、owner内按原Token顺序压紧；padding ID=-1/weight=0。
只扩展实验路径，不更改基线短批次Kernel和通信协议。
"""

import triton
import triton.language as tl


@triton.jit
def count_blocks(
    Ids,
    Counts,
    N: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    BLOCKS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    owner, block = tl.program_id(0), tl.program_id(1)
    tok = block * BN + tl.arange(0, BN)
    slot = tl.arange(0, BK)
    mask = (tok[:, None] < N) & (slot[None, :] < K)
    ids = tl.load(Ids + tok[:, None] * K + slot[None, :], mask, other=-1)
    present = tl.max((mask & (ids >= 0) & (ids // L == owner)).to(tl.int32), 1) > 0
    tl.store(Counts + owner * BLOCKS + block, tl.sum(present.to(tl.int32), 0))


@triton.jit
def prefix_blocks(Counts, Starts, Totals, BLOCKS: tl.constexpr, BB: tl.constexpr):
    owner = tl.program_id(0)
    block = tl.arange(0, BB)
    count = tl.load(Counts + owner * BLOCKS + block, block < BLOCKS, other=0)
    prefix = tl.cumsum(count, 0)
    tl.store(Starts + owner * BLOCKS + block, prefix - count, block < BLOCKS)
    tl.store(Totals + owner, tl.sum(count, 0))


@triton.jit
def write_blocks(
    X,
    Ids,
    Weights,
    Starts,
    Counts,
    TokenOut,
    IdOut,
    WeightOut,
    Restore,
    N: tl.constexpr,
    C: tl.constexpr,
    ROW_X: tl.constexpr,
    ROW_W: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    BLOCKS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BH: tl.constexpr,
):
    owner, block, colblock = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    tok = block * BN + tl.arange(0, BN)
    slot = tl.arange(0, BK)
    mask = (tok[:, None] < N) & (slot[None, :] < K)
    ids = tl.load(Ids + tok[:, None] * K + slot[None, :], mask, other=-1)
    owned = mask & (ids >= 0) & (ids // L == owner)
    present = tl.max(owned.to(tl.int32), 1) > 0
    start = tl.load(Starts + owner * BLOCKS + block)
    pos = start + tl.cumsum(present.to(tl.int32), 0) - 1
    rows = (owner * C + pos).to(tl.int64)
    cols = colblock * BH + tl.arange(0, BH)
    value = tl.load(
        X + tok[:, None] * H + cols[None, :],
        (tok[:, None] < N) & (cols[None, :] < H),
        other=0,
    )
    tl.store(
        TokenOut + rows[:, None] * ROW_X + cols[None, :],
        value,
        present[:, None] & (cols[None, :] < H),
    )
    if colblock == 0:
        tl.store(Restore + owner * N + tok, tl.where(present, rows, -1), tok < N)
        weights = tl.load(Weights + tok[:, None] * K + slot[None, :], mask, other=0)
        tl.store(
            IdOut + rows[:, None] * ROW_W + slot[None, :],
            tl.where(owned, ids, -1).to(tl.int32),
            present[:, None] & (slot[None, :] < K),
        )
        tl.store(
            WeightOut + rows[:, None] * ROW_W + slot[None, :],
            tl.where(owned, weights, 0),
            present[:, None] & (slot[None, :] < K),
        )
        # 每个Token块额外清理自己负责的padding行；有效写与padding写区间不相交。
        count = tl.load(Counts + owner)
        for base in range(block * BN, C, BLOCKS * BN):
            pad = base + tl.arange(0, BN)
            padding = (pad >= count) & (pad < C)
            out = (owner * C + pad).to(tl.int64)
            pmask = padding[:, None] & (slot[None, :] < K)
            tl.store(
                IdOut + out[:, None] * ROW_W + slot[None, :],
                tl.full((BN, BK), -1, tl.int32),
                pmask,
            )
            tl.store(
                WeightOut + out[:, None] * ROW_W + slot[None, :],
                tl.zeros((BN, BK), tl.float32),
                pmask,
            )


def pack_into(tokens, ids, weights, local, p, capacity, buffers):
    """写入FixedMoEBuffers已有消息；块计数元数据由同一对象持有，replay不读Host。"""
    n, h = tokens.shape
    k = ids.shape[1]
    blocks = buffers.block_counts.shape[1]
    bn, bk, bh = 128, triton.next_power_of_2(k), 64
    count_blocks[(p, blocks)](ids, buffers.block_counts, n, k, local, blocks, bn, bk)
    prefix_blocks[(p,)](
        buffers.block_counts,
        buffers.block_starts,
        buffers.counts,
        blocks,
        triton.next_power_of_2(blocks),
    )
    write_blocks[(p, blocks, triton.cdiv(h, bh))](
        tokens,
        ids,
        weights,
        buffers.block_starts,
        buffers.counts,
        buffers.send_x,
        buffers.send_ids,
        buffers.send_weights,
        buffers.restore,
        n,
        capacity,
        buffers.send_x.stride(0),
        buffers.send_ids.stride(0),
        h,
        k,
        local,
        blocks,
        bn,
        bk,
        bh,
        num_warps=4,
    )
