"""单卡 FP8 GEMM 回归：同量化权重、同 Tile，对照各级中间结果。

在空闲卡上运行；不初始化分布式。权重 [L,O,I]、输入 [N,H] 均连续，
激活 BF16，scale FP32。解量化逐值一致，GEMM 使用预声明 BF16 容差；
另将 down 的 FP32 输出与独立 FP64 matmul 对照，不混入原模型量化误差。
"""

import argparse
import json

import torch
import triton
import triton.language as tl
from experiments.workspace_reuse.quantization import (
    adapt_fp8_weight,
    assert_quantized_close,
    dequantize_reference,
    quantize_bounded,
)
from experiments.workspace_reuse.quantized_gemm import down_kernel, gate_up_kernel
from jkep.kernels.grouped_gemm.triton_impl import (
    grouped_gate_up_swiglu_kernel,
    grouped_gemm_kernel,
)


@triton.jit
def _check_dequant(
    Q,
    S,
    Y,
    O: tl.constexpr,
    I: tl.constexpr,
    B: tl.constexpr,
    BO: tl.constexpr = 1,
    BI: tl.constexpr = 0,
):
    index = tl.program_id(0) * B + tl.arange(0, B)
    value = tl.load(Q + index, index < O * I, other=0.0).to(tl.float32)
    if BI == 0:
        scale_index = index // I
    else:
        scale_index = ((index // I) // BO) * tl.cdiv(I, BI) + (index % I) // BI
    scale = tl.load(S + scale_index, index < O * I, other=1)
    tl.store(Y + index, (value * scale).to(tl.bfloat16), index < O * I)


def check_case(
    n: int,
    h: int,
    f: int,
    seed: int,
    gate_fusion: bool,
    block_shape=None,
    *,
    exact=False,
) -> dict:
    torch.manual_seed(seed)
    x = torch.randn(n, h, device="cuda", dtype=torch.bfloat16)
    up = torch.randn(1, 2 * f, h, device="cuda", dtype=torch.bfloat16) / h**0.5
    down = torch.randn(1, h, f, device="cuda", dtype=torch.bfloat16) / f**0.5
    qu, qd = quantize_bounded(up), quantize_bounded(down)
    if block_shape is not None:

        def block_weight(q):
            bo, bi = block_shape
            l, o, i = q.shape
            scales = (
                torch.rand(l, triton.cdiv(o, bo), triton.cdiv(i, bi), device="cuda")
                * 0.5
                + 0.75
            ) * q.scales.mean()
            return adapt_fp8_weight(
                q.values, scales, scale_layout="block", block_shape=block_shape
            )

        qu, qd = block_weight(qu), block_weight(qd)
    du, dd = dequantize_reference(qu), dequantize_reference(qd)
    loaded = torch.empty_like(dd)
    _check_dequant[(triton.cdiv(dd.numel(), 256),)](
        qd.values, qd.scales, loaded, h, f, 256, *(block_shape or (1, 0))
    )
    assert torch.equal(loaded, dd), "FP8 load/dequantization differs before GEMM"
    offsets = torch.tensor([0, n], device="cuda", dtype=torch.int32)
    experts = torch.zeros(triton.cdiv(n, 64), device="cuda", dtype=torch.int32)
    rows = torch.arange(experts.numel(), device="cuda", dtype=torch.int32) * 64
    weights = torch.rand(n, device="cuda", dtype=torch.float32)
    actual_a, reference_a = [
        torch.empty(n, f, device="cuda", dtype=torch.bfloat16) for _ in range(2)
    ]
    actual_y, reference_y = [
        torch.empty(n, h, device="cuda", dtype=torch.bfloat16) for _ in range(2)
    ]
    grid = (experts.numel(), triton.cdiv(f, 64))
    opts = {"num_warps": 4, "num_stages": 1 if block_shape is not None else 4}
    gate_up_kernel[grid](
        x,
        qu.values,
        qu.scales,
        actual_a,
        offsets,
        experts,
        rows,
        h,
        f,
        64,
        64,
        64,
        enable_fp_fusion=gate_fusion,
        SCALE_O=(block_shape or (1, 0))[0],
        SCALE_I=(block_shape or (1, 0))[1],
        **opts,
    )
    grouped_gate_up_swiglu_kernel[grid](
        x, du, reference_a, offsets, experts, rows, h, f, 64, 64, 64, **opts
    )
    # 两条 down 都读 reference_a，隔离 gate/up 误差的传播。
    grid = (experts.numel(), triton.cdiv(h, 64))
    down_kernel[grid](
        reference_a,
        qd.values,
        qd.scales,
        actual_y,
        weights,
        offsets,
        experts,
        rows,
        f,
        h,
        64,
        64,
        64,
        enable_fp_fusion=False,
        SCALE_O=(block_shape or (1, 0))[0],
        SCALE_I=(block_shape or (1, 0))[1],
        **opts,
    )
    grouped_gemm_kernel[grid](
        reference_a,
        dd,
        reference_y,
        offsets,
        experts,
        rows,
        weights,
        True,
        f,
        h,
        64,
        64,
        64,
        enable_fp_fusion=False,
        **opts,
    )
    record = {
        "n": n,
        "h": h,
        "f": f,
        "seed": seed,
        "gate_fusion": gate_fusion,
        "block_shape": block_shape,
    }
    for name, actual, expected in (
        ("gate_up", actual_a, reference_a),
        ("down", actual_y, reference_y),
    ):
        record[name] = assert_quantized_close(actual, expected)
        record[name]["differing"] = int((actual != expected).sum())
    qa32, ref32 = [
        torch.empty(n, h, device="cuda", dtype=torch.float32) for _ in range(2)
    ]
    down_kernel[grid](
        reference_a,
        qd.values,
        qd.scales,
        qa32,
        weights,
        offsets,
        experts,
        rows,
        f,
        h,
        64,
        64,
        64,
        *(block_shape or (1, 0)),
        enable_fp_fusion=False,
        **opts,
    )
    grouped_gemm_kernel[grid](
        reference_a,
        dd,
        ref32,
        offsets,
        experts,
        rows,
        weights,
        True,
        f,
        h,
        64,
        64,
        64,
        enable_fp_fusion=False,
        **opts,
    )
    oracle = (reference_a.double() @ dd[0].double().T) * weights.double()[:, None]
    # FP32 累加对 FP64，独立于 BF16 输出比较。固定随机归一化测试数据的阈值。
    for name, value in (("fp8_fp32", qa32), ("bf16_fp32", ref32)):
        torch.testing.assert_close(value.double(), oracle, atol=1e-5, rtol=1e-5)
        record[name + "_vs_fp64_max_abs"] = float((value.double() - oracle).abs().max())
    record["down_fp32_exact"] = torch.equal(qa32, ref32)
    print(json.dumps(record), flush=True)
    if exact and not (
        record["gate_up"]["exact"]
        and record["down"]["exact"]
        and record["down_fp32_exact"]
    ):
        raise AssertionError(f"FP8 vs explicit dequantized BF16 mismatch: {record}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-fusion", choices=("false", "true"), default="false")
    parser.add_argument("--small", action="store_true")
    parser.add_argument(
        "--exact",
        action="store_true",
        help="require exact SM89 BF16-path parity including FP32 down",
    )
    parser.add_argument("--block", type=int, nargs=2)
    args = parser.parse_args()
    for seed in (713, 714, 715):
        check_case(
            16,
            64 if args.small else 2048,
            48 if args.small else 768,
            seed,
            args.gate_fusion == "true",
            tuple(args.block) if args.block else None,
            exact=args.exact,
        )


if __name__ == "__main__":
    main()
