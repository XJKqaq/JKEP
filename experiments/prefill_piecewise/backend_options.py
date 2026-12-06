"""实验后端的公共 CLI；默认直接使用 BF16 基线，没有 workspace 开关。"""


def add_backend_options(parser):
    from pathlib import Path

    parser.add_argument(
        "--variant",
        choices=("base", "fused", "fp8", "fp8_reference", "pipeline"),
        default="base",
    )
    parser.add_argument(
        "--fp8-experts", type=Path, help="load FP8 expert sidecars before capture"
    )
    parser.add_argument(
        "--save-fp8-experts", type=Path, help="save prepared FP8 expert sidecars"
    )
    parser.add_argument("--pipeline-budget-mib", type=int, default=256)
    parser.add_argument("--max-pipelines", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--max-batched-tokens", type=int, default=256)
    parser.add_argument("--max-model-len", type=int, default=2304)
    parser.add_argument("--capture-sizes", type=int, nargs="+")
    parser.add_argument("--verify-moe", action="store_true", help="compare each pipeline MoE with whole on identical inputs; functional runs only")
    parser.add_argument("--decode-batches", type=int, nargs="+", help="pure Decode requests per DP replica")
    parser.add_argument("--decode-steps", type=int, default=12)
    parser.add_argument("--max-seqs", type=int, default=8)
    parser.add_argument("--decode-prompt-len", type=int, default=2)
    parser.add_argument("--experimental-tp4", action="store_true", help="isolated TP4/DP2/EP8 probe; production guards stay unchanged")


def capture_sizes(args):
    """返回框架行数的捕获桶；TP来源行数由适配层另行推导。"""
    if args.capture_sizes is not None:
        return args.capture_sizes
    sizes = (
        [1, 2, 4, 8, 16, 64, 128, 256]
        if args.mode == "hybrid"
        else ([128, 256] if args.quick else [16, 64, 128, 256])
    )
    return sorted({n for n in sizes if n <= args.max_batched_tokens} | {args.max_batched_tokens})


def validate_backend_options(parser, args):
    if args.backend == "original" and args.variant != "base":
        parser.error("experimental variants require --backend simple")
    if (args.fp8_experts or args.save_fp8_experts) and args.variant not in (
        "fp8",
        "fp8_reference",
    ):
        parser.error("FP8 load/save requires --variant fp8/fp8_reference")
    if min(args.pipeline_budget_mib, args.max_pipelines) < 1:
        parser.error("pipeline-budget-mib/max-pipelines must be positive")
    if min(args.chunk_size, args.max_batched_tokens, args.max_model_len) < 1:
        parser.error("chunk-size/max-batched-tokens/max-model-len must be positive")
    if args.max_batched_tokens > 256 and args.variant not in ("fused", "pipeline"):
        parser.error("long-input budgets require --backend simple --variant fused/pipeline")
    if args.verify_moe and args.variant != "pipeline":
        parser.error("verify-moe requires --variant pipeline")
    if args.max_seqs < 1 or args.decode_steps < 2:
        parser.error("max-seqs must be positive and decode-steps must be >=2")
    if args.decode_prompt_len not in (1, 2):
        parser.error("decode-prompt-len must be 1 or 2")
    if args.experimental_tp4 and (
        getattr(args, "tp", 2) != 4 or getattr(args, "dp", 2) != 2
        or args.backend != "simple" or args.variant not in ("fused", "pipeline")
    ):
        parser.error("experimental-tp4 requires TP4/DP2 and simple fused/pipeline")
    if getattr(args, "tp", 2) == 4 and not args.experimental_tp4:
        parser.error("TP4 requires explicit experimental-tp4")
    if args.decode_batches is not None and (
        args.mode != "hybrid" or min(args.decode_batches) < 1
        or len(set(args.decode_batches)) != len(args.decode_batches)
        or max(args.decode_batches) > min(args.max_seqs, args.max_batched_tokens)
    ):
        parser.error("decode-batches need hybrid mode, unique positive sizes <= max-seqs and Token budget")
    sizes = args.capture_sizes
    if sizes is not None and (
        sizes != sorted(set(sizes)) or sizes[0] < 1 or sizes[-1] > args.max_batched_tokens
    ):
        parser.error("capture-sizes must be increasing, unique and within the Token budget")
