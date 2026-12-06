"""补充桶边界/纯短prefill/非整输入形状；复用相同整模型测量方法。

同compare_vllm_moe.py参数，另加 --boundary-set graph/length/mixed。
该包装只替换基准输入集合，不替换模型实现或推理函数。
"""

import argparse
import hashlib
import os
from pathlib import Path
import random
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import compare_vllm_moe as benchmark


def build_boundary_cases(dp_rank: int, vocab_size: int, steps: int, selected: str) -> list[dict]:
    """Graph桶边界、预填充预算边界、混合长度；输入跨TP一致、跨DP不同。"""
    shapes = []
    if selected in ("graph", "all"):
        shapes += [(f"decode_boundary_b{batch}", [128] * batch, steps) for batch in (2, 3, 7, 8, 15, 31)]
        shapes += [(f"decode_shortprompt_b{batch}", [1] * batch, steps) for batch in (1, 4, 32)]
    if selected in ("length", "all"):
        shapes += [(f"prefill_boundary_s{length}", [length], 1) for length in (1, 16, 255, 256, 257, 1024)]
    if selected in ("mixed", "all"):
        shapes += [("mixed_length_prefill", [1, 17, 129, 513], 1),
                   ("mixed_length_decode", [1, 17, 129, 513], steps)]
    cases = []
    for name, lengths, generated in shapes:
        prompts = []
        for index, length in enumerate(lengths):
            rng = random.Random(731 + 1009 * dp_rank + 97 * index)
            prompts.append(dict(prompt_token_ids=[rng.randrange(100, min(vocab_size, 30100)) for _ in range(length)]))
        cases.append(dict(name=name, batch_size=len(lengths), seq_len=max(lengths), steps=generated,
                          input_tokens_per_dp=sum(lengths), input_lengths=lengths, prompts=prompts))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--boundary-set", choices=("graph", "length", "mixed", "all"), default="all")
    arguments, remaining = parser.parse_known_args()
    os.environ["JKEP_BOUNDARY_WORKLOAD_SHA256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    benchmark.build_cases = lambda dp, vocab, steps: build_boundary_cases(dp, vocab, steps, arguments.boundary_set)
    original_validate = benchmark.validate_outputs

    def validate(case, outputs):
        checked = original_validate(case, outputs)
        checked["actual_input_tokens_per_dp"] = case["input_tokens_per_dp"]
        checked["input_lengths"] = case["input_lengths"]
        return checked

    benchmark.validate_outputs = validate
    benchmark.main(remaining)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
