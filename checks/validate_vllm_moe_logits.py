"""Collect full-vocabulary logits for a separate TP2/DP2/EP4 functional check.

Fresh torchrun4 per original/simple and eager/graph configuration. Teacher-
forced cases generate one token from identical literal prefixes; a separate
four-token greedy case exercises decode graph replay. Compare free-running
logits only where recorded prefix IDs match. CPU copies intentionally perturb
execution: this script produces correctness evidence, never performance data.
Captures warmups are excluded; sampling/model arithmetic is unchanged.
After all-rank file commit, processes exit directly to avoid graph/c10d teardown.
"""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import traceback

COURSE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COURSE))


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def cases(dp_rank, vocab_size):
    """TP peers share literal prompts; DP replicas differ deterministically."""
    def prompt(length, index):
        rng = random.Random(731 + 1009 * dp_rank + 97 * index)
        return dict(prompt_token_ids=[rng.randrange(100, min(vocab_size, 30100)) for _ in range(length)])
    return [dict(name="teacher_forced_mixed", kind="teacher_forced_last_prefill",
                 steps=1, prompts=[prompt(n, i) for i, n in enumerate((1, 17, 129, 513))]),
            dict(name="greedy_decode", kind="free_running_compare_matching_prefixes_only",
                 steps=4, prompts=[prompt(n, i) for i, n in enumerate((17, 129))])]


def install_logits_probe(worker, vocab_size):
    """Observe compute_logits outputs only during an explicitly armed case."""
    import torch
    runner = worker.model_runner
    if getattr(runner, "batch_sharder", None) is not None:
        raise RuntimeError("full-vocab probe requires unsharded sampling; compute_logits_local is unsupported")
    runner._logits_check = dict(active=False, batch=None, records=[], empty_sample_calls=0)
    original_sample, original_logits = runner.sample, runner.model.compute_logits

    def sample(hidden_states, input_batch, grammar_output):
        state = runner._logits_check
        if state["active"]:
            state["batch"] = input_batch
            state["empty_sample_calls"] += int(input_batch.num_reqs == 0)
        try:
            return original_sample(hidden_states, input_batch, grammar_output)
        finally:
            state["batch"] = None

    def logits(*args, **kwargs):
        output = original_logits(*args, **kwargs)
        state = runner._logits_check
        if not state["active"]:
            return output
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("logits observer reached CUDA capture; CPU collection is unsupported there")
        batch = state["batch"]
        if batch is None:
            raise RuntimeError("unexpected compute_logits outside sampler; no trustworthy row mapping")
        if output is None or output.ndim != 2 or output.shape != (batch.num_reqs, vocab_size):
            raise RuntimeError(f"expected full logits [{batch.num_reqs},{vocab_size}], got {None if output is None else tuple(output.shape)}")
        selected = state.get("selected_request_ids")
        selected_hashes = state.get("selected_prompt_hashes")
        if selected_hashes is not None and selected is None:
            selected = set()
            # Resolve original request prefixes once. This functional-only CPU readback
            # is outside graph capture and timing; subsequent steps reuse request IDs.
            for request_id, state_idx in zip(batch.req_ids, batch.idx_mapping_np.tolist(), strict=True):
                prompt_len = int(runner.req_states.prompt_len.np[state_idx])
                prompt_ids = runner.req_states.all_token_ids.gpu[state_idx, :prompt_len].cpu().tolist()
                if digest(prompt_ids) in selected_hashes:
                    selected.add(request_id)
            state["selected_request_ids"] = selected
        # Copy before native sampling could mutate output. CPU copies/synchronization
        # belong exclusively to this functional check, never the timing harness.
        cpu_logits = output.detach().cpu().clone()
        seq_lens = batch.seq_lens[:batch.num_reqs].cpu().tolist()
        for row, (request_id, state_idx, length) in enumerate(zip(batch.req_ids, batch.idx_mapping_np.tolist(), seq_lens, strict=True)):
            if selected is not None and request_id not in selected:
                continue
            prompt_len = int(runner.req_states.prompt_len.np[state_idx])
            if length < prompt_len:
                continue  # Chunked prefill intermediate logits are not sampled.
            prefix = runner.req_states.all_token_ids.gpu[state_idx, :length].cpu().tolist()
            tensor = cpu_logits[row].clone()
            state["records"].append(dict(request_id=request_id, prompt_length=prompt_len,
                context_length=int(length), generated_prefix_tokens=int(length)-prompt_len,
                prefix_token_ids=prefix, prefix_sha256=digest(prefix),
                prompt_sha256=digest(prefix[:prompt_len]), logits=tensor,
                logits_sha256=hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest(),
                logits_shape=list(tensor.shape), logits_dtype=str(tensor.dtype),
                finite=bool(torch.isfinite(tensor).all()),
                argmax=int(tensor.argmax()), model_graph_replays=runner._jkep_benchmark_replays))
        return output

    runner.sample, runner.model.compute_logits = sample, logits
    return dict(hook="V2 sample -> model.compute_logits", full_vocab=vocab_size,
                note="full logits observed after model forward/replay, before sampling; no math replacement")


def arm(worker, selected_prompt_hashes=None):
    state = worker.model_runner._logits_check
    state.update(active=True, records=[], empty_sample_calls=0,
                 selected_prompt_hashes=None if selected_prompt_hashes is None else set(selected_prompt_hashes),
                 selected_request_ids=None)


def commit(worker, output, case, rank):
    import torch
    state = worker.model_runner._logits_check
    state["active"] = False
    records = state["records"]
    path = Path(output) / f"{case}-rank{rank}.pt"
    torch.save(dict(records=records, empty_sample_calls=state["empty_sample_calls"]), path)
    rows = [{key: value for key, value in record.items() if key != "logits"} for record in records]
    state["records"] = []
    return dict(path=path.name, rows=rows, empty_sample_calls=state["empty_sample_calls"])


def validate_rows(case, tokens, rows):
    expected = {digest(prompt["prompt_token_ids"]): (prompt["prompt_token_ids"], output)
                for prompt, output in zip(case["prompts"], tokens, strict=True)}
    seen = set()
    for row in rows:
        prompt, output = expected[row["prompt_sha256"]]
        step = row["generated_prefix_tokens"]
        key = (row["prompt_sha256"], step)
        if key in seen or not 0 <= step < case["steps"] or not row["finite"]:
            raise RuntimeError("duplicate, out-of-range or nonfinite captured logits")
        seen.add(key)
        if row["prefix_token_ids"] != prompt + output[:step] or row["argmax"] != output[step]:
            raise RuntimeError("logit row prefix/argmax does not match the actual generated sequence")
    if len(seen) != len(case["prompts"]) * case["steps"]:
        raise RuntimeError("missing full-vocab logits for a prompt/decode step")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["original", "simple"], required=True)
    p.add_argument("--mode", choices=["eager", "graph"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True, help="new output directory")
    p.add_argument("--kv-cache-mib", type=int, default=512)
    a = p.parse_args()
    if int(os.environ.get("WORLD_SIZE", "0")) != 4 or a.kv_cache_mib < 1:
        p.error("requires torchrun --nproc-per-node=4 and positive KV cache size")
    config = json.loads((Path(a.model) / "config.json").read_text())
    if config.get("model_type") != "qwen3_moe" or config.get("num_hidden_layers") != 48:
        p.error("requires the full 48-layer Qwen3 MoE checkpoint")
    os.environ.update(JKEP_BACKEND="jkep", JKEP_MODEL_FAMILY="qwen3_moe",
        JKEP_TRANSPORT="nccl", JKEP_OWNER_FIXED="auto", JKEP_RETURN_DTYPE="auto",
        JKEP_SHARED_STREAM="off", JKEP_STAGE_TIMING="0", VLLM_PLUGINS="",
        VLLM_MOE_SKIP_PADDING="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_USE_V2_MODEL_RUNNER="1", VLLM_BATCH_INVARIANT="1")
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    from benchmarks.compare_vllm_moe import atomic_json, install_worker_probe, worker_replay_count
    from jkep.integration.config import engine_options
    from jkep.integration.plugin import install_runner
    from jkep.integration.runner import JKEPRunner
    from jkep.integration.simple_runner import SimpleEPRunner
    from vllm import LLM, SamplingParams
    from vllm.distributed import get_dp_group, get_tp_group
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dist.init_process_group("nccl", timeout=timedelta(seconds=300))
    rank, root = dist.get_rank(), Path(a.output).resolve()
    error = [None]
    if rank == 0:
        try: root.mkdir(parents=True, exist_ok=False)
        except Exception as exc: error[0] = str(exc)
    dist.broadcast_object_list(error, src=0)
    if error[0]: raise RuntimeError(error[0])
    report = dict(status="initializing", rank=rank, backend=a.backend, mode=a.mode, arguments=vars(a), cases=[])
    path = root / f"rank{rank}.json"
    atomic_json(path, report)
    try:
        install_runner(JKEPRunner if a.backend == "original" else SimpleEPRunner)
        options = engine_options(a.model, dp_size=2, external=True, tp_size=2,
            cudagraph_capture_sizes=[1, 2, 4, 8] if a.mode == "graph" else None)
        options.update(max_model_len=2304, max_num_seqs=8, max_num_batched_tokens=256,
            enable_chunked_prefill=True, enable_dbo=False, enable_eplb=False,
            skip_tokenizer_init=True, quantization=None, disable_log_stats=False,
            kv_cache_memory_bytes=a.kv_cache_mib*1024*1024, gpu_memory_utilization=.8,
            safetensors_load_strategy="prefetch", safetensors_prefetch_num_threads=2,
            distributed_timeout_seconds=300, cpu_distributed_timeout_seconds=300)
        llm = LLM(**options)
        report.update(dp_rank=get_dp_group().rank_in_group, tp_rank=get_tp_group().rank_in_group,
            options=options, torch=torch.__version__, cuda=torch.version.cuda,
            environment={k:v for k,v in os.environ.items() if k.startswith(("JKEP_", "VLLM_", "NCCL_"))},
            source_sha256={str(f.relative_to(COURSE)):hashlib.sha256(f.read_bytes()).hexdigest()
                           for f in [*(COURSE / "jkep").rglob("*.py"), Path(__file__),
                                     COURSE / "benchmarks/compare_vllm_moe.py"]})
        report["backend_proof"] = llm.collective_rpc(install_worker_probe, args=(a.backend, 48, a.mode))
        report["logits_probe"] = llm.collective_rpc(install_logits_probe, args=(config["vocab_size"],))
        for case in cases(report["dp_rank"], config["vocab_size"]):
            def execute():
                llm.enqueue(case["prompts"], SamplingParams(temperature=0, seed=13,
                    max_tokens=case["steps"], ignore_eos=True, detokenize=False), use_tqdm=False)
                return llm.wait_for_completion(use_tqdm=False)
            execute()  # Explicit eager/replay warmup while collection is inactive.
            llm.collective_rpc(arm)
            before = sum(llm.collective_rpc(worker_replay_count))
            generated = execute()
            after = sum(llm.collective_rpc(worker_replay_count))
            saved = llm.collective_rpc(commit, args=(str(root), case["name"], rank))
            if len(generated) != len(case["prompts"]): raise RuntimeError("incomplete request batch")
            if any(list(result.prompt_token_ids) != prompt["prompt_token_ids"]
                   for result, prompt in zip(generated, case["prompts"], strict=True)):
                raise RuntimeError("request order/input changed")
            tokens = [list(result.outputs[0].token_ids) for result in generated]
            if any(len(ids) != case["steps"] for ids in tokens): raise RuntimeError("incomplete generated sequence")
            rows = [row for result in saved for row in result["rows"]]
            validate_rows(case, tokens, rows)
            if a.mode == "graph" and case["steps"] > 1 and after <= before:
                raise RuntimeError("decode logits collected without observed full-model graph replay")
            report["cases"].append(dict(**case, input_sha256=digest(case["prompts"]),
                token_ids=tokens, output_sha256=digest(tokens), captures=saved,
                graph_replays=after-before, comparison_rule="match prompt_sha256 + exact prefix_token_ids; free-running suffixes may diverge"))
            atomic_json(path, report)
        report["status"] = "completed"
        atomic_json(path, report)
        dist.barrier()
        if rank == 0:
            atomic_json(root / "summary.json", dict(status="completed", backend=a.backend, mode=a.mode,
                rank_files=[f"rank{i}.json" for i in range(4)],
                scope="functional only: last-prefill full-vocab logits and matching-prefix free-running decode",
                graph_caveat="teacher-forced max_tokens=1 checks prefill, generally eager even in Graph configuration",
                teardown="all-rank commit barrier then direct process exit"))
        dist.barrier()
    except BaseException:
        report.update(status="error", error=traceback.format_exc()); atomic_json(path, report); raise


if __name__ == "__main__":
    try: main()
    except Exception:
        traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
    sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
