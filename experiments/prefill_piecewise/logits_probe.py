"""Opt-in logits recording for the Prefill experiment worker; no backend comparisons."""

import hashlib
import json
from pathlib import Path

def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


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
