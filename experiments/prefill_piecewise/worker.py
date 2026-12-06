"""Experimental compiler boundary; math/dispatch still use ep_forward_simple.

The staged library permits the experimental configuration. The production
library and its default guard remain untouched. GPU tests exit after all-rank
evidence commit to avoid captured NCCL communicator teardown hangs.
"""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def install_graph_observer(torch):
    cls = torch.cuda.CUDAGraph
    cls._jkep_probe = dict(active=None, graphs={}, replays={}, refs=[], runner=None)
    begin, end, replay = cls.capture_begin, cls.capture_end, cls.replay

    def capture_begin(self, *args, **kwargs):
        result = begin(self, *args, **kwargs)
        state = cls._jkep_probe
        state["active"] = id(self)
        state["graphs"][id(self)] = dict(layers={}, captured=False)
        state["refs"].append(self)
        return result

    def capture_end(self, *args, **kwargs):
        result = end(self, *args, **kwargs)
        state = cls._jkep_probe
        state["graphs"][id(self)]["captured"] = True
        state["active"] = None
        return result

    def counted(self, *args, **kwargs):
        state = cls._jkep_probe
        state["replays"][id(self)] = state["replays"].get(id(self), 0) + 1
        if state["runner"] is not None:
            state["runner"]._jkep_benchmark_replays += 1
        return replay(self, *args, **kwargs)

    cls.capture_begin, cls.capture_end, cls.replay = capture_begin, capture_end, counted


def observation(worker):
    import torch

    state = torch.cuda.CUDAGraph._jkep_probe
    result = dict(
        replays={str(k): v for k, v in state["replays"].items()},
        full_replays=getattr(worker.model_runner, "_prefill_full_replays", 0),
        graphs={str(k): v for k, v in state["graphs"].items()},
    )
    comparison = getattr(sys.modules.get("jkep.integration.simple_runner"), "_moe_comparison", None)
    if comparison is not None:
        result["moe_comparison"] = comparison.describe()
    return result


def install_model_observer(worker):
    import torch

    runner = worker.model_runner
    if not hasattr(runner, "_prefill_full_replays"):
        runner._prefill_full_replays = 0
        manager = runner.cudagraph_manager
        if manager is not None:
            original = manager.run_fullgraph

            def full(*args, **kwargs):
                runner._prefill_full_replays += 1
                return original(*args, **kwargs)

            manager.run_fullgraph = full
    torch.cuda.CUDAGraph._jkep_probe["runner"] = runner
    runner._jkep_benchmark_replays = 0
    inventory = [
        dict(
            name=name,
            cls=type(module).__name__,
            transport=module.transport,
            core=module.forward_ep.__func__.__module__,
            comparison_backend=module._comparison_backend,
            base_runner=module._comparison_base,
            comparison_core=module._comparison_core,
        )
        for name, module in runner.model.named_modules()
        if hasattr(module, "_piecewise_probe_runner")
    ]
    expected_layers = runner.model_config.hf_text_config.num_hidden_layers
    assert len(inventory) == expected_layers and all(
        item["transport"] == "nccl" for item in inventory
    )
    assert len({item["comparison_backend"] for item in inventory}) == 1
    return dict(
        inventory=inventory,
        compilation_mode=str(runner.compilation_config.mode),
        expected_layers=expected_layers,
        cudagraph_mode=str(runner.compilation_config.cudagraph_mode),
        splitting_ops=runner.compilation_config.splitting_ops,
        compiler_backend=str(runner.compilation_config.backend),
        backend_extension=(
            getattr(
                sys.modules.get("jkep.integration.simple_runner"),
                "_backend_executor",
                None,
            ).describe()
            if hasattr(
                sys.modules.get("jkep.integration.simple_runner"),
                "_backend_executor",
            )
            else None
        ),
        cuda_memory_allocated=torch.cuda.memory_allocated(),
        cuda_memory_reserved=torch.cuda.memory_reserved(),
        cuda_max_memory_allocated=torch.cuda.max_memory_allocated(),
        kv_cache_dtype=str(runner.kv_cache_dtype),
        kv_cache_num_blocks=runner.kv_cache_config.num_blocks,
        batch_sharded_sampling=runner.batch_sharder is not None,
    )


def make_cases(dp, quick, vocab_size=30100, long_inputs=False):
    shapes = [("prefill_b1_s128", [128], 1)]
    if not quick:
        shapes += [(f"prefill_b1_s{n}", [n], 1) for n in (16, 255, 256, 257, 512, 2048)]
        shapes += [
            ("prefill_b4_s512", [512] * 4, 1),
            ("mixed_prefill", [1, 17, 129, 513], 1),
            ("asymmetric_dp_prefill", [129 if dp == 0 else 513], 1),
            ("decode_b4", [128] * 4, 8),
        ]
        if long_inputs:
            shapes += [
                (f"prefill_b1_s{n}", [n], 1) for n in (4096, 8192, 8193, 16384, 16385)
            ]
            shapes += [
                ("prefill_b4_s2048", [2048] * 4, 1),
                ("asymmetric_dp_long_prefill", [129 if dp == 0 else 8192], 1),
                ("decode_long_prefill", [4096], 4),
            ]
    cases = []
    for name, lengths, steps in shapes:
        prompts = []
        for i, length in enumerate(lengths):
            rng = random.Random(731 + 1009 * dp + 97 * i)
            prompts.append(
                dict(
                    prompt_token_ids=[
                        rng.randrange(100, min(vocab_size, 30100))
                        for _ in range(length)
                    ]
                )
            )
        cases.append(
            dict(name=name, prompts=prompts, input_lengths=lengths, steps=steps)
        )
    return cases


def make_decode_cases(dp, batches, steps, vocab_size, prompt_len=2):
    """普通Decode每请求每步一行；2 Token Prompt降低KV占用，首轮排除计时。"""
    cases = []
    shapes = [(f"full_decode_b{batch}", batch) for batch in batches]
    if len(batches) > 1:
        shapes.append(("full_decode_asymmetric", min(batches) if dp == 0 else max(batches)))
    for name, batch in shapes:
        prompts = []
        for i in range(batch):
            rng = random.Random(731 + 1009 * dp + 97 * i)
            # Unique prefix prevents accidental deduplication by correctness metadata.
            token = 100 + (i + dp * batch) % (vocab_size - 100)
            prompt = [token] if prompt_len == 1 else [token, rng.randrange(100, vocab_size)]
            prompts.append(dict(prompt_token_ids=prompt))
        cases.append(dict(name=name, prompts=prompts, input_lengths=[prompt_len] * batch, steps=steps))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("original", "simple"), default="simple")
    parser.add_argument(
        "--mode", choices=("eager", "compile", "piecewise", "hybrid"), required=True
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--dp", type=int, default=2)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--kv-cache-mib", type=int, default=512)
    parser.add_argument("--custom-ops", choices=("auto", "all"), default="auto")
    parser.add_argument("--opaque-eager", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    from experiments.prefill_piecewise.backend_options import (
        add_backend_options,
        capture_sizes,
        validate_backend_options,
    )

    add_backend_options(parser)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--dummy-weights", action="store_true")
    args = parser.parse_args()
    validate_backend_options(parser, args)
    if args.verify_moe and not args.check_only:
        parser.error("verify-moe requires --check-only")
    os.environ.update(
        JKEP_BACKEND="jkep",
        JKEP_MODEL_FAMILY="qwen3_moe",
        JKEP_TRANSPORT="nccl",
        JKEP_OWNER_FIXED="auto",
        JKEP_RETURN_DTYPE="auto",
        JKEP_SHARED_STREAM="off",
        JKEP_STAGE_TIMING="0",
        VLLM_PLUGINS="",
        VLLM_MOE_SKIP_PADDING="0",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_BATCH_INVARIANT="1",
        VLLM_USE_BREAKABLE_CUDAGRAPH="0",
    )
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dist.init_process_group("nccl", timeout=timedelta(seconds=300))
    rank = dist.get_rank()
    report = dict(
        status="initializing",
        rank=rank,
        mode=args.mode,
        backend=args.backend,
        environment=dict(
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            visible_gpus=os.environ.get("CUDA_VISIBLE_DEVICES"),
        ),
        cases=[],
    )
    target = args.output / f"rank{rank}.json"
    save(target, report)
    install_graph_observer(torch)
    from jkep.integration.simple_runner import SimpleEPRunner
    from jkep.integration.runner import JKEPRunner
    from jkep.integration.plugin import install_runner
    from jkep.integration.config import engine_options

    if args.variant != "base":
        from experiments.workspace_reuse.executor import BackendExecutor
        import jkep.integration.simple_runner as simple_module

        simple_module._backend_executor = BackendExecutor(
            args.variant,
            chunk=args.chunk_size,
            pipeline_budget_bytes=args.pipeline_budget_mib * 1024 * 1024,
            max_pipelines=args.max_pipelines,
            fp8_experts=args.fp8_experts,
            save_fp8_experts=args.save_fp8_experts,
        )
        simple_module.ep_forward_simple = simple_module._backend_executor.forward
        if args.verify_moe:
            from experiments.prefill_piecewise.verify_moe import MoEComparison

            simple_module._moe_comparison = MoEComparison(simple_module._backend_executor)
            simple_module.ep_forward_simple = simple_module._moe_comparison.forward

    ProbeBase = JKEPRunner if args.backend == "original" else SimpleEPRunner

    class PiecewiseProbeRunner(ProbeBase):
        # 仅实验长输入后端放宽边界；库中短批次默认与原Kernel限制不变。
        simple_token_limit = args.max_batched_tokens if args.variant in ("fused", "pipeline") else 256
        graph_capture_token_limit = simple_token_limit
        _piecewise_probe_runner = True
        _comparison_backend = args.backend
        _comparison_base = ProbeBase.__name__
        _comparison_core = (
            "jkep.model.deduplicated_moe.ep_forward"
            if args.backend == "original"
            else (
                "jkep.model.moe_simple.ep_forward_simple"
                if args.variant == "base"
                else (
                    "experiments.workspace_reuse.pipeline.ChunkPipeline.forward"
                    if args.variant == "pipeline"
                    else "experiments.workspace_reuse.core.ep_forward"
                )
            )
        )

        def _check_layout(self, local, ids, weights, up, down):
            super()._check_layout(local, ids, weights, up, down)
            if args.variant != "base":
                simple_module._backend_executor.prepare_weights(self, up, down)

        def forward(
            self,
            hidden_states,
            router_logits,
            input_ids=None,
            shared_experts_input=None,
        ):
            if args.mode == "eager" and not args.opaque_eager:
                return super().forward(
                    hidden_states, router_logits, input_ids, shared_experts_input
                )
            # Existing vLLM custom op + pure shape fake implementation: Dynamo
            # sees one opaque MoE node; capture executes the real simple core.
            return self._forward_entry(
                hidden_states,
                router_logits,
                shared_experts_input,
                input_ids,
                self._encode_layer_name(),
                0,
            )

        def _forward_impl(
            self,
            hidden_states,
            router_logits,
            shared_experts_input=None,
            input_ids=None,
        ):
            return ProbeBase.forward(
                self, hidden_states, router_logits, input_ids, shared_experts_input
            )

        def forward_ep(self, hidden_states, **kwargs):
            state = torch.cuda.CUDAGraph._jkep_probe
            if args.verify_moe:
                simple_module._moe_comparison.layer_name = self.layer_name
            if state["active"] is not None:
                state["graphs"][state["active"]]["layers"][self.layer_name] = list(
                    hidden_states.shape
                )
            if args.variant == "pipeline":
                sizes = self._ep_local_sizes(hidden_states.shape[0])
                simple_module._backend_executor.set_source_rows(sizes)
                if state["active"] is not None:
                    graph = state["graphs"][state["active"]]
                    graph.setdefault("pipeline_layers", {})[self.layer_name] = dict(
                        framework_shape=list(hidden_states.shape),
                        source_rows=sizes,
                        chunk_size=args.chunk_size,
                        rounds=max(1, (max(sizes) + args.chunk_size - 1) // args.chunk_size),
                    )
            return super().forward_ep(hidden_states, **kwargs)

    install_runner(PiecewiseProbeRunner)
    options = engine_options(
        args.model, dp_size=args.dp, external=True, tp_size=args.tp
    )
    options.update(
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_seqs,
        max_num_batched_tokens=args.max_batched_tokens,
        enable_chunked_prefill=True,
        enable_dbo=False,
        enable_eplb=False,
        skip_tokenizer_init=True,
        quantization=None,
        disable_log_stats=True,
        kv_cache_memory_bytes=args.kv_cache_mib * 1024 * 1024,
        gpu_memory_utilization=args.gpu_memory_utilization,
        safetensors_load_strategy="prefetch",
        safetensors_prefetch_num_threads=2,
        distributed_timeout_seconds=300,
        cpu_distributed_timeout_seconds=300,
    )
    if args.mode != "eager":
        options.update(
            enforce_eager=False,
            compilation_config=dict(
                mode=3,
                cudagraph_mode={
                    "piecewise": "PIECEWISE",
                    "hybrid": "FULL_AND_PIECEWISE",
                    "compile": "NONE",
                }[args.mode],
                cudagraph_capture_sizes=capture_sizes(args),
            ),
        )
        if args.custom_ops == "all":
            options["compilation_config"]["custom_ops"] = ["all"]
    report["options"] = options
    if args.dummy_weights:
        options["load_format"] = "dummy"
    report["weight_scope"] = (
        "synthetic random dummy weights; framework compatibility only"
        if args.dummy_weights
        else "checkpoint weights"
    )
    report["variant"] = args.variant
    report["staged_runner_file"] = str(sys.modules[ProbeBase.__module__].__file__)
    save(target, report)
    from vllm import LLM, SamplingParams
    from vllm.distributed import get_dp_group, get_tp_group

    started = time.monotonic()
    llm = LLM(**options)
    report.update(
        initialization_seconds=time.monotonic() - started,
        dp_rank=get_dp_group().rank_in_group,
        tp_rank=get_tp_group().rank_in_group,
    )
    report["backend_proof"] = llm.collective_rpc(install_model_observer)
    if args.decode_batches is not None:
        from experiments.prefill_piecewise import decode_observer

        report["decode_observer"] = llm.collective_rpc(decode_observer.install)
    from checks.validate_vllm_moe_logits import (
        install_logits_probe,
        arm,
        commit,
        validate_rows,
        digest,
    )

    vocab = json.loads((Path(args.model) / "config.json").read_text())["vocab_size"]
    llm.collective_rpc(install_logits_probe, args=(vocab,))
    report["status"] = "running"
    save(target, report)
    cases = (
        make_decode_cases(report["dp_rank"], args.decode_batches, args.decode_steps, vocab, args.decode_prompt_len)
        if args.decode_batches is not None
        else make_cases(report["dp_rank"], args.quick, vocab, args.max_batched_tokens > 256)
    )
    if args.cases:
        if len(set(args.cases)) != len(args.cases) or not set(args.cases) <= {
            c["name"] for c in cases
        }:
            raise ValueError(f"unknown or duplicate cases: {args.cases}")
        cases = [c for c in cases if c["name"] in args.cases]
    if any(max(c["input_lengths"]) + c["steps"] > args.max_model_len for c in cases):
        raise ValueError("selected cases exceed --max-model-len")
    for case in cases:
        engine_steps = []
        if args.decode_batches is not None:
            original_step = llm.llm_engine.step

            def observed_step():
                step_id = len(engine_steps)
                decode_observer.engine_step_id = step_id
                started = time.perf_counter()
                try:
                    return original_step()
                finally:
                    engine_steps.append(dict(step_id=step_id, wall_ms=(time.perf_counter() - started) * 1000))
                    decode_observer.engine_step_id = None

            llm.llm_engine.step = observed_step

        def run():
            llm.enqueue(
                case["prompts"],
                SamplingParams(
                    temperature=0,
                    seed=13,
                    max_tokens=case["steps"],
                    ignore_eos=True,
                    detokenize=False,
                ),
                use_tqdm=False,
            )
            return llm.wait_for_completion(use_tqdm=False)

        for _ in range(args.warmup):
            run()
        selected_case = case
        if args.decode_batches is not None:
            selected_case = dict(case, prompts=case["prompts"][:4], input_lengths=case["input_lengths"][:4])
            llm.collective_rpc(arm, args=([digest(p["prompt_token_ids"]) for p in selected_case["prompts"]],))
            llm.collective_rpc(decode_observer.arm)
        else:
            llm.collective_rpc(arm)
        functional_before = llm.collective_rpc(observation)[0]
        outputs = run()
        functional_after = llm.collective_rpc(observation)[0]
        functional_decode = (
            llm.collective_rpc(decode_observer.commit) if args.decode_batches is not None else None
        )
        if args.verify_moe:
            metrics = functional_after["moe_comparison"]
            report.setdefault("moe_comparisons", []).append(dict(case=case["name"], layers=metrics))
            save(target, report)
            assert len(metrics) == report["backend_proof"][0]["expected_layers"]
            assert all(values[0] == 0 and values[1] == 0 for values in metrics.values()), metrics
        saved = llm.collective_rpc(commit, args=(str(args.output), case["name"], rank))
        tokens = [list(output.outputs[0].token_ids) for output in outputs]
        assert len(tokens) == len(case["prompts"]) and all(
            len(t) == case["steps"] for t in tokens
        )
        validate_rows(selected_case, tokens[:len(selected_case["prompts"])], [row for item in saved for row in item["rows"]])
        functional_moe_replays = sum(
            count - functional_before["replays"].get(key, 0)
            for key, count in functional_after["replays"].items()
            if functional_after["graphs"][key]["layers"]
        )
        functional_moe_graphs = [
            dict(graph_id=key, replays=count - functional_before["replays"].get(key, 0),
                 **functional_after["graphs"][key])
            for key, count in functional_after["replays"].items()
            if count > functional_before["replays"].get(key, 0)
            and functional_after["graphs"][key]["layers"]
        ]
        if args.mode in ("piecewise", "hybrid"):
            assert functional_moe_replays > 0, (
                "functional case did not replay MoE graph"
            )
        if args.mode == "hybrid" and case["name"] == "decode_b4":
            assert (
                functional_after["full_replays"] > functional_before["full_replays"]
            ), "hybrid decode did not enter FULL CUDA Graph replay"
        if args.decode_batches is not None:
            assert functional_after["full_replays"] > functional_before["full_replays"]
            records = functional_decode[0]["records"]
            assert len(records) >= case["steps"] - 1, (case["name"], len(records))
            assert all(r["num_reqs"] == len(case["prompts"]) and not r["has_prefill"] for r in records)
            for record in records:
                graph = functional_after["graphs"][record["graph_id"]]
                assert graph["captured"] and len(graph["layers"]) == report["backend_proof"][0]["expected_layers"]
        if args.mode == "hybrid" and case["name"] == "prefill_b1_s128":
            assert (
                functional_after["full_replays"] == functional_before["full_replays"]
            ), "pure prefill unexpectedly entered FULL instead of PIECEWISE"
        samples = []
        for repeat in range(0 if args.check_only else args.repeats):
            dist.barrier()
            torch.cuda.synchronize()
            before = llm.collective_rpc(observation)[0]
            if args.decode_batches is not None:
                engine_steps.clear()
                llm.collective_rpc(decode_observer.arm)
            started = time.perf_counter()
            generated = run()
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - started) * 1000
            after = llm.collective_rpc(observation)[0]
            decode_steps = (
                llm.collective_rpc(decode_observer.commit) if args.decode_batches is not None else None
            )
            assert [list(o.outputs[0].token_ids) for o in generated] == tokens
            clocks = torch.tensor(elapsed, device="cuda", dtype=torch.float64)
            dist.all_reduce(clocks, op=dist.ReduceOp.MAX)
            changes = {
                key: count - before["replays"].get(key, 0)
                for key, count in after["replays"].items()
            }
            moe_changes = {
                key: count
                for key, count in changes.items()
                if count and after["graphs"][key]["layers"]
            }
            if args.mode in ("piecewise", "hybrid"):
                assert moe_changes, ("no actual MoE graph replay", case["name"])
            else:
                assert not any(changes.values()), (
                    "non-graph configuration replayed a graph"
                )
            samples.append(
                dict(
                    repeat=repeat,
                    max_rank_e2e_ms=clocks.item(),
                    graph_replays=changes,
                    moe_graph_replays=moe_changes,
                    full_replays=after["full_replays"] - before["full_replays"],
                    decode_steps=decode_steps,
                    engine_steps=list(engine_steps) if args.decode_batches is not None else None,
                )
            )
        report["cases"].append(
            dict(
                name=case["name"],
                input_lengths=case["input_lengths"],
                steps=case["steps"],
                input_sha256=digest(case["prompts"]),
                output_sha256=digest(tokens),
                captures=saved,
                token_ids=tokens,
                samples=samples,
                functional_moe_replays=functional_moe_replays,
                functional_moe_graphs=functional_moe_graphs,
                functional_decode=functional_decode,
                logit_request_limit=4 if args.decode_batches is not None else None,
                functional_full_replays=functional_after["full_replays"]
                - functional_before["full_replays"],
            )
        )
        report["graph_proof"] = llm.collective_rpc(observation)[0]
        if args.decode_batches is not None:
            llm.llm_engine.step = original_step
        save(target, report)
        if rank == 0:
            print(
                json.dumps(dict(case=case["name"], mode=args.mode, completed=True)),
                flush=True,
            )
    report["status"] = "completed"
    report["final_backend_proof"] = llm.collective_rpc(install_model_observer)
    save(target, report)
    dist.barrier()
    if rank == 0:
        save(
            args.output / "summary.json",
            dict(
                status="completed",
                mode=args.mode,
                backend=args.backend,
                scope="experimental torch.compile + MoE piecewise CUDA graph",
                layers=json.loads((Path(args.model) / "config.json").read_text())[
                    "num_hidden_layers"
                ],
                tp=args.tp,
                dp=args.dp,
                rank_files=[f"rank{i}.json" for i in range(dist.get_world_size())],
            ),
        )
    dist.barrier()
    # Exit while `llm` is still a live local. Returning first would run its
    # destructor before the outer os._exit and re-enter captured NCCL teardown.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        error = traceback.format_exc()
        print(error, file=sys.stderr, flush=True)
        try:
            save(
                Path(sys.argv[sys.argv.index("--output") + 1])
                / f"failure-rank{os.environ.get('RANK', '0')}.json",
                dict(error=error),
            )
        except Exception:
            pass
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
