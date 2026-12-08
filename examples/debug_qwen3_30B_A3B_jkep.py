"""主进程LLM初始化 -> vLLM内部mp worker -> generate -> 自研MoE，TP4/DP1/EP4。"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import sysconfig
from zoneinfo import ZoneInfo


def engine_kwargs(model, mode):
    """单主进程mp配置；专家纯EP，TP4用于Attention及框架其他线性层。"""
    options = dict(
        model=str(model), dtype="bfloat16", tensor_parallel_size=4,
        data_parallel_size=1, pipeline_parallel_size=1,
        enable_expert_parallel=True, distributed_executor_backend="mp",
        async_scheduling=False, enable_chunked_prefill=True,
        enable_prefix_caching=False, enable_eplb=False, enable_dbo=False,
        kernel_config={"moe_backend": "triton"},
        all2all_backend="allgather_reducescatter",
        max_model_len=1024, max_num_batched_tokens=128, max_num_seqs=8,
        kv_cache_memory_bytes=512 * 1024**2, gpu_memory_utilization=0.90,
        distributed_timeout_seconds=1800, cpu_distributed_timeout_seconds=1800,
        safetensors_load_strategy="prefetch", safetensors_prefetch_num_threads=2,
        disable_log_stats=True, seed=13, enforce_eager=mode == "eager",
    )
    if mode == "hybrid":
        options["compilation_config"] = dict(
            mode=3, cudagraph_mode="FULL_AND_PIECEWISE",
            cudagraph_capture_sizes=[1, 4, 16, 128],
        )
    return options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path,
                        default=Path.home() / "huggingface/Qwen3-30B-A3B")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--prompts", "--prompt", nargs="+",
                        default=["The capital of China is"])
    parser.add_argument("--max-tokens", type=int, default=4)
    parser.add_argument("--variant", choices=("base", "pipeline", "fp8"), default="base")
    parser.add_argument("--execution-mode", choices=("hybrid", "eager"), default="hybrid")
    parser.add_argument("--pause-before-generate", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.max_tokens <= 128 or not 1 <= len(args.prompts) <= 8:
        parser.error("要求max-tokens为1..128，prompt数量为1..8")
    if "LOCAL_RANK" in os.environ:
        parser.error("此入口直接python/F5启动，不使用torchrun")
    selection = args.gpus.split(",")
    if len(selection) != 4 or len(set(selection)) != 4 or any(not x.isdigit() for x in selection):
        parser.error("需要四张不同GPU编号，例如--gpus 0,1,2,3")
    entry = Path(__file__).resolve()
    root = entry.parent.parent
    if not (root / "jkep").is_dir():
        root = next((p / "jkep_backend" for p in entry.parents
                     if (p / "jkep_backend/jkep").is_dir()), root)
    sys.path.insert(0, str(root))
    sys.path.insert(1, str(root / "examples"))
    site = Path(sysconfig.get_paths()["purelib"])
    sys.path.insert(2, str(site))
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    output = (args.output or root / "results" / stamp).resolve()
    options = engine_kwargs(args.model, args.execution_mode)
    if args.dry_run:
        print(json.dumps(dict(driver="single process", worker_creation="inside LLM initialization",
                              tp=4, dp=1, ep=4, pp=1, backend_root=str(root),
                              options=options, output=str(output)), ensure_ascii=False, indent=2))
        return
    from debug_vllm_engine import resolve_gpu_uuids

    model = args.model.expanduser().resolve()
    config = json.loads((model / "config.json").read_text())
    if config.get("model_type") != "qwen3_moe" or config.get("num_hidden_layers") != 48:
        parser.error("需要完整48层Qwen3-30B-A3B权重")
    os.environ.update(
        PYTHONPATH=f"{root}:{site}", CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=resolve_gpu_uuids(args.gpus),
        JKEP_BACKEND="jkep", JKEP_MODEL_FAMILY="qwen3_moe",
        JKEP_TRANSPORT="nccl", JKEP_OWNER_FIXED="auto",
        JKEP_RETURN_DTYPE="auto", JKEP_SHARED_STREAM="off",
        JKEP_STAGE_TIMING="0", VLLM_PLUGINS="jkep_debug",
        JKEP_DEBUG_VARIANT=args.variant, JKEP_DEBUG_MODE=args.execution_mode,
        VLLM_MOE_SKIP_PADDING="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_USE_V2_MODEL_RUNNER="1", VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_USE_FLASHINFER_SAMPLER="0", VLLM_BATCH_INVARIANT="1",
        VLLM_USE_BREAKABLE_CUDAGRAPH="0", TORCHINDUCTOR_DETERMINISTIC="1",
        VLLM_HOST_IP="127.0.0.1", NCCL_SOCKET_IFNAME="lo",
        GLOO_SOCKET_IFNAME="lo", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1",
        VLLM_CACHE_ROOT=str(root / ".cache/vllm-mp"),
        TORCHINDUCTOR_CACHE_DIR=str(root / ".cache/inductor-mp"),
    )
    output.mkdir(parents=True, exist_ok=False)
    from vllm import LLM, SamplingParams
    from jkep.integration.debug_runtime import inspect_backend

    print(f"[主进程PID={os.getpid()}] TP4 DP1 EP4 PP1 | {args.variant} | "
          f"{args.execution_mode} | GPU workers将在LLM内部创建", flush=True)
    (output / "driver-before-llm.json").write_text(json.dumps(dict(
        pid=os.getpid(), launcher="mp", options=options,
        visible_gpus=os.environ["CUDA_VISIBLE_DEVICES"],
    ), indent=2))
    # 断点1：只有主进程执行；F11观察vLLM初始化内部创建四个GPU worker。
    llm = LLM(**engine_kwargs(model, args.execution_mode))
    inventory = llm.collective_rpc(inspect_backend)
    sampling_params = SamplingParams(
        temperature=0, seed=13, max_tokens=args.max_tokens, ignore_eos=True,
    )
    if args.pause_before_generate:
        try:
            import debugpy
        except ImportError:
            debugpy = None
        if debugpy is not None and debugpy.is_client_connected():
            print("初始化完成：启用worker断点后继续generate。", flush=True)
            debugpy.breakpoint()
    # 断点2：主进程提交请求，vLLM内部mp executor调用GPU workers。
    outputs = llm.generate(args.prompts, sampling_params, use_tqdm=False)
    results = [dict(prompt=item.prompt, prompt_token_ids=item.prompt_token_ids,
                    token_ids=list(item.outputs[0].token_ids), text=item.outputs[0].text)
               for item in outputs]
    if len(results) != len(args.prompts) or any(
        len(item["token_ids"]) != args.max_tokens for item in results
    ):
        raise AssertionError("生成请求数或Token数与配置不一致")
    proof = dict(status="completed", driver_pid=os.getpid(), launcher="mp",
                 tp=4, dp=1, ep=4, pp=1, variant=args.variant,
                 execution_mode=args.execution_mode, backend_inventory=inventory,
                 outputs=results, vllm_module=sys.modules["vllm"].__file__)
    (output / "result.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2))
    print(json.dumps(dict(status="completed", outputs=results), ensure_ascii=False), flush=True)
    # 让mp executor退出自己创建的workers，不再由外部torchrun管理。
    llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
