"""真实Qwen3-30B-A3B：LLM初始化 -> generate -> 自研MoE，固定TP2/DP2/EP4。"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path,
                        default=Path.home() / "huggingface/Qwen3-30B-A3B")
    parser.add_argument("--gpus", default="4,5,6,7")
    parser.add_argument("--prompts", "--prompt", nargs="+",
                        default=["The capital of China is"])
    parser.add_argument("--max-tokens", type=int, default=4)
    parser.add_argument("--variant", choices=("base", "pipeline", "fp8"),
                        default="base")
    parser.add_argument("--execution-mode", choices=("hybrid", "eager"),
                        default="hybrid")
    parser.add_argument("--pause-before-generate", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.max_tokens <= 128 or not 1 <= len(args.prompts) <= 8:
        parser.error("要求max-tokens为1..128，prompt数量为1..8")
    entry = Path(__file__).resolve()
    root = entry.parent
    if not (root / "jkep").is_dir():
        # 同一入口也可放在vllm/.vscode下，后端固定放在vllm/jkep_backend。
        root = next((p / "jkep_backend" for p in entry.parents
                     if (p / "jkep_backend/jkep").is_dir()), root)
    # 本文件位于vllm/jkep_backend，所有导入固定使用包内后端。
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "test"))
    from debug_vllm_engine import resolve_gpu_uuids

    selection = args.gpus.split(",")
    if len(selection) != 4 or len(set(selection)) != 4:
        parser.error("需要四张不同GPU，例如--gpus 4,5,6,7")
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    output = (args.output or root / "results" / stamp).resolve()
    site = Path(sys.executable).parent.parent / "lib" / "python3.12/site-packages"
    # 明确加载经过验证的vLLM安装版本；文件仍位于同一工作区的.venv中。
    sys.path.insert(2, str(site))
    os.environ.update(
        PYTHONPATH=f"{root}:{site}", CUDA_DEVICE_ORDER="PCI_BUS_ID",
        JKEP_BACKEND="jkep", JKEP_MODEL_FAMILY="qwen3_moe",
        JKEP_TRANSPORT="nccl", JKEP_OWNER_FIXED="auto",
        JKEP_RETURN_DTYPE="auto", JKEP_SHARED_STREAM="off",
        JKEP_STAGE_TIMING="0", VLLM_PLUGINS="",
        VLLM_MOE_SKIP_PADDING="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_USE_V2_MODEL_RUNNER="1", VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_USE_FLASHINFER_SAMPLER="0", VLLM_BATCH_INVARIANT="1",
        VLLM_USE_BREAKABLE_CUDAGRAPH="0", TORCHINDUCTOR_DETERMINISTIC="1",
        VLLM_HOST_IP="127.0.0.1", NCCL_SOCKET_IFNAME="lo",
        GLOO_SOCKET_IFNAME="lo", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1",
        VLLM_CACHE_ROOT=str(root / ".cache/vllm"),
        TORCHINDUCTOR_CACHE_DIR=str(root / ".cache/inductor"),
    )
    if args.dry_run:
        print(json.dumps(dict(model=str(args.model), output=str(output),
                              gpus=args.gpus, backend_root=str(root),
                              variant=args.variant, execution_mode=args.execution_mode,
                              tp=2, dp=2, ep=4, pp=1,
                              initialization="llm = LLM(**options)",
                              inference="outputs = llm.generate(...)"),
                         ensure_ascii=False, indent=2))
        return
    model = args.model.expanduser().resolve()
    config = json.loads((model / "config.json").read_text())
    if config.get("model_type") != "qwen3_moe" or config.get("num_hidden_layers") != 48:
        parser.error("需要完整48层Qwen3-30B-A3B权重")

    if "LOCAL_RANK" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = resolve_gpu_uuids(args.gpus)
        output.mkdir(parents=True, exist_ok=False)
        # 只负责建立四个EP进程；每个worker随后回到本文件的LLM/generate代码。
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   "--nproc-per-node=4", "--max-restarts=0", str(Path(__file__).resolve()),
                   *sys.argv[1:], "--output", str(output)]
        (output / "command.json").write_text(json.dumps(command, indent=2))
        os.chdir(root)
        os.execve(sys.executable, command, os.environ.copy())

    import torch
    import torch.distributed as dist
    from datetime import timedelta
    from vllm import LLM, SamplingParams
    from jkep.integration.config import engine_options
    from direct_runtime import install_backend, inspect_backend

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(seconds=1800),
                            device_id=torch.device("cuda", torch.cuda.current_device()))
    rank = dist.get_rank()
    # 断点1：安装自己的MoE Runner，必须在LLM构建Qwen专家层之前完成。
    install_backend(args.variant, args.execution_mode)
    options = engine_options(str(model), tp_size=2, dp_size=2, external=True)
    options.update(
        max_model_len=1024, max_num_batched_tokens=128, max_num_seqs=8,
        enable_chunked_prefill=True, enable_prefix_caching=False,
        enable_eplb=False, enable_dbo=False, disable_log_stats=True,
        kv_cache_memory_bytes=512 * 1024**2, gpu_memory_utilization=0.90,
        distributed_timeout_seconds=1800, cpu_distributed_timeout_seconds=1800,
        safetensors_load_strategy="prefetch", safetensors_prefetch_num_threads=2,
    )
    if args.execution_mode == "hybrid":
        options.update(enforce_eager=False, compilation_config=dict(
            mode=3, cudagraph_mode="FULL_AND_PIECEWISE",
            cudagraph_capture_sizes=[1, 4, 16, 128],
        ))
    print(f"[rank={rank}] 完整48层 | TP2 DP2 EP4 PP1 | {args.variant} | "
          f"{args.execution_mode} | backend={root}", flush=True)
    # 断点2：真实vLLM引擎初始化，F11跟入模型构建、权重加载、预热和Graph捕获。
    llm = LLM(**options)
    inventory = llm.collective_rpc(inspect_backend)
    sampling_params = SamplingParams(
        temperature=0, seed=13, max_tokens=args.max_tokens, ignore_eos=True,
    )
    if args.pause_before_generate:
        try:
            import debugpy
        except ImportError:
            debugpy = None
        if rank == 0 and debugpy is not None and debugpy.is_client_connected():
            print("初始化完成：可启用模型/MoE断点，再继续generate。", flush=True)
            debugpy.breakpoint()
        dist.barrier()
    # 断点3：请求由generate进入调度、模型前向和自己的MoE后端。
    outputs = llm.generate(args.prompts, sampling_params, use_tqdm=False)
    results = [dict(prompt=item.prompt, prompt_token_ids=item.prompt_token_ids,
                    token_ids=list(item.outputs[0].token_ids),
                    text=item.outputs[0].text) for item in outputs]
    if len(results) != len(args.prompts) or any(
        len(item["token_ids"]) != args.max_tokens for item in results
    ):
        raise AssertionError("生成请求数或Token数与配置不一致")
    (output / f"rank{rank}.json").write_text(json.dumps(dict(
        status="completed", rank=rank, variant=args.variant,
        execution_mode=args.execution_mode, backend_inventory=inventory,
        outputs=results, vllm_module=sys.modules["vllm"].__file__,
        backend_module=sys.modules["jkep.integration.simple_runner"].__file__,
    ), ensure_ascii=False, indent=2))
    print(json.dumps(dict(rank=rank, outputs=results), ensure_ascii=False), flush=True)
    torch.cuda.synchronize()
    dist.barrier()
    # 保留已验证的captured-NCCL测试退出边界，避免LLM析构进入未解决的关闭路径。
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
