"""Compare native vLLM Triton/AG-RS with BF16 JK-EP NCCL under FULL decode graphs.

Reuse the existing full-model timing harness. All changes live in these fresh
benchmark workers: native retains MoERunner; custom retains SimpleEPRunner and
selects the synchronous fused-metadata forward. Neither enables FP8/pipeline.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks import compare_vllm_moe as bench


def workloads(dp_rank, vocab_size, steps, batches, prompt_length):
    """Same literal [batch,prompt_length] inputs across jobs, distinct per DP."""
    if dp_rank not in (0, 1) or min(steps, prompt_length, *batches) < 1:
        raise ValueError('positive sizes and DP=0/1 required')
    result = []
    for batch in batches:
        prompts = []
        for i in range(batch):
            rng = random.Random(731 + 1009 * dp_rank + 97 * i)
            prompts.append(dict(prompt_token_ids=[rng.randrange(100, min(vocab_size, 30100))
                                                for _ in range(prompt_length)]))
        result.append(dict(name=f'decode_b{batch}_s{prompt_length}', batch_size=batch,
                           seq_len=prompt_length, steps=steps, prompts=prompts))
    return result


def inspect_worker(worker, requested, expected_layers, mode):
    """Fail on an unexpected runner, expert implementation, dtype or absent graphs."""
    import torch
    from vllm.distributed import get_ep_group, get_dp_group, get_tp_group
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from jkep.integration.runner import JKEPRunner
    from jkep.integration.simple_runner import SimpleEPRunner
    runner = worker.model_runner
    selected = os.environ['NATIVE_GRAPH_BENCH_BACKEND']
    inventory = []
    for name, m in runner.model.named_modules():
        if not isinstance(m, MoERunner):
            continue
        expected = MoERunner if selected == 'native' else SimpleEPRunner
        if type(m) is not expected:
            raise RuntimeError(f'wrong MoE runner: {name}: {type(m)} expected {expected}')
        up, down = m.routed_experts.w13_weight, m.routed_experts.w2_weight
        if up.dtype != torch.bfloat16 or down.dtype != torch.bfloat16:
            raise RuntimeError('FP8/quantized weights unexpectedly enabled')
        row = dict(name=name, runner=type(m).__name__, w13_shape=list(up.shape),
                   w2_shape=list(down.shape), weight_dtype=str(up.dtype))
        if selected == 'native':
            kernel = m._quant_method.moe_kernel
            row.update(prepare_finalize=type(kernel.prepare_finalize).__name__,
                       experts=type(kernel.fused_experts).__name__)
            if row['experts'] != 'TritonExperts':
                raise RuntimeError(f'expected actual native Triton experts: {row}')
            if row['prepare_finalize'] != 'MoEPrepareAndFinalizeNaiveDPEPModular':
                raise RuntimeError(f'unexpected native prepare/finalize: {row}')
        else:
            if m.transport != 'nccl' or m.owner_fixed != 'auto':
                raise RuntimeError('custom transport policy differs')
            import jkep.integration.simple_runner as sm
            row.update(core=f'{sm.ep_forward_simple.__module__}.{sm.ep_forward_simple.__name__}',
                       quantization=False, communication_compute_pipeline=False)
            if sm.ep_forward_simple.__module__ != 'experiments.workspace_reuse.core':
                raise RuntimeError('fused BF16 core not selected')
        inventory.append(row)
    if len(inventory) != expected_layers:
        raise RuntimeError(f'expected {expected_layers} MoE layers; got {len(inventory)}')
    ep, tp, dp = get_ep_group(), get_tp_group(), get_dp_group()
    if (tp.world_size, dp.world_size, ep.world_size) != (2, 2, 4):
        raise RuntimeError('requires TP2/DP2/EP4')
    manager = ep.device_communicator.all2all_manager
    if type(manager).__name__ != 'AgRsAll2AllManager':
        raise RuntimeError(f'wrong framework manager: {type(manager)}')
    graph_manager = runner.cudagraph_manager
    graphs = list(graph_manager.graphs) if graph_manager is not None else []
    if not graphs or mode != 'graph':
        raise RuntimeError('actual captured FULL decode graphs required')
    runner._jkep_benchmark_replays = 0
    original = graph_manager.run_fullgraph
    def counted(*args, **kwargs):
        runner._jkep_benchmark_replays += 1
        return original(*args, **kwargs)
    graph_manager.run_fullgraph = counted
    return dict(selected_backend=selected, inventory=inventory,
                model_runner=f'{type(runner).__module__}.{type(runner).__name__}',
                framework_manager=type(manager).__name__, tp=2, dp=2, ep=4,
                actual_moe_transport='AG-RS' if selected == 'native' else 'NCCL all_to_all_single',
                quantization=False, communication_compute_pipeline=False,
                graph_descriptors=[repr(x) for x in graphs],
                captured_token_counts=sorted({x.num_tokens for x in graphs}))


def configure(selected):
    """Select only a worker-local adapter; never edit installed vLLM."""
    import jkep.integration.plugin as plugin
    if selected == 'native':
        plugin.install_runner = lambda runner_cls: None
    else:
        import jkep.integration.simple_runner as simple
        from experiments.workspace_reuse.core import ep_forward
        simple.ep_forward_simple = ep_forward
    bench.install_worker_probe = inspect_worker


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--implementation', choices=('native', 'custom'), required=True)
    p.add_argument('--batches', type=int, nargs='+', default=[1, 2, 4, 8, 16, 32, 64])
    p.add_argument('--prompt-length', type=int, default=2)
    a, remaining = p.parse_known_args()
    if len(set(a.batches)) != len(a.batches) or min(a.prompt_length, *a.batches) < 1:
        p.error('unique positive batches and positive prompt length required')
    os.environ['NATIVE_GRAPH_BENCH_BACKEND'] = a.implementation
    os.environ['TORCHINDUCTOR_DETERMINISTIC'] = '1'
    import torch
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    configure(a.implementation)
    bench.build_cases = lambda dp, vocab, steps: workloads(dp, vocab, steps, a.batches, a.prompt_length)
    old_json = bench.atomic_json
    def labeled_json(path, value):
        value.update(comparison_backend=a.implementation, quantization=False,
                     communication_compute_pipeline=False,
                     native_baseline='vLLM Triton + AllGather/ReduceScatter',
                     benchmark_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     experimental_source_sha256={str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                         for f in (ROOT/'experiments/workspace_reuse').glob('*.py')})
        old_json(path, value)
    bench.atomic_json = labeled_json
    bench.main(['--backend', 'simple', '--mode', 'graph', *remaining])


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
