"""纯Decode FULL回放的GPU计时与Host批次证据，不增加逐步GPU同步。

InputBatch元数据由框架提供；每步记录实际请求数/Token数及padding后的Graph规模。
只为无Prefill、非padding的FULL模型前向记录CUDA Event，结果在请求结束后统一读取。
这里不含采样、调度或输入准备，不应称为端到端ITL或单MoE延迟。
"""

engine_step_id = None


def install(worker):
    import torch

    runner = worker.model_runner
    runner._decode_probe = dict(active=False, events=[], batches=[], current=None)
    record = runner.step_timing.record_batch

    def record_batch(batch, is_full):
        result = record(batch, is_full)
        state = runner._decode_probe
        if state["active"]:
            state["current"] = dict(
                num_reqs=batch.num_reqs, num_tokens=batch.num_tokens,
                padded_tokens=batch.num_tokens_after_padding,
                has_prefill=bool(batch.has_prefill), is_full=bool(is_full),
                scheduled_min=int(batch.num_scheduled_tokens.min()) if batch.num_reqs else 0,
                scheduled_max=int(batch.num_scheduled_tokens.max()) if batch.num_reqs else 0,
                engine_step_id=engine_step_id,
            )
            state["batches"].append(state["current"])
        return result

    runner.step_timing.record_batch = record_batch
    manager = runner.cudagraph_manager
    original = manager.run_fullgraph

    def full(desc):
        state = runner._decode_probe
        batch = state["current"]
        if not state["active"] or batch is None or batch["has_prefill"] or batch["num_reqs"] == 0:
            return original(desc)
        assert batch["is_full"] and batch["scheduled_min"] == batch["scheduled_max"] == 1
        graph = manager.graphs[desc]
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        result = original(desc)
        end.record()
        state["events"].append((start, end, dict(batch, graph_id=str(id(graph)), graph_tokens=desc.num_tokens)))
        return result

    manager.run_fullgraph = full
    return dict(scope="CUDA Event: FULL model forward only, no prefill/input preparation/sampling")


def arm(worker):
    worker.model_runner._decode_probe.update(active=True, events=[], batches=[], current=None)


def commit(worker):
    import torch

    state = worker.model_runner._decode_probe
    state["active"] = False
    torch.cuda.synchronize()  # Measurement boundary only, never per Decode step.
    records = [dict(metadata, model_forward_ms=start.elapsed_time(end))
               for start, end, metadata in state["events"]]
    result = dict(records=records, batches=state["batches"])
    state.update(events=[], batches=[], current=None)
    return result
