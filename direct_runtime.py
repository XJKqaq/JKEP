"""真实引擎学习适配：只安装自定义Runner，不包含模型加载或请求循环。"""


def register():
    """vLLM general plugin：在mp worker构建模型之前安装本包的MoE Runner。"""
    import os

    if os.environ.get("VLLM_PLUGINS") == "jkep_debug":
        install_backend(os.environ.get("JKEP_DEBUG_VARIANT", "base"),
                        os.environ.get("JKEP_DEBUG_MODE", "hybrid"))


def install_backend(variant="base", mode="hybrid", chunk=16):
    import jkep.integration.simple_runner as simple_module
    from jkep.integration.plugin import install_runner
    from jkep.integration.simple_runner import SimpleEPRunner

    executor = None
    if variant != "base":
        from experiments.workspace_reuse.executor import BackendExecutor

        executor = BackendExecutor(
            variant, chunk=chunk, pipeline_budget_bytes=4096 * 1024**2,
            max_pipelines=128,
        )
        simple_module.ep_forward_simple = executor.forward

    class DebugEPRunner(SimpleEPRunner):
        """保留vLLM的MoE custom op边界，让compile和CUDA Graph使用原EP计算。"""

        def _check_layout(self, local, ids, weights, up, down):
            super()._check_layout(local, ids, weights, up, down)
            if executor is not None:
                executor.prepare_weights(self, up, down)

        def forward(
            self, hidden_states, router_logits, input_ids=None,
            shared_experts_input=None,
        ):
            if mode == "eager":
                return super().forward(
                    hidden_states, router_logits, input_ids, shared_experts_input
                )
            return self._forward_entry(
                hidden_states, router_logits, shared_experts_input, input_ids,
                self._encode_layer_name(), 0,
            )

        def _forward_impl(
            self, hidden_states, router_logits, shared_experts_input=None,
            input_ids=None,
        ):
            return SimpleEPRunner.forward(
                self, hidden_states, router_logits, input_ids, shared_experts_input
            )

        def forward_ep(self, hidden_states, **kwargs):
            if variant == "pipeline":
                executor.set_source_rows(
                    self._ep_local_sizes(hidden_states.shape[0])
                )
            return super().forward_ep(hidden_states, **kwargs)

    # 断点A：F11进入plugin.install_runner，看工厂如何收到runner_cls。
    install_runner(DebugEPRunner)


def inspect_backend(worker):
    """在框架worker上检查每个专家层确实由自己的Runner执行。"""
    from jkep.integration.simple_runner import SimpleEPRunner

    layers = [
        dict(name=name, runner=type(module).__name__,
             ep_rank=module.topology.ep_rank, ep_size=module.topology.ep_size)
        for name, module in worker.model_runner.model.named_modules()
        if isinstance(module, SimpleEPRunner)
    ]
    expected = worker.model_runner.model_config.hf_text_config.num_hidden_layers
    if len(layers) != expected:
        raise AssertionError(f"自研MoE层数={len(layers)}，预期={expected}")
    import os
    import sys

    return dict(expected_layers=expected, layers=layers, worker_pid=os.getpid(),
                worker_ppid=os.getppid(),
                backend_module=sys.modules["jkep.integration.simple_runner"].__file__)
