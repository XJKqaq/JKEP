"""逐层诊断：同一个不透明MoE边界、相同输入，Graph内执行两条计算链。

只用于正确性：两次EP通信与GPU差异归约均捕获进Graph，不能测正常后端性能。
每层指标[最大绝对差，非相等元素数，reference最大绝对值]为CUDA float64 [3]；
当前轮覆盖上一轮，CPU仅在请求完成后的observer读取，热路径没有CPU读回。
"""


class MoEComparison:
    def __init__(self, executor):
        self.executor = executor
        self.layer_name = None
        self.metrics = {}

    def forward(self, x, ids, weights, up, down, group, capacity):
        import torch
        from experiments.workspace_reuse.core import ep_forward

        assert self.layer_name is not None
        if self.layer_name not in self.metrics:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("MoE comparison metrics must be allocated in profile before capture")
            self.metrics[self.layer_name] = torch.zeros(3, device=x.device, dtype=torch.float64)
        output = self.executor.forward(x, ids, weights, up, down, group, capacity)
        reference = ep_forward(x, ids, weights, up, down, group, capacity)
        metrics = self.metrics[self.layer_name]
        if output.numel():
            metrics[0].copy_((output.float() - reference.float()).abs().max())
            metrics[1].copy_(torch.count_nonzero(output != reference))
            metrics[2].copy_(reference.float().abs().max())
        else:
            metrics.zero_()
        return output

    def describe(self):
        return {name: value.detach().cpu().tolist() for name, value in self.metrics.items()}
