"""vLLM 适配器：Router/权重/输入布局由框架提供，EP 只调用学习版前向。"""

import torch
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger

from jkep.integration.input_layout import gather_tp_rows
from jkep.integration.runner import JKEPRunner
from jkep.model.moe_simple import ep_forward_simple
from jkep.profiler.stages import Stages

logger = init_logger("vllm.jkep_simple")


class SimpleEPRunner(JKEPRunner):
    """复用已验证的框架适配；不选择通用、变长或 Peer EP 前向。"""

    # 默认 simple Kernel 的上限；长输入实验须同时替换前向并显式覆盖此值。
    simple_token_limit = 256

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = get_current_vllm_config()
        if (cfg.model_config.hf_text_config.model_type != "qwen3_moe"
                or self.transport != "nccl"
                or self._shared_experts is not None or self.return_dtype is not None
                or self.owner_fixed != "auto"):
            raise ValueError("simple integration requires Qwen3 MoE, NCCL, auto BF16 return and fixed capacity")
        scheduler = cfg.scheduler_config
        if not scheduler.enable_chunked_prefill or not 1 <= scheduler.max_num_batched_tokens <= self.simple_token_limit:
            raise ValueError(
                "simple integration needs chunked prefill and "
                f"max_num_batched_tokens<={self.simple_token_limit}"
            )
        self._simple_logged = False

    def forward_ep(
        self, hidden_states: torch.Tensor, *, router_logits: torch.Tensor | None = None,
        stages: Stages | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """框架 [N_framework,H] -> 本来源 [N,H] -> simple EP -> 框架原行布局。

        EP/TP/DP 组和连续 BF16 专家权重均由 vLLM 持有；本层不创建通信组。
        TP复制输入先唯一分配来源行；SP分片输入直接使用；必要时仅重组TP行。
        C=max(1,max(各来源N))，由一致的Host调度元数据得到，空来源仍参与两次A2A。
        """
        stages = stages or Stages()
        local, routing = self.route_tokens(hidden_states, stages, router_logits)
        framework_rows = hidden_states.shape[0]
        sizes = self._ep_local_sizes(framework_rows)
        capacity = max(1, max(sizes))
        if capacity > self.simple_token_limit:
            raise ValueError(
                f"simple EP source rows={sizes} exceed fixed capacity limit {self.simple_token_limit}"
            )
        up, down = self.routed_experts.w13_weight, self.routed_experts.w2_weight
        self._check_layout(local, routing.expert_ids, routing.routing_weights, up, down)
        if not self._simple_logged:
            logger.info(
                "SIMPLE_EP_ACTIVE layer=%s EP_rank=%s/%s TP=%s DP_rank=%s core=jkep.model.moe_simple.ep_forward_simple",
                self.layer_name, self.topology.ep_rank, self.topology.ep_size, self.tp_size, self.dp_rank,
            )
            self._simple_logged = True

        # 在这里或 moe_simple.py 首行设断点：实际整模型 prefill/decode 都走同一条链路。
        result = ep_forward_simple(
            local, routing.expert_ids, routing.routing_weights, up, down, self.ep_group, capacity
        )
        if not self.input_is_dp_local:
            with stages.stage("TP_REASSEMBLE"):
                result = gather_tp_rows(result, framework_rows, self.tp_group)
        return result, dict(
            core="ep_forward_simple", transport="nccl", deduplicated=True, fixed_a2a=True,
            fixed_rows_per_rank=capacity, source_rows=sizes, tokens=framework_rows,
            ep_rank=self.topology.ep_rank, ep_size=self.topology.ep_size,
            tp_rank=self.tp_rank, tp_size=self.tp_size, dp_rank=self.dp_rank,
        )
