# 完整引擎调试

入口：[examples/debug_qwen3_30B_A3B_jkep.py](../../examples/debug_qwen3_30B_A3B_jkep.py)。
需要四张空闲 NVIDIA GPU、完整 Qwen3-30B-A3B 权重和兼容 vLLM。
从根目录直接启动，不能使用 torchrun：

```bash
python examples/debug_qwen3_30B_A3B_jkep.py --dry-run
python examples/debug_qwen3_30B_A3B_jkep.py \
  --model /path/to/Qwen3-30B-A3B --gpus 0,1,2,3 \
  --variant pipeline --execution-mode eager --pause-before-generate
```

`eager` 可逐行进入 Python；`hybrid` 使用 compile/Graph，回放不重新进入模型 Python 代码。
VS Code 配置在 [.vscode/launch.json](../../.vscode/launch.json)，模型路径和 GPU 由输入框提供。

调用链：

```text
LLM → generate → vLLM Qwen3 MoE self.experts
    → jkep.integration.debug_runtime.DebugEPRunner
    → jkep.integration.simple_runner.SimpleEPRunner
    → jkep.backends.executor.BackendExecutor
    → jkep.backends.pipeline.ChunkPipeline.forward
```

专家计算与通信边界在 `compute`、`launch_forward`、`finish_return`。
暂停一个 rank 会让其他 rank 等待 NCCL，调试超时由入口显式配置。
CPU 单步走过一行仅表示提交操作，GPU 完成状态需看 Event 或 Nsight。
vLLM 私有 API 版本约束与动态插件加载不代表任意版本兼容；默认不覆盖原生后端。
