# VS Code 断点

仓库提供 [.vscode/launch.json](../../.vscode/launch.json)，包含模拟流水线、FP8 和完整模型入口。
解释器应选择已配置 PyTorch/Triton（完整引擎还需 vLLM）的环境。

模拟流水线推荐断点：

- `examples/debug_moe_pipeline.py`：创建 ChunkPipeline、定义 forward、Graph replay。
- `jkep/backends/pipeline.py`：launch_forward、compute、finish_return。
- `jkep/backends/core.py`：pack、compute、combine。

完整引擎入口见 [vllm-engine.md](vllm-engine.md)。CPU 断点无法单步执行 GPU Triton 指令；
Graph replay 不重新进入原 Python 前向。单 rank 长时间暂停可能触发其他 rank 的通信超时。

需要自动批量设置时，可安装 [本地断点扩展](../../tools/vscode_moe_breakpoints/README.md)。
机器相关的绝对路径、行号与断点清单由使用者本地维护，不放入发行包。
