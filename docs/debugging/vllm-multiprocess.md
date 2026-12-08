# 主进程与 Worker

真实模型入口是一个 Python 主进程。它构造 `LLM(...)`，vLLM 内部创建四个 GPU worker。
主进程组织请求，worker 各使用一张 GPU 执行模型；不是预先启动四个独立引擎。
Attention TP4 / DP1，MoE EP4，每张卡持有完整本地专家。

插件 entry point 是 `jkep.integration.debug_runtime:register`；安装当前项目后，
vLLM worker 可通过 `jkep_debug` 加载。模块已归入库内，不依赖根目录副本或手写 dist-info。

启动方式见 [完整引擎调试](vllm-engine.md)。
模拟单层使用 torchrun 的多个工作进程，属于另一种启动方式：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 examples/debug_moe_pipeline.py
```

torchrun 设置 RANK、LOCAL_RANK、WORLD_SIZE；每个进程分别执行示例的 `main()`，
选择 GPU 并初始化 NCCL group。CUDA Stream 和双 slot 都是每个进程本地的 GPU 资源。
