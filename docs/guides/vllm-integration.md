# vLLM 集成

已验证的引擎环境为 vLLM 0.32.0。插件依赖框架私有接口，安装包的版本门禁并不表示
所有满足依赖范围的版本都经过完整模型验收。环境和模型路径应由使用者明确配置。

## 插件

- `jkep`：完整 MoE Runner，支持选择通信实现。
- `jkep_simple`：短输入固定容量 NCCL Runner。
- `jkep_debug`：真实模型示例使用的 Runner，可选择 base、pipeline、fp8。

entry point 均在 `pyproject.toml` 中声明。没有独立验证插件或手工 dist-info 目录。
插件模块导入时不初始化进程组、不加载模型。安装后通过指定 VLLM_PLUGINS 显式启用。

## 真实请求

单主进程、四卡 TP4/DP1/EP4 示例：

```bash
python examples/debug_qwen3_30B_A3B_jkep.py \
  --model /path/to/Qwen3-30B-A3B --gpus 0,1,2,3 \
  --variant pipeline --execution-mode hybrid
```

使用 `eager` 可以进入 Python 调试，使用 `hybrid` 观察框架 compile 和 Graph 路径。
详细调用链见 [引擎调试](../debugging/vllm-engine.md)。

## OpenAI 兼容服务

需要真实模型和 TP2/DP2 对应的四张空闲卡：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python examples/serve_simple.py \
  --model /path/to/Qwen3-30B-A3B --host 127.0.0.1 --port 18138
```

`serve_simple.py` 使用短输入固定容量路径，Token budget 不超过 256；更长请求由
调度器分块处理。`--dry-run` 可只查看引擎命令与环境，不导入 vLLM 或加载模型。
可选 decode Graph 桶通过 `--cudagraph-capture-sizes` 提供。

独立长输入扩展通过 [Prefill 实验入口](large-prefill.md) 显式选择，不能将服务入口的
短输入边界等同于扩展后端的全部能力。Attention TP 与 MoE EP 是不同的权重/数据划分。
