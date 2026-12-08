# 长 Prefill

区分两个输入规模：合成单层的 `--tokens` 是每个 EP 来源 rank 的行数；
完整模型的请求长度、调度器 Token budget 和 TP 分工后的来源行数并不相同。

## 合成单层

两张空闲 NVIDIA GPU，BF16、H2048/F768/E128/Top8，每 rank 8192 行：

```bash
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 \
  benchmarks/benchmark_pipeline.py --tokens 8192 --chunks 2048 \
  --warmup 5 --repeats 40 --output results/pipeline-8192.json
```

只比较当前功能实现的 whole、相同 chunk 串行和最终双 slot pipeline。
没有历史方案动态加载开关。记录 CUDA Event 每次回放最慢 rank 耗时、完整配置和源码摘要。
三种实现的输出检查是内部一致性检查，不是独立 Reference 验收。
`--tokens 16384 --chunks 4096` 可用于更长输入；显存和性能需重新测量。
Nsight 命令见 [流水线指南](pipeline.md)。

## vLLM Prefill

四张空闲 GPU、真实 Qwen3-30B-A3B 权重、已验证版本的 vLLM：

```bash
python experiments/prefill_piecewise/run.py \
  --model /path/to/Qwen3-30B-A3B --output results/prefill-8192 \
  --backend simple --variant pipeline --mode piecewise \
  --gpus 0,1,2,3 --tp 2 --dp 2 \
  --max-batched-tokens 8192 --max-model-len 9216 \
  --capture-sizes 128 8192 --chunk-size 2048 --pipeline-budget-mib 4096 \
  --kv-cache-mib 1024 --warmup 2 --repeats 8 --cases prefill_b1_s8192
```

此实验在新的 `results/` 子目录准备源码，再由 torchrun 启动 worker。
Prefill 使用 compile/PIECEWISE，hybrid 模式同时使用 decode FULL Graph。
它与单主进程 TP4/DP1 的 `examples/debug_qwen3_30B_A3B_jkep.py` 是不同拓扑的入口。
加 `--prepare-only` 可仅生成启动配置与源码，不加载模型；输出目录必须不存在。

合成单层不包含 Attention、KV cache、调度器或完整模型；其结果不能写作引擎端到端收益。
当前发行版不包含旧对照实现、PyTorch Reference 或历史性能原始大文件。
