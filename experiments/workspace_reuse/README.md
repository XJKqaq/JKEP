# MoE 后端实验：融合、量化与 Graph

2026-12-03：按用户要求删除 R1 独立 workspace 复用优化。目录名保留以维持已验证的
量化模块导入路径；当前没有 `WorkspaceCache`、纯 workspace 变体或 `--workspace` 开关。
R2独立Graph管理器与R3额外容量/Tile策略也已删除。Graph捕获、容量桶和生命周期交由vLLM管理，Tile直接沿用既有策略。
历史报告与源码快照保留在 reports 中，不作为当前启动命令。

默认 `--variant base` 直接执行 `ep_forward_simple`。其他功能显式选择：

- `fused`：融合本地ID与Token/权重/逆索引搬运。
- `fp8`：E4M3FN 权重存储，读取时解量化为BF16，FP32累加。
- `fp8_reference`：同一量化权重显式解量化的BF16对照。
- `pipeline`：固定Chunk、双slot、Stream/Event流水线，仍属实验路径。

后续大输入实验已扩展实验core的N范围：大N分块打包、4090长Tile资源适配，
并增加同Chunk串行对照。EP2、N8192/Chunk2048的合成单层Graph独立复测约降低15.9%延迟；
适用范围和退化配置见[大输入报告](../../reports/large-pipeline-20261203/REPORT.md)。
默认vLLM预算与基线短批次学习入口仍保持原范围；[实验复现](../prefill_piecewise/LARGE_PIPELINE.md)。

Prefill使用torch.compile＋PIECEWISE，decode使用FULL回放，组合配置为FULL_AND_PIECEWISE。
不以eager优化为本轮目标。

## 缓冲生命周期

`core.ep_forward` 每次前向创建临时缓冲，返回独立输出；不保留跨调用、跨层或跨图
scratch缓存。捕获后的地址由PyTorch CUDA Graph内存池管理。
`FixedMoEBuffers` 只是固定布局与Kernel编排的内部实现。

`pipeline.py` 只持有流水线所需的双slot。`resources.py` 的 `PipelinePool` 仅按配置
持有这些流水线并约束预算，不提供Graph版本键、pin/seal、淘汰或独立关闭流程。
预算不代表引擎总显存上限。

## 运行

从jkep目录启动，按实际空闲GPU调整卡号：

```bash
python experiments/prefill_piecewise/run.py \
  --model /path/to/Qwen3-MoE --mode hybrid --variant fused \
  --gpus 0,1,2,3 --tp 2 --dp 2 --check-only \
  --output results/new-fused-check
```

量化用 `--variant fp8`，可搭配 `--fp8-experts` 或 `--save-fp8-experts`，不需要额外开关。
完整说明见[量化适配](QUANTIZATION.md)。原版 `--backend original` 仅接受 `--variant base`。
`--pipeline-budget-mib` / `--max-pipelines` 只配置流水线对象的预算和数量。

## 检查与配对基准

```bash
CUDA_VISIBLE_DEVICES="" python -m unittest \
  experiments.prefill_piecewise.test_backend_options \
  experiments.workspace_reuse.test_quantization \
  experiments.workspace_reuse.test_pipeline_resources -v

CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=. OMP_NUM_THREADS=1 \
  torchrun --standalone --nproc-per-node=2 -m \
  experiments.workspace_reuse.check_quantized_ep --exact --output results/new-fp8-check

python experiments/workspace_reuse/run_comparison.py \
  --model /path/to/Qwen3-MoE --gpus 0,1,2,3 --tp 2 --dp 2 \
  --candidate fused --output results/new-fused-abba --dry-run
```

配对基线：fused对base，fp8对fp8_reference，pipeline对同步fused。
所有性能任务保持compile/Graph模式，默认检测计算进程并拒绝在忙卡上启动。
移除复用不意味着得到新的性能提升；需另行测量。流水线收益还需Timeline。

删除前源码在[快照](../../reports/workspace-removal-20261203/source-before/experiments/workspace_reuse/)，
旧报告中引用的workspace测量仅作为历史证据。
