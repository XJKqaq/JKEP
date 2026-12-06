# R4 局部 benchmark 与 Nsight 入门

这里只比较两组未融合操作与融合Kernel，不测完整MoE，不包含排序、GEMM或NCCL。
全部只用一张GPU；`--ep-size 4`表示模拟EP4接收缓冲布局，不会启动四卡。

## 1. 跑正常benchmark

在gpu-server上，从jkep目录执行；卡号先用nvidia-smi确认空闲：

```bash
cd /path/to/JK-EP
PY=/path/to/vllm/.venv/bin/python
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. OMP_NUM_THREADS=1 "$PY" -m \
  experiments.prefill_piecewise.benchmark_r4 \
  --output results/my-r4-benchmark.json
```

默认N16/64/128/256、H2048、Top8，uniform/hot两种接收布局。每次图回放展开16次操作组，
80次计时取CUDA Event中位数，并保留p10/p90和原始样本，未融合/融合交替执行。
这里只计Graph replay，不计首次JIT、capture、预热、输入生成或正确性检查。
输出必须是新路径，避免误读旧结果。

- `ids_unfused`：展平/转换、比较/取余/选择以及连续ID副本。
- `ids_fused`：一个`local_ids_kernel`同时产生本地ID和连续全局ID。
- `gather_unfused`：Token gather、路由权重index_select、arange和逆索引写入。
- `gather_fused`：一个`gather_metadata_kernel`同时写Token、权重和position。

两边使用相同stride输入、origin和padding边界，比较有效输出的值、shape、dtype和device。
临时分配在capture时执行；回放时两边都使用各自捕获地址，不能将Python分配省时算入收益。

## 2. 采Nsight Systems

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. OMP_NUM_THREADS=1 \
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --cuda-graph-trace=node --output results/my-r4-nsys \
  "$PY" -m experiments.prefill_piecewise.benchmark_r4 \
  --tokens 128 --routing uniform --profile systems --unroll 1 \
  --output results/my-r4-nsys.json
```

脚本预热并捕获后才调用cudaProfilerStart，因此报告没有首次编译等干扰。
`--unroll 1`方便学习：每次replay是一组操作；每个NVTX范围运行3次replay。

在本机Nsight Systems GUI里打开 `.nsys-rep`（可以直接从服务器复制）：

1. 展开进程下的 **NVTX** 和 **CUDA HW / Kernels** 行。
2. 搜索 `R4_ids_unfused`、`R4_ids_fused`，分别放大，数一次replay内的Kernel条。
3. 再比较 `R4_gather_unfused`、`R4_gather_fused`。
4. 点Kernel查看名字、持续时间、grid/block等。多个短条变为一个条即融合效果。
5. 速度结论看无profiler的benchmark；不要拿一次profile的总时长替代稳态统计。

系统记录的NVTX范围里包含三次replay和等待完成，CPU范围长短不等于单个Kernel GPU耗时。

命令行查看：

```bash
nsys stats --report cuda_gpu_kern_sum,nvtx_kern_sum results/my-r4-nsys.nsys-rep
nsys export --type sqlite --output results/my-r4-nsys.sqlite results/my-r4-nsys.nsys-rep
```

## 3. 采Nsight Compute

Compute用于看Kernel内部指标：DRAM/L2吞吐、occupancy、warp stall等。
使用支持SM89的版本；该服务器默认/usr/bin/ncu为旧版本，改用下面路径：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. OMP_NUM_THREADS=1 \
/opt/nvidia/nsight-compute/2024.1.1/ncu \
  --profile-from-start off --set basic --launch-count 14 \
  --export results/my-r4-ncu \
  "$PY" -m experiments.prefill_piecewise.benchmark_r4 \
  --tokens 128 --routing uniform --profile compute --unroll 1 \
  --output results/my-r4-ncu.json
```

`compute`模式在预热后单独发射这两组操作，便于收集计数器，不测其eager性能。
结果成功时用Nsight Compute GUI打开 `.ncu-rep`，先看Launch Statistics、
Speed Of Light和Memory Workload Analysis。一次采集为了多个计数器可能重放Kernel，
其总运行时间不应与正常benchmark直接比较。

**当前服务器实际运行返回ERR_NVGPUCTRPERM。** 普通账号无硬件计数器权限，
没有生成有效Compute指标。需要管理员按服务器策略授权后再运行；本轮未修改驱动权限。
Systems已经成功采集，可以先用它学习时间线和Kernel次数。

[本轮报告](../../reports/r4-profile-20261203/REPORT.md)记录两组局部结果和成功的Systems文件。
