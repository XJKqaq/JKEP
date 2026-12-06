# vLLM 原生 MoE 与 JKEP：CUDA Graph 对照

本基准在同一套 vLLM 中比较两个真实后端。原生侧保留 vLLM 的 `MoERunner`、`TritonExperts` 和 `AgRsAll2AllManager`；自定义侧使用 `SimpleEPRunner` 与 `experiments.workspace_reuse.core.ep_forward`，保留元数据融合，关闭量化和通信计算流水线。不修改已安装的 vLLM，不把原生 AG/RS 称作 DeepEP，也不把 AG/RS 移植为本项目的 EP 算法。

前置条件：四张能装下完整 BF16 Qwen3-30B-A3B 权重及 Graph 的 NVIDIA GPU，已有匹配的 vLLM 0.32.0、PyTorch、Triton、NCCL 环境。本次实际验证设备为 RTX 4090。

从 `jkep/` 启动，每个后端必须使用独立进程和新输出目录：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 CUDA_DEVICE_ORDER=PCI_BUS_ID \
PYTHONPATH=. OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo \
python -m torch.distributed.run --standalone --nproc-per-node=4 --max-restarts=0 \
  benchmarks/compare_native_graph.py --implementation native \
  --model /path/to/Qwen3-30B-A3B --output results/native-graph-new \
  --batches 1 2 4 8 16 32 64 --prompt-length 2 \
  --warmup 2 --repeats 5 --steps 32 --max-num-seqs 64 \
  --capture-sizes 1 2 4 8 16 32 64 --kv-cache-mib 1024
```

自定义侧将 `--implementation native` 改为 `custom`，使用另一个新输出目录。拓扑固定 Attention TP2、DP2，MoE EP4；每卡持有 32 个完整 Routed Experts。框架管理的专家权重为 `[32,1536,2048]` 和 `[32,2048,768]` BF16。自定义路径使用按目标 Rank 去重的固定容量消息与两次 `all_to_all_single()`，不是 chunk 流水线；原生侧使用 vLLM 已有 AG/RS 语义。

`--batches` 单位为每个 DP 副本的并发请求数。扫描固定输入长度和输出长度，仅改变 batch；来源 Token 数、接收专家分支数、全局请求数不是同一个量。prompt 使用固定种子的字面 Token ID，两后端相同，两个 DP 副本不同。

两边均 `FULL_DECODE_ONLY`、CompilationMode.NONE，prefill 为 eager。每次请求生成 32 Token，检查实际发生 31 次完整 Graph 回放；捕获图规模覆盖七个 batch。关闭量化、前缀缓存、DBO/EPLB 和共享专家旁路。KV 预算、调度预算、模型、输入、采样、Graph 桶及 TP/DP/EP 完全相同。报告检查了实际运行类、权重 dtype、所有 48 个 MoE 层与回放次数。

计时为完整请求 enqueue→completion 的墙钟时间，在测量边界 drain CUDA；跨 Rank 取 MAX。另用引擎单调时间戳报告 decode 每步延迟。加载、JIT/capture、输入生成、预热、边界 collective 与结果写出不计入。图回放中的 kernel、通信、调度与采样计入相应区间。生成吞吐以两个 DP 副本的唯一输出 Token 计数，不能把 TP 复制当作额外请求。

至少采用原生→自定义→自定义→原生的四进程顺序，完整保留每个规模结果；筛选最大收益后另起新进程、增加预热和重复次数复测。不同日期/硬件数据不能混成一个单元格。完整生成 Token 不同的场景不能宣称推理结果完全相同或性能差异仅来自通信。

独立数值验证使用 `checks/check_native_graph_logits.py`，参数为 `--implementation native|custom --model ... --output ... --kv-cache-mib 1024`，同样通过四进程 torchrun 启动。只比较相同前缀的完整 151936 词表 logits；功能模式的 CPU 拷贝不进入计时任务。浮点相近不等于任务质量已验收。

捕获 NCCL 后沿用原实验 harness 的“所有 Rank 落盘、同步、直接退出”边界，不代表正常引擎/进程组销毁已解决。GPU 失败由 torchrun 结束同任务 worker；外层运行驱动设置超时，不终止其他用户进程。

本次报告与全量结果见 `reports/native-vs-jkep-graph-20261205/`。本轮不修改简历。
