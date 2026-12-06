# Prefill中的MoE分段CUDA Graph实验

验证目标：在`torch.compile`开启的同一条MoE计算通信链路上，对比Graph关闭和`PIECEWISE`开启。当前两卡可行性验证已通过，结果见[报告](../../reports/prefill-piecewise-20261203/REPORT.md)。

后续完整48层Qwen3-30B-A3B的原版/简化版对照已完成，两边均为compile＋PIECEWISE，
见[四卡Prefill对照报告](../../reports/original-simple-prefill-20261203/REPORT.md)。
同进程单层Graph延迟差约−0.38%～+0.09%；整模型末轮出现显著跨块变化，未据此认定稳定提速。

这是实验适配入口，尚未合入默认生产Runner。`run.py`把本课`jkep`复制到结果目录，只在该副本中放开编译/Graph配置检查；原库的默认配置与`ep_forward_simple`计算实现均保持原样。复制后的差异保存在`guard-only.patch`。

## 适配点

`worker.py::PiecewiseProbeRunner.forward`使用vLLM已有的`torch.ops.vllm.moe_forward`，复用它的FakeTensor实现。编译器把MoE保留为一个自定义算子节点；实际执行仍是：

```text
torch.compile后的Qwen模型
→ vllm.moe_forward
→ PiecewiseProbeRunner._forward_impl
→ SimpleEPRunner.forward / forward_ep
→ ep_forward_simple
→ Dispatch → NCCL A2A → Expert → NCCL A2A → Combine
```

vLLM以Attention等算子作为分段边界，MoE及其相邻算子被捕获进分段Graph。**不能把`vllm::moe_forward`加入`splitting_ops`来实现这个目标**，这样反而会把MoE排除在捕获段之外。

MoE前向可以同时用于prefill/decode，Graph仍要求每个捕获桶的N、H、K、C、dtype、布局和存储地址稳定。路由ID、权重和激活内容可以更新；本链路的GPU端打包/排序/plan会随内容重新计算。当前使用固定容量A2A与256 Token调度预算，长prefill被分块后也能重复使用捕获桶。

两条对照都使用`CompilationMode.VLLM_COMPILE=3`和Inductor：

- `--mode compile`：`cudagraph_mode=NONE`。
- `--mode piecewise`：`cudagraph_mode=PIECEWISE`，捕获桶16/64/128/256。

## 模型与运行范围

由于四卡资源被其他任务占用，按用户确定的两卡范围验证：GPU6/7，TP1/DP2/EP2。从完整Qwen3-30B-A3B checkpoint复制前两层与原Embedding/Norm/LM Head；Tensor值保持不变，H=2048、F=768、E=128、Top-K=8、BF16。只把层数48改为2。这是实际vLLM执行链路与真实MoE权重的兼容性测试，不代表完整30B的性能或生成质量。

两卡执行期间存在其他任务，诊断延迟留在原始JSON中，不据此给出无干扰环境下的加速比。

## 复现

在服务器`/path/to/JK-EP`运行。先准备一次两层权重副本，输出目录必须不存在：

```bash
export PROBE_PYTHON=/path/to/vllm/.venv/bin/python
export PROBE_ROOT=results/prefill-piecewise-reproduce

"$PROBE_PYTHON" experiments/prefill_piecewise/make_layer_view.py \
  --model /path/to/models/Qwen3-30B-A3B \
  --layers 2 --output "$PROBE_ROOT/model-2layers"

"$PROBE_PYTHON" experiments/prefill_piecewise/run.py \
  --model "$PROBE_ROOT/model-2layers" --mode compile \
  --gpus 6,7 --tp 1 --dp 2 --gpu-memory-utilization 0.2 --kv-cache-mib 128 \
  --output "$PROBE_ROOT/ep2-tp1dp2-compile-v1"

"$PROBE_PYTHON" experiments/prefill_piecewise/run.py \
  --model "$PROBE_ROOT/model-2layers" --mode piecewise \
  --gpus 6,7 --tp 1 --dp 2 --gpu-memory-utilization 0.2 --kv-cache-mib 128 \
  --output "$PROBE_ROOT/ep2-tp1dp2-piecewise-v1"

"$PROBE_PYTHON" experiments/prefill_piecewise/compare.py \
  --root "$PROBE_ROOT" --output "$PROBE_ROOT/compiled-comparison.json"
```

显卡编号和显存配置按实际可用资源调整。本轮参数是共享服务器上的功能实验设置。完整48层模型需要足够显存，本轮没有完成其EP4的分段Graph运行验证。

## 回放与正确性证据

观察器记录每张CUDA Graph在捕获时经过的MoE层、实际输入形状，以及后续`CUDAGraph.replay()`次数。因此能判断某个prefill样本是否实际回放了包含MoE的段。完整词表logits按DP、请求前缀和生成步对应后比较；CPU复制只用于功能检查，计时样本期间关闭采集。

在`PiecewiseProbeRunner.forward_ep`设断点可以观察捕获时的计算通信流程；稳定回放时可在`install_graph_observer.counted`观察Graph调用。Graph回放直接提交GPU工作，Python前向断点不会每步触发。

实验在所有Rank提交结果后直接退出，保留已有的captured NCCL销毁问题边界；不把该退出方式写成正常销毁已适配。

## 长输入与分块流水线

长输入实验显式选择 `--variant fused/pipeline`，再设置调度预算、模型长度、捕获桶与
Chunk。默认仍是256预算；默认简化Kernel不直接接受长输入。实验子类只在替换为
长输入后端时覆盖适配层的容量检查，没有放开原Kernel或默认启动器的限制。

以下需要4张空闲GPU，真实BF16完整模型需要足够的权重、KV和Graph显存：

```bash
python experiments/prefill_piecewise/run.py \
  --model /path/to/Qwen3-30B-A3B --backend simple --variant pipeline \
  --mode piecewise --gpus 0,1,2,3 --tp 2 --dp 2 \
  --max-batched-tokens 16384 --max-model-len 17408 \
  --capture-sizes 128 4096 8192 16384 \
  --chunk-size 2048 --pipeline-budget-mib 4096 \
  --kv-cache-mib 1024 --gpu-memory-utilization 0.95 \
  --warmup 1 --repeats 1 --check-only \
  --cases prefill_b1_s8192 prefill_b1_s16384 prefill_b1_s16385 \
  --output results/new-long-pipeline
```

`--variant fused` 使用相同的长输入计算Kernel和融合元数据，但整批执行，作为流水线
正确性对照。另起进程用相同模型、配置、请求运行，输出目录必须不同。
`--check-only` 采集完整词表logits与实际MoE Graph回放，不生成性能样本。
启动器在导入 PyTorch 前为子进程设置 `TORCHINDUCTOR_DETERMINISTIC=1`，并在
`command.json` 中记录。整批与流水线都要用新目录重新编译，不能只重跑一侧再对比旧缓存。
这是为了避免冷编译按耗时挑选不同的浮点归约实现；不是关闭流水线或增加流同步。
完整 48 层的修复验证和单核复现见[冷编译对照报告](../../reports/pipeline-cold-compile/REPORT.md)。

```bash
python experiments/prefill_piecewise/check_long_results.py \
  --whole results/new-long-fused --pipeline results/new-long-pipeline \
  --atol 0 --rtol 0 --output results/new-long-comparison.json
```

调度预算是每个DP副本的框架Token预算；TP2时，本来源行数通常为其一半。
16384框架行对应每来源8192行，Chunk2048对应4轮；8192框架行对应2轮。
Graph桶可能补齐输入：例如8193个Token可以进入16384桶，具体应查看每个用例的
`functional_moe_graphs[].pipeline_layers`，其中保存来源行数、Chunk与实际捕获轮数。
长请求跨多个调度轮时，尾部使用小桶并在Chunk内补零，所有Rank保持同一通信顺序。

CLI不接受原版或base/FP8后端直接使用大于256的预算，避免只放宽检查却调用短批次Kernel。
独立引擎启动间的logits可能有数值差异，不能以“都运行结束”代替数值验收。
诊断时可给流水线加 `--verify-moe --check-only`，在同一个MoE边界内对完全相同的
输入/路由/权重执行流水线和整批，再在Graph内记录逐层最大绝对差与非相等元素数。
该模式增加通信、计算和显存，不能用于性能测试；每层指标表示最近一次调用，因此
应单独选择单轮Prefill用例，例如预算16384下的`prefill_b1_s16384`。
独立单层实验及真实vLLM证据分别保存在
[单层报告](../../reports/large-pipeline-20261203/REPORT.md)与
[长输入框架报告](../../reports/long-vllm-pipeline-20261203/REPORT.md)。

## 原版与简化版的相同编译边界

`run.py --backend original/simple` 选择 `JKEPRunner` 或 `SimpleEPRunner`。
两者都经相同的 vLLM opaque MoE 自定义算子进入，原版实际计算仍是
`deduplicated_moe.ep_forward`，简化版仍是 `moe_simple.ep_forward_simple`。
`--backend` 默认 simple；原版只接受 `--variant base`，实验功能通过 `--variant fused/fp8/...` 显式选择。独立workspace缓存已删除。

四卡真实 BF16 模型的单任务模板（先确认卡空闲）：

```bash
python experiments/prefill_piecewise/run.py \
  --model /path/to/Qwen3-30B-A3B --backend original --mode piecewise \
  --gpus 0,1,2,3 --tp 2 --dp 2 --warmup 2 --repeats 5 \
  --cases prefill_b1_s128 prefill_b1_s256 prefill_b1_s512 \
  --output results/new-original-prefill-piecewise
```

换为 `--backend simple` 并使用新输出目录可运行同配置简化版。
`compare_backends.py` 提供 original/simple/simple/original 的新进程比较；
它要求显式指定用户自己的 gpu-idle-monitor 占用管理器和恢复 profile，
核实所属后暂停，测试结束/异常时恢复原程序。不能拿它清理其他用户的进程。
`analyze_backends.py` 离线验证 48 层后端、Inductor/PIECEWISE、真实 MoE 回放，
保留每块中位数与最慢 Rank 样本，并对同前缀完整词表 logits 做对照。

机制背景：[vLLM CUDA Graph设计](https://docs.vllm.ai/en/stable/design/cuda_graphs/)与[torch.compile集成](https://docs.vllm.ai/en/stable/design/torch_compile/)。实际行为以本轮vLLM 0.32.0源码和回放记录为准。

## 纯Decode FULL Graph专项入口

`--mode hybrid --decode-batches ...`生成多请求普通自回归用例。Prefill保持compile+
PIECEWISE，Decode必须实际回放包含全部MoE层的FULL Graph。`--max-seqs`决定请求并发
上限，单独提高Token预算不会扩大Decode输入。例子需要4张空闲GPU和完整模型：

```bash
python experiments/prefill_piecewise/run.py \
  --model /path/to/Qwen3-30B-A3B --backend simple --variant pipeline \
  --mode hybrid --gpus 0,1,2,3 --tp 2 --dp 2 \
  --max-batched-tokens 4096 --max-model-len 64 --max-seqs 2048 \
  --decode-batches 32 128 512 2048 --decode-steps 12 \
  --capture-sizes 32 128 512 2048 4096 \
  --chunk-size 512 --pipeline-budget-mib 2048 \
  --kv-cache-mib 2048 --gpu-memory-utilization 0.9 \
  --warmup 1 --repeats 3 --output results/new-full-decode
```

每个请求Prompt为两个Token，生成12Token；无Prefill时每请求每步一行，TP2来源行数
通常是请求数的一半。不对称DP另作一例；补齐后的来源容量需看实际Graph元数据。
每次FULL回放的观察器记录Host批次、Graph ID、CUDA Event，排除has_prefill=True
的步骤。`samples[].decode_steps`保存每Rank的纯Decode模型前向时间；它不含输入准备、
采样和调度，不能称为端到端ITL或单MoE延迟。请求整体耗时仍保存在原sample中，包含
Prefill，不可冒充纯Decode耗时。

功能运行保留全部请求的输出Token，同时对每DP每用例固定前4个请求逐步保存完整词表
logits（包含Prefill首输出及各Decode步）。只观测这4个请求不改变其他请求的推理。
大批次的全部词表行没有全部落盘，报告必须明确此范围。默认非Decode实验仍收集全部行。
功能采集的CPU复制与CUDA同步在独立调用中，性能运行关闭logits采集；CUDA Event只在
请求完成的测量边界统一读取，不增加逐Decode步的全局同步。
