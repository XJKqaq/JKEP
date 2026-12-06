# MoE FP8 量化适配交接：给 6.2 Astra

**后续精简（2026-12-03）：** 新增R3容量/离线Tile表策略及其CLI已删除，直接沿用既有Tile选择。正文相关内容仅为历史记录。

**后续精简（2026-12-03）：** 独立GraphSlots管理器及专属检查已删除，依赖vLLM管理Graph。正文相关内容仅为历史交接记录，不是当前实现。

**后续接口调整（2026-12-03）：** R1独立workspace优化已删除。当前量化命令直接使用 `--variant fp8`，不再接受 `--workspace`；其余历史正文保留。当前接口见[实验说明](experiments/workspace_reuse/README.md)。

**后续验证（2026-12-03）：** 本文保留修复前的历史记录。RTX 4090 上的投影 exact 差异与 EP2 v3 高尺度失败已复现并修复；按 rank 的 EP2/EP4 回归和复现命令见[数值回归记录](reports/quantization-sm89-20261203/README.md)。不代表完成整模型量化质量或性能验证。

更新时间：2026-12-03，约 15:45（北京时间）。

这份文件供新会话直接接手，不需要依赖上一段聊天。**用户最新要求是写交接文档，
交由 6.2 Astra 继续；当前会话已停止扩展实现和启动新的 GPU 测试。**

## 1. 当前结论：哪些完成，哪些没有完成

**已实现的是量化专家权重的格式/加载/计算接线，并通过部分功能检查。
还没有彻底定位真实尺寸下的逐值数值差异，也没有证明生产模型量化质量和性能。**

- 当前计算格式是 W8A16：E4M3FN FP8 专家权重 + FP32 scale，激活 BF16；
  Kernel 读取权重后解量化为 BF16，使用 BF16 Tensor Core、FP32 累加。
- 它不是原生 W8A8，也没有对激活或 NCCL 通信做 FP8 量化。
- 已补逐 Tensor、逐专家、逐输出通道、gate/up 分别 scale、二维 block scale 的入口。
- 已补按层/EP rank 的 safetensors 专家 sidecar，以及本地 HF Qwen3 FP8 专家导出器。
- 已在 EP=1/2 下测试换输入的 CUDA Graph 回放；完整 Qwen 专家尺寸已覆盖。
- 两层合成 Qwen 的 FP8 block sidecar 已接入 vLLM 的 compile/Graph 路径。
- **逐值 exact 对照仍有失败，当前一些测试改用了明确容差。这不是根因修复。**
- 一个高尺度 block fixture 仍失败；后来的通过记录使用了归一化 fixture，不能覆盖该失败。
- 整个 FP8 模型直接加载、实际 FP8 checkpoint 的模型质量、加载峰值显存、稳定性能均未完成。

请不要把本交接理解为“FP8 数值问题已完全解决”。下一步首先处理证据和数值契约，
不要继续调大容差来消除失败。

## 2. 用户目标与约束

用户在学习和二次开发 JK-EP MoE 后端，核心仍是 `ep_forward_simple` 的链路：

```text
Router/Top-K → 固定容量去重打包 → NCCL A2A
→ 本地专家排序/Grouped GEMM → NCCL A2A → 恢复/加权归约
```

阶段主线已经明确：

- Prefill：`torch.compile + PIECEWISE CUDA Graph`。
- Decode：稳态完整 `FULL CUDA Graph` replay。
- vLLM 组合配置：`FULL_AND_PIECEWISE`。
- 不再以 eager 优化/性能测量为主线。准备阶段的 profile/JIT/校验可以在 capture 前执行。
- 优先可读、可调试的实现，保留独立 PyTorch Reference 和原 BF16 默认路径。
- 本轮量化功能保留在 `jkep/experiments/`，默认不启用，不扩展其他课程。

仓库根 `AGENTS.md` 必须阅读。仓库已有大量用户改动和未跟踪文件，**没有为本轮提交
commit，也不要 reset/clean、覆盖或把无关改动一并提交。**

## 3. 本地与服务器环境

本地仓库：

```text
/home/ubuntu24/Documents/my_projects/jkep1
```

工作子目录：`jkep/`。

服务器：

```bash
ssh gpu-server
```

已配置 SSH，实际用户 `xujiankai`、UID 20004，SSH 端口 64122。

```text
远端代码：/path/to/JK-EP
Python：/path/to/vllm/.venv/bin/python
vLLM 源码：/path/to/vllm/vllm
真实 BF16 模型：/path/to/models/Qwen3-30B-A3B
```

本轮观测环境：vLLM `0.32.0+cu129`、torch `2.13+cu129`、Triton `3.7.1`、RTX4090。
后续操作前重新查询版本。远端该 Python 可用；本机 `/usr/bin/python3` 没有 torch/ruff。
本机可用 `uvx ruff` 做静态检查；不要为此重装远端环境。

真实 Qwen3-30B-A3B：48 层，H=2048、F=768、E=128、Top-K=8。
此前真实整模型测试使用 TP2/DP2/EP4。

## 4. GPU 与进程交接（非常重要）

**用户要求保留 GPU 1/5/6/7 的原占用程序。它们现在正在运行，没有被这轮量化测试停止。**

2026-12-03 约 15:44 的确认：

- 管理进程 PID `4006198`，状态 `running`、`alive=true`，已完成约 96 轮。
- 四卡 worker PID：`4006324 / 4006325 / 4006326 / 4006327`。
- 四卡显存约：1=22090MiB、5=22126MiB、6=10065MiB、7=10101MiB。
- 原程序位于 `~/.local/share/gpu-idle-monitor/`，是 Qwen3 循环请求，配置 TP2/PP2。
  这是占用任务的拓扑，和测试的 TP/DP/EP 配置不同。
- 本轮量化小测试使用另行确认空闲的 GPU2/4；测试已经退出。
- 最后一次 compute-process 查询只剩上述四个占用 worker，没有本轮残留测试进程。
- 0/2/3/4 当时空闲只是快照，后续必须重新查询，不能认定仍空闲。

禁止根据旧 PID 直接 kill；必须重新核实当前用户、进程身份和 GPU 归属。
若后续确需暂停原占用，用户已有“仅退出自己的占用、测试后恢复原程序”的授权，
应通过原管理器操作并用 finally 恢复，不能另起一个自制占位程序替代。
不要运行会无条件重测整套四卡任务的旧脚本。

原管理器公共接口位于：

```text
/path/to/tools/gpu-idle-monitor/remote_control.py
```

`status(directory)`、`owns_job`、`read_job`、`terminate_job`、`start` 可用。
读取状态时别把 job token 打进日志或文档。

## 5. 本轮代码改动在哪里

路径均相对 `jkep/`。

- `experiments/workspace_reuse/quantization.py`
  - `FP8Weight(values, scales, block_shape=None)`。
  - 原始权重连续 `[L,O,I]` E4M3FN；row scale `[L,O]`；block scale
    `[L,ceil(O/BO),ceil(I/BI)]`，FP32、同 device、连续。
  - `adapt_fp8_weight`：显式 layout 为 `tensor/expert/channel/gate_up/block`。
  - 默认乘法解量化；只有显式 `scale_convention="divide"` 才取倒数。
  - `dequantize_reference`：独立 PyTorch 显式解量化，返回 BF16。
  - 保留 `quantize_reference/quantize_bounded`，用于从 BF16 准备实验权重。
  - 新增 `assert_quantized_close`；容差问题见第 6 节，不能当作生产质量门槛。

- `experiments/workspace_reuse/quantized_gemm.py`
  - gate/up 和 down 增加 `SCALE_O/SCALE_I` 编译期参数。
  - `SCALE_I=0` 为原 row scale；否则按 O/K block 位置读取 scale。
  - BF16 激活、FP32 累加、原始 BF16 舍入边界仍保留。

- `experiments/workspace_reuse/core.py`
  - 校验 `FP8Weight` 的显式 row/block 布局。
  - 传递分块参数。
  - block FP8 路径固定 `num_stages=1`。这是针对实际 shared memory 超限的
    可运行配置，不是性能调优结论；BF16/row FP8 仍沿原策略。

- `experiments/workspace_reuse/fp8_checkpoint.py`（新增）
  - 每层每 rank 一个 safetensors，保存 `w13/w13_scale/w2/w2_scale`。
  - 元数据记录层名、EP rank/size、block_shape、乘法 scale、BF16 activation。
  - 保存拒绝覆盖；加载前核对层名、拓扑、shape；不再量化字节。

- `experiments/workspace_reuse/export_fp8_experts.py`（新增）
  - 本地 HF Qwen3 `quant_method=fp8` checkpoint → 上述专家 sidecar。
  - 支持每专家独立 gate/up/down `[O,I]` E4M3FN，投影标量 scale 或 block scale。
  - 支持单 safetensors 和 weight_map 分片索引；按连续专家放置导出。
  - HF/vLLM block 的 `weight_scale_inv` 此处按已知格式解释为乘法因子，不自动取倒数。
  - gate/up 分别保留 scale。block 拼接要求 `F % BO == 0`。
  - 不支持 packed 专家、GPTQ/AWQ/INT4、compressed-tensors/MXFP8/FNUZ/激活量化。
  - 目前只以合成 checkpoint 测过；未拿实际 FP8 模型验证。

- `experiments/workspace_reuse/executor.py`
  - 新增 `fp8_experts`、`save_fp8_experts` 准备参数。
  - 在 capture 前 load/save，替换 routed expert Parameter，注册 scale buffer，缓存 wrapper。
  - 重复调用命中准备缓存，不在 replay 时读盘/重新量化。

- `experiments/prefill_piecewise/run.py`、`worker.py`
  - 新增 `--fp8-experts`、`--save-fp8-experts`；需 `--workspace --variant fp8/fp8_reference`。
  - `fp8_reference` 使用同一 sidecar 显式解量化为 BF16。
  - 仍是实验 Runner，正式 `jkep` 的默认非量化限制没有整体放开。

- `experiments/workspace_reuse/graphs.py`
  - GraphSlots 的权重键增加 FP8 values/scale 地址、版本和 block_shape。
  - CPU key 回归通过；新增 GPU slots 专项尚未运行，见下文。

- 新/改检查：`test_quantization.py`、`check_quantized_gemm.py`、
  `check_quantized_ep.py`、`check_quantized_slots.py`。
- 使用说明：`experiments/workspace_reuse/QUANTIZATION.md`。

**加载边界：现在还是先用 vLLM 加载 BF16 基座，再准备/替换专家权重。**
Attention/embedding 保持 BF16；没有实现从原 FP8 checkpoint 直接构造整个模型，
也没有消除启动时 BF16 权重加载峰值，不能据此承诺两卡能直接启动真实 30B 模型。

## 6. 数值差异：已知证据与尚未解决的问题

此前四卡简测：真实 Qwen 专家尺寸下，FP8 Kernel 对同量化权重显式解量化路径
逐值 exact 不同。这个比较和“量化模型 vs 原 BF16 模型”的量化质量误差不同。

本轮缩小为单专家：N16、H2048、F768、seed713、Tile64×64×64。

1. 独立 Triton 解量化写回的 BF16 权重与 PyTorch 解量化逐值一致。
2. seed713 的 gate/up 中间激活逐值一致；down BF16 输出有 3 个元素不同，
   最大绝对差 `0.001953125`。
3. 将 down 输出保留为 FP32：两路径最大差 `9.5367431640625e-7`。
4. 对同输入/同解量化权重的独立 FP64 matmul：FP8 路径最大差
   `2.7775250237560556e-6`，BF16 路径 `2.608941265469511e-6`。
5. gate 的 `enable_fp_fusion` false/true 和 stages4→1 探针均没有消除 seed713 的 down 差异。
6. seed714/715 的 gate/up 也出现少量差异，所以“问题只有 down”仅适用于最初 seed713。

这些证据支持 FP32 累加/编译路径差异的方向，但**尚未定位到具体 IR/PTX/SASS
变换，不能宣称根因修复，也不能推断所有输入下都是正常舍入**。

当前检查采用：

- 单投影/激活：atol=1e-5、rtol=0.016；最初试过 0.008，seed715 一个元素失败，
  后改为多次 BF16 舍入的 0.016。请审查这个更改是否有充分依据，而不是照单全收。
- EP Top-K 相消场景：绝对项 1e-3、rtol=0.016。
- 小尺寸独立 PyTorch EP Reference：atol/rtol=0.02。
- 单卡 FP32 down 对 FP64 oracle：归一化 fixture 下 atol/rtol=1e-5。

**重要失败保留：**`quantization-adaptation-20261203-ep2-v3` 曾使用 block scales
`rand * 0.001 + 0.0001`，出现最大约 0.015625 等不满足上述 EP 容差的元素。
v4 改为 `q.scales.mean() * (0.75 + 0.5*rand)` 后通过。
这只是换成接近原权重尺度的 fixture，**不是把 v3 失败修好了**。
v3 的日志与专家 sidecar 仍在远端，可直接复用其 `experts/case4.block.ep*.safetensors`
等文件复现，不必重新构造随机 scale。需逐个确认失败发生的 case/seed。

原始诊断脚本和 PTX 已保存到：

```text
reports/quantization-adaptation-20261203/data/diagnostics/
```

它们是临时探针，不是最终库 API。当前库已有参数扩展，探针运行前检查签名。

## 7. 实际执行了哪些检查

以下均为实测记录；“通过”按对应断言口径，不代表 exact 或模型质量全部通过。

### CPU

在服务器 Python 下，设置 `CUDA_VISIBLE_DEVICES=""`：

```bash
python -m unittest \
  experiments.workspace_reuse.test_quantization \
  experiments.workspace_reuse.test_resources \
  experiments.workspace_reuse.test_policy -v
```

14 项通过：其中量化 8 项，另有资源/策略 6 项。覆盖 scale 布局、非法 scale、
零行量化、分块尾部、HF 合成文件导出、EP 身份、FP8 字节往返、executor 只准备一次、
Graph key 中 scale 版本变化等。随后仅做 import 排序/格式整理，没有再跑 GPU 全套。

### 单卡投影

`check_quantized_gemm`：真实 H2048/F768、N16，row 与 128×128 block，seeds713/714/715。
解量化权重精确一致；GEMM 按当前容差通过；FP32 对 FP64 检查通过。
block 示例最大输出差达到 0.00390625，不能描述成逐值精确。

### NCCL + Graph

- EP1：42 条 Graph 回放记录通过，其中 29 条 exact，最大绝对差 0.001953125。
- EP2：42 条/Rank，共 84 条通过，各 rank 30 条 exact，最大绝对差 0.001953125。
- 覆盖 row/block、Top1/2/8、N0/1/7/16/128/256、空来源、倾斜 owner、零 routing weight、
  非整除 block 尾部、Qwen H/F/E 尺寸、checkpoint 往返、scratch 地址稳定。
- 本轮没有重新跑 EP4 量化测试。

### vLLM compile + Graph 接线

两层**合成模型**：H128/F96/E8/Top2/vocab512，Attention 等 dummy weights，
固定合成 FP8 专家 sidecar，block16×16，TP1/DP2/EP2，物理卡2/4。

FP8 与相同 sidecar 的 fp8_reference 两个任务均正常完成：

- `prefill_b1_s16`：2 次 MoE 分段回放，FULL=0。
- `decode_b4`：13 次 MoE 相关回放，FULL=7。
- 66 条同前缀完整词表 logits 精确一致，max_abs=0，生成 token 一致。
- `--check-only`，没有性能样本。

**这是格式/框架接线证据，不是完整真实 Qwen 的量化精度或性能验证。**

尚未运行：新增 `check_quantized_slots.py`。它用于 GraphSlots FP8 动态 N、scale
版本变化拒绝和 close 释放；用户要求交接后没有再启动该 GPU 检查。

## 8. 结果与日志位置

本地汇总副本：

```text
jkep/reports/quantization-adaptation-20261203/data/
```

远端原始根目录：

```text
/path/to/JK-EP/results/
```

重点名称：

- `quantization-adaptation-20261203-final-manifest.json`：单卡 row、EP1、两个 tiny vLLM 任务命令/退出码。
- `quantization-adaptation-20261203-ep1/summary.json`、`rank0.json`。
- `quantization-adaptation-20261203-ep2-v4/summary.json`、`rank0/1.json`。
- `quantization-adaptation-20261203-ep2-v1.log`：测试 H 奇数被现有接口拒绝，随后 fixture 改为 H66。
- `quantization-adaptation-20261203-ep2-v2.log`：block shared memory 131072 > 设备101376，后改 stages1。
- `quantization-adaptation-20261203-ep2-v3.log`：高尺度 block 数值失败，仍须处理。
- `quantization-adaptation-20261203-gemm-row.log`、`...-gemm-block.log`。
- `quantization-adaptation-20261203-tiny-block-fp8-v1/`。
- `quantization-adaptation-20261203-tiny-block-fp8_reference-v1/`。
- `quantization-adaptation-20261203-tiny-block-comparison.json`：66 条 logits 与 Graph 证据。
- `quantization-adaptation-20261203-tiny-block-experts/`：合成 sidecar（远端保存）。
- `quantization-adaptation-20261203-run.py`：已完成的收尾任务脚本，**不要原样重跑**，
  输出目录拒绝覆盖，必须改成新目录名。

本地副本排除了大量专家权重、source 快照、Inductor/vLLM cache。原始远端结果保留，
其中失败 v3 的真实 fixture 权重尤其重要。

此前 BF16 性能结论见 `reports/graph-backend-smoke-20261203/REPORT.md`：
workspace 未证明稳定端到端提速，常驻显存约增加139MiB/卡；metadata 仅小幅收益，
当前 chunk pipeline 明显慢。FP8 未纳入该真实整模型性能对照，不要沿用为 FP8 提速数据。

## 9. 接下来建议按什么顺序做

1. **先审查差异和数值契约。**读取代码、已有失败日志，不接受“调大容差就解决”。
   用下面的严格复现保留一个始终可复现的 exact 失败，再独立验证 gate/up/down。
   必要时输出 FP32 accumulator、比较 FP64 oracle、查看 IR/PTX/SASS、验证指令累加顺序。
   判断应当修复索引/舍入实现，还是为数学等价但不逐位一致的路径定义有依据的容差。
   有明确结论前，不宣布“FP8 问题彻底修复”。

2. **重新检查 v3 高尺度 fixture。**读取保存的 sidecar，保持相同权重、输入和种子；
   不替换为归一化 scale 后便称通过。评估条件数、相消、SiLU 放大与 BF16 舍入影响。
   若确为支持范围限制，须明确契约和测试，而不是静默接受所有有限 scale。

3. **补跑未执行的 GraphSlots GPU 回归。**新增文件只是写好了，尚未验证。
   同时检查 scale/权重变更后 Graph 的重建边界，不把旧图继续回放。

4. **审查 checkpoint 加载边界。**目前是 MoE sidecar + BF16 基座的实验适配。
   若目标是直接启动完整 HF FP8 模型，需要设计实际加载路径，处理
   `cfg.quant_config`、vLLM FP8 MoE 权重重排、scale 布局与非 MoE Linear；不能只删 guard。
   使用本机实际安装的 vLLM 源码核对，避免凭其他版本 API 实现。

5. **找/准备明确的实际 FP8 checkpoint。**当前只确认真实 BF16 Qwen 权重和合成 FP8 fixture。
   不擅自下载数十 GB 模型。先对少数真实层导出和加载，对齐独立 Reference，后扩完整模型。

6. **模型质量 → 内存 → 性能。**质量比较应区别“同量化权重 Kernel 差异”与“量化损失”；
   检查同前缀 logits、任务质量/困惑度、极值。再测启动峰值、稳态、Graph 私有池和 scratch。
   最后同输入、同 dtype/路由、相同计时边界做 Graph 稳态配对基准，报告最慢 Rank。
   分块 stages1 目前只解决可运行问题，不能声称比原版快。

## 10. 接手后可直接使用的命令

下面只作为后续启动模板。先确认 GPU 空闲；不要占用他人卡；所有结果使用新路径。

```bash
cd /path/to/JK-EP
PY=/path/to/vllm/.venv/bin/python

# CPU：不触碰 GPU
CUDA_VISIBLE_DEVICES="" "$PY" -m unittest \
  experiments.workspace_reuse.test_quantization -v

# 严格复现：预期仍可能在 exact 断言失败；不属于已经修复的测试
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. "$PY" - <<'PYCODE'
from experiments.workspace_reuse.check_quantized_gemm import check_case
r = check_case(16, 2048, 768, 713, False)
assert r["gate_up"]["exact"] and r["down"]["exact"], r
PYCODE

# 尚未执行的专项
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. OMP_NUM_THREADS=1 \
  "$PY" -m torch.distributed.run --standalone --nproc-per-node=1 \
  -m experiments.workspace_reuse.check_quantized_slots

# EP2 当前归一化 fixture 的功能检查；使用新目录
CUDA_VISIBLE_DEVICES=2,4 PYTHONPATH=. OMP_NUM_THREADS=1 \
  "$PY" -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m experiments.workspace_reuse.check_quantized_ep \
  --output results/quantization-next-ep2
```

详细 sidecar 导出、加载和实验限制见 `experiments/workspace_reuse/QUANTIZATION.md`。
旧 `smoke_layer.py/check_extensions.py` 部分 FP8 检查仍要求 exact，不能以当前新 helper
通过便假设它们也会通过；更新这些断言之前先完成上述数值契约审查。

## 11. 交接时的仓库状态

新代码留在当前工作区，没有 commit/merge。`jkep/experiments/` 原本即未跟踪，
`git diff` 无法完整展示本轮，需直接读文件。正式 `jkep/integration/runner.py`
也有更早的用户/会话改动；本轮通过实验 `run.py` 暂存修改配置 guard，不能把该
已有 dirty 文件全算作本轮量化改动。

本轮 CPU/静态检查和功能测试的范围已在上文标明；新模型接手后先确认本地与远端文件
一致，再改变行为。最终 import/格式整理属于无语义改动；新增 GraphSlots GPU 专项未跑。
保留历史失败证据，保留 BF16 默认路径，保留四卡原占用，是本次交接的前提。
