# 给 GPT-6.2 Astra：vLLM 长输入 MoE 流水线问题移交

日期：2026-12-03（Asia/Shanghai）。本文件用于直接接续排查，不需要重新梳理之前的聊天。

> **GPU管理最新指示：** 用户在后续FULL Decode测试中明确要求“测试结束后直接释放
> 进程，不要再继续占位”。这覆盖本文历史上的恢复占位要求：当前任务结束后退出测试
> 进程，不再启动gpu-idle-monitor。使用前重新查显卡与进程归属，不使用文中旧PID。

> **FULL Decode后续结果：** 已完成完整48层、每DP32/128/512/2048请求及不对称DP的
> FULL回放专项。全部输出Token一致，选中请求两种流水线对整批960条完整词表logits
> 零误差；但本轮无性能收益，2048路时Chunk512比整批慢约7.8%，Chunk256更慢。
> 编译修复开关在FULL模型前向对照中未见退化（本轮约0%～3%的变化，不宣称稳定提速）。
> 见[FULL Decode报告](reports/full-decode-pipeline-20261203/REPORT.md)。全部测试已退出，
> 没有恢复占位；下文“大Decode尚未验证”属于历史任务描述，未覆盖项以新报告为准。

> 后续状态更新（同日）：Astra已通过实验入口设置`TORCHINDUCTOR_DETERMINISTIC=1`
> 修复覆盖范围内的跨冷编译差异。独立复测中，整批/流水线各两次冷编译的112项严格
> 对照全部零误差；192条性能样本的修复前后合并中位数变化均在±0.51%内，没有测到
> 明显代价。详见[独立复测报告](reports/deterministic-fix-perf-20261203/REPORT.md)。
> 下文数值失败是排查历史，不是当前复测结论。大批量纯Decode的FULL Graph专项仍待验证；
> 测试后GPU0/1/2/3已恢复用户占位，使用前请重新读取管理器状态，不沿用旧PID。

## 1. 先看结论与待解决问题

用户希望把简化 MoE 后端的通信计算流水线用于真实 vLLM 长 Prefill，主线必须是
`torch.compile + PIECEWISE CUDA Graph`。预算、捕获桶和适配层限制已经改造，完整
Qwen3-30B-A3B 的 48 层模型能完成长输入请求，并实际回放包含 MoE 的 Graph。

**尚未解决：独立启动的完整模型，整批后端与流水线后端的端到端 logits 不一致，且
一个用例的 greedy Token 改变。不能把这项功能写成“完整端到端正确性全部通过”。**

具体结果：

- 整批对照：`--variant fused`；流水线：`--variant pipeline`。不是对比基线版本。
- 完整模型，TP2/DP2/EP4，BF16，框架调度预算16384，Chunk2048。
- 28条同前缀完整151936词表 logits，对照最大绝对差 **1.09375**。
- DP0 的 `prefill_b1_s16384`：整批生成 Token **271**，流水线生成 Token **11**。
  其余用例的生成 Token 相同，但不能因此忽略 logits 差异。
  对应prompt_sha256为`f9502f9c4addbff5e64e5802e00f23af0b53fd8f4532d5844f9fe053b75ccecd`。
- 同样的整批后端另起进程复测：28条中14条精确相同，14条有差异，最大绝对差
  **0.28125**，生成 Token 全部相同。基线本身存在跨启动数值波动，但这不证明
  流水线造成的额外差异可以接受，也没有确定波动的具体来源。
- 完整模型的同输入逐层诊断通过：框架8192行、每来源4096行、Chunk2048，
  **48层 × 4 Rank = 192项 MoE 输出比较全部逐值相同**。
- 这个诊断串行增加了第二次 MoE 调用并改变显存布局，且输入小于失败用例。
  它不能排除只有原运行时序或更大规模下才出现的问题。

下一步重点：找到完整模型中**第一次分歧的激活、路由或 MoE 输出**，区分框架的
跨进程数值不稳定和流水线时序/缓冲问题，再修复或给出有证据支持的验收结论。

用户补充要求：同时验证**大批量纯Decode下的MoE流水线与FULL CUDA Graph**，
具体任务见第10节。它是新增待验证项，不能拿已经通过的Prefill或小批量Decode替代。

## 2. 用户偏好、授权和必须保留的边界

- Prefill 主线：compile + 分段 Graph；Decode 的后续目标是 FULL Graph。
  本轮实际使用 PIECEWISE，包含的 decode 检查也不能宣称验证了 FULL decode。
- 不要转而集中做 eager 的适配或性能测试。
- 继续使用 `ep_forward_simple` 的计算通信思路：Token去重、固定容量 NCCL A2A、
  本地专家计算、回传与Combine；不把 AllGather+TP 当成 EP。
- 用户此前已删除 R1 独立workspace缓存、R2额外Graph管理器、R3额外执行/Tile策略。
  不要为了本问题重新引入这些功能。现有 PipelinePool 是流水线双slot的持有者，
  不负责创建、缓存或管理 Graph。
- 按输入长度自动选择流水线目前**没有实现**；不要误以为已有自动阈值策略。
- 不要用放宽容差、只检查程序不报错、只看最终Token，代替定位当前数值问题。
- 本轮问题使用 BF16，与此前已完成的 FP8 量化适配分开处理。
- 仓库还有大量之前的未提交修改和未跟踪文件。不要 reset/clean 或覆盖无关工作。

**GPU 管理授权是持续有效的：**

用户已明确确认服务器0/1/2/3上的占位进程属于他，测试需要时可核实后直接退出，
不必再问一次。早期曾要求测试后恢复占位，但用户在后续FULL Decode任务中已明确
改为：**测试结束直接退出，不再继续占位。当前应遵循这一最新要求。**

只操作核实属于这个占位管理器的进程。不要终止其他用户的任务；GPU6/7在本轮
期间曾反复出现其他用户任务，不能根据旧快照认为它们一直空闲。

## 3. 工作区和运行环境

- 本地仓库：`/home/ubuntu24/Documents/my_projects/jkep1`
- 当前实现目录：`jkep/`。本轮没有迁移或改动其他 course 的实现。
- SSH：`ssh gpu-server`，当前配置连接用户为 `xujiankai`，UID20004。
- 服务器仓库：`/path/to/JK-EP`
- Python：`/path/to/vllm/.venv/bin/python`
- 完整模型：`/path/to/models/Qwen3-30B-A3B`
- 真实前两层模型：
  `/path/to/JK-EP/results/prefill-piecewise-20261203/qwen3-real-2layers`
- 小型dummy模型配置：
  `/path/to/JK-EP/results/long-vllm-pipeline-20261203/tiny-model`
- RTX4090/SM89，PyTorch2.13.0+cu129，Triton3.7.1，vLLM0.32.0。
- 完整模型专家尺寸：H2048、F768、E128、Top-K8、48层；输入使用固定种子的合成
  Token ID，模型权重是真实checkpoint，不能当作真实文本质量评测。

先读本地仓库的 `AGENTS.md`。以下相对文件路径均相对于 `jkep/`。

## 4. 已改动的实现与入口

- [backend_options.py](experiments/prefill_piecewise/backend_options.py)：新增
  `--max-batched-tokens`、`--max-model-len`、`--capture-sizes`、`--chunk-size`、
  `--verify-moe`。大于256的预算只允许实验fused/pipeline后端。
- [run.py](experiments/prefill_piecewise/run.py)：复制jkep和实验后端到结果目录，
  在副本中允许 compile/PIECEWISE；传递新参数，记录真实命令及staged源码SHA256。
  输出目录必须不存在；worker超时1500秒，会清理本次启动的进程。
- [worker.py](experiments/prefill_piecewise/worker.py)：实验子类覆盖容量上限，设置
  引擎预算/捕获桶，给BackendExecutor传Chunk，记录实际MoE Graph回放和流水线轮数。
  所有Rank落盘后沿用 `os._exit`，captured NCCL 的正常析构问题仍未解决。
- [simple_runner.py](jkep/integration/simple_runner.py)：新增类属性
  `simple_token_limit=256`，调度预算和来源容量按该上限检查。
- [runner.py](jkep/integration/runner.py)：新增类属性
  `graph_capture_token_limit`，默认仍是原短批次上限256。
  只有实验子类显式放宽；原默认启动器和短批次Kernel没有变成任意长度实现。
- [check_long_results.py](experiments/prefill_piecewise/check_long_results.py)：离线比较
  同前缀完整词表logits，校验所有MoE层实际回放。失败会先写出JSON再assert；
  不同前缀不冒充可比较数据。检查容差默认atol/rtol均1e-5，改变greedy Token也失败。
- [verify_moe.py](experiments/prefill_piecewise/verify_moe.py)：同一次MoE调用内，先跑
  pipeline，再用完全相同的输入/IDs/权重运行整批reference；在Graph内记录逐层
  `[max_abs, unequal_elements, reference_abs_max]`，输出仍来自pipeline。
  CPU只在请求结束后读取，**每层指标覆盖上一调用，仅代表最近一次调用**。
  因此目前选单轮Prefill用例，不能用跨多轮请求的最终指标证明早期每一轮都正确。
- [test_backend_options.py](experiments/prefill_piecewise/test_backend_options.py)：
  新CLI契约、错误配置、长输入与非对称DP用例检查。

相关计算实现位于 `experiments/workspace_reuse/`（目录名是历史命名）：

- `executor.py`：按variant选路径，为pipeline按配置持有双slot。
- `pipeline.py`：任意个Chunk交替复用两个slot，通信流、计算流、Event依赖及drain。
  单NCCL communicator上的顺序为F0,F1,R0,F2,R1,…,Rlast；不是三个独立通信通道。
- `core.py`：FixedMoEBuffers和整批前向，两种后端共用本地计算。
- `large_dispatch.py`：N>256的分块计数、GPU前缀和、稳定Rank打包，无Host计数回读。
- `metadata.py`：R4元数据与gather融合。
- `resources.py`：PipelinePool，持有Stream/Event/双slot，预算不是整个引擎显存。

关键布局：来源激活`[N,H]` BF16；未展开的IDs/权重`[N,K]`分别为int32/int64和FP32。
P为EP大小，C为所有来源统一的每目标容量；整批通常C=max(source_rows)，slot内C=Chunk。
分发缓冲为`[P*C, 2*H+8*K]` uint8，行内依次是BF16激活、int32 IDs、FP32权重；
通信空槽IDs=-1、权重0；Chunk补齐输入本身使用合法ID0与零权重，可能被打包但不贡献输出。
接收后的展开/排序总行数R=P*C*K，本地专家GEMM按此构建plan。
返回缓冲`[P*C,H]` BF16，restore索引`[P,N]` int64；不要混淆来源Token数N、
通信容量C、展开行数R和模型上下文长度。

之前已经处理4090的长Tile资源限制：基线stage4长Tile需要144KiB shared memory，
4090单block上限99KiB；实验core中长Tile仅降到stage2，整批/流水线共用相同规则。
不要把本次数值问题直接认定为这个资源错误，当前单路径已经能运行。

## 5. 不要混淆框架Token预算和每来源行数

在当前TP2/DP2/EP4路径中，调度预算按每个DP副本计，来源行由TP分片与Host元数据
推导，不等同于整个EP组所有Token总数。

- 框架8192 Token → 每来源4096行 → Chunk2048为2轮。
- 框架16384 Token → 每来源8192行 → Chunk2048为4轮。
- 8193 Token可能补到16384的Graph桶，记录的来源8192行包含padding。
- 单请求16385会跨两个调度轮：16384大桶，再128小桶；尾部Chunk补零。
- 所有Rank必须依据一致的来源元数据进入同样的collective顺序。

查看用例的 `functional_moe_graphs[].pipeline_layers`，其中有实际捕获的
framework_shape、source_rows、chunk_size和rounds。Python分支是在捕获时确定，
修改后端对象的Python状态不会改变已经捕获的Graph节点。

## 6. 证据在哪、哪些算通过

本地报告目录：
`reports/long-vllm-pipeline-20261203/`

服务器原始结果目录：
`/path/to/JK-EP/results/long-vllm-pipeline-20261203/`

服务器也同步了报告副本：
`/path/to/JK-EP/reports/long-vllm-pipeline-20261203/`

先看[REPORT.md](reports/long-vllm-pipeline-20261203/REPORT.md)和
[VERIFICATION.json](reports/long-vllm-pipeline-20261203/VERIFICATION.json)。
本地报告的`data/`包含下列运行的JSON、logits `.pt`、日志和staged源码，未复制模型权重
及编译缓存；`source-before/`、`source/`、`changes.patch`保留此次改动前后内容。

- `tiny-v1-fused` / `tiny-v1-pipeline`：小型dummy两层，8类负载，28条logits精确相等。
- `real2l-v1-fused` / `real2l-v1-pipeline`：真实前两层，同样28条全词表logits精确相等。
  新版离线检查的结果另存为`tiny-final-comparison.json`、`real2l-final-comparison.json`。
- `full48-v2-fused` / `full48-v3-pipeline`：完整48层，单路径都运行成功；**它们之间的
  数值对照失败**。结果见`full48-comparison.json`。
- `full48-fused-repeat-v2`：完整整批基线复测，见
  `full48-fused-repeat-comparison.json`，最大差0.28125、生成Token一致。
- `real2l-paired-v1`：真实两层，同输入双路径诊断，TP1/DP2/EP2，来源8192行/四块，
  2层×2Rank共4项输出比较均0误差。
- `full48-paired-v2`：完整模型，同输入诊断，框架8192/来源4096行/两块，
  48层×4Rank共192项均0误差；见`full48-paired-summary.json`。

完整模型8类负载是：单请求4096/8192/8193/16384/16385、四请求各2048、
不对称DP（129对8192）、4096长Prefill后生成4 Token。
每DP共14个logits行，两DP共28行；TP重复行单独验证一致后去重。

峰值PyTorch allocated（不是整个进程显存）：整批19.244GiB/卡，流水线19.359GiB/卡，
成功的8192框架行双路径诊断20.053GiB/卡。

以下失败不是当前核心数值问题，日志都保留：

- `full48-v1-*`：KV预算256MiB不足，17408上下文需要约0.8GiB；换1024MiB后通过。
- `full48-v2-pipeline`：6/7出现其他用户任务，本次主动终止后改用0/1/2/3顺序测试。
- `full48-fused-repeat-v1`：用户占位程序启动，空闲显存低于0.95阈值，启动被拒绝。
- `full48-paired-v1`：框架16384的双路径诊断在Graph捕获结束时OOM。
  同规模正常单路径已经能运行；不能将该诊断OOM表述成普通流水线不能处理16384。

已执行本地7项CPU契约测试、服务器12项含默认启动契约测试，以及关键静态检查。
核对过277个staged源码hash。**没有测本轮完整vLLM的性能提升。**
此前独立单层约16%的收益仅见
[单层报告](reports/large-pipeline-20261203/REPORT.md)，不能套用到完整模型。

## 7. 首先离线复现已有失败，不用占GPU

在服务器仓库执行：

```bash
cd /path/to/JK-EP
TASK_PYTHON=/path/to/vllm/.venv/bin/python

"$TASK_PYTHON" experiments/prefill_piecewise/check_long_results.py \
  --whole results/long-vllm-pipeline-20261203/full48-v2-fused \
  --pipeline results/long-vllm-pipeline-20261203/full48-v3-pipeline \
  --output results/astra-existing-full48-comparison.json
```

预期：先输出all_exact=false、all_close=false、max_abs_error=1.09375并写JSON，再assert
退出非0。这是检查器正确捕获了现有问题，不是检查器没跑起来。

查看`rank*.json`中的`captures`找到原始`.pt`文件；每条记录有请求前缀Token、
prompt_sha256、生成步、完整logits、argmax等。使用CPU加载：
`torch.load(path, map_location="cpu", weights_only=True)`。

## 8. 新进程完整模型复现模板

先按第11节核实/暂停用户占位程序，等退出完成并确认显卡空闲。以下两次调用顺序
执行，输出目录必须是新目录；若某次失败先查原因，不要清空旧证据再重试同目录。

```bash
cd /path/to/JK-EP
TASK_PYTHON=/path/to/vllm/.venv/bin/python

for TASK_VARIANT in fused pipeline; do
  "$TASK_PYTHON" experiments/prefill_piecewise/run.py \
    --model /path/to/models/Qwen3-30B-A3B \
    --backend simple --variant "$TASK_VARIANT" --mode piecewise \
    --gpus 0,1,2,3 --tp 2 --dp 2 \
    --max-batched-tokens 16384 --max-model-len 17408 \
    --capture-sizes 128 4096 8192 16384 \
    --chunk-size 2048 --pipeline-budget-mib 4096 \
    --kv-cache-mib 1024 --gpu-memory-utilization 0.9 \
    --warmup 1 --repeats 1 --check-only \
    --cases prefill_b1_s4096 prefill_b1_s8192 prefill_b1_s8193 \
            prefill_b1_s16384 prefill_b1_s16385 prefill_b4_s2048 \
            asymmetric_dp_long_prefill decode_long_prefill \
    --output "results/astra-long-full48-$TASK_VARIANT" || break
done

"$TASK_PYTHON" experiments/prefill_piecewise/check_long_results.py \
  --whole results/astra-long-full48-fused \
  --pipeline results/astra-long-full48-pipeline \
  --output results/astra-new-full48-comparison.json
```

`run.py`自动设置APC关闭、同步调度、框架opaque MoE、V1多进程关闭、V2 runner、
VLLM_BATCH_INVARIANT=1、关闭breakable graph等实验条件，详见worker与每次的command.json。
BF16 reduced precision reduction也已关闭。不要声称这些设置已经保证所有算子逐位确定。
不传`--dummy-weights`才是真实权重。

成功的完整模型逐层诊断模板（额外开销大，不用它测性能）：

```bash
cd /path/to/JK-EP
TASK_PYTHON=/path/to/vllm/.venv/bin/python

"$TASK_PYTHON" experiments/prefill_piecewise/run.py \
  --model /path/to/models/Qwen3-30B-A3B \
  --backend simple --variant pipeline --verify-moe --mode piecewise \
  --gpus 0,1,2,3 --tp 2 --dp 2 \
  --max-batched-tokens 8192 --max-model-len 9216 --capture-sizes 8192 \
  --chunk-size 2048 --pipeline-budget-mib 4096 \
  --kv-cache-mib 512 --gpu-memory-utilization 0.9 \
  --warmup 1 --repeats 1 --check-only --cases prefill_b1_s8192 \
  --output results/astra-full48-paired
```

预期：每个`rank*.json`的`moe_comparisons[0].layers`有48项，每项前两个数都是0。
`--verify-moe`必须配pipeline和check-only。不要原样把这个双路径诊断预算改到16384，
已有OOM证据；可改为选择性观察层或减少诊断常驻显存，但须保留真实大输入覆盖。

## 9. 建议定位顺序（尚未执行，不是已证明的根因）

1. 阅读离线失败数据，锁定DP0的16384用例，同时保留整批自复现的误差作对照。
   新测试固定输入、模型、GPU、Graph桶、TP/DP、种子与配置；先不要扩大性能矩阵。
2. 在**不串行插入第二次MoE**的正常路径中，采集选定层的输入激活、router_logits、
   expert_ids、routing_weights、MoE输出，找第一次分歧。CPU读取放在请求结束后，
   不在Graph捕获/回放热路径中 `.item()`、`.cpu()` 或全局同步。
   可以先用固定行采样或确定性的位级摘要缩小范围，再保存可疑层的完整张量逐值核对；
   摘要相同不能代替完整验证，浮点sum摘要本身也可能有归约差异。
3. 分情况验证假设：
   - 分歧在MoE输入或Router之前：核对权重/布局、Attention、归一化、compile配置及
     编译产物的复现性。不能仅凭猜测就认定Inductor或Attention是原因。
   - 激活、路由与权重相同，但MoE输出不同：优先检查pipeline slot复用、输出别名、
     跨层/跨Graph的生命周期、Event等待及NCCL顺序。双路径检查通过仍可能掩盖时序问题。
   - 仅16384框架行失败：重点补上完整模型来源8192行/四块的同输入覆盖，核对
     metadata、plan、padding、buffer容量、来源数及捕获shape。
4. 检查`BackendExecutor`的PipelinePool key、当前stream与slot持有关系，以及
   pipeline末尾join/drain；不要只增加`synchronize()`让问题消失就当完成修复。
5. 发现具体缺陷后保留最小回归，重新执行原失败用例及边界用例，再测性能。

验收应区分：程序运行成功、MoE局部同输入一致、完整引擎端到端一致。
如果框架无法做到跨启动逐位一致，应先量化基线误差并采用有说服力的同条件后端对照，
明确质量/Token稳定性边界；不能自行把当前1.09375与Token改变解释为已接受。

## 10. 新增任务：大批量纯Decode + FULL CUDA Graph

用户希望验证：当Decode单步实际进入MoE的Token足够多时，同一条分块通信计算
流水线是否能正确工作并降低延迟。**本节尚未执行，没有Decode专项提速结论。**
继续处理第1节的数值问题，不要用新增Decode测试取代原问题的定位。

### 10.1 先按实际输入规模定义用例

普通自回归Decode中，每条活跃请求通常贡献一个新Token，因此本轮MoE框架行数
大致等于本轮参与Decode的请求数。长上下文和大的`max_num_batched_tokens`都不会
自动让MoE输入变大；历史Token主要通过Attention的KV Cache使用，不会每步重算MoE。

例如64个请求各有32K历史上下文，预算8192，本轮框架MoE通常仍约64行，而不是8192行。
在当前TP2的来源布局下，每来源通常只有约32行；实际以框架元数据和shape记录为准。
不要把预算、上下文长度、框架行数、每来源行数和Graph补齐容量写成同一个N。

新增用例应以活跃请求数量扩大单步Decode batch。建议从每DP副本32/128/256/512/1024
请求开始，条件允许再测2048/4096；这些是待探索规模，不保证当前4090显存都能支持。
使用较短Prompt先降低KV成本，再单独检查长上下文；不要通过32K上下文制造“大MoE N”。

### 10.2 当前测试入口还需要补的适配

- `worker.py`现在把`max_num_seqs`固定为8，CLI也没有对应参数。
  只提高Token预算无法产生大Decode batch。需要把最大序列数做成显式实验参数，
  从run.py传到worker，并增加多请求、多生成步的Decode用例。
- 当前`decode_b4`只含4个请求；`decode_long_prefill`只有1个长Prompt请求。
  它们都不是大批量Decode，不能用其结果声称本节已经验证。
- 使用现有`--mode hybrid`，它对应`FULL_AND_PIECEWISE`与编译模式3：
  Prefill走compile+PIECEWISE，普通Decode目标是FULL回放。不要改成eager主线。
- 检查并扩展FULL捕获规模及回放观察器。当前FULL回放断言只专门覆盖`decode_b4`，
  新的批量用例也必须有明确断言；配置写着FULL不等于实测进入FULL。
- 新用例的logits校验与离线读取也要适配。现有`check_long_results.py`要求mode为
  `piecewise`、并断言没有FULL回放，**不能直接不加修改地拿来验收hybrid结果**。
- 调整max_num_seqs时同步检查KV预算、最大上下文、捕获桶、pipeline缓冲预算和
  实际显存。先用小模型及真实两层确认框架，再测完整48层可承载的规模。
  若完整模型受KV显存限制，应记录可达N，不能将两层模型的规模冒充完整模型规模。

### 10.3 正确性与Graph证据

至少检查以下内容，并保留每个Rank的记录：

1. Prefill结束后，多个连续**纯Decode步骤**实际进入FULL Graph回放，Graph覆盖真实
   MoE计算与NCCL链路。不能只凭Prefill阶段的PIECEWISE回放次数判定通过。
2. 每步记录活跃请求数、实际调度Token数、framework shape、source_rows、Graph桶、
   padding、Chunk和轮数。FULL回放不会重新执行Python前向，需将捕获时的元数据与
   对应FULL Graph的回放关联，不能依赖每次回放都触发Python层hook。
3. 比较整批`fused`与`pipeline`，保持相同权重、请求、前缀、dtype、拓扑与Graph模式。
   比较完整词表logits及Token；前缀不同的后续生成步不能当成相同输入比较，发生
   分歧时先找第一个相同前缀处的差异，必要时补受控的同前缀Decode对照。
4. 覆盖N小于Chunk、等于Chunk、多个Chunk、非整块、请求结束导致batch缩小，
   以及两DP负载不对称。所有Rank仍需统一分支、轮数和collective顺序。
5. 同输入双路径诊断只能作补充；保留没有`--verify-moe`时的正常FULL回放证据，
   不能用改变时序和内存布局后的诊断结果替代真实运行。

### 10.4 性能测量与结论边界

正确性问题解决或明确隔离后再测。建议按实际来源N选择多组Chunk，例如64/128/256/
512/1024/2048中的合适取值，比较整批与流水线；需要归因于重叠时，补相同Chunk的
串行对照，现有`ChunkPipeline(overlap=False)`可作为构建对照的基础。

- 单独统计MoE延迟和稳态纯Decode单步延迟/输出吞吐，分布式延迟关注最慢Rank。
- 排除加载、JIT、compile、capture和Prefill；等待所有目标请求完成Prefill后，只取
  没有新Prefill、没有混合调度的Decode窗口，记录窗口内每步真实batch大小。
- 预热、多次重复，报告中位数和波动；输入、KV上下文长度和并发数量保持可比较。
  批次开始收缩后单独记录，不能混进固定N样本中制造提升。
- 若声称通信计算发生有效重叠，使用Nsight Systems检查真实Decode FULL回放，
  同时看总延迟和暴露通信，不能只展示两个Stream就认定提速。
- 小Decode batch可能退化；保留不提速的结果。此前单层Prefill约16%的收益不能
  直接写成Decode或完整模型收益。

最终交付：哪些实际N和Chunk下FULL Graph正确、哪些规模有收益、哪些规模受KV/
显存限制，以及是否值得用输入规模阈值开启流水线。阈值仅依据同硬件、同拓扑和
模型尺寸下的实测制定，并在捕获/选图时统一确定；不要把Prefill阈值直接套到Decode。

## 11. GPU占位状态、停止与恢复

写本文件时再次只读核实：用户占位程序状态running、alive=true，管理器PID164379，
GPU0/1/2/3上均有属于其进程组的worker。0/1约22GiB/卡，2/3约10GiB/卡。
这些PID和显存都是快照，**不要把旧PID直接用于kill**。4/5/6/7当时空闲，之后须重新查。

管理器：`/path/to/tools/gpu-idle-monitor/remote_control.py`。
它会校验PID、启动ticks、token和进程组，优先用自己的接口，不用模糊的pkill。

查看状态：

```bash
ssh gpu-server '/path/to/vllm/.venv/bin/python /path/to/tools/gpu-idle-monitor/remote_control.py' <<'JSON'
{"action":"status"}
JSON
```

确认是本人的0/1/2/3占位任务后暂停（用户已授权）：

```bash
ssh gpu-server '/path/to/vllm/.venv/bin/python /path/to/tools/gpu-idle-monitor/remote_control.py' <<'JSON'
{"action":"stop"}
JSON
```

收到stopping不代表GPU内存已经释放，需再看nvidia-smi和进程归属，等待本任务退出完成。

**以下是历史恢复命令；当前用户已要求不再恢复，不能在本轮结束时执行。**
将来仅在用户重新要求占位时使用原Qwen程序，不换成自造空转Kernel：

```bash
ssh gpu-server '/path/to/vllm/.venv/bin/python /path/to/tools/gpu-idle-monitor/remote_control.py' <<'JSON'
{"action":"start","profile":{"package":"/path/to/vllm/.vscode/qwen3-gpu-loop"},"gpus":[0,1,2,3]}
JSON
```

相同恢复请求也保存在服务器
`results/long-vllm-pipeline-20261203/reservation-restore-request.json`。
恢复返回starting之后继续确认running、alive及四张卡的worker进程归属，不只看启动返回0。
若卡被其他用户占用，不能为了恢复占位去杀其他人的进程，应明确报告实际资源情况。

## 12. 交付要求

请继续解决第1节的完整模型差异，而不只是再次确认已有192项检查通过。
最终保留：具体根因与修复diff、原失败与修复后的相同输入对照、未加双路径诊断的真实
Graph回放证据、必要的回归结果及未解决边界。最后按最新要求退出测试、不再恢复占位。

另需交付第10节的大批量Decode验证，明确FULL回放、实际MoE输入规模、正确性和
性能证据；如果受显存或资源限制未能完成某项，单独列出，不得将其写成已经通过。

原工作区与服务器已同步本轮代码和报告。这里没有启动新的测试，也没有停止当前占位。
