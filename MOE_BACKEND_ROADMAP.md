# MoE 后端二次开发路线

初始记录：2026-12-02；执行范围更新：2026-12-03。本文同时记录路线和分项实际状态，实验实现不等于性能已验收。

用户确定的两阶段主线：**prefill使用torch.compile + PIECEWISE CUDA Graph；decode使用FULL CUDA Graph回放**。vLLM组合模式为`FULL_AND_PIECEWISE`。编译在准备阶段完成，decode稳态不重新编译。以下R0～R6均围绕该主线推进；性能测试按用户要求等空闲GPU后执行。

**2026-12-04 范围更新：**用户决定保留 Prefill 已验证的流水线收益，暂缓 Decode
流水线收益测量，待以后使用更大显存的设备再测。八卡 Decode 自动排队任务已取消，
不再等空闲卡自动启动；状态见[监视任务记录](reports/decode8192-throughput-20261204/WATCHER.md)。
已有 Decode 功能和容量证据继续保留，本次暂缓不构成八卡流水线加速或减速的结论。

## 1. 项目目标与范围

基于当前可读的 EP 前向，逐步形成一个**显存使用有界、执行策略可解释、通信语义明确、性能可以复现**的 MoE 推理后端。
重点掌握并改进以下链路：

```text
Token / Top-K
→ Expert-to-Rank Mapping
→ Dispatch 与布局变换
→ NCCL All-to-All
→ Local Expert MLP / Grouped GEMM
→ 返回 All-to-All
→ Unpermute / Owner Reduction / Combine
```

直接属于本项目的内容：

- Token 打包、去重、重排序、索引恢复与元数据生成。
- 专家通信布局、固定容量/变长 A2A、Chunk 和通信计算流水线。
- Expert 权重布局、量化存储、GEMM、激活与加权归约融合。
- Stream/Event、Graph 固定地址缓冲及其生命周期；独立Workspace缓存优化已取消。
- 针对输入规模、专家负载、GPU 和 dtype 的执行策略。
- 后端性能诊断、正确性验证和可复现实验。

以下能力作为框架边界或兼容性测试，不作为本轮 MoE 后端主要自研内容：

- Paged KV、APC、FlashAttention、KV cache 管理。
- NIXL Prefill/Decode 分离、跨实例 KV 传输、PD 网关。
- 服务网关、鉴权、请求队列、通用监控平台等独立 Serving 功能。
- 完整调度器、EPLB 专家迁移、完整 TP×PP×DP×EP 框架。
- 投机解码、MTP：可在以后验证适配，但不是当前主要优化方向。

Chunked Prefill 会改变一次进入 MoE 的 Token 数，因而影响后端策略和测量；其调度算法由 vLLM 管理。
PD 分离虽然两端都会执行 MoE，但主要处理实例间请求接力和 Attention KV 传输，不能作为 MoE Kernel 优化来归因。

## 2. 当前基线与证据范围

### 2.1 主要入口

- 学习用优化基线：[jkep/model/moe_simple.py](jkep/model/moe_simple.py)。
- 基线 NCCL 实现：[jkep/model/deduplicated_moe.py](jkep/model/deduplicated_moe.py)。
- 独立 PyTorch Reference：[reference/moe.py](reference/moe.py)、[reference/dedup.py](reference/dedup.py)。
- 核心搬运/归约：[jkep/kernels/dedup_triton.py](jkep/kernels/dedup_triton.py)。
- GPU plan / Grouped GEMM：[jkep/kernels/grouped_gemm/triton_impl.py](jkep/kernels/grouped_gemm/triton_impl.py)。
- vLLM 适配：[jkep/integration/simple_runner.py](jkep/integration/simple_runner.py)。
- 张量与索引复习：[EP_FORWARD_TENSORS.md](EP_FORWARD_TENSORS.md)。
- 运行说明：[SIMPLE.md](SIMPLE.md)、[VLLM_SIMPLE.md](VLLM_SIMPLE.md)。

`ep_forward_simple` 复用基线优化 Kernel，属于学习和后续对照基线，不能把它当成独立 PyTorch Reference。
后续保留这一条便于调试的入口；新增运行时策略和资源管理通过职责清晰的接口接入，避免重新塞入大量后端分支。
不因为本文提到模块名就提前创建空目录或占位实现。

### 2.2 当前前向的约束

设 P 为 EP 大小，N 为本来源 Token 数，H 为隐藏维，F 为专家中间维，K 为 Top-K，C 为每目标固定容量。

```text
BF16 tokens [N,H]
expert_ids [N,K] int32/int64，routing_weights [N,K] FP32
→ 每个(Token,目标Rank)只发一份向量
→ uint8合成消息 [P*C,2H+8K]
→ 等长NCCL A2A
→ Expert-major分支容量 R=P*C*K
→ 融合gate/up+SwiGLU → down融合加权
→ 按原slot顺序归约owner部分和
→ BF16返回A2A
→ 按owner Rank升序合并
```

- `1<=C<=256`，且 C 至少覆盖所有来源的 N；各 Rank 的通信配置必须一致。
- C 的上限是当前实现范围，不是 EP 算法或 NCCL 的固有限制。
- 当前 `restore_index` 为 `[P,N]`；固定 C 不意味着它的 shape 也固定。
- 缓冲和 plan 每轮仍有分配；GPU 内部排序、临时存储也需要计入资源成本。
- 基础版本采用当前 Stream 顺序执行，没有已验证的通信计算重叠。
- 当前 vLLM 入口限制 TP=2、DP=1/2，完整30B已运行的拓扑为 TP2/DP2/EP4；不能直接宣称支持任意八卡配置。

### 2.3 已验证与待完成

- 核心 EP=1/2/4 有正确性检查；相关用例对独立 Reference 做容差比较，对作者同算术路径做精确比较。
- 在 `gpu-server` 的4090环境运行过完整 Qwen3-30B-A3B BF16服务，完成短prefill、decode、长提示词分块和并发等检查。
- 合成完整EP层已经测量 EP=2/4、N=1/4/16/32/64/128/256、均匀/热点路由、eager/Graph；Graph更换输入及路由后有精确回放对照。
- vLLM 0.32 的decode Graph已做两层模型和完整30B的小规模功能检查，记录了实际回放计数。
- 2026-12-03已完成原版/简化版完整30B eager/decode-Graph的26种负载双轮矩阵，共768条最慢Rank样本；结果见[正式报告](reports/author-vs-simple-20261203/SUMMARY.md)。该历史eager对照保留，不再作为本轮优化目标。
- Prefill的torch.compile+PIECEWISE已在真实权重两层、TP1/DP2/EP2验证11种负载，compile与compile+Graph的96条完整词表logits精确一致，见[可行性报告](reports/prefill-piecewise-20261203/REPORT.md)。后续完整48层/EP4的原版与简化版compile＋PIECEWISE对照已完成，见[Prefill报告](reports/original-simple-prefill-20261203/REPORT.md)。
- Graph功能通过不等于Graph缓存管理、正常销毁和长期显存稳定性已经验证。

证据位置：`results/vllm-simple-4090-20261202/`，以及
`reports/author-vs-simple-20261202/data/`。其中 `data/exploratory/` 为探索性/未完成完整矩阵的结果，不能与正式配对数据混用。
results 目录沿用仓库忽略规则，复验前确认对应实体文件仍在。

基准脚本为规避捕获collective相关的历史销毁挂起风险，部分采用同步落盘后直接退出子进程的方式。
这只是基准退出方式；生产化前需要单独验证正常的Graph/通信组生命周期，不能把强制退出作为问题已修复的证据。

## 3. 开发顺序

```text
R0：冻结基线、补齐诊断与可复现测量
→ 按瓶颈选择 R4 元数据/搬运优化、R5 权重压缩 或 R6 通信计算流水线
```

用户于2026-12-03授权继续实现R4/R5/R6。三个方向分别显式启用、分别验证，保留独立基线，避免把通信、精度、流水线收益混到一次对照中。没有性能证据前默认沿基线执行。

## 4. R0：先让瓶颈和基线可信

### 要解决的问题

后端慢在 Host 发起、通信、专家计算、负载倾斜，还是 padding？没有分解就无法合理选择下一项优化。

### 工作内容

- 固定原版、简化版、Reference 和待优化实现的版本及源码校验信息。
- 记录 N/H/F/E/K/P/C、dtype、设备、软件版本、路由分布和随机种子。
- 保留 `ROUTER/DISPATCH/A2A_FORWARD/EXPERT/A2A_RETURN/COMBINE` NVTX范围。
- 统计有效Token/分支数、发送容量、padding比例、专家计数、最大/平均专家负载、实际通信载荷。
- 区分CUDA已分配/预留显存、Workspace实际占用、Graph持有内存和理论张量载荷。
- 统计分配次数、缓冲复用率、容量桶命中率和策略选择原因。

诊断统计不能在每次forward中通过 `.item()`/`.tolist()`强制回读GPU计数。
精确负载统计可在测试边界或采样诊断模式输出；性能主路径与验证落盘分开。

### 验收与交付

- 层级测量与整模型测量分开；两者分别说明包含哪些操作。
- 预热并排除JIT/初始化/捕获成本，原版与候选交替执行，分布式取最慢Rank。
- 报告中位数、分位数和原始样本，不仅保留一个加速比。
- TTFT、prefill区间、批次decode区间、请求TPOT有明确口径；混合prefill的区间不能称为纯稳态decode。
- 共享服务器出现占卡或负载变化时记录设备与时间，失败启动不计为性能样本，不混用不同卡组结果。

现成入口：`benchmarks/compare_moe_modes.py`、`benchmarks/compare_vllm_moe.py`。
第一项可执行任务是补齐公平基线，而不是直接宣布现有Kernel需要改写。

## 5. R1：独立 Workspace 复用（已取消）

2026-12-03用户决定撤销此优化。此前Graph性能收益未明确，显式scratch常驻约增加139MiB/卡。
删除独立缓存、纯workspace变体、CLI开关及相应专项基准；普通融合/量化前向临时分配，
捕获内存由CUDA Graph管理。图管理交由vLLM，流水线仅保留其必要双缓冲。
历史数据与删除前源码保留，不再把复用作为后续开发任务。

## 8. R4：元数据与Token搬运优化

测量确认Dispatch/专家重排/Combine占比较高后，再从以下候选中选择：

- 用计数、前缀和和稳定分桶减少通用排序或重复扫描。
- 复用一次规划产生的专家计数、offsets和Tile信息，避免相同信息被重复计算。
- 融合Token和权重搬运，直接写出正/逆映射；消除确实存在的中间缓冲或完整重排。
- 研究是否值得融合down写出与后续归约；先明确跨slot/owner的累加顺序和写者关系。

每项优化都保留独立Reference，逐字段核对ID、权重、origin、position、restore及专家边界。
保持稳定顺序、stride支持、dtype和空输入语义；不能用无序原子求和替换已有的浮点归约顺序后仍宣称精确相等。
融合减少launch或中间张量不保证更快，要测寄存器压力、并行度、搬运量和完整阶段延迟。

## 9. R5：Expert权重压缩，先做FP8存储/BF16计算

### 目标与边界

先研究W8A16：Expert权重以FP8 E4M3存储，按约定尺度在Kernel读取时反量化，再以BF16参与计算、FP32累加。
这是权重存储/访存优化，不等同于原生FP8 W8A8 GEMM。
先只处理Expert MLP，不同时量化Attention、激活、KV cache或路由权重。

### 推荐推进方式

1. 写清楚量化、裁剪、scale、NaN/Inf及舍入规则，先做独立PyTorch量化/反量化Reference。
2. 明确w13/w2及尺度布局；按输出行缩放的一种候选是w13尺度`[L,2F]`、w2尺度`[L,H]`，不是预先确定的最优方案。
3. 先验证显式反量化后的BF16 GEMM，再将反量化融合到优化Kernel读取路径。
4. 单层通过后接入权重加载与模型运行，保留原BF16路径作独立对照。

### 两层正确性标准

- 优化Kernel对“相同量化权重的反量化Reference”验证实现正确性。
- 量化模型对原BF16模型评估量化误差，不能要求有损量化后仍零误差。
- 同时看单层误差、完整logits、KL或其他明确分布指标、top-k一致性和生成结果；验收阈值在测量前确定。
- 保持SiLU、down加权和owner归约的数值契约；不把量化误差与归约顺序改变混为一谈。

### 性能与显存验收

报告量化权重、尺度、临时反量化缓冲、加载峰值和稳态显存。
若GPU上同时常驻原BF16权重与量化权重，不能仅凭FP8张量字节减少就宣布总显存减半。
比较不同N/路由的延迟与带宽，计入反量化成本；权重主体字节减半不代表模型总显存或推理延迟减半。

## 10. R6：通信计算流水线

后续2026-12-03大输入实验：在独立合成MoE forward中扩展到N8192，
EP2/RTX4090、Chunk2048的两次独立新进程配对复测，延迟约25.09→21.10ms（−15.9%），
同分块串行对照约24.79ms；Nsight Systems观察到通信与计算Kernel区间交叠。
完整扫描、失败/退化配置、资源适配与范围见[报告](reports/large-pipeline-20261203/REPORT.md)。
该结果不代表vLLM端到端收益，没有修改其调度预算。

仅在同步实现、缓冲生命周期和瓶颈测量稳定后推进。

### 建议从最小流水线开始

- 首先在准备阶段验证单个通信Stream与计算Stream的有限Chunk依赖，再捕获为Graph，验证换输入后的回放；性能主线为Graph。
- 优先按原始Token切Chunk，让同一Token的K个slot处于同一Chunk，便于保留已有归约边界。
- 根据全组来源规模确定一致的Chunk轮数；空Chunk也按协议参与，不能局部提前返回。
- 每个Chunk写清输入ready、通信完成、专家计算完成、返回完成、Combine消费完成及缓冲可复用时刻。
- 单缓冲依赖正确后再评估双缓冲；明确循环末尾drain，防止最后几个Chunk丢失或旧输出被覆盖。

### 验收

- 对同步Reference验证值、shape、dtype、device和元数据，覆盖非整Chunk尾部、空来源和高度倾斜路由。
- 分清CPU Work handle与GPU完成语义；避免过早wait、每Chunk全局barrier和热路径全局synchronize。
- 用`CHUNK_n_COMM`、`CHUNK_n_COMPUTE`等NVTX范围及Nsight Systems Timeline确认真实重叠。
- 同时报告总延迟、exposed communication time和overlap ratio，并写清计算公式和最慢Rank口径。
- 如果重叠存在但总延迟更差，也如实报告；内存带宽/SM竞争和额外Chunk开销都需要计入。

## 11. 公共接口、测试和故障处理约定

- 新增函数说明shape、dtype、device、contiguous/stride、Top-K是否展开、行顺序和元数据用途。
- 专家映射统一由topology负责，配置验证E能被P整除，不散落硬编码Rank和专家范围。
- 公共接口尽早校验；GPU数值校验与性能主路径合理分开，不因提速而删除必要契约。
- 所有参与Rank使用一致collective顺序；异常时保存rank-aware日志。
- 分布式执行中出现错误不能让单Rank盲目继续或切换后端；明确全组失败和引擎重建边界。
- Reference不依赖对应优化Kernel。新增优化优先添加能发现错位、旧数据或生命周期错误的最小测试。
- GPU条件不足时明确skip，CPU可测的布局逻辑保留独立测试，不伪造通过。
- Benchmark和正确性检查分离，性能报告同时保留输入、配置、源码版本和原始数据。

正确性至少覆盖：Top-1/2/8、不同N/H/F/E、空专家、单Token专家、空来源、全空、热点路由、非整Tile/Chunk尾部、桶边界和连续路由变化。
当前计算主线为BF16；涉及新精度时先保留FP32语义Reference，并明确各dtype的验收标准。

## 12. 后续开发任务建议

以原`ep_forward_simple`为默认BF16基线。对保留的融合、FP8、流水线分别验证和测量，
不重新引入独立workspace缓存。优先复习路由、排序、通信、Grouped GEMM与Graph边界；
只有Profiler证据明确的瓶颈才继续优化。

## 13. 进度与证据更新模板

后续每项开发使用以下格式记录，完成标准由实际证据决定，不以功能名是否出现在代码中决定：

```markdown
### 日期 / 任务编号 / 标题
- 要解决的问题、目标输入范围和基线：
- 当前状态：设计 / 实现中 / 正确性通过 / 性能待测 / 已验收
- 修改的接口、模块和关键布局：
- Reference与数值契约：
- Stream/Event/Work与缓冲生命周期：
- 实际测试命令和结果，包括skip与失败：
- Benchmark配置、原始结果路径和统计口径：
- 变化：延迟、字节、显存、分配、负载指标：
- Profiler证据及尚未解释的问题：
- 限制、回退/失败边界和下一步：
```

复用基线实现时保留来源和原对照；二次开发新增的设计、代码与验证结果单独记录。
简历描述从这些已完成的记录中提炼，不把框架已有能力、调用次数减少或理论可行性写成未经验证的自研性能收益。

## 14. 当前执行状态

2026-12-03用户授权执行本路线，并明确prefill采用torch.compile+分段Graph，decode采用完整Graph。此前“只记录不执行”的状态已结束。性能结论以相应测量报告为准，不据功能运行推断收益。R1、独立R2管理器和新增R3策略层已在后续按用户要求删除。

实验实现位于[experiments/workspace_reuse](experiments/workspace_reuse/README.md)，统一入口为[experiments/prefill_piecewise/run.py](experiments/prefill_piecewise/run.py)的`--mode hybrid --variant fused/fp8/pipeline`。原`ep_forward_simple`保留为BF16对照，不强制切换默认生产行为。

- R0：已有正式基线报告；新增各变体源码快照、Graph回放与显存记录。
- R1：按用户要求已删除，不再维护独立workspace缓存或纯复用变体。
- R2：已按用户要求删除自管Graph管理器，依赖vLLM的图管理，只保留后端兼容性检查。
- R3：额外策略层已按用户要求删除；直接沿用既有 `_tile_config()` 与既有固定容量规则。
- R4：本地ID转换、Token/权重/逆索引融合；保留原通用排序和独立metadata对照。
- R5：FP8行尺度Reference、分块量化、融合解量化/BF16 GEMM与可选权重存储替换；模型质量验收不能由小用例替代。
- R6：固定Chunk双slot与Stream/Event编排，Graph换输入数值检查；实际overlap与性能必须以后用Timeline验证。

本轮功能证据：EP2核心98条、扩展52条、合成Qwen六变体×11负载、四组完整logits对照共384条精确相等；TP2/DP1的pipeline及JSON Tile入口补测11负载、48条logits精确相等。CPU8项通过。自管Graph reset后双卡NCCL正常销毁通过；完整vLLM引擎关闭仍未验收。历史开发验证阶段未采集性能；用户随后提供GPU1/5/6/7并授权小规模测试，更新结果见[四卡功能与性能简测](reports/graph-backend-smoke-20261203/REPORT.md)。其中FP8早期真实尺寸失败已由SM89数值修复回归覆盖，见[量化回归](reports/quantization-sm89-20261203/README.md)。

上述为分阶段实验实现，最终通过数量、限制及未执行项以[开发验证记录](reports/backend-development-20261203/STATUS.md)为准。完整30B的全部新变体、正常退出、长期显存与性能提升尚未验收。
