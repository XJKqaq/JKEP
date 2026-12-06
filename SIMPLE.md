# JK-EP 固定容量 NCCL 学习版

逐张量、逐索引的复习说明见 [EP 前向张量与重排序手册](EP_FORWARD_TENSORS.md)，包含完整双卡例子。
完整 Qwen3-30B-A3B 的 vLLM 接入与 F5 说明见 [VLLM_SIMPLE.md](VLLM_SIMPLE.md)。
下一步优化与工程化方向见 [MoE 后端二次开发路线](MOE_BACKEND_ROADMAP.md)。

这份简化版面向 RTX 4090 等支持 BF16/NCCL 的 NVIDIA GPU。基线实现保留作对照；
学习入口只执行一条路径，不选择 Peer/TMA、变长 A2A、Expert Loop、返回 dtype 或 vLLM 后端。

## 从哪里开始读

- 单步入口：`test/debug_ep_forward.py`。
- 完整简化前向：`jkep/model/moe_simple.py::ep_forward_simple`。
- 基线 NCCL 编排：`jkep/model/deduplicated_moe.py::ep_forward`。
- 基线的固定容量打包、gather、owner 归约和 Combine Kernel：`jkep/kernels/dedup_triton.py`。
- 基线的 GPU plan、Tile 选择、融合 gate/up + SwiGLU 和 down GEMM：
  `jkep/kernels/grouped_gemm/triton_impl.py`。

简化前向直接列出基线的核心操作，复用本目录的 Kernel，不调用带后端切换的通用前向。
输入 Router/Top-K 由调试脚本准备，专家权重为带固定种子的小张量，无需真实模型或 vLLM。
与 course13 的 `ep_forward_simple` 分属不同进程使用的同名 `jkep` 包，不能在同一进程混合导入。

## 主线与布局

设 P 为 EP 组大小，E 为全局专家数，L=E/P 为每 Rank 专家数，N 为本来源 Token 数，
H 为隐藏维，F 为专家中间维，K 为 Top-K。专家放置为连续均匀分片，EP Rank r 持有
`[r*L,(r+1)*L)`。local rank 只用于选择 CUDA 设备，通信和专家映射使用组内 EP rank。

1. 原始输入：BF16 `[N,H]`，全局专家编号 `[N,K]` 和 FP32 路由权重 `[N,K]`。
2. 去重打包：同一来源的一个 Token 发往一个目标 Rank 只留一份向量。
   每目标固定 C 行，`C>=各来源最大N`，不能根据平均路由量缩小容量。
   唯一行保留 K 个原槽位，不属于目标卡的 ID/权重写成 -1/0。
3. 合成消息：连续 uint8 `[P*C,2H+8K]`，一行为 BF16 激活、int32 ID、FP32 权重。
   `restore_index [P,N]` 记录每个 owner/Token 的返回行，未选中的 owner 为 -1。
4. 第一次 NCCL `all_to_all_single`：等长分段，不交换实际路由计数。
   接收缓冲按来源 Rank 排列；三个载荷通过共享存储视图读取，无拆包拷贝。
5. Expert 重排：保留含 padding 的 `P*C*K` 个 slot，按本地专家编号稳定排序。
   原 slot 的 `origin//K` 指向唯一输入行，直接 gather 成 Expert-major 输入。
   GPU plan 的 offsets 跳过 ID=-1 的前缀，GEMM 不计算无效行。
6. 融合 gate/up + SwiGLU：直接产生 BF16 `[P*C*K,F]`，保留模型的各个舍入点。
7. down：FP32 累加，乘一次 FP32 路由权重，再写 BF16 分支结果。
8. owner 归约：根据逆置换读取 Expert-major 输出，按原 slot 顺序 FP32 相加，
   每个 Token/owner 部分和舍入成 BF16 `[P*C,H]`。不另写完整的分支接收顺序缓冲。
9. 第二次 NCCL `all_to_all_single`：每来源返回 C 行部分和。
10. Combine：按 EP Rank 升序读取各 owner 部分和，FP32 累加后写回 BF16 `[N,H]`。

两次 A2A 在所有 Rank 上调用顺序相同，空来源和全空输入也必须参与。
前向的 H/K/C/dtype 及均匀专家配置必须在各 Rank 一致；C 由调用方提供，不在函数内协商。
所有 Kernel 使用当前 CUDA Stream，后续操作按 Stream 顺序消费前面产生的元数据和缓冲。
没有自建旁路 Stream、CPU Work handle、跨轮持久工作区或路由缓存；没有已验证的通信计算重叠。
固定容量的 padding 也会传输，激活的 padding 内容未初始化，后续只能通过 ID 掩码跳过。

## 运行与单步

4090 服务器已放置调试代码：`/data/xujiankai/jkep1/jkep/test/debug_ep_forward.py`。
在 Remote SSH 打开的 `/data/xujiankai/jkep1` 工作区中，选择 F5 配置
**JK-EP：双 4090 调试固定容量 NCCL 前向**。解释器沿用
`/data/xujiankai/vllm/.venv/bin/python`；配置的 `CUDA_VISIBLE_DEVICES` 可按空闲卡修改。

前置：环境已有匹配的 CUDA PyTorch、Triton 和 NCCL。沿用本项目依赖环境；
核心调试不需要安装 `jkep` 的 vLLM 插件，也不需要 DeepEP、SM90/TMA 或模型权重。

```bash
cd jkep
# 两张可见 GPU；外部选择空闲的 4090，不在代码中写死物理设备号。
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  test/debug_ep_forward.py --tokens 4 --capacity 8 --top-k 2
```

在 `jkep/model/moe_simple.py::ep_forward_simple` 首行下断点，或在调试脚本调用处按 F11。
脚本默认进程组超时 1800 秒，暂停一个 Rank 时其他 Rank 可能在 collective 中等待。
`--timeout-seconds` 可调整超时。每个 Rank 都应连接调试器，避免只等待其中一个 Rank。

入口支持 EP=1/2/4（单卡把进程数改为 1），默认 E=8、H=32、F=48；启动后打印实际设备、
软件版本、seed 和配置。Reference 在调用方执行，不混入简化核心。

## 验证

```bash
# 无 PyTorch 也能检查 CLI；CUDA 数值测试会明确 skip。
python3 -m unittest checks.test_simple_forward -v
# 两张 GPU：真实 NCCL，简化版对基线固定容量路径精确相等，另对照独立 Reference。
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  -m unittest checks.test_simple_forward -v
```

数值用例覆盖 Top-1/2/8、两组 H/F、不等来源 Token 数、空来源、全空输入、单 Token、
热点 owner、256 Token 容量边界及连续调用更换路由；检查输出值、shape、dtype 和 device。
独立分布式及单 GPU 全权重 BF16 Reference 使用 atol=rtol=0.02；作者同 Kernel 的固定路径要求逐元素相等。
EP=1/2/4 使用不同进程数分别执行，不以单卡测试代替跨卡结论。

本地默认 Python 无 PyTorch/Triton，CLI 与静态检查在本地执行；实际 GPU 检查在上述
4090 服务器的匹配环境中执行。验证结果和性能对照见下一节。

实际结果：EP=1 和 EP=2 的 4 个测试方法全部通过；数值方法每 Rank 包含 36 组输入，
同时对照基线版本固定容量前向、独立分布式 Reference 和单 GPU 全权重 Reference。
双卡实际调试脚本也运行通过。EP=4 和 Graph replay 本轮未执行。

## 保持原版计算路径与性能对照

简化版复用基线 Kernel，没有用教学循环或 PyTorch MLP 替换优化计算。
原版生产调用的 `validate=False` 对应这里的准备阶段一次性 `validate_inputs`；
前向内只检查 Host 可知的布局，不新增 GPU 标量回读、同步或日志。
保留去重、固定容量、单消息分发、作者 Tile 表、融合 gate/up+SwiGLU、down 融合加权及有序归约。

独立对照脚本：

```bash
CUDA_VISIBLE_DEVICES=1,4 OMP_NUM_THREADS=1 JKEP_STAGE_TIMING=0 \
  /data/xujiankai/vllm/.venv/bin/python -m torch.distributed.run \
  --standalone --nproc-per-node=2 benchmarks/compare_simple_forward.py \
  --warmup 10 --repeats 40 --layers 4 --output results/simple-forward-new-run.json
```

实际测量为双 4090、EP=2、H=2048、F=768、E=128、Top-8、BF16；C=N。
计时前排除 JIT/初始化和输入校验；10 次预热、40 次 AB/BA 交替重复，每样本连续 4 次前向，
CUDA Event 计时后取最慢 Rank，再取重复中位数。完整区间包括分配及 CPU 发起间隙。
结果保存为 `results/simple-forward-4090-20261202-v1.json`（含原始样本）：

- N=1：原版 0.9530 ms，简化版 0.9425 ms，简化版/原版=0.9890。
- N=4：原版 1.0179 ms，简化版 1.0314 ms，比例=1.0132。
- N=32：原版 1.1953 ms，简化版 1.2034 ms，比例=1.0067。

本轮中位数差异在 -1.1% 至 +1.3%；共享 GPU 上其他任务会干扰测量，不能据此承诺所有输入
性能相同或宣称提速。该结果只比较同一 NCCL eager 路径，不代表整模型、Graph 或跨设备性能。
没有修改基线的 H100 Tile 阈值，也没有声称它们在 4090 上最优。

## CUDA Graph 边界

固定容量和合成消息布局保留了作者 Graph 路径的基础，数值校验已移到 eager 准备阶段。
F5 入口使用 eager，便于逐行查看 Python 中的张量与通信顺序，不包含 Graph 生命周期管理。
后续合成EP层已完成更换输入/路由后的Graph回放对照，vLLM也有小规模Graph功能检查；
完整性能矩阵及自管理Graph缓存尚未完成，当前状态与后续任务见 [二次开发路线](MOE_BACKEND_ROADMAP.md)。
