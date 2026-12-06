# Token–Owner去重、固定容量与合成消息：通信专项量化

2026-12-06，gpu-server，GPU0/1/2/3，4×RTX4090，EP4、无TP/DP。
H2048/E128/Top8/BF16，int32专家索引、FP32路由权重，BF16结果返回。
**本轮只测预打包通信的CUDA Graph回放，不包含打包、计数交换、Host回读、GEMM、
局部归约或完整vLLM引擎。** 原输入路由先在CPU生成，用于确定真实split和有效向量数；
通信内容为rank标记载荷，检查分发/返回方向与分段。详细限制见[METHOD.md](METHOD.md)。

## 可直接引用的普通均匀路由配置

每来源Rank N128，全组512个输入Token、Top8共4096个专家分支，Chunk不启用。
两个独立进程，第二次反转顺序，每候选每配置40样本；合并80个最慢Rank样本取中位数。

- **有效向量去重**：全组4096个分支输入向量→1856个唯一Token–Owner向量，减少
  **54.6875%**。每Token平均命中3.625个owner。这是逻辑有效向量，不包括padding。
- **相对无padding逐分支布局，计入当前固定owner padding后的API发送缓冲字节**：
  全组分发+返回32.03125MiB→16.125MiB，减少**49.6585%**，包括self段。
- **排除self的跨Rank逻辑发送字节**：25485600→12681216字节，减少**50.2416%**。
  这是应用层collective消息统计，不是PCIe物理线上字节计数器。
- **预打包通信Graph耗时**：无padding逐分支、分离消息 **1.585472ms** →
  当前固定owner、合成消息 **0.802736ms**，降低**49.3693%**。
  两个进程分别降低49.3057%和49.4815%，没有把counts回读额外算进基线。

这个延迟收益同时包含去重/owner返回布局以及合成消息；它不是“只消除counts同步”的
独立收益，更不是整层MoE或vLLM吞吐提高49%。实际实现还要执行打包和局部归约。

## 通信调用次数：5→4→2

源码可核对的旧变长逐分支路径：

```text
counts A2A + Token A2A + ID A2A + routing_weight A2A + result A2A = 5次
```

固定容量分离消息：

```text
Token A2A + ID A2A + routing_weight A2A + result A2A = 4次
```

固定owner合成消息（当前简化核心）：

```text
[BF16 Token | int32 ID | FP32 weight] A2A + BF16部分和A2A = 2次
```

因此相对旧变长源码，collective调用数5→2（减少60%）；相对固定分离消息，4→2
（减少50%）。**调用次数百分比不能当作通信耗时百分比。** 当前核心counts通信和
GPU计数Host回读均为0；仍会在GPU生成路由元数据和专家边界，不是“完全不计数”。
TP来源唯一归属属于适配层的另一问题，本轮没有TP，未量化TP重复输入去除的收益。

## 只合并消息，时间收益是多少

控制owner行数、容量、dtype、padding和总字节完全相同，只把分发的三次A2A合成一次。
以下为uniform、80样本中位数，时间包含分发+返回：

- N16：4次 **0.148480ms** → 2次 **0.131584ms**，降低**11.38%**。
- N128：4次 **0.828256ms** → 2次 **0.802736ms**，降低**3.08%**。
- N8192：4次 **45.465471ms** → 2次 **45.391743ms**，差约**0.16%**，收益很小。

三组实际发送字节减少都是0%。这说明减少launch/消息次数对小输入更有利；大消息
主要受字节量/传输布局制约，不能用“调用减半”宣传“通信时间减半”。没有锁频或
跨硬件重复，不把0.16%解释成普遍稳定的性能收益。

## 所有已测规模：均匀与hot都保留

主要对照为无padding逐分支4次A2A→当前固定owner合成2次A2A，均为通信Graph：

- N16 / uniform：0.254944→0.131584ms，降低48.39%；有效向量减少55.27%。
- N128 / uniform：1.585472→0.802736ms，降低49.37%；有效向量减少54.69%。
- N8192 / uniform：90.540012→45.391743ms，降低49.87%；有效向量减少54.60%。
- N16 / hot：0.503760→0.132032ms，降低73.79%；有效向量减少87.50%。
- N128 / hot：3.533824→0.803280ms，降低77.27%；有效向量减少87.50%。
- N8192 / hot：227.217834→45.353985ms，降低80.04%；有效向量减少87.50%。

各配置当前固定owner的总API发送字节相对无padding逐分支仍统一减少49.66%，
不是hot有效向量减少87.5%就代表当前固定容量的实际发送字节也减少87.5%。
hot向同一owner集中，变长链路和固定链路的瓶颈/消息分布不同，不能把hot时间收益
全部归结为总字节数比例。不要把最有利的hot结果当成真实模型普遍收益。

另测tight owner去padding和最坏容量fixed branch供诊断：
N128/uniform下，tight owner合成0.744368ms，当前fixed owner合成0.802736ms；
fixed branch分离5.874608ms。相对fixed branch的86.34%时间收益包含大量最坏容量
padding移除，不作为简历主要数字，避免用臃肿基线放大收益。

## 每个Rank究竟少发多少

N128/uniform，一次完整分发+返回中，发送API缓冲（含self）如下：

- Rank0：7.878906MiB→4.031250MiB，减少48.83%。
- Rank1：8.117188MiB→4.031250MiB，减少50.34%。
- Rank2：8.039062MiB→4.031250MiB，减少49.85%。
- Rank3：7.996094MiB→4.031250MiB，减少49.58%。

每个Rank的当前固定布局完全相同：分发2.031250MiB，返回2.000000MiB；
排除self后的合计逻辑发送量为3.0234375MiB。逐分支变长返回量因专家负载不同而波动。
只统计发送，不把接收再加一次导致全组双算。

来源侧有效Token–Owner计数（每行source，每列destination）：

```text
Rank0：[113,114,114,116]，共457，对比128*8=1024分支
Rank1：[114,117,121,111]，共463，对比1024分支
Rank2：[116,121,111,117]，共465，对比1024分支
Rank3：[117,121,121,112]，共471，对比1024分支
```

但当前每行仍预留4*128=512条消息，所以actual API容量不会随着457/463等计数缩小。
每条owner消息保留K槽位ID/weight，无效槽位-1/0；合成uint8只是按字节打包，未量化。

## 精度与简历文字建议

建议将原文中的两处因果关系修正：

1. TP+EP重复来源行通过来源归属解决，Token–Owner去重减少同目标卡的专家分支
   重复特征，两者分别表述。空Rank必须继续参与collective以维持调用顺序。
2. 写“在目标Rank用FP32进行路由加权与局部归约，以BF16返回owner部分和，保持
   既定舍入与归约顺序并通过Reference校验”，不笼统写“平衡精度损失”。

可用的简历版本：

> 通信优化与CUDA Graph适配：处理TP/EP来源行唯一归属与空Rank collective一致性；
> 实现Token–Owner去重、固定容量消息及目标端FP32加权局部归约，将BF16 Token、
> int32专家ID与FP32路由权重合并发送，省去counts交换和GPU计数Host回读，核心A2A
> 调用由变长基线5次降至2次。在4×4090、EP4、每Rank128 Token/Top8的均匀路由
> 通信专项中，有效特征向量减少54.7%，计入padding后总发送缓冲字节减少49.7%，
> 预打包通信CUDA Graph回放延迟由1.585ms降至0.803ms（约49.4%）。

篇幅有限可只留：

> EP4/Top8指定配置下，核心A2A调用5→2；计入padding后通信发送缓冲字节降低约49.7%，
> 预打包通信Graph回放延迟降低约49.4%。

面试时必须说明5→2为完整源码调用数；计时基线已排除counts交换，用提前确定的
split执行4次传输，测的不是5次动态完整前向。优化沿用JK-EP基线的部分与本人
新增/适配工作要如实区分，不能仅因简化代码或执行benchmark就声称原创全部算法。

## 正确性与实验范围

- 最小EP4传输检查：Top1/N1、Top2/N7、Top8/N7，含uniform/hot、空接收owner，
  五条协议所有rank验证分发数据来源、元数据精度和返回分段。
- 正式两进程6配置×5候选×80样本，共2400条最慢Rank通信样本；原始rank记录
  保存相同MAX后的样本，不能把4rank重复报告当作独立统计样本。
- 补充N128/8192、uniform/hot五候选，对固定地址发送内容做修改后再Graph replay，
  检查新值到达；该检查的3样本时间仅作功能日志，不混入正式80样本统计。
- 正式计时版本冻结在data/source；当前脚本额外加入换载荷回放验证，没有改变
  被计时的通信序列，最终验证源码另存`changed_payload_validation.py`。
- 本轮不证明模型输出数值、真实Prompt路由分布、量化质量、归约舍入误差、跨机性能，
  不采集新的Nsight overlap，也不宣称有通信计算重叠。

## 复现与原始数据

从jkep执行，GPU按实际空闲资源选择，使用该服务器已有Python环境：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=. OMP_NUM_THREADS=1 \
  /path/to/vllm/.venv/bin/python -m torch.distributed.run \
  --standalone --nproc-per-node=4 --max-restarts=0 \
  benchmarks/benchmark_owner_communication.py --output results/owner-comm-new-forward
# 第二个独立进程增加--reverse并使用新输出目录。
```

原始数据：`data/owner-communication-20261206/`，含全部rank JSON、两轮日志、
[实际命令/退出码](data/owner-communication-20261206/manifest.json)、
source源码及换载荷检查。汇总见[analysis.json](analysis.json)，
重算脚本见[analyze.py](analyze.py)，实验设计见[METHOD.md](METHOD.md)。

正式任务和补充检查结束后GPU进程退出；不恢复用户已明确释放的GPU0/1/2/3占位。
captured-NCCL沿用同步落盘后os._exit的测试边界，不宣称正常框架销毁已解决。
