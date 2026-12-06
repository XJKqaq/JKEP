# 通信收益的口径与对照

本实验只测固定来源路由规模下、已打包载荷的NCCL分发+返回通信。不是MoE完整前向，
不是vLLM端到端，也不包含CUDA Graph准备、打包、GEMM、局部归约和TP通信。

## 数据与通信布局

4×RTX4090，EP4，无TP/DP组。H2048、E128、Top8；N为每来源Rank的Token数。
CPU固定种子617+source生成随机分数，再无放回选择不同专家；hot只在owner0的专家中
选择，仍不重复同一专家。统计每个source→destination的分支数和唯一Token–Owner数。

实际发送载荷用预先构造的rank标记替身，不执行专家计算。Token/结果为BF16、
ID为int32、路由权重为FP32。标记内容用于验证接收来源、分段、dtype和返回方向。
NCCL传输字节与shape/dtype/split有关，这个替身用于隔离传输，不充当MoE语义正确性证明。
MoE算法本身已有独立Reference回归，本次不重定义其精度标准。

五个候选：

- `branch_tight_separate`：每分支一份特征，Token/ID/weight分开发，BF16逐分支结果返回。
  路由计数提前在CPU确定，按真实split通信，无padding；4次A2A。
- `branch_fixed_separate`：每目标最坏容量N×K，即所有分支可能发往同卡。图内不读计数，
  含padding；Token/ID/weight分开发+结果返回，4次A2A。
- `owner_tight_packed`：按实际唯一Token–Owner行数通信，ID/weight保留K个slot，合成消息
  分发并返回BF16 owner部分和；无padding，2次A2A。不是当前产品的固定容量路径。
- `owner_fixed_separate`：每目标容量N，唯一行特征/全K槽位ID/权重分开发+部分和返回，
  4次A2A。与下一项传输字节数完全一致，隔离合并消息的调用开销。
- `owner_fixed_packed`：当前核心的容量和消息协议，每目标容量N，uint8消息中含
  BF16[H]+int32[K]+FP32[K]，BF16[H]部分和返回；2次A2A。

当前旧变长逐分支源码另有1次counts A2A及`tolist()`回读，故源码路径调用数为5次。
本实验不把动态计数交换强行放进Graph，不测其Host等待时间。
`branch_tight`的split预知，因此比完整动态基线少counts开销，但也不能在路由变化后
继续沿用旧split图；它是通信专项的受控下界，不能称作已完成动态Graph适配。

固定逐分支与固定owner的容量保证都按任意路由最坏情况取值，不给基线故意使用更大
容限。另一方面，若只比较固定逐分支的巨大padding，容易放大收益，因此主要另报
无padding逐分支与当前固定owner的对照。固定容量owner仍可能比tight owner传得更多。

## 两种“减少”不能混淆

对source s，分支向量数为N_s×K，唯一有效owner向量数U_s为每个Token实际命中owner数
的总和。有效特征/返回向量的逻辑减少比例为1−sum(U_s)/sum(N_s×K)。

但当前协议固定每目标容量C=max(source rows)，整个组API分发向量容量为P²C，返回也
为P²C。N_s都等于N时，实际API缓冲字节为：

```text
逐分支无padding：P*N*K*(4H+8)
固定owner合成： P*P*N*(4H+8K)
```

以上4H来自一次BF16[H]分发和一次BF16[H]返回；8来自int32 ID+FP32weight。
owner每条唯一行仍保留K槽位元数据，因此owner元数据不能也按特征向量的比例缩减。
EP4/Top8/H2048的总API发送字节减少为49.6585%，均匀和hot都相同，因为固定容量
与有效路由无关。EP8/Top8未必省实际字节，不能外推“任意EP规模通信减半”。

统计同时包含`total_send_bytes`（含self段）和`interrank_send_bytes`（排除self）。
后者是collective跨rank逻辑消息字节，不是PCIe物理计数器，包含实现协议的padding，
不能用它宣称硬件链路实际线上字节或有效带宽。

每rank发送量=该rank作为来源的分发量+它作为owner向各来源返回的量。均匀路由也
有接收负载波动，因此变长逐分支的每rank总量不必完全相等；固定owner每rank相同。
两者都是发送字节，不再额外加一遍接收字节，以免双算整个组通信量。

## 时间与实验顺序

所有候选提前分配、预热并捕获CUDA Graph。计时每次只回放通信图，不包含任何GPU
布局/专家计算，也不在图内做全局同步。每个样本在测量边界同步，以CUDA Event计时，
跨4rank取MAX；分发和返回连在一起测，没有把两个单项中位数相加。

每候选预热8次，每配置40次配对重复；两个独立torchrun进程，第二轮反转配置和候选
顺序，轮内轮转/反序候选，合并后80个最慢Rank样本取中位数。分别保留每轮结果和
全部样本，不挑最好的一次。没有锁定显卡频率，不给出生产p99或跨硬件保证。

不包含counts回读的耗时，不能把通信结果写成“消除Host等待使整层加速X%”。
不测通信计算重叠，不声称减少了多少exposed communication或overlap ratio。
固定slot的预打包标记传输检查不等价于真实模型路由分布的任务评测。

## 简历文字的边界

“TP来源行唯一归属”与“Token–Owner去重”是两层：前者避免复制的TP输入重复发送，
后者避免同一来源Token在同一个目标owner的多个专家之间重复发送特征。
不能把两者比例相乘后当成实测吞吐。

建议写“目标Rank进行FP32路由加权及局部归约，以BF16返回owner部分和，保持既定
舍入与归约顺序并通过Reference验证”，不写含义不明确的“平衡数据精度损失”。
本轮通信替身测试不新增浮点MoE精度结论。
