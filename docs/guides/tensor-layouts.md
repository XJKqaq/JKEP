# JK-EP 简化 EP 前向：全部张量、布局与重排序复习手册

本文对应当前 [moe_simple.py::ep_forward_simple](../../jkep/model/moe_simple.py)。
范围是固定容量 NCCL、BF16、Token/目标 Rank 去重、融合 SwiGLU 这条路径。
输入已完成 Router/Top-K；本函数不计算 Attention、Router 或 vLLM 调度。

本文列出前向主体的全部命名张量、被忽略的计数输出，以及辅助函数中与布局有关的视图、
临时张量和 Kernel 内逻辑值。NCCL、PyTorch 分配器内部的私有缓冲不在范围内。
参数矩阵和专家输出用行结构及公式解释，不虚构未给定权重下的 MLP 数值。

## 1. 先记住维度和五种行号

### 1.1 维度符号

| 符号 | 含义 | 是否包含填充 |
|---|---|---|
| P | EP 组内 Rank 数，代码里的 `p` | 不适用 |
| E | 全局专家数 | 不适用 |
| L | 每个 Rank 的专家数，代码里的 `local`，E=P×L | 不适用 |
| N | 当前来源 Rank 的原始 Token 数，代码里的 `n`；不同来源可以不同 | 不包含 |
| H | Token 隐藏维，代码里的 `h` | 不适用 |
| F | 专家中间维，`gate_up_weights.shape[1]//2` | 不适用 |
| K | Top-K，代码里的 `k` | 每个唯一行仍保留完整 K 个槽位 |
| C | 每个来源发往每个目标的固定行容量，参数 `capacity` | 包含 |
| U | 接收唯一行缓冲容量，代码里的 `u=P*C` | 包含 |
| R | 为专家计算预留的分支行容量，本文记为 `R=U*K` | 包含 |
| B | 合成消息每行字节数，本文记为 `B=2H+8K` | 不适用 |
| BM | Grouped GEMM 的行 Tile 大小，代码里的 `block_m` | Tile 中可能有掩码行 |
| Q | plan 的行 Tile 表容量，`ceil(R/BM)+L-1` | 可能有无效尾部 Tile |
| BH | 搬运/归约 Kernel 每个 program 处理的隐藏维块宽，代码里的 `bh` | 最后块按掩码截断 |

当前简化入口要求 `1<=C<=256` 且 C 不小于所有来源的 N，所有 Rank 使用相同的 C/H/K/dtype。
H 为正偶数，保证 BF16 激活之后的 int32 ID 字段按 4 字节对齐。
库函数不协商各 Rank 的配置，调用方负责保持一致。

**U 不是有效唯一 Token 行数，R 也不是有效专家分支数。它们都是分配容量。**

### 1.2 五种不能混用的行号

| 行号 | 范围 | 指向什么 |
|---|---|---|
| 原始 Token 行 `t` | `[0,N)` | 当前来源卡的第 t 个 Token |
| 源端发送行 `r*C+q` | `[0,P*C)` | 发往目标 owner r 的段内第 q 个唯一 Token |
| 目标端接收行 `a=s*C+q` | `[0,U)` | 来自来源 s 的段内第 q 个唯一 Token |
| 接收端扁平 slot `f=a*K+slot` | `[0,R)` | 接收唯一行 a 的第 slot 条专家分支 |
| Expert-major 行 `j` | `[0,R)` | 稳定专家排序之后的第 j 行分支 |

这里 s 是来源 EP Rank，r 是目标/owner EP Rank，q 是唯一 Token 在固定段内的位置。
slot 始终表示该 Token 原来的 Top-K 槽位，范围 `[0,K)`。

```text
origin[j] = f                    Expert-major 行 → 原接收 slot
position[f] = j                  原接收 slot → Expert-major 行
origin[j] // K = a               该分支使用哪个接收唯一 Token
restore_index[r,t] = r*C+q       原始 Token 在 owner r 的返回部分和位置
```

`origin` 和 `position` 是彼此的逆置换；`restore_index` 是另一套“来源 Token/目标卡”映射。
它不是 origin 的逆置换，也不是按 Expert 排列的索引。

## 2. 从头到尾的张量清单

以下核心数据 Tensor 都在当前进程的同一 CUDA 设备上；明确标为视图的对象共享底层存储。
除接收视图和允许非连续的输入 ID/权重之外，主要输出缓冲均为连续行主序。

### 2.1 输入参数

| 张量 | Shape | dtype | 内部结构与含义 |
|---|---|---|---|
| `tokens` | `[N,H]` | BF16 | 第 t 行是原始 Token 向量；连续 |
| `expert_ids` | `[N,K]` | int32/int64 | `[t,slot]` 是全局专家编号，范围 `[0,E)`；未展开 Top-K |
| `routing_weights` | `[N,K]` | FP32 | 与 ID 逐槽位对齐的权重；尚未乘到向量上 |
| `gate_up_weights` | `[L,2F,H]` | BF16 | `[e,0:F,:]` 为本地专家 e 的 gate；`[e,F:2F,:]` 为 up |
| `down_weights` | `[L,H,F]` | BF16 | 本地专家 e 的 down 矩阵，按 `activation @ down[e].T` 使用 |

输入权重按专家均匀连续分片。目标 Rank=`global_expert_id//L`，本地编号=`global_expert_id%L`。
输入数值范围、有限性等由调用方在准备阶段用 `validate_inputs` 检查。

### 2.2 Dispatch 和第一次 A2A

| 张量 | Shape | dtype | 内部结构与用途 |
|---|---|---|---|
| `send_buffer` | `[P*C,B]` | uint8 | 每 C 行对应一个目标 Rank；每行依次是 BF16 Token、K 个 int32 ID、K 个 FP32 权重 |
| `restore_index` | `[P,N]` | int64 | `[r,t]` 是该 Token 在返回缓冲中属于 owner r 的行号；未选中该 owner 为 -1 |
| `_`，即打包函数的 `counts` | `[P]` | int32 | 每个目标实际使用的唯一行数；本前向忽略它，通信不回读计数 |
| `received_buffer` | `[P*C,B]` | uint8 | A2A 输出；每 C 行对应一个来源 Rank |
| `received` | `[U,H]` | BF16 | `received_buffer` 的激活视图，一行是一个来源 Token/当前 owner 对 |
| `ids` | `[U,K]` | int32 | 同一接收缓冲的专家 ID 视图；保留原 slot；无效为 -1 |
| `weights` | `[U,K]` | FP32 | 同一接收缓冲的权重视图；无效为 0 |

`uint8` 只是统一传输不同字段的字节容器，激活没有被量化成 INT8。

### 2.3 接收端专家重排与计算

| 张量 | Shape | dtype | 内部结构与用途 |
|---|---|---|---|
| `flat_ids` | `[R]` | int64 | `ids` 按唯一行优先、slot 次之展开后的全局专家编号 |
| `local_ids` | `[R]` | int64 | 有效 ID 映射到 `[0,L)`，无效仍为 -1 |
| `origin` | `[R]` | int64 | 稳定排序后的逆向查找表：Expert-major 行 j 来自原 slot `origin[j]` |
| `plan.offsets` | `[L+1]` | int64 | 本地专家 e 占用 `[offsets[e],offsets[e+1])`；前面可能有无效前缀 |
| `plan.tile_experts` | `[Q]` | int64 | 每个行 Tile 属于哪个本地专家；多余项为 -1 |
| `plan.tile_rows` | `[Q]` | int64 | Tile 在其专家段内部的起始行偏移，如 0、BM、2BM；不是全局行号 |
| `packed_tokens` | `[R,H]` | BF16 | Expert-major 输入；有效行 j 复制自 `received[origin[j]//K]` |
| `packed_weights` | `[R]` | FP32 | 原接收 slot 权重按相同 origin 排序，与 packed_tokens 对齐 |
| `activated` | `[R,F]` | BF16 | 每个分支经过 gate/up 和 SwiGLU 后的专家中间激活 |
| `weighted_branches` | `[R,H]` | BF16 | down 的 FP32 累加结果乘路由权重后再舍入；仍为 Expert-major |

`packed_tokens`、`activated`、`weighted_branches` 的无效前缀没有被计算或初始化，不能读取其值。
`packed_weights` 中对应的无效位置来自明确写零的权重字段，因此值为 0。

### 2.4 归约、返回和最终输出

| 张量 | Shape | dtype | 内部结构与用途 |
|---|---|---|---|
| `position` | `[R]` | int64 | origin 的逆置换：原 slot f 的输出在 Expert-major 的 `position[f]` 行 |
| `torch.arange(origin.numel(), ...)` | `[R]` | int64 | 临时序号 `[0,1,...,R-1]`，用于 `position[origin]=arange` |
| `owner_partials` | `[U,H]` | BF16 | 同一接收唯一行的有效 slot 按顺序相加；当前 owner 的部分和；全无效行为零 |
| `returned` | `[P*C,H]` | BF16 | 返回 A2A 输出；每 C 行是一个 owner 对当前来源卡的贡献 |
| `output` | `[N,H]` | BF16 | 用 restore_index 按 owner 升序合并，恢复原始 Token 顺序 |

### 2.5 非 Tensor 对象和布局临时量

`group` 是 NCCL ProcessGroup；`topology` 保存 E/P/EP rank；`stages` 管理 NVTX 范围。
`capacity/p/n/h/k/local/u/block_m/bh` 都是 Host 可知的整数，不是 GPU 计数张量。
`plan` 是一个容器，除三个 int64 张量外还包含整数 `block_m` 和 `num_rows=R`。

`ids.reshape(-1)`、`weights.reshape(-1)` 在源视图不连续时可能生成连续拷贝；不能一概认为 reshape 零拷贝。
本例中接收视图每行之间夹着其他字段，展平多行通常需要拷贝。
`ids.contiguous()` 为归约 Kernel 准备行主序 int32 `[U,K]`；若原张量已连续则可直接复用。
`packed_weights` 的 index_select 已产生连续结果，之后的 contiguous 通常不会再复制。
这些操作没有把数据传到 CPU。

### 2.6 辅助函数中的同名/别名与额外临时对象

- 打包函数里的 `buffer` 就是返回的 send_buffer；`restore` 就是 restore_index。
  `x_out [P*C,H] BF16`、`id_out [P*C,K] int32`、`w_out [P*C,K] FP32`
  是 buffer 的三个跨步视图，供打包 Kernel 写入；它们没有各自再申请一份载荷。
- `split_owner_rows` 内部的 `tokens/ids/weights` 是其参数 buffer 的视图。
  Python 局部变量 tokens 在此是打包/接收字段视图，不是原始输入 tokens 的别名。
- `split_owner_rows` 使用 `torch.empty((), dtype=dtype).element_size()` 获取元素字节数。
  默认设备未被修改时，这是一个临时零维 CPU Tensor，不读写 GPU 数据，不参与 MoE 计算。
- A2A 包装器的 `out` 就是调用方拿到的 received_buffer 或 returned，不是额外第三份输出。
- 融合 SwiGLU 包装器的 `out` 就是 activated；down GEMM 包装器的 `out` 就是 weighted_branches。
- Combine 包装器的 `output` 就是前向最后返回的 output。
- 向 Kernel 传入的 `expert_ids.contiguous()`、`routing_weights.contiguous()` 等，
  在原始输入不连续时会产生同设备临时拷贝；已有连续输入时通常直接复用原张量。

这些局部变量跨函数可能叫同一个名字，判断是否同一块数据要看调用时传入的实参和是否共享存储。

## 3. 贯穿全文的双卡例子

这是便于手算布局的小尺寸例子，不是性能 Benchmark，也不等同于调试脚本的默认输入。

```text
P=2，E=4，L=2，N0=N1=3，H=4，F=2，K=2，C=4
U=P*C=8，R=U*K=16，B=2H+8K=24 字节

Rank0 持有全局 Expert0、Expert1，本地编号分别为 0、1。
Rank1 持有全局 Expert2、Expert3，本地编号分别为 0、1。
```

### 3.1 Rank0 的原始输入

```python
tokens_0 = [                 # [3,4] BF16
    [1,  2,  3,  4],        # A，原始行 t=0
    [5,  6,  7,  8],        # B，原始行 t=1
    [9, 10, 11, 12],        # C，原始行 t=2
]
expert_ids_0 = [             # [3,2]
    [0, 1],                 # A 的两个专家都在 Rank0
    [1, 2],                 # B 分别去 Rank0、Rank1
    [2, 3],                 # C 的两个专家都在 Rank1
]
routing_weights_0 = [       # [3,2] FP32
    [0.6, 0.4],
    [0.3, 0.7],
    [0.2, 0.8],
]
```

### 3.2 Rank1 的原始输入

```python
tokens_1 = [                 # [3,4] BF16
    [13, 14, 15, 16],        # D，原始行 t=0
    [17, 18, 19, 20],        # E，原始行 t=1；字母 E 在此表示 Token 名
    [21, 22, 23, 24],        # F，原始行 t=2；字母 F 在此表示 Token 名
]
expert_ids_1 = [
    [0, 2],                 # D 分别去两个 owner
    [0, 1],                 # E 只去 Rank0
    [1, 3],                 # F 分别去两个 owner
]
routing_weights_1 = [
    [0.50, 0.50],
    [0.25, 0.75],
    [0.40, 0.60],
]
```

每卡 `gate_up_weights` 的形状为 `[2,4,4]`，`down_weights` 为 `[2,4,2]`。
例如 Rank1 的 `gate_up_weights[0]` 是全局 Expert2 的参数，不能当成全局 Expert0。
这些专家参数常驻拥有它们的卡；两次 A2A 不传专家参数。

下文 A/B/C/D/E/F 代表上面完整的 4 维向量；`⊥` 表示未初始化、禁止读取的填充向量。
为了便于读者辨认字段，合成缓冲用“向量 | IDs | 权重”展示；物理存储仍是 uint8 字节。

## 4. Dispatch：从原始 Token 到固定目标段

对应 `pack_token_owners_fixed_triton`。

### 4.1 先判断某个 Token 是否需要发往一个 owner

以 Rank0 向 owner0 打包为例：

```text
输入 ID：       [[0,1], [1,2], [2,3]]
owned：         [[1,1], [1,0], [0,0]]   每个 slot 是否属于 owner0
present：       [1,1,0]                 每个 Token 是否至少有一个 slot 属于 owner0
pos=cumsum-1：  [0,1,1]
实际写入：      A→段内0，B→段内1，C不写
```

`pos` 在 present=False 的地方也有整数，但那不是有效位置，写操作会用掩码跳过。
由 Token 前缀和分配位置，保持原始 Token 行的先后顺序。

```text
发送行号 = owner*C + pos
```

去重的身份是“当前来源卡的 Token 行 + 目标 Rank”。不同来源的 Token、不同原始行不相互去重，
即使数值相同也不合并；一个 Token 的多个 Expert 计算也全部保留。

### 4.2 Rank0 的 send_buffer

```text
行号  目标   Token   IDs        FP32权重
0     owner0 A       [ 0, 1]    [0.6,0.4]
1     owner0 B       [ 1,-1]    [0.3,0.0]
2     owner0 ⊥       [-1,-1]    [0.0,0.0]
3     owner0 ⊥       [-1,-1]    [0.0,0.0]
4     owner1 B       [-1, 2]    [0.0,0.7]
5     owner1 C       [ 2, 3]    [0.2,0.8]
6     owner1 ⊥       [-1,-1]    [0.0,0.0]
7     owner1 ⊥       [-1,-1]    [0.0,0.0]
```

同一个 A 发往 owner0 只留一份向量，但保留两个有效专家槽位。
B 需要发往两个不同 owner，所以仍有两份发送向量；两份的有效 slot 不同。
无效 slot 不挤到前面，原始 Top-K 槽位编号一直保留。

### 4.3 Rank1 的 send_buffer

```text
行号  目标   Token   IDs        FP32权重
0     owner0 D       [ 0,-1]    [0.50,0.00]
1     owner0 E       [ 0, 1]    [0.25,0.75]
2     owner0 F       [ 1,-1]    [0.40,0.00]
3     owner0 ⊥       [-1,-1]    [0.00,0.00]
4     owner1 D       [-1, 2]    [0.00,0.50]
5     owner1 F       [-1, 3]    [0.00,0.60]
6     owner1 ⊥       [-1,-1]    [0.00,0.00]
7     owner1 ⊥       [-1,-1]    [0.00,0.00]
```

### 4.4 restore_index 和 counts

```python
restore_index_0 = [         # [P,N0]=[2,3]，列依次是 A/B/C
    [ 0, 1,-1],            # owner0 的返回行
    [-1, 4, 5],            # owner1 的返回行
]
counts_0 = [2,2]            # 每个目标有效唯一行数

restore_index_1 = [         # [2,3]，列依次是 D/E/F
    [0, 1, 2],
    [4,-1, 5],
]
counts_1 = [3,2]
```

restore_index 以原始 Token 为列，因此是 `[P,N]`，不是 `[P,C]`。
C 决定其中保存的行号和发送容量，N 决定索引表的列数；padding 没有原始 Token，不需要列。
同一 P/N 下，改变路由只改变表里的值；只固定 C 并不能固定 restore_index 的大小。

### 4.5 每行的真实字节结构

本例每行 24 字节：

```text
字节 [0,8)：    BF16 tokens，4个数
字节 [8,16)：   int32 IDs，2个数
字节 [16,24)：  FP32 weights，2个数
```

因此 send_buffer 为 `[8,24] uint8`。输入 ID 可以是 int64，发送时明确转为 int32；
专家编号是整数，不涉及浮点舍入。权重仍为 FP32。

## 5. 第一次 A2A：目标段变为来源段

`equal_split_all_to_all(send_buffer, group)` 把每个来源的第 r 段发给 Rank r。
每个对端固定传 C 行。包括 self 段，所有 Rank 都必须调用同一 collective。

```text
received_buffer_r[s*C+q] = send_buffer_s[r*C+q]
```

重点：发送时第一层分段维度是目标 Rank，接收后第一层分段维度是来源 Rank。
Tensor 的 shape 没变，但行的含义已经变化。

### 5.1 Rank0 的 received / ids / weights

```text
接收行  来源    Token   ids        weights
0       Rank0   A       [ 0, 1]    [0.60,0.40]
1       Rank0   B       [ 1,-1]    [0.30,0.00]
2       Rank0   ⊥       [-1,-1]    [0.00,0.00]
3       Rank0   ⊥       [-1,-1]    [0.00,0.00]
4       Rank1   D       [ 0,-1]    [0.50,0.00]
5       Rank1   E       [ 0, 1]    [0.25,0.75]
6       Rank1   F       [ 1,-1]    [0.40,0.00]
7       Rank1   ⊥       [-1,-1]    [0.00,0.00]
```

### 5.2 Rank1 的 received / ids / weights

```text
接收行  来源    Token   ids        weights
0       Rank0   B       [-1, 2]    [0.00,0.70]
1       Rank0   C       [ 2, 3]    [0.20,0.80]
2       Rank0   ⊥       [-1,-1]    [0.00,0.00]
3       Rank0   ⊥       [-1,-1]    [0.00,0.00]
4       Rank1   D       [-1, 2]    [0.00,0.50]
5       Rank1   F       [-1, 3]    [0.00,0.60]
6       Rank1   ⊥       [-1,-1]    [0.00,0.00]
7       Rank1   ⊥       [-1,-1]    [0.00,0.00]
```

### 5.3 split_owner_rows 只是视图

`received_buffer` 是新的连续接收存储，`split_owner_rows` 在其中取三个视图：

```text
received：[8,4] BF16，stride=(12,1)
ids：     [8,2] int32，stride=(6,1)
weights： [8,2] FP32，stride=(6,1)
```

stride 的单位是对应 dtype 的元素，不是字节。例如相邻两行 Token 的起点相差 24 字节，
即 12 个 BF16 元素，因此 received.stride(0)=12 而不是 H=4。
这一步不复制载荷，不把数值转换成其他类型，只改变相应字节区域的解释方式。

## 6. flat_ids / local_ids：先展开 slot 元数据

```python
flat_ids = ids.reshape(-1).to(torch.int64)
local_ids = torch.where(flat_ids >= 0, flat_ids % L, -1)
```

当前只展开 ID 元数据；此时并没有把 Token 大向量先复制成 source-major 的 K 份。
扁平 slot 与唯一行的关系为 `f=a*K+slot`。

### 6.1 Rank0

```python
flat_ids_0 = [
     0, 1,   1,-1,  -1,-1,  -1,-1,   # 来源Rank0：A/B/pad/pad
     0,-1,   0, 1,   1,-1,  -1,-1,   # 来源Rank1：D/E/F/pad
]
local_ids_0 = flat_ids_0                # Rank0 的全局0/1恰好等于本地0/1
```

### 6.2 Rank1

```python
flat_ids_1 = [
    -1, 2,   2, 3,  -1,-1,  -1,-1,
    -1, 2,  -1, 3,  -1,-1,  -1,-1,
]
local_ids_1 = [
    -1, 0,   0, 1,  -1,-1,  -1,-1,
    -1, 0,  -1, 1,  -1,-1,  -1,-1,
]
```

`torch.where` 确保 -1 不会经取余变成有效专家。收到的有效全局 ID 应当属于当前 Rank，
此前打包和路由范围检查保证这一点。

## 7. origin：只排序索引，让同一专家的分支连续

```python
origin = torch.argsort(local_ids, stable=True)
```

argsort 默认升序；-1 排在最前。stable 保证相同专家内保留原接收 slot 的先后顺序。
这里产生的是一个排列索引，不会自动重排 received 或 weighted_branches。

### 7.1 Rank0 的完整 origin

```python
origin_0 = [
    3,4,5,6,7,9,13,14,15,   # 9个无效slot，j=0..8
    0,8,10,                  # 本地Expert0，j=9..11：A/D/E
    1,2,11,12,               # 本地Expert1，j=12..15：A/B/E/F
]
local_ids_0[origin_0] = [
    -1,-1,-1,-1,-1,-1,-1,-1,-1,
     0, 0, 0,
     1, 1, 1, 1,
]
```

### 7.2 Rank1 的完整 origin

```python
origin_1 = [
    0,4,5,6,7,8,10,12,13,14,15,  # 11个无效slot，j=0..10
    1,2,9,                        # 本地Expert0=全局Expert2，j=11..13：B/C/D
    3,11,                         # 本地Expert1=全局Expert3，j=14..15：C/F
]
```

一行对应一条分支，不是一个原始 Token。因此同一个 A/B 等名字在多个专家段中出现是正常的。

## 8. plan：专家区间和行 Tile 元数据

```python
block_m = _tile_config(tokens.dtype, R)[0]
plan = build_device_plan(local_ids, origin, L, block_m)
```

Tile 选择使用含 padding 的 R，不回读 GPU 有效行数。例子中 R=16，因此 BM=64。
Q=`ceil(16/64)+2-1=2`。

### 8.1 Rank0 的 plan

```python
plan.offsets      = [9,12,16]  # int64 [L+1]
plan.tile_experts = [0,1]      # int64 [Q]
plan.tile_rows    = [0,0]      # int64 [Q]
plan.block_m      = 64         # Python整数
plan.num_rows     = 16         # Python整数，包含padding
```

解释：

```text
[0,9)：   无效前缀，不属于任何专家
[9,12)：  Expert0 的3条分支
[12,16)： Expert1 的4条分支

Tile0：Expert0，专家段内偏移0，实际全局起点 offsets[0]+0=9
Tile1：Expert1，专家段内偏移0，实际全局起点 offsets[1]+0=12
```

每个 Tile 容量 BM=64，但只读写该专家区间内的有效行，其余行用掩码处理。
若某专家有 130 行、BM=64，它会有三个 Tile，tile_rows 分别为 0、64、128。

### 8.2 Rank1 的 plan

```python
plan.offsets      = [11,14,16]
plan.tile_experts = [0,1]
plan.tile_rows    = [0,0]
plan.block_m      = 64
plan.num_rows     = 16
```

**offsets[0] 不是必定为 0，它在这里还表示“跳过无效前缀之后的第一个有效行”。**
更一般的例子中，Q 可能大于实际有效 Tile 数，tile_experts 多余项为 -1，GEMM 直接跳过。
空专家满足 `offsets[e]==offsets[e+1]`，不产生有效 Tile。

## 9. packed_tokens / packed_weights：实际按专家搬运

### 9.1 向量搬运

```python
packed_tokens = torch.empty((R,H), dtype=torch.bfloat16, device=device)
# gather Kernel 对所有有效 Expert-major 行j执行：
packed_tokens[j,:] = received[origin[j]//K,:]
```

`origin[j]//K` 找到唯一行，`origin[j]%K` 是原 slot。
两个 slot 使用同一输入向量，所以向量读取只需要前者。
Kernel 使用 received 的实际行 stride，而不是假设它连续。

Rank0 的实际结构：

```text
packed行j  原slot=origin[j]  接收行=origin[j]//K  向量  本地专家
0..8       无效slot         不读取                ⊥     无
9          0                0                     A     0
10         8                4                     D     0
11         10               5                     E     0
12         1                0                     A     1
13         2                1                     B     1
14         11               5                     E     1
15         12               6                     F     1
```

Rank1 的实际结构：

```text
packed行j  原slot  接收行  向量  本地专家/全局专家
0..10      无效    不读取  ⊥     无
11         1       0       B     0 / Expert2
12         2       1       C     0 / Expert2
13         9       4       D     0 / Expert2
14         3       1       C     1 / Expert3
15         11      5       F     1 / Expert3
```

这里有实际复制。同一 Token 的多个本地专家分支会各拥有一份连续输入行。
与“先把所有 slot 展成 Token 再按专家搬运”相比，这里直接 gather 到最终 Expert-major 布局。

### 9.2 权重采用同一个排列

```python
packed_weights = weights.reshape(-1).index_select(0, origin).contiguous()
```

```python
packed_weights_0 = [
    0,0,0,0,0,0,0,0,0,   # 无效前缀
    0.6,0.5,0.25,         # A/E0、D/E0、E/E0
    0.4,0.3,0.75,0.4,     # A/E1、B/E1、E/E1、F/E1
]
packed_weights_1 = [
    0,0,0,0,0,0,0,0,0,0,0,
    0.7,0.2,0.5,          # B/E2、C/E2、D/E2
    0.8,0.6,              # C/E3、F/E3
]
```

这些十进制值用于说明对应关系；实际存储是相应 FP32 表示。
重排的是行/槽位，权重在此还没有乘到向量上。

## 10. activated：融合 gate/up + SwiGLU

```python
activated = grouped_gate_up_swiglu(packed_tokens, gate_up_weights, plan)
```

对 Expert-major 有效行 j，令 `e` 为其本地专家编号：

```text
x：[H]，等于packed_tokens[j]
W_gate：[F,H]，等于gate_up_weights[e,0:F,:]
W_up：  [F,H]，等于gate_up_weights[e,F:2F,:]

gate_fp32 = x @ W_gate.T     # [F]，FP32累加
up_fp32   = x @ W_up.T       # [F]，FP32累加
gate = BF16(gate_fp32)
up   = BF16(up_fp32)
silu = BF16(FP32(gate) / (1 + exp(-FP32(gate))))
activated[j] = BF16(FP32(silu) * FP32(up))
```

activated 的每一行仍对应同一个 Expert-major 分支，并没有恢复 Token 顺序。
本例形状 `[16,2]`，Rank0 有效行为 j=9..15，Rank1 为 j=11..15。

**融合版本没有分配完整的 `[R,2F] gate_up` 张量。**
gate/up 及 SiLU 的中间值在 Kernel 中处理，但数值舍入点仍显式保留。
所以“内存中没有 BF16 中间张量”不等于“省略了 BF16 舍入”。

## 11. weighted_branches：down 后加权

```python
weighted_branches = grouped_gemm(
    activated, down_weights, plan,
    output_dtype=torch.bfloat16,
    row_weights=packed_weights,
)
```

对有效分支 j：

```text
down_fp32 = activated[j] @ down_weights[e].T     # [H]，FP32累加
weighted_branches[j] = BF16(down_fp32 * packed_weights[j])
```

必须先乘 FP32 权重，再舍入为 BF16；不能先舍入未加权 down 结果，再认为数值完全相同。
输出 `[R,H]`，本例 `[16,4]`，行顺序仍是 Expert-major。

以下用 `Y(A,E0)` 表示 A 在全局 Expert0 的**已加权并已舍入 BF16**分支输出；
它已包含对应的 0.6 等路由权重，不是裸专家输出。

```text
Rank0 weighted_branches：
  j=0..8：⊥
  j=9：Y(A,E0)    j=10：Y(D,E0)    j=11：Y(E,E0)
  j=12：Y(A,E1)   j=13：Y(B,E1)    j=14：Y(E,E1)   j=15：Y(F,E1)

Rank1 weighted_branches：
  j=0..10：⊥
  j=11：Y(B,E2)   j=12：Y(C,E2)    j=13：Y(D,E2)
  j=14：Y(C,E3)   j=15：Y(F,E3)
```

## 12. position：origin 的逆置换

```python
position = torch.empty_like(origin)
position[origin] = torch.arange(origin.numel(), device=origin.device)
```

构造后满足：

```text
position[origin[j]] = j
origin[position[f]] = f
```

例子的完整结果：

```python
position_0 = [9,12,13,0,1,2,3,4,10,5,11,14,15,6,7,8]
position_1 = [0,11,12,14,1,2,3,4,5,13,6,15,7,8,9,10]
```

例如 Rank0 上 B 对应接收行 a=1，slot0 的扁平索引 f=2：

```text
position_0[2] = 13
weighted_branches_0[13] = Y(B,E1)
```

position 对无效 slot 也保存一个合法排列位置，但对应 weighted_branches 内容未初始化。
读取时必须同时检查 ID>=0，不能只凭 position 有值就读取。

## 13. owner_partials：恢复唯一行顺序并归约 slot

`_reduce_owner_kernel` 同时完成“按逆索引取分支”和“本 owner 内求和”。
没有先生成另一个 `[R,H]` 的 source-major 分支输出缓冲。

对接收唯一行 a：

```python
total = FP32_zero_vector(H)
for slot in range(K):                 # 原始slot升序
    f = a*K + slot
    if ids[a,slot] >= 0:
        j = position[f]
        total += FP32(weighted_branches[j])
owner_partials[a] = BF16(total)
```

这是语义伪代码；真实实现使用 GPU 掩码读取，无效 slot 贡献零。
这里不再乘 routing weight。每个唯一行的所有分支都属于当前目标卡，合并后仍只代表这个 owner 的贡献。

### 13.1 Rank0 的部分和

定义 `Q_A0=BF16(FP32(Y(A,E0))+FP32(Y(A,E1)))`，其他 Q 同理。
下表每个 Q 都是一个完整的 H 维 BF16 向量，零也代表 H 维零向量。

```text
owner_partials_0，shape=[8,4]：
  来源Rank0段：
    行0 Q_A0 = BF16(Y(A,E0) + Y(A,E1))   # 加法实际在FP32中按slot顺序执行
    行1 Q_B0 = Y(B,E1)
    行2 0
    行3 0
  来源Rank1段：
    行4 Q_D0 = Y(D,E0)
    行5 Q_E0 = BF16(Y(E,E0) + Y(E,E1))
    行6 Q_F0 = Y(F,E1)
    行7 0
```

### 13.2 Rank1 的部分和

```text
owner_partials_1，shape=[8,4]：
  来源Rank0段：
    行0 Q_B1 = Y(B,E2)
    行1 Q_C1 = BF16(Y(C,E2) + Y(C,E3))
    行2 0
    行3 0
  来源Rank1段：
    行4 Q_D1 = Y(D,E2)
    行5 Q_F1 = Y(F,E3)
    行6 0
    行7 0
```

owner_partials 已恢复接收唯一行顺序：输入 received 的第 a 行是谁，输出第 a 行就为谁保存本卡贡献。
它的 shape `[U,H]` 与 received 相同，但内部数值已经从输入激活变成专家加权部分和。

## 14. 返回 A2A：来源段变为 owner 段

```python
returned = equal_split_all_to_all(owner_partials, group)
```

每个 owner 把自己缓冲中的第 s 段送回来源 Rank s：

```text
returned_s[r*C+q] = owner_partials_r[s*C+q]
```

### 14.1 回到 Rank0 的 returned

```text
行0 Q_A0   ← owner0 计算的来源Rank0段
行1 Q_B0
行2 0
行3 0
行4 Q_B1   ← owner1 计算的来源Rank0段
行5 Q_C1
行6 0
行7 0
```

### 14.2 回到 Rank1 的 returned

```text
行0 Q_D0   ← owner0 计算的来源Rank1段
行1 Q_E0
行2 Q_F0
行3 0
行4 Q_D1   ← owner1 计算的来源Rank1段
行5 Q_F1
行6 0
行7 0
```

这时 returned 的行号重新对应本来源最初 send_buffer 的行号。
例如 Rank0 发送行4是 B→owner1，回来后行4就是 B 的 owner1 部分和。
但返回消息只含 BF16 向量，不再附带 ID/权重，行宽从 B 字节变成 `2H` 字节。

## 15. output：用 restore_index 恢复原始 Token 顺序

```python
output = combine_owner_partials_triton(returned, restore_index)
```

对当前来源的原始 Token t：

```python
total = FP32_zero_vector(H)
for owner in range(P):               # EP Rank升序
    row = restore_index[owner,t]
    if row >= 0:
        total += FP32(returned[row])
output[t] = BF16(total)
```

本例 Rank0 用自己的 restore_index：

```text
A：读取returned[0]，跳过owner1       → output_0[0] = Q_A0
B：读取returned[1]和returned[4]      → output_0[1] = BF16(FP32(Q_B0)+FP32(Q_B1))
C：跳过owner0，读取returned[5]       → output_0[2] = Q_C1
```

Rank1 同理：

```text
D：读取returned[0]和returned[4]      → output_1[0] = BF16(FP32(Q_D0)+FP32(Q_D1))
E：读取returned[1]                   → output_1[1] = Q_E0
F：读取returned[2]和returned[5]      → output_1[2] = BF16(FP32(Q_F0)+FP32(Q_F1))
```

最终 output 的 shape/dtype/device 都与输入 tokens 相同，行顺序恢复为各来源原来的 A/B/C 或 D/E/F。

## 16. 用一条 B→Expert2 分支串起全部索引

B 是来源 Rank0 的原始 Token t=1，Expert2 位于 owner1，本来在 slot1，权重 0.7。

```text
Rank0 输入：
  tokens_0[1] = B
  expert_ids_0[1,1] = 2
  routing_weights_0[1,1] = 0.7

源端打包：
  owner1段内q=0
  send行 = 1*C+0 = 4
  restore_index_0[1,1] = 4

第一次A2A到Rank1：
  来源s=0，所以接收唯一行a=0*C+0=0
  received_1[0] = B
  ids_1[0] = [-1,2]
  weights_1[0] = [0,0.7]

展开slot和专家重排：
  f = a*K+slot = 0*2+1 = 1
  flat_ids_1[1] = 2
  local_ids_1[1] = 0
  position_1[1] = 11，origin_1[11] = 1
  packed_tokens_1[11] = received_1[1//2] = B
  packed_weights_1[11] = 0.7

专家计算：
  activated_1[11] = B在全局Expert2的SwiGLU中间结果
  weighted_branches_1[11] = Y(B,E2)，已乘0.7并舍入BF16

目标卡归约：
  通过position_1[1]读回分支，写owner_partials_1[0] = Q_B1

返回A2A：
  returned_0[4] = owner_partials_1[0]

原始Token恢复：
  restore_index_0[1,1] = 4
  output_0[1]按owner顺序合并returned_0[1]与returned_0[4]
```

## 17. 哪些是共享视图，哪些发生真实搬运

| 操作 | 行为 | 是否跨卡 |
|---|---|---|
| pack 中的 `x_out/id_out/w_out` | 同一 send_buffer 的不同 dtype 视图 | 否 |
| `_fixed_owner_pack_kernel` | 真正写入唯一 Token、ID、权重、restore 和 padding 标记 | 否 |
| 第一次 `equal_split_all_to_all` | 从 send_buffer 到新的 received_buffer | 是，包含self段 |
| `split_owner_rows` | received/ids/weights 共享 received_buffer | 否 |
| `ids.reshape(-1).to(int64)` | 不连续时先密集化，再转换整数 dtype | 否 |
| `argsort` | 产生索引 origin，不自动搬运 Token | 否 |
| `_gather_rows_kernel` | 按 origin 真正复制向量至 packed_tokens | 否 |
| `weights...index_select` | 真正按相同排列重排权重 | 否 |
| 融合 gate/up+SwiGLU | 计算并写 activated，无全局 gate_up 缓冲 | 否 |
| down GEMM | 计算、加权并写 weighted_branches | 否 |
| `position[origin]=arange` | 构造逆置换，大小R | 否 |
| `_reduce_owner_kernel` | 按 position 读取分支，归约并写 owner_partials | 否 |
| 返回 `equal_split_all_to_all` | 从 owner_partials 到新的 returned | 是，包含self段 |
| Combine | 按 restore_index 读取并写 output | 否 |

前向每次仍会申请缓冲。形状固定不等于显存地址固定，也不等于自动复用同一块存储。

## 18. Kernel 内部逻辑值：不要误认为 Python 全局缓冲

### 18.1 固定容量打包 Kernel

`BN/BK/BH` 是打包 Kernel 的向量化块大小，BN/BK 为 N/K 向上取 2 的幂。
这里 BK 表示 slot 向量化长度，与 GEMM 的 K 维分块 BK 含义不同。

- `tok [BN]`、`slot [BK]`：当前扫描的 Token/slot 编号。
- `ids [BN,BK]`：加载的原始专家编号；与 Python 接收视图 ids 不是同一个对象。
- `owned [BN,BK]`：bool，每个 slot 是否属于当前 owner。
- `present [BN]`：bool，每个 Token 是否至少一个 slot 属于当前 owner。
- `pos [BN]`：int32，前缀和分配的段内位置。
- `rows [BN]`：int64，`owner*C+pos`，只有 present=True 的元素可以写入。
- `xv [BN,BH]`：当前隐藏维块的输入向量值，BF16。
- `wv [BN,BK]`：FP32 原始路由权重；输出时对不属于该 owner 的 slot 写零。
- `count`：int32 标量，当前 owner 的有效行数，写到 counts[owner]。
- padding 行只写 ID=-1 和权重=0，激活字节不初始化。

这些是 program 内逻辑向量/矩阵；编译器决定其寄存器、共享内存等具体实现，
不能据此认为每一个都对应一个独立的 Python CUDA Tensor。

### 18.2 plan Kernel

它根据排序后的 ID 边界进行二分搜索，生成 offsets 和 Tile 映射，避免 Host 回读计数。
内部的边界、专家计数、`ceil(count/BM)`、Tile 前缀等是设备端逻辑元数据。
最终跨 Kernel 保留的是 plan 的三个 int64 张量，而不是这些临时搜索向量。

### 18.3 GEMM / SwiGLU Kernel

普通投影每个 program 处理 BM×BN 输出块：输入块 BF16，权重块 BF16，`acc [BM,BN]` 为 FP32。
融合 gate/up Kernel 同时维护 gate 和 up 两组 FP32 累加器，再执行显式 BF16 舍入、SiLU、相乘。
down 的 acc 乘 FP32 `packed_weights` 后写 BF16。

注意 GEMM 函数参数中的 K 通常表示“矩阵乘法的输入/归约维”，分别是 H 或 F，
不能与前向的 Top-K 混淆。源代码里的相同字母要结合函数签名理解。

### 18.4 owner 归约与最终 Combine Kernel

- `row` 或 `token` 是一个 program 当前处理的唯一行或原始 Token。
- `cols [BH]` 是 H 维中的一块。
- `total [BH]` 是 FP32 累加向量。
- owner 归约遍历 K 个 slot，用 ID>=0 掩码读取；输出每个唯一行的 BF16 部分和。
- 最终 Combine 遍历 P 个 owner，用 restore>=0 掩码读取；输出原始 Token 的 BF16 结果。
- 两次归约都使用固定遍历顺序，没有用无序浮点原子求和替代。

## 19. 内存、固定大小和通信量速查

主要缓冲的逻辑载荷大小（字节，不含分配器额外开销）：

```text
send_buffer / received_buffer：各 U*(2H+8K)
restore_index：                8*P*N
counts：                       4*P
flat_ids / local_ids / origin / position：各 8*R
plan.offsets：                 8*(L+1)
plan.tile_experts / tile_rows： 各 8*Q
packed_tokens：                2*R*H
packed_weights：               4*R
activated：                    2*R*F
weighted_branches：            2*R*H
owner_partials / returned：    各 2*U*H
output：                       2*N*H
```

视图自身不再次拥有同等大小的载荷；reshape/contiguous/arange 等还可能产生临时存储。
以上不是总峰值显存估算，不能直接相加后当作 CUDA allocator 的 reserved memory。

本例每 Rank 的两次 A2A 发送缓冲载荷为：

```text
第一次：U*(2H+8K) = 8*24 = 192字节
返回：  U*2H       = 8*8  = 64字节
合计：256字节，包含self段和padding，不含协议开销
```

它不等于物理跨卡链路流量；self 段无需通过另一张卡。
去重减少有效重复向量，但固定容量仍发送 padding，不能拿有效行数代替实际固定传输行数。

P/C/H/K 不变时，send_buffer 的 shape 固定；restore_index/output 还依赖本来源 N。
更换路由不会改变这些 shape，只改变有效行、索引值、专家分布和计算结果。
N=0 的来源 restore 为 `[P,0]`、output 为 `[0,H]`，仍需参与两次 A2A；
它也可能接收并计算其他来源的 Token。
全局所有来源为空时，ID 全为 -1，GEMM 不处理有效专家行，owner 部分和为零，输出为空。

## 20. 最后按这张关系图复习

```mermaid
flowchart TD
    A["tokens [N,H] + expert_ids / routing_weights [N,K]"] --> B["去重并按目标 Rank 打包 send_buffer [P*C,B]"]
    B --> C["第一次 A2A：按来源 Rank 的 received_buffer"]
    B --> Z["源卡保留 restore_index [P,N]"]
    C --> D["共享视图 received [U,H] / ids、weights [U,K]"]
    D --> E["flat_ids → local_ids → stable argsort → origin [R]"]
    E --> F["plan：offsets + tile_experts + tile_rows"]
    E --> G["按 origin gather → packed_tokens [R,H] / packed_weights [R]"]
    F --> H["融合 gate/up + SwiGLU → activated [R,F]"]
    G --> H
    H --> I["down + FP32 路由加权 → weighted_branches [R,H]"]
    E --> J["逆置换 position [R]"]
    I --> K["按 position 读分支，按 slot 归约 → owner_partials [U,H]"]
    J --> K
    K --> L["返回 A2A → returned [P*C,H]"]
    L --> M["按 owner 顺序合并 → output [N,H]"]
    Z --> M
```

复习时逐项回答：

1. 当前行号指原始 Token、唯一接收行、扁平 slot，还是 Expert-major 行？
2. 当前向量是未计算输入、中间激活、已加权分支，还是 owner 部分和？
3. 当前排列是谁分段：目标 Rank、来源 Rank，还是本地 Expert？
4. 当前操作是视图、索引生成、真实搬运、矩阵计算，还是跨卡通信？
5. 无效位置的标记在哪里？能否读取该位置的向量？
6. 该分支是否已经乘过路由权重？下一步是否需要 BF16 舍入？

## 21. 源码定位与检查说明

- 完整编排：[moe_simple.py](../../jkep/model/moe_simple.py)。
- 打包、视图、gather、owner 归约、Combine：[dedup_triton.py](../../jkep/kernels/dedup_triton.py)。
- 两次等长 A2A：[all_to_all.py](../../jkep/distributed/all_to_all.py)。
- 专家映射：[topology.py](../../jkep/distributed/topology.py)。
- GPU plan、Tile、融合 SwiGLU、down：[triton_impl.py](../../jkep/kernels/grouped_gemm/triton_impl.py)。
- 运行与 F5：[SIMPLE.md](fixed-capacity-ep.md)。

文中的双卡布局例子用独立 Python 列表计算核对了打包、两端接收、origin、position、offsets、
packed_tokens 和 packed_weights。Y/Q 是专家运算的符号结果，不是本次例子的 GPU 实测数值。
既有简化前向的 EP=1/2 正确性验证与性能对照见 SIMPLE.md；本次编写复习文档不修改实现，
也不把文档例子当作新增性能或 Graph 验证结果。
