# W8A16 量化 + 通信计算流水线：8192 Token 正确性验证

2026-12-04，gpu-server，RTX4090 / SM89，PyTorch2.13.0+cu129、Triton3.7.1。

## 结论

**模拟单层 MoE 在同时开启 W8A16、双缓冲通信计算流水线和 CUDA Graph 时，
所测 EP2/EP4/EP8、row/block scale 配置均通过正确性检查。**

长输入使用每个 EP 来源 Rank 8192 个有效 Token，H2048/F768/E128/Top8，
Chunk2048；两个 slot 交替处理四个 Chunk。EP8 的全局来源 Token 总数是65536，
不是“总共8192分到8卡”，也不是先前vLLM每DP8192经过TP切分的口径。

长输入共84条按rank的换输入Graph回放记录。每条与同量化权重的两条BF16对照
逐值一致，max_abs=0；独立Torch Reference对照全部通过，所有rank中的最大绝对差
为0.00390625，预声明容差为atol=rtol=0.02。小规模补充18条回放也全部通过。
合计102条回放、204项零容差基线比较，以及102项独立Torch比较。

相对**原始BF16权重**的单层输出，长输入各配置聚合相对L2差异约4.656%～4.665%，
余弦相似度约0.99891，RMSE约0.00302。这是随机模拟权重的量化损失统计；
它不属于后端实现的额外误差，也不是整模型质量或任务准确率下降百分比。

本轮不接vLLM、不调用torch.compile，不包含Attention、KV、LM Head和采样，
没有测性能或重新采集Nsight；因此验收范围是**组合后的模拟单层计算路径**。

## 实现变化

底层`core.py`、`pipeline.py`、`quantized_gemm.py`和`quantization.py`已经能组合使用，
本轮没有修改这些算法。启动前核对了本地与服务器对应源文件的SHA256一致。

只在[test/debug_moe_pipeline.py](../../test/debug_moe_pipeline.py)增加显式开关：

- `--quantization none`：原BF16默认行为。
- `--quantization row`：启动时按输出行量化成E4M3FN，FP32通道scale。
- `--quantization block --block-shape 128 128`：真实128×128块amax量化，尾块合法。
- `--measure-quantization-error`：另算同输入/路由的原BF16输出，单独报告量化损失。

权重/scale在capture前准备；流水线每个slot的专家计算读FP8权重，在Kernel内
乘scale、舍入BF16，再做BF16 dot和FP32累加。通信仍为BF16 Token、int32专家号、
FP32路由权重，返回BF16，不是FP8通信，也不是W8A8计算。

图捕获固定shape与地址。三次replay均通过copy_原地更新x、expert_ids和routing_weights，
重新生成路由相关metadata；不是只对同一个输入反复执行。没有更新权重地址或scale地址。

每rank完整专家集合为`[rank*L,(rank+1)*L)`，L=128/EP；无TP/DP子组，WORLD为EP组。
各rank同顺序执行固定容量NCCL分发和返回；空来源的补充用例也进入全部collective。

## 三层正确性对照

每次Graph replay的输出都检查值、shape、dtype、device及有限性：

1. **同Chunk BF16解量化流水线**：同一个双slot/Chunk/Tile，用Torch显式解量化
   生成BF16权重，绕开FP8 Kernel。要求atol=rtol=0，隔离权重读取与计算路径。
2. **整批BF16解量化前向**：不使用ChunkPipeline，要求atol=rtol=0，另验证分块、
   双缓冲和输出恢复是否引入额外错误。
3. **独立Torch/NCCL Reference**：`reference.ep_forward_reference`不依赖优化Kernel，
   使用同一份显式解量化权重；atol=rtol=0.02，记录实际差异，不要求不同GEMM实现逐值一致。

前两项的“完全相同”是相同量化权重的实现对照，不代表FP8相对原BF16无量化损失。

## 长输入结果

以下每个来源N均8192，Chunk2048，三次换输入replay/rank，全部保持独立Torch对照。
量化损失按该配置所有rank和三次replay的平方和聚合，不对单个近零元素取相对误差。

- EP2 / row：6条回放，两个BF16基线max_abs=0；Torch最大差0.00390625；
  原权重输出相对L2差4.6581%，cosine=0.99891462。
- EP2 / block128×128：6条回放，两个BF16基线max_abs=0；Torch最大差0.001953125；
  相对L2差4.6648%，cosine=0.99891148。
- EP4 / row：12条回放，两个BF16基线max_abs=0；Torch最大差0.0029296875；
  相对L2差4.6571%，cosine=0.99891507。
- EP4 / block128×128：12条回放，两个BF16基线max_abs=0；Torch最大差0.0029296875；
  相对L2差4.6635%，cosine=0.99891213。
- EP8 / row：24条回放，两个BF16基线max_abs=0；Torch最大差0.0029296875；
  相对L2差4.6557%，cosine=0.99891573。
- EP8 / block128×128：24条回放，两个BF16基线max_abs=0；Torch最大差0.001953125；
  相对L2差4.6610%，cosine=0.99891327。

量化损失统计公式：

```text
relative_l2 = sqrt(sum((Y_quant - Y_original_bf16)^2) / sum(Y_original_bf16^2))
RMSE        = sqrt(sum((Y_quant - Y_original_bf16)^2) / 元素总数)
cosine      = sum(Y_quant * Y_original_bf16) / (||Y_quant||2 * ||Y_original_bf16||2)
```

没有设置模型质量验收阈值。不同EP配置按rank种子构造本地专家，跨拓扑的整体
随机权重并不相同；不能利用这些数字推断“EP越大量化误差越小”。

## 小规模补充与CPU检查

先运行EP2小输入后再进行长输入：

- 来源(32,32)、Chunk8、H64/F96/E8/Top2，row scale。
- 来源(0,19)、Chunk8、H66/F95/E8/Top8，block17×19，覆盖空来源、Token尾块和权重尾块。
- 来源(32,32)、Chunk8、Top1，全部路由owner0，覆盖空owner和集中负载。

每组3次replay/rank，18条记录均通过两条严格对照和独立Torch Reference。
服务器`python -m unittest checks.test_moe_debug_entries -v`的3项CPU检查通过，
包括block量化舍入/零块/尾块、唯一Top-K和来源归属、误差统计的解析值与零行处理。
本地无Torch，仅执行CLI帮助与5个变更Python文件的语法检查。

## 直接调试与复现

服务器项目目录：`/path/to/JK-EP`。
VS Code新增“MoE量化+流水线：模拟前向 + CUDA Graph”，默认仍用N32/Chunk8方便单步。
图外预热可以跟入Python，Graph replay不会重新执行Python循环。

单独复现长输入，选择空闲GPU并使用新的输出目录：

```bash
cd /path/to/JK-EP
export PYTHONPATH=. OMP_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=/path/to/vllm/.venv/bin/python
CUDA_VISIBLE_DEVICES=0,1 "$PY" -m torch.distributed.run --standalone --nproc-per-node=2 \
  test/debug_moe_pipeline.py --quantization row \
  --tokens 8192 --chunk-size 2048 --hidden-size 2048 --expert-hidden-size 768 \
  --num-experts 128 --top-k 8 --pipeline-budget-mib 4096 \
  --measure-quantization-error --output results/quantized-pipeline-new
```

换为`--quantization block`复现128×128块scale；改CUDA_VISIBLE_DEVICES及nproc可选EP4/8。
`--pipeline-budget-mib`只约束双slot显式张量，不包含权重、Graph池和Reference临时张量。
为了检查，入口同时保留原BF16、FP8、显式BF16解量化权重，不代表量化部署的最小显存。

本次完整命令与脚本：

```bash
"$PY" reports/quantized-pipeline-20261204/run_suite.py \
  --root "$PWD" --phase small --output "$PWD/results/quantized-pipeline-small-new"
"$PY" reports/quantized-pipeline-20261204/run_suite.py \
  --root "$PWD" --phase long --output "$PWD/results/quantized-pipeline-long-new"
```

驱动逐任务检查目标GPU没有计算进程，不终止他人任务，进程超时只清理本次任务进程组。
各测试沿用captured-NCCL学习脚本落盘、同步后`os._exit`的退出边界，未验证引擎正常关闭。

## 证据与后续范围

- [小规模命令/退出码](data/quantized-pipeline-20261204-small-v1/manifest.json)。
- [8192规模命令/退出码](data/quantized-pipeline-20261204-long-v1/manifest.json)。
- [完整误差汇总](analysis.json)、[离线核验脚本](analyze.py)、[执行驱动](run_suite.py)。
- `data/`各目录保留逐rank JSON、stdout/stderr日志、源码快照及SHA256。
- 服务器同名结果位于项目的`results/quantized-pipeline-20261204-{small,long}-v1`。

本次9个torchrun任务退出码均为0，未发生OOM，结束后不恢复GPU占位程序。
资源查询记录见[结束状态](data/resources-final.json)。

当前vLLM实验执行器仍分别提供fp8与pipeline variant；这次只验证了底层组合的模拟
单层入口，尚未完成真实48层模型的“量化+流水线”整体验证、量化质量评估或组合性能测量。
