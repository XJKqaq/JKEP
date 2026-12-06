# 从真实 vLLM 引擎跟进自定义 MoE 后端

**服务器断点已预设：**选择 **真实Qwen3-30B：预设断点（固定源码副本）**，
即可使用已加入VS Code的12个学习断点（9个默认启用）。这套入口使用固定源码副本，
无需手动跟随每次新目录设置断点；详情见[预设断点说明](tools/vscode_moe_breakpoints/README.md)。
原有自动生成新目录的入口继续保留，下面初始化流程和各断点解释同样适用。

2026-12-05。入口：[test/debug_vllm_engine.py](test/debug_vllm_engine.py)。
本次学习加载完整Qwen3-30B-A3B真实48层权重，使用vLLM0.32引擎调度、Attention、KV和
采样；仅将MoE执行接到自己的Runner和EP前向。不启动HTTP服务，直接从Python发请求，
更容易观察模型初始化与计算调用栈。

## 1. 先启动最容易理解的原始简化链路

服务器：`gpu-server`；VS Code Remote SSH打开：

```text
/path/to/JK-EP
```

选Python解释器`/path/to/vllm/.venv/bin/python`，Run and Debug选择：

**真实Qwen3-30B：vLLM引擎 → 自定义MoE（compile+Graph）**

调试配置会询问Python绝对路径，默认是上述已验证的服务器环境；不再依赖
`${env:HOME}`展开，避免某些VS Code会话将其变成`/vllm/.venv/bin/python`。
若旧会话仍保留错误解释器，可执行`Python: Select Interpreter`手动填写上述路径，
再用`Developer: Reload Window`重新加载。选择本节的新引擎配置；旧API服务配置仍保留。

F5后填写真实权重路径、四张空闲GPU和variant。先选`base`，对应熟悉的
`ep_forward_simple`；先学清框架接口，再选`pipeline`或`fp8`分别跟入已有扩展。
`subProcess=true`、`justMyCode=false`允许debugpy跟入torchrun worker与vLLM源码。

默认权重路径是`/path/to/models/Qwen3-30B-A3B`。
首次预检GPU3/5/6/7空闲，但GPU3随后被新任务占用，首次启动在显存预检退出；
后续改用GPU4/5/6/7。入口会把nvidia-smi编号转换成UUID并检查计算进程，拒绝已忙的卡；
预检无法原子预留GPU。不要把历史空闲状态当作以后启动时的保证，入口不会退出其他人的进程。

终端启动等价命令：

```bash
cd /path/to/JK-EP
export PYTHONPATH="$PWD:$PWD/.packages" OMP_NUM_THREADS=1
/path/to/vllm/.venv/bin/python test/debug_vllm_engine.py \
  --model /path/to/models/Qwen3-30B-A3B \
  --gpus 4,5,6,7 --variant base --output results/debug-engine-new
```

结果目录必须是新目录。不指定output则自动生成带北京时间戳的新目录。
`--dry-run`只打印参数，不创建目录、不加载vLLM或使用GPU。

## 2. 配置与请求是什么

- 四卡TP2/DP2/EP4，PP1，完整BF16模型；没有dummy权重，没有CPU权重卸载。
- Attention的两个TP组分别协作，MoE专家分布到四个EP Rank，每卡持有32个完整专家。
- 调度预算每DP128 Token，max_num_seqs8、max_model_len1024，KV512MiB/卡。
- Prefill：torch.compile + PIECEWISE CUDA Graph。
- Decode：FULL CUDA Graph；组合模式为FULL_AND_PIECEWISE，捕获桶4/16/128。
- 每个DP副本运行一条128 Token Prompt、生成1 Token，再运行4条128 Token Prompt、
  各生成8 Token。请求是明确Token ID列表；未启用detokenize，不拿随机Token提示词
  生成的文本评价模型质量。
- 一次请求预热，再一次功能记录；不采集性能样本，加载/编译/捕获不作为稳态性能。

调度预算128是为了方便观察，不是长Prefill的性能最优配置；四请求Prompt会被调度器
分成多步，这与MoE内部Chunk不是同一个概念。pipeline variant的内部Chunk默认16，
来源行数由TP/SP和调度元数据决定。

## 3. 后端怎样装进引擎

初始化阶段：

```text
debug_vllm_engine.main
  → experiments/prefill_piecewise/run.main
      复制jkep到本次output/source，保存改动与command.json
      → torchrun启动四个probe-worker.py
          → 定义PiecewiseProbeRunner（继承SimpleEPRunner）
          → install_runner(PiecewiseProbeRunner)
              → prepare_runtime，取得vLLM的qwen3_moe模型模块
              → 包装该模块的FusedMoEFactory，填入runner_cls
          → LLM(**options)
              → 引擎建立通信组、加载模型、构造48个MoE层
              → 每层FusedMoEFactory创建注入的Runner
              → vLLM继续负责专家权重加载与分片
```

这里通过Python中模型模块的工厂引用注入，没有改服务器site-packages中的vLLM源码。
离线学习入口显式调用`install_runner`；HTTP服务的`jkep_simple`插件则在插件加载时
调用同一安装函数。两者接入位置相同，不要以为这个入口必须靠插件自动发现才会生效。

普通jkep的配置检查仍限制原教学模式；实验驱动只在独立源码副本中放开已验证的
compile/PIECEWISE配置检查，改动保存为`guard-only.patch`，没有改MoE数学算法。
所以这条compile调试路径使用的Runner类名是`PiecewiseProbeRunner`。

请求计算阶段：

```text
LLM.enqueue / wait_for_completion
  → vLLM Engine调度 -> ModelRunner -> Qwen3 Transformer
      → Attention、残差、归一化
      → Qwen3MoeSparseMoeBlock.forward
          → self.experts(hidden_states=..., router_logits=...)
              → PiecewiseProbeRunner.forward
                  → vLLM MoE custom op / _forward_entry
                      → PiecewiseProbeRunner._forward_impl
                          → JKEPRunner.forward
                              → SimpleEPRunner.forward_ep
                                  → route_tokens：原生Gate和Top-K
                                  → 来源行数/固定容量/本地权重
                                  → ep_forward_simple
                                      dispatch → NCCL A2A → expert GEMM
                                      → NCCL A2A → combine
                                  → 必要时恢复TP行布局
          → 框架完成需要的SP/TP行重组
      → 下一层 -> LM Head -> 采样 -> 引擎输出
```

编译器把MoE custom op视作有shape规则的边界；Python适配逻辑在首次执行、预热和
Graph捕获时运行。后续Graph replay直接执行GPU图，不会逐层重新进入Python断点。
要观察接入细节，在初始化/预热/捕获阶段下断点即可，无需改成eager。

## 4. 断点要下在实际执行的源码副本

入口会打印本次`output`、`worker`、`runner`、`core`和`log`绝对路径。
实际加载的是：

```text
<output>/probe-worker.py
<output>/source/jkep/integration/plugin.py
<output>/source/jkep/integration/runner.py
<output>/source/jkep/integration/simple_runner.py
<output>/source/jkep/model/moe_simple.py
```

**仅在项目根目录jkep里下断点，可能不会命中副本代码。** 推荐首次F5前先在
项目的`experiments/prefill_piecewise/run.py`中`subprocess.Popen(...)`那一行下断点。
暂停时副本已经生成，但四个worker尚未启动；此时打开打印出的副本路径，设置下面的
断点，再继续启动worker。断点行也可通过函数名定位，避免行号随后变化。

1. `probe-worker.py`的`install_runner(PiecewiseProbeRunner)`：F11进入工厂包装，
   理解runner_cls如何替换原生执行器。再到`llm = LLM(**options)`观察引擎初始化。
2. 副本`plugin.py::factory`：观察Qwen模型每次构造专家层时传来的num_experts、
   top_k、hidden_size、intermediate_size，以及新增的runner_cls。
3. 副本`simple_runner.py::forward_ep`，在`local, routing = ...`之后：看
   hidden_states、local、routing.expert_ids和routing.routing_weights。
4. 同函数调用`ep_forward_simple(...)`之前：看sizes、capacity、up/down，F11进入
   已经学过的Token搬运/通信/专家计算。
5. 返回后：看result的shape与是否需要TP_REASSEMBLE，F11返回Qwen模型继续下一层。

想避免一次停在48层×4卡，给Runner断点加条件：

```python
self.topology.ep_rank == 0 and self.layer_name.endswith("layers.0.mlp.experts") and not torch.cuda.is_current_stream_capturing()
```

`self.layer_name`以实际值为准。其他rank可能正在等collective，不要长时间单独暂停一个rank。
上述条件先跳过capture阶段，适合首次学习时查看数值；capture内只观察shape、dtype、
stride和Host变量，不执行`.cpu()`、`.item()`或全局同步，调试器自动展开Tensor数值
也可能触发这些操作。图外预热可以查看小片段数值，避免因调试动作破坏捕获。
目前复用实验框架的通信超时300秒、总进程超时1500秒；超时后应重启本次调试，
不能把等待调试器造成的超时当成后端死锁。

也可用`--prepare-only`先生成一次副本用于静态学习，它不会加载模型。再次正常启动
需要新output，不能拿同一目录重新staging。正常运行日志写入`<output>/run.log`，
另开终端`tail -f`该文件查看权重加载和编译进度。

## 5. 在适配层重点看哪些张量

记N为进入当前适配器的框架行数，n为当前来源Rank实际负责的行数，H=2048，
E=128，K=8，F=768，P=4，L=32。

- `hidden_states`：BF16 `[N,H]`，可能已经由框架做SP切片；不要把N自动当作全局Token总数。
- Gate输出：`[N,E]`路由logits；dtype以调试器实值为准，和最终词表logits不是同一个东西。
- `local`：连续BF16 `[n,H]`；`expert_ids`：整数`[n,K]`全局专家号；
  `routing_weights`：FP32 `[n,K]`，Top-K还没展开。
- `sizes`：所有EP来源行数的Host列表，`capacity=max(1,max(sizes))`，各rank一致。
- `up`：BF16 `[32,1536,2048]`，前768行gate、后768行up；
  `down`：BF16 `[32,2048,768]`。权重由vLLM持有，适配器直接取引用。
- 后端`result`：BF16 `[n,H]`，恢复到来源Token顺序；框架负责继续后面的模型计算。

EP rank0/1/2/3对应四个专家区间[0,32)、[32,64)、[64,96)、[96,128)。
这里没有对单个专家再做TP矩阵切分。框架使用的`all2all_backend`配置用于满足框架
接口；自己的EP核心实际执行的是两次NCCL all_to_all_single，不是AllGather模拟EP。

## 6. 学习量化或流水线的接入

将同一入口的`--variant base`改为`pipeline`或`fp8`：

- `pipeline`：worker准备BackendExecutor，把simple_runner模块中的核心函数引用
  替换为executor.forward；每层先提供source_rows，再调用ChunkPipeline.forward。
  看副本`experiments/workspace_reuse/executor.py`和`pipeline.py`。
- `fp8`：prepare_weights在捕获前准备FP8/scale，替换该层专家Parameter存储；
  executor.forward取FP8Weight交给core，进入quantized_gemm分支。
  初次模型加载仍使用BF16权重，尚未消除首次加载峰值。

这两个variant是现有实验能力，本次新增入口默认只验证base的真实模型接入。
此前“FP8+流水线同时开启”的EP2/4/8结果属于模拟单层检查；真实vLLM执行器尚未
提供组合variant，不能把它们当成真实48层组合已经验收。

## 7. 结果与完成范围

本次真实模型运行证据与退出状态见
[真实引擎调试验证](reports/debug-real-vllm-20261205/README.md)。
输出rank JSON包含实际48层Runner清单、核心函数来源、TP/DP rank、Graph捕获和回放记录、
请求输出Token及同前缀logits采集。功能运行证明引擎确实调用自定义后端；
它不替代与原生后端逐值对照、模型质量评估或性能测量。

测试落盘和同步后沿用已有captured-NCCL退出边界`os._exit`，不证明引擎正常销毁流程。
按用户2026-12-05的最新要求，本次测试结束后恢复GPU4/5/6/7的占位进程；
后续用户手动调试启动前需要先退出自己对应的占位进程，入口不会自动终止它们。

## 8. 后端选择与推理进入点：具体断点清单

以下vLLM行号在2026-12-05服务器安装的0.32.0源码中核对。
vLLM文件前缀为`/path/to/vllm/.venv/lib/python3.12/site-packages/vllm/`。
项目适配器指本次`<output>/source/jkep/`副本，worker指`<output>/probe-worker.py`。

### 初始化：谁决定用哪个MoE

1. worker第364行`install_runner(PiecewiseProbeRunner)`：显式选择我们自己的Runner。
   此时还没有执行`LLM(**options)`，所以还没构建48个MoE层。
2. 副本`integration/plugin.py:86`的`kwargs["runner_cls"] = runner_cls`：Qwen模型
   调用工厂时，包装器注入Runner类。观察`runner_cls`以及kwargs中的专家数与hidden维度。
3. vLLM的`model_executor/layers/fused_moe/oracle/unquantized.py:305`：看
   `runner_backend = moe_config.moe_backend`；本入口由`kernel_config.moe_backend="triton"`
   指定，随后映射枚举、检查kernel支持条件。想看auto逻辑可往下读源码，本次不改auto运行。
4. vLLM的`model_executor/layers/fused_moe/layer.py:418`和第421行：
   `runner_cls is None`才用默认`MoERunner`；本入口已经传入`PiecewiseProbeRunner`，
   实际构造自定义Runner。这里最直接地看到“vLLM为什么接上自己的后端”。

原生kernel选择与Runner选择不是同一个开关。日志中的“TRITON Unquantized MoE”
说明框架构建了对应的专家方法/权重配置；自定义Runner实际接管EP前向，读取框架权重，
不因此改为调用原生Triton MoE的整条dispatch/compute链路。框架仍可能执行原生Gate/Top-K。

本实验`--variant base/pipeline/fp8`又是项目自己的第三个开关，处理在worker第263～277行：
base沿原函数；其他variant创建BackendExecutor并替换模块中的`ep_forward_simple`引用。
它不是vLLM的`moe_backend`参数，也不是通过`quantization="fp8"`加载整模型。

### 推理：模型执行如何进入自定义前向

5. worker第469行`llm.enqueue`和第480行`wait_for_completion`：观察本次请求的
   prompt Token ID和SamplingParams。它们发生在模型初始化/捕获之后。
6. vLLM的`v1/engine/core.py:667`：`scheduler.schedule(...)`与下一行
   `model_executor.execute_model(...)`。看`num_scheduled_tokens`和
   `total_num_scheduled_tokens`，理解本轮调度实际送入多少行。
7. vLLM的`model_executor/models/qwen3_moe.py:430`：DecoderLayer完成Attention和
   post_attention_layernorm后执行`self.mlp(hidden_states)`，即进入当前层的MoE。
8. 同文件第230行`self.experts(...)`：进入被工厂替换的Runner。注意此处参数名
   `router_logits`收到的是hidden_states，Gate由Runner持有并在route_tokens中执行，
   不能把这里的`router_logits`变量直接当成已经得到的`[N,128]`路由分数。
9. worker第323行`self._forward_entry(...)`，再到第339行`ProbeBase.forward(...)`：
   看自定义Runner如何利用vLLM的MoE custom op边界，最后调用父类前向。
10. 副本`integration/runner.py:508`：`self.forward_ep(...)`经过Python动态派发，
    进入实验子类，再经`super()`进入`SimpleEPRunner.forward_ep`。
11. 副本`integration/simple_runner.py:48`：`route_tokens(...)`，F11进入
    副本`integration/runner.py:297`的Gate和第311行的`select_experts(...)`。
12. 副本`integration/simple_runner.py:66`：调用`ep_forward_simple(...)`之前观察
    local、routing、sizes、capacity、up/down；F11进入`model/moe_simple.py:56`，
    开始真正的自定义EP通信计算。base模式下就是已经学习过的完整前向。

最少先设4个断点：**工厂plugin.py:86 → vLLM layer.py:421 → simple_runner.py:48
→ simple_runner.py:66**。想看模型侧再加qwen3_moe.py:230。

编译/捕获会让第7～9项在Tracing、预热、捕获时命中，但真实请求的Graph replay可能
不再进入这些Python行；FULL回放更会跳过整段模型Python。想观察请求时的Graph分支，
在vLLM的`v1/worker/gpu/model_runner.py::execute_model`内查找`run_fullgraph`与
`run_pw_graph`，观察`batch_desc.cg_mode`。不要因为Python断点未命中就断定MoE未执行。
