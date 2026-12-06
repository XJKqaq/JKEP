# 在 vLLM 工作区直接调试自研 MoE

**此文为此前TP2/DP2+torchrun入口的历史说明。** 最新已按用户要求改为主进程
LLM初始化内部mp workers、TP4/DP1/EP4；以[VLLM_MP_DEBUG.md](VLLM_MP_DEBUG.md)为准。

打开服务器目录 `/path/to/vllm`，选择F5配置：

**Qwen3-30B：generate → 自研MoE（预设断点）**

入口与原来的TP2/PP2脚本并列放在：

```text
vllm/.vscode/debug_qwen3_30B_A3B_jkep.py
```

这个入口直接包含`llm = LLM(**options)`和`outputs = llm.generate(...)`，使用文本Prompt，
打印Prompt/Token ID/生成文本，支持`--pause-before-generate`。不再通过基准脚本间接
调用enqueue/wait_for_completion，也不生成临时源码副本。

## 目录与并行布局

```text
vllm/
├── .vscode/debug_qwen3_30B_A3B_jkep.py  清晰的初始化与generate入口
├── jkep_backend/
│   ├── direct_runtime.py                自定义Runner/custom op边界
│   ├── jkep/integration/              框架适配、工厂、Gate/Top-K
│   ├── jkep/model/moe_simple.py       自研EP前向
│   ├── experiments/workspace_reuse/      量化和流水线扩展
│   ├── reference/                        独立Reference
│   └── results/                          每次运行的JSON输出
└── .venv/.../site-packages/vllm/          实际加载的vLLM 0.32源码
```

本入口使用**TP2/DP2/EP4、PP1**，每卡持有32个完整专家。原参考脚本的TP2/PP2、
关闭EP是另一种并行布局，不适用于当前自研EP适配器。

默认`base`使用`ep_forward_simple`；可选`pipeline`或`fp8`分别看已有扩展，
不包含真实整模型FP8+流水线组合variant。

默认`--execution-mode hybrid`：Prefill torch.compile+PIECEWISE，Decode FULL Graph。
只想逐行跟踪真实请求时，可选择`--execution-mode eager`；它仅用于学习单步，
没有针对eager进行优化或性能测量。Graph replay本身不会重新执行Python模型断点，
应在预热阶段看模型/后端Python调用。

## 推荐断点

各断点的真实代码与操作含义见服务器包内`BREAKPOINT_CODE_WALKTHROUGH.md`。

入口中有三个明确标注：

1. `install_backend(...)`：注册自定义Runner，必须发生在LLM构造前。
2. `llm = LLM(**options)`：真实引擎初始化。
3. `outputs = llm.generate(...)`：真实文本请求推理。

随后进入`jkep_backend/direct_runtime.py`，再到
`jkep/integration/simple_runner.py::forward_ep`，最终调用`model/moe_simple.py`。
后端选择还可以看实际vLLM源码中的`FusedMoEFactory`与`select_unquantized_moe_backend`。

vLLM工作区`.vscode/moe-breakpoints.json`已映射到这些固定位置。已安装的本地扩展
`jkep-local.jkep-moe-breakpoints`会在打开工作区/启动带“预设断点”的配置时添加。
如需手动刷新，执行命令面板`JK-EP: 设置 vLLM/MoE 学习断点`。
以前位于jkep-simple-vllm的断点保留，不影响本入口的新路径。

启动前先退出自己相应GPU上的占位。入口会检查计算进程并将nvidia-smi编号转换为UUID，
不会为抢占卡而终止别人。默认GPU4/5/6/7仅是可修改的输入值，不保证当时空闲。

## 终端启动

从服务器vLLM目录运行：

```bash
.venv/bin/python .vscode/debug_qwen3_30B_A3B_jkep.py \
  --model /path/to/models/Qwen3-30B-A3B \
  --gpus 4,5,6,7 --prompt "The capital of China is" --max-tokens 4
```

脚本会用exec启动torchrun，四个worker都回到同一入口文件。external_launcher保证
DP2与EP4组的调用顺序；不是一个GPU进程负责整个模型。
`--dry-run`只展示配置，不导入vLLM、不分配GPU内存。

进程组超时1800秒，避免单rank长时间暂停。结束时沿用已验证的captured-NCCL调试
退出边界，同步、落盘后os._exit；仍未解决框架正常销毁路径的资源清理问题。

## 本次验证

2026-12-05在GPU0/1/2/3，完整Qwen3-30B-A3B真实48层，base/hybrid，文本Prompt为
`The capital of China is`，生成4 Token。每rank确认48个DebugEPRunner，四rank输出
Token ID一致，记录实际jkep模块路径均在本包内；未依赖原jkep-simple-vllm工作区。
该检查验证框架接入与generate可运行，不以短文本评价模型质量，未测性能，也未做原生
后端逐值对照。pipeline/fp8选项本次没有重测。

包内3项CPU fixture测试通过；导入来源、Python语法、VS Code JSON与断点锚点已检查。
打包源自JK-EP，配置检查为compile实验做的已有修改保存于compile-config.patch。
没有覆盖原vllm/jkep目录，没有修改vLLM安装代码或运行pip install。
