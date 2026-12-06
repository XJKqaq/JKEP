# 单主进程 LLM：由 vLLM 内部创建自研 MoE worker

2026-12-05，最新入口改为用户要求的进程结构：

```text
python / F5（一个主进程）
  → LLM(..., distributed_executor_backend="mp")
      → vLLM内部创建4个GPU worker
      → 各worker加载jkep_debug插件并安装DebugEPRunner
      → 加载完整Qwen3-30B-A3B权重、编译、捕获Graph
  → 主进程llm.generate(...)
      → 引擎调度、mp executor分发执行
      → worker中的Qwen MoE → 自研ep_forward_simple
```

用户脚本不调用torchrun、不调用exec/Popen创建GPU进程、不手动初始化分布式进程组。
与原先四Rank各创建LLM的external_launcher入口不同，现在主进程只调用一次LLM和generate。
vLLM/Python仍可能创建资源跟踪等辅助进程，不能把辅助进程当作额外模型副本。

## 拓扑为何变为 TP4/DP1/EP4

服务器vLLM0.32的`entrypoints/llm.py`明确拒绝单主进程离线
`LLM(data_parallel_size>1)`，除非使用external_launcher。为遵循用户“主进程初始化
LLM时再创建workers”的要求，这份学习入口改用四卡TP4/DP1/EP4、PP1。

Attention等框架计算做TP4，128个完整专家仍按EP分布，每卡32个，专家内部没有再切TP。
当前只在独立`jkep_backend`调试包放开TP4/DP1的配置校验，没有修改主后端拓扑。
这不等于实现了离线单主进程DP2，也不据此对比TP2/DP2与TP4/DP1的性能。

## 启动

VS Code Remote SSH打开服务器 `/path/to/vllm`，选择：

**Qwen3-30B：主进程LLM → 内部worker → 自研MoE（预设断点）**

实际脚本：`.vscode/debug_qwen3_30B_A3B_jkep.py`。
后端：`jkep_backend/jkep`，插件：`jkep_backend/direct_runtime.py`。
脚本里可以直接看到`llm = LLM(...)`和`outputs = llm.generate(...)`。
默认base/hybrid：Prefill compile+PIECEWISE，Decode FULL Graph；eager仅作为单步学习选项。

```bash
cd /path/to/vllm
.venv/bin/python .vscode/debug_qwen3_30B_A3B_jkep.py \
  --gpus 0,1,2,3 --prompt "The capital of China is" --max-tokens 4
```

GPU必须空闲；入口拒绝占用他人的卡，也不自动停止用户占位。`--dry-run`不导入vLLM、
不创建GPU进程、不申请CUDA内存。结果按时间戳写入`jkep_backend/results/`。

## worker内的插件注册

主进程的普通Python工厂修改不会自动继承到spawn worker。因此使用vLLM正式的
general plugin加载点，在worker初始化阶段调用：

```python
def register():
    if os.environ.get("VLLM_PLUGINS") == "jkep_debug":
        install_backend(
            os.environ.get("JKEP_DEBUG_VARIANT", "base"),
            os.environ.get("JKEP_DEBUG_MODE", "hybrid"),
        )
```

插件entry point随包内`jkep_debug-0.1.0.dist-info/entry_points.txt`提供，
由PYTHONPATH上的importlib.metadata发现，不需要pip安装，也不覆盖原jkep插件。
各worker内独立安装自定义Runner，然后才构建Qwen专家层。

## 断点和条件

旧torchrun的`RANK`环境变量不再适用。主进程LLM/generate断点无需rank条件；
worker断点用已初始化的torch.distributed rank，适配器继续使用self.topology.ep_rank。
`.vscode/moe-breakpoints.json`已同步新入口行号和条件，旧静态行号清单属于历史记录。

推荐观察顺序：主进程LLM行 → vLLM的multiproc_executor创建WorkerProc →
direct_runtime.register → plugin.py工厂注入 → FusedMoEFactory构造Runner →
simple_runner.forward_ep → ep_forward_simple → 主进程generate行。
初始化中profile/预热会先执行模型；Graph replay依然不会重新进入所有Python模型行。
只想看真实请求逐行执行，可在F5选eager，或在hybrid图外预热观察。

## 验证与范围

完整Qwen3-30B-A3B的base/hybrid真实推理已通过，主进程PID3508474，四个内部worker
PID3508622～3508625的PPID均为该主进程。4×48个DebugEPRunner实际挂载，EP rank覆盖
0～3；文本Prompt生成4Token成功。两项CPU启动检查通过，所有断点锚点/条件已核对。

pipeline/fp8仍是可选择的实验路径，本次不宣称它们在新拓扑下已验收，也未测性能。
当前入口使用mp executor的shutdown退出workers，主进程退出码0，但worker未能在宽限期
内自行退出，框架最终使用SIGTERM/SIGKILL清理并伴随资源跟踪提示；没有宣称修复了
captured-NCCL正常退出问题。已确认本次主进程和四个GPU worker全部退出。

本次使用此前用户明确退出占位的GPU0/1/2/3完成短时检查，结束后仍为空闲，供用户继续
调试；GPU4/5/6/7的已有会话不处理。历史的占位恢复机制不应用到用户已明确释放的卡。

旧torchrun脚本已备份在服务器`jkep_backend/history-before-mp-20261205/`。
