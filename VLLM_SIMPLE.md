# Qwen3-30B-A3B 接入 vLLM：固定使用 ep_forward_simple

2026-12-05新增：如需学习真实引擎的 **compile+PIECEWISE Prefill / FULL Decode**
接入与单步，请先看[VLLM_ENGINE_DEBUG.md](VLLM_ENGINE_DEBUG.md)及
[debug_vllm_engine.py](test/debug_vllm_engine.py)。下文保留首版HTTP服务/eager入口的说明。

## 1. 目标与执行路径

本入口将完整 Qwen3-30B-A3B 的 MoE 层接到
[`jkep/model/moe_simple.py::ep_forward_simple`](jkep/model/moe_simple.py)，
继续使用已学习的去重、固定容量合成消息、两次 NCCL A2A、融合 gate/up+SwiGLU、
down 融合加权和有序 owner 归约。首版为 BF16、eager。

```text
vLLM 加载 Qwen3 MoE、权重及通信组
  → jkep_simple 插件为 Qwen 工厂指定 SimpleEPRunner
  → vLLM Attention / 原生 Gate / Top-K
  → SimpleEPRunner.forward_ep：准备本来源 Token、专家权重、统一容量 C
  → ep_forward_simple：Dispatch → A2A → Expert → owner归约 → 返回A2A → Combine
  → vLLM 后续 Transformer 层、logits、采样及 KV cache 管理
```

框架适配继承既有 JKEPRunner 的路由、线性专家布局检查和 TP/DP 输入处理；
重写 forward_ep 后不调用原版通用、变长或 Peer EP 前向。
所有实际 MoE prefill 和 decode 都进入同一个 ep_forward_simple。
原版插件 `jkep` 和新入口 `jkep_simple` 分开选择；新插件只有被显式选中才安装 Runner。

## 2. 本次服务器目录

目标 SSH：`gpu-server`，用户 `xujiankai`，端口沿用本机 SSH 配置。

```text
独立工作区：/path/to/JK-EP
模型权重：  /path/to/models/Qwen3-30B-A3B
Python：    /path/to/vllm/.venv/bin/python
插件元数据和debugpy：工作区/.packages
```

环境：vLLM 0.32.0+cu129、PyTorch 2.13.0+cu129、Triton 3.7.1，GPU 为 RTX 4090。
源码从本地 jkep 同步到独立目录；没有覆盖服务器原 jkep1 或旧 jkep-debug-032 工作区。
依赖使用已有解释器，插件 wheel 解包至局部 `.packages`；不替换共享环境的 vLLM/PyTorch。

## 3. 并行拓扑和模型行为

默认四张 GPU：Attention TP=2，DP=2，MoE EP=4。Qwen3 共48层、128专家、Top-8、H=2048、F=768。
EP Rank 0/1/2/3 分别持有全局专家 `[0,32)`、`[32,64)`、`[64,96)`、`[96,128)`。
TP 组为 EP `[0,1]` 与 `[2,3]`，每组属于一个 DP 副本。
框架拥有原生 SP 分片/重组边界；适配器以组内 Rank 判断 Token 归属，不用物理 GPU 编号替代。

vLLM 0.32 的框架配置参数为 `--all2all-backend allgather_reducescatter`，
用于选择兼容的框架组和 SP 约定；**本插件的 MoE Token 交换实际仍是 ep_forward_simple
中的 NCCL all_to_all_single**。不能仅凭该参数名判断实际 MoE 数据流。
启动日志 `SIMPLE_EP_ACTIVE ... core=jkep.model.moe_simple.ep_forward_simple`
用于核对确实安装了预期的 Runner。无需 DeepEP 扩展。

当前只支持非量化 Qwen3 MoE，不接 Qwen3.5、共享专家或speculative decoding。
后续已增加可选的FULL_DECODE_ONLY Graph入口；其功能验证与尚未完成的性能对照范围见
[二次开发路线的基线说明](MOE_BACKEND_ROADMAP.md)。默认F5配置仍使用eager。
这是现有 vLLM 的 MoE 替换扩展，不自行实现 Serving Engine。

## 4. 为何要启用 chunked prefill

简化前向固定容量满足 `1<=C<=256`，且 C 至少覆盖所有来源的本地 Token 行数。
适配器用框架 Host 元数据统一计算 `C=max(1,max(source_rows))`，没有 GPU counts 回读。
空来源也参与两次 A2A，全空调度轮次用 C=1。

启动时固定设置：

```text
--enable-chunked-prefill
--max-num-batched-tokens 256
--max-num-seqs 8
--max-model-len 2048
```

256 是每轮调度预算，2048 是请求最大上下文长度；不是说请求最多只能有256个Token。
例如600 Token的提示词由调度器分成多个执行轮次，单次 MoE 仍走固定容量原链路。
TP/SP 切片可能进一步缩小每个来源行数；实际 C 取决于当轮所有来源的 Host 元数据。
Runner 对 C>256 直接报错，不静默切换其他 EP 后端。

## 5. 命令行启动

需要四张有足够可用显存的卡。默认模型每 Rank 约需十几 GiB 权重，另有工作区和 KV cache，
启动前检查 nvidia-smi。下面仅监听本机回环地址。

```bash
cd /path/to/JK-EP
export PYTHONPATH="$PWD:$PWD/.packages"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1
export VLLM_HOST_IP=127.0.0.1
export NCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
export VLLM_USE_FLASHINFER_SAMPLER=0

/path/to/vllm/.venv/bin/python test/serve_simple.py \
  --model /path/to/models/Qwen3-30B-A3B \
  --kv-cache-mib 512 --port 18138
```

launcher 会设置 `VLLM_PLUGINS=jkep_simple`、NCCL/固定容量/返回 dtype 等约束。
`--dry-run` 只打印命令和关键环境，不加载模型。
端口默认18138；KV cache512MiB是本次调试配置，不是性能最优推荐。

## 6. F5：在真实模型请求中单步

1. VS Code Remote SSH 连接 `gpu-server`。
2. 打开 `/path/to/JK-EP`，不是外层 jkep1。
3. 在 Run and Debug 选择 **Qwen3-30B：vLLM → ep_forward_simple（4×4090）**。
4. F5 后输入四张 GPU 编号，例如 `0,1,2,3`。
5. 等日志出现 `Application startup complete`，再启用计算路径断点，避免反复停在 profile/warmup。
6. 另开远端终端发送下节请求。

工作区 `.vscode/launch.json` 直接启动 API server module，`subProcess=true` 跟踪 worker。
调试解释器沿用 `~/vllm/.venv/bin/python`，源码和插件元数据由 PYTHONPATH 指向本工作区。
debugpy 已放在本工作区 `.packages`，不要求修改共享解释器。
调试暂停时其他 Rank 可能正在等待 collective，避免长时间只暂停一个 Rank。
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600` 延长模型执行等待，但其他通信超时仍由框架管理。

推荐按以下顺序设断点：

- `simple_runner.py::forward_ep`：看 local、routing.expert_ids/weights、sizes、capacity、up/down。
  可用条件 `self.topology.ep_rank == 0 and self.layer_name.endswith("layers.0.mlp.experts")`。
- `moe_simple.py` 的打包后：看 send_buffer、restore_index。
- 第一次 A2A 后：看 received/ids/weights，分清来源 Rank 段。
- 稳定排序后：看 local_ids、origin、plan.offsets。
- gather 后：看 packed_tokens/packed_weights；禁止读取无效前缀当作结果。
- down 后：看 weighted_branches；权重已经乘过。
- owner归约后：看 position 和 owner_partials。
- 返回 A2A 后和 Combine 后：看 returned 与 output。

若在 moe_simple 中只看 EP Rank0，可用 `ep_rank == 0` 条件。
真实请求每个 Transformer 层都会调用一次，因此一次请求可能命中很多次；
单层过滤更适合放在 SimpleEPRunner 的调用处。
更多索引关系见 [EP_FORWARD_TENSORS.md](EP_FORWARD_TENSORS.md)。

## 7. 发送请求

在同一服务器另开终端：

```bash
curl --fail-with-body --max-time 600 http://127.0.0.1:18138/v1/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Data-Parallel-Rank: 0' \
  -d '{"model":"jkep-simple","prompt":[19,42,84,168],"temperature":0,"max_tokens":1,"return_token_ids":true}'
```

提示词是四个明确 Token ID。max_tokens=1 适合先观察 prefill；改为8可观察后续 decode。
请求头的 DP Rank改为1可检查另一组 TP 来源。

检查多种请求：

```bash
/path/to/vllm/.venv/bin/python test/check_simple_service.py \
  --output results/service-check-new-run.json
```

覆盖 DP0短prefill、DP1多步decode、600 Token长prefill和两个DP副本并发请求。
另检查 `/v1/chat/completions` 的中文问答返回非空文本。
输出文件要求新路径，检查返回Token数并保存完整响应。
运行成功说明服务链路可用，不等于完成整词表 logits 或 DeepEP 的严格数值验收。

## 8. 验证范围

本次服务器上的核心 EP=2 和 EP=4 回归均通过：含Top-1/2/8、空来源、全空、倾斜路由和256容量边界，
简化前向对基线固定路径逐元素相等，并对照独立分布式及单GPU全权重Reference。
新增启动契约测试检查插件选择、调度预算、默认/native插件不误安装Runner。

可在远端工作区复现核心/启动检查（需要相应数量可见GPU）：

```bash
cd /path/to/JK-EP
export PYTHONPATH="$PWD:$PWD/.packages"
CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=1 \
  /path/to/vllm/.venv/bin/python -m torch.distributed.run \
  --standalone --nproc-per-node=4 --max-restarts=0 \
  -m unittest checks.test_simple_forward -v
/path/to/vllm/.venv/bin/python -m unittest \
  checks.test_vllm_simple checks.test_core_boundary -v
```

工具链预检还使用本机已有的两层随机Qwen3 MoE，在TP2/DP2/EP4下通过了五种服务请求：
DP0短prefill、DP1多步decode、600 Token分块prefill、两个DP副本并发。
这是接口预检，不用随机权重的文本质量证明真实模型正确性。

完整 Qwen3-30B-A3B 在本服务器上的六项服务检查已全部通过：DP0短prefill、DP1多步decode、
600 Token分块prefill、两个DP副本分别并发请求、中文chat completion。
中文问题“1+1等于几？只输出答案。”实际返回 `2`。
启动日志记录四个EP Rank各48个MoE层进入 `ep_forward_simple`，共192条路径确认记录。
本轮验证结束后已停止测试服务、释放GPU；按F5可重新启动，不会与测试进程争用同一端口。

远端证据：

- `results/qwen3-30b-service-check.json`：六组完整请求响应。
- `results/integration-summary.json`：环境、拓扑、每Rank实际层路径和验收范围。
- `results/qwen3-simple-start.log`：完整模型加载及服务日志。

本地也保存到 `jkep/results/vllm-simple-4090-20261202/`；该目录沿用仓库results忽略规则。
服务检查验证了实际加载模型后的prefill/decode和API链路；没有执行整词表logits、
DeepEP严格对齐或大规模稳定性压测，不能把本轮结果表述为这些验收已通过。
上述初次服务验收使用eager；后续Graph功能检查及性能矩阵进度见二次开发路线。
不以服务冷启动耗时作性能结论，没有已验证的通信计算重叠。
