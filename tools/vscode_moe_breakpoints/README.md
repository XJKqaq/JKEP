# JK-EP MoE 调试断点扩展

本地 VS Code 扩展：`jkep-local.jkep-moe-breakpoints`，显示名称为
**JK-EP MoE Learning Breakpoints**，未发布到扩展市场。

扩展读取工作区中的 `.vscode/moe-breakpoints.json`，核对源码行号和锚点后，
通过 VS Code 公开调试 API 添加断点。已有断点的条件、启用状态和命中条件保持不变。

## 构建与安装

在项目根目录执行：

```bash
python3 tools/vscode_moe_breakpoints/package_vsix.py /tmp/jkep-moe-breakpoints.vsix
code --install-extension /tmp/jkep-moe-breakpoints.vsix
```

使用 Remote SSH 时，将扩展安装到对应远程工作区的扩展宿主。
安装后打开项目；若存在断点清单，扩展会在启动或调试时读取它。
也可从命令面板运行 **JK-EP: 设置 vLLM/MoE 学习断点**。

## 断点清单

清单顶层包含 `breakpoints` 数组，每项需要提供源码绝对路径 `path`、从 1 开始的
行号 `line` 和用于校验该行的文本 `anchor`。可选字段包括 `label`、`enabled`、
`condition` 和 `hitCondition`。移动项目或修改源码后，应同步更新路径、行号和锚点。

扩展将安装结果写入同目录的 `moe-breakpoints-status.json`，并在
**JK-EP Breakpoints** 输出通道记录状态；源码与锚点不一致时会提示错误。

完整引擎启动入口见 [引擎调试](../../docs/debugging/vllm-engine.md)，模拟入口见 [README](../../README.md)。
扩展只管理断点，不启动推理或管理 GPU 进程。多卡调试时应避免单个 Rank 暂停到通信超时；
CUDA Graph 回放不会重新进入 Python 断点，可在预热和捕获阶段观察调用。

## 移除

在 VS Code 扩展面板禁用或卸载 **JK-EP MoE Learning Breakpoints**。
已添加的断点可在断点面板手动删除，扩展卸载不会删除用户断点。
