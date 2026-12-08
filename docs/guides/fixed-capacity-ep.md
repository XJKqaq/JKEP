# 固定容量 Expert Parallel

短输入入口是 [moe_simple.py](../../jkep/model/moe_simple.py)；大输入和扩展路径使用
[backends/core.py](../../jkep/backends/core.py)。专家按连续编号均匀分布，要求 `E % EP == 0`。

每个来源 token 保留 K 个专家编号和路由权重。按目标 rank 打包时，同一个 token 的
多个专家若在同一目标，只发送一次激活；目标 rank 再展开本地专家分支。
每个对端固定预留 C 行，空闲行用无效专家编号和零权重填充。

输入通信后，按来源 rank 接收，再按本地专家重排，执行 Gate/Up + SwiGLU、Down，
应用路由权重。先汇总本目标对同一来源 token 的贡献，再回传到来源 rank。
`restore` 恢复原始 token 位置，最终累加来自各目标的贡献。
缓冲区、dtype 和索引见 [Tensor 布局](tensor-layouts.md)。

两张空闲 NVIDIA GPU，从根目录执行：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  examples/debug_ep_forward.py --tokens 4 --capacity 8 --top-k 2
```

短批次入口要求 `0 <= N <= C <= 256`。更大输入使用 `jkep/backends/core.py` 或流水线。
当前示例执行最后的功能实现，不含独立 PyTorch Reference。它确认 shape、dtype、device
和有限值；这些检查不能取代数值对照，也不代表模型级质量验证。
