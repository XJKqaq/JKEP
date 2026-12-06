# CUDA Graph 后端实验安排（R1/R2/R3 已取消）

用户授权日期：2026-12-03。以`MOE_BACKEND_ROADMAP.md`为范围，R1独立workspace优化已按用户要求删除；其余变体保留显式入口。

实现保持独立、显式启用，原`ep_forward_simple`作为BF16基线和独立PyTorch Reference均保留。当前实验以`VLLM_COMPILE + FULL_AND_PIECEWISE`为集成入口，prefill使用编译后的分段Graph，decode直接回放FULL Graph。

- R0：保存源码、形状、种子、Graph实际回放、scratch容量与显存指标；基准不在忙卡上自动启动。
- R1：已取消。普通实验前向临时分配缓冲，捕获后的地址由CUDA Graph管理；不保留独立scratch缓存。
- R2：已删除独立Graph管理器及其专用测试；Graph捕获、回放、桶和生命周期依赖vLLM，后端保留兼容性检查。
- R3：已删除额外容量桶/离线Tile表策略，使用既有 `_tile_config()`，不再提供 `--tile-table`。
- R4：`metadata.py`提供本地ID转换、权重/逆索引融合搬运；逐字段对照原Torch操作，禁止浮点原子重排。
- R5：`quantization.py`与量化Grouped GEMM提供FP8 E4M3存储、每输出行FP32 scale、BF16解量化参与dot；实现正确性对相同量化权重的BF16解量化对照，有损误差独立报告。
- R6：`pipeline.py`提供固定Chunk、双slot、通信/计算Stream与Event编排；Graph捕获后换输入验证，真实overlap和收益须以后用Timeline测量。

每步先运行可失败的实际测试，完成后记录命令、通过/失败、未执行范围。不把“代码存在”写作性能验收。不进行无关目录重构或合并现有用户工作。
