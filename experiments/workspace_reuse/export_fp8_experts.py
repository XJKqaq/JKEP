"""将本地 Qwen3 MoE FP8 checkpoint 的专家导出为 JK-EP sidecar，不重新量化。

支持 HF 每专家 gate_proj/up_proj/down_proj 的规范 [O,I] E4M3FN 权重，
per-projection scalar scale 或 block scale。Attention/激活量化不在此转换器内。
"""

import argparse
import json
from pathlib import Path

import torch
from experiments.workspace_reuse.fp8_checkpoint import save_expert_checkpoint
from experiments.workspace_reuse.quantization import FP8Weight, adapt_fp8_weight


class TensorReader:
    """按索引只读取当前专家的 Tensor，避免把整个 checkpoint 常驻内存。"""

    def __init__(self, model):
        self.model = Path(model)
        index = self.model / "model.safetensors.index.json"
        if index.is_file():
            self.mapping = json.loads(index.read_text())["weight_map"]
        else:
            from safetensors import safe_open

            with safe_open(
                self.model / "model.safetensors", framework="pt", device="cpu"
            ) as file:
                self.mapping = {key: "model.safetensors" for key in file.keys()}

    def get(self, key):
        from safetensors import safe_open

        if key not in self.mapping:
            raise ValueError(f"missing canonical Qwen expert tensor {key!r}")
        shard = (self.model / self.mapping[key]).resolve()
        if not shard.is_relative_to(self.model.resolve()):
            raise ValueError("checkpoint shard must stay inside model directory")
        with safe_open(shard, framework="pt", device="cpu") as file:
            return file.get_tensor(key)


def export_model(model, output, *, ep_size: int, layers=None) -> dict:
    """CPU 离线导出；global expert // L 决定目标 EP rank，rank 内按专家号递增。"""
    model, output = Path(model), Path(output)
    config = json.loads((model / "config.json").read_text())
    if config.get("model_type") != "qwen3_moe":
        raise ValueError("FP8 expert export currently requires qwen3_moe")
    quant = config.get("quantization_config") or {}
    if quant.get("quant_method") != "fp8":
        raise ValueError("requires an already-quantized HF fp8 checkpoint")
    e, total = config["num_experts"], config["num_hidden_layers"]
    if type(ep_size) is not int or ep_size < 1 or e % ep_size:
        raise ValueError(f"num_experts={e} must be divisible by ep_size={ep_size}")
    layers = list(range(total)) if layers is None else list(layers)
    if (
        not layers
        or len(set(layers)) != len(layers)
        or any(type(i) is not int or not 0 <= i < total for i in layers)
    ):
        raise ValueError(f"layers must be unique indices in 0..{total - 1}")
    h, f = config["hidden_size"], config["moe_intermediate_size"]
    block = quant.get("weight_block_size")
    if block is not None:
        if len(block) != 2 or any(type(v) is not int or v < 1 for v in block):
            raise ValueError(f"invalid weight_block_size={block}")
        block = tuple(block)
        if f % block[0]:
            raise ValueError(
                "gate/up concatenation requires F divisible by block output size"
            )
    reader = TensorReader(model)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        format="jkep-fp8-experts-v1",
        source=str(model.resolve()),
        ep_size=ep_size,
        num_experts=e,
        hidden_size=h,
        expert_hidden_size=f,
        layers=layers,
        scale_convention="multiply",
        files=[],
    )
    local = e // ep_size
    for index in layers:
        name = f"model.layers.{index}.mlp.experts"
        for rank in range(ep_size):
            ups, downs, up_scales, down_scales = [], [], [], []
            for expert in range(rank * local, (rank + 1) * local):
                projections = []
                for projection, expected in (
                    ("gate_proj", (f, h)),
                    ("up_proj", (f, h)),
                    ("down_proj", (h, f)),
                ):
                    prefix = f"{name}.{expert}.{projection}"
                    values = reader.get(prefix + ".weight")
                    if tuple(values.shape) != expected:
                        raise ValueError(
                            f"{prefix}: weight shape={tuple(values.shape)}, expected={expected}"
                        )
                    suffix = (
                        ".weight_scale_inv" if block is not None else ".weight_scale"
                    )
                    scale = reader.get(prefix + suffix)
                    # HF/vLLM block weight_scale_inv 实际存储乘法反量化因子。
                    # 这里按该已知格式处理，不由名称自动决定取倒数。
                    q = adapt_fp8_weight(
                        values.unsqueeze(0),
                        scale.unsqueeze(0) if block else scale,
                        scale_layout="block" if block else "tensor",
                        block_shape=block,
                    )
                    projections.append(q)
                gate, up, down = projections
                ups.append(torch.cat((gate.values[0], up.values[0]), dim=0))
                up_scales.append(torch.cat((gate.scales[0], up.scales[0]), dim=0))
                downs.append(down.values[0])
                down_scales.append(down.scales[0])
            qu = FP8Weight(torch.stack(ups), torch.stack(up_scales), block)
            qd = FP8Weight(torch.stack(downs), torch.stack(down_scales), block)
            path = save_expert_checkpoint(output, name, rank, ep_size, qu, qd)
            report["files"].append(
                dict(
                    path=path.name,
                    layer=index,
                    ep_rank=rank,
                    bytes=path.stat().st_size,
                    global_experts=[rank * local, (rank + 1) * local],
                )
            )
    (output / "manifest.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ep-size", type=int, required=True)
    parser.add_argument("--layers", type=int, nargs="+")
    args = parser.parse_args()
    print(
        json.dumps(
            export_model(
                args.model, args.output, ep_size=args.ep_size, layers=args.layers
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
