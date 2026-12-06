"""MoE 专家 FP8 sidecar：按层、EP rank 保存规范权重与显式 scale 元数据。

仅包含 routed experts；Attention/embedding 仍由原 BF16 模型加载。文件不依赖
pickle。权重 [L,2F,H]/[L,H,F]，均为本 rank 连续专家；不进行再量化。
"""

import json
import re
from pathlib import Path

from experiments.workspace_reuse.quantization import FP8Weight, adapt_fp8_weight


def checkpoint_path(directory, layer_name: str, ep_rank: int) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", layer_name) or layer_name in (".", ".."):
        raise ValueError(f"invalid layer name {layer_name!r}")
    if type(ep_rank) is not int or ep_rank < 0:
        raise ValueError("ep_rank must be a nonnegative integer")
    return Path(directory) / f"{layer_name}.ep{ep_rank}.safetensors"


def save_expert_checkpoint(
    directory,
    layer_name: str,
    ep_rank: int,
    ep_size: int,
    up: FP8Weight,
    down: FP8Weight,
) -> Path:
    """准备阶段保存单层本 rank 的规范 FP8；已有文件拒绝覆盖。"""
    from safetensors.torch import save_file

    up.validate(check_values=True)
    down.validate(check_values=True)
    _validate_pair(up, down, ep_rank, ep_size)
    path = checkpoint_path(directory, layer_name, ep_rank)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        format="jkep-fp8-experts-v1",
        layer=layer_name,
        ep_rank=str(ep_rank),
        ep_size=str(ep_size),
        scale_convention="multiply",
        activation_dtype="bfloat16",
        up_block=json.dumps(up.block_shape),
        down_block=json.dumps(down.block_shape),
    )
    # O_EXCL 防止误覆盖；失败删除不完整文件。save_file 写到独占预留的路径。
    with path.open("xb"):
        pass
    try:
        save_file(
            {
                "w13": up.values.detach().cpu().contiguous(),
                "w13_scale": up.scales.detach().cpu().contiguous(),
                "w2": down.values.detach().cpu().contiguous(),
                "w2_scale": down.scales.detach().cpu().contiguous(),
            },
            str(path),
            metadata=metadata,
        )
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def _validate_pair(up, down, ep_rank, ep_size):
    if type(ep_size) is not int or ep_size < 1 or not 0 <= ep_rank < ep_size:
        raise ValueError(f"invalid EP rank/size={ep_rank}/{ep_size}")
    l, out, h = up.shape
    if out % 2 or down.shape != (l, h, out // 2):
        raise ValueError(
            f"expert pair requires [L,2F,H]/[L,H,F], got {up.shape}/{down.shape}"
        )


def load_expert_checkpoint(
    directory,
    layer_name: str,
    ep_rank: int,
    ep_size: int,
    *,
    device="cpu",
    expected_shapes=None,
):
    """capture 前加载校验；返回两份 FP8Weight，不保留 BF16 专家副本。"""
    from safetensors import safe_open

    path = checkpoint_path(directory, layer_name, ep_rank)
    with safe_open(path, framework="pt", device=str(device)) as file:
        m = file.metadata() or {}
        expected = dict(
            format="jkep-fp8-experts-v1",
            layer=layer_name,
            ep_rank=str(ep_rank),
            ep_size=str(ep_size),
            scale_convention="multiply",
            activation_dtype="bfloat16",
        )
        if any(m.get(k) != v for k, v in expected.items()):
            raise ValueError(
                f"FP8 checkpoint metadata differs from layer/EP contract: {path}"
            )
        if set(file.keys()) != {"w13", "w13_scale", "w2", "w2_scale"}:
            raise ValueError(f"unexpected FP8 checkpoint tensors: {list(file.keys())}")
        shapes = (file.get_slice("w13").get_shape(), file.get_slice("w2").get_shape())
        if expected_shapes is not None and tuple(map(tuple, shapes)) != tuple(
            map(tuple, expected_shapes)
        ):
            raise ValueError(
                f"FP8 checkpoint shapes={shapes}, expected {expected_shapes}"
            )
        weights = []
        for name, block_key in (("w13", "up_block"), ("w2", "down_block")):
            block = json.loads(m[block_key])
            weights.append(
                adapt_fp8_weight(
                    file.get_tensor(name),
                    file.get_tensor(name + "_scale"),
                    scale_layout="channel" if block is None else "block",
                    block_shape=None if block is None else tuple(block),
                )
            )
    _validate_pair(*weights, ep_rank, ep_size)
    return tuple(weights)
