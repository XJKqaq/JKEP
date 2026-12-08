"""NCCL-only transport selection; no device probing or collective on import."""

import os


def resolve_transport() -> tuple[str, str]:
    """Return NCCL; accept the former auto spelling without hardware probing."""
    requested = os.environ.get("JKEP_TRANSPORT", "nccl")
    if requested not in ("auto", "nccl"):
        raise ValueError(f"JKEP_TRANSPORT only supports nccl (or auto), got {requested!r}")
    return "nccl", "NCCL Expert Parallel"
