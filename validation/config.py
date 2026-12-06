"""验证启动配置，特意与生产默认配置分开。

除了安装 JK-EP 运行时环境，还设置 JKEP_VALIDATION_MODE 和报告目录，
并改用 jkep_validation 插件，避免验证钩子混入正常推理。
"""

import os
from pathlib import Path
from jkep.integration.config import configure as configure_runtime


def configure(backend: str, output: str) -> None:
    if backend not in ("deepep_native", "deepep_exact"):
        raise ValueError(
            f"validation mode must be deepep_native/deepep_exact, got {backend!r}"
        )
    configure_runtime("native" if backend == "deepep_native" else "jkep")
    os.environ["JKEP_VALIDATION_MODE"] = backend
    os.environ["VLLM_PLUGINS"] = "jkep_validation"
    Path(output).mkdir(parents=True, exist_ok=True)
    os.environ["JKEP_REPORT_DIR"] = str(Path(output).resolve())
