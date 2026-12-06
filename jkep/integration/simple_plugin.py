"""独立 vLLM 插件入口：只安装 SimpleEPRunner，不启用原版多后端前向。"""

import os


def register() -> None:
    # vLLM 默认可能扫描全部已安装入口；只有显式选中本插件时才替换模型工厂。
    selected = {name.strip() for name in os.environ.get("VLLM_PLUGINS", "").split(",")}
    if "jkep_simple" not in selected or os.environ.get("JKEP_BACKEND") != "jkep":
        return
    from jkep.integration.plugin import install_runner
    from jkep.integration.simple_runner import SimpleEPRunner

    install_runner(SimpleEPRunner)
