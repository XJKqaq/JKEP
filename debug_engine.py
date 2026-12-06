"""固定包的兼容入口：转入单主进程LLM/mp调试脚本。"""

from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("debug_qwen3_30B_A3B_jkep.py")), run_name="__main__")
