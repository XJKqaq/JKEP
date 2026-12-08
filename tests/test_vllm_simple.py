"""无 GPU 依赖地检查简化前向的 vLLM 启动契约。"""

import json
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class SimpleVllmLaunchTests(unittest.TestCase):
    def test_graph_launch_keeps_decode_only_and_eager_prefill(self):
        result = self.run_cli("--cudagraph-capture-sizes", "1", "4", "16", "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        command = json.loads(result.stdout)["command"]
        self.assertNotIn("--enforce-eager", command)
        self.assertIn("--enable-chunked-prefill", command)
        config = json.loads(command[command.index("--compilation-config") + 1])
        self.assertEqual(config["mode"], 0)
        self.assertEqual(config["cudagraph_mode"], "FULL_DECODE_ONLY")
        self.assertEqual(config["cudagraph_capture_sizes"], [1, 4, 16])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch needed for Graph capacity constants")
    @patch("jkep.integration.config.vllm_version", return_value="0.32.0")
    @patch("jkep.integration.config.model_metadata", return_value={"model_family": "qwen3_moe", "num_hidden_layers": 48})
    @patch.dict(os.environ, {"JKEP_BACKEND": "jkep"})
    def test_vllm032_qwen_graph_config_preserves_nccl_compatible_framework(self, metadata, version):
        from jkep.integration.config import engine_options
        options = engine_options("unused", dp_size=2, external=True, cudagraph_capture_sizes=[1, 4])
        self.assertFalse(options["enforce_eager"])
        self.assertEqual(options["all2all_backend"], "allgather_reducescatter")
        self.assertEqual(options["compilation_config"]["cudagraph_mode"], "FULL_DECODE_ONLY")

    def test_plugin_does_not_override_default_or_native_vllm(self):
        # 默认插件扫描会加载入口；未明确选择时必须直接返回，不能导入/替换Runner。
        for mode, plugins in (("native", ""), ("jkep", ""), ("native", "jkep_simple")):
            env = os.environ.copy()
            env.update(JKEP_BACKEND=mode, VLLM_PLUGINS=plugins, PYTHONPATH=str(ROOT))
            result = subprocess.run(
                [sys.executable, "-c", "from jkep.integration.simple_plugin import register; register()"],
                env=env, capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(ROOT / "examples/serve_simple.py"), "--model", "/models/qwen3", *args],
            capture_output=True, text=True, timeout=20,
        )

    def test_launch_uses_only_simple_plugin_and_bounded_prefill(self):
        result = self.run_cli("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        command, env = report["command"], report["environment"]
        self.assertEqual(env["VLLM_PLUGINS"], "jkep_simple")
        self.assertEqual(env["JKEP_TRANSPORT"], "nccl")
        self.assertIn("--enable-chunked-prefill", command)
        self.assertIn("--enforce-eager", command)
        self.assertEqual(command[command.index("--max-num-batched-tokens") + 1], "256")
        self.assertEqual(command[command.index("--tensor-parallel-size") + 1], "2")
        self.assertEqual(command[command.index("--data-parallel-size") + 1], "2")

    def test_oversized_scheduler_budget_is_rejected_before_importing_vllm(self):
        result = self.run_cli("--max-batched-tokens", "257", "--dry-run")
        self.assertEqual(result.returncode, 2)
        self.assertIn("256", result.stderr)
        self.assertNotIn("ModuleNotFoundError", result.stderr)


if __name__ == "__main__":
    unittest.main()
