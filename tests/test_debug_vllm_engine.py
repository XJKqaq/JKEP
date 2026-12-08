"""真实引擎学习入口的CPU启动契约，不导入torch/vLLM。"""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

path = Path(__file__).resolve().parents[1] / "examples/debug_vllm_engine.py"
spec = importlib.util.spec_from_file_location("debug_vllm_engine", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class EngineDebugTests(unittest.TestCase):
    def test_prepare_only_creates_debug_sources_without_workers(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "prepared"
            subprocess.run([sys.executable, str(path), "--model", "/model/Qwen3", "--gpus", "4,5,6,7",
                            "--output", str(output), "--prepare-only"], check=True, capture_output=True, text=True)
            self.assertTrue((output / "probe-worker.py").is_file())
            self.assertTrue((output / "source/jkep/integration/simple_runner.py").is_file())
            self.assertFalse((output / "run.log").exists())
            self.assertEqual(list(output.glob("rank*.json")), [])
            command = json.loads((output / "command.json").read_text())
            self.assertNotIn("--prepare-only", command["command"])

    def test_gpu_indices_resolve_to_uuids_and_reject_busy_cards(self):
        def query(command, **kwargs):
            if "--query-gpu=index,uuid" in command:
                return "0, GPU-zero\n3, GPU-three\n5, GPU-five\n6, GPU-six\n7, GPU-seven\n"
            return "GPU-zero, 123\n"

        with patch("subprocess.check_output", side_effect=query):
            self.assertEqual(module.resolve_gpu_uuids("3,5,6,7"), "GPU-three,GPU-five,GPU-six,GPU-seven")
            with self.assertRaisesRegex(RuntimeError, "占用"):
                module.resolve_gpu_uuids("0,5,6,7")

    def test_real_graph_path_and_independent_variants(self):
        for variant in ("base", "pipeline", "fp8"):
            args = argparse.Namespace(model="/model/Qwen3", gpus="3,5,6,7", variant=variant,
                                      kv_cache_mib=512, prepare_only=False)
            result = module.build_probe_arguments(args, Path("/tmp/debug-vllm"))
            self.assertEqual(result[result.index("--mode") + 1], "hybrid")
            self.assertEqual(result[result.index("--variant") + 1], variant)
            self.assertIn("--check-only", result)
            self.assertNotIn("--dummy-weights", result)
            self.assertEqual(result[result.index("--cases") + 1:], ["prefill_b1_s128", "decode_b4"])
            self.assertNotIn("--prepare-only", result)
            args.prepare_only = True
            self.assertIn("--prepare-only", module.build_probe_arguments(args, Path("/tmp/debug-vllm")))


if __name__ == "__main__":
    unittest.main()
