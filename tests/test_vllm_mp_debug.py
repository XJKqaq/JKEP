"""mp学习入口生命周期：单主进程配置、dry-run无GPU及插件注册约束。"""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ENTRY = Path(__file__).resolve().parents[1] / "examples/debug_qwen3_30B_A3B_jkep.py"


class MPDebugTests(unittest.TestCase):
    def test_single_driver_options_keep_pure_ep(self):
        spec = importlib.util.spec_from_file_location("mp_debug", ENTRY)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        options = module.engine_kwargs("/model", "hybrid")
        self.assertEqual(options["distributed_executor_backend"], "mp")
        self.assertEqual(options["tensor_parallel_size"], 4)
        self.assertEqual(options["data_parallel_size"], 1)
        self.assertTrue(options["enable_expert_parallel"])
        self.assertEqual(options["compilation_config"]["cudagraph_mode"], "FULL_AND_PIECEWISE")
        self.assertTrue(module.engine_kwargs("/model", "eager")["enforce_eager"])

    def test_dry_run_does_not_require_torch_or_create_output(self):
        env = os.environ.copy()
        env.pop("LOCAL_RANK", None)
        result = subprocess.run([sys.executable, str(ENTRY), "--dry-run", "--gpus", "0,1,2,3"],
                                check=True, capture_output=True, text=True, env=env)
        report = json.loads(result.stdout)
        self.assertEqual(report["driver"], "single process")
        self.assertEqual(report["worker_creation"], "inside LLM initialization")
        self.assertFalse(Path(report["output"]).exists())


if __name__ == "__main__":
    unittest.main()
