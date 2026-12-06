"""性能测量CLI的边界契约；数值和Graph正确性在真实GPU计时前检查。"""

from pathlib import Path
import subprocess
import sys
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks/compare_moe_modes.py"


class MoeModeBenchmarkTests(unittest.TestCase):
    def test_help_exposes_modes_and_routing_without_loading_cuda(self):
        result = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--modes", result.stdout)
        self.assertIn("--routing", result.stdout)

    def test_capacity_overflow_is_rejected_before_importing_torch(self):
        result = subprocess.run([sys.executable, str(SCRIPT), "--tokens", "257", "--output", "unused.json"],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 2)
        self.assertIn("256", result.stderr)
        self.assertNotIn("ModuleNotFoundError", result.stderr)


if __name__ == "__main__":
    unittest.main()
