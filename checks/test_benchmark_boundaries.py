"""补充性能输入集应真正覆盖桶和Token预算边界，且长度统计准确。"""

import importlib.util
from pathlib import Path
import unittest


class BoundaryWorkloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "benchmarks/compare_vllm_boundaries.py"
        spec = importlib.util.spec_from_file_location("boundary_workloads", path)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_graph_has_exact_buckets_and_intermediate_padded_batches(self):
        rows = self.module.build_boundary_cases(0, 151936, 16, "graph")
        self.assertEqual([r["batch_size"] for r in rows[:6]], [2, 3, 7, 8, 15, 31])
        self.assertEqual([r["seq_len"] for r in rows[-3:]], [1, 1, 1])

    def test_mixed_and_length_boundary_payload_totals_are_exact(self):
        rows = self.module.build_boundary_cases(0, 151936, 16, "all")
        self.assertEqual(len(rows), 17)
        lengths = [r["seq_len"] for r in rows if r["name"].startswith("prefill_boundary")]
        self.assertEqual(lengths, [1, 16, 255, 256, 257, 1024])
        for row in rows:
            self.assertEqual(sum(len(p["prompt_token_ids"]) for p in row["prompts"]), row["input_tokens_per_dp"])
        self.assertEqual(rows[-1]["input_tokens_per_dp"], 660)


if __name__ == "__main__":
    unittest.main()
