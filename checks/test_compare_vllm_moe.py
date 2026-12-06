"""CPU checks for the offline comparison harness; no vLLM/GPU imports."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks/compare_vllm_moe.py"


class OfflineComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("compare_vllm_moe", SCRIPT)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_workloads_are_repeatable_and_dp_distinct(self):
        build = self.module.build_cases
        first = build(0, 151936, 32)
        self.assertEqual(first, build(0, 151936, 32))
        second = build(1, 151936, 32)
        self.assertEqual(len(first), 9)
        for a, b in zip(first, second, strict=True):
            self.assertEqual((a["name"], a["batch_size"], a["seq_len"]),
                             (b["name"], b["batch_size"], b["seq_len"]))
            self.assertNotEqual(a["prompts"], b["prompts"])
            self.assertTrue(all(len(p["prompt_token_ids"]) == a["seq_len"]
                                for p in a["prompts"]))

    def test_metrics_and_output_count_are_validated(self):
        case = self.module.build_cases(0, 151936, 4)[0]
        metrics = SimpleNamespace(scheduled_ts=10, first_token_ts=11, last_token_ts=14,
                                  num_generation_tokens=4, is_corrupted=False)
        output = SimpleNamespace(prompt_token_ids=case["prompts"][0]["prompt_token_ids"],
                                 outputs=[SimpleNamespace(token_ids=[1, 2, 3, 4])],
                                 num_cached_tokens=0, metrics=metrics)
        result = self.module.validate_outputs(case, [output])
        self.assertEqual(result["intervals"]["prefill_batch_ms"], 1000)
        self.assertEqual(result["intervals"]["decode_step_ms"], 1000)
        metrics.num_generation_tokens = 3
        with self.assertRaisesRegex(RuntimeError, "generated-token"):
            self.module.validate_outputs(case, [output])

    def test_absent_metrics_remain_explicit(self):
        case = self.module.build_cases(0, 151936, 2)[0]
        output = SimpleNamespace(prompt_token_ids=case["prompts"][0]["prompt_token_ids"],
                                 outputs=[SimpleNamespace(token_ids=[1, 2])],
                                 num_cached_tokens=0, metrics=None)
        result = self.module.validate_outputs(case, [output])
        self.assertIsNone(result["intervals"])
        self.assertEqual(result["missing_request_metrics"], 1)

    def test_graph_claim_requires_observed_replay(self):
        check = self.module.validate_replay_count
        check("graph", 1, 0)
        check("graph", 4, 3)
        check("eager", 4, 0)
        with self.assertRaisesRegex(RuntimeError, "replay"):
            check("graph", 4, 0)
        with self.assertRaisesRegex(RuntimeError, "eager"):
            check("eager", 4, 1)


if __name__ == "__main__":
    unittest.main()
