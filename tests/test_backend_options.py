"""CPU CLI 回归：删除 workspace 开关后，量化和 Graph 入口仍可独立选择。"""

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.prefill_piecewise.backend_options import (
    add_backend_options,
    capture_sizes,
    validate_backend_options,
)


class BackendOptionsTests(unittest.TestCase):
    def test_tp4_guard_changes_only_staged_library(self):
        from experiments.prefill_piecewise import run
        root = Path(run.__file__).resolve().parents[2]
        original = (root / "jkep/integration/config.py").read_text()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "probe"
            argv = ["run.py", "--model", "unused", "--mode", "hybrid", "--variant", "pipeline",
                    "--tp", "4", "--dp", "2", "--experimental-tp4", "--gpus", "0,1,2,3,4,5,6,7",
                    "--capture-sizes", "16", "128", "256", "--output", str(out)]
            with (patch.object(run.sys, "argv", argv), patch.object(run.subprocess, "Popen") as launch,
                  contextlib.redirect_stdout(io.StringIO())):
                launch.return_value.wait.return_value = 0
                self.assertEqual(run.main(), 0)
            self.assertIn("tp_size not in (1, 2, 4)", (out / "source/jkep/integration/config.py").read_text())
            self.assertIn("p.tensor_parallel_size not in (1, 2, 4)", (out / "source/jkep/integration/runner.py").read_text())
            self.assertEqual((root / "jkep/integration/config.py").read_text(), original)
            command = json.loads((out / "command.json").read_text())["command"]
            self.assertIn("--experimental-tp4", command)
            self.assertNotIn("--verify-moe", command)
            self.assertNotIn("--pipeline-mode", command)
            self.assertTrue((out / "source/experiments/prefill_piecewise/logits_probe.py").is_file())

    def test_cold_compile_policy_reaches_and_is_recorded_for_both_children(self):
        from experiments.prefill_piecewise import run

        for variant in ("fused", "pipeline"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "run"
                argv = ["run.py", "--model", "unused", "--mode", "piecewise",
                        "--variant", variant, "--output", str(out)]
                with (patch.object(run.sys, "argv", argv),
                      patch.dict(run.os.environ, TORCHINDUCTOR_DETERMINISTIC="0"),
                      patch.object(run.subprocess, "Popen") as launch,
                      contextlib.redirect_stdout(io.StringIO())):
                    launch.return_value.wait.return_value = 0
                    self.assertEqual(run.main(), 0)
                env = launch.call_args.kwargs["env"]
                manifest = json.loads((out / "command.json").read_text())
                self.assertEqual(env["TORCHINDUCTOR_DETERMINISTIC"], "1")
                self.assertEqual(manifest["environment"]["TORCHINDUCTOR_DETERMINISTIC"], "1")

    def parse(self, argv):
        parser = argparse.ArgumentParser()
        parser.add_argument(
            "--backend", choices=("original", "simple"), default="simple"
        )
        parser.add_argument("--mode", default="piecewise")
        parser.add_argument("--quick", action="store_true")
        add_backend_options(parser)
        args = parser.parse_args(argv)
        validate_backend_options(parser, args)
        return args

    def test_default_is_baseline_and_fp8_needs_no_workspace_flag(self):
        self.assertEqual(self.parse([]).variant, "base")
        self.assertEqual(self.parse(["--backend", "original"]).variant, "base")
        args = self.parse(["--variant", "fp8", "--fp8-experts", "/models/experts"])
        self.assertEqual(str(args.fp8_experts), "/models/experts")

    def test_removed_workspace_controls_are_rejected(self):
        for argv in (
            ["--workspace"],
            ["--workspace-mib", "256"],
            ["--max-workspaces", "2"],
            ["--variant", "workspace"],
        ):
            with (
                self.subTest(argv=argv),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                self.parse(argv)
            self.assertEqual(error.exception.code, 2)

    def test_incompatible_variants_fail_before_model_loading(self):
        for argv in (
            ["--backend", "original", "--variant", "fp8"],
            ["--fp8-experts", "/models/experts"],
            ["--tile-table", "/tmp/tile.json"],
            ["--variant", "pipeline", "--pipeline-budget-mib", "0"],
            ["--max-batched-tokens", "8192"],
            ["--variant", "fp8", "--max-batched-tokens", "8192"],
            ["--capture-sizes", "128", "128"],
            ["--capture-sizes", "512"],
            ["--chunk-size", "0"],
            ["--decode-batches", "32"],
            ["--mode", "hybrid", "--decode-batches", "32", "--max-seqs", "8"],
            ["--experimental-tp4"],
        ):
            with (
                self.subTest(argv=argv),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.parse(argv)

    def test_long_pipeline_budget_and_graph_buckets(self):
        args = self.parse([
            "--variant", "pipeline", "--max-batched-tokens", "8192",
            "--chunk-size", "2048", "--max-model-len", "9216",
            "--capture-sizes", "128", "4096", "8192",
        ])
        self.assertEqual(capture_sizes(args), [128, 4096, 8192])
        self.assertEqual(args.chunk_size, 2048)
        self.assertEqual(args.max_model_len, 9216)
        args = self.parse(["--variant", "fused", "--max-batched-tokens", "8192"])
        self.assertEqual(capture_sizes(args)[-1], 8192)
        self.assertEqual(capture_sizes(self.parse([])), [16, 64, 128, 256])

    def test_retired_pipeline_controls_are_rejected(self):
        for argv in (
            ["--variant", "pipeline", "--pipeline-mode", "three-stage"],
            ["--variant", "pipeline", "--pipeline-mode", "single"],
            ["--three-stage"],
            ["--verify-moe"],
            ["--variant", "fp8_reference"],
        ):
            with (
                self.subTest(argv=argv),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                self.parse(argv)
            self.assertEqual(error.exception.code, 2)

    def test_long_cases_include_partial_chunk_and_asymmetric_dp(self):
        from experiments.prefill_piecewise.worker import make_cases

        left = {c["name"]: c for c in make_cases(0, False, 512, True)}
        right = {c["name"]: c for c in make_cases(1, False, 512, True)}
        self.assertEqual(left["prefill_b1_s8193"]["input_lengths"], [8193])
        self.assertEqual(left["prefill_b4_s2048"]["input_lengths"], [2048] * 4)
        self.assertEqual(left["asymmetric_dp_long_prefill"]["input_lengths"], [129])
        self.assertEqual(right["asymmetric_dp_long_prefill"]["input_lengths"], [8192])
        self.assertNotEqual(left["prefill_b1_s8192"]["prompts"], right["prefill_b1_s8192"]["prompts"])
        self.assertNotIn("prefill_b1_s8192", {c["name"] for c in make_cases(0, False, 512)})

    def test_decode_batch_and_prompt_mapping(self):
        from experiments.prefill_piecewise.worker import make_decode_cases

        args = self.parse(["--mode", "hybrid", "--decode-batches", "32", "128", "--max-seqs", "128"])
        self.assertEqual(args.decode_batches, [32, 128])
        left = make_decode_cases(0, args.decode_batches, 12, 512)
        right = make_decode_cases(1, args.decode_batches, 12, 512)
        self.assertEqual(len(left[-1]["prompts"]), 32)
        self.assertEqual(len(right[-1]["prompts"]), 128)
        self.assertEqual(len({tuple(p["prompt_token_ids"]) for p in left[1]["prompts"]}), 128)
        self.assertTrue(all(n == 2 for c in left for n in c["input_lengths"]))
        single = make_decode_cases(0, [8192], 4, 151936, prompt_len=1)[0]
        self.assertTrue(all(n == 1 for n in single["input_lengths"]))
        self.assertEqual(len({tuple(p["prompt_token_ids"]) for p in single["prompts"]}), 8192)


if __name__ == "__main__":
    unittest.main()
