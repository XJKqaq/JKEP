"""调试入口 fixture 的语义检查：非方形尾 block、零块、唯一 Top-K、空来源。"""

import argparse
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from _moe_debug import add_arguments, make_inputs, quantization_error
from debug_moe_quantization import quantize_block_for_demo
from experiments.workspace_reuse.quantization import dequantize_reference


class DebugFixtureTests(unittest.TestCase):
    def test_quantization_error_is_separate_from_backend_parity(self):
        ref = torch.tensor([[1, -2, 3]], dtype=torch.bfloat16)
        actual = ref * 2
        report = quantization_error(actual, ref)
        self.assertAlmostEqual(report["relative_l2"], 1)
        self.assertAlmostEqual(report["cosine_similarity"], 1)
        self.assertAlmostEqual(report["error_sq"], 14)
        self.assertFalse(report["quality_threshold_applied"])
        empty = quantization_error(ref[:0], ref[:0])
        self.assertEqual(empty["elements"], 0)
        self.assertIsNone(empty["relative_l2"])

    def test_block_scale_tail_and_zero(self):
        weight = torch.tensor([[[0, 0, 1, 2, 0], [0, 0, 3, 4, -1],
                                [8, -8, 16, -16, 2]]], dtype=torch.bfloat16)
        q = quantize_block_for_demo(weight, (2, 2))
        expected_scales = torch.tensor([[[1, 4 / 448, 1 / 448],
                                         [8 / 448, 16 / 448, 2 / 448]]])
        torch.testing.assert_close(q.scales, expected_scales, atol=0, rtol=0)
        self.assertEqual(q.values.shape, weight.shape)
        self.assertEqual(q.values.dtype, torch.float8_e4m3fn)
        self.assertTrue(bool((q.values[0, :2, :2].float() == 0).all()))
        restored = dequantize_reference(q)
        self.assertEqual(restored.dtype, torch.bfloat16)
        # 3/scale=336 在 E4M3FN 中舍入成320，乘回4/448后BF16为2.859375。
        # 明确检查量化舍入结果，不能要求与原BF16权重近乎无损。
        expected = weight.clone()
        expected[0, 1, 2] = 2.859375
        torch.testing.assert_close(restored, expected, atol=0, rtol=0)
        # 尾块负数和幅度未发生转置、跨块取错 scale。
        self.assertEqual(float(restored[0, 1, 4]), -1)
        self.assertEqual(float(restored[0, 2, 4]), 2)

    def test_router_shapes_unique_ids_and_ownership(self):
        parser = argparse.ArgumentParser()
        add_arguments(parser, tokens=7)
        args = parser.parse_args([])
        for routing in ("uniform", "hot", "local"):
            args.routing = routing
            for rank in (0, 1):
                x, ids, weights = make_inputs(args, rank, 2, (0, 7), "cpu", 713)
                self.assertEqual(x.shape, (0 if rank == 0 else 7, 64))
                self.assertEqual(ids.shape, (x.shape[0], 2))
                self.assertEqual(x.dtype, torch.bfloat16)
                self.assertEqual(ids.dtype, torch.int32)
                self.assertEqual(weights.dtype, torch.float32)
                self.assertTrue(bool((ids[:, 0] != ids[:, 1]).all()))
                self.assertTrue(bool(((ids >= 0) & (ids < 8)).all()))
                torch.testing.assert_close(weights.sum(-1), torch.ones(x.shape[0]))
                if routing != "uniform":
                    owner = 0 if routing == "hot" else rank
                    self.assertTrue(bool((ids // 4 == owner).all()))


if __name__ == "__main__":
    unittest.main()
