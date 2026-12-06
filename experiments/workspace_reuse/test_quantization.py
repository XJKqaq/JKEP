"""CPU quantization contract checks; no CUDA allocation."""

import unittest


class QuantizationTests(unittest.TestCase):
    def test_executor_prepares_loaded_weights_once_and_releases_bf16(self):
        import tempfile
        from types import SimpleNamespace

        import torch
        from experiments.workspace_reuse.executor import BackendExecutor

        def layer():
            routed = torch.nn.Module()
            routed.w13_weight = torch.nn.Parameter(
                torch.ones(2, 8, 5).bfloat16(), requires_grad=False
            )
            routed.w2_weight = torch.nn.Parameter(
                torch.ones(2, 5, 4).bfloat16(), requires_grad=False
            )
            return SimpleNamespace(
                routed_experts=routed,
                layer_name="model.layers.0.mlp.experts",
                topology=SimpleNamespace(ep_rank=1, ep_size=2),
            )

        with tempfile.TemporaryDirectory() as directory:
            a, b = layer(), layer()
            writer = BackendExecutor("fp8", save_fp8_experts=directory)
            writer.prepare_weights(
                a, a.routed_experts.w13_weight, a.routed_experts.w2_weight
            )
            # 再次调用必须直接命中准备状态，不重新量化或覆盖 sidecar。
            writer.prepare_weights(
                a, a.routed_experts.w13_weight, a.routed_experts.w2_weight
            )
            self.assertEqual(len(writer.weight_reports), 1)
            reader = BackendExecutor("fp8", fp8_experts=directory)
            reader.prepare_weights(
                b, b.routed_experts.w13_weight, b.routed_experts.w2_weight
            )
            self.assertEqual(reader.weight_reports[0]["source"], "checkpoint")
            for name in ("w13_weight", "w2_weight"):
                first, second = (
                    getattr(a.routed_experts, name),
                    getattr(b.routed_experts, name),
                )
                self.assertEqual(second.dtype, torch.float8_e4m3fn)
                self.assertTrue(
                    torch.equal(first.view(torch.uint8), second.view(torch.uint8))
                )

    def test_import_scale_layouts_without_requantizing(self):
        import torch
        from experiments.workspace_reuse.quantization import (
            adapt_fp8_weight,
            dequantize_reference,
        )

        values = torch.ones(2, 6, 5).to(torch.float8_e4m3fn)
        fixtures = (
            ("tensor", torch.tensor(0.5), None, torch.full((2, 6, 5), 0.5)),
            (
                "expert",
                torch.tensor([0.5, 2.0]),
                None,
                torch.tensor([0.5, 2.0])[:, None, None].expand(2, 6, 5),
            ),
            (
                "gate_up",
                torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
                None,
                torch.tensor(
                    [[1.0, 1.0, 1.0, 2.0, 2.0, 2.0], [3.0, 3.0, 3.0, 4.0, 4.0, 4.0]]
                )[:, :, None].expand(2, 6, 5),
            ),
            (
                "channel",
                torch.arange(1.0, 13.0).reshape(2, 6),
                None,
                torch.arange(1.0, 13.0).reshape(2, 6, 1).expand(2, 6, 5),
            ),
            (
                "block",
                torch.arange(1.0, 13.0).reshape(2, 2, 3),
                (3, 2),
                torch.arange(1.0, 13.0)
                .reshape(2, 2, 3)
                .repeat_interleave(3, 1)
                .repeat_interleave(2, 2)[:, :, :5],
            ),
        )
        for layout, scale, block, expected in fixtures:
            with self.subTest(layout=layout):
                q = adapt_fp8_weight(
                    values, scale, scale_layout=layout, block_shape=block
                )
                self.assertEqual(q.values.data_ptr(), values.data_ptr())
                torch.testing.assert_close(
                    dequantize_reference(q), expected.bfloat16(), rtol=0, atol=0
                )
        q = adapt_fp8_weight(
            values, torch.tensor(2.0), scale_layout="tensor", scale_convention="divide"
        )
        self.assertTrue(
            torch.equal(dequantize_reference(q), torch.full((2, 6, 5), 0.5).bfloat16())
        )

    def test_import_rejects_ambiguous_or_invalid_quantization(self):
        import torch
        from experiments.workspace_reuse.quantization import adapt_fp8_weight

        values = torch.ones(2, 6, 5).to(torch.float8_e4m3fn)
        for scale in (
            torch.tensor(0.0),
            torch.tensor(-1.0),
            torch.tensor(float("nan")),
            torch.tensor(float("inf")),
        ):
            with self.assertRaises(ValueError):
                adapt_fp8_weight(values, scale, scale_layout="tensor")
        with self.assertRaises(ValueError):
            adapt_fp8_weight(values.float(), torch.tensor(1.0), scale_layout="tensor")
        with self.assertRaises(ValueError):
            adapt_fp8_weight(values, torch.ones(2, 2), scale_layout="auto")
        with self.assertRaises(ValueError):
            adapt_fp8_weight(
                values, torch.ones(2, 2, 3), scale_layout="block", block_shape=(4, 4)
            )

    def test_checkpoint_preserves_fp8_bytes_scale_and_ep_identity(self):
        import tempfile

        import torch
        from experiments.workspace_reuse.fp8_checkpoint import (
            load_expert_checkpoint,
            save_expert_checkpoint,
        )
        from experiments.workspace_reuse.quantization import adapt_fp8_weight

        up = adapt_fp8_weight(
            torch.ones(2, 6, 5).to(torch.float8_e4m3fn),
            torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            scale_layout="gate_up",
        )
        down = adapt_fp8_weight(
            torch.ones(2, 5, 3).to(torch.float8_e4m3fn),
            torch.ones(2, 3, 2),
            scale_layout="block",
            block_shape=(2, 2),
        )
        with tempfile.TemporaryDirectory() as directory:
            save_expert_checkpoint(
                directory, "model.layers.0.mlp.experts", 1, 2, up, down
            )
            a, b = load_expert_checkpoint(
                directory,
                "model.layers.0.mlp.experts",
                1,
                2,
                expected_shapes=(up.shape, down.shape),
            )
            for original, actual in ((up, a), (down, b)):
                self.assertTrue(
                    torch.equal(
                        original.values.view(torch.uint8),
                        actual.values.view(torch.uint8),
                    )
                )
                self.assertTrue(torch.equal(original.scales, actual.scales))
                self.assertEqual(original.block_shape, actual.block_shape)
            with self.assertRaises(ValueError):
                load_expert_checkpoint(directory, "model.layers.0.mlp.experts", 1, 4)
            with self.assertRaises(ValueError):
                load_expert_checkpoint(
                    directory,
                    "model.layers.0.mlp.experts",
                    1,
                    2,
                    expected_shapes=((1, 6, 5), (1, 5, 3)),
                )
            with self.assertRaises(FileExistsError):
                save_expert_checkpoint(
                    directory, "model.layers.0.mlp.experts", 1, 2, up, down
                )

    def test_hf_fp8_export_expert_placement_and_gate_up_scales(self):
        import json
        import tempfile
        from pathlib import Path

        import torch
        from experiments.workspace_reuse.export_fp8_experts import export_model
        from experiments.workspace_reuse.fp8_checkpoint import load_expert_checkpoint
        from experiments.workspace_reuse.quantization import dequantize_reference
        from safetensors.torch import save_file

        for block in (None, (2, 2)):
            with self.subTest(block=block), tempfile.TemporaryDirectory() as temp:
                model = Path(temp) / "model"
                model.mkdir()
                config = dict(
                    model_type="qwen3_moe",
                    num_experts=4,
                    num_hidden_layers=1,
                    hidden_size=5,
                    moe_intermediate_size=4,
                    quantization_config=dict(
                        quant_method="fp8", weight_block_size=block
                    ),
                )
                (model / "config.json").write_text(json.dumps(config))
                tensors = {}
                for expert in range(4):
                    for projection, (o, i), multiplier in (
                        ("gate_proj", (4, 5), 1),
                        ("up_proj", (4, 5), 2),
                        ("down_proj", (5, 4), 3),
                    ):
                        prefix = f"model.layers.0.mlp.experts.{expert}.{projection}"
                        tensors[prefix + ".weight"] = torch.full(
                            (o, i), expert + 1.0
                        ).to(torch.float8_e4m3fn)
                        scale = (
                            torch.tensor(float(multiplier))
                            if block is None
                            else torch.full(
                                ((o + 1) // 2, (i + 1) // 2), float(multiplier)
                            )
                        )
                        tensors[
                            prefix
                            + (
                                ".weight_scale"
                                if block is None
                                else ".weight_scale_inv"
                            )
                        ] = scale
                save_file(tensors, str(model / "model.safetensors"))
                report = export_model(model, Path(temp) / "export", ep_size=2)
                self.assertEqual(len(report["files"]), 2)
                for rank in range(2):
                    up, down = load_expert_checkpoint(
                        Path(temp) / "export", "model.layers.0.mlp.experts", rank, 2
                    )
                    u, d = dequantize_reference(up), dequantize_reference(down)
                    for local in range(2):
                        value = rank * 2 + local + 1
                        self.assertTrue(
                            torch.equal(
                                u[local, :4], torch.full((4, 5), value).bfloat16()
                            )
                        )
                        self.assertTrue(
                            torch.equal(
                                u[local, 4:], torch.full((4, 5), 2 * value).bfloat16()
                            )
                        )
                        self.assertTrue(
                            torch.equal(
                                d[local], torch.full((5, 4), 3 * value).bfloat16()
                            )
                        )

    def test_zero_rows_and_representable_extremes(self):
        import torch
        from experiments.workspace_reuse.quantization import (
            dequantize_reference,
            quantize_reference,
        )

        w = torch.tensor([[[0.0, 0.0], [-448.0, 448.0], [1.0, -1.0]]])
        q = quantize_reference(w)
        self.assertEqual(q.values.dtype, torch.float8_e4m3fn)
        torch.testing.assert_close(
            q.scales[0, :2], torch.tensor([1.0, 1.0]), atol=0, rtol=0
        )
        torch.testing.assert_close(
            dequantize_reference(q), w.bfloat16(), atol=0, rtol=0
        )

    def test_bounded_chunks_match_full_reference_and_reject_nonfinite(self):
        import torch
        from experiments.workspace_reuse.quantization import (
            quantize_bounded,
            quantize_reference,
        )

        torch.manual_seed(713)
        w = torch.randn(2, 7, 11).bfloat16()
        q = quantize_reference(w)
        bounded = quantize_bounded(w, rows_per_chunk=3)
        self.assertTrue(
            torch.equal(q.values.view(torch.uint8), bounded.values.view(torch.uint8))
        )
        self.assertTrue(torch.equal(q.scales, bounded.scales))
        bad = w.float()
        bad[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            quantize_reference(bad)


if __name__ == "__main__":
    unittest.main()
