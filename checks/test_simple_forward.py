"""简化固定容量前向：本地检查 CLI；有 CUDA 时用真实 NCCL 验证数值。

单卡：python3 -m unittest checks.test_simple_forward -v
双卡：torchrun --standalone --nproc-per-node=2 -m unittest checks.test_simple_forward -v
"""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from datetime import timedelta
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    import torch.distributed as dist


class SimpleDemoTests(unittest.TestCase):
    def test_help_explains_fixed_capacity_without_loading_gpu_dependencies(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "test/debug_ep_forward.py"), "--help"],
            capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--capacity", result.stdout)
        self.assertIn("--tokens", result.stdout)

    def test_insufficient_capacity_fails_before_starting_distributed_workers(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "test/debug_ep_forward.py"),
             "--tokens", "5", "--capacity", "4"],
            capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("capacity", result.stderr)
        self.assertNotIn("ModuleNotFoundError", result.stderr)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class FixedSimpleForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or not dist.is_nccl_available():
            raise unittest.SkipTest("CUDA and NCCL are required")
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        cls.temp = tempfile.TemporaryDirectory()
        options = {} if "RANK" in os.environ else {
            "init_method": "file://" + str(Path(cls.temp.name) / "nccl-init"),
            "rank": 0, "world_size": 1,
        }
        dist.init_process_group("nccl", timeout=timedelta(seconds=180), **options)
        cls.rank, cls.size = dist.get_rank(), dist.get_world_size()
        if cls.size not in (1, 2, 4):
            dist.destroy_process_group()
            cls.temp.cleanup()
            raise unittest.SkipTest("checks cover EP=1/2/4")

    @classmethod
    def tearDownClass(cls):
        dist.destroy_process_group()
        cls.temp.cleanup()

    def test_outputs_match_original_fixed_path_and_independent_reference(self):
        # 捕获错误的 gather/逆索引、重复加权、owner 归约次序及旧路由残留。
        from jkep.model.moe_simple import ep_forward_simple
        from jkep.model.deduplicated_moe import ep_forward
        from jkep.model.contracts import validate_inputs
        from jkep.distributed.topology import ExpertParallelTopology
        from reference.moe import ep_forward_reference, moe_reference

        for h, f in ((32, 48), (96, 80)):
            torch.manual_seed(804)
            all_up = (torch.randn(8, 2 * f, h, device="cuda") * .08).bfloat16()
            all_down = (torch.randn(8, h, f, device="cuda") * .08).bfloat16()
            local = 8 // self.size
            begin = self.rank * local
            up = all_up[begin:begin + local].contiguous()
            down = all_down[begin:begin + local].contiguous()
            for k in (1, 2, 8):
                for case in ("uneven", "empty_source", "all_empty", "single", "hot_owner", "capacity_limit"):
                    n = self.rank + 3
                    if case == "empty_source" and self.rank == 0:
                        n = 0
                    if case == "all_empty":
                        n = 0
                    if case == "single":
                        n = 1
                    capacity = self.size + 2
                    if case == "capacity_limit":
                        n = capacity = 256
                    torch.manual_seed(119 + self.rank)
                    x = torch.randn(n, h, device="cuda").bfloat16()
                    ids = (torch.arange(n * k, device="cuda").reshape(n, k) + self.rank) % 8
                    if case == "hot_owner":
                        ids = (ids % local).contiguous()
                    weights = torch.softmax(torch.randn(n, k, device="cuda"), -1)
                    with self.subTest(h=h, f=f, k=k, case=case), torch.no_grad():
                        validate_inputs(x, ids, weights, up, down, ExpertParallelTopology(8, self.size, self.rank))
                        actual = ep_forward_simple(x, ids, weights, up, down, dist.group.WORLD, capacity)
                        expected, _ = ep_forward(
                            x, ids, weights, up, down, dist.group.WORLD,
                            fixed_capacity=capacity,
                        )
                        reference, _ = ep_forward_reference(x, ids, weights, up, down, dist.group.WORLD)
                        single_gpu = moe_reference(x, ids, weights, all_up, all_down, ep_size=self.size)
                        self.assertEqual((actual.shape, actual.dtype, actual.device),
                                         (x.shape, x.dtype, x.device))
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                        torch.testing.assert_close(actual, reference, atol=.02, rtol=.02)
                        torch.testing.assert_close(actual, single_gpu, atol=.02, rtol=.02)

    def test_invalid_capacity_or_dtype_fails_before_payload_collectives(self):
        from jkep.model.moe_simple import ep_forward_simple

        x = torch.zeros(2, 32, device="cuda", dtype=torch.bfloat16)
        ids = torch.zeros(2, 1, device="cuda", dtype=torch.int64)
        weights = torch.ones(2, 1, device="cuda")
        up = torch.zeros(8 // self.size, 96, 32, device="cuda", dtype=x.dtype)
        down = torch.zeros(8 // self.size, 32, 48, device="cuda", dtype=x.dtype)
        for capacity in (0, 1, 257):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                ep_forward_simple(x, ids, weights, up, down, dist.group.WORLD, capacity)
        with self.assertRaises(TypeError):
            ep_forward_simple(x.float(), ids, weights, up.float(), down.float(), dist.group.WORLD, 2)


if __name__ == "__main__":
    unittest.main()
