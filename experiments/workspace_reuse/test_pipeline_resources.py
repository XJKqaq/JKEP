"""CPU 检查流水线预算；没有自管Graph的pin/seal/版本键。"""

import unittest

from experiments.workspace_reuse.resources import PipelinePool


class PipelineResourceTests(unittest.TestCase):
    def test_budget_failure_does_not_allocate_or_evict_pipeline(self):
        pool = PipelinePool(100, 2)
        made = []

        def factory():
            made.append(True)
            return object()

        first = pool.acquire("a", 60, factory)
        self.assertIs(pool.acquire("a", 60, factory), first)
        with self.assertRaises(MemoryError):
            pool.acquire("b", 50, factory)
        self.assertEqual(made, [True])
        self.assertEqual(pool.describe()["storage_bytes"], 60)

    def test_factory_failure_preserves_existing_pipeline_and_budget(self):
        pool = PipelinePool(100, 2)
        first = pool.acquire("a", 40, object)

        def fail():
            raise RuntimeError("pipeline initialization failed")

        with self.assertRaises(RuntimeError):
            pool.acquire("b", 50, fail)
        self.assertEqual(pool.describe()["storage_bytes"], 40)
        self.assertIs(pool.acquire("a", 40, object), first)
        with self.assertRaises(ValueError):
            pool.acquire("a", 41, object)


if __name__ == "__main__":
    unittest.main()
