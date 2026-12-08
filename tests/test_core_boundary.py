"""可部署的 jkep 核心不能依赖外围验证、测试或 Reference 代码。"""

import ast
from pathlib import Path
import unittest


class CoreBoundaryTests(unittest.TestCase):
    def test_core_has_no_reference_or_test_dependencies(self):
        root = Path(__file__).resolve().parents[1] / "jkep"
        for path in root.rglob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [x.name for x in node.names]
                if isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                for name in names:
                    self.assertNotIn(
                        name.split(".")[0],
                        {"reference", "validation", "tests", "examples"},
                        (path, name),
                    )
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.assertNotIn("reference", node.name, path)


if __name__ == "__main__":
    unittest.main()
