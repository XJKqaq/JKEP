"""打包可放入vLLM工作区的独立后端调试源码，不依赖外部源码路径。"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    target = args.output.resolve()
    target.mkdir(parents=True, exist_ok=False)
    # 复用原驱动的配置适配规则，只执行准备，不加载torch/vLLM或申请GPU。
    with tempfile.TemporaryDirectory(prefix="jkep-bundle-") as temporary:
        prepared = Path(temporary) / "prepared"
        subprocess.run([sys.executable, str(root / "test/debug_vllm_engine.py"),
                        "--model", "/unused/model", "--gpus", "4,5,6,7",
                        "--output", str(prepared), "--prepare-only"], check=True, capture_output=True)
        shutil.copytree(prepared / "source/jkep", target / "jkep")
        shutil.copy2(prepared / "guard-only.patch", target / "compile-config.patch")
        shutil.copy2(root / "experiments/prefill_piecewise/worker.py", target / "debug_worker.py")
    for directory in ("reference", "experiments/workspace_reuse"):
        shutil.copytree(root / directory, target / directory,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for filename in ("backend_options.py", "decode_observer.py", "verify_moe.py", "run.py", "worker.py"):
        path = target / "experiments/prefill_piecewise" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / "experiments/prefill_piecewise" / filename, path)
    for filename in ("validate_vllm_moe_logits.py", "test_moe_debug_entries.py"):
        path = target / "checks" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / "checks" / filename, path)
    for filename in ("_moe_debug.py", "debug_moe_quantization.py", "debug_moe_pipeline.py", "debug_vllm_engine.py"):
        path = target / "test" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / "test" / filename, path)
    # 固定脚本可直接调试，整个包无需生成临时源码副本。
    shutil.copy2(Path(__file__).with_name("vllm_bundle_launcher.py"), target / "debug_engine.py")
    shutil.copy2(Path(__file__).with_name("vllm_direct_runtime.py"), target / "direct_runtime.py")
    shutil.copy2(Path(__file__).with_name("debug_qwen3_30B_A3B_jkep_mp.py"),
                 target / "debug_qwen3_30B_A3B_jkep.py")
    # 仅本独立调试包放开TP4/DP1；主后端的拓扑限制不变。
    config = target / "jkep/integration/config.py"
    text = config.read_text().replace(
        "tp_size not in (1, 2)",
        "tp_size not in (1, 2, 4) or (tp_size == 4 and dp_size != 1)",
    )
    config.write_text(text)
    runner = target / "jkep/integration/runner.py"
    text = runner.read_text().replace(
        "p.tensor_parallel_size not in (1, 2)",
        "p.tensor_parallel_size not in (1, 2, 4) or (p.tensor_parallel_size == 4 and p.data_parallel_size != 1)",
    ).replace("JK-EP requires TP2/DP1,2 or TP1/DP2",
              "JK-EP debug requires TP4/DP1, TP2/DP1,2 or TP1/DP2")
    runner.write_text(text)
    plugin = target / "jkep_debug-0.1.0.dist-info"
    plugin.mkdir()
    (plugin / "METADATA").write_text("Metadata-Version: 2.1\nName: jkep-debug\nVersion: 0.1.0\n")
    (plugin / "entry_points.txt").write_text("[vllm.general_plugins]\njkep_debug = direct_runtime:register\n")
    shutil.copy2(Path(__file__).with_name("VLLM_MP_DEBUG.md"), target / "README.md")
    shutil.copy2(root / "tools/vscode_moe_breakpoints/README.md", target / "BREAKPOINTS.md")
    shutil.copytree(root / "docs/third_party", target / "docs/third_party")
    for name in ("VLLM_ENGINE_DEBUG.md", "EP_FORWARD_TENSORS.md", "MOE_QUANTIZATION_GUIDE.md", "MOE_PIPELINE_GUIDE.md"):
        shutil.copy2(root / name, target / name)
    # 给本包命名空间明确的包边界，避免旧jkep/checks与experiments抢先导入。
    for name in ("checks", "experiments", "experiments/prefill_piecewise", "experiments/workspace_reuse"):
        (target / name / "__init__.py").touch()
    files = {str(p.relative_to(target)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(target.rglob("*")) if p.is_file()}
    (target / "BUNDLE_MANIFEST.json").write_text(json.dumps(dict(
        source="JK-EP", layout="fixed source; no runtime staging", files=files), indent=2))
    print(f"Built {target}: {len(files)} files")


if __name__ == "__main__":
    main()
