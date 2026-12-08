"""Export the current implementation and examples to a clean server directory."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    target = args.output.resolve()
    if target == root or root in target.parents:
        parser.error("output must be outside the repository")
    target.mkdir(parents=True, exist_ok=False)
    for directory in ("jkep", "examples", "experiments", "benchmarks", "docs"):
        shutil.copytree(
            root / directory, target / directory,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*-check.png", "*-mobile.png"),
        )
    for filename in ("README.md", "pyproject.toml", "requirements.txt", "requirements-vllm.txt"):
        shutil.copy2(root / filename, target / filename)
    files = {
        str(p.relative_to(target)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(target.rglob("*")) if p.is_file()
    }
    (target / "BUNDLE_MANIFEST.json").write_text(json.dumps(dict(
        source="JK-EP", layout="current package and examples", files=files,
    ), indent=2) + "\n")
    print(f"Built {target}: {len(files)} files; install with pip install --no-deps -e {target}")


if __name__ == "__main__":
    main()
