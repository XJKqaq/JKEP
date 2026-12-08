"""Check syntax, local imports, package entry points, and documentation links."""

import ast
import json
from pathlib import Path
import re
import sys
import tomllib
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("jkep", "examples", "tests", "benchmarks", "experiments", "tools")
LOCAL_PACKAGES = {"jkep", "examples", "tests", "benchmarks", "experiments"}
RETIRED_PACKAGES = {"reference", "validation", "checks", "direct_runtime"}


def module_exists(name):
    location = ROOT.joinpath(*name.split("."))
    return location.is_dir() or location.with_suffix(".py").is_file()


def main():
    errors = []
    files = [p for name in SOURCE_DIRS for p in (ROOT / name).rglob("*.py") if "__pycache__" not in p.parts]
    for file in files:
        try:
            tree = ast.parse(file.read_text(), filename=str(file))
        except SyntaxError as exc:
            errors.append(f"{file.relative_to(ROOT)}: {exc}")
            continue
        for node in ast.walk(tree):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for name in names:
                top = name.split(".")[0]
                if top in RETIRED_PACKAGES or (top in LOCAL_PACKAGES and not module_exists(name)):
                    errors.append(f"{file.relative_to(ROOT)}:{node.lineno}: missing or retired module {name}")
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    for name, target in config["project"]["entry-points"]["vllm.general_plugins"].items():
        module, attribute = target.split(":")
        if not module_exists(module):
            errors.append(f"plugin {name}: missing module {module}")
            continue
        tree = ast.parse(ROOT.joinpath(*module.split(".")).with_suffix(".py").read_text())
        if not any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == attribute for node in tree.body):
            errors.append(f"plugin {name}: missing attribute {attribute}")
    markdown = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *(ROOT / "docs").rglob("*.md")]
    for file in markdown:
        text = re.sub(r"```[^\n]*\n.*?```", "", file.read_text(), flags=re.S)
        for match in re.finditer(r"!?\[[^\]\n]*\]\(([^\s)]+)\)", text):
            target = match.group(1).strip("<>")
            uri = urlsplit(target)
            if uri.scheme or uri.netloc or not uri.path:
                continue
            destination = file.parent / unquote(uri.path)
            if not destination.exists():
                errors.append(f"{file.relative_to(ROOT)}: broken link {target}")
    launch = json.loads((ROOT / ".vscode/launch.json").read_text())
    for item in launch["configurations"]:
        entry = item.get("program")
        if entry:
            location = Path(entry.replace("${workspaceFolder}", str(ROOT)))
            if not location.is_file():
                errors.append(f"VS Code {item['name']}: missing program {entry}")
        for arg in item.get("args", []):
            if arg.endswith(".py") and not (ROOT / arg).is_file():
                errors.append(f"VS Code {item['name']}: missing script {arg}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"OK: {len(files)} Python files, plugin entry points, and {len(markdown)} Markdown files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
