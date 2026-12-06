"""Copy real checkpoint tensors for the first few layers; never modify the source."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=2)
    args = parser.parse_args()
    config = json.loads((args.model / "config.json").read_text())
    if not 1 <= args.layers <= config["num_hidden_layers"]:
        parser.error("layers must be within the original checkpoint depth")
    source_index = args.model / "model.safetensors.index.json"
    index = json.loads(source_index.read_text())
    selected = defaultdict(list)
    for key, shard in index["weight_map"].items():
        match = re.search(r"(?:^|\.)layers\.(\d+)\.", key)
        if match is None or int(match.group(1)) < args.layers:
            selected[shard].append(key)
    args.output.mkdir(parents=True, exist_ok=False)
    from safetensors import safe_open
    from safetensors.torch import save_file

    output_index, total = {}, 0
    for number, (shard, names) in enumerate(sorted(selected.items())):
        with safe_open(args.model / shard, framework="pt", device="cpu") as handle:
            tensors = {name: handle.get_tensor(name) for name in names}
        filename = f"model-{number + 1:05d}-of-{len(selected):05d}.safetensors"
        save_file(tensors, args.output / filename, metadata={"format": "pt"})
        total += sum(t.numel() * t.element_size() for t in tensors.values())
        output_index.update({name: filename for name in names})
        del tensors
        print(filename, len(names), flush=True)
    original_depth = config["num_hidden_layers"]
    config["num_hidden_layers"] = args.layers
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    (args.output / "model.safetensors.index.json").write_text(
        json.dumps(
            dict(metadata=dict(total_size=total), weight_map=output_index), indent=2
        )
    )
    (args.output / "origin.json").write_text(
        json.dumps(
            dict(
                source=str(args.model),
                original_layers=original_depth,
                selected_layers=args.layers,
                total_bytes=total,
                tensor_count=len(output_index),
                tensor_values="unchanged real weights",
                source_index_sha256=hashlib.sha256(
                    source_index.read_bytes()
                ).hexdigest(),
                limitation="truncated architecture; valid for compatibility, not full-model performance or quality",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
