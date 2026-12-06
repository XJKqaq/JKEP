"""离线检查长Prefill整批/流水线的完整词表logits与实际Graph回放证据。"""

import argparse
import json
from pathlib import Path


def load_run(directory):
    import torch

    assert json.loads((directory / "process-result.json").read_text())["exit_code"] == 0
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["status"] == "completed"
    records, cases, proofs = {}, {}, []
    signature = None
    for filename in summary["rank_files"]:
        report = json.loads((directory / filename).read_text())
        assert report["status"] == "completed" and report["mode"] == "piecewise"
        options = report["options"]
        current = {key: options[key] for key in (
            "model", "seed", "dtype", "max_num_batched_tokens", "max_model_len",
            "tensor_parallel_size", "data_parallel_size", "compilation_config",
        )}
        if signature is None:
            signature = current
        assert signature == current
        assert options["enable_prefix_caching"] is False
        backend = report["backend_proof"][0]
        assert len(backend["inventory"]) == summary["layers"]
        assert "PIECEWISE" in backend["cudagraph_mode"]
        assert backend["compiler_backend"] == "inductor"
        variant = backend["backend_extension"]["variant"]
        assert variant in ("fused", "pipeline")
        rank_cases = []
        for case in report["cases"]:
            assert case["functional_moe_replays"] > 0
            assert case["functional_full_replays"] == 0
            graphs = case["functional_moe_graphs"]
            assert graphs and all(g["captured"] and g["replays"] > 0 for g in graphs)
            layers = {name for graph in graphs for name in graph["layers"]}
            assert len(layers) == summary["layers"], (case["name"], len(layers))
            capacities, rounds = [], []
            if variant == "pipeline":
                for graph in graphs:
                    assert graph.get("pipeline_layers")
                    for row in graph["pipeline_layers"].values():
                        capacity = max(row["source_rows"])
                        assert row["rounds"] == max(1, (capacity + row["chunk_size"] - 1) // row["chunk_size"])
                        capacities.append(capacity)
                        rounds.append(row["rounds"])
                scheduled = min(sum(case["input_lengths"]), options["max_num_batched_tokens"])
                minimum_capacity = (scheduled + options["tensor_parallel_size"] - 1) // options["tensor_parallel_size"]
                assert max(capacities) >= minimum_capacity, (case["name"], capacities, minimum_capacity)
            row = dict(
                name=case["name"], dp_rank=report["dp_rank"], tp_rank=report["tp_rank"],
                input_lengths=case["input_lengths"], token_ids=case["token_ids"],
                moe_replays=case["functional_moe_replays"], source_capacities=sorted(set(capacities)),
                pipeline_rounds=sorted(set(rounds)),
            )
            rank_cases.append(row)
            case_key = (report["dp_rank"], case["name"])
            if case_key in cases:
                assert cases[case_key]["token_ids"] == row["token_ids"]
            cases[case_key] = row
            for capture in case["captures"]:
                payload = torch.load(directory / capture["path"], map_location="cpu", weights_only=True)
                for record in payload["records"]:
                    key = (report["dp_rank"], case["name"], record["prompt_sha256"], record["generated_prefix_tokens"])
                    if key in records:
                        assert records[key]["prefix_token_ids"] == record["prefix_token_ids"]
                        assert torch.equal(records[key]["logits"], record["logits"])
                    records[key] = record
        proofs.append(dict(rank=report["rank"], variant=variant, cases=rank_cases,
                           memory_allocated=report["final_backend_proof"][0]["cuda_memory_allocated"],
                           memory_peak=report["final_backend_proof"][0]["cuda_max_memory_allocated"]))
    return signature, records, cases, proofs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whole", type=Path, required=True)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    config, whole, whole_cases, whole_proof = load_run(args.whole)
    other, pipeline, pipeline_cases, pipeline_proof = load_run(args.pipeline)
    assert config == other and set(whole) == set(pipeline) and set(whole_cases) == set(pipeline_cases)
    assert whole
    token_differences = [dict(dp_rank=k[0], case=k[1], whole=whole_cases[k]["token_ids"],
                              pipeline=pipeline_cases[k]["token_ids"])
                         for k in whole_cases if whole_cases[k]["token_ids"] != pipeline_cases[k]["token_ids"]]
    rows = []
    for key in sorted(whole):
        a, b = whole[key], pipeline[key]
        if a["prefix_token_ids"] != b["prefix_token_ids"]:
            rows.append(dict(dp_rank=key[0], case=key[1], prompt_sha256=key[2],
                             generated_prefix_tokens=key[3], comparable=False,
                             exact=False, finite=False, close=False, argmax_equal=False))
            continue
        x, y = a["logits"], b["logits"]
        assert x.shape == y.shape and x.dtype == y.dtype
        delta = (x.float() - y.float()).abs()
        rows.append(dict(dp_rank=key[0], case=key[1], prompt_sha256=key[2], generated_prefix_tokens=key[3], comparable=True,
                         vocab_size=x.numel(), finite=bool(torch.isfinite(x).all() and torch.isfinite(y).all()),
                         exact=torch.equal(x, y), close=torch.allclose(x, y, atol=args.atol, rtol=args.rtol),
                         max_abs_error=delta.max().item(), mean_abs_error=delta.mean().item(),
                         argmax_equal=a["argmax"] == b["argmax"]))
    result = dict(config=config, rows=rows, atol=args.atol, rtol=args.rtol, token_differences=token_differences,
                  all_exact=all(r["exact"] for r in rows),
                  all_close=not token_differences and all(r["finite"] and r["close"] and r["argmax_equal"] for r in rows),
                  max_abs_error=max((r.get("max_abs_error", 0) for r in rows), default=0),
                  whole_proof=whole_proof, pipeline_proof=pipeline_proof)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({k: result[k] for k in ("all_exact", "all_close", "max_abs_error")} | dict(rows=len(rows))))
    assert result["all_close"]


if __name__ == "__main__":
    main()
