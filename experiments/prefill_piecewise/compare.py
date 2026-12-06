"""Compare matching-prefix full-vocabulary logits from the experimental modes."""

import argparse
import json
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compile-dir", type=Path)
    parser.add_argument("--piecewise-dir", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing existing evidence file")
    import torch

    torch.set_num_threads(1)
    observations, modes = {}, {}
    for mode in ("compile", "piecewise"):
        directory = args.root / f"ep2-tp1dp2-{mode}-v1"
        if mode == "compile" and args.compile_dir is not None:
            directory = args.compile_dir
        if mode == "piecewise" and args.piecewise_dir is not None:
            directory = args.piecewise_dir
        assert (
            json.loads((directory / "process-result.json").read_text())["exit_code"]
            == 0
        )
        summary = json.loads((directory / "summary.json").read_text())
        assert summary["status"] == "completed"
        records, proof, timings = {}, [], {}
        for name in summary["rank_files"]:
            report = json.loads((directory / name).read_text())
            assert report["status"] == "completed" and len(report["cases"]) == 11
            proof.append(
                dict(
                    rank=report["rank"],
                    dp_rank=report["dp_rank"],
                    tp_rank=report["tp_rank"],
                    backend=report["backend_proof"],
                    graphs=report["graph_proof"]["graphs"],
                )
            )
            for case in report["cases"]:
                for capture in case["captures"]:
                    payload = torch.load(
                        directory / capture["path"],
                        map_location="cpu",
                        weights_only=True,
                    )
                    for row in payload["records"]:
                        key = (
                            report["dp_rank"],
                            case["name"],
                            row["prompt_sha256"],
                            row["generated_prefix_tokens"],
                        )
                        value = dict(
                            prefix=row["prefix_token_ids"],
                            logits=row["logits"],
                            argmax=row["argmax"],
                        )
                        if key in records:
                            assert records[key]["prefix"] == value["prefix"]
                            assert torch.equal(records[key]["logits"], value["logits"])
                        records[key] = value
                for sample in case["samples"]:
                    if mode == "piecewise":
                        assert sum(sample["moe_graph_replays"].values()) > 0
                    else:
                        assert not any(sample["graph_replays"].values())
                if report["rank"] == 0:
                    timings[case["name"]] = dict(
                        samples_ms=[s["max_rank_e2e_ms"] for s in case["samples"]],
                        median_ms=statistics.median(
                            s["max_rank_e2e_ms"] for s in case["samples"]
                        ),
                        moe_replays=[
                            sum(s["moe_graph_replays"].values())
                            for s in case["samples"]
                        ],
                    )
        observations[mode], modes[mode] = records, dict(proof=proof, timings=timings)
    comparisons = []
    for left, right in (("compile", "piecewise"),):
        a, b = observations[left], observations[right]
        rows = []
        for key in sorted(set(a) | set(b)):
            row = dict(
                dp_rank=key[0],
                case=key[1],
                prompt_sha256=key[2],
                generated_prefix_tokens=key[3],
            )
            comparable = key in a and key in b and a[key]["prefix"] == b[key]["prefix"]
            row["comparable"] = comparable
            if comparable:
                x, y = a[key]["logits"], b[key]["logits"]
                assert x.shape == y.shape and x.dtype == y.dtype
                delta = (x.float() - y.float()).abs()
                row.update(
                    full_vocab=x.numel(),
                    dtype=str(x.dtype),
                    finite=bool(torch.isfinite(x).all() and torch.isfinite(y).all()),
                    exact=torch.equal(x, y),
                    max_abs_error=delta.max().item(),
                    mean_abs_error=delta.mean().item(),
                    close=bool(torch.allclose(x, y, atol=1e-5, rtol=1e-5)),
                    argmax_equal=a[key]["argmax"] == b[key]["argmax"],
                )
            rows.append(row)
        comparisons.append(
            dict(
                left=left,
                right=right,
                rows=rows,
                all_comparable=all(r["comparable"] for r in rows),
                all_exact=all(r.get("exact", False) for r in rows),
                all_close=all(r.get("close", False) for r in rows),
                max_abs_error=max(
                    (r.get("max_abs_error", 0) for r in rows), default=None
                ),
            )
        )
    result = dict(
        status="completed",
        model="first two real Qwen3-30B-A3B layers + original embedding/norm/head",
        tp=1,
        dp=2,
        ep=2,
        physical_gpus=[6, 7],
        modes=modes,
        comparisons=comparisons,
        performance_scope="shared GPUs; timing is diagnostic only, no isolated speedup claim",
        all_exact=all(p["all_exact"] for p in comparisons),
        all_close=all(p["all_close"] for p in comparisons),
    )
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(
        json.dumps(
            dict(
                all_exact=result["all_exact"],
                all_close=result["all_close"],
                pairs=[
                    {k: v for k, v in p.items() if k != "rows"}
                    | dict(rows=len(p["rows"]))
                    for p in comparisons
                ],
            )
        )
    )


if __name__ == "__main__":
    main()
