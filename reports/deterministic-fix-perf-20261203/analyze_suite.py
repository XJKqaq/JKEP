"""CPU-only validation and timing summary of the compile-policy experiment."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys


def percentile(values, q):
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def compare(left, right):
    import torch

    assert set(left) == set(right) and left
    rows = []
    for key in sorted(left):
        a, b = left[key], right[key]
        comparable = a["prefix_token_ids"] == b["prefix_token_ids"]
        row = dict(dp_rank=key[0], case=key[1], prompt_sha256=key[2], step=key[3], comparable=comparable)
        if comparable:
            x, y = a["logits"], b["logits"]
            assert x.shape == y.shape and x.dtype == y.dtype
            delta = (x.float() - y.float()).abs()
            row.update(exact=torch.equal(x, y), finite=bool(torch.isfinite(x).all() and torch.isfinite(y).all()),
                       max_abs=delta.max().item(), mean_abs=delta.mean().item(),
                       argmax_equal=a["argmax"] == b["argmax"], vocab_size=x.numel())
        rows.append(row)
    return dict(all_exact=all(r.get("exact", False) and r.get("finite", False) for r in rows),
                max_abs=max((r.get("max_abs", 0) for r in rows), default=0), rows=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    import torch
    from experiments.prefill_piecewise.check_long_results import load_run

    torch.set_num_threads(1)
    manifest = json.loads((args.root / "manifest.json").read_text())
    assert len(manifest["jobs"]) == 8 and all(j["exit_code"] == 0 for j in manifest["jobs"])
    runs, latency = {}, {}
    checked_hashes = 0
    for job in manifest["jobs"]:
        directory = args.root / job["name"]
        signature, values, cases, proof = load_run(directory)
        command = json.loads((directory / "command.json").read_text())
        assert command["environment"]["TORCHINDUCTOR_DETERMINISTIC"] == str(job["policy"])
        for rel, digest in command["source_sha256"].items():
            assert hashlib.sha256((directory / rel).read_bytes()).hexdigest() == digest
            checked_hashes += 1
        reports = [json.loads((directory / f"rank{rank}.json").read_text()) for rank in range(4)]
        assert all(r["status"] == "completed" and len(r["cases"]) == 8
                   and r["backend_proof"][0]["expected_layers"] == 48 for r in reports)
        timings = {}
        for c in reports[0]["cases"]:
            samples = [s["max_rank_e2e_ms"] for s in c["samples"]]
            if c["name"] in manifest["timed_cases"]:
                assert len(samples) == manifest["repeats"]
                assert all(s["full_replays"] == 0 and sum(s["moe_graph_replays"].values()) >= 48
                           for s in c["samples"])
            else:
                assert not samples
            for rank in range(1, 4):
                other = next(x for x in reports[rank]["cases"] if x["name"] == c["name"])
                assert samples == [s["max_rank_e2e_ms"] for s in other["samples"]]
            if samples:
                timings[c["name"]] = dict(samples_ms=samples, median_ms=statistics.median(samples))
                key = (job["variant"], job["policy"], c["name"])
                latency.setdefault(key, []).append(dict(round=job["round"], **timings[c["name"]]))
        runs[(job["round"], job["policy"], job["variant"])] = dict(
            signature=signature, values=values, cases=cases, timings=timings, proof=proof,
            init_seconds=[r["initialization_seconds"] for r in reports],
        )
    reference = next(iter(runs.values()))["signature"]
    assert all(r["signature"] == reference for r in runs.values())
    comparisons = []
    for policy in (0, 1):
        for round_id in (1, 2):
            result = compare(runs[(round_id, policy, "fused")]["values"],
                             runs[(round_id, policy, "pipeline")]["values"])
            comparisons.append(dict(kind="backend_equality", policy=policy, round=round_id, **result))
            if policy:
                assert result["all_exact"], ("fixed backends differ", round_id)
        for variant in ("fused", "pipeline"):
            result = compare(runs[(1, policy, variant)]["values"], runs[(2, policy, variant)]["values"])
            comparisons.append(dict(kind="repeatability", policy=policy, variant=variant, **result))
            if policy:
                assert result["all_exact"], ("fixed cold compiles differ", variant)
    metrics = []
    for variant in ("fused", "pipeline"):
        for case in manifest["timed_cases"]:
            policies = {}
            for policy in (0, 1):
                processes = sorted(latency[(variant, policy, case)], key=lambda p: p["round"])
                assert len(processes) == 2
                samples = [v for process in processes for v in process["samples_ms"]]
                policies[str(policy)] = dict(median_ms=statistics.median(samples), p10_ms=percentile(samples, .1),
                                            p90_ms=percentile(samples, .9), n=len(samples), processes=processes)
            old, new = policies["0"]["median_ms"], policies["1"]["median_ms"]
            changes = [100 * (b["median_ms"] / a["median_ms"] - 1)
                       for a, b in zip(policies["0"]["processes"], policies["1"]["processes"])]
            metrics.append(dict(variant=variant, case=case, policies=policies,
                                latency_change_pct=100 * (new / old - 1), per_round_change_pct=changes))
    fixed_backend_comparisons = []
    for case in manifest["timed_cases"]:
        fused = next(m for m in metrics if m["variant"] == "fused" and m["case"] == case)
        pipeline = next(m for m in metrics if m["variant"] == "pipeline" and m["case"] == case)
        a, b = fused["policies"]["1"]["median_ms"], pipeline["policies"]["1"]["median_ms"]
        fixed_backend_comparisons.append(dict(case=case, fused_ms=a, pipeline_ms=b,
                                             pipeline_latency_change_pct=100 * (b / a - 1)))
    result = dict(
        status="completed", configuration=reference,
        measurement=manifest["timing"], gpu_set=[0, 1, 2, 3],
        independent_compiles_per_condition=2, samples_per_compile=manifest["repeats"],
        source_hashes_verified=checked_hashes, comparisons=comparisons, metrics=metrics,
        total_timing_samples=sum(m["policies"][str(p)]["n"] for m in metrics for p in (0, 1)),
        fixed_strict_comparison_rows=sum(len(c["rows"]) for c in comparisons if c["policy"] == 1),
        all_fixed_exact=all(c["all_exact"] for c in comparisons if c["policy"] == 1),
        fixed_backend_comparisons=fixed_backend_comparisons,
        initialization_seconds=[dict(round=k[0], policy=k[1], variant=k[2],
                                     max_rank_seconds=max(v["init_seconds"])) for k,v in runs.items()],
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({k: result[k] for k in ("all_fixed_exact", "fixed_strict_comparison_rows", "total_timing_samples")}))
    for row in metrics:
        print(json.dumps(dict(variant=row["variant"], case=row["case"],
                              before_ms=row["policies"]["0"]["median_ms"],
                              fixed_ms=row["policies"]["1"]["median_ms"],
                              change_pct=row["latency_change_pct"], per_round_change_pct=row["per_round_change_pct"])))


if __name__ == "__main__":
    main()
