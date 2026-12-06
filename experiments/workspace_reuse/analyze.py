"""Offline matching-prefix value and ABBA latency/memory comparison.

Runs after run_comparison.py completes. No missing sample is interpreted as a
pass, and no timing result is fabricated from functional-only checks.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing existing report")
    import torch

    torch.set_num_threads(1)
    manifest = json.loads((args.root / "manifest.json").read_text())
    assert manifest["status"] == "completed" and len(manifest["jobs"]) == 4
    values = defaultdict(dict)
    timings = defaultdict(lambda: defaultdict(list))
    memory = []
    for job in manifest["jobs"]:
        directory = args.root / job["name"]
        summary = json.loads((directory / "summary.json").read_text())
        assert summary["status"] == "completed"
        assert (
            json.loads((directory / "process-result.json").read_text())["exit_code"]
            == 0
        )
        for name in summary["rank_files"]:
            report = json.loads((directory / name).read_text())
            assert report["status"] == "completed"
            memory.append(
                dict(
                    job=job["name"],
                    rank=report["rank"],
                    proof=report["final_backend_proof"],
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
                        old = values[job["side"]].get(key)
                        if old is not None:
                            assert old["prefix"] == row[
                                "prefix_token_ids"
                            ] and torch.equal(old["logits"], row["logits"])
                        values[job["side"]][key] = dict(
                            prefix=row["prefix_token_ids"], logits=row["logits"]
                        )
                assert case["samples"], (
                    "functional-only job cannot be used as performance measurement"
                )
                if report["rank"] == 0:
                    for sample in case["samples"]:
                        assert sample["moe_graph_replays"]
                        timings[case["name"]][job["side"]].append(
                            dict(job=job["name"], ms=sample["max_rank_e2e_ms"])
                        )
    checked = []
    for key in sorted(set(values["base"]) | set(values["candidate"])):
        a, b = values["base"].get(key), values["candidate"].get(key)
        comparable = a is not None and b is not None and a["prefix"] == b["prefix"]
        row = dict(key=key, comparable=comparable)
        if comparable:
            row.update(
                exact=torch.equal(a["logits"], b["logits"]),
                max_abs_error=(a["logits"].float() - b["logits"].float())
                .abs()
                .max()
                .item(),
            )
        checked.append(row)
    cases = []
    for name, sides in timings.items():
        assert set(sides) == {"base", "candidate"}
        measured = {}
        for side, samples in sides.items():
            raw = sorted(x["ms"] for x in samples)
            assert raw and min(raw) > 0

            def percentile(q):
                index = (len(raw) - 1) * q
                low = int(index)
                high = min(low + 1, len(raw) - 1)
                return raw[low] + (raw[high] - raw[low]) * (index - low)

            measured[side] = dict(
                median_ms=statistics.median(raw),
                minimum_ms=min(raw),
                maximum_ms=max(raw),
                p10_ms=percentile(0.1),
                p90_ms=percentile(0.9),
                count=len(raw),
                samples=samples,
                per_block_median_ms={
                    job: statistics.median(s["ms"] for s in samples if s["job"] == job)
                    for job in sorted({s["job"] for s in samples})
                },
            )
        base, candidate = (
            measured["base"]["median_ms"],
            measured["candidate"]["median_ms"],
        )
        cases.append(
            dict(
                case=name,
                measurements=measured,
                candidate_over_base=candidate / base,
                latency_change_percent=(candidate / base - 1) * 100,
                speedup=base / candidate,
            )
        )
    result = dict(
        status="completed",
        candidate=manifest["candidate"],
        cases=cases,
        logits=checked,
        all_exact=bool(checked) and all(r.get("exact", False) for r in checked),
        memory=memory,
        timing_scope="max-rank E2E; prefill workload and mixed decode workload, not pure MoE time",
        phases=dict(prefill="torch.compile+PIECEWISE", decode="FULL graph replay"),
    )
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(
        json.dumps(
            dict(
                cases=len(cases), logit_rows=len(checked), all_exact=result["all_exact"]
            )
        )
    )


if __name__ == "__main__":
    main()
