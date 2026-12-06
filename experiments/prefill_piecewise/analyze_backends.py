"""离线汇总 original/simple 的 PIECEWISE 配对样本和同前缀 logits。"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics


def stats(values):
    ordered = sorted(values)

    def quantile(q):
        index = (len(ordered) - 1) * q
        low = int(index)
        high = min(low + 1, len(ordered) - 1)
        return ordered[low] + (ordered[high] - ordered[low]) * (index - low)

    return dict(
        median=statistics.median(ordered),
        p10=quantile(0.1),
        p90=quantile(0.9),
        count=len(ordered),
        samples=values,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    manifest = json.loads((args.root / "manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert [j["backend"] for j in manifest["jobs"]] == [
        "original",
        "simple",
        "simple",
        "original",
    ]
    rows, jobs, proofs, logits = {}, {}, [], {}
    checks = []
    timing_count = 0
    for job in manifest["jobs"]:
        assert job["exit_code"] == 0
        name, backend = job["name"], job["backend"]
        root = args.root / name
        reports = [
            json.loads(p.read_text()) for p in sorted(root.glob("rank[0-9]*.json"))
        ]
        assert len(reports) == len(manifest["gpus"])
        found = {}
        local = {}
        for report in reports:
            assert report["status"] == "completed" and report["backend"] == backend
            assert report["options"]["compilation_config"]["mode"] == 3
            assert (
                report["options"]["compilation_config"]["cudagraph_mode"] == "PIECEWISE"
            )
            assert report.get("variant", "base") == "base"
            assert not report.get("workspace_enabled", False)
            proof = report["backend_proof"][0]
            assert proof["expected_layers"] == 48 and len(proof["inventory"]) == 48
            assert proof["compiler_backend"] == "inductor"
            assert all(x["comparison_backend"] == backend for x in proof["inventory"])
            for case in report["cases"]:
                assert case["steps"] == 1
                assert (
                    case["functional_moe_replays"] > 0
                    and case["functional_full_replays"] == 0
                )
                assert all(
                    s["moe_graph_replays"] and s["full_replays"] == 0
                    for s in case["samples"]
                )
                proofs.append(
                    dict(
                        job=name,
                        rank=report["rank"],
                        case=case["name"],
                        functional_moe=case["functional_moe_replays"],
                        functional_full=0,
                        sample_moe=[
                            sum(s["moe_graph_replays"].values())
                            for s in case["samples"]
                        ],
                    )
                )
                if report["rank"] == 0:
                    local[case["name"]] = stats(
                        [s["max_rank_e2e_ms"] for s in case["samples"]]
                    )
                    timing_count += len(case["samples"])
                    entry = rows.setdefault(
                        case["name"],
                        dict(
                            input_lengths=case["input_lengths"],
                            dp_size=report["options"]["data_parallel_size"],
                            original=[],
                            simple=[],
                        ),
                    )
                    entry[backend].extend(local[case["name"]]["samples"])
                for capture in case["captures"]:
                    payload = torch.load(
                        root / capture["path"], map_location="cpu", weights_only=True
                    )
                    for observation in payload["records"]:
                        key = (
                            report["dp_rank"],
                            case["name"],
                            observation["prompt_sha256"],
                            tuple(observation["prefix_token_ids"]),
                        )
                        value = observation["logits"]
                        if key in found:
                            assert torch.equal(found[key], value), "TP replicas differ"
                        else:
                            found[key] = value
        expected_rows = (
            sum(len(c["input_lengths"]) for c in reports[0]["cases"])
            * reports[0]["options"]["data_parallel_size"]
        )
        assert len(found) == expected_rows and expected_rows > 0, (
            name,
            len(found),
            expected_rows,
        )
        jobs[name] = dict(backend=backend, measurements=local, unique_logits=len(found))
        logits[name] = found
    reference = logits[manifest["jobs"][0]["name"]]
    for name, found in list(logits.items())[1:]:
        assert set(found) == set(reference), "different consumed prefixes"
        for key in sorted(reference):
            a, b = reference[key], found[key]
            assert a.shape == b.shape and a.dtype == b.dtype
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            error = float((a.float() - b.float()).abs().max())
            checks.append(
                dict(
                    job=name,
                    dp_rank=key[0],
                    case=key[1],
                    prompt_sha256=key[2],
                    exact=torch.equal(a, b),
                    max_abs=error,
                    vocabulary=a.numel(),
                )
            )
    measurements = []
    for case, item in rows.items():
        original, simple = stats(item["original"]), stats(item["simple"])
        median_original = original["median"]
        total_inputs = sum(item["input_lengths"]) * item["dp_size"]
        measurements.append(
            dict(
                case=case,
                input_lengths=item["input_lengths"],
                original=original,
                simple=simple,
                ratio=simple["median"] / median_original,
                percent_change=(simple["median"] / median_original - 1) * 100,
                original_input_tokens_per_second=total_inputs * 1000 / median_original,
                simple_input_tokens_per_second=total_inputs * 1000 / simple["median"],
                block_medians={
                    name: job["measurements"][case]["median"]
                    for name, job in jobs.items()
                },
            )
        )
    core_files = [
        "jkep/model/moe_simple.py",
        "jkep/model/deduplicated_moe.py",
        "jkep/integration/runner.py",
        "jkep/integration/simple_runner.py",
    ]
    hashes = {
        job["name"]: {
            name: hashlib.sha256(
                (args.root / job["name"] / "source" / name).read_bytes()
            ).hexdigest()
            for name in core_files
        }
        for job in manifest["jobs"]
    }
    result = dict(
        scope="full48 Qwen3-30B-A3B BF16, TP2 DP2 EP4, compile+PIECEWISE both backends; max-rank E2E, includes scheduling/attention/sampling",
        measurements=measurements,
        jobs=jobs,
        graph_proofs=proofs,
        logits_checks=checks,
        all_logits_exact=all(x["exact"] for x in checks),
        max_logits_abs=max(x["max_abs"] for x in checks),
        timing_samples=timing_count,
        core_file_sha256=hashes,
        limitations="short repeats on a shared host; ABBA block drift retained; no eager comparison, no kernel-only gain or production p99 claim",
    )
    args.output.write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            dict(
                all_logits_exact=result["all_logits_exact"],
                max_logits_abs=result["max_logits_abs"],
                timing_samples=timing_count,
                logits_comparisons=len(checks),
            )
        )
    )


if __name__ == "__main__":
    main()
