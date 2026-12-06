"""离线复核大N扫描、独立复测与Nsight区间；不启动GPU。"""

import argparse
import json
from pathlib import Path
import sqlite3
import statistics


def summary(values):
    ordered = sorted(values)

    def percentile(q):
        i = q * (len(ordered) - 1)
        j = int(i)
        return ordered[j] + (ordered[min(j + 1, len(ordered) - 1)] - ordered[j]) * (
            i - j
        )

    return dict(
        count=len(values),
        median=statistics.median(values),
        p10=percentile(0.1),
        p90=percentile(0.9),
        samples=values,
    )


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    jobs = {
        name: json.loads(
            (args.data / f"large-pipeline-20261203-{name}.json").read_text()
        )
        for name in ["scan-ep2-v1", "repeat-forward", "repeat-reverse", "repeat-hot"]
    }
    count = 0
    checks = 0
    for name, job in jobs.items():
        assert job["status"] == "completed" and job["ep_size"] == 2
        for row in job["results"]:
            assert len(row["rank_errors"]) == 2
            for observations in row["rank_errors"]:
                assert all(x["exact"] and x["max_abs"] == 0 for x in observations)
                checks += len(observations)
            assert row["buffer_bytes"]["serial"] == row["buffer_bytes"]["pipeline"]
            for values in row["samples_ms"].values():
                assert len(values) == job["repeats"]
                count += len(values)
    combined = {name: [] for name in ["whole", "serial", "pipeline"]}
    repeat_results = []
    for name in ["repeat-forward", "repeat-reverse"]:
        row = next(
            x
            for x in jobs[name]["results"]
            if x["tokens"] == 8192 and x["chunk_size"] == 2048
        )
        assert row["whole_tile"] == row["chunk_tile"]
        for candidate, values in row["samples_ms"].items():
            combined[candidate] += values
        repeat_results.append(dict(job=name, **row))
    stats = {name: summary(values) for name, values in combined.items()}
    reduction_vs_whole = 1 - stats["pipeline"]["median"] / stats["whole"]["median"]
    reduction_vs_serial = 1 - stats["pipeline"]["median"] / stats["serial"]["median"]
    speedup = stats["whole"]["median"] / stats["pipeline"]["median"]
    conn = sqlite3.connect(args.data / "large-pipeline-20261203-nsys.sqlite")
    conn.row_factory = sqlite3.Row
    profiles = []
    for rng in conn.execute(
        "select n.start,n.end,coalesce(n.text,s.value) name,n.globalTid from NVTX_EVENTS n left join StringIds s on n.textId=s.id where coalesce(n.text,s.value) like 'R6_%'"
    ):
        pid = (rng["globalTid"] >> 24) << 24
        kernels = [
            dict(x)
            for x in conn.execute(
                "select k.start,k.end,s.value name,k.streamId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id where k.globalPid=? and k.start>=? and k.end<=? order by k.start",
                (pid, rng["start"], rng["end"]),
            )
        ]
        comm = union([(x["start"], x["end"]) for x in kernels if "nccl" in x["name"]])
        compute = union(
            [(x["start"], x["end"]) for x in kernels if "nccl" not in x["name"]]
        )
        expert = union(
            [
                (x["start"], x["end"])
                for x in kernels
                if x["name"] in ("grouped_gate_up_swiglu_kernel", "grouped_gemm_kernel")
            ]
        )
        overlap = sum(
            max(0, min(b, d) - max(a, c)) for a, b in comm for c, d in compute
        )
        expert_overlap = sum(
            max(0, min(b, d) - max(a, c)) for a, b in comm for c, d in expert
        )
        ct = sum(b - a for a, b in comm)
        gt = sum(b - a for a, b in compute)
        profiles.append(
            dict(
                range=rng["name"],
                pid=pid,
                replays=3,
                communication_residency_ms=ct / 1e6,
                compute_residency_ms=gt / 1e6,
                overlap_ms=overlap / 1e6,
                expert_overlap_ms=expert_overlap / 1e6,
                exposed_communication_ms=(ct - overlap) / 1e6,
                communication_overlap_ratio=overlap / ct,
                gpu_span_ms=(
                    max(x["end"] for x in kernels) - min(x["start"] for x in kernels)
                )
                / 1e6,
                kernels=kernels,
            )
        )
    assert len(profiles) == 6
    assert all(x["overlap_ms"] == 0 for x in profiles if x["range"] != "R6_pipeline")
    assert all(
        x["overlap_ms"] > 0 and x["expert_overlap_ms"] > 0
        for x in profiles
        if x["range"] == "R6_pipeline"
    )
    result = dict(
        status="completed",
        scope="synthetic full EP MoE layer, EP2 BF16 CUDA Graph; no vLLM",
        scan=jobs["scan-ep2-v1"],
        repeats=repeat_results,
        hot=jobs["repeat-hot"],
        selected_configuration=dict(
            tokens_per_source_rank=8192,
            chunk_size=2048,
            h=2048,
            f=768,
            e=128,
            k=8,
            ep=2,
        ),
        combined_repeat_stats=stats,
        latency_reduction_vs_whole=reduction_vs_whole,
        latency_reduction_vs_serial=reduction_vs_serial,
        throughput_speedup_vs_whole=speedup,
        performance_samples=count,
        exact_rank_replay_comparisons=checks,
        profile=profiles,
        profile_definition="C=union NCCL kernel intervals; Q=union other kernel intervals; O=intersection(C,Q); exposed=C-O; overlap ratio=O/C. Reported profiler intervals include NCCL waits, not isolated network transfer. Each range has three replays.",
        limitations="selected after exploratory scan; two independent confirmatory processes; synthetic inputs only, fixed routing per timed graph; no end-to-end serving, model quality or production p99 claim",
    )
    args.output.write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {
                key: result[key]
                for key in [
                    "latency_reduction_vs_whole",
                    "latency_reduction_vs_serial",
                    "throughput_speedup_vs_whole",
                    "performance_samples",
                    "exact_rank_replay_comparisons",
                ]
            }
        )
    )


if __name__ == "__main__":
    main()
