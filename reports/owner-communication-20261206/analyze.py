"""核对通信布局字节、逐rank路由统计和两进程配对样本；不外推模型性能。"""

import argparse
import json
from pathlib import Path
import statistics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    runs = {}
    for run in ("forward", "reverse"):
        ranks = [json.loads((args.directory/run/f"rank{r}.json").read_text()) for r in range(4)]
        assert all(x["status"] == "pass" and x["ep_size"] == 4 for x in ranks)
        assert all(x["repeats"] == 40 for x in ranks)
        assert all(x["cases"] == ranks[0]["cases"] for x in ranks)
        runs[run] = {(x["tokens_per_source"], x["routing"]): x for x in ranks[0]["cases"]}
    assert set(runs["forward"]) == set(runs["reverse"])
    rows = []
    for key in sorted(runs["forward"]):
        a, b = (runs[run][key] for run in ("forward", "reverse"))
        assert a["branch_counts"] == b["branch_counts"]
        assert a["owner_counts"] == b["owner_counts"]
        n, routing = key
        assert a["useful_branch_vectors_all_ranks"] == 4*n*8
        assert a["useful_owner_vectors_all_ranks"] == sum(map(sum, a["owner_counts"]))
        bytes_all = {}
        for name in a["samples_ms"]:
            values = [r[name] for r in a["rank_payloads"]]
            assert all(x["transport_correct"] for x in values)
            bytes_all[name] = dict(total=sum(x["total_send_bytes"] for x in values),
                                   interrank=sum(x["interrank_send_bytes"] for x in values),
                                   forward=sum(x["forward_send_bytes"] for x in values),
                                   returned=sum(x["return_send_bytes"] for x in values))
        assert bytes_all["owner_fixed_separate"] == bytes_all["owner_fixed_packed"]
        assert bytes_all["owner_fixed_packed"]["total"] == 4*4*n*(4*2048+8*8)
        assert bytes_all["branch_tight_separate"]["total"] == 4*n*8*(4*2048+8)
        names=list(a["samples_ms"])
        medians={name:statistics.median(a["samples_ms"][name]+b["samples_ms"][name]) for name in names}
        effects={}
        for label,before,after in [
            ("pack_only", "owner_fixed_separate", "owner_fixed_packed"),
            ("fixed_branch_to_fixed_owner", "branch_fixed_separate", "owner_fixed_packed"),
            ("tight_branch_to_fixed_owner", "branch_tight_separate", "owner_fixed_packed"),
        ]:
            effects[label]=dict(baseline=before,candidate=after,latency_reduction_pct=100*(1-medians[after]/medians[before]),
                each_run_reduction_pct=[100*(1-row["medians_ms"][after]/row["medians_ms"][before]) for row in (a,b)],
                api_payload_reduction_pct=100*(1-bytes_all[after]["total"]/bytes_all[before]["total"]),
                interrank_payload_reduction_pct=100*(1-bytes_all[after]["interrank"]/bytes_all[before]["interrank"]))
        rows.append(dict(tokens_per_source=n,routing=routing,branch_vectors=4*n*8,
            owner_vectors=a["useful_owner_vectors_all_ranks"],owner_counts=a["owner_counts"],
            useful_vector_reduction_pct=100*(1-a["useful_owner_vectors_all_ranks"]/(4*n*8)),
            medians_ms=medians,each_run_medians_ms=[a["medians_ms"],b["medians_ms"]],
            global_send_bytes=bytes_all,per_rank_payloads=a["rank_payloads"],effects=effects,samples_per_variant=80))
    output=dict(status="pass",scope="prepacked communication-only CUDA Graph; no pack/compute/reduction/counts exchange",
                ep=4,h=2048,e=128,k=8,rows=rows,
                calls=dict(dynamic_branch_source_code=5,fixed_branch=4,fixed_owner_separate=4,fixed_owner_packed=2),
                measured_counts_exchange=False,model_speedup_measured=False)
    args.output.write_text(json.dumps(output,ensure_ascii=False,indent=2))
    for row in rows:
        print(json.dumps(dict(n=row["tokens_per_source"],routing=row["routing"],
            useful_vector_reduction_pct=row["useful_vector_reduction_pct"],medians_ms=row["medians_ms"],effects=row["effects"]),ensure_ascii=False))


if __name__ == "__main__":
    main()
