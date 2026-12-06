"""离线核对组合功能各rank证据，汇总误差；不生成性能或模型质量结论。"""

import argparse
import json
from pathlib import Path


def analyze(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    summary = []
    for entry in manifest:
        assert entry["status"] == "pass" and entry["returncode"] == 0, entry
        p = len(entry["visible_gpus"].split(","))
        reports = [json.loads((directory / entry["name"] / f"rank{r}.json").read_text()) for r in range(p)]
        assert len(list((directory / entry["name"]).glob("rank*.json"))) == p
        metrics = []
        torch_max = 0.0
        for rank, report in enumerate(reports):
            cfg = report["config"]
            assert report["status"] == "pass" and report["rank"] == rank and report["ep_size"] == p
            assert report["quantization"] in ("row", "block") and not cfg["serial"]
            assert report["slots"] == 2 and report["rounds"] == max(1, (max(report["source_rows"]) + cfg["chunk_size"] - 1) // cfg["chunk_size"])
            assert not cfg["skip_torch_reference"] and not report["vllm_used"] and not report["performance_measured"]
            assert len(report["records"]) == cfg["replays"] == 3
            for record in report["records"]:
                for key in ("whole_forward", "same_chunks_dequantized_bf16"):
                    assert record[key]["exact"] and record[key]["max_abs"] == 0, (entry["name"], rank, key, record)
                    assert record[key]["atol"] == record[key]["rtol"] == 0
                assert record["independent_torch"]["atol"] == record["independent_torch"]["rtol"] == 0.02
                torch_max = max(torch_max, record["independent_torch"]["max_abs"])
                metric = record["quantization_vs_original_bf16"]
                assert metric["elements"] == report["source_rows"][rank] * cfg["hidden_size"]
                assert not metric["quality_threshold_applied"]
                metrics.append(metric)
        count = sum(m["elements"] for m in metrics)
        error_sq = sum(m["error_sq"] for m in metrics)
        original_sq = sum(m["original_sq"] for m in metrics)
        actual_sq = sum(m["actual_sq"] for m in metrics)
        dot = sum(m["dot"] for m in metrics)
        cfg = reports[0]["config"]
        summary.append(dict(case=entry["name"], ep=p, scale_layout=reports[0]["quantization"],
                            source_rows=reports[0]["source_rows"], hidden=cfg["hidden_size"], expert_hidden=cfg["expert_hidden_size"],
                            experts=cfg["num_experts"], top_k=cfg["top_k"], chunk=cfg["chunk_size"],
                            replay_records=len(metrics), baseline_max_abs=0, independent_torch_max_abs=torch_max,
                            quantization_vs_original_bf16=dict(max_abs=max(m["max_abs"] for m in metrics),
                                rmse=(error_sq/count)**0.5 if count else 0,
                                relative_l2=(error_sq/original_sq)**0.5 if original_sq else None,
                                cosine_similarity=dot/(original_sq*actual_sq)**0.5 if original_sq and actual_sq else None)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [row for directory in args.directories for row in analyze(directory)]
    result = dict(status="pass", cases=rows, rank_replays=sum(r["replay_records"] for r in rows),
                  strict_baseline_comparisons=2*sum(r["replay_records"] for r in rows),
                  quality_measured=False, performance_measured=False)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
