"""离线比较已采集的完整词表logits；不启动GPU或重新运行模型。"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new file")
    import torch

    modes = ("original-eager", "simple-eager", "original-graph", "simple-graph")
    all_rows, proofs = {}, {}
    for mode in modes:
        root = args.root / ("logits-" + mode)
        assert json.loads((root / "summary.json").read_text())["status"] == "completed"
        found = {}
        mode_proofs = []
        for rank in range(4):
            report = json.loads((root / f"rank{rank}.json").read_text())
            assert report["status"] == "completed"
            for case in report["cases"]:
                mode_proofs.append(dict(rank=rank, dp_rank=report["dp_rank"], case=case["name"],
                                       graph_replays=case["graph_replays"], output_sha256=case["output_sha256"]))
                for capture in case["captures"]:
                    payload = torch.load(root / capture["path"], map_location="cpu", weights_only=True)
                    for row in payload["records"]:
                        key = (report["dp_rank"], case["name"], row["prompt_sha256"], row["generated_prefix_tokens"])
                        value = dict(logits=row["logits"], prefix=row["prefix_token_ids"], rank=rank,
                                     tp_rank=report["tp_rank"], argmax=row["argmax"])
                        if key in found:
                            # TP同组对完整词表有复制输出，必须精确相等；只保留一份参与跨配置比较。
                            assert value["prefix"] == found[key]["prefix"]
                            assert torch.equal(value["logits"], found[key]["logits"]), (mode, key, "TP logits differ")
                        else:
                            found[key] = value
        all_rows[mode], proofs[mode] = found, mode_proofs
    comparisons = []
    for left, right in (("original-eager", "simple-eager"), ("original-graph", "simple-graph"),
                        ("original-eager", "original-graph"), ("simple-eager", "simple-graph")):
        a, b = all_rows[left], all_rows[right]
        keys = set(a) | set(b)
        rows = []
        for key in sorted(keys):
            record = dict(dp_rank=key[0], case=key[1], prompt_sha256=key[2], generated_prefix_tokens=key[3])
            if key not in a or key not in b:
                record.update(comparable=False, reason="missing observation")
            elif a[key]["prefix"] != b[key]["prefix"]:
                record.update(comparable=False, reason="different consumed token prefixes")
            else:
                x, y = a[key]["logits"], b[key]["logits"]
                assert x.shape == y.shape and x.dtype == y.dtype
                finite = bool(torch.isfinite(x).all() and torch.isfinite(y).all())
                delta = (x.float() - y.float()).abs()
                record.update(comparable=True, full_vocab=int(x.numel()), dtype=str(x.dtype), finite=finite,
                              exact=torch.equal(x, y), max_abs_error=float(delta.max()), mean_abs_error=float(delta.mean()),
                              close=bool(torch.allclose(x, y, atol=args.atol, rtol=args.rtol)),
                              argmax_equal=a[key]["argmax"] == b[key]["argmax"])
            rows.append(record)
        comparisons.append(dict(left=left, right=right, observations=rows,
            all_comparable=all(r["comparable"] for r in rows),
            all_exact=all(r.get("exact", False) for r in rows),
            all_close=all(r.get("close", False) for r in rows),
            maximum_absolute_error=max((r.get("max_abs_error", 0) for r in rows), default=None)))
    result = dict(status="completed", atol=args.atol, rtol=args.rtol, comparisons=comparisons,
                  graph_proofs=proofs, tp_replicas_exact=True,
                  all_exact=all(row["all_exact"] for row in comparisons),
                  all_close=all(row["all_close"] for row in comparisons),
                  scope="full-vocab logits; teacher-forced last-prefill and matching-prefix greedy decode; limited explicit workloads")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(json.dumps(dict(all_exact=result["all_exact"], all_close=result["all_close"],
        pairs=[dict(left=r["left"],right=r["right"],observations=len(r["observations"]),max_abs=r["maximum_absolute_error"])
               for r in comparisons])))


if __name__ == "__main__":
    main()
