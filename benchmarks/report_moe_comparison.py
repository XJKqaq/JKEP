"""Build an offline Chinese HTML/Markdown report from measured MoE JSON only.

python3 benchmarks/report_moe_comparison.py --report-dir reports/author-vs-simple-20261202
Use --layer-only for a preview before completed 48-layer jobs are available.
"""

import argparse
from datetime import datetime
from collections import defaultdict
import hashlib
import html
import json
import math
from pathlib import Path
import statistics

MODES = ("original_eager", "simple_eager", "original_graph", "simple_graph")
LABELS = dict(original_eager="原版 · Eager", simple_eager="精简版 · Eager",
              original_graph="原版 · Graph", simple_graph="精简版 · Graph")
METRICS = dict(e2e_ms="端到端延迟 ms", prefill_batch_ms="Prefill 区间 ms",
               decode_step_ms="Decode批次区间/步 ms", decode_batch_ms="Decode批次区间 ms",
               generated_tokens_per_second="端到端生成 token/s",
               prefill_tokens_per_second="Prefill 输入 token/s", decode_tokens_per_second="Decode批次区间 token/s")


def stats(values):
    values = sorted(float(v) for v in values)
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("statistics require finite positive raw samples")
    def percentile(q):
        i = q * (len(values) - 1)
        lo = int(i)
        return values[lo] * (1 - (i - lo)) + values[min(lo + 1, len(values) - 1)] * (i - lo)
    return dict(median=statistics.median(values), p10=percentile(.1), p90=percentile(.9),
                minimum=min(values), maximum=max(values), count=len(values), samples=values)


def relative(path, root):
    return path.resolve().relative_to(root.resolve()).as_posix()


def provenance(path, root):
    return dict(path=relative(path, root), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def comparisons(measurements, metric):
    def median(key):
        value = measurements.get(key, {}).get("metrics", {}).get(metric)
        return value["median"] if value else None
    result = {}
    for mode in ("eager", "graph"):
        a, b = median("original_" + mode), median("simple_" + mode)
        if a and b:
            result["simple_over_original_" + mode] = b / a
            result["simple_delta_" + mode] = b - a
            result["simple_delta_percent_" + mode] = (b / a - 1) * 100
    for backend in ("original", "simple"):
        a, b = median(backend + "_eager"), median(backend + "_graph")
        if a and b:
            result[backend + "_graph_speedup"] = b / a if "tokens_per_second" in metric else a / b
    return result


def collect(root, layer_only=False):
    data = dict(date="2026-12-02", labels=LABELS, metric_labels=METRICS,
                layers=[], full=[], jobs=[], excluded_jobs=[], issues=[], provenance=[])
    for path in sorted((root / "data").glob("moe-modes-ep*-v1.json")):
        source = json.loads(path.read_text())
        data["provenance"].append(dict(**provenance(path, root), kind="layer",
            environment={k: v for k, v in source.items() if k != "results"}))
        for row in source["results"]:
            measurements = {}
            for key, measurement in row["measurements"].items():
                raw = measurement["cuda_ms"]["samples"]
                measurements[key] = dict(metrics=dict(cuda_ms=stats(raw),
                    tokens_per_second=stats([row["tokens"] * row["ep_size"] / (v / 1000) for v in raw])))
            entry = dict(ep=row["ep_size"], routing=row["routing"], tokens=row["tokens"],
                         measurements=measurements, source=relative(path, root),
                         exact_eager=row.get("exact_eager"),
                         exact_changed_input_graph_replays=row.get("exact_changed_input_graph_replays"),
                         layers_per_replay=source.get("layers_per_sample"),
                         tokens_per_expert=row.get("tokens_per_expert"),
                         imbalance_ratio=row.get("imbalance_ratio"),
                         payload_bytes_per_rank_including_self=row.get("payload_bytes_per_rank_including_self"),
                         graph_capture_seconds_rank0=row.get("graph_capture_seconds_rank0"),
                         shape={k: row.get(k) for k in ("hidden_size", "expert_hidden_size", "num_experts", "top_k", "capacity")})
            entry["comparisons"] = comparisons(measurements, "cuda_ms")
            if not entry["exact_eager"] or not entry["exact_changed_input_graph_replays"]:
                data["issues"].append(dict(kind="layer_correctness", detail=f"EP{entry['ep']} N={entry['tokens']} {entry['routing']} correctness evidence incomplete"))
            data["layers"].append(entry)
    groups, hashes, sources = {}, defaultdict(list), defaultdict(set)
    for summary_path in sorted((root / "data/full").glob("**/summary.json")):
        summary = json.loads(summary_path.read_text())
        job = relative(summary_path.parent, root)
        if summary.get("status") != "completed":
            data["excluded_jobs"].append(dict(job=job, reason="summary not completed")); continue
        rank_paths = [summary_path.parent / f"rank{rank}.json" for rank in range(4)]
        if not all(path.is_file() for path in rank_paths):
            data["excluded_jobs"].append(dict(job=job, reason="four local rank files unavailable")); continue
        ranks = [json.loads(path.read_text()) for path in rank_paths]
        expected_runner = "JKEPRunner" if summary.get("backend") == "original" else "SimpleEPRunner"
        valid = all(rank.get("status") == "completed" and rank.get("samples") and rank.get("backend_proof")
                    and all(len(proof.get("inventory", [])) == 48 for proof in rank["backend_proof"])
                    and all(item.get("runner") == expected_runner for proof in rank["backend_proof"] for item in proof["inventory"])
                    for rank in ranks)
        if not valid:
            data["excluded_jobs"].append(dict(job=job, reason="not a completed verified 48-layer job")); continue
        key = summary["backend"] + "_" + summary["mode"]
        if key not in MODES:
            raise ValueError(f"unexpected full-model backend/mode {key}")
        rank0 = ranks[0]
        environment = rank0.get("environment", {})
        options = environment.get("options", {})
        for name, expected in dict(dtype="bfloat16", max_num_batched_tokens=256,
                                   enable_chunked_prefill=True, skip_tokenizer_init=True,
                                   tensor_parallel_size=2, data_parallel_size=2).items():
            if options.get(name) != expected:
                data["issues"].append(dict(kind="environment_mismatch", job=job, option=name,
                                           expected=expected, actual=options.get(name)))
        if environment.get("environment", {}).get("VLLM_BATCH_INVARIANT") != "1":
            data["issues"].append(dict(kind="batch_invariant_unverified", job=job))
        job_info = dict(job=job, backend=summary["backend"], mode=summary["mode"],
                        summary=provenance(summary_path, root),
                        rank_files=[provenance(path, root) for path in rank_paths],
                        arguments=summary.get("arguments"), environment=rank0.get("environment"),
                        backend_proof=[dict(rank=r["rank"], dp_rank=r["dp_rank"],
                            tp_rank=r["tp_rank"], proof=r["backend_proof"]) for r in ranks],
                        replay_counts={str(r["rank"]): {case: sum(s["fullgraph_replays"] for s in r["samples"] if s["case"] == case)
                            for case in sorted({s["case"] for s in r["samples"]})} for r in ranks})
        data["jobs"].append(job_info)
        for rank in ranks:
            for name, sha in rank.get("environment", {}).get("source_sha256", {}).items():
                sources[name].add(sha)
            for sample in rank["samples"]:
                shape = (sample["case"], sample["batch_size"], sample["seq_len"], sample["steps"])
                hashes[(shape, rank["dp_rank"])].append(dict(job=job, key=key, rank=rank["rank"],
                    repetition=sample["repetition"], input=sample["input_sha256"], output=sample["output_sha256"]))
                replay = sample["fullgraph_replays"]
                if (summary["mode"] == "graph" and sample["steps"] > 1 and replay < 1) or (summary["mode"] == "eager" and replay):
                    data["issues"].append(dict(kind="graph_replay", job=job, rank=rank["rank"], case=shape[0], count=replay))
        for sample in rank0["samples"]:
            shape = (sample["case"], sample["batch_size"], sample["seq_len"], sample["steps"])
            if shape not in groups:
                groups[shape] = dict(case=shape[0], batch_size=shape[1], seq_len=shape[2], steps=shape[3], measurements={})
            measured = groups[shape]["measurements"].setdefault(key, dict(raw=[], metrics={}))
            values = dict(sample["max_rank"])
            b, length, steps = shape[1:]
            values["generated_tokens_per_second"] = sample["generated_tokens_per_second"]
            prefill, decode = values.get("prefill_batch_ms"), values.get("decode_batch_ms")
            input_tokens = sample.get("actual_input_tokens_per_dp", b * length)
            values["prefill_tokens_per_second"] = 2 * input_tokens * 1000 / prefill if prefill else None
            values["decode_tokens_per_second"] = 2 * b * (steps - 1) * 1000 / decode if decode and steps > 1 else None
            measured["raw"].append(dict(job=job, repetition=sample["repetition"], values=values,
                fullgraph_replays=sample["fullgraph_replays"], input_sha256=sample["input_sha256"], output_sha256=sample["output_sha256"],
                input_lengths=sample.get("input_lengths"), actual_input_tokens_per_dp=input_tokens))
    if not data["jobs"] and not layer_only:
        raise ValueError("no completed verified 48-layer full-model jobs; --layer-only enables a preview")
    for (shape, dp), observations in hashes.items():
        for kind in ("input", "output"):
            distinct = {row[kind] for row in observations}
            if len(distinct) > 1:
                data["issues"].append(dict(kind=kind + "_hash_mismatch", case=shape[0], shape=list(shape[1:]), dp_rank=dp,
                                           distinct_count=len(distinct), observations=observations))
    for shape, entry in sorted(groups.items()):
        for measured in entry["measurements"].values():
            for metric in METRICS:
                values = [row["values"].get(metric) for row in measured["raw"]]
                measured["metrics"][metric] = stats(values) if all(v is not None for v in values) else None
            measured["per_job"] = []
            for job in sorted({row["job"] for row in measured["raw"]}):
                rows = [row for row in measured["raw"] if row["job"] == job]
                per_job_metrics = {}
                for metric in METRICS:
                    values = [row["values"].get(metric) for row in rows]
                    per_job_metrics[metric] = stats(values) if all(v is not None for v in values) else None
                measured["per_job"].append(dict(job=job, metrics=per_job_metrics,
                    repetitions=[row["repetition"] for row in rows],
                    fullgraph_replays=[row["fullgraph_replays"] for row in rows]))
            measured["job_median_range"] = {}
            for metric in METRICS:
                medians = [job["metrics"][metric]["median"] for job in measured["per_job"] if job["metrics"][metric]]
                if medians:
                    measured["job_median_range"][metric] = dict(minimum=min(medians), maximum=max(medians), maximum_over_minimum=max(medians) / min(medians))
        entry["comparisons"] = {metric: comparisons(entry["measurements"], metric) for metric in METRICS}
        entry["paired_block_comparisons"] = []
        entry["e2e_direction_reversals"] = []
        for mode in ("eager", "graph"):
            paired = {}
            for backend in ("original", "simple"):
                measurement = entry["measurements"].get(backend + "_" + mode, {})
                for job in measurement.get("per_job", []):
                    path = Path(job["job"])
                    block = path.name.split("-")[0]
                    if block.startswith("block") and block[5:].isdigit():
                        paired.setdefault(str(path.parent / block), {})[backend] = job
            ratios = []
            for block, pair in sorted(paired.items()):
                if set(pair) != {"original", "simple"}:
                    continue
                a, b = (pair[key]["metrics"]["e2e_ms"]["median"] for key in ("original", "simple"))
                ratios.append(b / a)
                entry["paired_block_comparisons"].append(dict(block=block, mode=mode,
                    original_job=pair["original"]["job"], simple_job=pair["simple"]["job"],
                    original_e2e_ms=a, simple_e2e_ms=b, simple_over_original=b / a,
                    simple_delta_percent=(b / a - 1) * 100))
            if ratios and min(ratios) < 1 < max(ratios):
                entry["e2e_direction_reversals"].append(mode)
        missing = sorted(set(MODES) - set(entry["measurements"]))
        if missing:
            data["issues"].append(dict(kind="missing_modes", case=shape[0], detail=missing))
        data["full"].append(entry)
    data["hash_validation"] = dict(groups_checked=len(hashes),
        input_mismatch_groups=sum(i["kind"] == "input_hash_mismatch" for i in data["issues"]),
        output_mismatch_groups=sum(i["kind"] == "output_hash_mismatch" for i in data["issues"]),
        method="same case/B/S/steps/DP across TP peers, repetitions, backends, modes and blocks")
    data["source_variants"] = {name: sorted(values) for name, values in sources.items() if len(values) > 1}
    core_variants = [name for name in data["source_variants"] if name.startswith("jkep/")]
    if core_variants:
        data["issues"].append(dict(kind="core_source_variants", files=core_variants))
    data["coverage"] = {key: sum(job["backend"] + "_" + job["mode"] == key for job in data["jobs"]) for key in MODES}
    for job in data["jobs"]:
        key = job["backend"] + "_" + job["mode"]
        job["case_medians"] = [dict(case=row["case"], batch_size=row["batch_size"],
            seq_len=row["seq_len"], steps=row["steps"],
            metrics={metric: value["median"] if value else None for metric, value in block["metrics"].items()})
            for row in data["full"] for block in row["measurements"].get(key, {}).get("per_job", []) if block["job"] == job["job"]]
    functional_root = root / "data/functional"
    data["functional"] = {}
    for name, path in (("manifest", functional_root / "manifest.json"),
                       ("core", functional_root / "core-coverage/summary.json"),
                       ("logits", functional_root / "logits-comparison.json"),
                       ("cpu", functional_root / "cpu-tests.json")):
        if path.is_file():
            data["functional"][name] = dict(source=provenance(path, root), result=json.loads(path.read_text()))
    if len(data["functional"]) != 4:
        data["functional_status"] = "incomplete"
    else:
        suite = data["functional"]["manifest"]["result"]
        core = data["functional"]["core"]["result"]
        logits = data["functional"]["logits"]["result"]
        cpu = data["functional"]["cpu"]["result"]
        passed = (suite.get("status") == "completed" and core.get("status") == "pass"
                  and logits.get("all_close") and logits.get("tp_replicas_exact")
                  and cpu.get("exit_code") == 0
                  and logits.get("comparisons")
                  and all(pair.get("all_comparable") for pair in logits["comparisons"]))
        data["functional_status"] = "pass" if passed else "failed"
    if data["jobs"] and data["functional_status"] != "pass":
        data["issues"].append(dict(kind="independent_functional_validation", status=data["functional_status"]))
    data["preview"] = not bool(data["jobs"])
    return data


def number(value):
    return "—" if value is None else f"{value:.4f}"


def statements(data):
    lines = [f"已纳入 {len(data['layers'])} 个合成层配置、{len(data['jobs'])} 个完整 48 层整模型任务。"]
    if data.get("functional_status") == "pass":
        core = data["functional"]["core"]["result"]
        logits = data["functional"]["logits"]["result"]
        cpu = data["functional"]["cpu"]["result"]
        count = sum(len(pair["observations"]) for pair in logits["comparisons"])
        lines.append(f"独立功能验证通过：核心{core['records']}条Rank/重复记录、完整词表{count}条比较、CPU {cpu['tests_run']}项；精简/原版核心与对应logits逐值精确相等。")
    for mode in ("eager", "graph"):
        ratios = [r["comparisons"].get("simple_over_original_" + mode) for r in data["layers"]]
        ratios = [r for r in ratios if r is not None]
        if ratios:
            lines.append(f"合成层 {mode} 的精简版/原版延迟比范围为 {min(ratios):.3f}–{max(ratios):.3f}；小于 1 表示精简版延迟较低。")
        ratios = [r["comparisons"]["e2e_ms"].get("simple_over_original_" + mode) for r in data["full"]]
        ratios = [r for r in ratios if r is not None]
        if ratios:
            lines.append(f"整模型 {mode} 的精简版/原版端到端延迟比范围为 {min(ratios):.3f}–{max(ratios):.3f}，覆盖下方列出的工作负载。")
    if data["issues"]:
        lines.append(f"存在 {len(data['issues'])} 项校验或覆盖问题，详见醒目标记；性能测量不能代替数值正确性。")
    reversals = sum(bool(row.get("e2e_direction_reversals")) for row in data["full"])
    if reversals:
        lines.append(f"{reversals} 个整模型负载至少有一种模式的后端快慢方向在两块间反转；不能只选单块结果认定稳定收益。")
    return lines


DECODE_CAVEAT = "重要口径：较大batch的S=128工作负载以及混合输入长度，会在每步256 Token调度预算下错峰完成Prefill。最早首Token→最晚末Token的Decode批次区间可能包含其他请求剩余Prefill；除以steps−1也不是纯稳态decode单步耗时。所有请求亦会在各自生成完成后退出，不能据此宣称固定并发或纯Kernel性能。"

METHOD = """本报告的合成层扫描来自2026-12-02，作为已有层级证据；整模型主矩阵与边界矩阵来自2026-12-03同组GPU的新测量，不跨日期合并同一统计量。
合成层横轴 N 是每个 EP Rank 的来源 Token 数，EP=2/4；整模型 B 是每个 DP 副本的请求数，Attention TP=2、DP=2、MoE EP=4。两种横轴不能等同。
层级 Graph 一次 replay 展开 8 次 EP forward，CUDA Event 延迟已除以 8；整模型 Graph 捕获完整 48 层的单步 forward，不能用层级加速比预测整模型收益。
整模型统一使用 256 Token 的 chunked-prefill 调度预算、BF16 与 VLLM_BATCH_INVARIANT=1；Graph 为 FULL_DECODE_ONLY、CompilationMode.NONE，常规多Token Prefill批次走eager。本轮S=257拆为256+1，最后一个单Token尾块实际回放1次；单独S=1的prefill反而为0次。分类取决于调度状态，具体以各样本实际重放计数为准。Prefill区间由首次调度到最后一个首Token，包含分块调度和等待；Decode批次区间从最早首Token到最后末Token，区间/步除以steps−1。
整模型端到端墙钟包含 enqueue、调度、attention、router、EP、采样及末尾 CUDA drain；输入直接为 Token ID，未初始化 tokenizer、不计反分词。加载、初始化、JIT、图捕获和 warmup 不在稳态计时内。
每条原始样本先取最慢 Rank，再跨配对块合并原始重复样本计算 median/p10/p90（分位数线性插值）；没有平均各任务的中位数。每个任务/配对块的中位数另外展示，跨块差异不能自动归因于后端或系统噪声。token/s 按样本逐个推导：端到端生成 Token 含首 Token，Decode批次区间吞吐仅计后续 steps−1 个，Prefill 吞吐计两个 DP 副本输入 Token。
4090 上本报告只比较 NCCL 固定容量路径，未测 Peer/TMA；不据此推断其他 GPU、框架版本、路由分布或大规模集群。捕获/重放计数与输入输出哈希是独立证据；输出哈希不同仅表示生成序列不同，不自动归因为 EP Kernel 错误，也不能宣称位级一致。
vLLM 0.32.0配置中的allgather_reducescatter是框架管理器的兼容设置；实际48层MoE已替换为JKEPRunner或SimpleEPRunner，Token分发/返回由自定义前向执行NCCL All-to-All。不能只根据框架配置名判断这里的EP通信算法。
任务按进程运行；阶段结论没有 Nsight Timeline 证据，因此不声称实现通信/计算 overlap。源文件 SHA256、软件环境、checkpoint 元数据及原始 Rank 文件均保留以便复核。"""


def markdown(data):
    lines = ["# 原版 JK-EP 与精简版 MoE：实测性能复核", "", "日期：2026-12-02（Asia/Shanghai）", ""]
    if data["preview"]:
        lines += ["> 预览：尚无已完成且验证为 48 层的整模型任务；以下只有合成层实测。", ""]
    lines += statements(data) + ["", "> " + DECODE_CAVEAT, "", "## 口径与边界", "", METHOD, "", "## 正确性与覆盖", "",
        "```json", json.dumps(dict(hash_validation=data["hash_validation"], coverage=data["coverage"], issues=data["issues"], excluded_jobs=data["excluded_jobs"]), ensure_ascii=False, indent=2), "```", ""]
    lines += ["[测试范围与明确未覆盖项](COVERAGE.md) · [独立功能验证结果](FUNCTIONAL.md)", ""]
    lines += [f"独立功能验证状态：**{data['functional_status']}**。完整数值及适用边界见独立功能结果文件。", ""]
    for name, evidence in data.get("functional", {}).items():
        lines += [f"- {name}：[原始结果]({evidence['source']['path']})，SHA256 `{evidence['source']['sha256']}`。"]
    lines += ["## 合成层（ms/forward，最慢 Rank）", "", "| EP | 路由 | 每 Rank N | 原版 eager | 精简 eager | 原版 Graph | 精简 Graph | 精简/原版 eager | 精简/原版 Graph | 原版 Graph 加速 | 精简 Graph 加速 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in data["layers"]:
        values = [row["measurements"][k]["metrics"]["cuda_ms"]["median"] for k in MODES]
        c = row["comparisons"]
        lines.append("| " + " | ".join(map(str, [row["ep"], row["routing"], row["tokens"]] + [number(v) for v in values] + [number(c.get(k)) for k in ("simple_over_original_eager", "simple_over_original_graph", "original_graph_speedup", "simple_graph_speedup")])) + " |")
    if data["layers"]:
        lines += ["", "### 单层负载与捕获成本（2026-12-02）", "",
                  "payload为每Rank一次forward的两次A2A发送buffer字节和，包含发给自身的段，不是实测PCIe流量或带宽。捕获耗时为Rank0单次观测，排除在稳态延迟之外；完整专家Token直方图见analysis.json。", "",
                  "| EP | 路由 | N | 专家max/mean | payload字节/Rank | 原版capture秒 | 精简版capture秒 |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for row in data["layers"]:
            capture = row.get("graph_capture_seconds_rank0") or {}
            lines.append("| " + " | ".join(map(str, [row["ep"], row["routing"], row["tokens"],
                number(row.get("imbalance_ratio")), row.get("payload_bytes_per_rank_including_self"),
                number(capture.get("original")), number(capture.get("simple"))])) + " |")
    if data["full"]:
        lines += ["", "## 整模型：合并配对块原始样本", "", "| 工作负载 | 模式 | 样本数 | E2E median ms | p10–p90 ms | Prefill ms | Decode批次区间/步 ms | 生成 token/s | 重放计数/样本 |", "|---|---|---:|---:|---|---:|---:|---:|---|"]
        for row in data["full"]:
            for key in MODES:
                if key not in row["measurements"]: continue
                m = row["measurements"][key]; e = m["metrics"]["e2e_ms"]
                get = lambda metric: number(m["metrics"][metric]["median"]) if m["metrics"].get(metric) else "—"
                lines.append(f"| {row['case']} B={row['batch_size']} S={row['seq_len']} T={row['steps']} | {LABELS[key]} | {e['count']} | {e['median']:.3f} | {e['p10']:.3f}–{e['p90']:.3f} | {get('prefill_batch_ms')} | {get('decode_step_ms')} | {get('generated_tokens_per_second')} | {[s['fullgraph_replays'] for s in m['raw']]} |")
        lines += ["", "E2E 对比：ratio=精简/原版；delta=精简−原版 ms；speedup=eager/Graph。", ""]
        for row in data["full"]:
            lines.append(f"- {row['case']} B={row['batch_size']} S={row['seq_len']} T={row['steps']}：`{json.dumps(row['comparisons']['e2e_ms'], ensure_ascii=False)}`")
        lines += ["", "### 配对块E2E比值：检查方向是否一致", "",
                  "| 工作负载 | 模式 | 块 | 精简/原版 | 精简相对变化% |",
                  "|---|---|---|---:|---:|"]
        for row in data["full"]:
            for pair in row["paired_block_comparisons"]:
                lines.append(f"| {row['case']} | {pair['mode']} | {pair['block']} | {pair['simple_over_original']:.4f} | {pair['simple_delta_percent']:+.2f} |")
        lines += ["", "### 分任务/配对块中位数：观察跨块差异", "", "| 配置 | 模式 | 任务/块 | 样本数 | E2E median ms | Prefill median ms | Decode批次区间/步 median ms |", "|---|---|---|---:|---:|---:|---:|"]
        for row in data["full"]:
            for key, measured in row["measurements"].items():
                for job in measured["per_job"]:
                    get = lambda metric: number(job["metrics"][metric]["median"]) if job["metrics"].get(metric) else "—"
                    lines.append(f"| {row['case']} B={row['batch_size']} S={row['seq_len']} T={row['steps']} | {LABELS[key]} | [{job['job']}]({job['job']}/summary.json) | {len(job['repetitions'])} | {get('e2e_ms')} | {get('prefill_batch_ms')} | {get('decode_step_ms')} |")
    lines += ["", "## 原始数据与来源", "", "[交互图表](index.html) · [原始样本、全部统计、哈希与来源](analysis.json)", ""]
    for item in data["provenance"]:
        lines.append(f"- [{item['path']}]({item['path']}) · SHA256 `{item['sha256']}`")
    for job in data["jobs"]:
        lines.append(f"- [{job['job']}]({job['summary']['path']})：" + " · ".join(f"[rank{i}]({p['path']})" for i, p in enumerate(job["rank_files"])))
    return "\n".join(lines) + "\n"


def webpage(data):
    embedded = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    intro = "".join(f"<p>{html.escape(line)}</p>" for line in statements(data))
    method = "".join(f"<p>{html.escape(line)}</p>" for line in METHOD.splitlines())
    return r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>JK-EP × 精简 MoE｜实测复核</title>
<style>body{font:15px/1.65 system-ui,sans-serif;color:#20302d;background:#f5f6f2;margin:0}main{max-width:1220px;margin:auto;padding:36px 26px}h1{font-size:32px;line-height:1.25;margin:10px 0 22px}h2{font-size:23px;margin:42px 0 12px}h3{margin:26px 0 8px}p{max-width:1000px}a{color:#07695a}small,.muted{color:#61716b}.alert{border-left:5px solid #bb432f;background:#fff0e9;padding:14px 20px;margin:20px 0}.ok{border-left:5px solid #127e67;background:#e6f1eb;padding:14px 20px}.controls{display:flex;flex-wrap:wrap;gap:16px;padding:12px 0}select{padding:7px;border:1px solid #abb8b0;background:white;color:#20302d}.plot{overflow:auto;background:white;border:1px solid #d8dfd7;padding:12px}svg{width:100%;min-width:660px;display:block}.legend{display:flex;gap:22px;flex-wrap:wrap;font-size:13px}.swatch{display:inline-block;width:13px;height:13px;margin-right:7px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;background:white;font-size:13px}td,th{text-align:right;padding:8px 10px;border-bottom:1px solid #d8dfd7;white-space:nowrap}td:first-child,th:first-child{text-align:left}th{background:#e8ede7}pre{background:#e8ede7;padding:16px;max-height:500px;overflow:auto;white-space:pre-wrap;font-size:12px}details{margin:16px 0}summary{cursor:pointer;font-weight:600}footer{margin:44px 0;color:#61716b}.numbers{font-variant-numeric:tabular-nums}</style>
<main><small>JK-EP / PERFORMANCE REVIEW / 2026-12-02 · ASIA/SHANGHAI</small><h1>原版 JK-EP 与精简版 MoE<br>从 EP 层到完整 48 层模型</h1><div id="intro">''' + intro + r'''</div><div id="validation"></div><div class="alert"><strong>''' + html.escape(DECODE_CAVEAT) + r'''</strong></div>
<p><a href="SUMMARY.md">结论与异常现象</a> · <a href="REPORT.md">Markdown 报告</a> · <a href="analysis.json">全部统计与原始样本</a> · <a href="COVERAGE.md">测试范围</a> · <a href="FUNCTIONAL.md">独立功能结果</a> · <a href="REPRODUCE.md">复现命令</a>。图中柱为 median，竖线为 p10–p90；悬停查看具体数值。所有资源均在本目录，无外部依赖。</p>
<h2>合成 EP 层：每 Rank 来源 N（12-02已有扫描）</h2><p>包括 dispatch、两次 NCCL All-to-All、expert compute 与 combine。Graph 每次展开 8 个完整 forward，图上为单次 forward 延迟。该层级证据与12-03整模型新测量分开统计。</p>
<div class="controls"><label>EP <select id="ep"></select></label><label>路由 <select id="routing"></select></label><label>指标 <select id="lm"><option value="cuda_ms">最慢 Rank CUDA ms/forward</option><option value="tokens_per_second">全局来源 token/s</option></select></label></div><div id="layerplot" class="plot"></div><div id="layertable" class="scroll"></div>
<div id="fullsection"><h2>完整模型：TP=2 / DP=2 / EP=4</h2><p>B是每个DP副本的请求数；S是输入长度。固定256 Token调度预算，两条路径一致。Graph使用decode-only配置；S=257的最后1 Token尾块实际回放1次，单独S=1的prefill为0次。以实际计数判断各步是否回放。</p>
<div class="controls"><label>指标 <select id="fm"></select></label></div><h3>Decode 工作负载：常规输入、Graph 桶边界与短提示词</h3><div id="decodeplot" class="plot"></div><h3>Prefill 工作负载：常规长度与调度预算边界</h3><div id="prefillplot" class="plot"></div><p>混合长度工作负载见下表，吞吐按实际输入长度之和计算。</p><h3>整模型原始样本聚合与比值</h3><div id="fulltable" class="scroll"></div><h3>分任务/配对块：中位数与跨块范围</h3><p>保留每个任务的结果；跨块变化既不自动归因为后端回归，也不自动视为噪声。结合执行顺序与配对块判断。</p><div id="blocktable" class="scroll"></div><details><summary>每次测量：来源任务、延迟、重放计数与哈希</summary><pre id="raw"></pre></details></div>
<h2>测量口径与适用边界</h2>''' + method + r'''<h2>来源与复现证据</h2><div id="sources"></div><details><summary>环境、48 层后端清单、图捕获与每 Rank 重放计数</summary><pre id="proof"></pre></details><details><summary>全部校验问题与排除任务</summary><pre id="issues"></pre></details><footer>报告由实测 JSON 生成。缺失、失败和哈希差异均保留；未测量的性能不作推断。</footer></main>
<script>const D=''' + embedded + r''';const keys=['original_eager','simple_eager','original_graph','simple_graph'],colors=['#67736d','#176e5a','#b29159','#265c85'];const el=id=>document.getElementById(id),fmt=v=>v==null?'—':Number(v).toFixed(3),esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function options(id,values){el(id).innerHTML=values.map(v=>`<option value="${esc(v)}">${esc(v)}</option>`).join('')}
function chart(id,rows,metric,label,xname){if(!rows.length){el(id).innerHTML='<p>该指标无已完成实测样本。</p>';return}let W=1100,H=410,L=82,R=24,T=20,B=115,avail=W-L-R,max=Math.max(...rows.flatMap(r=>keys.map(k=>r.measurements[k]?.metrics[metric]?.p90||0)))*1.13;if(!max){el(id).innerHTML='<p>该指标未记录；Prefill-only 工作负载无 Decode 区间。</p>';return}const y=v=>H-B-(H-B-T)*v/max;let s=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(label)}">`;for(let i=0;i<=5;i++){let v=max*i/5,yy=y(v);s+=`<path d="M${L},${yy}H${W-R}" stroke="#e4e8e2"/><text x="${L-10}" y="${yy+4}" text-anchor="end" font-size="12">${fmt(v)}</text>`}let group=avail/rows.length,bw=Math.min(30,group/5.5);rows.forEach((r,i)=>{let cx=L+group*(i+.5);keys.forEach((k,j)=>{let q=r.measurements[k]?.metrics[metric];if(!q)return;let x=cx+(j-1.5)*bw*1.08;s+=`<rect x="${x-bw/2}" y="${y(q.median)}" width="${bw}" height="${y(0)-y(q.median)}" fill="${colors[j]}"><title>${esc(r.label)} ${D.labels[k]}: median=${fmt(q.median)} p10=${fmt(q.p10)} p90=${fmt(q.p90)} n=${q.count}</title></rect><path d="M${x},${y(q.p10)}V${y(q.p90)}m-4,0h8" stroke="#263b33"/>`});s+=`<text transform="translate(${cx} ${H-B+22}) rotate(-35)" text-anchor="end" font-size="12">${esc(r.label)}</text>`});s+=`<text x="${W/2}" y="${H-12}" text-anchor="middle" font-size="13">${esc(xname)}</text><text transform="translate(18 ${H/2}) rotate(-90)" text-anchor="middle" font-size="12">${esc(label)}</text></svg><div class="legend">${keys.map((k,i)=>`<span><i class="swatch" style="background:${colors[i]}"></i>${D.labels[k]}</span>`).join('')}</div><small>来源：2026-12-02 实测 JSON；跨原始样本 median / p10 / p90。</small>`;el(id).innerHTML=s}
function table(id,rows,metric){let head=['配置',...keys.map(k=>D.labels[k]+' median [p10,p90] / n'),'精简/原版 eager','Δ eager','精简/原版 Graph','Δ Graph','原版 Graph 加速','精简 Graph 加速'];el(id).innerHTML='<table><thead><tr>'+head.map(x=>`<th>${esc(x)}</th>`).join('')+'</tr></thead><tbody>'+rows.map(r=>{let c=r.comparisons?.[metric]||r.comparisons||{};let vals=keys.map(k=>{let q=r.measurements[k]?.metrics[metric];return q?`${fmt(q.median)} [${fmt(q.p10)}, ${fmt(q.p90)}] / ${q.count}`:'—'});vals.push(...['simple_over_original_eager','simple_delta_eager','simple_over_original_graph','simple_delta_graph','original_graph_speedup','simple_graph_speedup'].map(k=>fmt(c[k])));return '<tr><td>'+esc(r.label)+'</td>'+vals.map(x=>`<td>${esc(x)}</td>`).join('')+'</tr>'}).join('')+'</tbody></table>'}
options('ep',[...new Set(D.layers.map(r=>r.ep))]);options('routing',[...new Set(D.layers.map(r=>r.routing))]);el('fm').innerHTML=Object.entries(D.metric_labels).map(([k,v])=>`<option value="${k}">${esc(v)}</option>`).join('');
function drawLayers(){let rows=D.layers.filter(r=>String(r.ep)===el('ep').value&&r.routing===el('routing').value).sort((a,b)=>a.tokens-b.tokens).map(r=>({...r,label:'N='+r.tokens}));let m=el('lm').value;rows=rows.map(r=>({...r,comparisons:ratio(r.measurements,m)}));chart('layerplot',rows,m,el('lm').selectedOptions[0].text,'每 EP Rank 的来源 Token 数 N');table('layertable',rows,m)}
function ratio(measurements,m){let med=k=>measurements[k]?.metrics[m]?.median,c={};for(let mode of ['eager','graph']){let a=med('original_'+mode),b=med('simple_'+mode);if(a&&b){c['simple_over_original_'+mode]=b/a;c['simple_delta_'+mode]=b-a}}for(let b of ['original','simple']){let a=med(b+'_eager'),g=med(b+'_graph');if(a&&g)c[b+'_graph_speedup']=m.includes('tokens_per_second')?g/a:a/g}return c}
function drawFull(){let metric=el('fm').value,rows=D.full.map(r=>({...r,label:`${r.case} · B${r.batch_size}/S${r.seq_len}/T${r.steps}`}));chart('decodeplot',rows.filter(r=>r.case.startsWith('decode')).sort((a,b)=>a.batch_size-b.batch_size).map(r=>({...r,label:`B${r.batch_size}/S${r.seq_len}/T${r.steps}`})),metric,D.metric_labels[metric],'每 DP 副本 B / 输入长度 S / 输出长度 T');chart('prefillplot',rows.filter(r=>r.case.startsWith('prefill')).sort((a,b)=>a.batch_size-b.batch_size||a.seq_len-b.seq_len).map(r=>({...r,label:`B${r.batch_size}/S${r.seq_len}`})),metric,D.metric_labels[metric],'每 DP 副本 B / 输入 Token 长度 S');table('fulltable',rows,metric);blockTable(rows,metric)}
function blockTable(rows,metric){let body='';for(let r of rows){for(let k of keys){let m=r.measurements[k];if(!m)continue;let range=m.job_median_range?.[metric];for(let j of m.per_job||[]){let q=j.metrics[metric];body+=`<tr><td>${esc(r.label)}</td><td>${D.labels[k]}</td><td><a href="${esc(j.job)}/summary.json">${esc(j.job)}</a></td><td>${q?.count??'—'}</td><td>${fmt(q?.median)}</td><td>${fmt(q?.p10)}–${fmt(q?.p90)}</td><td>${range?fmt(range.minimum)+'–'+fmt(range.maximum):'—'}</td><td>${fmt(range?.maximum_over_minimum)}</td></tr>`}}}el('blocktable').innerHTML='<table><thead><tr>'+['配置','模式','任务/配对块','n','median','p10–p90','各任务 median 范围','max median/min median'].map(v=>`<th>${esc(v)}</th>`).join('')+'</tr></thead><tbody>'+body+'</tbody></table>'}
const mismatches=D.issues.filter(i=>i.kind==='input_hash_mismatch'||i.kind==='output_hash_mismatch');el('validation').className=D.preview||D.issues.length?'alert':'ok';el('validation').innerHTML=D.preview?'<strong>仅层级预览：没有完整 48 层任务，不给出整模型结论。</strong>':`<strong>哈希校验：${D.hash_validation.groups_checked} 个配置×DP 组；输入差异 ${D.hash_validation.input_mismatch_groups} 组，输出差异 ${D.hash_validation.output_mismatch_groups} 组。</strong><p>完整任务覆盖：${keys.map(k=>D.labels[k]+' × '+D.coverage[k]).join('；')}。${D.issues.length?'存在 '+D.issues.length+' 项校验/覆盖问题，查看页末明细。':'当前纳入数据未发现哈希或重放计数问题；这不替代独立数值测试。'}</p>`;
if(mismatches.length)el('validation').innerHTML+='<p><strong>生成输出或输入存在跨任务哈希差异：不得宣称这些运行位级等价；性能数值继续展示，并保留全部差异来源。</strong></p>';
el('fullsection').hidden=!D.full.length;el('raw').textContent=JSON.stringify(D.full.map(r=>({case:r.case,measurements:r.measurements})),null,2);el('issues').textContent=JSON.stringify({hash_validation:D.hash_validation,issues:D.issues,excluded_jobs:D.excluded_jobs,source_variants:D.source_variants},null,2);el('proof').textContent=JSON.stringify({layer_sources:D.provenance,full_jobs:D.jobs},null,2);el('sources').innerHTML=D.provenance.map(p=>`<p><a href="${esc(p.path)}">${esc(p.path)}</a><br><small>SHA256 ${p.sha256}</small></p>`).join('')+D.jobs.map(j=>`<p><a href="${esc(j.summary.path)}">${esc(j.job)}</a> · ${j.rank_files.map((p,i)=>`<a href="${esc(p.path)}">rank${i}</a>`).join(' · ')}</p>`).join('');for(let id of ['ep','routing','lm'])el(id).onchange=drawLayers;el('fm').onchange=drawFull;drawLayers();if(D.full.length)drawFull();</script></html>'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report-dir", type=Path, required=True)
    p.add_argument("--layer-only", action="store_true", help="allow preview with no completed full-model jobs")
    p.add_argument("--date", default="2026-12-03", help="report date YYYY-MM-DD; source timestamps remain in provenance")
    args = p.parse_args()
    if not args.report_dir.is_dir():
        p.error("--report-dir must already exist")
    data = collect(args.report_dir, args.layer_only)
    datetime.strptime(args.date, "%Y-%m-%d")
    data["date"] = args.date
    if not data["layers"] and not data["full"]:
        p.error("no measured benchmark data found")
    (args.report_dir / "analysis.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    (args.report_dir / "REPORT.md").write_text(markdown(data).replace("日期：2026-12-02", "日期：" + args.date))
    page = webpage(data).replace("REVIEW / 2026-12-02", "REVIEW / " + args.date)
    page = page.replace("来源：2026-12-02 实测 JSON", "来源：本目录实测 JSON（各任务日期见原始记录）")
    (args.report_dir / "index.html").write_text(page)
    print(json.dumps(dict(layer_cases=len(data["layers"]), full_jobs=len(data["jobs"]),
                         full_cases=len(data["full"]), issues=len(data["issues"]),
                         output=str(args.report_dir)), ensure_ascii=False))


if __name__ == "__main__":
    main()
