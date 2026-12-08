"""检查整模型简化EP服务：两个DP副本、prefill、decode和长提示词分块。

python examples/check_simple_service.py --output results/service-check.json
只访问指定的本地HTTP服务，不加载模型、不修改计算实现。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from urllib.request import Request, urlopen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18138")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error(f"output already exists: {output}")

    def request(case):
        name, dp, count, generated = case
        payload = dict(model="jkep-simple", prompt=([19, 42, 84, 168] * ((count + 3) // 4))[:count],
                       temperature=0, max_tokens=generated, ignore_eos=True, return_token_ids=True)
        req = Request(args.url.rstrip("/") + "/v1/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json", "X-Data-Parallel-Rank": str(dp)})
        with urlopen(req, timeout=600) as response:
            body = json.load(response)
        assert body["usage"]["prompt_tokens"] == count, body
        assert body["usage"]["completion_tokens"] == generated, body
        assert len(body["choices"]) == 1, body
        token_ids = body["choices"][0].get("token_ids")
        assert token_ids is not None and len(token_ids) == generated, body
        return dict(case=name, dp_rank=dp, passed=True, response=body)

    records = []
    for case in (("prefill_dp0", 0, 4, 1), ("decode_dp1", 1, 4, 8), ("chunked_prefill_600", 0, 600, 2)):
        row = request(case)
        records.append(row)
        print(f"PASS {row['case']}", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for row in pool.map(request, (("concurrent_dp0", 0, 11, 4), ("concurrent_dp1", 1, 17, 4))):
            records.append(row)
            print(f"PASS {row['case']}", flush=True)
    chat = Request(
        args.url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(dict(
            model="jkep-simple", messages=[dict(role="user", content="1+1等于几？只输出答案。")],
            temperature=0, max_tokens=32, chat_template_kwargs={"enable_thinking": False},
        )).encode(), headers={"Content-Type": "application/json"},
    )
    with urlopen(chat, timeout=600) as response:
        body = json.load(response)
    assert body["choices"][0]["message"]["content"].strip(), body
    records.append(dict(case="chat_completion", passed=True, response=body))
    print("PASS chat_completion", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        json.dump(dict(passed=True, timestamp=datetime.now(timezone.utc).isoformat(),
                       url=args.url, records=records), handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
