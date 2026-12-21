"""Gateway-specific 14B teacher routing traces from dev prompts (no benchmark)."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from llm_gateway.agents.client import GatewayModelClient

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["math", "grounded_qa", "knowledge", "classification", "code"]


def label_of(item):
    items = json.loads(
        (ROOT / "eval" / "datasets" / "real_dev_500.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )  # noop
    return item["category"]


def parse_family(text):
    m = re.search(r"\{.*?\}", text, re.S)
    if m:
        try:
            v = json.loads(m.group(0))
            if v.get("family") in LABELS:
                return v["family"]
        except Exception:
            pass
    low = text.lower()
    for x in LABELS:
        if x in low:
            return x
    return None


def main():
    items = [
        json.loads(line)
        for line in (ROOT / "eval" / "datasets" / "real_dev_500.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    by = {k: [] for k in LABELS}
    for item in items:
        if len(by[item["category"]]) < 20:
            by[item["category"]].append(item)
    train = [x for k in LABELS for x in by[k]]
    client = GatewayModelClient()

    def one(item):
        prompt = (
            "Classify the task family of this AI gateway request. Reply ONLY as JSON with key family and value one of math, grounded_qa, knowledge, classification, code. Request: "
            + item["messages"][0]["content"]
        )
        reply = client.complete(
            [{"role": "user", "content": prompt}], "strong", max_tokens=40, temperature=0.0
        )
        fam = parse_family(reply.text)
        return {
            "id": item["id"],
            "category": item["category"],
            "teacher_family": fam,
            "verified": fam == item["category"],
            "prompt": item["messages"][0]["content"],
            "reply": reply.text[:300],
            "latency_ms": reply.latency_ms,
        }

    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(one, train))
    out = ROOT / "reports" / "gateway_router_teacher_traces.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(
        "traces",
        len(rows),
        "verified",
        sum(r["verified"] for r in rows),
        "by_cat",
        {k: sum(1 for r in rows if r["category"] == k and r["verified"]) for k in LABELS},
    )


if __name__ == "__main__":
    main()
