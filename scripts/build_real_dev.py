"""Build a realistic development set (500 items) separate from the frozen benchmark.

Sources (different splits/datasets from real_bench_200):
  GSM8K train          100 math
  SQuAD v2 train       100 answerable grounded QA
  MMLU validation      100 knowledge
  Banking77 train      100 classification (10 intents)
  MBPP sanitized       100 code (function completion, tested by MBPP unit tests)

Deterministic seed 20261219. Split name is dev. Never include or copy real_bench_200.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "datasets"
SEED = 20261219
N = 100

GSM_TRAIN = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl"
SQUAD_TRAIN = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/train-v2.0.json"
MBPP_URL = "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/sanitized-mbpp.json"
MMLU_VALID_ROWS = "https://datasets-server.huggingface.co/rows?dataset=cais%2Fmmlu&config=all&split=validation"
BANKING_INFO = "https://datasets-server.huggingface.co/info?dataset=PolyAI%2Fbanking77"
BANKING_TRAIN = "https://huggingface.co/datasets/PolyAI/banking77/resolve/main/data/train-00000-of-00001.parquet"
BANKING_LABELS = [
    "lost_or_stolen_card", "card_arrival", "card_not_working", "declined_card_payment",
    "pending_transfer", "failed_transfer", "request_refund", "card_payment_fee_charged",
    "top_up_by_card_charge", "terminate_account",
]


def get_json(url: str, params: dict | None = None):
    for attempt in range(8):
        response = requests.get(url, params=params, timeout=60)
        if response.status_code == 429:
            time.sleep(2 + attempt * 3)
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError("dataset endpoint stayed rate-limited: " + url)


def get_text(url: str) -> str:
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    content = response.content
    if content[:2] == b"\x1f\x8b":
        content = gzip.decompress(content)
    return content.decode("utf-8")


def make_item(item_id: str, category: str, prompt: str, grader: str, expected, *, max_tokens: int, source: dict, extra: dict | None = None) -> dict:
    item = {"id": item_id, "split": "dev", "category": category, "grader": grader, "expected": expected,
            "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "source": source}
    if extra:
        item.update(extra)
    return item


def main() -> None:
    rng = random.Random(SEED)
    items: list[dict] = []

    # GSM8K train
    gsm = [json.loads(line) for line in get_text(GSM_TRAIN).splitlines() if line.strip()]
    for i, row in enumerate(rng.sample(gsm, N), 1):
        expected = float(row["answer"].split("####")[-1].strip().replace(",", ""))
        prompt = "Solve this math word problem. Return only the final numeric answer, with no explanation.\n\n" + row["question"]
        items.append(make_item(f"realdev-gsm-{i:03d}", "math", prompt, "number", expected, max_tokens=128,
                               source={"dataset": "GSM8K train", "url": GSM_TRAIN, "index": gsm.index(row), "license": "MIT"}))

    # SQuAD v2 train, answerable only
    squad = json.loads(get_text(SQUAD_TRAIN))["data"]
    candidates = []
    for article in squad:
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                if qa.get("is_impossible") or not qa["answers"] or len(paragraph["context"]) > 1500:
                    continue
                answers = []
                for answer in qa["answers"]:
                    text = answer["text"].strip()
                    if text and text not in answers:
                        answers.append(text)
                candidates.append((paragraph["context"], qa["question"], answers, qa["id"]))
    for i, (context, question, answers, qid) in enumerate(rng.sample(candidates, N), 1):
        prompt = "Use the passage to answer the question. Return only the short answer, with no explanation.\n\nPassage:\n" + context + "\n\nQuestion: " + question
        items.append(make_item(f"realdev-squad-{i:03d}", "grounded_qa", prompt, "short_text", {"acceptable": answers}, max_tokens=32,
                               source={"dataset": "SQuAD v2 train answerable", "url": SQUAD_TRAIN, "id": qid, "license": "CC BY-SA 4.0"}))

    # MMLU validation: sample pages across the split
    mmlu_rows = []
    for offset in [0, 250, 500, 750, 1000, 1250]:
        data = get_json(MMLU_VALID_ROWS, {"offset": offset, "length": 100})
        mmlu_rows.extend(row["row"] for row in data["rows"])
    mmlu_rows = list({row["question"]: row for row in mmlu_rows}.values())
    for i, row in enumerate(rng.sample(mmlu_rows, N), 1):
        letter = "ABCD"[int(row["answer"])]
        prompt = (
            "Answer this multiple-choice question. Return only the single letter A, B, C, or D.\n\n"
            + row["question"] + "\n" + "\n".join(f"{'ABCD'[j]}. {choice}" for j, choice in enumerate(row["choices"]))
        )
        items.append(make_item(f"realdev-mmlu-{i:03d}", "knowledge", prompt, "label", letter, max_tokens=8,
                               source={"dataset": "MMLU validation", "url": MMLU_VALID_ROWS, "subject": row["subject"], "license": "MIT"},
                               extra={"allowed": ["A", "B", "C", "D"]}))

    # Banking77 train: 10 intents x 10 examples
    import pandas as pd
    info = get_json(BANKING_INFO)
    names = info["dataset_info"]["default"]["features"]["label"]["names"]
    label_to_idx = {name: i for i, name in enumerate(names)}
    wanted = {label_to_idx[name]: name for name in BANKING_LABELS}
    response = requests.get(BANKING_TRAIN, timeout=120)
    response.raise_for_status()
    frame = pd.read_parquet(io.BytesIO(response.content))
    by_label: dict[str, list[str]] = defaultdict(list)
    for text, label_index in zip(frame["text"], frame["label"], strict=True):
        if int(label_index) in wanted:
            by_label[wanted[int(label_index)]].append(str(text))
    if any(len(by_label[name]) < 10 for name in BANKING_LABELS):
        raise SystemExit("not enough Banking77 train rows per label")
    index = 0
    label_order = ", ".join(BANKING_LABELS)
    for name in BANKING_LABELS:
        for text in rng.sample(by_label[name], 10):
            index += 1
            prompt = (
                "Classify the customer message into exactly one label: " + label_order + ".\n"
                "Return only the label.\n\nMessage: \"" + text + "\""
            )
            items.append(make_item(f"realdev-bank-{index:03d}", "classification", prompt, "label", name, max_tokens=24,
                                   source={"dataset": "Banking77 train", "url": BANKING_TRAIN, "label": name, "license": "CC BY 4.0"},
                                   extra={"allowed": list(BANKING_LABELS)}))

    # MBPP sanitized: 100 function-writing tasks with unit tests
    mbpp = requests.get(MBPP_URL, timeout=60).json()
    for i, row in enumerate(rng.sample(mbpp, N), 1):
        match = re.search(r"def\s+(\w+)\s*\(", row["code"])
        if not match:
            raise SystemExit("could not find function name in MBPP task")
        entry = match.group(1)
        signature = row["code"].splitlines()[0]
        prompt = (
            "Complete the following Python function. Return only the completed Python code, with no explanation.\n\n"
            + row["prompt"] + "\n\nFunction signature:\n" + signature
        )
        test_lines = [str(line) for line in row.get("test_imports", [])] + [str(line) for line in row["test_list"]]
        indented = "\n".join("    " + line for line in test_lines)
        test_code = "def check(candidate):\n" + indented
        items.append(make_item(f"realdev-mbpp-{i:03d}", "code", prompt, "code_tests", entry, max_tokens=512,
                               source={"dataset": "MBPP sanitized", "url": MBPP_URL, "task_id": row["task_id"], "license": "CC BY 4.0"},
                               extra={"test_code": test_code, "entry_point": entry, "canonical_solution": row["code"]}))

    if len(items) != 500:
        raise SystemExit(f"expected 500 items, got {len(items)}")
    benchmark = [json.loads(line) for line in (OUT / "real_bench_200.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    bench_prompts = {item["messages"][0]["content"] for item in benchmark}
    overlap = [item["id"] for item in items if item["messages"][0]["content"] in bench_prompts]
    if overlap:
        raise SystemExit("dev overlaps frozen benchmark: " + repr(overlap[:5]))
    if len({item["id"] for item in items}) != 500 or len({item["messages"][0]["content"] for item in items}) != 500:
        raise SystemExit("duplicate dev ids/prompts")
    out = OUT / "real_dev_500.jsonl"
    out.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8", newline="\n")
    manifest = {
        "name": "real_dev_500", "created_at": "2026-12-17", "seed": SEED, "count": 500, "split": "dev",
        "categories": {c: sum(1 for x in items if x["category"] == c) for c in sorted({x["category"] for x in items})},
        "sources": {
            "math": {"dataset": "GSM8K train", "license": "MIT", "url": GSM_TRAIN, "sampled": 100},
            "grounded_qa": {"dataset": "SQuAD v2 train answerable", "license": "CC BY-SA 4.0", "url": SQUAD_TRAIN, "sampled": 100},
            "knowledge": {"dataset": "MMLU validation", "license": "MIT", "url": MMLU_VALID_ROWS, "sampled": 100},
            "classification": {"dataset": "Banking77 train, 10 intents", "license": "CC BY 4.0", "url": BANKING_TRAIN, "sampled": 100},
            "code": {"dataset": "MBPP sanitized", "license": "CC BY 4.0", "url": MBPP_URL, "sampled": 100},
        },
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "frozen_benchmark_sha256": hashlib.sha256((OUT / "real_bench_200.jsonl").read_bytes()).hexdigest(),
        "note": "Realistic dev data for router/cascade training and calibration. Frozen benchmark is separate and untouched.",
    }
    (OUT / "real_dev_500_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
