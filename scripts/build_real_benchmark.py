"""Build a frozen realistic external benchmark (200 items) from public datasets.

Sources (downloaded at build time, stored as prompt/answer records only):
  GSM8K test          40 numeric math problems
  SQuAD v2 dev        40 answerable short-answer questions with passages
  MMLU test           40 multiple-choice knowledge questions across subjects
  Banking77 test      40 customer-message classifications among 10 common intents
  HumanEval           40 Python function-completion tasks graded by their unit tests

Deterministic sampling seed 20261218. This benchmark is not used for training or
hyperparameter selection. It is separate from the synthetic 100-prompt suite.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "datasets"
SEED = 20261218
N = 40

GSM_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
SQUAD_URL = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v2.0.json"
HUMANEVAL_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
MMLU_ROWS = "https://datasets-server.huggingface.co/rows?dataset=cais%2Fmmlu&config=all&split=test"
BANKING_ROWS = "https://datasets-server.huggingface.co/rows?dataset=PolyAI%2Fbanking77&config=default&split=test"
BANKING_INFO = "https://datasets-server.huggingface.co/info?dataset=PolyAI%2Fbanking77"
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
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    content = response.content
    if content[:2] == b"\x1f\x8b":
        content = gzip.decompress(content)
    return content.decode("utf-8")


def make_item(item_id: str, category: str, prompt: str, grader: str, expected, *, max_tokens: int, source: dict, extra: dict | None = None) -> dict:
    item = {
        "id": item_id, "split": "real_test", "category": category, "grader": grader,
        "expected": expected, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
        "source": source,
    }
    if extra:
        item.update(extra)
    return item


def main() -> None:
    rng = random.Random(SEED)
    items: list[dict] = []

    # GSM8K
    gsm = [json.loads(line) for line in get_text(GSM_URL).splitlines() if line.strip()]
    chosen = rng.sample(gsm, N)
    for i, row in enumerate(chosen, 1):
        answer = row["answer"].split("####")[-1].strip().replace(",", "")
        expected = float(answer)
        prompt = "Solve this math word problem. Return only the final numeric answer, with no explanation.\n\n" + row["question"]
        items.append(make_item(f"real-gsm-{i:03d}", "math", prompt, "number", expected, max_tokens=128,
                               source={"dataset": "GSM8K test", "url": GSM_URL, "index": gsm.index(row), "license": "MIT"}))

    # SQuAD v2 answerable only; short enough for the small/medium context slots
    squad = json.loads(get_text(SQUAD_URL))["data"]
    candidates = []
    for article in squad:
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                if qa.get("is_impossible") or not qa["answers"]:
                    continue
                context = paragraph["context"]
                if len(context) > 1500:
                    continue
                answers = []
                for answer in qa["answers"]:
                    text = answer["text"].strip()
                    if text and text not in answers:
                        answers.append(text)
                candidates.append((context, qa["question"], answers, qa["id"]))
    chosen = rng.sample(candidates, N)
    for i, (context, question, answers, qid) in enumerate(chosen, 1):
        prompt = "Use the passage to answer the question. Return only the short answer, with no explanation.\n\nPassage:\n" + context + "\n\nQuestion: " + question
        items.append(make_item(f"real-squad-{i:03d}", "grounded_qa", prompt, "short_text", {"acceptable": answers}, max_tokens=32,
                               source={"dataset": "SQuAD v2 dev", "url": SQUAD_URL, "id": qid, "license": "CC BY-SA 4.0"}))

    # MMLU: sample from several pages across the test set for subject diversity
    mmlu_rows = []
    offsets = [0, 2800, 5600, 8400, 11200, 13000]
    for offset in offsets:
        data = get_json(MMLU_ROWS, {"offset": offset, "length": 100})
        mmlu_rows.extend(row["row"] for row in data["rows"])
    unique_mmlu = {row["question"]: row for row in mmlu_rows}
    mmlu_rows = list(unique_mmlu.values())
    chosen = rng.sample(mmlu_rows, N)
    for i, row in enumerate(chosen, 1):
        choices = row["choices"]
        letter = "ABCD"[int(row["answer"])]
        prompt = (
            "Answer this multiple-choice question. Return only the single letter A, B, C, or D.\n\n"
            + row["question"] + "\n" + "\n".join(f"{'ABCD'[j]}. {choice}" for j, choice in enumerate(choices))
        )
        items.append(make_item(f"real-mmlu-{i:03d}", "knowledge", prompt, "label", letter, max_tokens=8,
                               source={"dataset": "MMLU test", "url": MMLU_ROWS, "subject": row["subject"], "license": "MIT"},
                               extra={"allowed": ["A", "B", "C", "D"]}))

    # Banking77: 10 common intents; sample rows whose label is in the subset
    import pandas as pd

    info = get_json(BANKING_INFO)
    names = info["dataset_info"]["default"]["features"]["label"]["names"]
    label_to_idx = {name: i for i, name in enumerate(names)}
    missing = [name for name in BANKING_LABELS if name not in label_to_idx]
    if missing:
        raise SystemExit("missing Banking77 labels: " + repr(missing))
    wanted = {label_to_idx[name]: name for name in BANKING_LABELS}
    parquet_url = "https://huggingface.co/datasets/PolyAI/banking77/resolve/main/data/test-00000-of-00001.parquet"
    parquet_response = requests.get(parquet_url, timeout=120)
    parquet_response.raise_for_status()
    frame = pd.read_parquet(io.BytesIO(parquet_response.content))
    by_label: dict[str, list[str]] = defaultdict(list)
    for text, label_index in zip(frame["text"], frame["label"], strict=True):
        if int(label_index) in wanted:
            by_label[wanted[int(label_index)]].append(str(text))
    if any(len(by_label[name]) < 4 for name in BANKING_LABELS):
        raise SystemExit("not enough Banking77 rows: " + str({k: len(v) for k, v in by_label.items()}))
    label_order = ", ".join(BANKING_LABELS)
    index = 0
    for name in BANKING_LABELS:
        for text in rng.sample(by_label[name], 4):
            index += 1
            prompt = (
                "Classify the customer message into exactly one label: " + label_order + ".\n"
                "Return only the label.\n\nMessage: \"" + text + "\""
            )
            items.append(make_item(f"real-bank-{index:03d}", "classification", prompt, "label", name, max_tokens=24,
                                   source={"dataset": "Banking77 test", "url": BANKING_ROWS, "label": name, "license": "CC BY 4.0"},
                                   extra={"allowed": list(BANKING_LABELS)}))

    # HumanEval: random 40 of 164; prompt + tests are kept frozen
    human = [json.loads(line) for line in get_text(HUMANEVAL_URL).splitlines() if line.strip()]
    chosen = rng.sample(human, N)
    for i, row in enumerate(chosen, 1):
        prompt = (
            "Complete the following Python function. Return only the completed Python code, with no explanation.\n\n"
            + row["prompt"]
        )
        items.append(make_item(f"real-he-{i:03d}", "code", prompt, "code_tests", row["entry_point"], max_tokens=512,
                               source={"dataset": "HumanEval", "url": HUMANEVAL_URL, "task_id": row["task_id"], "license": "MIT"},
                               extra={"test_code": row["test"], "entry_point": row["entry_point"], "canonical_solution": row["canonical_solution"]}))

    if len(items) != 200:
        raise SystemExit(f"expected 200 items, got {len(items)}")
    out = OUT / "real_bench_200.jsonl"
    out.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8", newline="\n")
    manifest = {
        "name": "real_bench_200", "created_at": "2026-12-17", "seed": SEED, "count": 200,
        "categories": {c: sum(1 for x in items if x["category"] == c) for c in sorted({x["category"] for x in items})},
        "sources": {
            "math": {"dataset": "GSM8K test", "license": "MIT", "url": GSM_URL, "sampled": 40},
            "grounded_qa": {"dataset": "SQuAD v2 dev answerable", "license": "CC BY-SA 4.0", "url": SQUAD_URL, "sampled": 40},
            "knowledge": {"dataset": "MMLU test", "license": "MIT", "url": MMLU_ROWS, "sampled": 40},
            "classification": {"dataset": "Banking77 test, 10 intents", "license": "CC BY 4.0", "url": "https://huggingface.co/datasets/PolyAI/banking77/resolve/main/data/test-00000-of-00001.parquet", "sampled": 40},
            "code": {"dataset": "HumanEval", "license": "MIT", "url": HUMANEVAL_URL, "sampled": 40},
        },
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "note": "Frozen external-style benchmark. Never use for training/router selection. HumanEval code is executed only as benchmark tests.",
    }
    (OUT / "real_bench_200_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
