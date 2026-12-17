"""Build additional dev-only router training prompts (150 new examples, 30/category).

Reuses the deterministic template builders for extraction, grounded QA, math and code,
with fresh seeds and strict uniqueness checks against the frozen dev/test splits.
Classification uses new hand-written support messages so no held-out test prompt leaks
into router training.

Outputs:
  eval/datasets/train_extra.jsonl    150 new dev examples
  eval/datasets/router_train_250.jsonl  original dev 100 + extra 150
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "eval" / "datasets"

spec = importlib.util.spec_from_file_location("build_eval_dataset", ROOT / "scripts" / "build_eval_dataset.py")
bed = importlib.util.module_from_spec(spec)
sys.modules["build_eval_dataset"] = bed
assert spec.loader is not None
spec.loader.exec_module(bed)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def new_classification_prompts() -> list[tuple[str, str, str]]:
    # (label, difficulty, message) -- all new, not present in dev/test.
    return [
        ("billing", "easy", "I was billed for the Team plan, but my company only subscribed to the Basic plan. Please correct the invoice."),
        ("billing", "easy", "The discount code I entered at checkout was not applied to my latest bill."),
        ("billing", "easy", "I need to change the credit card used for my next payment."),
        ("billing", "easy", "My bank statement shows two separate charges from your company on the same day, but I only placed one order."),
        ("billing", "hard", "Why was I charged a late fee when my payment was scheduled before the due date?"),
        ("billing", "hard", "Please split my annual invoice into two separate receipts for our accounting department."),
        ("billing", "hard", "The prorated credit for the three days I did not use after downgrading is missing from my invoice."),
        ("billing", "hard", "Please send the VAT invoice to our accounts payable email address instead of my personal inbox."),
        ("technical", "easy", "The desktop app freezes whenever I try to open a PDF attachment."),
        ("technical", "easy", "Your API returns a 500 error whenever I include more than ten items in one request."),
        ("technical", "easy", "Charts render on the dashboard, but the labels overlap and become unreadable on my monitor."),
        ("technical", "easy", "The calendar sync duplicates every appointment after I reconnect my Google account."),
        ("technical", "hard", "After I upgraded the desktop client, the application refuses to launch and shows a missing DLL message."),
        ("technical", "hard", "The dark mode setting resets to light every time I restart the application."),
        ("technical", "hard", "Exported spreadsheets lose their formatting and all formulas turn into plain text."),
        ("technical", "hard", "Video calls disconnect after about five minutes on Wi-Fi, but they work on a wired connection."),
        ("account", "easy", "I would like to change the display name shown on my public profile."),
        ("account", "easy", "Please cancel the pending deletion request for my account; I changed my mind."),
        ("account", "easy", "Can I add a second administrator to our organization?"),
        ("account", "easy", "How do I enable single sign-on for everyone in my organization?"),
        ("account", "hard", "How do I transfer ownership of my personal workspace to a new email address?"),
        ("account", "hard", "I want to turn off marketing emails and delete my saved shipping addresses from my profile."),
        ("account", "hard", "I want to download an archive of every message and file stored in my workspace."),
        ("shipping", "easy", "The courier says my parcel was returned to sender because the label was damaged."),
        ("shipping", "easy", "My order contains two items, but only one package has arrived so far."),
        ("shipping", "easy", "Can I upgrade my current order to overnight delivery?"),
        ("shipping", "easy", "The delivery driver left my fragile package outside in the rain."),
        ("shipping", "hard", "Why was my shipment sent to my billing address instead of the shipping address I entered?"),
        ("shipping", "hard", "The tracking link in my shipping confirmation opens an error page saying the number does not exist."),
        ("shipping", "hard", "My order has been stuck at the regional sorting center for six days with no movement."),
    ]


def main() -> None:
    dev = load_jsonl(DATASETS / "dev.jsonl")
    test = load_jsonl(DATASETS / "test.jsonl")
    seen = {item["messages"][0]["content"] for item in dev + test}
    extras: list[dict] = []

    def add_extra(category: str, code: str, source: dict, index: int) -> None:
        item = {key: source[key] for key in ["category", "difficulty", "template", "grader", "expected", "messages", "max_tokens"]}
        if "allowed" in source:
            item["allowed"] = source["allowed"]
        item["id"] = f"extra-{code}-{index:03d}"
        item["split"] = "dev"
        extras.append(item)

    builders = [
        ("extraction", "ext", bed.build_extraction),
        ("grounded_qa", "gqa", bed.build_grounded_qa),
        ("math", "math", bed.build_math),
        ("code", "code", bed.build_code),
    ]
    for category, code, builder in builders:
        collected = 0
        attempt = 0
        while collected < 30:
            seed = 880000 + attempt * 7919 + sum(ord(ch) for ch in category) * 101
            for item in builder(random.Random(seed), "dev"):
                prompt = item["messages"][0]["content"]
                if prompt in seen:
                    continue
                seen.add(prompt)
                collected += 1
                add_extra(category, code, item, collected)
                if collected == 30:
                    break
            attempt += 1
            if attempt > 100:
                raise RuntimeError(f"Could only collect {collected} unique prompts for {category}")

    for index, (label, difficulty, message) in enumerate(new_classification_prompts(), start=1):
        prompt = (
            "Classify the customer message into exactly one label: billing, technical, account, or shipping.\n"
            "Return only the label.\n\n"
            f"Message: \"{message}\""
        )
        if prompt in seen:
            raise RuntimeError("Duplicate extra classification prompt")
        seen.add(prompt)
        add_extra(
            "classification", "cls",
            {"category": "classification", "difficulty": difficulty, "template": "support_ticket_extra", "grader": "label",
             "expected": label, "allowed": list(bed.ALLOWED_LABELS), "messages": [{"role": "user", "content": prompt}], "max_tokens": 16},
            index,
        )

    if len(extras) != 150:
        raise RuntimeError(f"Expected 150 extras, got {len(extras)}")
    ids = [item["id"] for item in extras]
    prompts = [item["messages"][0]["content"] for item in extras]
    if len(set(ids)) != 150 or len(set(prompts)) != 150:
        raise RuntimeError("Duplicate extra ids or prompts")
    for item in extras:
        if item["messages"][0]["content"] in {x["messages"][0]["content"] for x in dev + test}:
            raise RuntimeError("Extra leaked a frozen dev/test prompt")
    extra_path = DATASETS / "train_extra.jsonl"
    extra_path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in extras), encoding="utf-8", newline="\n")
    combined = dev + extras
    combined_path = DATASETS / "router_train_250.jsonl"
    combined_path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in combined), encoding="utf-8", newline="\n")
    manifest = {
        "purpose": "Additional dev-only router training examples; frozen test.jsonl is never modified or included.",
        "extra_count": len(extras),
        "combined_dev_count": len(combined),
        "extra_sha256": hashlib.sha256(extra_path.read_bytes()).hexdigest(),
        "combined_sha256": hashlib.sha256(combined_path.read_bytes()).hexdigest(),
        "categories_extra": {category: sum(1 for x in extras if x["category"] == category) for category in sorted({x["category"] for x in extras})},
        "unique_prompts_extra": len(set(prompts)),
    }
    (DATASETS / "router_train_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
