"""Build 1,000 new dev-only router-training questions (200 per category).

Existing 250 dev examples stay unchanged; frozen test.jsonl is never modified or
included. Extraction/grounded QA/math/code reuse the deterministic template builders
with fresh seeds and strict uniqueness. Classification uses new parameterized tickets
not present in any existing split.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "eval" / "datasets"

spec = importlib.util.spec_from_file_location("build_eval_dataset", ROOT / "scripts" / "build_eval_dataset.py")
bed = importlib.util.module_from_spec(spec)
sys.modules["build_eval_dataset"] = bed
assert spec.loader is not None
spec.loader.exec_module(bed)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def classification_messages() -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    plans = ["Starter", "Basic", "Pro", "Team", "Business"]
    amounts = ["$19", "$29", "$49", "$99", "$199"]
    other_amounts = ["$9", "$15", "$39", "$79", "$149"]
    months = ["January", "March", "May", "July", "October"]
    days = ["2", "5", "9", "14", "21"]
    percents = ["10", "15", "20", "25", "30"]
    merchants = ["Northstar", "CloudNine", "BlueOak", "Greenline", "RiverTech"]
    for i in range(5):
        out.append(("billing", "easy", f"I was charged {amounts[i]} for the {plans[i]} plan this month, but my invoice should be {other_amounts[i]}."))
        out.append(("billing", "easy", f"I was charged twice for my {plans[i]} plan on {months[i]} {days[i]}."))
        out.append(("billing", "hard", f"The {percents[i]}% discount code was not applied to my {months[i]} invoice for the {plans[i]} plan."))
        out.append(("billing", "easy", f"Please email a corrected receipt for my {months[i]} payment of {amounts[i]}."))
        out.append(("billing", "hard", f"Why was a late fee added to my {months[i]} invoice when I paid on {days[i]}?"))
        out.append(("billing", "easy", f"Please update the card on file before my next {plans[i]} renewal."))
        out.append(("billing", "hard", f"The prorated refund after I canceled my {plans[i]} plan on {months[i]} {days[i]} is missing."))
        out.append(("billing", "hard", f"Can you split the {months[i]} invoice for my {plans[i]} plan into two receipts?"))
        out.append(("billing", "easy", f"My bank statement shows an extra charge from {merchants[i]} on {months[i]} {days[i]}."))
        out.append(("billing", "hard", f"I want to change my {plans[i]} plan from monthly billing to annual billing."))

    platforms = ["Windows", "macOS", "Android", "iOS", "web"]
    filetypes = ["PDF", "CSV", "image", "video", "spreadsheet"]
    codes = ["400", "401", "403", "500", "502"]
    counts = ["10", "20", "50", "100", "200"]
    pages = ["dashboard", "settings", "reports", "billing", "profile"]
    devices = ["laptop", "phone", "tablet", "desktop", "browser"]
    features = ["calendar", "contacts", "email", "files", "tasks"]
    services = ["Google", "Outlook", "Slack", "Dropbox", "Zoom"]
    reports = ["spreadsheet", "CSV", "PDF", "weekly", "inventory"]
    chart_features = ["usage", "revenue", "latency", "activity", "storage"]
    hours = ["1", "2", "4", "8", "12"]
    push_devices = ["Android phone", "iPhone", "tablet", "smartwatch", "laptop"]
    search_pages = ["customer", "invoice", "report", "article", "order"]
    tab_features = ["dashboard", "reports", "settings", "billing", "profile"]
    errors = ["Network timeout", "Invalid request", "Unexpected EOF", "Unsupported media type", "Request too large"]
    for i in range(5):
        out.append(("technical", "easy", f"The {platforms[i]} app crashes when I open a {filetypes[i]} file."))
        out.append(("technical", "easy", f"Your API returns HTTP {codes[i]} when I send more than {counts[i]} items."))
        out.append(("technical", "hard", f"After the latest update, the {pages[i]} page is blank on my {devices[i]}."))
        out.append(("technical", "hard", f"The {features[i]} sync duplicates records after I reconnect {services[i]}."))
        out.append(("technical", "easy", f"The {reports[i]} export loses formatting and all formulas become plain text."))
        out.append(("technical", "hard", f"The {chart_features[i]} chart labels overlap and are unreadable on my screen."))
        out.append(("technical", "easy", f"Push notifications arrive {hours[i]} hours late on my {push_devices[i]}."))
        out.append(("technical", "hard", f"The {search_pages[i]} search box ignores my filters and returns unrelated results."))
        out.append(("technical", "easy", f"The mobile app logs me out every time I switch to the {tab_features[i]} tab."))
        out.append(("technical", "hard", f"I get the error message '{errors[i]}' whenever I upload a {filetypes[i]} file."))

    profile_pages = ["public", "workspace", "community", "support", "account"]
    names = ["Alex", "Jordan", "Sam", "Taylor", "Morgan"]
    scopes = ["personal", "team", "workspace", "organization", "business"]
    ws_scopes = ["marketing", "sales", "engineering", "design", "support"]
    owner_scopes = ["design", "research", "marketing", "operations", "finance"]
    privacy_settings = ["profile", "workspace", "communication", "data", "account"]
    member_counts = ["5", "10", "25", "50", "100"]
    content_types = ["messages", "files", "projects", "comments", "documents"]
    teams = ["new", "sales", "research", "support", "design"]
    roles = ["employee", "manager", "contractor", "administrator", "teammate"]
    for i in range(5):
        out.append(("account", "easy", f"I want to change the display name on my {profile_pages[i]} profile to {names[i]}."))
        out.append(("account", "easy", f"Please cancel the pending deletion request for my {scopes[i]} account."))
        out.append(("account", "easy", f"I need to add a second administrator to my {ws_scopes[i]} workspace."))
        out.append(("account", "hard", f"How do I transfer ownership of my {owner_scopes[i]} workspace to a new owner?"))
        out.append(("account", "easy", f"I want to turn off marketing emails and update my {privacy_settings[i]} privacy settings."))
        out.append(("account", "hard", f"How can I enable single sign-on for all {member_counts[i]} members of my organization?"))
        out.append(("account", "easy", f"Please send me an archive of all {content_types[i]} stored in my workspace."))
        out.append(("account", "hard", f"I need to change the sign-in email address for my {scopes[i]} account."))
        out.append(("account", "easy", f"Can I create a separate workspace for my {teams[i]} team?"))
        out.append(("account", "hard", f"Please remove a former {roles[i]} from our organization."))

    reasons = ["return label", "box", "envelope", "address label", "packing slip"]
    item_counts = ["2", "3", "4", "5", "6"]
    orders = ["ORD-1101", "ORD-2202", "ORD-3303", "ORD-4404", "ORD-5505"]
    speeds = ["overnight", "express", "next-day", "same-day", "priority"]
    fragile_items = ["fragile", "large", "heavy", "electronic", "medical"]
    destinations = ["shipping", "delivery", "work", "home", "warehouse"]
    places = ["regional", "local", "central", "northern", "coastal"]
    stuck_days = ["3", "4", "5", "6", "7"]
    for i in range(5):
        out.append(("shipping", "easy", f"My tracking link has not updated since {months[i]} {days[i]}."))
        out.append(("shipping", "hard", f"The courier says my parcel was returned to sender because the {reasons[i]} was damaged."))
        out.append(("shipping", "easy", f"My order contains {item_counts[i]} items, but only one package has arrived."))
        out.append(("shipping", "easy", f"Can I upgrade order {orders[i]} to {speeds[i]} delivery?"))
        out.append(("shipping", "hard", f"The driver left my {fragile_items[i]} package outside in the rain."))
        out.append(("shipping", "hard", f"My order was sent to my old billing address instead of the new {destinations[i]} address."))
        out.append(("shipping", "easy", f"The tracking number in my shipping confirmation for order {orders[i]} does not exist."))
        out.append(("shipping", "hard", f"My package has been stuck at the {places[i]} sorting center for {stuck_days[i]} days."))
        out.append(("shipping", "easy", f"Please change the delivery address for order {orders[i]} before it ships."))
        out.append(("shipping", "easy", f"The package for order {orders[i]} was marked delivered, but I never received it."))
    return out


def main() -> None:
    old = load_jsonl(DATA / "router_train_250.jsonl")
    dev = load_jsonl(DATA / "dev.jsonl")
    test = load_jsonl(DATA / "test.jsonl")
    seen = {item["messages"][0]["content"] for item in old + dev + test}
    extras: list[dict] = []

    def add_extra(category: str, code: str, source: dict, index: int) -> None:
        item = {key: source[key] for key in ["category", "difficulty", "template", "grader", "expected", "messages", "max_tokens"]}
        if "allowed" in source:
            item["allowed"] = source["allowed"]
        item["id"] = f"r3-{code}-{index:03d}"
        item["split"] = "dev"
        extras.append(item)

    for category, code, builder in [
        ("extraction", "ext", bed.build_extraction),
        ("grounded_qa", "gqa", bed.build_grounded_qa),
        ("math", "math", bed.build_math),
        ("code", "code", bed.build_code),
    ]:
        collected = 0
        attempt = 0
        while collected < 200:
            seed = 1700000 + attempt * 104729 + sum(ord(ch) for ch in category) * 131
            for item in builder(random.Random(seed), "dev"):
                prompt = item["messages"][0]["content"]
                if prompt in seen:
                    continue
                seen.add(prompt)
                collected += 1
                add_extra(category, code, item, collected)
                if collected == 200:
                    break
            attempt += 1
            if attempt > 4000:
                raise RuntimeError(f"Only collected {collected} unique {category} prompts")

    messages = classification_messages()
    if len(messages) != 200 or len({m for _, _, m in messages}) != 200:
        raise RuntimeError(f"expected 200 unique classification messages, got {len(messages)} / {len(set(m for _, _, m in messages))}")
    for index, (label, difficulty, message) in enumerate(messages, start=1):
        prompt = (
            "Classify the customer message into exactly one label: billing, technical, account, or shipping.\n"
            "Return only the label.\n\n"
            f"Message: \"{message}\""
        )
        if prompt in seen:
            raise RuntimeError("Duplicate new classification prompt: " + message)
        seen.add(prompt)
        add_extra(
            "classification", "cls",
            {"category": "classification", "difficulty": difficulty, "template": "support_ticket_v3", "grader": "label",
             "expected": label, "allowed": list(bed.ALLOWED_LABELS), "messages": [{"role": "user", "content": prompt}], "max_tokens": 16},
            index,
        )

    if len(extras) != 1000:
        raise RuntimeError(f"expected 1000 extras, got {len(extras)}")
    if len({item["id"] for item in extras}) != 1000 or len({item["messages"][0]["content"] for item in extras}) != 1000:
        raise RuntimeError("duplicate ids or prompts in new 1000")
    for item in extras:
        if item["messages"][0]["content"] in {x["messages"][0]["content"] for x in dev + test}:
            raise RuntimeError("new prompt overlaps frozen dev/test")
    extra_path = DATA / "train_extra_1000.jsonl"
    extra_path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in extras), encoding="utf-8", newline="\n")
    combined = old + extras
    combined_path = DATA / "router_train_1250.jsonl"
    combined_path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in combined), encoding="utf-8", newline="\n")
    manifest = {
        "purpose": "1,000 new dev-only router-training questions; frozen test.jsonl unchanged and excluded.",
        "new_count": len(extras),
        "new_categories": {c: sum(1 for x in extras if x["category"] == c) for c in sorted({x["category"] for x in extras})},
        "combined_count": len(combined),
        "combined_categories": {c: sum(1 for x in combined if x["category"] == c) for c in sorted({x["category"] for x in combined})},
        "unique_prompts_new": len({x["messages"][0]["content"] for x in extras}),
        "new_sha256": hashlib.sha256(extra_path.read_bytes()).hexdigest(),
        "combined_sha256": hashlib.sha256(combined_path.read_bytes()).hexdigest(),
        "frozen_test_sha256": hashlib.sha256((DATA / "test.jsonl").read_bytes()).hexdigest(),
    }
    (DATA / "router_train_1250_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
