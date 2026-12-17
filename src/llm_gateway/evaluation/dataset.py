"""Load and validate the versioned JSONL evaluation dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = {"id", "split", "category", "difficulty", "grader", "expected", "messages", "max_tokens"}
KNOWN_GRADERS = {"json_fields", "label", "number", "short_text", "exact"}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            missing = REQUIRED_FIELDS - set(item)
            if missing:
                raise ValueError(f"{path}:{line_number} missing fields {sorted(missing)}")
            if item["grader"] not in KNOWN_GRADERS:
                raise ValueError(f"{path}:{line_number} unknown grader {item['grader']!r}")
            if not isinstance(item["messages"], list) or not item["messages"]:
                raise ValueError(f"{path}:{line_number} messages must be a non-empty list")
            if len({m.get("role") for m in item["messages"]}) != len(item["messages"]):
                raise ValueError(f"{path}:{line_number} expected one message per role in this v1 dataset")
            if int(item["max_tokens"]) < 1:
                raise ValueError(f"{path}:{line_number} max_tokens must be positive")
            items.append(item)
    if not items:
        raise ValueError(f"No evaluation items found in {path}")
    return items
