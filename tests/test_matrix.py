"""Large deterministic test matrices: real dataset contracts and safe-tool properties."""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from llm_gateway.agents.tools import safe_calculate, safe_python_snippet
from llm_gateway.evaluation.graders import grade_label, grade_number

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> list[dict]:
    return [json.loads(line) for line in (ROOT / "eval" / "datasets" / name).read_text(encoding="utf-8").splitlines() if line.strip()]


DATASET_ITEMS = [(name, item) for name in ("real_bench_200.jsonl", "real_dev_500.jsonl") for item in _load(name)]
DATASET_CASES = [(f"{name}:{item['id']}", item) for name, item in DATASET_ITEMS]


@pytest.mark.parametrize("case_id,item", DATASET_CASES, ids=[case[0] for case in DATASET_CASES])
def test_dataset_item_contract(case_id: str, item: dict):
    assert isinstance(case_id, str) and item["id"]
    assert item["split"] in {"real_test", "dev"}
    assert item["category"] in {"math", "grounded_qa", "knowledge", "classification", "code"}
    assert item["grader"] in {"number", "short_text", "label", "code_tests"}
    assert isinstance(item["max_tokens"], int) and 1 <= item["max_tokens"] <= 1024
    assert len(item["messages"]) == 1 and item["messages"][0]["role"] == "user"
    assert item["messages"][0]["content"].strip()
    assert "expected" in item
    if item["grader"] == "label":
        assert item["expected"] in item["allowed"] and item["allowed"]
    if item["grader"] == "short_text":
        assert item["expected"]["acceptable"]
    if item["grader"] == "code_tests":
        assert item["entry_point"] and "def check(" in item["test_code"] and item["canonical_solution"]


def _calculator_cases(count: int = 200) -> list[tuple[str, float]]:
    rng = random.Random(20261218)
    cases = []
    for _ in range(count):
        a, b, c, d = [rng.randint(1, 25) for _ in range(4)]
        op = rng.choice(["+", "-", "*", "//", "%"])
        divisor = rng.randint(1, 12)
        if op in {"//", "%"}:
            expression = f"({a} + {b}) {op} {divisor}"
        else:
            expression = f"({a} {op} {b}) + {c} * {d}"
        expected = float(eval(expression, {"__builtins__": {}}, {}))  # generated arithmetic only; oracle in tests
        cases.append((expression, expected))
    return cases


@pytest.mark.parametrize("expression,expected", _calculator_cases())
def test_safe_calculator_matches_oracle(expression: str, expected: float):
    assert safe_calculate(expression) == pytest.approx(expected)


def _python_cases(count: int = 100) -> list[tuple[str, str]]:
    rng = random.Random(20261219)
    cases = []
    words = ["gateway", "python", "tensor", "router", "planet", "garden", "signal", "window"]
    for i in range(count):
        kind = i % 5
        if kind == 0:
            a, b, c = rng.randint(1, 9), rng.randint(1, 9), rng.randint(1, 9)
            code = f"print({a} + {b} * {c})"
            expected = str(a + b * c)
        elif kind == 1:
            start, end, factor = rng.randint(1, 4), rng.randint(6, 10), rng.randint(2, 4)
            code = f"total = 0\nfor i in range({start}, {end}):\n    total += i * {factor}\nprint(total)"
            expected = str(factor * sum(range(start, end)))
        elif kind == 2:
            word = rng.choice(words)
            code = f"s = {word!r}\nprint(s[::-1])"
            expected = word[::-1]
        elif kind == 3:
            a, b = rng.randint(1, 20), rng.randint(1, 20)
            code = f"def f(x):\n    return x * 2 if x % 2 == 0 else x + 3\nprint(f({a + b}))"
            value = a + b
            expected = str(value * 2 if value % 2 == 0 else value + 3)
        else:
            n = rng.randint(3, 8)
            code = f"print(sum(x * x for x in range(1, {n} + 1)))"
            expected = str(sum(x * x for x in range(1, n + 1)))
        cases.append((code, expected))
    return cases


@pytest.mark.parametrize("code,expected", _python_cases())
def test_safe_python_snippet_matches_expected_output(code: str, expected: str):
    assert safe_python_snippet(code)["stdout"] == expected


def _number_cases(count: int = 100) -> list[tuple[str, float]]:
    values = [3, 12, 125, 4.5, 0.25, 19.99, 1000, 42, 7.75, 250, 1.5, 60, 3.14, 99, 15, 128, 2.5, 17, 81, 512]
    cases = []
    for i in range(count):
        value = values[i % len(values)] + (i // len(values)) * 0.5
        variant = i % 5
        if variant == 0:
            text = str(value)
        elif variant == 1:
            text = f"The answer is {value}."
        elif variant == 2:
            text = f"Final answer: $ {value}"
        elif variant == 3:
            text = f"Result = {value} dollars"
        else:
            text = "```\n" + str(value) + "\n```"
        cases.append((text, float(value)))
    return cases


@pytest.mark.parametrize("text,expected", _number_cases())
def test_number_grader_accepts_common_formats(text: str, expected: float):
    result = grade_number(text, expected)
    assert result.correct is True


def _label_cases() -> list[tuple[str, str, list[str], bool]]:
    labels = ["billing", "technical", "account", "shipping", "A", "B", "C", "D"]
    cases = []
    for label in labels:
        allowed = labels if label in {"A", "B", "C", "D"} else ["billing", "technical", "account", "shipping"]
        for content in [label, label.upper(), f"The answer is {label}.", f"Category: {label}"]:
            cases.append((content, label, allowed, True))
        wrong = next(x for x in allowed if x != label)
        cases.append((wrong, label, allowed, False))
    return cases


@pytest.mark.parametrize("content,expected,allowed,correct", _label_cases())
def test_label_grader_case_insensitivity_and_negatives(content: str, expected: str, allowed: list[str], correct: bool):
    assert grade_label(content, expected, allowed).correct is correct
