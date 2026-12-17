"""Deterministic graders for the verifiable evaluation suite.

All graders return a binary correctness decision plus the parsed value or a short reason.
They intentionally avoid an LLM judge for the headline metrics so that results are reproducible.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class GradeResult:
    correct: bool
    parsed: Any = None
    detail: str = ""
    format_ok: bool = True


def _strip_fences(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _find_json_objects(text: str) -> list[str]:
    candidates: list[str] = []
    depth = 0
    start: int | None = None
    in_string = False
    escaped = False
    for index, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = index
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start : index + 1])
                start = None
    return candidates


def parse_json_object(text: str) -> tuple[dict[str, Any] | None, str]:
    cleaned = _strip_fences(text)
    attempts = [cleaned, *_find_json_objects(cleaned)]
    if not cleaned.startswith("{") and not cleaned.startswith("```"):
        attempts += _find_json_objects(cleaned)
    for candidate in attempts:
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(value, dict):
            return value, "json"
    # Tolerate a Python-style dict only as a format fallback; correctness still compares values.
    for candidate in _find_json_objects(cleaned):
        try:
            value = ast.literal_eval(candidate)
        except (ValueError, SyntaxError):
            continue
        if isinstance(value, dict):
            return value, "python_literal"
    return None, "unparseable"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_numeric_string(value: str) -> float | None:
    """Accept a JSON number or a currency-formatted numeric string such as '$474'."""
    candidate = value.strip()
    candidate = re.sub(r"^(?:usd|us\$|\$|€|£)\s*", "", candidate, flags=re.IGNORECASE)
    candidate = re.sub(r"\s*(?:usd|dollars?)$", "", candidate, flags=re.IGNORECASE)
    candidate = candidate.replace(",", "")
    if not re.fullmatch(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)", candidate):
        return None
    try:
        return float(candidate)
    except ValueError:
        return None


def _normalize_text_value(value: str) -> str:
    normalized = re.sub(r"\s+", " ", value.strip().lower())
    # Treat an optional English article before a product name as a harmless surface variation.
    normalized = re.sub(r"^(?:the|a|an)\s+", "", normalized)
    return normalized


def _values_equal(expected: Any, actual: Any) -> bool:
    if isinstance(expected, bool):
        if isinstance(actual, bool):
            return expected is actual
        if isinstance(actual, str):
            return actual.strip().lower() == str(expected).lower()
        return False
    if _is_number(expected):
        if _is_number(actual):
            return abs(float(expected) - float(actual)) <= 1e-5
        if isinstance(actual, str):
            parsed = _parse_numeric_string(actual)
            return parsed is not None and abs(float(expected) - parsed) <= 1e-5
        return False
    if isinstance(expected, str):
        return isinstance(actual, str) and _normalize_text_value(actual) == _normalize_text_value(expected)
    return expected == actual


def grade_json_fields(content: str, expected: dict[str, Any]) -> GradeResult:
    parsed, mode = parse_json_object(content)
    if parsed is None:
        return GradeResult(False, None, "no parseable JSON object", format_ok=False)
    expected_keys, actual_keys = set(expected), set(parsed)
    missing = sorted(expected_keys - actual_keys)
    extra = sorted(actual_keys - expected_keys)
    mismatched = [key for key in expected if key in parsed and not _values_equal(expected[key], parsed[key])]
    type_deviations = []
    for key in expected:
        if key not in parsed:
            continue
        wanted, got = expected[key], parsed[key]
        if _is_number(wanted) and not _is_number(got):
            type_deviations.append(f"{key}: expected JSON number")
        elif isinstance(wanted, str) and not isinstance(got, str):
            type_deviations.append(f"{key}: expected JSON string")
        elif isinstance(wanted, bool) and not isinstance(got, bool):
            type_deviations.append(f"{key}: expected JSON boolean")
    correct = not missing and not extra and not mismatched
    reasons = []
    if missing:
        reasons.append(f"missing={missing}")
    if extra:
        reasons.append(f"extra={extra}")
    if mismatched:
        reasons.append(f"mismatched={mismatched}")
    detail = mode + (":" + ",".join(reasons) if reasons else "")
    format_ok = correct and mode == "json" and not type_deviations
    return GradeResult(correct, parsed, detail, format_ok=format_ok)


def normalize_label(content: str) -> str:
    cleaned = _strip_fences(content).lower().strip()
    cleaned = re.sub(r"^[\s\"'*_`>#-]+|[\s\"'*_`!.]+$", "", cleaned)
    return cleaned


def grade_label(content: str, expected: str, allowed: list[str]) -> GradeResult:
    cleaned = normalize_label(content)
    allowed_lower = [str(label).lower() for label in allowed]
    expected_lower = str(expected).lower()
    if cleaned in allowed_lower:
        return GradeResult(cleaned == expected_lower, cleaned, "exact_label")
    found: list[tuple[int, str]] = []
    negated: list[tuple[int, str]] = []
    negation_prefix = re.compile(r"(?:\bnot|\brather than|\binstead of|\bnever|\bno longer|\bisn't|\bis not|\bdoesn't|\bdoes not)\s+(?:an?\s+|the\s+)?$")
    for label in allowed_lower:
        for match in re.finditer(rf"\b{re.escape(label)}\b", cleaned):
            before = cleaned[max(0, match.start() - 28) : match.start()]
            if negation_prefix.search(before):
                negated.append((match.start(), label))
            else:
                found.append((match.start(), label))
    if found:
        found.sort(key=lambda pair: pair[0])
        predicted = found[-1][1]
        return GradeResult(predicted == expected_lower, predicted, "last_non_negated_label_mention")
    if negated:
        negated.sort(key=lambda pair: pair[0])
        return GradeResult(False, negated[-1][1], "only_negated_label_mentions")
    return GradeResult(False, cleaned[:80], "no_allowed_label")


_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
# The lookbehind above is intentionally slightly different from a generic number regex: it prevents
# matching digits attached to identifiers while still accepting "$54", "-3", "1,200", and "12.50".


def extract_last_number(content: str) -> float | None:
    cleaned = _strip_fences(content).replace("−", "-")
    # Remove common thousands separators before matching.
    matches = _NUMBER_RE.findall(cleaned)
    if not matches:
        return None
    raw = matches[-1].replace(",", "").rstrip(".")
    try:
        return float(raw)
    except ValueError:
        return None


def grade_number(content: str, expected: float) -> GradeResult:
    value = extract_last_number(content)
    if value is None:
        return GradeResult(False, None, "no_number")
    tolerance = max(1e-6, abs(float(expected)) * 1e-6)
    correct = abs(value - float(expected)) <= tolerance
    return GradeResult(correct, value, "numeric_match" if correct else "numeric_mismatch")


def _canonical(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def grade_short_text(content: str, acceptable: list[str]) -> GradeResult:
    cleaned = _strip_fences(content).strip()
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    candidates = [cleaned]
    if lines:
        candidates.append(lines[-1])
    # Remove common answer prefixes before canonical comparison.
    normalized_candidates = []
    for candidate in candidates:
        normalized = re.sub(r"^(?:final\s+)?answer\s*[:=-]\s*", "", candidate.strip(), flags=re.IGNORECASE)
        normalized = re.sub(r"^the\s+answer\s+is\s+", "", normalized, flags=re.IGNORECASE)
        normalized_candidates.append(_canonical(normalized))
    accepted = [_canonical(value) for value in acceptable]
    matched = next((value for value in normalized_candidates if value in accepted), None)
    if matched is not None:
        return GradeResult(True, matched, "short_text_match")
    # Yes/no questions: accept a direct leading answer even when the model adds a brief explanation.
    for value in accepted:
        if value in {"yes", "no"}:
            lowered = cleaned.lower().strip()
            if re.match(rf"^{value}\b", lowered):
                return GradeResult(True, value, "yes_no_prefix_match")
    # Numeric short answers: a full sentence like "The library received 95 new books" is correct.
    numeric_values: list[float] = []
    for value in acceptable:
        if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", value.strip()):
            numeric_values.append(float(value))
    if numeric_values:
        extracted = extract_last_number(cleaned)
        if extracted is not None and any(abs(extracted - target) <= max(1e-6, abs(target) * 1e-6) for target in numeric_values):
            return GradeResult(True, extracted, "numeric_short_answer_match")
        return GradeResult(False, extracted if extracted is not None else cleaned[:120], "short_answer_number_mismatch")
    # Named entities and clock times: accept when the expected answer appears inside a short sentence.
    for value, canonical in zip(acceptable, accepted, strict=True):
        if canonical in {"yes", "no"} or len(canonical) < 2:
            continue
        if any(canonical in candidate for candidate in normalized_candidates):
            return GradeResult(True, value, "short_text_contains_answer")
    return GradeResult(False, cleaned[:120], "short_text_mismatch")


def normalize_code_output(content: str) -> str:
    cleaned = _strip_fences(content).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in "`\"'":
        cleaned = cleaned[1:-1]
    if cleaned.endswith(".") and not cleaned.endswith(".."):
        cleaned = cleaned[:-1]
    return cleaned


def grade_exact(content: str, expected: str) -> GradeResult:
    cleaned = normalize_code_output(content)
    return GradeResult(cleaned == expected, cleaned, "exact_match" if cleaned == expected else "exact_mismatch")


def grade_response(item: dict[str, Any], content: str) -> GradeResult:
    grader = item["grader"]
    expected = item["expected"]
    if grader == "json_fields":
        return grade_json_fields(content, expected)
    if grader == "label":
        return grade_label(content, expected, list(item.get("allowed", [])))
    if grader == "number":
        return grade_number(content, float(expected))
    if grader == "short_text":
        return grade_short_text(content, list(expected["acceptable"]))
    if grader == "exact":
        return grade_exact(content, str(expected))
    raise ValueError(f"Unknown grader {grader!r}")
