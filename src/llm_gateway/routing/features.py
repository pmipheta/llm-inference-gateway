"""Cheap, deterministic handcrafted features for the learned difficulty router.

The features use only the prompt text and add negligible latency compared with an LLM call.
They are intentionally simple and interpretable for a small evaluation dataset.
"""

from __future__ import annotations

import math
import re

FEATURE_NAMES: tuple[str, ...] = (
    "log_chars",
    "words_per_100",
    "sentences_per_10",
    "numbers_per_10",
    "question_marks",
    "backtick_flag",
    "json_format_cues",
    "code_cues",
    "math_cues",
    "logic_cues",
    "negation_cues",
    "multi_step_cues",
    "explanation_cues",
)

_CUES: dict[str, re.Pattern[str]] = {
    "json_format_cues": re.compile(
        r"\bjson\b|\bkey-value\b|\bkey value\b|\bclassify\b|\bclassification\b"
        r"|\bexactly one (?:label|word)\b|\brespond with (?:only )?(?:one|a single) (?:label|word)\b"
        r"|\bextract\b|\breturn (?:only )?(?:the )?(?:label|json|fields)\b",
        re.IGNORECASE,
    ),
    "code_cues": re.compile(
        r"\bpython\b|\bsnippet\b|\bfunction\b|\bprints?\b|\btrace\b|\bvariable\b"
        r"|\bstring\b|\bcode\b|\bevaluate the (?:python )?expression\b|\bwhat is the output\b"
        r"|\brecursi\w*|\bregex\b|\balgorithm\b|\boutputs?\b",
        re.IGNORECASE,
    ),
    "math_cues": re.compile(
        r"\bhow many\b|\bhow much\b|\bhow far\b|\bhow long\b|\btotal\b|\bremaining\b"
        r"|\bleft\b|\bdifference\b|\bsum\b|\baverage\b|\bpercent(?:age)?\b|\bratio\b"
        r"|\bprobability\b|\bcalculate\b|\bcompute\b|\beach\b|\bper\b|\btimes as many\b"
        r"|\bprofit\b|\bcost\b|\bprice\b|\bdiscount\b|\binterest\b|\barea\b|\bspeed\b"
        r"|\bdistance\b|\bworkers?\b|\bpages?\b|\bminutes?\b|\bounces?\b|\bmiles?\b"
        r"|\bnumbers?\b|\bdouble[ds]?\b|\btriple[ds]?\b",
        re.IGNORECASE,
    ),
    "logic_cues": re.compile(
        r"\bif\b|\bthen\b|\bunless\b|\bonly\b|\bmust\b|\bbefore\b|\bafter\b"
        r"|\bbetween\b|\bfirst\b|\blast\b|\bolder\b|\byounger\b|\btaller\b|\bshorter\b"
        r"|\ball\b|\bexcept\b|\bneither\b|\bboth\b|\bseats?\b|\bpositions?\b|\border\b"
        r"|\branking\b|\bconclusion\b|\bimplies\b|\btruth\b|\bguilty\b|\binnocent\b"
        r"|\bknights?\b|\bknaves?\b|\bpeople\b|\bstatements?\b",
        re.IGNORECASE,
    ),
    "negation_cues": re.compile(
        r"\bnot\b|\bno\b|\bnever\b|\bexcept\b|\bunless\b|\bwithout\b|\bneither\b"
        r"|\bnor\b|\bonly\b|\bcannot\b|\bcan't\b|\bdoesn't\b|\bdidn't\b|\bwon't\b",
        re.IGNORECASE,
    ),
    "multi_step_cues": re.compile(
        r"\bthen\b|\bafter\b|\bbefore\b|\bremaining\b|\bleft\b|\beach\b|\bevery\b"
        r"|\btotal\b|\bcombined\b|\bboth\b|\bdifference\b|\bhow many more\b|\bleft over\b"
        r"|\bin total\b|\bmore than\b|\bless than\b|\btwice\b|\bhalf\b|\btimes as many\b"
        r"|\bper\b|\bfor every\b|\bsecond\b|\bthird\b|\bnext\b|\bfinally\b|\bshare[ds]?\b"
        r"|\bequally\b|\bgave\b|\bgives?\b|\bkeeps?\b|\bkept\b|\bbuys?\b|\bbought\b"
        r"|\bsold\b|\bspen[dt]\b|\bstarted\b|\bfinished\b|\btogether\b",
        re.IGNORECASE,
    ),
    "explanation_cues": re.compile(
        r"\bwhy\b|\bexplain\b|\bcompare\b|\banaly[sz]e\b|\bevaluate\b|\bprove\b"
        r"|\binfer\b|\bconclusion\b|\bimplication\b|\bjustify\b|\breasoning\b"
        r"|\bmost likely\b|\bwhat happens if\b|\bwhat can be inferred\b|\bsummarize\b"
        r"|\bdescribe\b|\bdiscuss\b|\bmost strongly\b|\bassumption\b",
        re.IGNORECASE,
    ),
}

_NUMBER_PATTERN = re.compile(r"(?<![A-Za-z])(?:\$)?-?\d+(?:[.,]\d+)*")


def router_text(messages: list[dict[str, str]]) -> str:
    """The last user turn is what routing decisions are made from."""
    for message in reversed(messages):
        if message.get("role") == "user":
            return message.get("content", "")
    return messages[-1].get("content", "") if messages else ""


def _count(pattern: re.Pattern[str], text: str) -> int:
    return sum(1 for _ in pattern.finditer(text))


def extract_router_features(text: str) -> list[float]:
    """Return the feature vector in FEATURE_NAMES order."""
    words = re.findall(r"\b\w+\b", text)
    sentences = [s for s in re.split(r"[.!?]+(?:\s+|$)|\n+", text.strip()) if s.strip()]
    values: dict[str, float] = {
        "log_chars": math.log1p(len(text)),
        "words_per_100": len(words) / 100.0,
        "sentences_per_10": len(sentences) / 10.0,
        "numbers_per_10": len(_NUMBER_PATTERN.findall(text)) / 10.0,
        "question_marks": float(text.count("?")),
        "backtick_flag": 1.0 if "`" in text or "'''" in text else 0.0,
    }
    for name, pattern in _CUES.items():
        values[name] = float(_count(pattern, text))
    return [float(values[name]) for name in FEATURE_NAMES]
