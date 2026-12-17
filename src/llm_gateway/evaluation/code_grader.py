"""Execution grader for HumanEval-style code completion benchmark items."""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

from .graders import GradeResult

_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_candidate_code(text: str, entry_point: str) -> str:
    cleaned = text.replace("\r\n", "\n").rstrip()
    fences = _FENCE.findall(cleaned)
    if fences:
        cleaned = max(fences, key=len).strip("\n")
    else:
        # Drop short prose before the first Python definition/import, but preserve
        # leading indentation when the model returned only a function body.
        lines = cleaned.splitlines()
        start = 0
        for i, line in enumerate(lines):
            if re.match(r"^(?:from |import |def |class |@)", line):
                start = i
                break
        cleaned = "\n".join(lines[start:]).rstrip()
    # If the model echoed a complete function signature, use it directly.
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", cleaned, re.MULTILINE):
        return cleaned
    return cleaned


def grade_code_tests(
    response_text: str, prompt_code: str, test_code: str, entry_point: str, *, timeout_s: float = 8.0
) -> GradeResult:
    """Run the public HumanEval tests in a separate Python process with a timeout."""
    candidate = extract_candidate_code(response_text, entry_point)
    if not candidate.strip():
        return GradeResult(False, None, "empty_code", False)
    # If the model only returned the function body, prepend the original prompt.
    if not re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", candidate, re.MULTILINE):
        candidate = prompt_code.rstrip() + "\n" + candidate
    program = candidate + "\n\n" + test_code + "\n\ncheck(" + entry_point + ")\n"
    with tempfile.TemporaryDirectory(prefix="he_eval_") as directory:
        path = Path(directory) / "candidate.py"
        path.write_text(program, encoding="utf-8")
        try:
            completed = subprocess.run(
                [sys.executable, "-I", str(path)], cwd=directory, capture_output=True, text=True, timeout=timeout_s
            )
        except subprocess.TimeoutExpired:
            return GradeResult(False, None, "timeout", False)
        if completed.returncode == 0:
            return GradeResult(True, None, "tests_passed", True)
        detail = (completed.stderr or completed.stdout or "tests_failed")[-300:].replace("\n", " ")
        return GradeResult(False, None, "tests_failed: " + detail, False)
