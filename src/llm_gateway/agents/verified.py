"""Verified math and deterministic code-tracing workflows.

Math: the model writes a short safe Python snippet, the orchestrator executes it with
safe_python_snippet, and the printed result is returned as the verified answer.
Code tracing: the code block is extracted from the prompt and executed directly.

This is deliberately narrower than arbitrary code generation: it verifies tasks whose
answer can be computed by the restricted deterministic interpreter.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .client import GatewayModelClient, ModelClient
from .orchestrator import parse_json_object
from .tools import ToolError, safe_python_snippet

_CODE_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

MATH_SYSTEM = """You translate math word problems into short, safe Python code.
Return ONLY one JSON object with one key: {"python_code": "..."}.
The code will be executed in a restricted interpreter with print, len, range, sum, min, max,
abs, round, str, int, float and basic arithmetic. It must print ONLY the final numeric answer.
No imports, no input(), no files, no network, no attribute access, no classes, no lambdas.
Use ordinary assignment, for/if, simple functions and print. Double-check units and arithmetic."""


@dataclass
class VerifiedAnswer:
    answer: str
    verified: bool
    mode: str
    code: str = ""
    stdout: str = ""
    attempts: int = 0
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


class VerifiedToolSolver:
    def __init__(self, client: ModelClient | None = None):
        self.client = client or GatewayModelClient()

    def solve_code_trace(self, prompt: str) -> VerifiedAnswer:
        blocks = _CODE_FENCE.findall(prompt)
        if not blocks:
            return VerifiedAnswer("", False, "code", error="no fenced Python code block found in the prompt")
        code = max(blocks, key=len).strip()
        try:
            output = safe_python_snippet(code)
        except ToolError as exc:
            return VerifiedAnswer("", False, "code", code=code, error=str(exc))
        stdout = output["stdout"].strip()
        return VerifiedAnswer(stdout, bool(stdout), "code", code=code, stdout=stdout, attempts=1)

    def solve_math(self, problem: str, *, max_tokens: int = 512) -> VerifiedAnswer:
        messages = [{"role": "system", "content": MATH_SYSTEM}, {"role": "user", "content": problem}]
        prompt_tokens = completion_tokens = 0
        latency_ms = 0.0
        last_error = ""
        last_code = ""
        for attempt in range(1, 3):
            reply = self.client.complete(messages, "strong", max_tokens=max_tokens, temperature=0.0)
            prompt_tokens += int(reply.usage.get("prompt_tokens", 0))
            completion_tokens += int(reply.usage.get("completion_tokens", 0))
            latency_ms += reply.latency_ms
            try:
                data = parse_json_object(reply.text)
                code = str(data.get("python_code", "")).strip()
                if not code:
                    raise ValueError("python_code is missing")
                last_code = code
                output = safe_python_snippet(code)
                stdout = output["stdout"].strip()
                if not stdout:
                    raise ValueError("code printed no output")
                return VerifiedAnswer(stdout, True, "math", code=code, stdout=stdout, attempts=attempt,
                                      latency_ms=latency_ms, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
            except (ValueError, KeyError, TypeError, ToolError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                messages = messages + [
                    {"role": "assistant", "content": reply.text[:4000]},
                    {"role": "user", "content": "That code could not be verified: " + last_error[:1000]
                     + ". Return only corrected JSON with python_code. It must print only the final numeric answer."},
                ]
        return VerifiedAnswer("", False, "math", code=last_code, attempts=2, latency_ms=latency_ms,
                              prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, error=last_error)

    def solve(self, prompt: str, mode: str = "auto") -> VerifiedAnswer:
        if mode == "code" or (mode == "auto" and _CODE_FENCE.search(prompt)):
            return self.solve_code_trace(prompt)
        return self.solve_math(prompt)
